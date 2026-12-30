// bitnet_service.c - service kernels for the BitNet-2B4T CPU LUT engine
// (includes ../lut_bitnet/csrc/bitnet_lut.c). Adds two exported functions:
//   bitnet_svc_prefill_kv   : fused prefill of S rows at absolute positions
//                             [offset, offset+S), writes rotated K/V into per-layer
//                             KV buffers and attends to KV[0 .. offset+s].
//   bitnet_svc_batch_decode : fused batched decode (B<=8) with per-sequence positions
//                             and per-sequence KV pointers (continuous batching).
// Arithmetic per row is identical to bitnet_prefill_step / bitnet_batch_decode_step,
// so offset=0 is bit-exact with the round-9 prefill and a prefix-cached suffix prefill
// is bit-exact with a full prefill (verified in 02_service.py).
// Build: see build_service_dll() in 02_service.py (GCC 15.2 MSYS2 UCRT64).
#include "../lut_bitnet/csrc/bitnet_lut.c"

// ---------------------------------------------------------------------------
// Prefill with KV cache write + arbitrary start offset.
// layers[li].*_h are mode-1 (b8) LUT groups. kc_layers/vc_layers: n_layers
// pointers, each [cap][n_kv*head_dim] fp32. Rows [offset, offset+S) are written.
// cos_tab/sin_tab are full [max_pos][head_dim] tables indexed by absolute pos.
// ---------------------------------------------------------------------------
__declspec(dllexport) void bitnet_svc_prefill_kv(
    const BitnetLayer *layers, int n_layers, float *h, int S, int offset,
    const float *cos_tab, const float *sin_tab, float *const *kc_layers,
    float *const *vc_layers, float *x, float *xff, float *attn_out, int hidden,
    int inter, int n_heads, int n_kv, int head_dim, float eps, const float *final_norm,
    const unsigned short *W, int V, float *logits, int nthreads, int do_lm_head,
    double *prof) {
    int nt = clamp_threads(nthreads);
    float scale = 1.0f / sqrtf((float)head_dim);
    int nchunks = (S + 7) / 8;
    size_t max_xv = 0;
    int max_rows = 1;
    for (int li = 0; li < n_layers; li++) {
        void *hs[4] = { layers[li].qkv_h, layers[li].o_h, layers[li].gu_h, layers[li].down_h };
        for (int j = 0; j < 4; j++) {
            LutGroup *g = (LutGroup *)hs[j];
            lut_group_reserve(g, S);
            size_t need = (size_t)nchunks * g->ntiles * g->T * g->k * 8;
            if (need > max_xv) max_xv = need;
            int tot = 0;
            for (int m = 0; m < g->M; m++) tot += g->rows[m];
            if (tot > max_rows) max_rows = tot;
        }
    }
    float *xv = (float *)xalloc(max_xv * sizeof(float) + 64);
    float *xb = (float *)xalloc((size_t)hidden * sizeof(float) + 64);
    int tasks_attn = S * n_heads;
    int maxL = offset + S;
    size_t kvstride = (size_t)n_kv * head_dim;
#pragma omp parallel num_threads(nt)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        (void)nt;
        float *Tbuf = (float *)_aligned_malloc((size_t)4 * 81 * 8 * sizeof(float) + 64, 64);
        float *ytmp = (float *)_aligned_malloc((size_t)max_rows * 8 * sizeof(float) + 64, 64);
        float *relu_tmp = (float *)_aligned_malloc((size_t)inter * sizeof(float) + 64, 64);
        float *sc = (float *)_aligned_malloc((size_t)2 * maxL * sizeof(float) + 64, 64);
        double tp[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }, tnow = 0.0;
#ifdef _OPENMP
        double tprev = prof ? omp_get_wtime() : 0.0;
#else
        double tprev = 0.0;
#endif
#define PMARKS(idx) do { if (prof) { \
        tnow = omp_get_wtime(); tp[idx] += tnow - tprev; tprev = tnow; } } while (0)
        for (int li = 0; li < n_layers; li++) {
            const BitnetLayer *ly = &layers[li];
            LutGroup *qkv = (LutGroup *)ly->qkv_h, *og = (LutGroup *)ly->o_h;
            LutGroup *gu = (LutGroup *)ly->gu_h, *dg = (LutGroup *)ly->down_h;
            int n_act = ly->n_act, n_res = ly->n_res;
            float *kc = kc_layers[li], *vc = vc_layers[li];
#pragma omp for schedule(static)
            for (int s = 0; s < S; s++)
                rmsnorm_f32(h + (size_t)s * hidden, ly->in_norm, x + (size_t)s * hidden, hidden, eps, 1);
            PMARKS(5);
            prefill_b8_group(qkv, x, S, xv, ly->sc_qkv, nt, Tbuf, ytmp);
            PMARKS(1);
            float *qy = qkv->yout[0], *ky = qkv->yout[1], *vy = qkv->yout[2];
#pragma omp for schedule(static)
            for (int s = 0; s < S; s++) {
                const float *ct = cos_tab + (size_t)(offset + s) * head_dim;
                const float *st = sin_tab + (size_t)(offset + s) * head_dim;
                rope_inplace(qy + (size_t)s * n_heads * head_dim, n_heads, head_dim, ct, st);
                rope_inplace(ky + (size_t)s * kvstride, n_kv, head_dim, ct, st);
                memcpy(kc + (size_t)(offset + s) * kvstride, ky + (size_t)s * kvstride,
                       kvstride * sizeof(float));
                memcpy(vc + (size_t)(offset + s) * kvstride, vy + (size_t)s * kvstride,
                       kvstride * sizeof(float));
            }
            int gqa = n_heads / n_kv;
#pragma omp for schedule(dynamic, 1)
            for (int task = 0; task < tasks_attn; task++) {
                int s = task / n_heads, hh = task % n_heads;
                int L = offset + s + 1;
                attn_heads_range(qy + (size_t)s * n_heads * head_dim, kc, vc, L, n_kv, head_dim, scale,
                                 attn_out + (size_t)s * hidden, sc, sc + maxL, hh, hh + 1, gqa);
            }
            PMARKS(2);
#pragma omp for schedule(static)
            for (int s = 0; s < S; s++)
                rmsnorm_f32(attn_out + (size_t)s * hidden, ly->attn_norm, x + (size_t)s * hidden,
                            hidden, eps, 1);
            PMARKS(5);
            prefill_b8_group(og, x, S, xv, ly->sc_o, nt, Tbuf, ytmp);
            PMARKS(3);
#pragma omp for schedule(static)
            for (int s = 0; s < S; s++) {
                float *hs = h + (size_t)s * hidden;
                add_inplace_f32(hs, og->yout[0] + (size_t)s * hidden, hidden, 1);
                rmsnorm_f32(hs, ly->post_norm, x + (size_t)s * hidden, hidden, eps, 1);
            }
            PMARKS(5);
            prefill_b8_group(gu, x, S, xv, ly->sc_gu, nt, Tbuf, ytmp);
            PMARKS(4);
#pragma omp for schedule(static)
            for (int s = 0; s < S; s++)
                relu2_subnorm_row_packed(gu->yout[0] + (size_t)s * n_act,
                                         gu->yout[1] + (size_t)s * n_act, ly->ffn_norm, ly->jk,
                                         n_act, n_res, inter, eps, xff + (size_t)s * n_res, relu_tmp);
            PMARKS(5);
            prefill_b8_group(dg, xff, S, xv, ly->sc_down, nt, Tbuf, ytmp);
            PMARKS(6);
#pragma omp for schedule(static)
            for (int s = 0; s < S; s++)
                add_inplace_f32(h + (size_t)s * hidden, dg->yout[0] + (size_t)s * hidden, hidden, 1);
            PMARKS(5);
        }
        if (do_lm_head) {
#pragma omp single
            {
                rmsnorm_f32(h + (size_t)(S - 1) * hidden, final_norm, x, hidden, eps, 1);
                round_bf16_row(x, xb, hidden);
            }
            int i0, i1;
            split_range(V, tid, nth, &i0, &i1);
            bf16_gemv_rows(W, xb, logits, hidden, i0, i1);
            if (prof) {
#pragma omp barrier
                PMARKS(7);
            }
        }
        if (prof && tid == 0) for (int i = 0; i < 8; i++) prof[i] = tp[i];
#undef PMARKS
        _aligned_free(Tbuf);
        _aligned_free(ytmp);
        _aligned_free(relu_tmp);
        _aligned_free(sc);
    }
    _aligned_free(xv);
    _aligned_free(xb);
}

// ---------------------------------------------------------------------------
// Batched decode (B<=8) with per-sequence positions and KV pointers.
// pos[b] is the position of the token being fed (KV written at row pos[b]);
// attention length is pos[b]+1. kc/vc: n_layers*B pointers, index li*B + b.
// cos_tab/sin_tab: [max_pos][head_dim] indexed by pos[b]. x must be [8][hidden].
// ---------------------------------------------------------------------------
__declspec(dllexport) void bitnet_svc_batch_decode(
    const BitnetLayer *layers, int n_layers, float *h, const int *pos, int B,
    const float *cos_tab, const float *sin_tab, float *const *kc, float *const *vc,
    float *x, float *xff, float *attn_out, int hidden, int inter, int n_heads, int n_kv,
    int head_dim, float eps, const float *final_norm, const unsigned short *W, int V,
    float *logits, int nthreads, int do_lm_head, double *prof) {
    int nt = clamp_threads(nthreads);
    float scale = 1.0f / sqrtf((float)head_dim);
    size_t max_xv = 0;
    int max_rows = 1;
    for (int li = 0; li < n_layers; li++) {
        void *hs[4] = { layers[li].qkv_h, layers[li].o_h, layers[li].gu_h, layers[li].down_h };
        for (int j = 0; j < 4; j++) {
            LutGroup *g = (LutGroup *)hs[j];
            lut_group_reserve(g, B);
            size_t need = (size_t)g->ntiles * g->T * g->k * 8;
            if (need > max_xv) max_xv = need;
            int tot = 0;
            for (int m = 0; m < g->M; m++) tot += g->rows[m];
            if (tot > max_rows) max_rows = tot;
        }
    }
    float *xv = (float *)xalloc(max_xv * sizeof(float) + 64);
    int maxL = 1;
    for (int b = 0; b < B; b++) if (pos[b] + 1 > maxL) maxL = pos[b] + 1;
    int tasks_attn = B * n_heads;
    size_t kvstride = (size_t)n_kv * head_dim;
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        (void)nt;
        float *Tbuf = (float *)_aligned_malloc((size_t)4 * 81 * 8 * sizeof(float) + 64, 64);
        float *ytmp = (float *)_aligned_malloc((size_t)max_rows * 8 * sizeof(float) + 64, 64);
        float *relu_tmp = (float *)_aligned_malloc((size_t)inter * sizeof(float) + 64, 64);
        float *scores = (float *)_aligned_malloc((size_t)maxL * sizeof(float) + 64, 64);
        float *probs = (float *)_aligned_malloc((size_t)maxL * sizeof(float) + 64, 64);
        int r0, r1;
        split_range(max_rows, tid, nth, &r0, &r1);  // placeholder, recomputed per group
        double tp[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }, tnow = 0.0;
#ifdef _OPENMP
        double tprev = prof ? omp_get_wtime() : 0.0;
#else
        double tprev = 0.0;
#endif
#define PMARKD(idx) do { if (prof) { \
        tnow = omp_get_wtime(); tp[idx] += tnow - tprev; tprev = tnow; } } while (0)
        for (int li = 0; li < n_layers; li++) {
            const BitnetLayer *ly = &layers[li];
            LutGroup *qkv = (LutGroup *)ly->qkv_h, *og = (LutGroup *)ly->o_h;
            LutGroup *gu = (LutGroup *)ly->gu_h, *dg = (LutGroup *)ly->down_h;
            int n_act = ly->n_act, n_res = ly->n_res;
            // ---- 1. input RMSNorm rows -> x [B][hidden]
#pragma omp for schedule(static)
            for (int b = 0; b < B; b++)
                rmsnorm_f32(h + (size_t)b * hidden, ly->in_norm, x + (size_t)b * hidden, hidden, eps, 1);
            PMARKD(5);
            // ---- 2. QKV b8 LUT
            {
                int blk_total = qkv->ntiles * qkv->T, k = qkv->k, K = qkv->K;
#pragma omp for schedule(static)
                for (int bl = 0; bl < blk_total; bl++) {
                    int base_col = bl * k;
                    for (int j = 0; j < k; j++) {
                        int col = base_col + j;
                        float *dst = xv + ((size_t)bl * k + j) * 8;
                        if (col < K) {
                            for (int t = 0; t < B; t++) dst[t] = x[(size_t)t * K + col];
                            for (int t = B; t < 8; t++) dst[t] = 0.0f;
                        } else {
                            memset(dst, 0, 8 * sizeof(float));
                        }
                    }
                }
                int total = qkv->rows[0] + (qkv->M > 1 ? qkv->rows[1] : 0) + (qkv->M > 2 ? qkv->rows[2] : 0);
                split_range(total, tid, nth, &r0, &r1);
                if (r0 < r1) b8_chunk_rows(qkv, xv, B, 0, r0, r1, Tbuf, ytmp, ly->sc_qkv);
#pragma omp barrier
            }
            PMARKD(1);
            // ---- 3. RoPE + KV append (per-sequence pos and KV base)
            float *qy = qkv->yout[0], *ky = qkv->yout[1], *vy = qkv->yout[2];
#pragma omp for schedule(static)
            for (int b = 0; b < B; b++) {
                const float *ct = cos_tab + (size_t)pos[b] * head_dim;
                const float *st = sin_tab + (size_t)pos[b] * head_dim;
                rope_inplace(qy + (size_t)b * n_heads * head_dim, n_heads, head_dim, ct, st);
                rope_inplace(ky + (size_t)b * kvstride, n_kv, head_dim, ct, st);
                memcpy(kc[li * B + b] + (size_t)pos[b] * kvstride, ky + (size_t)b * kvstride,
                       kvstride * sizeof(float));
                memcpy(vc[li * B + b] + (size_t)pos[b] * kvstride, vy + (size_t)b * kvstride,
                       kvstride * sizeof(float));
            }
            // ---- 4. attention (B * n_heads tasks), per-sequence length pos[b]+1
            int gqa = n_heads / n_kv;
#pragma omp for schedule(dynamic, 1)
            for (int task = 0; task < tasks_attn; task++) {
                int b = task / n_heads, hh = task % n_heads;
                int L = pos[b] + 1;
                attn_heads_range(qy + (size_t)b * n_heads * head_dim, kc[li * B + b], vc[li * B + b], L,
                                 n_kv, head_dim, scale, attn_out + (size_t)b * hidden, scores, probs,
                                 hh, hh + 1, gqa);
            }
            PMARKD(2);
            // ---- 5. attn_sub_norm -> x
#pragma omp for schedule(static)
            for (int b = 0; b < B; b++)
                rmsnorm_f32(attn_out + (size_t)b * hidden, ly->attn_norm, x + (size_t)b * hidden,
                            hidden, eps, 1);
            PMARKD(5);
            // ---- 6. o LUT
            {
                int blk_total = og->ntiles * og->T, k = og->k, K = og->K;
#pragma omp for schedule(static)
                for (int bl = 0; bl < blk_total; bl++) {
                    int base_col = bl * k;
                    for (int j = 0; j < k; j++) {
                        int col = base_col + j;
                        float *dst = xv + ((size_t)bl * k + j) * 8;
                        if (col < K) {
                            for (int t = 0; t < B; t++) dst[t] = x[(size_t)t * K + col];
                            for (int t = B; t < 8; t++) dst[t] = 0.0f;
                        } else {
                            memset(dst, 0, 8 * sizeof(float));
                        }
                    }
                }
                split_range(og->rows[0], tid, nth, &r0, &r1);
                if (r0 < r1) b8_chunk_rows(og, xv, B, 0, r0, r1, Tbuf, ytmp, ly->sc_o);
#pragma omp barrier
            }
            PMARKD(3);
            // ---- 7. residual + post norm -> x
#pragma omp for schedule(static)
            for (int b = 0; b < B; b++) {
                float *hb = h + (size_t)b * hidden;
                add_inplace_f32(hb, og->yout[0] + (size_t)b * hidden, hidden, 1);
                rmsnorm_f32(hb, ly->post_norm, x + (size_t)b * hidden, hidden, eps, 1);
            }
            PMARKD(5);
            // ---- 8. gate/up LUT (M=2)
            {
                int blk_total = gu->ntiles * gu->T, k = gu->k, K = gu->K;
#pragma omp for schedule(static)
                for (int bl = 0; bl < blk_total; bl++) {
                    int base_col = bl * k;
                    for (int j = 0; j < k; j++) {
                        int col = base_col + j;
                        float *dst = xv + ((size_t)bl * k + j) * 8;
                        if (col < K) {
                            for (int t = 0; t < B; t++) dst[t] = x[(size_t)t * K + col];
                            for (int t = B; t < 8; t++) dst[t] = 0.0f;
                        } else {
                            memset(dst, 0, 8 * sizeof(float));
                        }
                    }
                }
                int total = gu->rows[0] + (gu->M > 1 ? gu->rows[1] : 0);
                split_range(total, tid, nth, &r0, &r1);
                if (r0 < r1) b8_chunk_rows(gu, xv, B, 0, r0, r1, Tbuf, ytmp, ly->sc_gu);
#pragma omp barrier
            }
            PMARKD(4);
            // ---- 9. ReLU^2*up + sub-norm rows -> xff [B][n_res]
#pragma omp for schedule(static)
            for (int b = 0; b < B; b++)
                relu2_subnorm_row_packed(gu->yout[0] + (size_t)b * n_act,
                                         gu->yout[1] + (size_t)b * n_act, ly->ffn_norm, ly->jk,
                                         n_act, n_res, inter, eps, xff + (size_t)b * n_res, relu_tmp);
            PMARKD(5);
            // ---- 10. down LUT
            {
                int blk_total = dg->ntiles * dg->T, k = dg->k, K = dg->K;
#pragma omp for schedule(static)
                for (int bl = 0; bl < blk_total; bl++) {
                    int base_col = bl * k;
                    for (int j = 0; j < k; j++) {
                        int col = base_col + j;
                        float *dst = xv + ((size_t)bl * k + j) * 8;
                        if (col < K) {
                            for (int t = 0; t < B; t++) dst[t] = xff[(size_t)t * K + col];
                            for (int t = B; t < 8; t++) dst[t] = 0.0f;
                        } else {
                            memset(dst, 0, 8 * sizeof(float));
                        }
                    }
                }
                split_range(dg->rows[0], tid, nth, &r0, &r1);
                if (r0 < r1) b8_chunk_rows(dg, xv, B, 0, r0, r1, Tbuf, ytmp, ly->sc_down);
#pragma omp barrier
            }
            PMARKD(6);
            // ---- 11. residual
#pragma omp for schedule(static)
            for (int b = 0; b < B; b++)
                add_inplace_f32(h + (size_t)b * hidden, dg->yout[0] + (size_t)b * hidden, hidden, 1);
            PMARKD(5);
        }
        if (do_lm_head) {
#pragma omp for schedule(static)
            for (int b = 0; b < B; b++) {
                rmsnorm_f32(h + (size_t)b * hidden, final_norm, x + (size_t)b * hidden, hidden, eps, 1);
                round_bf16_row(x + (size_t)b * hidden, x + (size_t)b * hidden, hidden);
            }
            int i0, i1;
            split_range(V, tid, nth, &i0, &i1);
            bf16_gemv_batch8_rows(W, x, logits, V, hidden, B, i0, i1);
            if (prof) {
#pragma omp barrier
                PMARKD(7);
            }
        }
        if (prof && tid == 0) for (int i = 0; i < 8; i++) prof[i] = tp[i];
#undef PMARKD
        _aligned_free(Tbuf);
        _aligned_free(ytmp);
        _aligned_free(relu_tmp);
        _aligned_free(scores);
        _aligned_free(probs);
    }
    _aligned_free(xv);
}
