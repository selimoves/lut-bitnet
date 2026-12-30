// bitnet_service.c - service kernels for the BitNet-2B4T CPU LUT engine
// (includes ../lut_bitnet/csrc/bitnet_lut.c). Adds two exported functions:
//   bitnet_svc_prefill_kv   : fused prefill of S rows at absolute positions
//                             [offset, offset+S), writes rotated K/V into per-layer
//                             KV buffers and attends to KV[0 .. offset+s].
//   bitnet_svc_batch_decode : fused batched decode (B<=8) with per-sequence positions
//                             and per-sequence KV pointers (continuous batching);
//                             B<=4 uses the 4-lane LUT (b4_chunk_rows), B=5..8 the 8-lane LUT.
//   *_bf16 variants         : same kernels with a bf16 (uint16, RNE) KV cache;
//                             attention converts bf16->fp32 in registers on the fly.
//   bitnet_svc_batch_decode8(_bf16) : A/B reference forcing the 8-lane LUT for every B.
//   bitnet_svc_decode_step_pool_bf16 : B=1 decode-mode pool step reading bf16 KV.
// Arithmetic per row is identical to bitnet_prefill_step / bitnet_batch_decode_step,
// so offset=0 is bit-exact with the round-9 prefill and a prefix-cached suffix prefill
// is bit-exact with a full prefill (verified in 02_service.py).
// Build: see build_service_dll() in 02_service.py (GCC 15.2 MSYS2 UCRT64).
#include "../lut_bitnet/csrc/bitnet_lut.c"


// ---------------------------------------------------------------------------
// bf16 (uint16 bits, round-to-nearest-even) KV helpers.
// ---------------------------------------------------------------------------
static inline uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static void pack_bf16_row(const float *in, uint16_t *out, int n) {
    for (int i = 0; i < n; i++) out[i] = f32_to_bf16_rne(in[i]);
}

static inline __m256 bf16x8_to_f32x8(const uint16_t *p) {
    __m128i v16 = _mm_loadu_si128((const __m128i *)p);
    __m256i v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
    return _mm256_castsi256_ps(v32);
}

// Attention for heads [h0, h1) reading bf16 KV (values equal fp32 KV rounded to bf16).
static void attn_heads_range_bf16(const float *q, const uint16_t *kcache, const uint16_t *vcache,
                                  int L, int n_kv, int hd, float scale, float *out, float *sc,
                                  float *pr, int h0, int h1, int gqa) {
    for (int h = h0; h < h1; h++) {
        int g = h / gqa;
        const float *qh = q + (size_t)h * hd;
        float mx = -1e30f;
        for (int l = 0; l < L; l++) {
            const uint16_t *kh = kcache + ((size_t)l * n_kv + g) * hd;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            int d = 0;
            for (; d + 32 <= hd; d += 32) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), bf16x8_to_f32x8(kh + d), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8), bf16x8_to_f32x8(kh + d + 8), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 16), bf16x8_to_f32x8(kh + d + 16), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 24), bf16x8_to_f32x8(kh + d + 24), a3);
            }
            float dot = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
            for (; d < hd; d++) dot += qh[d] * bf16_to_f32_scalar(kh[d]);
            dot *= scale;
            sc[l] = dot;
            if (dot > mx) mx = dot;
        }
        float sum = 0.0f;
        for (int l = 0; l < L; l++) {
            float e = expf(sc[l] - mx);
            pr[l] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        float *oh = out + (size_t)h * hd;
        memset(oh, 0, (size_t)hd * sizeof(float));
        for (int l = 0; l < L; l++) {
            float p = pr[l] * inv;
            __m256 vp = _mm256_set1_ps(p);
            const uint16_t *vh = vcache + ((size_t)l * n_kv + g) * hd;
            for (int d = 0; d < hd; d += 8) {
                __m256 acc = _mm256_loadu_ps(oh + d);
                acc = _mm256_fmadd_ps(vp, bf16x8_to_f32x8(vh + d), acc);
                _mm256_storeu_ps(oh + d, acc);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill with KV cache write + arbitrary start offset.
// layers[li].*_h are mode-1 (b8) LUT groups. kc_layers/vc_layers: n_layers
// pointers, each [cap][n_kv*head_dim] (fp32, or uint16 bf16 when kv_bf16=1 via *_bf16).
// Rows [offset, offset+S) are written.
// cos_tab/sin_tab are full [max_pos][head_dim] tables indexed by absolute pos.
// ---------------------------------------------------------------------------
static void bitnet_svc_prefill_kv_impl(int kv_bf16, const BitnetLayer *layers, int n_layers,
    float *h, int S, int offset,
    const float *cos_tab, const float *sin_tab, void *const *kc_layers,
    void *const *vc_layers, float *x, float *xff, float *attn_out, int hidden,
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
            void *kc = kc_layers[li], *vc = vc_layers[li];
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
                if (kv_bf16) {
                    pack_bf16_row(ky + (size_t)s * kvstride,
                                  (uint16_t *)kc + (size_t)(offset + s) * kvstride, (int)kvstride);
                    pack_bf16_row(vy + (size_t)s * kvstride,
                                  (uint16_t *)vc + (size_t)(offset + s) * kvstride, (int)kvstride);
                } else {
                    memcpy((float *)kc + (size_t)(offset + s) * kvstride, ky + (size_t)s * kvstride,
                           kvstride * sizeof(float));
                    memcpy((float *)vc + (size_t)(offset + s) * kvstride, vy + (size_t)s * kvstride,
                           kvstride * sizeof(float));
                }
            }
            int gqa = n_heads / n_kv;
#pragma omp for schedule(dynamic, 1)
            for (int task = 0; task < tasks_attn; task++) {
                int s = task / n_heads, hh = task % n_heads;
                int L = offset + s + 1;
                if (kv_bf16)
                    attn_heads_range_bf16(qy + (size_t)s * n_heads * head_dim, (const uint16_t *)kc,
                                          (const uint16_t *)vc, L, n_kv, head_dim, scale,
                                          attn_out + (size_t)s * hidden, sc, sc + maxL, hh, hh + 1, gqa);
                else
                    attn_heads_range(qy + (size_t)s * n_heads * head_dim, (const float *)kc,
                                     (const float *)vc, L, n_kv, head_dim, scale,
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

__declspec(dllexport) void bitnet_svc_prefill_kv(
    const BitnetLayer *layers, int n_layers, float *h, int S, int offset,
    const float *cos_tab, const float *sin_tab, float *const *kc_layers,
    float *const *vc_layers, float *x, float *xff, float *attn_out, int hidden,
    int inter, int n_heads, int n_kv, int head_dim, float eps, const float *final_norm,
    const unsigned short *W, int V, float *logits, int nthreads, int do_lm_head,
    double *prof) {
    bitnet_svc_prefill_kv_impl(0, layers, n_layers, h, S, offset, cos_tab, sin_tab,
                               (void *const *)kc_layers, (void *const *)vc_layers, x, xff, attn_out,
                               hidden, inter, n_heads, n_kv, head_dim, eps, final_norm, W, V, logits,
                               nthreads, do_lm_head, prof);
}

__declspec(dllexport) void bitnet_svc_prefill_kv_bf16(
    const BitnetLayer *layers, int n_layers, float *h, int S, int offset,
    const float *cos_tab, const float *sin_tab, unsigned short *const *kc_layers,
    unsigned short *const *vc_layers, float *x, float *xff, float *attn_out, int hidden,
    int inter, int n_heads, int n_kv, int head_dim, float eps, const float *final_norm,
    const unsigned short *W, int V, float *logits, int nthreads, int do_lm_head,
    double *prof) {
    bitnet_svc_prefill_kv_impl(1, layers, n_layers, h, S, offset, cos_tab, sin_tab,
                               (void *const *)kc_layers, (void *const *)vc_layers, x, xff, attn_out,
                               hidden, inter, n_heads, n_kv, head_dim, eps, final_norm, W, V, logits,
                               nthreads, do_lm_head, prof);
}

// ---------------------------------------------------------------------------
// Batched decode (B<=8) with per-sequence positions and KV pointers.
// pos[b] is the position of the token being fed (KV written at row pos[b]);
// attention length is pos[b]+1. kc/vc: n_layers*B pointers, index li*B + b
// (fp32, or uint16 bf16 when kv_bf16=1 via *_bf16).
// cos_tab/sin_tab: [max_pos][head_dim] indexed by pos[b]. x must be [8][hidden].
// ---------------------------------------------------------------------------
static void bitnet_svc_batch_decode_impl(int kv_bf16, const BitnetLayer *layers, int n_layers,
    float *h, const int *pos, int B,
    const float *cos_tab, const float *sin_tab, void *const *kc, void *const *vc,
    float *x, float *xff, float *attn_out, int hidden, int inter, int n_heads, int n_kv,
    int head_dim, float eps, const float *final_norm, const unsigned short *W, int V,
    float *logits, int nthreads, int do_lm_head, double *prof, int force8) {
    int nt = clamp_threads(nthreads);
    float scale = 1.0f / sqrtf((float)head_dim);
    int lanes = (B <= 4 && !force8) ? 4 : 8;
    size_t max_xv = 0;
    int max_rows = 1;
    for (int li = 0; li < n_layers; li++) {
        void *hs[4] = { layers[li].qkv_h, layers[li].o_h, layers[li].gu_h, layers[li].down_h };
        for (int j = 0; j < 4; j++) {
            LutGroup *g = (LutGroup *)hs[j];
            lut_group_reserve(g, B);
            size_t need = (size_t)g->ntiles * g->T * g->k * lanes;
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
        float *Tbuf = (float *)_aligned_malloc((size_t)4 * 81 * lanes * sizeof(float) + 64, 64);
        float *ytmp = (float *)_aligned_malloc((size_t)max_rows * lanes * sizeof(float) + 64, 64);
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
            // ---- 2. QKV LUT (4-lane for B<=4, 8-lane otherwise)
            {
                int blk_total = qkv->ntiles * qkv->T, k = qkv->k, K = qkv->K;
                int p0, p1;
                split_range(blk_total, tid, nth, &p0, &p1);
                pack_xv_lanes(x, K, B, k, lanes, xv, p0, p1);
#pragma omp barrier
                int total = qkv->rows[0] + (qkv->M > 1 ? qkv->rows[1] : 0) + (qkv->M > 2 ? qkv->rows[2] : 0);
                split_range(total, tid, nth, &r0, &r1);
                if (r0 < r1) {
                    if (lanes == 4) b4_chunk_rows(qkv, xv, B, 0, r0, r1, Tbuf, ytmp, ly->sc_qkv);
                    else b8_chunk_rows(qkv, xv, B, 0, r0, r1, Tbuf, ytmp, ly->sc_qkv);
                }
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
                if (kv_bf16) {
                    pack_bf16_row(ky + (size_t)b * kvstride,
                                  (uint16_t *)kc[li * B + b] + (size_t)pos[b] * kvstride,
                                  (int)kvstride);
                    pack_bf16_row(vy + (size_t)b * kvstride,
                                  (uint16_t *)vc[li * B + b] + (size_t)pos[b] * kvstride,
                                  (int)kvstride);
                } else {
                    memcpy((float *)kc[li * B + b] + (size_t)pos[b] * kvstride,
                           ky + (size_t)b * kvstride, kvstride * sizeof(float));
                    memcpy((float *)vc[li * B + b] + (size_t)pos[b] * kvstride,
                           vy + (size_t)b * kvstride, kvstride * sizeof(float));
                }
            }
            // ---- 4. attention (B * n_heads tasks), per-sequence length pos[b]+1
            int gqa = n_heads / n_kv;
#pragma omp for schedule(dynamic, 1)
            for (int task = 0; task < tasks_attn; task++) {
                int b = task / n_heads, hh = task % n_heads;
                int L = pos[b] + 1;
                if (kv_bf16)
                    attn_heads_range_bf16(qy + (size_t)b * n_heads * head_dim,
                                          (const uint16_t *)kc[li * B + b],
                                          (const uint16_t *)vc[li * B + b], L, n_kv, head_dim,
                                          scale, attn_out + (size_t)b * hidden, scores, probs,
                                          hh, hh + 1, gqa);
                else
                    attn_heads_range(qy + (size_t)b * n_heads * head_dim, (const float *)kc[li * B + b],
                                     (const float *)vc[li * B + b], L, n_kv, head_dim, scale,
                                     attn_out + (size_t)b * hidden, scores, probs, hh, hh + 1, gqa);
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
                int p0, p1;
                split_range(blk_total, tid, nth, &p0, &p1);
                pack_xv_lanes(x, K, B, k, lanes, xv, p0, p1);
#pragma omp barrier
                split_range(og->rows[0], tid, nth, &r0, &r1);
                if (r0 < r1) {
                    if (lanes == 4) b4_chunk_rows(og, xv, B, 0, r0, r1, Tbuf, ytmp, ly->sc_o);
                    else b8_chunk_rows(og, xv, B, 0, r0, r1, Tbuf, ytmp, ly->sc_o);
                }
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
                int p0, p1;
                split_range(blk_total, tid, nth, &p0, &p1);
                pack_xv_lanes(x, K, B, k, lanes, xv, p0, p1);
#pragma omp barrier
                int total = gu->rows[0] + (gu->M > 1 ? gu->rows[1] : 0);
                split_range(total, tid, nth, &r0, &r1);
                if (r0 < r1) {
                    if (lanes == 4) b4_chunk_rows(gu, xv, B, 0, r0, r1, Tbuf, ytmp, ly->sc_gu);
                    else b8_chunk_rows(gu, xv, B, 0, r0, r1, Tbuf, ytmp, ly->sc_gu);
                }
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
                int p0, p1;
                split_range(blk_total, tid, nth, &p0, &p1);
                pack_xv_lanes(xff, K, B, k, lanes, xv, p0, p1);
#pragma omp barrier
                split_range(dg->rows[0], tid, nth, &r0, &r1);
                if (r0 < r1) {
                    if (lanes == 4) b4_chunk_rows(dg, xv, B, 0, r0, r1, Tbuf, ytmp, ly->sc_down);
                    else b8_chunk_rows(dg, xv, B, 0, r0, r1, Tbuf, ytmp, ly->sc_down);
                }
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

__declspec(dllexport) void bitnet_svc_batch_decode(
    const BitnetLayer *layers, int n_layers, float *h, const int *pos, int B,
    const float *cos_tab, const float *sin_tab, float *const *kc, float *const *vc,
    float *x, float *xff, float *attn_out, int hidden, int inter, int n_heads, int n_kv,
    int head_dim, float eps, const float *final_norm, const unsigned short *W, int V,
    float *logits, int nthreads, int do_lm_head, double *prof) {
    bitnet_svc_batch_decode_impl(0, layers, n_layers, h, pos, B, cos_tab, sin_tab,
                                 (void *const *)kc, (void *const *)vc, x, xff, attn_out, hidden,
                                 inter, n_heads, n_kv, head_dim, eps, final_norm, W, V, logits,
                                 nthreads, do_lm_head, prof, 0);
}

__declspec(dllexport) void bitnet_svc_batch_decode_bf16(
    const BitnetLayer *layers, int n_layers, float *h, const int *pos, int B,
    const float *cos_tab, const float *sin_tab, unsigned short *const *kc,
    unsigned short *const *vc, float *x, float *xff, float *attn_out, int hidden, int inter,
    int n_heads, int n_kv, int head_dim, float eps, const float *final_norm,
    const unsigned short *W, int V, float *logits, int nthreads, int do_lm_head, double *prof) {
    bitnet_svc_batch_decode_impl(1, layers, n_layers, h, pos, B, cos_tab, sin_tab,
                                 (void *const *)kc, (void *const *)vc, x, xff, attn_out, hidden,
                                 inter, n_heads, n_kv, head_dim, eps, final_norm, W, V, logits,
                                 nthreads, do_lm_head, prof, 0);
}

// A/B reference: always the 8-lane LUT (isolates the 4-lane speedup / bit-exact check).
__declspec(dllexport) void bitnet_svc_batch_decode8(
    const BitnetLayer *layers, int n_layers, float *h, const int *pos, int B,
    const float *cos_tab, const float *sin_tab, float *const *kc, float *const *vc,
    float *x, float *xff, float *attn_out, int hidden, int inter, int n_heads, int n_kv,
    int head_dim, float eps, const float *final_norm, const unsigned short *W, int V,
    float *logits, int nthreads, int do_lm_head, double *prof) {
    bitnet_svc_batch_decode_impl(0, layers, n_layers, h, pos, B, cos_tab, sin_tab,
                                 (void *const *)kc, (void *const *)vc, x, xff, attn_out, hidden,
                                 inter, n_heads, n_kv, head_dim, eps, final_norm, W, V, logits,
                                 nthreads, do_lm_head, prof, 1);
}

__declspec(dllexport) void bitnet_svc_batch_decode8_bf16(
    const BitnetLayer *layers, int n_layers, float *h, const int *pos, int B,
    const float *cos_tab, const float *sin_tab, unsigned short *const *kc,
    unsigned short *const *vc, float *x, float *xff, float *attn_out, int hidden, int inter,
    int n_heads, int n_kv, int head_dim, float eps, const float *final_norm,
    const unsigned short *W, int V, float *logits, int nthreads, int do_lm_head, double *prof) {
    bitnet_svc_batch_decode_impl(1, layers, n_layers, h, pos, B, cos_tab, sin_tab,
                                 (void *const *)kc, (void *const *)vc, x, xff, attn_out, hidden,
                                 inter, n_heads, n_kv, head_dim, eps, final_norm, W, V, logits,
                                 nthreads, do_lm_head, prof, 1);
}

// ---------------------------------------------------------------------------
// B=1 decode-mode pool step reading a bf16 KV cache (layers[li].kcache/vcache
// point to [cap][n_kv*head_dim] uint16 bf16; arithmetic otherwise identical to
// bitnet_decode_step_pool).
// ---------------------------------------------------------------------------
static void attn_decode_serial_bf16(float *q, float *k, float *v, uint16_t *kcache,
                                    uint16_t *vcache, int pos, const float *cos, const float *sin,
                                    float *out, int n_heads, int n_kv, int hd, float scale,
                                    float *scratch) {
    rope_inplace(q, n_heads, hd, cos, sin);
    rope_inplace(k, n_kv, hd, cos, sin);
    size_t stride = (size_t)n_kv * hd;
    pack_bf16_row(k, kcache + (size_t)pos * stride, (int)stride);
    pack_bf16_row(v, vcache + (size_t)pos * stride, (int)stride);
    int L = pos + 1;
    attn_heads_range_bf16(q, kcache, vcache, L, n_kv, hd, scale, out, scratch, scratch + L,
                          0, n_heads, n_heads / n_kv);
}

__declspec(dllexport) void bitnet_svc_decode_step_pool_bf16(
    const BitnetLayer *layers, int n_layers, float *h, int pos,
    const float *cos, const float *sin, float *x, float *xff, float *attn_out,
    float *attn_scratch, int hidden, int inter, int n_heads, int n_kv, int head_dim, float eps,
    const float *final_norm, const unsigned short *W, int V, float *logits, int nthreads,
    int do_lm_head) {
#ifdef _WIN32
    float scale = 1.0f / sqrtf((float)head_dim);
    float *xb = (float *)_aligned_malloc((size_t)hidden * sizeof(float) + 64, 64);
    int nt = nthreads < 1 ? 1 : nthreads;
    if (!g_pool || g_pool->max_th < nt) bitnet_pool_init(nt);
    if (nt > BN_POOL_MAX) nt = BN_POOL_MAX;
    for (int li = 0; li < n_layers; li++) {
        const BitnetLayer *ly = &layers[li];
        LutGroup *qkv = (LutGroup *)ly->qkv_h, *og = (LutGroup *)ly->o_h;
        LutGroup *gu = (LutGroup *)ly->gu_h, *dg = (LutGroup *)ly->down_h;
        BnLutArg ta;
        rmsnorm_f32(h, ly->in_norm, x, hidden, eps, 1);
        lut_b1_pack(qkv, x);
        ta.g = qkv; ta.scales = ly->sc_qkv;
        bn_pool_run(bn_task_lut_unroll, &ta, nt);
        attn_decode_serial_bf16(qkv->yout[0], qkv->yout[1], qkv->yout[2],
                                (uint16_t *)ly->kcache, (uint16_t *)ly->vcache, pos, cos, sin,
                                attn_out, n_heads, n_kv, head_dim, scale, attn_scratch);
        rmsnorm_f32(attn_out, ly->attn_norm, x, hidden, eps, 1);
        lut_b1_pack(og, x);
        ta.g = og; ta.scales = ly->sc_o;
        bn_pool_run(bn_task_lut_unroll, &ta, nt);
        add_inplace_f32(h, og->yout[0], hidden, 1);
        rmsnorm_f32(h, ly->post_norm, x, hidden, eps, 1);
        lut_b1_pack(gu, x);
        ta.g = gu; ta.scales = ly->sc_gu;
        bn_pool_run(bn_task_lut_unroll, &ta, nt);
        relu2_subnorm_f32(gu->yout[0], gu->yout[1], ly->ffn_norm, ly->jk, ly->n_act, ly->n_res,
                          inter, eps, xff, 1);
        lut_b1_pack(dg, xff);
        ta.g = dg; ta.scales = ly->sc_down;
        bn_pool_run(bn_task_lut_unroll, &ta, nt);
        add_inplace_f32(h, dg->yout[0], hidden, 1);
    }
    if (do_lm_head) {
        rmsnorm_f32(h, final_norm, x, hidden, eps, 1);
        round_bf16_row(x, xb, hidden);
        BnLmArg la; la.W = W; la.xb = xb; la.y = logits; la.K = hidden; la.V = V;
        bn_pool_run(bn_task_lm, &la, nt);
    }
    _aligned_free(xb);
#else
    (void)layers; (void)n_layers; (void)h; (void)pos; (void)cos; (void)sin; (void)x; (void)xff;
    (void)attn_out; (void)attn_scratch; (void)hidden; (void)inter; (void)n_heads; (void)n_kv;
    (void)head_dim; (void)eps; (void)final_norm; (void)W; (void)V; (void)logits; (void)nthreads;
    (void)do_lm_head;
#endif
}
