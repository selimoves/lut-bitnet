// Attention tail smoke: attn_heads_range(_bf16) must be correct when head_dim % 8 != 0
// (vector loops guarded by d + 8 <= hd, scalar tail, no writes past head_dim).
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "../service/bitnet_service.c"

static void ref_attn_f32(const float *q, const float *kcache, const float *vcache, int L,
                         int n_kv, int hd, float scale, float *out) {
    float sc[8], mx = -1e30f, sum = 0.0f;
    memset(out, 0, (size_t)hd * sizeof(float));
    for (int l = 0; l < L; l++) {
        const float *kh = kcache + (size_t)l * n_kv * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; d++) dot += q[d] * kh[d];
        sc[l] = dot * scale;
        if (sc[l] > mx) mx = sc[l];
    }
    for (int l = 0; l < L; l++) {
        sc[l] = expf(sc[l] - mx);
        sum += sc[l];
    }
    for (int l = 0; l < L; l++) {
        float p = sc[l] / sum;
        const float *vh = vcache + (size_t)l * n_kv * hd;
        for (int d = 0; d < hd; d++) out[d] += p * vh[d];
    }
}

static void ref_attn_bf16(const float *q, const uint16_t *kcache, const uint16_t *vcache, int L,
                          int n_kv, int hd, float scale, float *out) {
    float sc[8], mx = -1e30f, sum = 0.0f;
    memset(out, 0, (size_t)hd * sizeof(float));
    for (int l = 0; l < L; l++) {
        const uint16_t *kh = kcache + (size_t)l * n_kv * hd;
        float dot = 0.0f;
        for (int d = 0; d < hd; d++) dot += q[d] * bf16_to_f32_scalar(kh[d]);
        sc[l] = dot * scale;
        if (sc[l] > mx) mx = sc[l];
    }
    for (int l = 0; l < L; l++) {
        sc[l] = expf(sc[l] - mx);
        sum += sc[l];
    }
    for (int l = 0; l < L; l++) {
        float p = sc[l] / sum;
        const uint16_t *vh = vcache + (size_t)l * n_kv * hd;
        for (int d = 0; d < hd; d++) out[d] += p * bf16_to_f32_scalar(vh[d]);
    }
}

static int run_case(int hd, int bf16) {
    enum { L = 2, NKV = 1, MAXD = 32, GUARD = 64 };
    const float SENTINEL = 12345.0f;
    const float tol = 1e-5f;
    float q[MAXD], kf[L * MAXD], vf[L * MAXD], out[GUARD], ref[GUARD], sc[L], pr[L];
    uint16_t kb[L * MAXD], vb[L * MAXD];
    for (int d = 0; d < hd; d++)
        q[d] = sinf(0.31f * (float)(d + 1)) * 0.7f + cosf(0.11f * (float)d);
    for (int l = 0; l < L; l++) {
        for (int d = 0; d < hd; d++) {
            kf[l * hd + d] = sinf(0.17f * (float)(l * 13 + d + 1)) + 0.25f * (float)(d % 5 - 2);
            vf[l * hd + d] = cosf(0.23f * (float)(l * 7 + d + 1)) - 0.15f * (float)(l + 1);
            kb[l * hd + d] = f32_to_bf16_rne(kf[l * hd + d]);
            vb[l * hd + d] = f32_to_bf16_rne(vf[l * hd + d]);
        }
    }
    for (int i = 0; i < GUARD; i++) { out[i] = SENTINEL; ref[i] = SENTINEL; }
    float scale = 1.0f / sqrtf((float)hd);
    if (!bf16) {
        ref_attn_f32(q, kf, vf, L, NKV, hd, scale, ref);
        attn_heads_range(q, kf, vf, L, NKV, hd, scale, out, sc, pr, 0, 1, 1);
    } else {
        ref_attn_bf16(q, kb, vb, L, NKV, hd, scale, ref);
        attn_heads_range_bf16(q, kb, vb, L, NKV, hd, scale, out, sc, pr, 0, 1, 1);
    }
    for (int i = hd; i < GUARD; i++) {
        if (out[i] != SENTINEL) {
            fprintf(stderr, "hd=%d bf16=%d: wrote past head_dim at %d (val=%g)\n",
                    hd, bf16, i, (double)out[i]);
            return 1;
        }
    }
    for (int d = 0; d < hd; d++) {
        float diff = fabsf(out[d] - ref[d]);
        if (!(diff <= tol)) {
            fprintf(stderr, "hd=%d bf16=%d d=%d: got=%g ref=%g diff=%g\n",
                    hd, bf16, d, (double)out[d], (double)ref[d], (double)diff);
            return 1;
        }
    }
    return 0;
}

int main(void) {
    int bad = 0;
    int hds[2] = {12, 10};
    for (int i = 0; i < 2; i++) {
        bad |= run_case(hds[i], 0);
        bad |= run_case(hds[i], 1);
    }
    if (bad) return 1;
    printf("attn_tail_smoke OK\n");
    return 0;
}
