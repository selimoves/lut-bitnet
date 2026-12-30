// bitnet_lut.c — round 10 runtime: BitNet-2B4T ternary LUT engine for CPU.
// Extracted from research/free_lunch_round9/01_bitnet.c (same kernels and API) and extended:
//   - lut_b1_range_unroll: 4-row unrolled B=1 LUT kernel, bit-exact with lut_b1_range,
//     used by bitnet_decode_step_pool;
//   - bitnet_decode_step_pool_base: round-9 kernel on the pool (A/B reference);
//   - 4-lane (__m128) k4/T4 table builder/kernel for B<=4;
//   - bitnet_batch_decode_step_pool: batched decode B<=8 on the persistent spin pool.
// Build: python build.py (MSYS2 UCRT64 GCC): -O3 -march=native -funroll-loops -fopenmp
//        -static-libgcc -shared ... -lm -Wl,-Bstatic -lgomp -lwinpthread -Wl,-Bdynamic
// Kernels are the ternary LUT v2 from round4/round5 (u8 codes, digit 0->0,
// 1->+x, 2->-x; exact integer arithmetic in float tables for small ints).
#include "bitnet_lut.h"
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _WIN32
#include <windows.h>
#include <malloc.h>
#define BN_ALLOC(n) _aligned_malloc((n), 64)
#define BN_FREE(p) _aligned_free(p)
#else
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <stdatomic.h>
static void *bn_aligned_alloc(size_t n) {
    void *p = NULL;
    return posix_memalign(&p, 64, n ? n : 64) == 0 ? p : NULL;
}
#define BN_ALLOC(n) bn_aligned_alloc(n)
#define BN_FREE(p) free(p)
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

static void *xalloc(size_t bytes) {
    void *p = BN_ALLOC(bytes ? bytes : 64);
    if (!p) { fprintf(stderr, "alloc failed: %zu\n", bytes); exit(1); }
    return p;
}

// =====================================================================
// Table builders (A=3 encoding: 0->0, 1->+x, 2->-x)
// =====================================================================
static void build_table3(int k, const float *xb, float *T) {
    T[0] = 0.0f;
    int size = 1;
    for (int t = 0; t < k; t++) {
        float v = xb[t];
        __m256 vv = _mm256_set1_ps(v);
        int q = 0;
        for (; q + 8 <= size; q += 8) {
            __m256 b = _mm256_loadu_ps(T + q);
            _mm256_storeu_ps(T + size + q, _mm256_add_ps(b, vv));
            _mm256_storeu_ps(T + 2 * size + q, _mm256_sub_ps(b, vv));
        }
        for (; q < size; q++) {
            float b = T[q];
            T[q + size] = b + v;
            T[q + 2 * size] = b - v;
        }
        size *= 3;
    }
}

// Vector-across-tokens table builder for B=8: T[c][b], stride 8 floats.
// Round 9: explicit AVX2 (aligned 32B entries); xvec and T must be 32B aligned.
static void build_b8_3(int k, const float *xvec, float *T) {
    _mm256_store_ps(T, _mm256_setzero_ps());
    int size = 1;
    for (int s = 0; s < k; s++) {
        __m256 v = _mm256_load_ps(xvec + (size_t)s * 8);
        for (int q = 0; q < size; q++) {
            __m256 b = _mm256_load_ps(T + (size_t)q * 8);
            _mm256_store_ps(T + (size_t)(q + size) * 8, _mm256_add_ps(b, v));
            _mm256_store_ps(T + (size_t)(q + 2 * size) * 8, _mm256_sub_ps(b, v));
        }
        size *= 3;
    }
}

// =====================================================================
// Code builder: codes[tile][row][T], u8, digit = w+1 (0,1,2)
// =====================================================================
static uint8_t *build_codes(int rows, int K, int k, int T, const int8_t *w, int *ntiles_out) {
    int m = (K + k - 1) / k;
    int ntiles = (m + T - 1) / T;
    size_t bytes = (size_t)ntiles * rows * T;
    uint8_t *codes = (uint8_t *)xalloc(bytes);
    memset(codes, 0, bytes);
    int pows[8]; pows[0] = 1;
    for (int t = 1; t < k; t++) pows[t] = pows[t - 1] * 3;
    for (int i = 0; i < rows; i++) {
        const int8_t *wr = w + (size_t)i * K;
        for (int tile = 0; tile < ntiles; tile++) {
            uint8_t *dst = codes + ((size_t)tile * rows + i) * T;
            for (int j = 0; j < T; j++) {
                int b = tile * T + j;
                int code = 0;
                for (int t = 0; t < k; t++) {
                    int col = b * k + t;
                    if (col >= K) continue;
                    int wv = wr[col];
                    int d = (wv == 0) ? 0 : (wv > 0 ? 1 : 2);
                    code += d * pows[t];
                }
                dst[j] = (uint8_t)code;
            }
        }
    }
    *ntiles_out = ntiles;
    return codes;
}

// =====================================================================
// Kernels
// =====================================================================
typedef struct {
    int M;
    int rows[3];
    const uint8_t *codes[3];
    float *y[3];
} Group;

#define LB(w, j, S, tb) ((tb)[(size_t)(((w) >> (8 * (j))) & 255) + (size_t)(j) * (S)])
#define SUM4_U8(w, tb, S) ((LB(w, 0, S, tb) + LB(w, 1, S, tb)) + (LB(w, 2, S, tb) + LB(w, 3, S, tb)))
#define SUM8_U8(w, tb, S) (SUM4_U8(w, tb, S) + SUM4_U8((w) >> 32, (tb) + 4 * (S), S))

// B=1, k=5, T=8, S=243: fused over M matrices, tables built once per tile.
static void lut_tern_k5_t8(const Group *g, int k, int ntiles, const float *xpad, float *Tbuf) {
    for (int m = 0; m < g->M; m++) memset(g->y[m], 0, (size_t)g->rows[m] * sizeof(float));
    for (int tile = 0; tile < ntiles; tile++) {
        for (int t = 0; t < 8; t++)
            build_table3(k, xpad + (size_t)(tile * 8 + t) * k, Tbuf + (size_t)t * 243);
        const float *tb = Tbuf;
        for (int m = 0; m < g->M; m++) {
            int rows = g->rows[m];
            const uint8_t *base = g->codes[m] + (size_t)tile * rows * 8;
            float *ym = g->y[m];
            for (int i = 0; i < rows; i++) {
                uint64_t w; memcpy(&w, base + (size_t)i * 8, 8);
                ym[i] += SUM8_U8(w, tb, 243);
            }
        }
    }
}

// B=8 tokens, k=4, T=4, S=81: y[m] is scratch [rows*8] per chunk.
static void lut_tern_b8_k4_t4(const Group *g, int k, int ntiles, const float *xvec, float *Tbuf) {
    for (int m = 0; m < g->M; m++) memset(g->y[m], 0, (size_t)g->rows[m] * 8 * sizeof(float));
    for (int tile = 0; tile < ntiles; tile++) {
        for (int t = 0; t < 4; t++)
            build_b8_3(k, xvec + (size_t)(tile * 4 + t) * k * 8, Tbuf + (size_t)t * 81 * 8);
        const float *tb = Tbuf;
        for (int m = 0; m < g->M; m++) {
            int rows = g->rows[m];
            const uint8_t *base = g->codes[m] + (size_t)tile * rows * 4;
            float *ym = g->y[m];
            for (int i = 0; i < rows; i++) {
                uint32_t w; memcpy(&w, base + (size_t)i * 4, 4);
                __m256 s = _mm256_setzero_ps();
                for (int j = 0; j < 4; j++) {
                    unsigned c = (unsigned)((w >> (8 * j)) & 255);
                    s = _mm256_add_ps(s, _mm256_load_ps(tb + (size_t)(j * 81 + c) * 8));
                }
                _mm256_storeu_ps(ym + (size_t)i * 8,
                                 _mm256_add_ps(_mm256_loadu_ps(ym + (size_t)i * 8), s));
            }
        }
    }
}

// =====================================================================
// Group handle
// =====================================================================
typedef struct {
    int M, K, k, T, ntiles, mode;
    int rows[3];
    uint8_t *codes[3];
    long long code_bytes;
    float *yout[3];   // b1: rows[m]; b8: [S][rows[m]]
    float *ytmp[3];   // b8 chunk scratch: rows[m]*8
    int s_cap;
    float *xbuf;      // packed x scratch
    float *Tbuf;
} LutGroup;

static LutGroup *group_alloc(int M, int K, const int *rows, int mode) {
    if (M < 1 || M > 3 || K < 1 || (mode != 0 && mode != 1)) return NULL;
    for (int m = 0; m < M; m++) if (!rows || rows[m] < 1) return NULL;
    LutGroup *g = (LutGroup *)xalloc(sizeof *g);
    memset(g, 0, sizeof *g);
    g->M = M; g->K = K; g->mode = mode;
    g->k = (mode == 0) ? 5 : 4;
    g->T = (mode == 0) ? 8 : 4;
    int mblocks = (K + g->k - 1) / g->k;
    g->ntiles = (mblocks + g->T - 1) / g->T;
    size_t xneed, tneed;
    for (int m = 0; m < M; m++) {
        g->rows[m] = rows[m];
        size_t bytes = (size_t)g->ntiles * rows[m] * g->T;
        g->codes[m] = (uint8_t *)xalloc(bytes);
        g->code_bytes += (long long)bytes;
        g->yout[m] = (float *)xalloc((size_t)rows[m] * sizeof(float) + 64);
        g->ytmp[m] = (float *)xalloc((size_t)rows[m] * 8 * sizeof(float) + 64);
    }
    if (mode == 0) {
        xneed = (size_t)g->ntiles * g->T * g->k;
        tneed = 8 * 243;
    } else {
        xneed = (size_t)g->ntiles * g->T * g->k * 8;
        tneed = 4 * 81 * 8;
    }
    g->xbuf = (float *)xalloc(xneed * sizeof(float) + 64);
    g->Tbuf = (float *)xalloc(tneed * sizeof(float) + 64);
    g->s_cap = 1;
    return g;
}

void *lut_group_create(int M, int K, const int *rows, const signed char *const *w, int mode) {
    for (int m = 0; m < M; m++) if (!w || !w[m]) return NULL;
    LutGroup *g = group_alloc(M, K, rows, mode);
    if (!g) return NULL;
    int pows[8]; pows[0] = 1;
    for (int t = 1; t < g->k; t++) pows[t] = pows[t - 1] * 3;
    for (int m = 0; m < M; m++) {
        const int8_t *wm = (const int8_t *)w[m];
        uint8_t *dst = g->codes[m];
        memset(dst, 0, (size_t)g->ntiles * rows[m] * g->T);
        for (int i = 0; i < rows[m]; i++) {
            const int8_t *wr = wm + (size_t)i * K;
            for (int tile = 0; tile < g->ntiles; tile++) {
                uint8_t *d = dst + ((size_t)tile * rows[m] + i) * g->T;
                for (int j = 0; j < g->T; j++) {
                    int b = tile * g->T + j;
                    int code = 0;
                    for (int t = 0; t < g->k; t++) {
                        int col = b * g->k + t;
                        if (col >= K) continue;
                        int wv = wr[col];
                        int dg = (wv == 0) ? 0 : (wv > 0 ? 1 : 2);
                        code += dg * pows[t];
                    }
                    d[j] = (uint8_t)code;
                }
            }
        }
    }
    return g;
}

void *lut_group_create_codes(int M, int K, const int *rows, const signed char *const *codes, int mode) {
    for (int m = 0; m < M; m++) if (!codes || !codes[m]) return NULL;
    LutGroup *g = group_alloc(M, K, rows, mode);
    if (!g) return NULL;
    for (int m = 0; m < M; m++) {
        size_t bytes = (size_t)g->ntiles * rows[m] * g->T;
        memcpy(g->codes[m], codes[m], bytes);
    }
    return g;
}

const unsigned char *lut_group_codes(void *h, int m) {
    LutGroup *g = (LutGroup *)h;
    return (g && m >= 0 && m < g->M) ? g->codes[m] : NULL;
}

void lut_group_free(void *h) {
    LutGroup *g = (LutGroup *)h;
    if (!g) return;
    for (int m = 0; m < g->M; m++) {
        if (g->codes[m]) BN_FREE(g->codes[m]);
        if (g->yout[m]) BN_FREE(g->yout[m]);
        if (g->ytmp[m]) BN_FREE(g->ytmp[m]);
    }
    if (g->xbuf) BN_FREE(g->xbuf);
    if (g->Tbuf) BN_FREE(g->Tbuf);
    BN_FREE(g);
}

int lut_group_rows(void *h, int m) {
    LutGroup *g = (LutGroup *)h;
    return (g && m >= 0 && m < g->M) ? g->rows[m] : -1;
}
int lut_group_ntiles(void *h) { return h ? ((LutGroup *)h)->ntiles : -1; }
long long lut_group_code_bytes(void *h) { return h ? ((LutGroup *)h)->code_bytes : 0; }

float *lut_group_y(void *h, int m) {
    LutGroup *g = (LutGroup *)h;
    return (g && m >= 0 && m < g->M) ? g->yout[m] : NULL;
}

void lut_group_fwd_b1(void *h, const float *x) {
    LutGroup *g = (LutGroup *)h;
    int blk_total = g->ntiles * g->T;
    int k = g->k;
    float *xp = g->xbuf;
    int nfull = g->K / k;
    for (int b = 0; b < blk_total; b++) {
        float *dst = xp + (size_t)b * k;
        if (b < nfull) {
            memcpy(dst, x + (size_t)b * k, (size_t)k * sizeof(float));
        } else {
            for (int s = 0; s < k; s++) {
                int col = b * k + s;
                dst[s] = (col < g->K) ? x[col] : 0.0f;
            }
        }
    }
    Group gr;
    gr.M = g->M;
    for (int m = 0; m < g->M; m++) { gr.rows[m] = g->rows[m]; gr.codes[m] = g->codes[m]; gr.y[m] = g->yout[m]; }
    lut_tern_k5_t8(&gr, k, g->ntiles, xp, g->Tbuf);
}

void lut_group_reserve(void *h, int S) {
    LutGroup *g = (LutGroup *)h;
    if (!g || S <= g->s_cap) return;
    for (int m = 0; m < g->M; m++) {
        BN_FREE(g->yout[m]);
        g->yout[m] = (float *)xalloc((size_t)g->rows[m] * S * sizeof(float) + 64);
    }
    g->s_cap = S;
}

void lut_group_fwd_b8(void *h, const float *x, int S) {
    LutGroup *g = (LutGroup *)h;
    if (g->mode != 1) return;
    lut_group_reserve(g, S);
    if (S < 1) return;
    int blk_total = g->ntiles * g->T;
    int k = g->k;
    float *xv = g->xbuf;
    Group gr;
    gr.M = g->M;
    for (int m = 0; m < g->M; m++) { gr.rows[m] = g->rows[m]; gr.codes[m] = g->codes[m]; gr.y[m] = g->ytmp[m]; }
    for (int s0 = 0; s0 < S; s0 += 8) {
        int nb = (S - s0 < 8) ? (S - s0) : 8;
        for (int b = 0; b < blk_total; b++) {
            int base_col = b * k;
            for (int s = 0; s < k; s++) {
                int col = base_col + s;
                float *dst = xv + ((size_t)b * k + s) * 8;
                if (col < g->K) {
                    for (int t = 0; t < nb; t++) dst[t] = x[(size_t)(s0 + t) * g->K + col];
                    for (int t = nb; t < 8; t++) dst[t] = 0.0f;
                } else {
                    memset(dst, 0, 8 * sizeof(float));
                }
            }
        }
        lut_tern_b8_k4_t4(&gr, k, g->ntiles, xv, g->Tbuf);
        for (int m = 0; m < g->M; m++) {
            int rows = g->rows[m];
            const float *src = g->ytmp[m];
            float *dst = g->yout[m];
            for (int t = 0; t < nb; t++) {
                float *drow = dst + (size_t)(s0 + t) * rows;
                for (int r = 0; r < rows; r++) drow[r] = src[(size_t)r * 8 + t];
            }
        }
    }
}

// =====================================================================
// Round 8: OpenMP LUT kernels (b1 row-parallel, b8 chunk-parallel)
// =====================================================================
static int clamp_threads(int nthreads) {
    int nt = nthreads < 1 ? 1 : nthreads;
    if (nt > 64) nt = 64;
#ifdef _OPENMP
    int mx = omp_get_max_threads();
    if (nt > mx) nt = mx;
#else
    nt = 1;
#endif
    return nt;
}

static inline void split_range(int n, int tid, int nth, int *r0, int *r1) {
    *r0 = (int)((long long)n * tid / nth);
    *r1 = (int)((long long)n * (tid + 1) / nth);
}

int bitnet_omp_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

// Pack x into k-trit blocks (padded). Caller ensures no concurrent use of g->xbuf.
static void lut_b1_pack(const LutGroup *g, const float *x) {
    int blk_total = g->ntiles * g->T;
    int k = g->k;
    float *xp = g->xbuf;
    int nfull = g->K / k;
    for (int b = 0; b < blk_total; b++) {
        float *dst = xp + (size_t)b * k;
        if (b < nfull) {
            memcpy(dst, x + (size_t)b * k, (size_t)k * sizeof(float));
        } else {
            for (int s = 0; s < k; s++) {
                int col = b * k + s;
                dst[s] = (col < g->K) ? x[col] : 0.0f;
            }
        }
    }
}

// Row range [r0[m], r1[m]) of every matrix in the group, all tiles; Tbuf is 8*243 floats.
// First tile stores, later tiles accumulate (so the caller need not pre-zero yout).
static void lut_b1_range(const LutGroup *g, int tid, int nth, float *Tbuf) {
    int k = g->k;
    const float *xp = g->xbuf;
    int r0[3], r1[3];
    for (int m = 0; m < g->M; m++) split_range(g->rows[m], tid, nth, &r0[m], &r1[m]);
    for (int tile = 0; tile < g->ntiles; tile++) {
        for (int t = 0; t < 8; t++)
            build_table3(k, xp + (size_t)(tile * 8 + t) * k, Tbuf + (size_t)t * 243);
        const float *tb = Tbuf;
        int first = (tile == 0);
        for (int m = 0; m < g->M; m++) {
            int rows = g->rows[m];
            const uint8_t *base = g->codes[m] + (size_t)tile * rows * 8;
            float *ym = g->yout[m];
            if (first) {
                for (int i = r0[m]; i < r1[m]; i++) {
                    uint64_t w;
                    memcpy(&w, base + (size_t)i * 8, 8);
                    ym[i] = SUM8_U8(w, tb, 243);
                }
            } else {
                for (int i = r0[m]; i < r1[m]; i++) {
                    uint64_t w;
                    memcpy(&w, base + (size_t)i * 8, 8);
                    ym[i] += SUM8_U8(w, tb, 243);
                }
            }
        }
    }
}

// One B=1 row: 8 table lookups summed in the SUM8_U8 order (bit-exact).
static inline float lut_row8(const float *p0, const float *p1, const float *p2, const float *p3,
                             const float *p4, const float *p5, const float *p6, const float *p7,
                             uint64_t w) {
    return ((p0[w & 255u] + p1[(w >> 8) & 255u]) + (p2[(w >> 16) & 255u] + p3[(w >> 24) & 255u])) +
           ((p4[(w >> 32) & 255u] + p5[(w >> 40) & 255u]) + (p6[(w >> 48) & 255u] + p7[w >> 56]));
}

// Round 10: 4-row unrolled variant of lut_b1_range. Same row partition, same tile
// accumulation and the same summation tree as SUM8_U8 (bit-exact); the eight table
// base pointers are hoisted out of the row loop.
static void lut_b1_range_unroll(const LutGroup *g, int tid, int nth, float *Tbuf) {
    int k = g->k;
    const float *xp = g->xbuf;
    int r0[3], r1[3];
    for (int m = 0; m < g->M; m++) split_range(g->rows[m], tid, nth, &r0[m], &r1[m]);
    for (int tile = 0; tile < g->ntiles; tile++) {
        for (int t = 0; t < 8; t++)
            build_table3(k, xp + (size_t)(tile * 8 + t) * k, Tbuf + (size_t)t * 243);
        const float *p0 = Tbuf, *p1 = Tbuf + 243, *p2 = Tbuf + 2 * 243, *p3 = Tbuf + 3 * 243;
        const float *p4 = Tbuf + 4 * 243, *p5 = Tbuf + 5 * 243, *p6 = Tbuf + 6 * 243, *p7 = Tbuf + 7 * 243;
        int first = (tile == 0);
        for (int m = 0; m < g->M; m++) {
            int rows = g->rows[m];
            const uint8_t *base = g->codes[m] + (size_t)tile * rows * 8;
            float *ym = g->yout[m];
            int i = r0[m], i1 = r1[m];
            for (; i + 4 <= i1; i += 4) {
                uint64_t w0, w1, w2, w3;
                memcpy(&w0, base + (size_t)(i + 0) * 8, 8);
                memcpy(&w1, base + (size_t)(i + 1) * 8, 8);
                memcpy(&w2, base + (size_t)(i + 2) * 8, 8);
                memcpy(&w3, base + (size_t)(i + 3) * 8, 8);
                float s0 = lut_row8(p0, p1, p2, p3, p4, p5, p6, p7, w0);
                float s1 = lut_row8(p0, p1, p2, p3, p4, p5, p6, p7, w1);
                float s2 = lut_row8(p0, p1, p2, p3, p4, p5, p6, p7, w2);
                float s3 = lut_row8(p0, p1, p2, p3, p4, p5, p6, p7, w3);
                if (first) { ym[i] = s0; ym[i + 1] = s1; ym[i + 2] = s2; ym[i + 3] = s3; }
                else { ym[i] += s0; ym[i + 1] += s1; ym[i + 2] += s2; ym[i + 3] += s3; }
            }
            for (; i < i1; i++) {
                uint64_t w;
                memcpy(&w, base + (size_t)i * 8, 8);
                float s = SUM8_U8(w, Tbuf, 243);
                if (first) ym[i] = s; else ym[i] += s;
            }
        }
    }
}

static void lut_b1_scale(LutGroup *g, const float *scales, int tid, int nth) {
    if (!scales) return;
    for (int m = 0; m < g->M; m++) {
        int r0, r1;
        split_range(g->rows[m], tid, nth, &r0, &r1);
        float s = scales[m];
        float *ym = g->yout[m];
        for (int i = r0; i < r1; i++) ym[i] *= s;
    }
}

void lut_group_fwd_b1_mt(void *h, const float *x, const float *scales, int nthreads) {
    LutGroup *g = (LutGroup *)h;
    if (!g || g->mode != 0) return;
    lut_b1_pack(g, x);
    int nt = clamp_threads(nthreads);
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        float *Tbuf = (float *)BN_ALLOC((size_t)8 * 243 * sizeof(float) + 64);
        lut_b1_range(g, tid, nth, Tbuf);
        lut_b1_scale(g, scales, tid, nth);
        BN_FREE(Tbuf);
    }
}

typedef struct {
    float *xv;
    float *Tbuf;
    float *ytmp[3];
} B8Scratch;

static void b8_one_chunk(LutGroup *g, int s0, int nb, const float *x, B8Scratch *s) {
    int blk_total = g->ntiles * g->T;
    int k = g->k;
    for (int b = 0; b < blk_total; b++) {
        int base_col = b * k;
        for (int j = 0; j < k; j++) {
            int col = base_col + j;
            float *dst = s->xv + ((size_t)b * k + j) * 8;
            if (col < g->K) {
                for (int t = 0; t < nb; t++) dst[t] = x[(size_t)(s0 + t) * g->K + col];
                for (int t = nb; t < 8; t++) dst[t] = 0.0f;
            } else {
                memset(dst, 0, 8 * sizeof(float));
            }
        }
    }
    Group gr;
    gr.M = g->M;
    for (int m = 0; m < g->M; m++) {
        gr.rows[m] = g->rows[m];
        gr.codes[m] = g->codes[m];
        gr.y[m] = s->ytmp[m];
    }
    lut_tern_b8_k4_t4(&gr, k, g->ntiles, s->xv, s->Tbuf);
}

void lut_group_fwd_b8_mt(void *h, const float *x, int S, const float *scales, int nthreads) {
    LutGroup *g = (LutGroup *)h;
    if (!g || g->mode != 1 || S < 1) return;
    lut_group_reserve(g, S);
    int nt = clamp_threads(nthreads);
    int nchunks = (S + 7) / 8;
    size_t xneed = (size_t)g->ntiles * g->T * g->k * 8;
    size_t tneed = (size_t)g->T * 81 * 8;
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        B8Scratch sc;
        sc.xv = (float *)BN_ALLOC(xneed * sizeof(float) + 64);
        sc.Tbuf = (float *)BN_ALLOC(tneed * sizeof(float) + 64);
        for (int m = 0; m < g->M; m++)
            sc.ytmp[m] = (float *)BN_ALLOC((size_t)g->rows[m] * 8 * sizeof(float) + 64);
#pragma omp for schedule(dynamic, 1)
        for (int c = 0; c < nchunks; c++) {
            int s0 = c * 8;
            int nb = (S - s0 < 8) ? (S - s0) : 8;
            b8_one_chunk(g, s0, nb, x, &sc);
            for (int m = 0; m < g->M; m++) {
                int rows = g->rows[m];
                const float *src = sc.ytmp[m];
                float *dst = g->yout[m];
                float sco = scales ? scales[m] : 1.0f;
                for (int t = 0; t < nb; t++) {
                    float *drow = dst + (size_t)(s0 + t) * rows;
                    for (int r = 0; r < rows; r++) drow[r] = src[(size_t)r * 8 + t] * sco;
                }
            }
        }
        BN_FREE(sc.xv);
        BN_FREE(sc.Tbuf);
        for (int m = 0; m < g->M; m++) BN_FREE(sc.ytmp[m]);
    }
}

// =====================================================================
// Round 9: shared b8 row-task kernel (mode 1: k=4, T=4, S=81) + row-parallel
// small-batch wrapper (B<=8) for batched decode.
// =====================================================================
// codes_tile already assumed row-major [tile][row][4]; xv_chunk is pre-packed
// [blk_total][k][8]. Processes combined group rows [r0, r1) for one 8-token chunk
// (tokens s0..s0+nb-1), writing yout[m][(s0+t)*rows[m]+i] * scales[m].
static void b8_chunk_rows(const LutGroup *g, const float *xv_chunk, int nb, int s0,
                          int r0, int r1, float *Tbuf, float *ytmp, const float *scales) {
    // mode 1 only: k=4, T=4, S=81 (literals so the code word load stays 4 bytes)
    int rowoff[3], total = 0;
    for (int m = 0; m < g->M; m++) { rowoff[m] = total; total += g->rows[m]; }
    int nloc = r1 - r0;
    memset(ytmp, 0, (size_t)nloc * 8 * sizeof(float));
    for (int tile = 0; tile < g->ntiles; tile++) {
        for (int t = 0; t < 4; t++)
            build_b8_3(4, xv_chunk + (size_t)(tile * 4 + t) * 32, Tbuf + (size_t)t * 81 * 8);
        const float *tb = Tbuf;
        for (int m = 0; m < g->M; m++) {
            int rows = g->rows[m];
            int a = r0 - rowoff[m]; if (a < 0) a = 0;
            int b = r1 - rowoff[m]; if (b > rows) b = rows;
            if (a >= b) continue;
            const uint8_t *base = g->codes[m] + (size_t)tile * rows * 4;
            float *yp = ytmp + (size_t)(rowoff[m] + a - r0) * 8;
            for (int i = a; i < b; i++, yp += 8) {
                uint32_t w; memcpy(&w, base + (size_t)i * 4, 4);
                __m256 s = _mm256_load_ps(tb + (size_t)(0 * 81 + (w & 255u)) * 8);
                s = _mm256_add_ps(s, _mm256_load_ps(tb + (size_t)(1 * 81 + ((w >> 8) & 255u)) * 8));
                s = _mm256_add_ps(s, _mm256_load_ps(tb + (size_t)(2 * 81 + ((w >> 16) & 255u)) * 8));
                s = _mm256_add_ps(s, _mm256_load_ps(tb + (size_t)(3 * 81 + (w >> 24)) * 8));
                _mm256_store_ps(yp, _mm256_add_ps(_mm256_load_ps(yp), s));
            }
        }
    }
    for (int m = 0; m < g->M; m++) {
        int rows = g->rows[m];
        int a = r0 - rowoff[m]; if (a < 0) a = 0;
        int b = r1 - rowoff[m]; if (b > rows) b = rows;
        if (a >= b) continue;
        __m256 vs = _mm256_set1_ps(scales ? scales[m] : 1.0f);
        for (int i = a; i < b; i++) {
            __m256 v = _mm256_mul_ps(_mm256_load_ps(ytmp + (size_t)(rowoff[m] + i - r0) * 8), vs);
            float lane[8] __attribute__((aligned(32)));
            _mm256_store_ps(lane, v);
            for (int t = 0; t < nb; t++)
                g->yout[m][(size_t)(s0 + t) * rows + i] = lane[t];
        }
    }
}

// =====================================================================
// Round 10: 4-lane (__m128) k4/T4 LUT for B<=4. Same code layout and table
// accumulation order as the 8-lane path, so results are bit-exact per lane.
// =====================================================================
static void build_b4_3(int k, const float *xvec, float *T) {
    _mm_store_ps(T, _mm_setzero_ps());
    int size = 1;
    for (int s = 0; s < k; s++) {
        __m128 v = _mm_load_ps(xvec + (size_t)s * 4);
        for (int q = 0; q < size; q++) {
            __m128 b = _mm_load_ps(T + (size_t)q * 4);
            _mm_store_ps(T + (size_t)(q + size) * 4, _mm_add_ps(b, v));
            _mm_store_ps(T + (size_t)(q + 2 * size) * 4, _mm_sub_ps(b, v));
        }
        size *= 3;
    }
}

// Mirror of b8_chunk_rows for lanes=4: processes combined group rows [r0, r1) for
// tokens 0..nb-1 (nb<=4), writes yout[m][t*rows[m]+i] * scales[m].
static void b4_chunk_rows(const LutGroup *g, const float *xv_chunk, int nb, int s0,
                          int r0, int r1, float *Tbuf, float *ytmp, const float *scales) {
    int rowoff[3], total = 0;
    for (int m = 0; m < g->M; m++) { rowoff[m] = total; total += g->rows[m]; }
    int nloc = r1 - r0;
    memset(ytmp, 0, (size_t)nloc * 4 * sizeof(float));
    for (int tile = 0; tile < g->ntiles; tile++) {
        for (int t = 0; t < 4; t++)
            build_b4_3(4, xv_chunk + (size_t)(tile * 4 + t) * 16, Tbuf + (size_t)t * 81 * 4);
        const float *tb = Tbuf;
        for (int m = 0; m < g->M; m++) {
            int rows = g->rows[m];
            int a = r0 - rowoff[m]; if (a < 0) a = 0;
            int b = r1 - rowoff[m]; if (b > rows) b = rows;
            if (a >= b) continue;
            const uint8_t *base = g->codes[m] + (size_t)tile * rows * 4;
            float *yp = ytmp + (size_t)(rowoff[m] + a - r0) * 4;
            for (int i = a; i < b; i++, yp += 4) {
                uint32_t w; memcpy(&w, base + (size_t)i * 4, 4);
                __m128 s = _mm_load_ps(tb + (size_t)(0 * 81 + (w & 255u)) * 4);
                s = _mm_add_ps(s, _mm_load_ps(tb + (size_t)(1 * 81 + ((w >> 8) & 255u)) * 4));
                s = _mm_add_ps(s, _mm_load_ps(tb + (size_t)(2 * 81 + ((w >> 16) & 255u)) * 4));
                s = _mm_add_ps(s, _mm_load_ps(tb + (size_t)(3 * 81 + (w >> 24)) * 4));
                _mm_store_ps(yp, _mm_add_ps(_mm_load_ps(yp), s));
            }
        }
    }
    for (int m = 0; m < g->M; m++) {
        int rows = g->rows[m];
        int a = r0 - rowoff[m]; if (a < 0) a = 0;
        int b = r1 - rowoff[m]; if (b > rows) b = rows;
        if (a >= b) continue;
        __m128 vs = _mm_set1_ps(scales ? scales[m] : 1.0f);
        for (int i = a; i < b; i++) {
            __m128 v = _mm_mul_ps(_mm_load_ps(ytmp + (size_t)(rowoff[m] + i - r0) * 4), vs);
            float lane[4] __attribute__((aligned(16)));
            _mm_store_ps(lane, v);
            for (int t = 0; t < nb; t++)
                g->yout[m][(size_t)(s0 + t) * rows + i] = lane[t];
        }
    }
}

// Pack x[0..B-1][K] into xv[blk][k][lanes] for blocks [bl0, bl1); lanes in {4, 8}.
static void pack_xv_lanes(const float *x, int K, int B, int k, int lanes,
                          float *xv, int bl0, int bl1) {
    for (int bl = bl0; bl < bl1; bl++) {
        int base_col = bl * k;
        for (int j = 0; j < k; j++) {
            int col = base_col + j;
            float *dst = xv + ((size_t)bl * k + j) * lanes;
            if (col < K) {
                for (int t = 0; t < B; t++) dst[t] = x[(size_t)t * K + col];
                for (int t = B; t < lanes; t++) dst[t] = 0.0f;
            } else {
                memset(dst, 0, (size_t)lanes * sizeof(float));
            }
        }
    }
}

void lut_group_fwd_b8_rows_mt(void *h, const float *x, int S, const float *scales, int nthreads) {
    LutGroup *g = (LutGroup *)h;
    if (!g || g->mode != 1 || S < 1) return;
    lut_group_reserve(g, S);
    int nt = clamp_threads(nthreads);
    int blk_total = g->ntiles * g->T, k = g->k, K = g->K;
    int total = 0, max_rows = 0;
    for (int m = 0; m < g->M; m++) {
        total += g->rows[m];
        if (g->rows[m] > max_rows) max_rows = g->rows[m];
    }
    float *xv = (float *)xalloc((size_t)blk_total * k * 8 * sizeof(float) + 64);
    int nchunks = (S + 7) / 8;
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        float *Tbuf = (float *)BN_ALLOC((size_t)4 * 81 * 8 * sizeof(float) + 64);
        float *ytmp = (float *)BN_ALLOC((size_t)total * 8 * sizeof(float) + 64);
        int r0, r1;
        split_range(total, tid, nth, &r0, &r1);
        for (int c = 0; c < nchunks; c++) {
            int s0 = c * 8, nb = (S - s0 < 8) ? (S - s0) : 8;
#pragma omp for schedule(static)
            for (int b = 0; b < blk_total; b++) {
                int base_col = b * k;
                for (int j = 0; j < k; j++) {
                    int col = base_col + j;
                    float *dst = xv + ((size_t)b * k + j) * 8;
                    if (col < K) {
                        for (int t = 0; t < nb; t++) dst[t] = x[(size_t)(s0 + t) * K + col];
                        for (int t = nb; t < 8; t++) dst[t] = 0.0f;
                    } else {
                        memset(dst, 0, 8 * sizeof(float));
                    }
                }
            }
            if (r0 < r1) b8_chunk_rows(g, xv, nb, s0, r0, r1, Tbuf, ytmp, scales);
#pragma omp barrier
        }
        BN_FREE(Tbuf);
        BN_FREE(ytmp);
    }
    BN_FREE(xv);
}

// =====================================================================
// Round 8: AVX2 ops (norms, ReLU^2*up, residual, BF16 helpers)
// =====================================================================
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline float bf16_to_f32_scalar(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// fp32 -> bf16 (round-to-nearest-even) -> fp32, one row.
static void round_bf16_row(const float *x, float *out, int n) {
    for (int i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &x[i], 4);
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        u &= 0xFFFF0000u;
        memcpy(&out[i], &u, 4);
    }
}

void rmsnorm_f32(const float *x, const float *w, float *y, int n, float eps, int nthreads) {
    (void)nthreads;
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256 a = _mm256_loadu_ps(x + i);
        __m256 b = _mm256_loadu_ps(x + i + 8);
        __m256 c = _mm256_loadu_ps(x + i + 16);
        __m256 d = _mm256_loadu_ps(x + i + 24);
        s0 = _mm256_fmadd_ps(a, a, s0);
        s1 = _mm256_fmadd_ps(b, b, s1);
        s2 = _mm256_fmadd_ps(c, c, s2);
        s3 = _mm256_fmadd_ps(d, d, s3);
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    for (; i + 8 <= n; i += 8) {
        __m256 a = _mm256_loadu_ps(x + i);
        s = _mm256_fmadd_ps(a, a, s);
    }
    float ss = hsum256_ps(s);
    for (; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    __m256 vi = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 a = _mm256_loadu_ps(x + i);
        __m256 ww = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(ww, _mm256_mul_ps(a, vi)));
    }
    for (; i < n; i++) y[i] = w[i] * (x[i] * inv);
}

void rmsnorm_rows_f32(const float *x, const float *w, float *y, int S, int n, float eps, int nthreads) {
    int nt = clamp_threads(nthreads);
    if (nt <= 1 || S < 2) {
        for (int s = 0; s < S; s++) rmsnorm_f32(x + (size_t)s * n, w, y + (size_t)s * n, n, eps, 1);
        return;
    }
#pragma omp parallel for schedule(static) num_threads(nt)
    for (int s = 0; s < S; s++) rmsnorm_f32(x + (size_t)s * n, w, y + (size_t)s * n, n, eps, 1);
}

void relu2_subnorm_f32(const float *gate, const float *up, const float *w, const int *jk,
                       int n_act, int n_out, int denom, float eps, float *out, int nthreads) {
    (void)nthreads;
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    const float zero = 0.0f;
    __m256 vz = _mm256_setzero_ps();
    // gate/up hold n_act activations (== denom in the full model, len(K) when compiled);
    // the sub-norm denominator stays the original 6912 (denom); n_out == n_act (jk==NULL)
    // or len(J) (jk!=NULL).
    int nact = n_act;
    int i = 0;
    for (; i + 32 <= nact; i += 32) {
        __m256 g, u, a;
#define RELU2_STEP(off, acc)                                     \
    g = _mm256_loadu_ps(gate + i + off);                         \
    u = _mm256_loadu_ps(up + i + off);                           \
    g = _mm256_max_ps(g, vz);                                    \
    a = _mm256_mul_ps(_mm256_mul_ps(g, g), u);                   \
    _mm256_storeu_ps(out + i + off, a);                          \
    acc = _mm256_fmadd_ps(a, a, acc);
        RELU2_STEP(0, s0)
        RELU2_STEP(8, s1)
        RELU2_STEP(16, s2)
        RELU2_STEP(24, s3)
#undef RELU2_STEP
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    for (; i + 8 <= nact; i += 8) {
        __m256 g = _mm256_max_ps(_mm256_loadu_ps(gate + i), vz);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 a = _mm256_mul_ps(_mm256_mul_ps(g, g), u);
        _mm256_storeu_ps(out + i, a);
        s = _mm256_fmadd_ps(a, a, s);
    }
    float ss = hsum256_ps(s);
    for (; i < nact; i++) {
        float g = gate[i] > zero ? gate[i] : zero;
        float a = g * g * up[i];
        out[i] = a;
        ss += a * a;
    }
    float inv = 1.0f / sqrtf(ss / (float)denom + eps);
    if (jk == NULL) {
        for (int k = 0; k < n_out; k++) out[k] = w[k] * (out[k] * inv);
    } else {
        // jk is strictly increasing with jk[k] >= k, so the in-place gather is safe.
        for (int k = 0; k < n_out; k++) {
            int j = jk[k];
            out[k] = w[k] * (out[j] * inv);
        }
    }
}

void add_inplace_f32(float *h, const float *d, int n, int nthreads) {
    (void)nthreads;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(h + i, _mm256_add_ps(_mm256_loadu_ps(h + i), _mm256_loadu_ps(d + i)));
        _mm256_storeu_ps(h + i + 8, _mm256_add_ps(_mm256_loadu_ps(h + i + 8), _mm256_loadu_ps(d + i + 8)));
    }
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(h + i, _mm256_add_ps(_mm256_loadu_ps(h + i), _mm256_loadu_ps(d + i)));
    for (; i < n; i++) h[i] += d[i];
}

// Round 9: one row of ReLU^2*up + sub-norm, compacted to out[0..n_out) (tmp: n_act floats).
static void relu2_subnorm_row_packed(const float *gate, const float *up, const float *w, const int *jk,
                                     int n_act, int n_out, int denom, float eps, float *out, float *tmp) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    __m256 vz = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= n_act; i += 32) {
        __m256 g, u, a;
#define RELU2R_STEP(off, acc)                                    \
    g = _mm256_max_ps(_mm256_loadu_ps(gate + i + off), vz);      \
    u = _mm256_loadu_ps(up + i + off);                           \
    a = _mm256_mul_ps(_mm256_mul_ps(g, g), u);                   \
    _mm256_storeu_ps(tmp + i + off, a);                          \
    acc = _mm256_fmadd_ps(a, a, acc);
        RELU2R_STEP(0, s0)
        RELU2R_STEP(8, s1)
        RELU2R_STEP(16, s2)
        RELU2R_STEP(24, s3)
#undef RELU2R_STEP
    }
    __m256 s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    for (; i + 8 <= n_act; i += 8) {
        __m256 g = _mm256_max_ps(_mm256_loadu_ps(gate + i), vz);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 a = _mm256_mul_ps(_mm256_mul_ps(g, g), u);
        _mm256_storeu_ps(tmp + i, a);
        s = _mm256_fmadd_ps(a, a, s);
    }
    float ss = hsum256_ps(s);
    for (; i < n_act; i++) {
        float g = gate[i] > 0.0f ? gate[i] : 0.0f;
        float a = g * g * up[i];
        tmp[i] = a;
        ss += a * a;
    }
    float inv = 1.0f / sqrtf(ss / (float)denom + eps);
    if (jk == NULL) {
        for (int k = 0; k < n_out; k++) out[k] = w[k] * (tmp[k] * inv);
    } else {
        for (int k = 0; k < n_out; k++) out[k] = w[k] * (tmp[jk[k]] * inv);
    }
}

void relu2_subnorm_rows_f32(const float *gate, const float *up, const float *w, const int *jk,
                            int S, int n_act, int n_out, int denom, float eps, float *out,
                            int out_stride, int nthreads) {
    int nt = clamp_threads(nthreads);
    if (nt <= 1 || S < 2) {
        float *tmp = (float *)BN_ALLOC((size_t)n_act * sizeof(float) + 64);
        for (int s = 0; s < S; s++)
            relu2_subnorm_row_packed(gate + (size_t)s * n_act, up + (size_t)s * n_act, w, jk,
                                     n_act, n_out, denom, eps, out + (size_t)s * out_stride, tmp);
        BN_FREE(tmp);
        return;
    }
#pragma omp parallel num_threads(nt)
    {
        float *tmp = (float *)BN_ALLOC((size_t)n_act * sizeof(float) + 64);
#pragma omp for schedule(static)
        for (int s = 0; s < S; s++)
            relu2_subnorm_row_packed(gate + (size_t)s * n_act, up + (size_t)s * n_act, w, jk,
                                     n_act, n_out, denom, eps, out + (size_t)s * out_stride, tmp);
        BN_FREE(tmp);
    }
}

void add_rows_f32(float *h, const float *d, int S, int n, int nthreads) {
    int nt = clamp_threads(nthreads);
    if (nt <= 1 || S < 2) {
        for (int s = 0; s < S; s++) add_inplace_f32(h + (size_t)s * n, d + (size_t)s * n, n, 1);
        return;
    }
#pragma omp parallel for schedule(static) num_threads(nt)
    for (int s = 0; s < S; s++) add_inplace_f32(h + (size_t)s * n, d + (size_t)s * n, n, 1);
}

void bf16_rows_f32(const unsigned short *table, const int *rows, int nrows, int K, float *out) {
    for (int r = 0; r < nrows; r++) {
        const uint16_t *src = table + (size_t)rows[r] * K;
        float *dst = out + (size_t)r * K;
        for (int d = 0; d < K; d++) dst[d] = bf16_to_f32_scalar(src[d]);
    }
}

// =====================================================================
// Round 8: decode RoPE + GQA attention with KV cache (S=1)
// =====================================================================
static void rope_inplace(float *x, int n_heads, int hd, const float *cos, const float *sin) {
    int half = hd / 2;
    for (int h = 0; h < n_heads; h++) {
        float *p = x + (size_t)h * hd;
        for (int i = 0; i < half; i++) {
            float x0 = p[i], x1 = p[i + half];
            float c = cos[i], s = sin[i];
            p[i] = x0 * c - x1 * s;
            p[i + half] = x1 * c + x0 * s;
        }
    }
}

// Attention for heads [h0, h1) after RoPE + KV append; sc/pr are L-float scratch.
static void attn_heads_range(const float *q, const float *kcache, const float *vcache, int L,
                             int n_kv, int hd, float scale, float *out, float *sc, float *pr,
                             int h0, int h1, int gqa) {
    for (int h = h0; h < h1; h++) {
        int g = h / gqa;
        const float *qh = q + (size_t)h * hd;
        float mx = -1e30f;
        for (int l = 0; l < L; l++) {
            const float *kh = kcache + ((size_t)l * n_kv + g) * hd;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            int d = 0;
            for (; d + 32 <= hd; d += 32) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(kh + d), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8), _mm256_loadu_ps(kh + d + 8), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 16), _mm256_loadu_ps(kh + d + 16), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 24), _mm256_loadu_ps(kh + d + 24), a3);
            }
            for (; d + 8 <= hd; d += 8)
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(kh + d), a0);
            float dot = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
            for (; d < hd; d++) dot += qh[d] * kh[d];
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
            const float *vh = vcache + ((size_t)l * n_kv + g) * hd;
            int d = 0;
            for (; d + 8 <= hd; d += 8) {
                __m256 acc = _mm256_loadu_ps(oh + d);
                acc = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vh + d), acc);
                _mm256_storeu_ps(oh + d, acc);
            }
            for (; d < hd; d++) oh[d] += p * vh[d];
        }
    }
}

// RoPE + KV append, serial (used inside the fused token step where all but one thread wait).
static void attn_decode_serial(float *q, float *k, float *v, float *kcache, float *vcache, int pos,
                               const float *cos, const float *sin, float *out, int n_heads, int n_kv,
                               int hd, float scale, float *scratch) {
    rope_inplace(q, n_heads, hd, cos, sin);
    rope_inplace(k, n_kv, hd, cos, sin);
    memcpy(kcache + (size_t)pos * n_kv * hd, k, (size_t)n_kv * hd * sizeof(float));
    memcpy(vcache + (size_t)pos * n_kv * hd, v, (size_t)n_kv * hd * sizeof(float));
    int L = pos + 1;
    attn_heads_range(q, kcache, vcache, L, n_kv, hd, scale, out, scratch, scratch + L,
                     0, n_heads, n_heads / n_kv);
}

void rope_attn_decode_f32(float *q, float *k, float *v, float *kcache, float *vcache, int pos,
                          const float *cos, const float *sin, float *out, int n_heads, int n_kv,
                          int head_dim, float scale, int nthreads) {
    int hd = head_dim;
    int gqa = n_heads / n_kv;
    rope_inplace(q, n_heads, hd, cos, sin);
    rope_inplace(k, n_kv, hd, cos, sin);
    memcpy(kcache + (size_t)pos * n_kv * hd, k, (size_t)n_kv * hd * sizeof(float));
    memcpy(vcache + (size_t)pos * n_kv * hd, v, (size_t)n_kv * hd * sizeof(float));
    int L = pos + 1;
    int nt = clamp_threads(nthreads);
    long long work = (long long)n_heads * L * hd;
    if (work < 200000) nt = 1;  // tiny contexts: serial avoids fork/join
    float *scores = (float *)xalloc((size_t)nt * L * sizeof(float) + 64);
    float *probs = (float *)xalloc((size_t)nt * L * sizeof(float) + 64);
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        int h0, h1;
        split_range(n_heads, tid, nth, &h0, &h1);
        attn_heads_range(q, kcache, vcache, L, n_kv, hd, scale, out,
                         scores + (size_t)tid * L, probs + (size_t)tid * L, h0, h1, gqa);
    }
    BN_FREE(scores);
    BN_FREE(probs);
}

// =====================================================================
// Round 9: batched decode attention + causal prefill attention (GQA, RoPE)
// =====================================================================
void rope_attn_decode_batch_f32(float *q, float *k, float *v, float *kcache, float *vcache, int pos,
                                int max_len, const float *cos, const float *sin, float *out, int B,
                                int n_heads, int n_kv, int head_dim, float scale, int nthreads) {
    int hd = head_dim;
    int gqa = n_heads / n_kv;
    size_t kvstride = (size_t)n_kv * hd;
    for (int b = 0; b < B; b++) {
        rope_inplace(q + (size_t)b * n_heads * hd, n_heads, hd, cos, sin);
        rope_inplace(k + (size_t)b * kvstride, n_kv, hd, cos, sin);
        memcpy(kcache + ((size_t)b * max_len + pos) * kvstride, k + (size_t)b * kvstride,
               kvstride * sizeof(float));
        memcpy(vcache + ((size_t)b * max_len + pos) * kvstride, v + (size_t)b * kvstride,
               kvstride * sizeof(float));
    }
    int L = pos + 1;
    int nt = clamp_threads(nthreads);
    if ((long long)B * n_heads * L * hd < 200000) nt = 1;
    int tasks = B * n_heads;
    float *scores = (float *)xalloc((size_t)nt * L * sizeof(float) + 64);
    float *probs = (float *)xalloc((size_t)nt * L * sizeof(float) + 64);
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        (void)nth;
        float *sc = scores + (size_t)tid * L, *pr = probs + (size_t)tid * L;
#pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < tasks; task++) {
            int b = task / n_heads, h = task % n_heads;
            const float *kb = kcache + (size_t)b * max_len * kvstride;
            const float *vb = vcache + (size_t)b * max_len * kvstride;
            attn_heads_range(q + (size_t)b * n_heads * hd, kb, vb, L, n_kv, hd, scale,
                             out + (size_t)b * n_heads * hd, sc, pr, h, h + 1, gqa);
        }
    }
    BN_FREE(scores);
    BN_FREE(probs);
}

static void rope_rows_inplace(float *q, float *k, int S, const float *ct, const float *st,
                              int nh, int nkv, int hd, int s0, int s1) {
    for (int s = s0; s < s1; s++) {
        rope_inplace(q + (size_t)s * nh * hd, nh, hd, ct + (size_t)s * hd, st + (size_t)s * hd);
        rope_inplace(k + (size_t)s * nkv * hd, nkv, hd, ct + (size_t)s * hd, st + (size_t)s * hd);
    }
}

// One (query row s, head h) causal attention row; sc must have S floats.
static void attn_prefill_task(const float *q, const float *k, const float *v, float *out,
                              int s, int h, int nh, int nkv, int hd, float scale, float *sc) {
    int gqa = nh / nkv;
    int g = h / gqa;
    int L = s + 1;
    const float *qh = q + ((size_t)s * nh + h) * hd;
    float mx = -1e30f;
    for (int l = 0; l < L; l++) {
        const float *kh = k + ((size_t)l * nkv + g) * hd;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        int d = 0;
        for (; d + 32 <= hd; d += 32) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), _mm256_loadu_ps(kh + d), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8), _mm256_loadu_ps(kh + d + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 16), _mm256_loadu_ps(kh + d + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 24), _mm256_loadu_ps(kh + d + 24), a3);
        }
        float dot = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        for (; d < hd; d++) dot += qh[d] * kh[d];
        dot *= scale;
        sc[l] = dot;
        if (dot > mx) mx = dot;
    }
    float sum = 0.0f;
    for (int l = 0; l < L; l++) {
        float e = expf(sc[l] - mx);
        sc[l] = e;
        sum += e;
    }
    float inv = 1.0f / sum;
    float *oh = out + ((size_t)s * nh + h) * hd;
    memset(oh, 0, (size_t)hd * sizeof(float));
    for (int l = 0; l < L; l++) {
        float p = sc[l] * inv;
        __m256 vp = _mm256_set1_ps(p);
        const float *vh = v + ((size_t)l * nkv + g) * hd;
        int d = 0;
        for (; d + 8 <= hd; d += 8) {
            __m256 acc = _mm256_loadu_ps(oh + d);
            acc = _mm256_fmadd_ps(vp, _mm256_loadu_ps(vh + d), acc);
            _mm256_storeu_ps(oh + d, acc);
        }
        for (; d < hd; d++) oh[d] += p * vh[d];
    }
}

void rope_attn_prefill_f32(float *q, float *k, float *v, float *out, int S, const float *cos_tab,
                           const float *sin_tab, int n_heads, int n_kv, int head_dim, float scale,
                           int nthreads) {
    int hd = head_dim, nt = clamp_threads(nthreads);
    float *sc_all = (float *)xalloc((size_t)nt * (size_t)S * sizeof(float) + 64);
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        int s0, s1;
        split_range(S, tid, nth, &s0, &s1);
        rope_rows_inplace(q, k, S, cos_tab, sin_tab, n_heads, n_kv, hd, s0, s1);
#pragma omp barrier
        float *sc = sc_all + (size_t)tid * S;
#pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < S * n_heads; task++) {
            int s = task / n_heads, h = task % n_heads;
            attn_prefill_task(q, k, v, out, s, h, n_heads, n_kv, hd, scale, sc);
        }
    }
    BN_FREE(sc_all);
}

// =====================================================================
// Round 8: BF16 lm_head GEMV / small-batch GEMM (AVX2 + OpenMP)
// =====================================================================
// y[i0:i1] = W[i0:i1] (bf16 rows) . xb (fp32, already rounded to bf16 values, 64B aligned)
static void bf16_gemv_rows(const uint16_t *W, const float *xb, float *y, int K, int i0, int i1) {
    for (int i = i0; i < i1; i++) {
        const uint16_t *row = W + (size_t)i * K;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        int d = 0;
        for (; d + 32 <= K; d += 32) {
            __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row + d))), 16));
            __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row + d + 8))), 16));
            __m256 w2 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row + d + 16))), 16));
            __m256 w3 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row + d + 24))), 16));
            a0 = _mm256_fmadd_ps(_mm256_load_ps(xb + d), w0, a0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(xb + d + 8), w1, a1);
            a2 = _mm256_fmadd_ps(_mm256_load_ps(xb + d + 16), w2, a2);
            a3 = _mm256_fmadd_ps(_mm256_load_ps(xb + d + 24), w3, a3);
        }
        for (; d + 8 <= K; d += 8) {
            __m256 w0 = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row + d))), 16));
            a0 = _mm256_fmadd_ps(_mm256_load_ps(xb + d), w0, a0);
        }
        float s = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        for (; d < K; d++) s += xb[d] * bf16_to_f32_scalar(row[d]);
        y[i] = s;
    }
}

void bf16_gemv_f32(const unsigned short *W, const float *x, float *y, int V, int K, int nthreads) {
    float *xb = (float *)BN_ALLOC((size_t)K * sizeof(float) + 64);
    round_bf16_row(x, xb, K);
    int nt = clamp_threads(nthreads);
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        int i0, i1;
        split_range(V, tid, nth, &i0, &i1);
        bf16_gemv_rows(W, xb, y, K, i0, i1);
    }
    BN_FREE(xb);
}

void bf16_gemm_f32(const unsigned short *W, const float *X, float *Y, int S, int V, int K, int nthreads) {
    // Pad to a multiple of 8 rows with zeros so the 8-accumulator inner kernel is branchless.
    int Sp = (S + 7) & ~7;
    float *xb = (float *)BN_ALLOC((size_t)Sp * K * sizeof(float) + 64);
    round_bf16_row(X, xb, S * K);
    memset(xb + (size_t)S * K, 0, (size_t)(Sp - S) * K * sizeof(float));
    int nt = clamp_threads(nthreads);
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (int i = 0; i < V; i++) {
        const uint16_t *row = W + (size_t)i * K;
        for (int s0 = 0; s0 < S; s0 += 8) {
            int nb = (S - s0 < 8) ? (S - s0) : 8;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            __m256 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            const float *x0 = xb + (size_t)(s0 + 0) * K;
            const float *x1 = xb + (size_t)(s0 + 1) * K;
            const float *x2 = xb + (size_t)(s0 + 2) * K;
            const float *x3 = xb + (size_t)(s0 + 3) * K;
            const float *x4 = xb + (size_t)(s0 + 4) * K;
            const float *x5 = xb + (size_t)(s0 + 5) * K;
            const float *x6 = xb + (size_t)(s0 + 6) * K;
            const float *x7 = xb + (size_t)(s0 + 7) * K;
            int d = 0;
            for (; d + 8 <= K; d += 8) {
                __m256 w = _mm256_castsi256_ps(_mm256_slli_epi32(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row + d))), 16));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + d), w, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + d), w, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + d), w, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + d), w, a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(x4 + d), w, a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(x5 + d), w, a5);
                a6 = _mm256_fmadd_ps(_mm256_loadu_ps(x6 + d), w, a6);
                a7 = _mm256_fmadd_ps(_mm256_loadu_ps(x7 + d), w, a7);
            }
            float acc[8] = {hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3),
                            hsum256_ps(a4), hsum256_ps(a5), hsum256_ps(a6), hsum256_ps(a7)};
            for (; d < K; d++) {
                float wv = bf16_to_f32_scalar(row[d]);
                acc[0] += x0[d] * wv; acc[1] += x1[d] * wv; acc[2] += x2[d] * wv; acc[3] += x3[d] * wv;
                acc[4] += x4[d] * wv; acc[5] += x5[d] * wv; acc[6] += x6[d] * wv; acc[7] += x7[d] * wv;
            }
            for (int t = 0; t < nb; t++) Y[(size_t)(s0 + t) * V + i] = acc[t];
        }
    }
    BN_FREE(xb);
}

// =====================================================================
// Round 8: fused single-token decode step - all 30 layers + optional final
// norm + BF16 lm_head inside ONE OpenMP parallel region (one wake-up/token).
// =====================================================================
// BitnetLayer and the bitnet_decode_step prototype live in 01_bitnet.h.

void bitnet_decode_step(const BitnetLayer *layers, int n_layers, float *h, int pos,
                        const float *cos, const float *sin, float *x, float *xff,
                        float *attn_out, float *attn_scratch, int hidden, int inter,
                        int n_heads, int n_kv, int head_dim, float eps,
                        const float *final_norm, const unsigned short *W, int V, float *logits,
                        int nthreads, int do_lm_head) {
    int nt = clamp_threads(nthreads);
    float scale = 1.0f / sqrtf((float)head_dim);
    float *xb = (float *)BN_ALLOC((size_t)hidden * sizeof(float) + 64);
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        float *Tbuf = (float *)BN_ALLOC((size_t)8 * 243 * sizeof(float) + 64);
        for (int li = 0; li < n_layers; li++) {
            const BitnetLayer *ly = &layers[li];
            LutGroup *qkv = (LutGroup *)ly->qkv_h;
            LutGroup *og = (LutGroup *)ly->o_h;
            LutGroup *gu = (LutGroup *)ly->gu_h;
            LutGroup *dg = (LutGroup *)ly->down_h;
#pragma omp single
            {
                rmsnorm_f32(h, ly->in_norm, x, hidden, eps, 1);
                lut_b1_pack(qkv, x);
            }
            lut_b1_range(qkv, tid, nth, Tbuf);
            lut_b1_scale(qkv, ly->sc_qkv, tid, nth);
#pragma omp barrier
#pragma omp single
            {
                attn_decode_serial(qkv->yout[0], qkv->yout[1], qkv->yout[2], ly->kcache, ly->vcache,
                                   pos, cos, sin, attn_out, n_heads, n_kv, head_dim, scale, attn_scratch);
                rmsnorm_f32(attn_out, ly->attn_norm, x, hidden, eps, 1);
                lut_b1_pack(og, x);
            }
            lut_b1_range(og, tid, nth, Tbuf);
            lut_b1_scale(og, ly->sc_o, tid, nth);
#pragma omp barrier
#pragma omp single
            {
                add_inplace_f32(h, og->yout[0], hidden, 1);
                rmsnorm_f32(h, ly->post_norm, x, hidden, eps, 1);
                lut_b1_pack(gu, x);
            }
            lut_b1_range(gu, tid, nth, Tbuf);
            lut_b1_scale(gu, ly->sc_gu, tid, nth);
#pragma omp barrier
#pragma omp single
            {
                relu2_subnorm_f32(gu->yout[0], gu->yout[1], ly->ffn_norm, ly->jk, ly->n_act, ly->n_res,
                                  inter, eps, xff, 1);
                lut_b1_pack(dg, xff);
            }
            lut_b1_range(dg, tid, nth, Tbuf);
            lut_b1_scale(dg, ly->sc_down, tid, nth);
#pragma omp barrier
#pragma omp single
            {
                add_inplace_f32(h, dg->yout[0], hidden, 1);
            }
        }
        if (do_lm_head) {
#pragma omp single
            {
                rmsnorm_f32(h, final_norm, x, hidden, eps, 1);
                round_bf16_row(x, xb, hidden);
            }
            int i0, i1;
            split_range(V, tid, nth, &i0, &i1);
            bf16_gemv_rows(W, xb, logits, hidden, i0, i1);
        }
        BN_FREE(Tbuf);
    }
    BN_FREE(xb);
}

// =====================================================================
// Round 9: fused prefill (S rows, all layers, one OpenMP parallel region)
// =====================================================================
// Pack x [S][K] into xv [nchunks][blk_total][k][8] and run the b8 LUT as
// (chunk, row-block) tasks; must be called by every thread of the parallel team.
static void prefill_b8_group(const LutGroup *g, const float *x, int S, float *xv,
                             const float *scales, int nt, float *Tbuf, float *ytmp) {
    int blk_total = g->ntiles * g->T, k = g->k, K = g->K;
    int nchunks = (S + 7) / 8;
    int total = 0;
    for (int m = 0; m < g->M; m++) total += g->rows[m];
#pragma omp for schedule(static)
    for (int c = 0; c < nchunks; c++) {
        int s0 = c * 8, nb = (S - s0 < 8) ? (S - s0) : 8;
        float *xc = xv + (size_t)c * blk_total * k * 8;
        for (int b = 0; b < blk_total; b++) {
            int base_col = b * k;
            for (int j = 0; j < k; j++) {
                int col = base_col + j;
                float *dst = xc + ((size_t)b * k + j) * 8;
                if (col < K) {
                    for (int t = 0; t < nb; t++) dst[t] = x[(size_t)(s0 + t) * K + col];
                    for (int t = nb; t < 8; t++) dst[t] = 0.0f;
                } else {
                    memset(dst, 0, 8 * sizeof(float));
                }
            }
        }
    }
    int R = (2 * nt + nchunks - 1) / nchunks;
    if (R < 1) R = 1;
    int maxR = total / 128;
    if (maxR < 1) maxR = 1;
    if (R > maxR) R = maxR;
    if (R > nt) R = nt;
    int ntasks = nchunks * R;
#pragma omp for schedule(dynamic, 1)
    for (int task = 0; task < ntasks; task++) {
        int c = task / R, rb = task % R;
        int r0 = (int)((long long)total * rb / R);
        int r1 = (int)((long long)total * (rb + 1) / R);
        int nb = (S - c * 8 < 8) ? (S - c * 8) : 8;
        b8_chunk_rows(g, xv + (size_t)c * blk_total * k * 8, nb, c * 8, r0, r1, Tbuf, ytmp, scales);
    }
}

static void q8_gemv_rows(const int8_t *Q, const float *scales, const float *xb, float *y,
                         int K, int i0, int i1);
static void bitnet_prefill_step_impl(const BitnetLayer *layers, int n_layers, float *h, int S,
                                     const float *cos_tab, const float *sin_tab, float *x, float *xff,
                                     float *attn_out, int hidden, int inter, int n_heads, int n_kv,
                                     int head_dim, float eps, const float *final_norm,
                                     const unsigned short *W, const signed char *Q, const float *scales,
                                     int V, float *logits, int nthreads, int do_lm_head, double *prof) {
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
#pragma omp parallel num_threads(nt)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        (void)nt;
        float *Tbuf = (float *)BN_ALLOC((size_t)4 * 81 * 8 * sizeof(float) + 64);
        float *ytmp = (float *)BN_ALLOC((size_t)max_rows * 8 * sizeof(float) + 64);
        float *relu_tmp = (float *)BN_ALLOC((size_t)inter * sizeof(float) + 64);
        float *sc = (float *)BN_ALLOC((size_t)S * sizeof(float) + 64);
        double tp[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }, tnow = 0.0;
#ifdef _OPENMP
        double tprev = prof ? omp_get_wtime() : 0.0;
#else
        double tprev = 0.0;
#endif
#define PMARK(idx) do { if (prof) { \
        tnow = omp_get_wtime(); tp[idx] += tnow - tprev; tprev = tnow; } } while (0)
        for (int li = 0; li < n_layers; li++) {
            const BitnetLayer *ly = &layers[li];
            LutGroup *qkv = (LutGroup *)ly->qkv_h, *og = (LutGroup *)ly->o_h;
            LutGroup *gu = (LutGroup *)ly->gu_h, *dg = (LutGroup *)ly->down_h;
            int n_act = ly->n_act, n_res = ly->n_res;
#pragma omp for schedule(static)
            for (int s = 0; s < S; s++)
                rmsnorm_f32(h + (size_t)s * hidden, ly->in_norm, x + (size_t)s * hidden, hidden, eps, 1);
            PMARK(5);
            prefill_b8_group(qkv, x, S, xv, ly->sc_qkv, nt, Tbuf, ytmp);
            PMARK(1);
            float *qy = qkv->yout[0], *ky = qkv->yout[1], *vy = qkv->yout[2];
#pragma omp for schedule(static)
            for (int s = 0; s < S; s++)
                rope_rows_inplace(qy, ky, S, cos_tab, sin_tab, n_heads, n_kv, head_dim, s, s + 1);
#pragma omp for schedule(dynamic, 1)
            for (int task = 0; task < tasks_attn; task++) {
                int s = task / n_heads, hh = task % n_heads;
                attn_prefill_task(qy, ky, vy, attn_out, s, hh, n_heads, n_kv, head_dim, scale, sc);
            }
            PMARK(2);
#pragma omp for schedule(static)
            for (int s = 0; s < S; s++)
                rmsnorm_f32(attn_out + (size_t)s * hidden, ly->attn_norm, x + (size_t)s * hidden,
                            hidden, eps, 1);
            PMARK(5);
            prefill_b8_group(og, x, S, xv, ly->sc_o, nt, Tbuf, ytmp);
            PMARK(3);
#pragma omp for schedule(static)
            for (int s = 0; s < S; s++) {
                float *hs = h + (size_t)s * hidden;
                add_inplace_f32(hs, og->yout[0] + (size_t)s * hidden, hidden, 1);
                rmsnorm_f32(hs, ly->post_norm, x + (size_t)s * hidden, hidden, eps, 1);
            }
            PMARK(5);
            prefill_b8_group(gu, x, S, xv, ly->sc_gu, nt, Tbuf, ytmp);
            PMARK(4);
#pragma omp for schedule(static)
            for (int s = 0; s < S; s++)
                relu2_subnorm_row_packed(gu->yout[0] + (size_t)s * n_act,
                                         gu->yout[1] + (size_t)s * n_act, ly->ffn_norm, ly->jk,
                                         n_act, n_res, inter, eps, xff + (size_t)s * n_res, relu_tmp);
            PMARK(5);
            prefill_b8_group(dg, xff, S, xv, ly->sc_down, nt, Tbuf, ytmp);
            PMARK(6);
#pragma omp for schedule(static)
            for (int s = 0; s < S; s++)
                add_inplace_f32(h + (size_t)s * hidden, dg->yout[0] + (size_t)s * hidden, hidden, 1);
            PMARK(5);
        }
        if (do_lm_head) {
#pragma omp single
            {
                rmsnorm_f32(h + (size_t)(S - 1) * hidden, final_norm, x, hidden, eps, 1);
                round_bf16_row(x, xb, hidden);
            }
            int i0, i1;
            split_range(V, tid, nth, &i0, &i1);
            if (Q) q8_gemv_rows((const int8_t *)Q, scales, xb, logits, hidden, i0, i1);
            else bf16_gemv_rows(W, xb, logits, hidden, i0, i1);
            if (prof) {
#pragma omp barrier
                PMARK(7);
            }
        }
        if (prof && tid == 0) for (int i = 0; i < 8; i++) prof[i] = tp[i];
#undef PMARK
        BN_FREE(Tbuf);
        BN_FREE(ytmp);
        BN_FREE(relu_tmp);
        BN_FREE(sc);
    }
    BN_FREE(xv);
    BN_FREE(xb);
}

void bitnet_prefill_step(const BitnetLayer *layers, int n_layers, float *h, int S,
                         const float *cos_tab, const float *sin_tab, float *x, float *xff,
                         float *attn_out, int hidden, int inter, int n_heads, int n_kv,
                         int head_dim, float eps, const float *final_norm,
                         const unsigned short *W, int V, float *logits, int nthreads,
                         int do_lm_head, double *prof) {
    bitnet_prefill_step_impl(layers, n_layers, h, S, cos_tab, sin_tab, x, xff, attn_out,
                             hidden, inter, n_heads, n_kv, head_dim, eps, final_norm, W, NULL, NULL,
                             V, logits, nthreads, do_lm_head, prof);
}

void bitnet_prefill_step_int8(const BitnetLayer *layers, int n_layers, float *h, int S,
                              const float *cos_tab, const float *sin_tab, float *x, float *xff,
                              float *attn_out, int hidden, int inter, int n_heads, int n_kv,
                              int head_dim, float eps, const float *final_norm,
                              const signed char *Q, const float *scales, int V, float *logits,
                              int nthreads, int do_lm_head, double *prof) {
    bitnet_prefill_step_impl(layers, n_layers, h, S, cos_tab, sin_tab, x, xff, attn_out,
                             hidden, inter, n_heads, n_kv, head_dim, eps, final_norm, NULL, Q, scales,
                             V, logits, nthreads, do_lm_head, prof);
}

// =====================================================================
// Round 9: fused batched decode (B<=8 sequences at the same pos, mode-1 LUT
// groups, KV cache [B][max_len][n_kv*hd], one OpenMP region per step)
// =====================================================================
// Row-parallel BF16 lm_head for up to 8 rows: Y[b][i] = W[i] . X[b], i in [i0,i1).
static void bf16_gemv_batch8_rows(const uint16_t *W, const float *X, float *Y, int V, int K,
                                  int B, int i0, int i1) {
    const float *x0 = X, *x1 = X + K, *x2 = X + 2 * K, *x3 = X + 3 * K;
    const float *x4 = X + 4 * K, *x5 = X + 5 * K, *x6 = X + 6 * K, *x7 = X + 7 * K;
    for (int i = i0; i < i1; i++) {
        const uint16_t *row = W + (size_t)i * K;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        __m256 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        int d = 0;
        for (; d + 8 <= K; d += 8) {
            __m256 w = _mm256_castsi256_ps(_mm256_slli_epi32(
                _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)(row + d))), 16));
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + d), w, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + d), w, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + d), w, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + d), w, a3);
            a4 = _mm256_fmadd_ps(_mm256_loadu_ps(x4 + d), w, a4);
            a5 = _mm256_fmadd_ps(_mm256_loadu_ps(x5 + d), w, a5);
            a6 = _mm256_fmadd_ps(_mm256_loadu_ps(x6 + d), w, a6);
            a7 = _mm256_fmadd_ps(_mm256_loadu_ps(x7 + d), w, a7);
        }
        float s[8] = { hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3),
                       hsum256_ps(a4), hsum256_ps(a5), hsum256_ps(a6), hsum256_ps(a7) };
        for (; d < K; d++) {
            float wv = bf16_to_f32_scalar(row[d]);
            for (int b = 0; b < B; b++) s[b] += X[(size_t)b * K + d] * wv;
        }
        for (int b = 0; b < B; b++) Y[(size_t)b * V + i] = s[b];
    }
}

// =====================================================================
// Experimental INT8 weight-only lm_head (per-row symmetric scale, AVX2)
// =====================================================================
// Q is [V][K] signed char, scales [V] fp32; y[i] = scales[i] * dot(Q[i], xb).
static inline __m256 q8x8(const int8_t *p) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)p)));
}

static void q8_gemv_rows(const int8_t *Q, const float *scales, const float *xb, float *y,
                         int K, int i0, int i1) {
    for (int i = i0; i < i1; i++) {
        const int8_t *row = Q + (size_t)i * K;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        int d = 0;
        for (; d + 32 <= K; d += 32) {
            a0 = _mm256_fmadd_ps(_mm256_load_ps(xb + d),      q8x8(row + d),      a0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(xb + d + 8),  q8x8(row + d + 8),  a1);
            a2 = _mm256_fmadd_ps(_mm256_load_ps(xb + d + 16), q8x8(row + d + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_load_ps(xb + d + 24), q8x8(row + d + 24), a3);
        }
        float s = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
        for (; d < K; d++) s += xb[d] * (float)row[d];
        y[i] = s * scales[i];
    }
}

void int8_gemv_f32(const signed char *Q, const float *scales, const float *x, float *y,
                   int V, int K, int nthreads) {
    float *xb = (float *)BN_ALLOC((size_t)K * sizeof(float) + 64);
    round_bf16_row(x, xb, K);
    int nt = clamp_threads(nthreads);
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        int i0, i1;
        split_range(V, tid, nth, &i0, &i1);
        q8_gemv_rows((const int8_t *)Q, scales, xb, y, K, i0, i1);
    }
    BN_FREE(xb);
}

void int8_gemm_f32(const signed char *Q, const float *scales, const float *X, float *Y,
                   int S, int V, int K, int nthreads) {
    int Sp = (S + 7) & ~7;
    float *xb = (float *)BN_ALLOC((size_t)Sp * K * sizeof(float) + 64);
    round_bf16_row(X, xb, S * K);
    memset(xb + (size_t)S * K, 0, (size_t)(Sp - S) * K * sizeof(float));
    int nt = clamp_threads(nthreads);
#pragma omp parallel for schedule(static) num_threads(nt) if (nt > 1)
    for (int i = 0; i < V; i++) {
        const int8_t *row = (const int8_t *)Q + (size_t)i * K;
        float sc = scales[i];
        for (int s0 = 0; s0 < S; s0 += 8) {
            int nb = (S - s0 < 8) ? (S - s0) : 8;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            __m256 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
            const float *x0 = xb + (size_t)(s0 + 0) * K;
            const float *x1 = xb + (size_t)(s0 + 1) * K;
            const float *x2 = xb + (size_t)(s0 + 2) * K;
            const float *x3 = xb + (size_t)(s0 + 3) * K;
            const float *x4 = xb + (size_t)(s0 + 4) * K;
            const float *x5 = xb + (size_t)(s0 + 5) * K;
            const float *x6 = xb + (size_t)(s0 + 6) * K;
            const float *x7 = xb + (size_t)(s0 + 7) * K;
            int d = 0;
            for (; d + 8 <= K; d += 8) {
                __m256 w = q8x8(row + d);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + d), w, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + d), w, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + d), w, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + d), w, a3);
                a4 = _mm256_fmadd_ps(_mm256_loadu_ps(x4 + d), w, a4);
                a5 = _mm256_fmadd_ps(_mm256_loadu_ps(x5 + d), w, a5);
                a6 = _mm256_fmadd_ps(_mm256_loadu_ps(x6 + d), w, a6);
                a7 = _mm256_fmadd_ps(_mm256_loadu_ps(x7 + d), w, a7);
            }
            float acc[8] = { hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3),
                             hsum256_ps(a4), hsum256_ps(a5), hsum256_ps(a6), hsum256_ps(a7) };
            for (; d < K; d++) {
                float wv = (float)row[d];
                acc[0] += x0[d] * wv; acc[1] += x1[d] * wv; acc[2] += x2[d] * wv; acc[3] += x3[d] * wv;
                acc[4] += x4[d] * wv; acc[5] += x5[d] * wv; acc[6] += x6[d] * wv; acc[7] += x7[d] * wv;
            }
            for (int t = 0; t < nb; t++) Y[(size_t)(s0 + t) * V + i] = acc[t] * sc;
        }
    }
    BN_FREE(xb);
}

static void q8_gemv_batch8_rows(const int8_t *Q, const float *scales, const float *X, float *Y,
                                int V, int K, int B, int i0, int i1) {
    const float *x0 = X, *x1 = X + K, *x2 = X + 2 * K, *x3 = X + 3 * K;
    const float *x4 = X + 4 * K, *x5 = X + 5 * K, *x6 = X + 6 * K, *x7 = X + 7 * K;
    for (int i = i0; i < i1; i++) {
        const int8_t *row = Q + (size_t)i * K;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        __m256 a4 = a0, a5 = a0, a6 = a0, a7 = a0;
        int d = 0;
        for (; d + 8 <= K; d += 8) {
            __m256 w = q8x8(row + d);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + d), w, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + d), w, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + d), w, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + d), w, a3);
            a4 = _mm256_fmadd_ps(_mm256_loadu_ps(x4 + d), w, a4);
            a5 = _mm256_fmadd_ps(_mm256_loadu_ps(x5 + d), w, a5);
            a6 = _mm256_fmadd_ps(_mm256_loadu_ps(x6 + d), w, a6);
            a7 = _mm256_fmadd_ps(_mm256_loadu_ps(x7 + d), w, a7);
        }
        float s[8] = { hsum256_ps(a0), hsum256_ps(a1), hsum256_ps(a2), hsum256_ps(a3),
                       hsum256_ps(a4), hsum256_ps(a5), hsum256_ps(a6), hsum256_ps(a7) };
        for (; d < K; d++) {
            float wv = (float)row[d];
            for (int b = 0; b < B; b++) s[b] += X[(size_t)b * K + d] * wv;
        }
        float sc = scales[i];
        for (int b = 0; b < B; b++) Y[(size_t)b * V + i] = s[b] * sc;
    }
}

void bitnet_batch_decode_step(const BitnetLayer *layers, int n_layers, float *h, int pos, int max_len,
                              int B, const float *cos, const float *sin, float *x, float *xff,
                              float *attn_out, int hidden, int inter, int n_heads, int n_kv,
                              int head_dim, float eps, const float *final_norm,
                              const unsigned short *W, int V, float *logits, int nthreads,
                              int do_lm_head, double *prof) {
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
    int L = pos + 1;
    int tasks_attn = B * n_heads;
#pragma omp parallel num_threads(nt) if (nt > 1)
    {
        int tid = 0, nth = 1;
#ifdef _OPENMP
        tid = omp_get_thread_num();
        nth = omp_get_num_threads();
#endif
        (void)nt;
        float *Tbuf = (float *)BN_ALLOC((size_t)4 * 81 * 8 * sizeof(float) + 64);
        float *ytmp = (float *)BN_ALLOC((size_t)max_rows * 8 * sizeof(float) + 64);
        float *relu_tmp = (float *)BN_ALLOC((size_t)inter * sizeof(float) + 64);
        float *scores = (float *)BN_ALLOC((size_t)L * sizeof(float) + 64);
        float *probs = (float *)BN_ALLOC((size_t)L * sizeof(float) + 64);
        int r0, r1;
        split_range(max_rows, tid, nth, &r0, &r1);  // placeholder, recomputed per group
        double tp[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }, tnow = 0.0;
#ifdef _OPENMP
        double tprev = prof ? omp_get_wtime() : 0.0;
#else
        double tprev = 0.0;
#endif
#define PMARKB(idx) do { if (prof) { \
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
            PMARKB(5);
            // ---- 2. QKV b8 LUT (row-parallel over combined rows)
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
            PMARKB(1);
            // ---- 3. RoPE + KV append
            float *qy = qkv->yout[0], *ky = qkv->yout[1], *vy = qkv->yout[2];
            size_t kvstride = (size_t)n_kv * head_dim;
#pragma omp for schedule(static)
            for (int b = 0; b < B; b++) {
                rope_inplace(qy + (size_t)b * n_heads * head_dim, n_heads, head_dim, cos, sin);
                rope_inplace(ky + (size_t)b * kvstride, n_kv, head_dim, cos, sin);
                memcpy(ly->kcache + ((size_t)b * max_len + pos) * kvstride, ky + (size_t)b * kvstride,
                       kvstride * sizeof(float));
                memcpy(ly->vcache + ((size_t)b * max_len + pos) * kvstride, vy + (size_t)b * kvstride,
                       kvstride * sizeof(float));
            }
            // ---- 4. attention (B * n_heads tasks)
            int gqa = n_heads / n_kv;
#pragma omp for schedule(dynamic, 1)
            for (int task = 0; task < tasks_attn; task++) {
                int b = task / n_heads, hh = task % n_heads;
                const float *kb = ly->kcache + (size_t)b * max_len * kvstride;
                const float *vb = ly->vcache + (size_t)b * max_len * kvstride;
                attn_heads_range(qy + (size_t)b * n_heads * head_dim, kb, vb, L, n_kv, head_dim,
                                 scale, attn_out + (size_t)b * hidden, scores, probs, hh, hh + 1, gqa);
            }
            PMARKB(2);
            // ---- 5. attn_sub_norm -> x
#pragma omp for schedule(static)
            for (int b = 0; b < B; b++)
                rmsnorm_f32(attn_out + (size_t)b * hidden, ly->attn_norm, x + (size_t)b * hidden,
                            hidden, eps, 1);
            PMARKB(5);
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
            PMARKB(3);
            // ---- 7. residual + post norm -> x
#pragma omp for schedule(static)
            for (int b = 0; b < B; b++) {
                float *hb = h + (size_t)b * hidden;
                add_inplace_f32(hb, og->yout[0] + (size_t)b * hidden, hidden, 1);
                rmsnorm_f32(hb, ly->post_norm, x + (size_t)b * hidden, hidden, eps, 1);
            }
            PMARKB(5);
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
            PMARKB(4);
            // ---- 9. ReLU^2*up + sub-norm rows -> xff [B][n_res]
#pragma omp for schedule(static)
            for (int b = 0; b < B; b++)
                relu2_subnorm_row_packed(gu->yout[0] + (size_t)b * n_act,
                                         gu->yout[1] + (size_t)b * n_act, ly->ffn_norm, ly->jk,
                                         n_act, n_res, inter, eps, xff + (size_t)b * n_res, relu_tmp);
            PMARKB(5);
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
            PMARKB(6);
            // ---- 11. residual
#pragma omp for schedule(static)
            for (int b = 0; b < B; b++)
                add_inplace_f32(h + (size_t)b * hidden, dg->yout[0] + (size_t)b * hidden, hidden, 1);
            PMARKB(5);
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
                PMARKB(7);
            }
        }
        if (prof && tid == 0) for (int i = 0; i < 8; i++) prof[i] = tp[i];
#undef PMARKB
        BN_FREE(Tbuf);
        BN_FREE(ytmp);
        BN_FREE(relu_tmp);
        BN_FREE(scores);
        BN_FREE(probs);
    }
    BN_FREE(xv);
}

// =====================================================================
// Round 9: persistent spin-barrier pool + fused decode step on the pool
// =====================================================================
#define BN_POOL_MAX 16
#define BN_TBUF_FLOATS (4 * 81 * 8)   // covers b1 tables (8*243) and b8 tables (4*81*8)
typedef void (*BnTaskFn)(void *arg, int tid, int nth);
typedef struct BnPool BnPool;
typedef struct { BnPool *pl; int tid; } BnWorkerArg;
struct BnPool {
    int max_th, active;
    BnTaskFn fn; void *arg;
#ifdef _WIN32
    volatile LONG gen, done, stop;
    volatile LONG bar_count, bar_gen;   // round 10: reusable spin barrier inside a task
    void *th[BN_POOL_MAX];
#else
    _Atomic int gen, done, stop;
    _Atomic int bar_count, bar_gen;
    pthread_t th[BN_POOL_MAX];
    int created;                        // workers actually spawned (for shutdown/cleanup)
#endif
    BnWorkerArg wa[BN_POOL_MAX];
    float *Tbuf[BN_POOL_MAX];
};
static BnPool *g_pool = NULL;

#ifdef _WIN32
static DWORD WINAPI bn_worker(LPVOID p) {
    BnWorkerArg *wa = (BnWorkerArg *)p;
    BnPool *pl = wa->pl;
    int tid = wa->tid;
    LONG seen = 0;
    for (;;) {
        LONG g;
        int spins = 0;
        while ((g = pl->gen) == seen) {
            if (pl->stop) return 0;
            // Busy-spin between decode/LUT stages (short gaps); back off to a 1 ms sleep when idle.
            if (++spins < 20000) _mm_pause();
            else if (spins < 200000) SwitchToThread();
            else Sleep(1);
        }
        seen = g;
        if (pl->stop) return 0;
        if (tid < pl->active) pl->fn(pl->arg, tid, pl->active);
        InterlockedIncrement(&pl->done);
    }
}
#else
static void *bn_worker_posix(void *p) {
    BnWorkerArg *wa = (BnWorkerArg *)p;
    BnPool *pl = wa->pl;
    int tid = wa->tid;
    int seen = 0;
    for (;;) {
        int g;
        int spins = 0;
        while ((g = atomic_load_explicit(&pl->gen, memory_order_acquire)) == seen) {
            if (atomic_load_explicit(&pl->stop, memory_order_acquire)) return NULL;
            // Same backoff as Win32: pause, yield, then a short 1 ms sleep when idle.
            if (++spins < 20000) _mm_pause();
            else if (spins < 200000) sched_yield();
            else { struct timespec ts = { 0, 1000000 }; nanosleep(&ts, NULL); }
        }
        seen = g;
        if (atomic_load_explicit(&pl->stop, memory_order_acquire)) return NULL;
        if (tid < pl->active) pl->fn(pl->arg, tid, pl->active);
        atomic_fetch_add_explicit(&pl->done, 1, memory_order_acq_rel);
    }
}
#endif

// Stop and join workers, free per-thread scratch and the pool struct (pl not in g_pool).
static void bn_pool_destroy(BnPool *pl) {
#ifdef _WIN32
    pl->stop = 1;
    MemoryBarrier();
    InterlockedIncrement(&pl->gen);
    if (pl->max_th > 1) WaitForMultipleObjects((DWORD)(pl->max_th - 1), pl->th + 1, TRUE, 5000);
    for (int i = 1; i < pl->max_th; i++) if (pl->th[i]) CloseHandle(pl->th[i]);
#else
    atomic_store_explicit(&pl->stop, 1, memory_order_release);
    atomic_fetch_add_explicit(&pl->gen, 1, memory_order_release);
    for (int i = 0; i < pl->created; i++) pthread_join(pl->th[i + 1], NULL);
#endif
    for (int i = 0; i < BN_POOL_MAX; i++) if (pl->Tbuf[i]) BN_FREE(pl->Tbuf[i]);
    free(pl);
}

int bitnet_pool_init(int max_threads) {
    if (max_threads < 1) max_threads = 1;
    if (max_threads > BN_POOL_MAX) max_threads = BN_POOL_MAX;
    if (g_pool) {
        if (g_pool->max_th >= max_threads) return 0;
        bitnet_pool_free();
    }
    BnPool *pl = (BnPool *)calloc(1, sizeof(BnPool));
    if (!pl) return -2;
#ifndef _WIN32
    atomic_init(&pl->gen, 0);
    atomic_init(&pl->done, 0);
    atomic_init(&pl->stop, 0);
    atomic_init(&pl->bar_count, 0);
    atomic_init(&pl->bar_gen, 0);
#endif
    pl->max_th = max_threads; pl->active = 1;
    for (int i = 0; i < max_threads; i++) {
        pl->Tbuf[i] = (float *)BN_ALLOC((size_t)BN_TBUF_FLOATS * sizeof(float) + 64);
        if (!pl->Tbuf[i]) {
            pl->max_th = 1;  // no workers started yet
            bn_pool_destroy(pl);
            return -3;
        }
    }
    for (int i = 1; i < max_threads; i++) {
        pl->wa[i].pl = pl; pl->wa[i].tid = i;
#ifdef _WIN32
        pl->th[i] = CreateThread(NULL, 0, bn_worker, &pl->wa[i], 0, NULL);
        if (!pl->th[i]) { pl->max_th = i; bn_pool_destroy(pl); return -4; }
#else
        if (pthread_create(&pl->th[i], NULL, bn_worker_posix, &pl->wa[i]) != 0) {
            bn_pool_destroy(pl);
            return -4;
        }
        pl->created = i;
#endif
    }
    g_pool = pl;
    return 0;
}

void bitnet_pool_free(void) {
    BnPool *pl = g_pool;
    if (!pl) return;
    g_pool = NULL;
    bn_pool_destroy(pl);
}

static void bn_pool_run(BnTaskFn fn, void *arg, int nt) {
    BnPool *pl = g_pool;
    if (nt <= 1 || !pl) { fn(arg, 0, 1); return; }
    if (nt > pl->max_th) nt = pl->max_th;
    pl->fn = fn; pl->arg = arg;
    pl->active = nt;
#ifdef _WIN32
    pl->done = 0;
    pl->bar_count = 0;
    MemoryBarrier();
    InterlockedIncrement(&pl->gen);
    fn(arg, 0, nt);
    int spins = 0;
    while (InterlockedCompareExchange(&pl->done, 0, 0) < pl->max_th - 1) {
        if (++spins < 20000) _mm_pause(); else SwitchToThread();
    }
#else
    atomic_store_explicit(&pl->done, 0, memory_order_relaxed);
    atomic_store_explicit(&pl->bar_count, 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&pl->gen, 1, memory_order_release);
    fn(arg, 0, nt);
    int spins = 0;
    while (atomic_load_explicit(&pl->done, memory_order_acquire) < pl->max_th - 1) {
        if (++spins < 20000) _mm_pause(); else sched_yield();
    }
#endif
}

// Sense-reversing spin barrier for nth participants (main thread is tid 0).
static inline void bn_pool_barrier(BnPool *pl, int tid, int nth) {
    (void)tid;
    if (!pl || nth <= 1) return;
#ifdef _WIN32
    LONG g = pl->bar_gen;
    if (InterlockedIncrement(&pl->bar_count) == nth) {
        pl->bar_count = 0;
        MemoryBarrier();
        InterlockedIncrement(&pl->bar_gen);
    } else {
        int spins = 0;
        while (pl->bar_gen == g) {
            if (++spins < 20000) _mm_pause(); else SwitchToThread();
        }
    }
#else
    int g = atomic_load_explicit(&pl->bar_gen, memory_order_acquire);
    if (atomic_fetch_add_explicit(&pl->bar_count, 1, memory_order_acq_rel) == nth - 1) {
        atomic_store_explicit(&pl->bar_count, 0, memory_order_relaxed);
        atomic_fetch_add_explicit(&pl->bar_gen, 1, memory_order_release);
    } else {
        int spins = 0;
        while (atomic_load_explicit(&pl->bar_gen, memory_order_acquire) == g) {
            if (++spins < 20000) _mm_pause(); else sched_yield();
        }
    }
#endif
}

typedef struct { const LutGroup *g; const float *scales; } BnLutArg;
// Round-9 base kernel task (A/B reference).
static void bn_task_lut_base(void *a, int tid, int nth) {
    BnLutArg *t = (BnLutArg *)a;
    BnPool *pl = g_pool;
    float *Tbuf = pl ? pl->Tbuf[tid] : NULL;
    if (!Tbuf) { Tbuf = (float *)BN_ALLOC((size_t)BN_TBUF_FLOATS * sizeof(float) + 64); }
    lut_b1_range(t->g, tid, nth, Tbuf);
    if (t->scales) lut_b1_scale((LutGroup *)t->g, t->scales, tid, nth);
    if (!pl) BN_FREE(Tbuf);
}
// Round-10 unrolled kernel task (bit-exact with the base kernel).
static void bn_task_lut_unroll(void *a, int tid, int nth) {
    BnLutArg *t = (BnLutArg *)a;
    BnPool *pl = g_pool;
    float *Tbuf = pl ? pl->Tbuf[tid] : NULL;
    if (!Tbuf) { Tbuf = (float *)BN_ALLOC((size_t)BN_TBUF_FLOATS * sizeof(float) + 64); }
    lut_b1_range_unroll(t->g, tid, nth, Tbuf);
    if (t->scales) lut_b1_scale((LutGroup *)t->g, t->scales, tid, nth);
    if (!pl) BN_FREE(Tbuf);
}
typedef struct { const uint16_t *W; const int8_t *Q; const float *scales; const float *xb; float *y;
                 int K, V; } BnLmArg;
static void bn_task_lm(void *a, int tid, int nth) {
    BnLmArg *t = (BnLmArg *)a;
    int i0, i1;
    split_range(t->V, tid, nth, &i0, &i1);
    if (t->Q) q8_gemv_rows(t->Q, t->scales, t->xb, t->y, t->K, i0, i1);
    else bf16_gemv_rows(t->W, t->xb, t->y, t->K, i0, i1);
}

static void bitnet_decode_step_pool_impl(const BitnetLayer *layers, int n_layers, float *h, int pos,
                                         const float *cos, const float *sin, float *x, float *xff,
                                         float *attn_out, float *attn_scratch, int hidden, int inter,
                                         int n_heads, int n_kv, int head_dim, float eps,
                                         const float *final_norm, const unsigned short *W,
                                         const signed char *Q, const float *scales, int V,
                                         float *logits, int nthreads, int do_lm_head, int use_unroll) {
    float scale = 1.0f / sqrtf((float)head_dim);
    float *xb = (float *)BN_ALLOC((size_t)hidden * sizeof(float) + 64);
    int nt = nthreads < 1 ? 1 : nthreads;
    if (!g_pool || g_pool->max_th < nt) bitnet_pool_init(nt);
    if (nt > BN_POOL_MAX) nt = BN_POOL_MAX;
    BnTaskFn task = use_unroll ? bn_task_lut_unroll : bn_task_lut_base;
    for (int li = 0; li < n_layers; li++) {
        const BitnetLayer *ly = &layers[li];
        LutGroup *qkv = (LutGroup *)ly->qkv_h, *og = (LutGroup *)ly->o_h;
        LutGroup *gu = (LutGroup *)ly->gu_h, *dg = (LutGroup *)ly->down_h;
        BnLutArg ta;
        rmsnorm_f32(h, ly->in_norm, x, hidden, eps, 1);
        lut_b1_pack(qkv, x);
        ta.g = qkv; ta.scales = ly->sc_qkv;
        bn_pool_run(task, &ta, nt);
        attn_decode_serial(qkv->yout[0], qkv->yout[1], qkv->yout[2], ly->kcache, ly->vcache,
                           pos, cos, sin, attn_out, n_heads, n_kv, head_dim, scale, attn_scratch);
        rmsnorm_f32(attn_out, ly->attn_norm, x, hidden, eps, 1);
        lut_b1_pack(og, x);
        ta.g = og; ta.scales = ly->sc_o;
        bn_pool_run(task, &ta, nt);
        add_inplace_f32(h, og->yout[0], hidden, 1);
        rmsnorm_f32(h, ly->post_norm, x, hidden, eps, 1);
        lut_b1_pack(gu, x);
        ta.g = gu; ta.scales = ly->sc_gu;
        bn_pool_run(task, &ta, nt);
        relu2_subnorm_f32(gu->yout[0], gu->yout[1], ly->ffn_norm, ly->jk, ly->n_act, ly->n_res,
                          inter, eps, xff, 1);
        lut_b1_pack(dg, xff);
        ta.g = dg; ta.scales = ly->sc_down;
        bn_pool_run(task, &ta, nt);
        add_inplace_f32(h, dg->yout[0], hidden, 1);
    }
    if (do_lm_head) {
        rmsnorm_f32(h, final_norm, x, hidden, eps, 1);
        round_bf16_row(x, xb, hidden);
        BnLmArg la; la.W = W; la.Q = (const int8_t *)Q; la.scales = scales;
        la.xb = xb; la.y = logits; la.K = hidden; la.V = V;
        bn_pool_run(bn_task_lm, &la, nt);
    }
    BN_FREE(xb);
}

// Round-10 default: pool + 4-row unrolled LUT kernel.
void bitnet_decode_step_pool(const BitnetLayer *layers, int n_layers, float *h, int pos,
                             const float *cos, const float *sin, float *x, float *xff,
                             float *attn_out, float *attn_scratch, int hidden, int inter,
                             int n_heads, int n_kv, int head_dim, float eps,
                             const float *final_norm, const unsigned short *W, int V,
                             float *logits, int nthreads, int do_lm_head) {
    bitnet_decode_step_pool_impl(layers, n_layers, h, pos, cos, sin, x, xff, attn_out, attn_scratch,
                                 hidden, inter, n_heads, n_kv, head_dim, eps, final_norm, W, NULL, NULL,
                                 V, logits, nthreads, do_lm_head, 1);
}

void bitnet_decode_step_pool_int8(const BitnetLayer *layers, int n_layers, float *h, int pos,
                                  const float *cos, const float *sin, float *x, float *xff,
                                  float *attn_out, float *attn_scratch, int hidden, int inter,
                                  int n_heads, int n_kv, int head_dim, float eps,
                                  const float *final_norm, const signed char *Q, const float *scales,
                                  int V, float *logits, int nthreads, int do_lm_head) {
    bitnet_decode_step_pool_impl(layers, n_layers, h, pos, cos, sin, x, xff, attn_out, attn_scratch,
                                 hidden, inter, n_heads, n_kv, head_dim, eps, final_norm, NULL, Q,
                                 scales, V, logits, nthreads, do_lm_head, 1);
}

// Round-9 reference: pool + base scalar LUT kernel (bit-exact with the unroll variant).
void bitnet_decode_step_pool_base(const BitnetLayer *layers, int n_layers, float *h, int pos,
                                  const float *cos, const float *sin, float *x, float *xff,
                                  float *attn_out, float *attn_scratch, int hidden, int inter,
                                  int n_heads, int n_kv, int head_dim, float eps,
                                  const float *final_norm, const unsigned short *W, int V,
                                  float *logits, int nthreads, int do_lm_head) {
    bitnet_decode_step_pool_impl(layers, n_layers, h, pos, cos, sin, x, xff, attn_out, attn_scratch,
                                 hidden, inter, n_heads, n_kv, head_dim, eps, final_norm, W, NULL, NULL,
                                 V, logits, nthreads, do_lm_head, 0);
}

// =====================================================================
// Round 10: fused batched decode (B<=8) on the persistent spin pool
// =====================================================================
typedef struct {
    const BitnetLayer *layers; int n_layers;
    float *h; int pos, max_len, B;
    const float *cos, *sin; float *x, *xff, *attn_out;
    int hidden, inter, n_heads, n_kv, head_dim; float eps;
    const float *final_norm; const unsigned short *W;
    const signed char *Q; const float *scales; int V; float *logits;
    int do_lm_head; double *prof;
    float *xv; int max_rows; int lanes;
} BnBatchArg;

static void bn_batch_task(void *a, int tid, int nth) {
    BnBatchArg *t = (BnBatchArg *)a;
    BnPool *pl = g_pool;
    float *Tbuf = pl ? pl->Tbuf[tid] : NULL;
    if (!Tbuf) Tbuf = (float *)BN_ALLOC((size_t)BN_TBUF_FLOATS * sizeof(float) + 64);
    int lanes = t->lanes, B = t->B, hidden = t->hidden, inter = t->inter;
    int n_heads = t->n_heads, n_kv = t->n_kv, head_dim = t->head_dim;
    float eps = t->eps, scale = 1.0f / sqrtf((float)head_dim);
    int L = t->pos + 1, tasks_attn = B * n_heads;
    int gqa = n_heads / n_kv;
    size_t kvstride = (size_t)n_kv * head_dim;
    float *ytmp = (float *)BN_ALLOC((size_t)t->max_rows * lanes * sizeof(float) + 64);
    float *relu_tmp = (float *)BN_ALLOC((size_t)inter * sizeof(float) + 64);
    float *scores = (float *)BN_ALLOC((size_t)L * sizeof(float) + 64);
    float *probs = (float *)BN_ALLOC((size_t)L * sizeof(float) + 64);
    double tp[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
#ifdef _OPENMP
    double tprev = (t->prof && tid == 0) ? omp_get_wtime() : 0.0;
#else
    double tprev = 0.0;
#endif
#define PB_MARK(idx) do { if (t->prof && tid == 0) { \
        double tnow_ = omp_get_wtime(); tp[idx] += tnow_ - tprev; tprev = tnow_; } } while (0)
#define PB_BAR() bn_pool_barrier(pl, tid, nth)
#define PB_LUT(G, XSRC, SC) do { \
        int blk_total_ = (G)->ntiles * (G)->T, k_ = (G)->k, K_ = (G)->K; \
        int p0_, p1_; split_range(blk_total_, tid, nth, &p0_, &p1_); \
        pack_xv_lanes((XSRC), K_, B, k_, lanes, t->xv, p0_, p1_); \
        PB_BAR(); \
        int total_ = 0; for (int m_ = 0; m_ < (G)->M; m_++) total_ += (G)->rows[m_]; \
        int r0_, r1_; split_range(total_, tid, nth, &r0_, &r1_); \
        if (r0_ < r1_) { \
            if (lanes == 4) b4_chunk_rows((G), t->xv, B, 0, r0_, r1_, Tbuf, ytmp, (SC)); \
            else b8_chunk_rows((G), t->xv, B, 0, r0_, r1_, Tbuf, ytmp, (SC)); \
        } \
        PB_BAR(); \
    } while (0)
    for (int li = 0; li < t->n_layers; li++) {
        const BitnetLayer *ly = &t->layers[li];
        LutGroup *qkv = (LutGroup *)ly->qkv_h, *og = (LutGroup *)ly->o_h;
        LutGroup *gu = (LutGroup *)ly->gu_h, *dg = (LutGroup *)ly->down_h;
        int n_act = ly->n_act, n_res = ly->n_res;
        int b0, b1;
        // 1. input RMSNorm rows -> x [B][hidden]
        split_range(B, tid, nth, &b0, &b1);
        for (int b = b0; b < b1; b++)
            rmsnorm_f32(t->h + (size_t)b * hidden, ly->in_norm, t->x + (size_t)b * hidden, hidden, eps, 1);
        PB_BAR(); PB_MARK(5);
        // 2. QKV LUT
        PB_LUT(qkv, t->x, ly->sc_qkv);
        PB_MARK(1);
        // 3. RoPE + KV append
        float *qy = qkv->yout[0], *ky = qkv->yout[1], *vy = qkv->yout[2];
        split_range(B, tid, nth, &b0, &b1);
        for (int b = b0; b < b1; b++) {
            rope_inplace(qy + (size_t)b * n_heads * head_dim, n_heads, head_dim, t->cos, t->sin);
            rope_inplace(ky + (size_t)b * kvstride, n_kv, head_dim, t->cos, t->sin);
            memcpy(ly->kcache + ((size_t)b * t->max_len + t->pos) * kvstride,
                   ky + (size_t)b * kvstride, kvstride * sizeof(float));
            memcpy(ly->vcache + ((size_t)b * t->max_len + t->pos) * kvstride,
                   vy + (size_t)b * kvstride, kvstride * sizeof(float));
        }
        PB_BAR();
        // 4. attention over B*n_heads tasks
        {
            int t0, t1;
            split_range(tasks_attn, tid, nth, &t0, &t1);
            for (int task = t0; task < t1; task++) {
                int b = task / n_heads, hh = task % n_heads;
                const float *kb = ly->kcache + (size_t)b * t->max_len * kvstride;
                const float *vb = ly->vcache + (size_t)b * t->max_len * kvstride;
                attn_heads_range(qy + (size_t)b * n_heads * head_dim, kb, vb, L, n_kv, head_dim,
                                 scale, t->attn_out + (size_t)b * hidden, scores, probs, hh, hh + 1, gqa);
            }
        }
        PB_BAR(); PB_MARK(2);
        // 5. attn_sub_norm -> x
        split_range(B, tid, nth, &b0, &b1);
        for (int b = b0; b < b1; b++)
            rmsnorm_f32(t->attn_out + (size_t)b * hidden, ly->attn_norm, t->x + (size_t)b * hidden, hidden, eps, 1);
        PB_BAR(); PB_MARK(5);
        // 6. o LUT
        PB_LUT(og, t->x, ly->sc_o);
        PB_MARK(3);
        // 7. residual + post norm -> x
        split_range(B, tid, nth, &b0, &b1);
        for (int b = b0; b < b1; b++) {
            float *hb = t->h + (size_t)b * hidden;
            add_inplace_f32(hb, og->yout[0] + (size_t)b * hidden, hidden, 1);
            rmsnorm_f32(hb, ly->post_norm, t->x + (size_t)b * hidden, hidden, eps, 1);
        }
        PB_BAR(); PB_MARK(5);
        // 8. gate/up LUT
        PB_LUT(gu, t->x, ly->sc_gu);
        PB_MARK(4);
        // 9. ReLU^2*up + sub-norm rows -> xff
        split_range(B, tid, nth, &b0, &b1);
        for (int b = b0; b < b1; b++)
            relu2_subnorm_row_packed(gu->yout[0] + (size_t)b * n_act,
                                     gu->yout[1] + (size_t)b * n_act, ly->ffn_norm, ly->jk,
                                     n_act, n_res, inter, eps, t->xff + (size_t)b * n_res, relu_tmp);
        PB_BAR(); PB_MARK(5);
        // 10. down LUT
        PB_LUT(dg, t->xff, ly->sc_down);
        PB_MARK(6);
        // 11. residual
        split_range(B, tid, nth, &b0, &b1);
        for (int b = b0; b < b1; b++)
            add_inplace_f32(t->h + (size_t)b * hidden, dg->yout[0] + (size_t)b * hidden, hidden, 1);
        PB_BAR(); PB_MARK(5);
    }
    if (t->do_lm_head) {
        int b0, b1;
        split_range(B, tid, nth, &b0, &b1);
        for (int b = b0; b < b1; b++) {
            rmsnorm_f32(t->h + (size_t)b * hidden, t->final_norm, t->x + (size_t)b * hidden, hidden, eps, 1);
            round_bf16_row(t->x + (size_t)b * hidden, t->x + (size_t)b * hidden, hidden);
        }
        PB_BAR();
        int i0, i1;
        split_range(t->V, tid, nth, &i0, &i1);
        if (t->Q) q8_gemv_batch8_rows((const int8_t *)t->Q, t->scales, t->x, t->logits,
                                      t->V, hidden, B, i0, i1);
        else bf16_gemv_batch8_rows(t->W, t->x, t->logits, t->V, hidden, B, i0, i1);
        if (t->prof) { PB_BAR(); PB_MARK(7); }
    }
    if (t->prof && tid == 0) for (int i = 0; i < 8; i++) t->prof[i] = tp[i];
#undef PB_MARK
#undef PB_BAR
#undef PB_LUT
    BN_FREE(ytmp);
    BN_FREE(relu_tmp);
    BN_FREE(scores);
    BN_FREE(probs);
    if (!pl) BN_FREE(Tbuf);
}

static void bitnet_batch_decode_step_pool_impl(const BitnetLayer *layers, int n_layers, float *h,
                                              int pos, int max_len, int B, const float *cos,
                                              const float *sin, float *x, float *xff,
                                              float *attn_out, int hidden, int inter,
                                              int n_heads, int n_kv, int head_dim, float eps,
                                              const float *final_norm, const unsigned short *W,
                                              const signed char *Q, const float *scales, int V,
                                              float *logits, int nthreads, int do_lm_head,
                                              double *prof, int force8) {
    if (B < 1) return;
    if (B > 8) B = 8;
    int nt = clamp_threads(nthreads);
    if (!g_pool || g_pool->max_th < nt) bitnet_pool_init(nt);
    if (nt > BN_POOL_MAX) nt = BN_POOL_MAX;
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
    BnBatchArg a;
    a.layers = layers; a.n_layers = n_layers; a.h = h; a.pos = pos; a.max_len = max_len; a.B = B;
    a.cos = cos; a.sin = sin; a.x = x; a.xff = xff; a.attn_out = attn_out;
    a.hidden = hidden; a.inter = inter; a.n_heads = n_heads; a.n_kv = n_kv; a.head_dim = head_dim;
    a.eps = eps; a.final_norm = final_norm; a.W = W; a.Q = Q; a.scales = scales; a.V = V; a.logits = logits;
    a.do_lm_head = do_lm_head; a.prof = prof; a.xv = xv; a.max_rows = max_rows; a.lanes = lanes;
    bn_pool_run(bn_batch_task, &a, nt);
    BN_FREE(xv);
}

// Round-10 default: B<=4 uses the 4-lane LUT, B=5..8 the 8-lane LUT.
void bitnet_batch_decode_step_pool(const BitnetLayer *layers, int n_layers, float *h, int pos,
                                   int max_len, int B, const float *cos, const float *sin,
                                   float *x, float *xff, float *attn_out, int hidden, int inter,
                                   int n_heads, int n_kv, int head_dim, float eps,
                                   const float *final_norm, const unsigned short *W, int V,
                                   float *logits, int nthreads, int do_lm_head, double *prof) {
    bitnet_batch_decode_step_pool_impl(layers, n_layers, h, pos, max_len, B, cos, sin, x, xff,
                                       attn_out, hidden, inter, n_heads, n_kv, head_dim, eps,
                                       final_norm, W, NULL, NULL, V, logits, nthreads, do_lm_head,
                                       prof, 0);
}

void bitnet_batch_decode_step_pool_int8(const BitnetLayer *layers, int n_layers, float *h,
                                        int pos, int max_len, int B, const float *cos,
                                        const float *sin, float *x, float *xff, float *attn_out,
                                        int hidden, int inter, int n_heads, int n_kv, int head_dim,
                                        float eps, const float *final_norm, const signed char *Q,
                                        const float *scales, int V, float *logits, int nthreads,
                                        int do_lm_head, double *prof) {
    bitnet_batch_decode_step_pool_impl(layers, n_layers, h, pos, max_len, B, cos, sin, x, xff,
                                       attn_out, hidden, inter, n_heads, n_kv, head_dim, eps,
                                       final_norm, NULL, Q, scales, V, logits, nthreads, do_lm_head,
                                       prof, 0);
}

// A/B reference: pool with the 8-lane LUT for every B (isolates the 4-lane gain).
void bitnet_batch_decode_step_pool8(const BitnetLayer *layers, int n_layers, float *h, int pos,
                                    int max_len, int B, const float *cos, const float *sin,
                                    float *x, float *xff, float *attn_out, int hidden, int inter,
                                    int n_heads, int n_kv, int head_dim, float eps,
                                    const float *final_norm, const unsigned short *W, int V,
                                    float *logits, int nthreads, int do_lm_head, double *prof) {
    bitnet_batch_decode_step_pool_impl(layers, n_layers, h, pos, max_len, B, cos, sin, x, xff,
                                       attn_out, hidden, inter, n_heads, n_kv, head_dim, eps,
                                       final_norm, W, NULL, NULL, V, logits, nthreads, do_lm_head,
                                       prof, 1);
}