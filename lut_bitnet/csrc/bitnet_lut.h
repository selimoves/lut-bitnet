// 01_bitnet.h — round 9: round 8 engine + C/OpenMP prefill (causal GQA attention,
// batched norms/ReLU^2, fused b8 prefill), batched decode (B<=8, vector LUT with
// KV cache), row-parallel b8 LUT for small batches.
// Build (MSYS2 UCRT64, GCC 15.2) or Linux (GCC + OpenMP):
//   python build.py   (Windows: build/bitnet_lut.dll, Linux: build/bitnet_lut.so)
#ifndef BITNET_LUT_H
#define BITNET_LUT_H
// Round 10 runtime: extracted from research/free_lunch_round9/01_bitnet.h (API kept),
// plus portable export macro and the round-10 pool/batch entry points.
#ifdef _WIN32
#define BN_API __declspec(dllexport)
#else
#define BN_API __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif
#include <stdint.h>

// ---------------- LUT groups (round7 API, unchanged semantics) ----------------
// M matrices (1..3) sharing input dim K. w[m] points to rows[m]*K int8 trits.
// mode 0 = decode k5/T8; mode 1 = prefill b8 k4/T4.
BN_API void *lut_group_create(int M, int K, const int *rows,
                                             const signed char *const *w, int mode);
BN_API void *lut_group_create_codes(int M, int K, const int *rows,
                                                   const signed char *const *codes, int mode);
BN_API const unsigned char *lut_group_codes(void *g, int m);
BN_API void lut_group_free(void *g);
// B=1 serial: x is K floats; outputs raw dot products (no weight scale).
BN_API void lut_group_fwd_b1(void *g, const float *x);
// B=1 MT: row-parallel over all matrices; optional per-matrix scales applied to y
// (scales == NULL -> raw). Outputs identical to serial fwd_b1 * scales.
BN_API void lut_group_fwd_b1_mt(void *g, const float *x, const float *scales, int nthreads);
// B=8 tiled prefill (mode 1 only): x is S x K row-major; yout[m] is [S][rows[m]].
BN_API void lut_group_fwd_b8(void *g, const float *x, int S);
// B=8 MT: parallel over chunks of 8 tokens, optional per-matrix scales applied to yout.
BN_API void lut_group_fwd_b8_mt(void *g, const float *x, int S, const float *scales, int nthreads);
// Round 9: row-parallel b8 (mode 1) for small S (batched decode B=1..8); yout[m] is [S][rows[m]].
BN_API void lut_group_fwd_b8_rows_mt(void *g, const float *x, int S, const float *scales, int nthreads);
BN_API void lut_group_reserve(void *g, int S);
BN_API int lut_group_rows(void *g, int m);
BN_API int lut_group_ntiles(void *g);
BN_API long long lut_group_code_bytes(void *g);
BN_API float *lut_group_y(void *g, int m);

// ---------------- norms / activations / residual (fp32, AVX2) ----------------
// y = w * x * rsqrt(mean(x^2) + eps); n elements.
BN_API void rmsnorm_f32(const float *x, const float *w, float *y, int n, float eps, int nthreads);
// Same for S rows: x,y [S][n] row-major (round 9: MT over rows).
BN_API void rmsnorm_rows_f32(const float *x, const float *w, float *y, int S, int n, float eps, int nthreads);
// out = relu(gate)^2 * up over n_act inputs; inv = rsqrt(sum(act^2)/denom + eps);
// jk == NULL: out[k] = act[k]*inv*w[k], k<n_out (n_out must equal n_act);
// jk != NULL: out[k] = act[jk[k]]*inv*w[k], k<n_out (w already sliced to n_out, jk values < n_act);
// out must have room for max(n_out, n_act) floats (act is computed in place).
BN_API void relu2_subnorm_f32(const float *gate, const float *up, const float *w,
                                             const int *jk, int n_act, int n_out, int denom, float eps,
                                             float *out, int nthreads);
// Round 9: S rows; gate,up [S][n_act]; out [S][out_stride] (out_stride = n_res for compiled plan).
BN_API void relu2_subnorm_rows_f32(const float *gate, const float *up, const float *w,
                                                  const int *jk, int S, int n_act, int n_out, int denom,
                                                  float eps, float *out, int out_stride, int nthreads);
// h[i] += d[i]
BN_API void add_inplace_f32(float *h, const float *d, int n, int nthreads);
// Round 9: h,d [S][n] rows.
BN_API void add_rows_f32(float *h, const float *d, int S, int n, int nthreads);
// BF16 rows [nrows][K] from table -> fp32 [nrows][K]
BN_API void bf16_rows_f32(const unsigned short *table, const int *rows, int nrows, int K, float *out);

// ---------------- decode attention (S=1, GQA, RoPE, KV cache) ----------------
// q [n_heads*hd], k,v [n_kv*hd] rotated in place; k,v appended at index pos of
// kcache/vcache ([max_len][n_kv*hd]); cos/sin are the full [hd] tables for this pos.
// out [n_heads*hd] = attention output. nthreads>1 parallelises over heads.
BN_API void rope_attn_decode_f32(float *q, float *k, float *v,
                                                float *kcache, float *vcache, int pos,
                                                const float *cos, const float *sin,
                                                float *out, int n_heads, int n_kv, int head_dim,
                                                float scale, int nthreads);
// Round 9: batched decode attention, B sequences at the same position pos.
// q [B][n_heads*hd], k,v [B][n_kv*hd] rotated in place and appended at pos;
// kcache/vcache [B][max_len][n_kv*hd]; out [B][n_heads*hd].
BN_API void rope_attn_decode_batch_f32(float *q, float *k, float *v,
                                                      float *kcache, float *vcache, int pos, int max_len,
                                                      const float *cos, const float *sin, float *out,
                                                      int B, int n_heads, int n_kv, int head_dim,
                                                      float scale, int nthreads);
// Round 9: causal prefill GQA attention (B=1, S rows). q [S][n_heads*hd], k,v [S][n_kv*hd]
// rotated in place with cos_tab/sin_tab [S][hd]; out [S][n_heads*hd].
BN_API void rope_attn_prefill_f32(float *q, float *k, float *v, float *out, int S,
                                                 const float *cos_tab, const float *sin_tab,
                                                 int n_heads, int n_kv, int head_dim, float scale,
                                                 int nthreads);

// ---------------- BF16 lm_head (tied embed), AVX2 + OpenMP ----------------
// W [V][K] uint16 bf16 rows; x [K] fp32 rounded to bf16 (RNE) inside; y [V] fp32.
BN_API void bf16_gemv_f32(const unsigned short *W, const float *x, float *y,
                                         int V, int K, int nthreads);
// X [S][K] fp32 (rounded to bf16 inside), Y [S][V] fp32.
BN_API void bf16_gemm_f32(const unsigned short *W, const float *X, float *Y,
                                         int S, int V, int K, int nthreads);
// Force OpenMP threads used by default (optional; kernels take explicit nthreads).
BN_API int bitnet_omp_max_threads(void);

// ---------------- experimental INT8 weight-only lm_head (per-row symmetric) ----------------
// Q [V][K] int8, scales [V] fp32 (dequant w = q * scale); x fp32 rounded to bf16
// inside (same activation path as the BF16 lm_head); y [V] fp32.
BN_API void int8_gemv_f32(const signed char *Q, const float *scales, const float *x,
                          float *y, int V, int K, int nthreads);
// X [S][K] fp32 (rounded to bf16 inside), Y [S][V] fp32.
BN_API void int8_gemm_f32(const signed char *Q, const float *scales, const float *X,
                          float *Y, int S, int V, int K, int nthreads);

// ---------------- fused single-token decode step (one OpenMP region) ----------------
typedef struct {
    void *qkv_h, *o_h, *gu_h, *down_h;          // LUT groups (decode mode): M=3,1,2,1
    const float *in_norm, *post_norm, *attn_norm, *ffn_norm;
    const int *jk;                               // compiled dead-channel plan or NULL
    int n_act, n_res;                            // gate/up rows; down_proj input rows
    const float *sc_qkv, *sc_o, *sc_gu, *sc_down;
    float *kcache, *vcache;                      // B=1: [>= pos+1][n_kv*head_dim]; batch: [B][max_len][n_kv*hd]
} BitnetLayer;

// Runs all n_layers for one token at position pos: RMSNorm -> QKV LUT -> RoPE+GQA
// attention (KV append) -> attn_sub_norm -> o LUT -> residual -> post norm ->
// gate/up LUT -> ReLU^2*up + ffn_sub_norm -> down LUT -> residual; then optionally
// final norm + BF16 lm_head GEMV. x[hidden], xff[inter], attn_out[hidden],
// attn_scratch[2*(pos+1)] are caller work buffers; h[hidden] updated in place.
BN_API void bitnet_decode_step(const BitnetLayer *layers, int n_layers, float *h, int pos,
                                              const float *cos, const float *sin, float *x, float *xff,
                                              float *attn_out, float *attn_scratch, int hidden, int inter,
                                              int n_heads, int n_kv, int head_dim, float eps,
                                              const float *final_norm, const unsigned short *W, int V,
                                              float *logits, int nthreads, int do_lm_head);

// ---------------- round 9: persistent spin pool for decode LUT (Win32 threads / POSIX pthreads) ----------------
// Same kernels as bitnet_decode_step, but LUT stages run on a persistent pool of
// spinning workers (no OpenMP fork/join or wake-up latency per stage).
BN_API int bitnet_pool_init(int max_threads);   // 0 ok, <0 error
BN_API void bitnet_pool_free(void);
BN_API void bitnet_decode_step_pool(const BitnetLayer *layers, int n_layers, float *h, int pos,
                                                   const float *cos, const float *sin, float *x, float *xff,
                                                   float *attn_out, float *attn_scratch, int hidden, int inter,
                                                   int n_heads, int n_kv, int head_dim, float eps,
                                                   const float *final_norm, const unsigned short *W, int V,
                                                   float *logits, int nthreads, int do_lm_head);

// ---------------- round 9: fused prefill (S rows, one OpenMP region) ----------------
// layers[i].*_h are mode-1 (b8) LUT groups; layers[i].kcache/vcache unused.
// h [S][hidden] updated in place; x [S][hidden], xff [S][inter], attn_out [S][hidden]
// caller scratch; cos_tab/sin_tab [S][head_dim] (rows 0..S-1); logits [V] (last token).
// prof (nullable): 8 doubles (SECTIONS order), wall-seconds per section, thread 0.
BN_API void bitnet_prefill_step(const BitnetLayer *layers, int n_layers, float *h, int S,
                                               const float *cos_tab, const float *sin_tab, float *x,
                                               float *xff, float *attn_out, int hidden, int inter,
                                               int n_heads, int n_kv, int head_dim, float eps,
                                               const float *final_norm, const unsigned short *W, int V,
                                               float *logits, int nthreads, int do_lm_head, double *prof);

// ---------------- round 9: fused batched decode (B<=8, mode-1 LUT groups) ----------------
// h [B][hidden] updated in place; all sequences at position pos; kcache/vcache in the
// layer structs are [B][max_len][n_kv*head_dim]. x must be [8][hidden] with rows B..7
// zero (B rows overwritten); xff [8][inter]; attn_out [B][hidden]; logits [B][V].
// cos/sin are the [head_dim] tables for pos. prof (nullable): 8 section doubles.
BN_API void bitnet_batch_decode_step(const BitnetLayer *layers, int n_layers, float *h,
                                                    int pos, int max_len, int B,
                                                    const float *cos, const float *sin, float *x,
                                                    float *xff, float *attn_out, int hidden, int inter,
                                                    int n_heads, int n_kv, int head_dim, float eps,
                                                    const float *final_norm, const unsigned short *W, int V,
                                                    float *logits, int nthreads, int do_lm_head,
                                                    double *prof);

// ---------------- round 10 additions ----------------
// Reference decode step on the pool with the round-9 base scalar LUT kernel (for A/B tests).
BN_API void bitnet_decode_step_pool_base(const BitnetLayer *layers, int n_layers, float *h, int pos,
                                         const float *cos, const float *sin, float *x, float *xff,
                                         float *attn_out, float *attn_scratch, int hidden, int inter,
                                         int n_heads, int n_kv, int head_dim, float eps,
                                         const float *final_norm, const unsigned short *W, int V,
                                         float *logits, int nthreads, int do_lm_head);
// Fused batched decode on the persistent spin pool; B<=4 uses the 4-lane (128-bit) LUT layout.
// Bit-exact with bitnet_batch_decode_step (same row partition and accumulation order).
BN_API void bitnet_batch_decode_step_pool(const BitnetLayer *layers, int n_layers, float *h,
                                          int pos, int max_len, int B,
                                          const float *cos, const float *sin, float *x, float *xff,
                                          float *attn_out, int hidden, int inter, int n_heads, int n_kv,
                                          int head_dim, float eps, const float *final_norm,
                                          const unsigned short *W, int V, float *logits, int nthreads,
                                          int do_lm_head, double *prof);

// A/B reference: same pool path but always the 8-lane LUT (isolates the B<=4 4-lane gain).
BN_API void bitnet_batch_decode_step_pool8(const BitnetLayer *layers, int n_layers, float *h,
                                           int pos, int max_len, int B,
                                           const float *cos, const float *sin, float *x, float *xff,
                                           float *attn_out, int hidden, int inter, int n_heads, int n_kv,
                                           int head_dim, float eps, const float *final_norm,
                                           const unsigned short *W, int V, float *logits, int nthreads,
                                           int do_lm_head, double *prof);

// ---------------- experimental INT8 lm_head variants of the fused paths ----------------
// Same layer math/API as bitnet_decode_step_pool / bitnet_prefill_step /
// bitnet_batch_decode_step_pool (pool path only), but the final lm_head uses the
// INT8 weight-only kernel: logits[i] = scales[i] * dot(Q[i], bf16(x)).
BN_API void bitnet_decode_step_pool_int8(const BitnetLayer *layers, int n_layers, float *h, int pos,
                                         const float *cos, const float *sin, float *x, float *xff,
                                         float *attn_out, float *attn_scratch, int hidden, int inter,
                                         int n_heads, int n_kv, int head_dim, float eps,
                                         const float *final_norm, const signed char *Q,
                                         const float *scales, int V, float *logits, int nthreads,
                                         int do_lm_head);
BN_API void bitnet_prefill_step_int8(const BitnetLayer *layers, int n_layers, float *h, int S,
                                     const float *cos_tab, const float *sin_tab, float *x,
                                     float *xff, float *attn_out, int hidden, int inter,
                                     int n_heads, int n_kv, int head_dim, float eps,
                                     const float *final_norm, const signed char *Q,
                                     const float *scales, int V, float *logits, int nthreads,
                                     int do_lm_head, double *prof);
BN_API void bitnet_batch_decode_step_pool_int8(const BitnetLayer *layers, int n_layers, float *h,
                                               int pos, int max_len, int B,
                                               const float *cos, const float *sin, float *x, float *xff,
                                               float *attn_out, int hidden, int inter, int n_heads, int n_kv,
                                               int head_dim, float eps, const float *final_norm,
                                               const signed char *Q, const float *scales, int V,
                                               float *logits, int nthreads, int do_lm_head, double *prof);

#ifdef __cplusplus
}
#endif
#endif