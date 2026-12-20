#pragma clang fp contract(off)
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

/* DS41 dense rows (slice 77) on Metal: plain bf16 gemm_nt (attention q_b/wo_b),
 * gemm_nt_f32 (compressor) and rmsnorm_bf16. One simdgroup owns one output column (32 lanes
 * over K, f32 accumulate) and one threadgroup owns one norm row (256 threads, two passes); the
 * arithmetic is scalar-grade with the HIP/libref rounding, no tuning yet. */

typedef ushort u16;
typedef uint u32;

static inline u16 ds77_bf16(float f) {
    const u32 u = as_type<u32>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x0040u);
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static inline float ds77_bf(u16 h) { return as_type<float>((u32)h << 16); }
static inline float ds77_wave_sum(float v) {
    for (ushort m = 16; m > 0; m >>= 1) v += simd_shuffle_xor(v, m);
    return v;
}

struct DsDenseGemm {
    long x_ld, w_ld, y_ld, M, N, K, ng;
    int yf32;
};
struct DsDenseNorm {
    long x_ld, y_ld, n, M;
    int wmode;                 /* 0 bf16 gain, 1 f32 gain, 2 absent gain */
    float eps, wadd, mult;
};

/* gemm_nt: bf16 A / bf16 W / bf16 or f32 Y. */
kernel void ds_gemm_nt_bf16(device const ushort* x [[buffer(0)]],
                            device const ushort* w [[buffer(1)]],
                            device void* y [[buffer(2)]],
                            constant DsDenseGemm* a [[buffer(3)]],
                            uint grp [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const long g = (long)grp;
    const long n = (g % a->ng) * 4 + (long)(tid >> 5);
    const long m = g / a->ng;
    if (m >= a->M || n >= a->N) return;
    const device ushort* xr = x + m * a->x_ld;
    const device ushort* wr = w + n * a->w_ld;
    float acc = 0.0f;
    for (long k = (long)(tid & 31u); k < a->K; k += 32)
        acc = fma(ds77_bf(xr[k]), ds77_bf(wr[k]), acc);
    const float s = ds77_wave_sum(acc);
    if ((tid & 31u) == 0) {
        if (a->yf32) ((device float*)y)[m * a->y_ld + n] = s;
        else ((device ushort*)y)[m * a->y_ld + n] = ds77_bf16(s);
    }
}

/* gemm_nt_f32: bf16 A / f32 W / f32 Y (the same body, weight read as f32). */
kernel void ds_gemm_nt_f32(device const ushort* x [[buffer(0)]],
                           device const float* w [[buffer(1)]],
                           device void* y [[buffer(2)]],
                           constant DsDenseGemm* a [[buffer(3)]],
                           uint grp [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const long g = (long)grp;
    const long n = (g % a->ng) * 4 + (long)(tid >> 5);
    const long m = g / a->ng;
    if (m >= a->M || n >= a->N) return;
    const device ushort* xr = x + m * a->x_ld;
    const device float* wr = w + n * a->w_ld;
    float acc = 0.0f;
    for (long k = (long)(tid & 31u); k < a->K; k += 32)
        acc = fma(ds77_bf(xr[k]), wr[k], acc);
    const float s = ds77_wave_sum(acc);
    if ((tid & 31u) == 0) ((device float*)y)[m * a->y_ld + n] = s;
}

/* rmsnorm: y = x * rsqrt(mean(x^2) + eps) * (w + wadd) * mult, bf16 x / y. */
kernel void ds_rmsnorm_bf16(device const ushort* x [[buffer(0)]],
                            device const void* w [[buffer(1)]],
                            device ushort* y [[buffer(2)]],
                            constant DsDenseNorm* a [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const long m = (long)row;
    if (m >= a->M) return;
    const long n = a->n;
    float ss = 0.0f;
    for (long i = (long)tid; i < n; i += 256) {
        const float v = ds77_bf(x[m * a->x_ld + i]);
        ss = ss + v * v;
    }
    threadgroup float part[8];
    const float wv = ds77_wave_sum(ss);
    if ((tid & 31u) == 0) part[tid >> 5] = wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int q = 0; q < 8; ++q) total = total + part[q];
    const float rstd = 1.0f / sqrt(total / (float)n + a->eps);
    const device float* wf = (const device float*)w;
    const device ushort* wb = (const device ushort*)w;
    for (long i = (long)tid; i < n; i += 256) {
        const float v = ds77_bf(x[m * a->x_ld + i]);
        float g = 1.0f;
        if (a->wmode == 1) g = wf[i];
        else if (a->wmode == 0) g = ds77_bf(wb[i]);
        const float o = v * rstd * (g + a->wadd) * a->mult;
        y[m * a->y_ld + i] = ds77_bf16(o);
    }
}

/* mhc_post (slice 83): out[r, k] = bf16(sum_j comb[j,k] * h[r,j] + post[k] * x[r]),
 * f32 in the reference's j-then-post order, one thread an output. */
struct DsMhcPost {
    long M, n, hc, xp, hp, pp, cp, op;
};
kernel void ds_mhc_post_bf16(device const ushort* x [[buffer(0)]],
                              device const ushort* h [[buffer(1)]],
                              device const float* post [[buffer(2)]],
                              device const float* comb [[buffer(3)]],
                              device ushort* out [[buffer(4)]],
                              constant DsMhcPost* a [[buffer(5)]],
                              uint grp [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const long hc = a->hc;
    const long total = a->M * hc * a->n;
    const long q = (long)grp * 256 + (long)tid;
    if (q >= total) return;
    const long r = q / (hc * a->n);
    const long rem = q - r * (hc * a->n);
    const long k = rem / a->n;
    const long i = rem - k * a->n;
    float v = 0.0f;
    for (long j = 0; j < hc; ++j)
        v += comb[r * a->cp + j * hc + k] * ds77_bf(h[r * a->hp + j * a->n + i]);
    v += post[r * a->pp + k] * ds77_bf(x[r * a->xp + i]);
    out[r * a->op + k * a->n + i] = ds77_bf16(v);
}
