#pragma clang fp contract(off)
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

/* DS41 dense rows (slice 77) on Metal: plain bf16 gemm_nt (attention q_b/wo_b),
 * gemm_nt_f32 (compressor), rmsnorm_bf16, mhc_post_bf16, the bf16->bf16 staging copy and the
 * sample_argmax row (slice 85). gemm_nt is one warp a column over k = lane, lane+32, ... (the
 * original lane order, so every output is bit-identical to the previous per-(m,n) kernel); a
 * threadgroup of four warps covers one row tile and up to 8 activation rows so the weight row is
 * read once per tile instead of once per row. */

typedef ushort u16;
typedef uint u32;

static inline u16 ds77_bf16(float f) {
    const u32 u = as_type<u32>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x0040u);
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static inline float ds77_bf(u16 h) { return as_type<float>((u32)h << 16); }
static inline float ds77_wload(ushort h) { return ds77_bf(h); }
static inline float ds77_wload(float f) { return f; }
static inline float ds77_wave_sum(float v) {
    for (ushort m = 16; m > 0; m >>= 1) v += simd_shuffle_xor(v, m);
    return v;
}

struct DsDenseGemm {
    long x_ld, w_ld, y_ld, M, N, K, ng;
    long xoff, woff, yoff;    /* byte offsets of the bound bases: a setBuffer:offset: above a few GiB costs seconds */
    int yf32;
    int wmode;                /* slice 148: 0 bf16 W, 1 f32 W (ds_nax_gemm_nt_f32 only) */
};
struct DsDenseNorm {
    long x_ld, y_ld, n, M;
    int wmode;                 /* 0 bf16 gain, 1 f32 gain, 2 absent gain */
    float eps, wadd, mult;
    long xoff, woff, yoff;     /* bound-base byte offsets, added in-shader (setBuffer:offset: cold maps GBs) */
};
struct DsCastA { long xp, yp, n, M, yoff; };
struct DsArgmaxA { long ld, n, tp, M; };

/* gemm_nt: C[M,N] = A[M,K] @ W[N,K]^T. One warp a column (n), the lane sums k = lane + 32*t in
 * ascending order and the wave tree adds the lanes, exactly as before; the MT row tile only
 * changes how many rows share the weight load. */
template <int MT, bool GUARD, typename WT>
static inline void ds_gemm_nt_body(const device ushort* x, const device WT* w, device void* y,
                                   constant DsDenseGemm* a, uint2 grp, uint tid) {
    x = (const device ushort*)((const device uchar*)x + a->xoff);
    w = (const device WT*)((const device uchar*)w + a->woff);
    y = (device void*)((device uchar*)y + a->yoff);
    const long n = (long)grp.x * 4 + (long)(tid >> 5);
    if (n >= a->N) return;
    const long m0 = GUARD ? (long)grp.y * MT : 0;
    const long cnt = GUARD ? (a->M - m0 < MT ? a->M - m0 : (long)MT) : (long)MT;
    if (cnt <= 0) return;
    const uint lane = tid & 31u;
    const device WT* wr = w + n * a->w_ld;
    const long K = a->K;
    float acc[MT];
#pragma unroll
    for (int j = 0; j < MT; ++j) acc[j] = 0.0f;
    long k = (long)lane;
    for (; k + 96 < K; k += 128) {
        const float w0 = ds77_wload(wr[k]);
        const float w1 = ds77_wload(wr[k + 32]);
        const float w2 = ds77_wload(wr[k + 64]);
        const float w3 = ds77_wload(wr[k + 96]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            if (!GUARD || (long)j < cnt) {
                const device ushort* xj = x + (m0 + j) * a->x_ld;
                const float x0 = ds77_bf(xj[k]);
                const float x1 = ds77_bf(xj[k + 32]);
                const float x2 = ds77_bf(xj[k + 64]);
                const float x3 = ds77_bf(xj[k + 96]);
                acc[j] = fma(x0, w0, acc[j]);
                acc[j] = fma(x1, w1, acc[j]);
                acc[j] = fma(x2, w2, acc[j]);
                acc[j] = fma(x3, w3, acc[j]);
            }
        }
    }
    for (; k < K; k += 32) {
        const float w0 = ds77_wload(wr[k]);
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            if (!GUARD || (long)j < cnt) {
                const device ushort* xj = x + (m0 + j) * a->x_ld;
                acc[j] = fma(ds77_bf(xj[k]), w0, acc[j]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < MT; ++j) {
        if (!GUARD || (long)j < cnt) {
            const float s = ds77_wave_sum(acc[j]);
            if (lane == 0) {
                const long idx = (m0 + j) * a->y_ld + n;
                if (a->yf32) ((device float*)y)[idx] = s;
                else ((device ushort*)y)[idx] = ds77_bf16(s);
            }
        }
    }
}


/* One warp covers four columns (16 a threadgroup) over an MT-row tile: x is loaded once per lane
 * for four columns instead of once per column, while each column's lane k order and wave sum stay
 * the m8 kernel's, so every output is bit-identical. */
template <typename WT, int MT, bool GUARD>
static inline void ds_gn_c4_body(device const ushort* x, device const WT* w, device void* y,
                                 constant DsDenseGemm* a, uint2 grp, uint tid) {
    x = (const device ushort*)((const device uchar*)x + a->xoff);
    w = (const device WT*)((const device uchar*)w + a->woff);
    y = (device void*)((device uchar*)y + a->yoff);
    const long n0 = (long)grp.x * 16 + (long)(tid >> 5) * 4;
    if (n0 >= a->N) return;
    const long m0 = (long)grp.y * MT;
    const long cnt = GUARD ? (a->M - m0 < MT ? a->M - m0 : (long)MT) : (long)MT;
    if (cnt <= 0) return;
    const uint lane = tid & 31u;
    const long K = a->K, x_ld = a->x_ld, w_ld = a->w_ld;
    const device WT* w0p = w + (n0 + 0) * w_ld;
    const device WT* w1p = w + (n0 + 1) * w_ld;
    const device WT* w2p = w + (n0 + 2) * w_ld;
    const device WT* w3p = w + (n0 + 3) * w_ld;
    const bool ok1 = (n0 + 1) < a->N, ok2 = (n0 + 2) < a->N, ok3 = (n0 + 3) < a->N;
    float acc[4 * MT];
#pragma unroll
    for (int t = 0; t < 4 * MT; ++t) acc[t] = 0.0f;
    for (long k = (long)lane; k < K; k += 32) {
        float xv[MT];
#pragma unroll
        for (int j = 0; j < MT; ++j)
            xv[j] = (GUARD && (long)j >= cnt) ? 0.0f : ds77_bf(x[(m0 + j) * x_ld + k]);
        const float wv0 = ds77_wload(w0p[k]);
        const float wv1 = ok1 ? ds77_wload(w1p[k]) : 0.0f;
        const float wv2 = ok2 ? ds77_wload(w2p[k]) : 0.0f;
        const float wv3 = ok3 ? ds77_wload(w3p[k]) : 0.0f;
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            acc[0 * MT + j] = fma(xv[j], wv0, acc[0 * MT + j]);
            acc[1 * MT + j] = fma(xv[j], wv1, acc[1 * MT + j]);
            acc[2 * MT + j] = fma(xv[j], wv2, acc[2 * MT + j]);
            acc[3 * MT + j] = fma(xv[j], wv3, acc[3 * MT + j]);
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c == 0 || (c == 1 ? ok1 : (c == 2 ? ok2 : ok3))) {
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                if (!GUARD || (long)j < cnt) {
                    const float s = ds77_wave_sum(acc[c * MT + j]);
                    if (lane == 0) {
                        const long idx = (m0 + j) * a->y_ld + (n0 + c);
                        if (a->yf32) ((device float*)y)[idx] = s;
                        else ((device ushort*)y)[idx] = ds77_bf16(s);
                    }
                }
            }
        }
    }
}

#define DS_GEMM_KERNEL(NAME, MT, GUARD, WT)                                                   \
kernel void NAME(device const ushort* x [[buffer(0)]],                                        \
                 device const WT* w [[buffer(1)]],                                            \
                 device void* y [[buffer(2)]],                                                \
                 constant DsDenseGemm* a [[buffer(3)]],                                       \
                 uint2 grp [[threadgroup_position_in_grid]],                                  \
                 uint tid [[thread_index_in_threadgroup]]) {                                  \
    ds_gemm_nt_body<MT, GUARD, WT>(x, w, y, a, grp, tid);                                     \
}
DS_GEMM_KERNEL(ds_gemm_nt_bf16_m1, 1, false, ushort)
DS_GEMM_KERNEL(ds_gemm_nt_bf16_m2, 2, false, ushort)
DS_GEMM_KERNEL(ds_gemm_nt_bf16_m3, 3, false, ushort)
DS_GEMM_KERNEL(ds_gemm_nt_bf16_m4, 4, false, ushort)
DS_GEMM_KERNEL(ds_gemm_nt_bf16_m5, 5, false, ushort)
DS_GEMM_KERNEL(ds_gemm_nt_bf16_m6, 6, false, ushort)
[[kernel]] void ds_gemm_nt_bf16_m8(device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
                                device void* y [[buffer(2)]], constant DsDenseGemm* a [[buffer(3)]],
                                uint2 grp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    ds_gn_c4_body<ushort, 8, true>(x, w, y, a, grp, tid);
}
DS_GEMM_KERNEL(ds_gemm_nt_f32_m1, 1, false, float)
DS_GEMM_KERNEL(ds_gemm_nt_f32_m2, 2, false, float)
DS_GEMM_KERNEL(ds_gemm_nt_f32_m3, 3, false, float)
DS_GEMM_KERNEL(ds_gemm_nt_f32_m4, 4, false, float)
DS_GEMM_KERNEL(ds_gemm_nt_f32_m5, 5, false, float)
DS_GEMM_KERNEL(ds_gemm_nt_f32_m6, 6, false, float)
[[kernel]] void ds_gemm_nt_f32_m8(device const ushort* x [[buffer(0)]], device const float* w [[buffer(1)]],
                                device void* y [[buffer(2)]], constant DsDenseGemm* a [[buffer(3)]],
                                uint2 grp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    ds_gn_c4_body<float, 8, true>(x, w, y, a, grp, tid);
}
/* Guarded row tiles for small-N f32 shapes where the exact buckets hold too few threadgroups. */
DS_GEMM_KERNEL(ds_gemm_nt_f32_t1, 1, true, float)
DS_GEMM_KERNEL(ds_gemm_nt_f32_t2, 2, true, float)
DS_GEMM_KERNEL(ds_gemm_nt_f32_t3, 3, true, float)
DS_GEMM_KERNEL(ds_gemm_nt_f32_t4, 4, true, float)

/* Slice 148: dense GEMM on Metal 4 tensor ops (M >= 64), bf16 activations, bf16 or f32 weights,
 * f32 output. C[M,N] = A[M,K] @ W[N,K]^T: tile 64x128x32 with 4 simdgroups (128 threads), the
 * proven slice-93 half-staged MMA shape. bf16 is exact in half inside half's normal range; f32
 * weights round to half once per tile (rel_l2 ~1e-4), and the f32 tensor accumulator is stored
 * with cT.store. Used for gemm_nt_f32 (router f32-W + compressor bf16-W) where the scalar c4
 * warp body was FP32-compute bound. RADIANCE_DENSE_F32_NAX=0 restores it. */
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
[[kernel]] void ds_nax_gemm_nt_f32(device const ushort* x [[buffer(0)]],
                                  device const ushort* w [[buffer(1)]],
                                  device float* y [[buffer(2)]],
                                  constant DsDenseGemm* a [[buffer(3)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    const long M = a->M, N = a->N, K = a->K;
    const int m0 = (int)tg.x * 64, n0 = (int)tg.y * 128;
    const int mv = ((int)(M - m0) < 64) ? (int)(M - m0) : 64;
    const int nv = ((int)(N - n0) < 128) ? (int)(N - n0) : 128;
    if (mv <= 0 || nv <= 0) return;
    x = (const device ushort*)((const device uchar*)x + a->xoff);
    w = (const device ushort*)((const device uchar*)w + a->woff);
    device float* yb = (device float*)((device uchar*)y + a->yoff);
    constexpr auto D = matmul2d_descriptor(64, 128, 32, false, true, true,
                                           matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<D, execution_simdgroups<4>> mm;
    threadgroup half sw[128 * 32];
    threadgroup half sx[64 * 32];
    auto tW = tensor(sw, dextents<int32_t, 2>(32, 128), array<int, 2>{1, 32});
    auto tX = tensor(sx, dextents<int32_t, 2>(32, 64), array<int, 2>{1, 32});
    auto cT = mm.template get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    const bool wall = ((a->w_ld & 7) == 0) && ((((ulong)w) & 15ul) == 0);
    const bool xall = ((a->x_ld & 7) == 0) && ((((ulong)x) & 15ul) == 0);
    const int wmode = a->wmode;
    const device uchar* wb = (const device uchar*)w;
    for (long k0 = 0; k0 < K; k0 += 32) {
        {
            const int rw = (int)tid;
            threadgroup half* d = sw + rw * 32;
            if (rw < nv) {
                if (wmode == 0) {
                    const device ushort* wr = (const device ushort*)wb + (long)(n0 + rw) * a->w_ld + k0;
                    if (wall && ((((ulong)wr) & 15ul) == 0)) {
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint4 u = *(const device uint4*)(wr + 8 * q);
                            threadgroup half4* dq = (threadgroup half4*)(d + 8 * q);
                            dq[0] = half4(float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xffff0000u),
                                                 as_type<float>(u.y << 16), as_type<float>(u.y & 0xffff0000u)));
                            dq[1] = half4(float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xffff0000u),
                                                 as_type<float>(u.w << 16), as_type<float>(u.w & 0xffff0000u)));
                        }
                    } else {
#pragma unroll
                        for (int q = 0; q < 32; ++q) d[q] = half(ds77_bf(wr[q]));
                    }
                } else {
                    const device float* wr = (const device float*)wb + (long)(n0 + rw) * a->w_ld + k0;
                    if (((a->w_ld & 3) == 0) && ((((ulong)wr) & 15ul) == 0)) {
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            const float4 u = *(const device float4*)(wr + 4 * q);
                            *(threadgroup half4*)(d + 4 * q) = half4(u);
                        }
                    } else {
#pragma unroll
                        for (int q = 0; q < 32; ++q) d[q] = half(wr[q]);
                    }
                }
            } else {
                for (int q = 0; q < 32; ++q) d[q] = half(0);
            }
        }
        for (int idx = (int)tid; idx < 64 * 4; idx += 128) {
            const int r = idx >> 2, q = idx & 3;
            threadgroup half* d = sx + r * 32 + 8 * q;
            if (r < mv) {
                const device ushort* xr = x + (long)(m0 + r) * a->x_ld + k0 + 8 * q;
                if (xall && ((((ulong)xr) & 15ul) == 0)) {
                    const uint4 u = *(const device uint4*)xr;
                    threadgroup half4* dq = (threadgroup half4*)d;
                    dq[0] = half4(float4(as_type<float>(u.x << 16), as_type<float>(u.x & 0xffff0000u),
                                         as_type<float>(u.y << 16), as_type<float>(u.y & 0xffff0000u)));
                    dq[1] = half4(float4(as_type<float>(u.z << 16), as_type<float>(u.z & 0xffff0000u),
                                         as_type<float>(u.w << 16), as_type<float>(u.w & 0xffff0000u)));
                } else {
#pragma unroll
                    for (int t = 0; t < 8; ++t) d[t] = half(ds77_bf(xr[t]));
                }
            } else {
                for (int t = 0; t < 8; ++t) d[t] = half(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(tX, tW, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto tY = tensor(yb + (long)m0 * a->y_ld + n0, dextents<int32_t, 2>(nv, mv),
                     array<int, 2>{1, (int)a->y_ld});
    cT.store(tY);
}
#endif

/* rmsnorm: y = x * rsqrt(mean(x^2) + eps) * (w + wadd) * mult, bf16 x / y. */
kernel void ds_rmsnorm_bf16(device const ushort* x [[buffer(0)]],
                            device const void* w [[buffer(1)]],
                            device ushort* y [[buffer(2)]],
                            constant DsDenseNorm* a [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    x = (const device ushort*)((const device uchar*)x + a->xoff);
    w = (const device void*)((const device uchar*)w + a->woff);
    y = (device ushort*)((device uchar*)y + a->yoff);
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

/* cast bf16 -> bf16: the same-dtype staging copy, same bits as libref's ldt/stt round trip. */
kernel void ds_cast_bf16(device const ushort* x [[buffer(0)]],
                         device ushort* y [[buffer(1)]],
                         constant DsCastA* a [[buffer(2)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const long m = (long)gid.y, i = (long)gid.x;
    if (m >= a->M || i >= a->n) return;
    y[m * a->yp + i] = ds77_bf16(ds77_bf(x[m * a->xp + i]));
}

/* Slice 160: f32 -> bf16 store for the bf16 gemm_nt NAX path (its tensor accumulator stores f32). */
kernel void ds_cast_f32_bf16(device const float* x [[buffer(0)]],
                             device ushort* y [[buffer(1)]],
                             constant DsCastA* a [[buffer(2)]],
                             uint2 gid [[thread_position_in_grid]]) {
    y = (device ushort*)((device uchar*)y + a->yoff);
    const long m = (long)gid.y, i = (long)gid.x;
    if (m >= a->M || i >= a->n) return;
    y[m * a->yp + i] = ds77_bf16(x[m * a->xp + i]);
}

/* mul_weight: y = x * w, w a scalar or one row (bf16), fp32 multiply, one bf16 round. */
struct DsMulWA { long xp, yp, n, M, xoff, woff, yoff; int has_row; int wf32; };
kernel void ds_mul_weight_bf16(device const ushort* x [[buffer(0)]],
                               device const void* wb [[buffer(1)]],
                               device ushort* y [[buffer(2)]],
                               constant DsMulWA* a [[buffer(3)]],
                               uint2 gid [[thread_position_in_grid]]) {
    x = (const device ushort*)((const device uchar*)x + a->xoff);
    const device uchar* w = (const device uchar*)wb + a->woff;
    y = (device ushort*)((device uchar*)y + a->yoff);
    const long m = (long)gid.y, i = (long)gid.x;
    if (m >= a->M || i >= a->n) return;
    const long wi = a->has_row ? i : 0;
    const float wv = a->wf32 ? ((const device float*)w)[wi] : ds77_bf(((const device ushort*)w)[wi]);
    y[m * a->yp + i] = ds77_bf16(ds77_bf(x[m * a->xp + i]) * wv);
}

/* sample_argmax: greedy pick, ties to the lowest id, NaN skipped; one threadgroup per row. */
kernel void ds_sample_argmax_f32(device const float* lg [[buffer(0)]],
                                 device int* tok [[buffer(1)]],
                                 constant DsArgmaxA* a [[buffer(2)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    const long m = (long)row;
    if (m >= a->M) return;
    const device float* r = lg + m * a->ld;
    float best = -INFINITY;
    int bi = -1;
    for (long i = (long)tid; i < a->n; i += 256) {
        const float v = r[i];
        if (isnan(v)) continue;
        if (bi < 0 || v > best) { best = v; bi = (int)i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float ov = simd_shuffle_xor(best, off);
        const int oi = simd_shuffle_xor(bi, off);
        if (oi >= 0 && (bi < 0 || ov > best || (ov == best && oi < bi))) { best = ov; bi = oi; }
    }
    threadgroup float tb[8];
    threadgroup int ti[8];
    const uint warp = tid >> 5, lane = tid & 31u;
    if (lane == 0) { tb[warp] = best; ti[warp] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float b = tb[0];
        int id = ti[0];
        for (uint w = 1; w < 8; ++w) {
            const float ov = tb[w];
            const int oi = ti[w];
            if (oi >= 0 && (id < 0 || ov > b || (ov == b && oi < id))) { b = ov; id = oi; }
        }
        tok[m * a->tp] = id;
    }
}

/* kv_store bf16: scatter k and v into the paged bf16 cache at slot_mapping; bf16 bits copied
 * as-is (kv_store_bf16's values), a negative slot skipped. One thread a (row, dim). */
struct DsKvA { long hd, kp, vp, sb, sh, so, sd, M; int block; };
[[kernel]] void ds_kv_store_bf16(device const ushort* k [[buffer(0)]],
                                 device const ushort* vv [[buffer(1)]],
                                 device const int* sm [[buffer(2)]],
                                 device ushort* kv [[buffer(3)]],
                                 constant DsKvA* a [[buffer(4)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    const long d = (long)gid.x, t = (long)gid.y;
    if (t >= a->M || d >= a->hd) return;
    const int slot = sm[t];
    if (slot < 0) return;
    const long blk = (long)slot / a->block, off = (long)slot % a->block;
    const long cb = blk * a->sb + off * a->so;
    kv[cb + d * a->sd] = k[t * a->kp + d];
    kv[cb + (a->hd + d) * a->sd] = vv[t * a->vp + d];
}

/* fill: y[m, i] = value; the reference's f32->bf16 rounding for the bf16 form. */
struct DsFillA { long yp, n, M; float val; };
[[kernel]] void ds_fill_bf16(device ushort* y [[buffer(0)]],
                             constant DsFillA* a [[buffer(1)]],
                             uint2 gid [[thread_position_in_grid]]) {
    const long m = (long)gid.y, i = (long)gid.x;
    if (m >= a->M || i >= a->n) return;
    y[m * a->yp + i] = ds77_bf16(a->val);
}
[[kernel]] void ds_fill_f32(device float* y [[buffer(0)]],
                            constant DsFillA* a [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const long m = (long)gid.y, i = (long)gid.x;
    if (m >= a->M || i >= a->n) return;
    y[m * a->yp + i] = a->val;
}

/* gather_rows bf16: y[m] = pool[idx[m]]; a negative idx writes zero; the ref's ldt/stt round trip. */
struct DsGatherA { long xp, yp, n, M, pool, ip; };
[[kernel]] void ds_gather_rows_bf16(device const ushort* x [[buffer(0)]],
                                    device const int* idx [[buffer(1)]],
                                    device ushort* y [[buffer(2)]],
                                    constant DsGatherA* a [[buffer(3)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    const long m = (long)gid.y, i = (long)gid.x;
    if (m >= a->M || i >= a->n) return;
    const int r = idx[m * a->ip];
    if (r < 0) { y[m * a->yp + i] = 0; return; }
    if ((long)r < a->pool) y[m * a->yp + i] = ds77_bf16(ds77_bf(x[(long)r * a->xp + i]));
    else y[m * a->yp + i] = 0;
}

/* mhc_contract bf16: x[r,i] = mean over the hc streams h[r, s*n + i], rounded once. */
struct DsContractA { long hp, xp, n, hc, M; };
[[kernel]] void ds_mhc_contract_bf16(device const ushort* h [[buffer(0)]],
                                     device ushort* x [[buffer(1)]],
                                     constant DsContractA* a [[buffer(2)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    const long r = (long)gid.y, i = (long)gid.x;
    if (r >= a->M || i >= a->n) return;
    float v = 0.0f;
    for (long j = 0; j < a->hc; ++j) v += ds77_bf(h[r * a->hp + j * a->n + i]);
    x[r * a->xp + i] = ds77_bf16(v / (float)a->hc);
}

/* qsa_tail_store f32: state[sidx[s]][0][pos[t] % ring] = k[t] for the last `ring` rows of a seq. */
struct DsTailA { long n, ratio, ring, T, S, cp, pp, sx, k0, k1, s0, s2, s3; };
[[kernel]] void ds_qsa_tail_store_f32(device const float* k [[buffer(0)]],
                                      device const int* pos [[buffer(1)]],
                                      device const int* cu [[buffer(2)]],
                                      device float* st [[buffer(3)]],
                                      device const int* sx [[buffer(4)]],
                                      constant DsTailA* a [[buffer(5)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    const long d = (long)gid.x, t = (long)gid.y;
    if (t >= a->T || d >= a->n) return;
    long s = -1;
    for (long i = 0; i < a->S; ++i) {
        const long c0 = (long)cu[i * a->cp], c1 = (long)cu[(i + 1) * a->cp];
        if (t >= c0 && t < c1) { s = i; break; }
    }
    if (s < 0) return;
    if (t < (long)cu[(s + 1) * a->cp] - a->ring) return;
    const long si = (long)sx[s * a->sx];
    if (si < 0) return;
    const long p = (long)pos[t * a->pp];
    if (p < 0) return;
    st[si * a->s0 + (p % a->ring) * a->s2 + d * a->s3] =
        k[t * a->k0 + d * a->k1];
}

/* qsa_work f32: work items per sequence's completing blocks; page/bpos/nc and the staged keys. */
struct DsQsaWA { long n, ratio, ring, T, S, cp, pp, sx, sl0, sl2, sl3, bt0, bt1,
                 stg0, stg1, pgp, bpp, ncp, k0, k1, mw; };
[[kernel]] void ds_qsa_work_f32(device const float* k [[buffer(0)]],
                                device const int* pos [[buffer(1)]],
                                device const int* cu [[buffer(2)]],
                                device const float* tl [[buffer(3)]],
                                device const int* sx [[buffer(4)]],
                                device const int* bt [[buffer(5)]],
                                device float* stg [[buffer(6)]],
                                device int* pg [[buffer(7)]],
                                device int* bp [[buffer(8)]],
                                device int* nc [[buffer(9)]],
                                constant DsQsaWA* a [[buffer(10)]],
                                uint grp [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
    const long w = (long)grp;
    if (w < a->S && tid == 0) {
        const long t0 = (long)cu[w * a->cp], t1 = (long)cu[(w + 1) * a->cp];
        nc[w * a->ncp] = t1 > t0 ? (long)(((long)pos[(t1 - 1) * a->pp] + 1) / a->ratio) : 0;
    }
    long items = 0, ssel = -1, b = 0;
    for (long s = 0; s < a->S; ++s) {
        const long t0 = (long)cu[s * a->cp], t1 = (long)cu[(s + 1) * a->cp];
        if (t1 <= t0) continue;
        const long p0 = (long)pos[t0 * a->pp], p1 = (long)pos[(t1 - 1) * a->pp];
        const long bf = p0 / a->ratio, be = (p1 + 1) / a->ratio - 1;
        if (be < bf) continue;
        const long nb = be - bf + 1;
        if (w >= items && w < items + nb) { ssel = s; b = bf + (w - items); break; }
        items += nb;
    }
    if (ssel < 0) {
        if (tid == 0) {
            pg[w * a->pgp] = -1;
            bp[w * a->bpp] = 0;
        }
        return;
    }
    const long t0 = (long)cu[ssel * a->cp];
    const long p0 = (long)pos[t0 * a->pp];
    const long si = (long)sx[ssel * a->sx];
    if (tid == 0) {
        pg[w * a->pgp] = si < 0 ? -1 : (long)bt[ssel * a->bt0 + b * a->bt1];
        bp[w * a->bpp] = b * a->ratio;
    }
    if (si < 0) return;
    for (long i = 0; i < a->ratio; ++i) {
        const long q = b * a->ratio + i;
        for (long d = (long)tid; d < a->n; d += 256) {
            const float v = q >= p0 ? k[(t0 + q - p0) * a->k0 + d * a->k1]
                                    : tl[si * a->sl0 + (q % a->ring) * a->sl2 + d * a->sl3];
            stg[(w * a->ratio + i) * a->stg0 + d * a->stg1] = v;
        }
    }
}
