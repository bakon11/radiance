/* r4d_ds41_ggml_fuse.metal -- slice 141 decode glue folds: GGUF linear with a gptj rope epilogue
 * (gemm_nt_ggml_rope) and a GGUF gate_up linear with the clamped SwiGLU epilogue
 * (gemm_nt_ggml_gated). Own MTLLibrary (97 precedent) so r4d_ds41_ggml.metal and its decode
 * module keep their codegen; each kernel runs gemm_nt_ggml's gg_col / gg_warr_row arithmetic in
 * the same order and folds the following op on the bf16 value it leaves. */
#include <metal_stdlib>
using namespace metal;

static inline uint gg_ld16(const device uchar* p) {
    return (uint)*(const device ushort*)p;
}
static inline uint gg_ld32(const device uchar* p) {
    const device ushort* q = (const device ushort*)p;
    return (uint)q[0] | ((uint)q[1] << 16);
}
static inline uint gg_byte(uint w, int i) { return (w >> (8 * i)) & 0xffu; }
static inline int gg_sbyte(uint w, int i) {
    uint b = (w >> (8 * i)) & 0xffu;
    return (b & 0x80u) ? (int)(b | 0xffffff00u) : (int)b;
}

/* IEEE half -> float exactly, as lq::ggml::f16_to_f32 (subnormals, infinities, NaN). */
static inline float gg_h2f(uint h) {
    const uint s = (h & 0x8000u) << 16;
    const uint e = (h >> 10) & 0x1fu;
    const uint m = h & 0x3ffu;
    const float sub = as_type<float>(as_type<uint>((float)m * 0x1p-24f) | s);
    const uint nb = e == 0x1fu ? (s | 0x7f800000u | (m << 13))
                                : (s | ((e + 112u) << 23) | (m << 13));
    return e == 0u ? sub : as_type<float>(nb);
}

/* Rounded once to bf16 as bf16_hi_rne_nan: RNE with NaN kept quiet. */
static inline ushort gg_bf16(float v) {
    const uint u = as_type<uint>(v);
    const uint r = u + 0x7fffu + ((u >> 16) & 1u);
    const uint is_nan = ((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x7fffffu) != 0u);
    return (ushort)((is_nan ? (u | 0x400000u) : r) >> 16);
}
static inline float gg_bf2f(ushort b) { return as_type<float>((uint)b << 16); }
static inline uint gg_parity(uint sx) {
    uint x = sx ^ (sx >> 4);
    x ^= x >> 2;
    x ^= x >> 1;
    return x & 1u;
}

template <int T> struct Gg;

/* Slice 112d dense decode-band types (0 q8_0, 1 q5_K, 2 q6_K), same structs as ggml.metal. */
template <> struct Gg<0> {
    enum { QK = 32, BB = 34, UPB = 1, NR = 9 };
    static inline void load(const device uchar* b, int u, thread uint* r) {
        r[0] = gg_ld16(b);
        for (int i = 0; i < 8; ++i) r[1 + i] = gg_ld32(b + 2 + 4 * i);
    }
    static inline int goff(int u, int g) { return 8 * g; }
    template <int G> static inline void dec(thread const uint* r, int u, thread float* w) {
        const float d = gg_h2f(r[0]);
        for (int t = 0; t < 8; ++t) w[t] = (float)gg_sbyte(r[1 + 2 * G + t / 4], t % 4) * d;
    }
};
template <> struct Gg<1> {
    enum { QK = 256, BB = 176, UPB = 8, NR = 10 };
    static inline void load(const device uchar* b, int u, thread uint* r) {
        const int jp = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_ld32(b); r[1] = gg_ld32(b + 4); r[2] = gg_ld32(b + 8);
        r[3] = gg_ld32(b + 12); r[4] = gg_ld32(b + 16 + l0); r[5] = gg_ld32(b + 20 + l0);
        r[6] = gg_ld32(b + 48 + 64 * jp + l0); r[7] = gg_ld32(b + 52 + 64 * jp + l0);
        r[8] = gg_ld32(b + 80 + 64 * jp + l0); r[9] = gg_ld32(b + 84 + 64 * jp + l0);
    }
    static inline int goff(int u, int g) {
        return 128 * (u >> 2) + 64 * (g >> 1) + 32 * (g & 1) + 8 * (u & 3);
    }
    template <int G> static inline void dec(thread const uint* r, int u, thread float* w) {
        constexpr int JL = G >> 1, HI = G & 1;
        const int jp = u >> 2;
        const float d = gg_h2f(r[0] & 0xffffu), dmin = gg_h2f(r[0] >> 16);
        const uint qa = gg_byte(r[1], G), qb = gg_byte(r[2], G), qc = gg_byte(r[3], G);
        const uint sc = jp ? ((qc & 0xFu) | ((qa >> 6) << 4)) : (qa & 63u);
        const uint mn = jp ? ((qc >> 4) | ((qb >> 6) << 4)) : (qb & 63u);
        const float d1 = d * (float)sc, m1 = dmin * (float)mn;
        const int hs = 4 * jp + G;
        for (int t = 0; t < 8; ++t) {
            const uint qlb = gg_byte(r[6 + 2 * JL + t / 4], t % 4);
            const uint q = HI ? (qlb >> 4) : (qlb & 0xFu);
            const uint hb = (gg_byte(r[4 + t / 4], t % 4) >> hs) & 1u;
            w[t] = d1 * (float)(int)(q + (hb << 4)) - m1;
        }
    }
};
template <> struct Gg<2> {
    enum { QK = 256, BB = 210, UPB = 8, NR = 9 };
    static inline void load(const device uchar* b, int u, thread uint* r) {
        const int h = u >> 2, l0 = 8 * (u & 3);
        r[0] = gg_ld32(b + 64 * h + l0); r[1] = gg_ld32(b + 64 * h + l0 + 4);
        r[2] = gg_ld32(b + 64 * h + 32 + l0); r[3] = gg_ld32(b + 64 * h + 36 + l0);
        r[4] = gg_ld32(b + 128 + 32 * h + l0); r[5] = gg_ld32(b + 132 + 32 * h + l0);
        r[6] = gg_ld32(b + 192 + 8 * h); r[7] = gg_ld32(b + 196 + 8 * h);
        r[8] = gg_ld16(b + 208);
    }
    static inline int goff(int u, int g) { return 128 * (u >> 2) + 32 * g + 8 * (u & 3); }
    template <int G> static inline void dec(thread const uint* r, int u, thread float* w) {
        const int is = (u & 3) >> 1;
        const int sc = gg_sbyte(G < 2 ? r[6] : r[7], 2 * (G & 1) + is);
        const float ds = gg_h2f(r[8]) * (float)sc;
        for (int t = 0; t < 8; ++t) {
            const uint qlb = gg_byte(r[(G & 1) * 2 + t / 4], t % 4);
            const uint nib = G >= 2 ? (qlb >> 4) : (qlb & 0xFu);
            const uint hb = (gg_byte(r[4 + t / 4], t % 4) >> (2 * G)) & 3u;
            w[t] = ds * (float)((int)(nib | (hb << 4)) - 32);
        }
    }
};

/* IQ2_XXS. */

static inline ushort gg_swiglu(float g, float u, float limit) {
    const float gc = g < limit ? g : limit;
    const float uc = u < -limit ? -limit : (u > limit ? limit : u);
    return gg_bf16((gc / (1.0f + precise::exp(-gc))) * uc);
}

struct GgRopeArgs {
    long x_ld, w_ld, y_ld, M, N, K, type;
    long rot, off, hd, cp, cst, ps, tab;
    ulong csp, psp;
};
struct GgGatedArgs { long x_ld, w_ld, y_ld, M, N, K, type; float limit; };

/* gg_col_body's scalar (block, unit, group) order, then the q_rope epilogue on the bf16 column it
 * stores: ds41_rope_rows over adjacent columns (the pair's other lane by shuffle). */
template <int T, int M>
static inline void gg_col_rope_row(const device ushort* x, const device uchar* wr,
                                   device ushort* y, long n, constant GgRopeArgs* a, uint lane) {
    using Q = Gg<T>;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    const int nb = (int)a->K / Q::QK;
    for (int b = 0; b < nb; ++b) {
        const device uchar* blk = wr + (long)b * Q::BB;
        const int kb = b * Q::QK;
        for (int u = 0; u < Q::UPB; ++u) {
            uint raw[Q::NR];
            Q::load(blk, u, raw);
            float wv[8];
#pragma unroll(1)
            for (int G = 0; G < 4; ++G) {
                if (G == 0)      Q::template dec<0>(raw, u, wv);
                else if (G == 1) Q::template dec<1>(raw, u, wv);
                else if (G == 2) Q::template dec<2>(raw, u, wv);
                else             Q::template dec<3>(raw, u, wv);
                const int bg = kb + Q::goff(u, G);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const device ushort* xm = x + (long)m * a->x_ld;
                    float sv = 0.0f;
#pragma unroll
                    for (int t = 0; t < 8; ++t) sv += wv[t] * gg_bf2f(xm[bg + t]);
                    acc[m] += sv;
                }
            }
        }
    }
    const device int* pos = (const device int*)(ulong)a->psp;
    const device float* cs = (const device float*)(ulong)a->csp;
    const long hd = a->hd, off = a->off, rot = a->rot, hrot = rot >> 1;
    const int hh = (int)(n / hd), d = (int)(n - (long)hh * hd - off);
    const bool rotp = d >= 0 && d < (int)rot;
    const int pi = d >> 1;
    const bool is_a = (d & 1) == 0;
    for (int m = 0; m < M; ++m) {
        const ushort bb = gg_bf16(acc[m]);
        float v = gg_bf2f(bb);
        const float vp = simd_shuffle_xor(v, (ushort)1);
        const long p = pos[(long)m * a->ps];
        if (rotp && p >= 0 && p < a->tab) {
            const float c = cs[p * a->cp + (long)pi * a->cst];
            const float sn = cs[p * a->cp + (long)(hrot + pi) * a->cst];
            const float va = is_a ? v : vp, vb = is_a ? vp : v;
            v = gg_bf2f(gg_bf16(is_a ? (va * c - vb * sn) : (va * sn + vb * c)));
        }
        y[(long)m * a->y_ld + n] = gg_bf16(v);
    }
}

#define GG_COL_ROPE_KERNEL(NAME, M)                                                       \
[[kernel]] void NAME(device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]], \
                     device ushort* y [[buffer(2)]], constant GgRopeArgs* a [[buffer(3)]], \
                     uint tg [[threadgroup_position_in_grid]],                            \
                     uint tid [[thread_index_in_threadgroup]]) {                          \
    const long n = (long)tg * 32 + (long)tid;                                             \
    if (n >= a->N) return;                                                                \
    switch ((int)a->type) {                                                               \
        case 0: gg_col_rope_row<0, M>(x, w + n * a->w_ld, y, n, a, tid); break;           \
        case 1: gg_col_rope_row<1, M>(x, w + n * a->w_ld, y, n, a, tid); break;           \
        case 2: gg_col_rope_row<2, M>(x, w + n * a->w_ld, y, n, a, tid); break;           \
        default: break;                                                                   \
    }                                                                                     \
}
GG_COL_ROPE_KERNEL(gg_col_rope_m2_bf16, 2)
GG_COL_ROPE_KERNEL(gg_col_rope_m3_bf16, 3)
GG_COL_ROPE_KERNEL(gg_col_rope_m4_bf16, 4)
GG_COL_ROPE_KERNEL(gg_col_rope_m5_bf16, 5)
GG_COL_ROPE_KERNEL(gg_col_rope_m6_bf16, 6)

/* gg_warr_row's 32-chain order, one warp a row (warp 0 gate, warp 1 up), the pair's bf16
 * values into threadgroup memory and the clamped SwiGLU on them: same twice-gg_warr_row arithmetic
 * with the old kernel's warp count. */
template <int T, int M>
static inline void gg_gated_half(const device ushort* x, const device uchar* wr,
                                 constant GgGatedArgs* a, uint lane, threadgroup float* sv,
                                 int warp) {
    using Q = Gg<T>;
    const int K = (int)a->K;
    const int U = K / 32;
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int UU = (int)lane; UU < U; UU += 32) {
        const int b = UU / Q::UPB, u = UU - b * Q::UPB;
        uint raw[Q::NR];
        Q::load(wr + (long)b * Q::BB, u, raw);
        float wv[32];
        Q::template dec<0>(raw, u, wv);
        Q::template dec<1>(raw, u, wv + 8);
        Q::template dec<2>(raw, u, wv + 16);
        Q::template dec<3>(raw, u, wv + 24);
        const int kb = b * Q::QK;
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const device ushort* xm = x + (long)m * a->x_ld;
            float v = acc[m];
#pragma unroll
            for (int G = 0; G < 4; ++G) {
                const int base = kb + Q::goff(u, G);
                float sg = 0.0f;
#pragma unroll
                for (int t = 0; t < 8; ++t) sg += wv[8 * G + t] * gg_bf2f(xm[base + t]);
                v += sg;
            }
            acc[m] = v;
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        v += simd_shuffle_xor(v, (ushort)1);
        v += simd_shuffle_xor(v, (ushort)2);
        v += simd_shuffle_xor(v, (ushort)4);
        v += simd_shuffle_xor(v, (ushort)8);
        v += simd_shuffle_xor(v, (ushort)16);
        if (lane == 0) sv[warp * M + m] = v;
    }
}

template <int T, int M>
static inline void gg_warr_gated_body(const device ushort* x, const device uchar* w,
                                      device ushort* y, uint n, constant GgGatedArgs* a,
                                      uint tid, threadgroup float* sv) {
    const uint warp = tid >> 5, lane = tid & 31;
    const long nn = a->N / 2;
    if ((long)n >= nn) return;
    gg_gated_half<T, M>(x, w + ((long)n + (warp ? nn : 0)) * a->w_ld, a, lane, sv, (int)warp);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        const float limit = a->limit;
        for (int m = 0; m < M; ++m)
            y[(long)m * a->y_ld + n] =
                gg_swiglu(gg_bf2f(gg_bf16(sv[m])), gg_bf2f(gg_bf16(sv[M + m])), limit);
    }
}

#define GG_WARR_GATED_KERNEL(NAME, M)                                                     \
[[kernel, max_total_threads_per_threadgroup(64)]]                                         \
void NAME(device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]],      \
          device ushort* y [[buffer(2)]], constant GgGatedArgs* a [[buffer(3)]],          \
          uint n [[threadgroup_position_in_grid]],                                        \
          uint tid [[thread_index_in_threadgroup]]) {                                     \
    threadgroup float sv[2 * (M)];                                                        \
    switch ((int)a->type) {                                                               \
        case 0: gg_warr_gated_body<0, M>(x, w, y, n, a, tid, sv); break;                  \
        case 1: gg_warr_gated_body<1, M>(x, w, y, n, a, tid, sv); break;                  \
        case 2: gg_warr_gated_body<2, M>(x, w, y, n, a, tid, sv); break;                  \
        default: break;                                                                   \
    }                                                                                     \
}
GG_WARR_GATED_KERNEL(gg_warr_gated_m2_bf16, 2)
GG_WARR_GATED_KERNEL(gg_warr_gated_m3_bf16, 3)
GG_WARR_GATED_KERNEL(gg_warr_gated_m4_bf16, 4)
GG_WARR_GATED_KERNEL(gg_warr_gated_m5_bf16, 5)
GG_WARR_GATED_KERNEL(gg_warr_gated_m6_bf16, 6)
