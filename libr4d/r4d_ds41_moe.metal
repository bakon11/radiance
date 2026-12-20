#pragma clang fp contract(off)
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

typedef ushort u16;
typedef uint u32;
typedef ulong u64;

/* Slice 75: MoE scatter/gather, canonical MXFP4 experts (mxfp4a8) and the fp8 activation
 * quantiser on Metal. Scalar forms: f32 accumulation per the rows, bf16 at stores. */

static inline u16 ds_bf16(float f) {
    const u32 u = as_type<u32>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x0040u);
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static inline float ds_bf(u16 h) { return as_type<float>((u32)h << 16); }
static inline float ds_maxf(float a, float b) { return (a < b) ? b : a; }
static inline u32 ds_to_e4m3(float f) {
    const u32 u = as_type<u32>(f);
    const u32 s = (u >> 24) & 0x80u;
    const u32 a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7fu;
    if (a >= 0x43e00000u) return s | 0x7eu;
    const int e = (int)(a >> 23) - 127;
    u32 m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {
        const int sh = -6 - e + 20;
        m |= 0x800000u;
        const u32 lo = m & ((1u << sh) - 1u), hf = 1u << (sh - 1);
        u32 q = m >> sh;
        if (lo > hf || (lo == hf && (q & 1u))) ++q;
        return s | q;
    }
    u32 q = m >> 20;
    const u32 lo = m & 0xfffffu;
    int ee = e + 7;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return s | 0x7eu;
    return s | ((u32)ee << 3) | q;
}
static inline float ds_e4m3(u32 b) {
    const u32 s = (b >> 7) << 31;
    const u32 e = (b >> 3) & 0xfu;
    u32 m = b & 0x7u, u;
    if (e == 0u) {
        if (m == 0u) u = s;
        else {
            int sh = 0;
            while (!(m & 0x8u)) { m <<= 1; ++sh; }
            m &= 0x7u;
            u = s | ((u32)(127 - 6 - sh) << 23) | (m << 20);
        }
    } else if (e == 0xfu && m == 0x7u) {
        u = s | 0x7fc00000u;
    } else {
        u = s | ((e - 7u + 127u) << 23) | (m << 20);
    }
    return as_type<float>(u);
}
static inline float ds_e8m0(u32 e) {
    if (e == 0xffu) return as_type<float>(0x7fc00000u);
    return as_type<float>(e ? e << 23 : 0x00400000u);
}
static inline float ds_e2m1(u32 nib) {
    const float mags[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = mags[nib & 7u];
    return (nib & 8u) ? -v : v;
}
static inline float ds_ue8m0_ceil(float raw) {
    if (raw < 1.17549435e-38f) raw = 1.17549435e-38f;
    const u32 bits = as_type<u32>(raw);
    u32 e = (bits & 0x7f800000u) + ((bits & 0x7fffffu) ? 0x800000u : 0u);
    if (e > 0x7f000000u) e = 0x7f000000u;
    return as_type<float>(e);
}

/* ---------------- moe_scatter / moe_scatter_inv: one threadgroup, one thread (T is the step's
 * slot count); a serial stable sort is exact and cheap at the decode T the daily config uses. */
struct DsScatA { long T; int ne, base, has_inv, nprot, ep[8]; };
static inline int ds_sort_place(int e, int ne, int nprot, constant int* ep) {
    int below = 0;
    for (int j = 0; j < nprot; ++j) {
        if (ep[j] == e) return ne - nprot + j;
        below += (ep[j] < e);
    }
    return e - below;
}
[[kernel]] void ds_moe_scatter(device const int* ids [[buffer(0)]], device int* sorted [[buffer(1)]],
                               device int* off [[buffer(2)]], device int* cnt [[buffer(3)]],
                               device int* inv [[buffer(4)]], constant DsScatA* a [[buffer(5)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    const long T = a->T;
    const int ne = a->ne;
    threadgroup int sh_cnt[512];
    threadgroup int sh_off[512];
    threadgroup int sh_seen[512];
    for (int e = 0; e < ne; ++e) sh_cnt[e] = 0;
    for (long i = 0; i < T; ++i) {
        const int id = ids[i] - a->base;
        if (id >= 0 && id < ne) sh_cnt[ds_sort_place(id, ne, a->nprot, a->ep)]++;
    }
    int carry = 0;
    for (int e = 0; e < ne; ++e) {
        sh_off[e] = carry;
        off[e] = carry;
        cnt[e] = sh_cnt[e];
        sh_seen[e] = 0;
        carry += sh_cnt[e];
    }
    off[ne] = carry;
    for (long i = (long)carry; i < T; ++i) sorted[i] = -1;
    for (long i = 0; i < T; ++i) {
        const int id = ids[i] - a->base;
        if (id < 0 || id >= ne) {
            if (a->has_inv) inv[i] = -1;
            continue;
        }
        const int p = ds_sort_place(id, ne, a->nprot, a->ep);
        const int at = sh_off[p] + sh_seen[p]++;
        sorted[at] = (int)i;
        if (a->has_inv) inv[i] = at;
    }
}

/* ---------------- moe_gather / moe_gather_inv */
struct DsGathA { long M, n, top_k, ye_ld, ew_ld, y_ld, sh_ld, sg_ld; int f32ew, has_sh, sig; };
[[kernel]] void ds_gather_inv_clear(device int* inv [[buffer(0)]], constant DsGathA* a [[buffer(1)]],
                                    uint gid [[thread_position_in_grid]]) {
    const long T = a->M * a->top_k;
    if ((long)gid < T) inv[gid] = -1;
}
[[kernel]] void ds_gather_inv_scatter(device const int* sorted [[buffer(0)]], device int* inv [[buffer(1)]],
                                      constant DsGathA* a [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const long T = a->M * a->top_k;
    if ((long)gid >= T) return;
    const int i = sorted[gid];
    if (i >= 0 && i < (int)T) inv[i] = (int)gid;
}
[[kernel]] void ds_moe_gather(device const ushort* ye [[buffer(0)]], device const void* ew [[buffer(1)]],
                              device const int* inv [[buffer(2)]], device const ushort* sh [[buffer(3)]],
                              device const ushort* sg [[buffer(4)]], device ushort* y [[buffer(5)]],
                              constant DsGathA* a [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    const long t = (long)gid / a->n, c = (long)gid % a->n;
    if (t >= a->M) return;
    float acc = 0.0f;
    for (long j = 0; j < a->top_k; ++j) {
        const int i = inv[t * a->top_k + j];
        if (i < 0) continue;
        const float w = a->f32ew ? ((const device float*)ew)[t * a->ew_ld + j]
                                 : ds_bf(((const device ushort*)ew)[t * a->ew_ld + j]);
        const float v = ds_bf(ye[(long)i * a->ye_ld + c]);
        if (a->f32ew) acc = fma(w, v, acc);
        else acc += w * v;
    }
    const u16 g = ds_bf16(acc);
    if (!a->has_sh) {
        y[t * a->y_ld + c] = g;
        return;
    }
    const float v0 = ds_bf(sg[t * a->sg_ld]);
    const float gate = a->sig ? (1.0f / (1.0f + precise::exp(-v0))) : v0;
    const u16 p = ds_bf16(ds_bf(sh[t * a->sh_ld + c]) * gate);
    y[t * a->y_ld + c] = ds_bf16(ds_bf(p) + ds_bf(g));
}

/* ---------------- moe_gemm_mxfp4a8: scalar canonical MXFP4 decode, activations E4M3 with scales
 * per a_group (128 or 32); each output (row, col) walks k ascending. */
struct DsMxMoeA {
    long T, N, K, ag, ar, asr, yr, arows;
    long wstep[2], wrow[2], sstep[2], srow[2];
    int ne, top, parts, sorted_a, nn0, nn1, kk0, kk1;
};
[[kernel]] void ds_moe_gemm_mxfp4(device const uchar* aq [[buffer(0)]], device const float* as [[buffer(1)]],
                                  device const uchar* w0 [[buffer(2)]], device const uchar* s0 [[buffer(3)]],
                                  device const uchar* w1 [[buffer(4)]], device const uchar* s1 [[buffer(5)]],
                                  device const int* sorted [[buffer(6)]], device const int* off [[buffer(7)]],
                                  device ushort* y [[buffer(8)]], constant DsMxMoeA* a [[buffer(9)]],
                                  uint gid [[thread_position_in_grid]]) {
    const long T = a->T, N = a->N;
    const long r = (long)gid / N, n0 = (long)gid % N;
    if (r >= T) return;
    const long flat = sorted[r];
    long e = -1;
    if (flat >= 0) {
        for (int q = 0; q < a->ne; ++q) {
            if (r < (long)off[q + 1]) { e = q; break; }
        }
        if (e >= 0 && (long)off[a->ne] <= r) e = -1;
    }
    if (e < 0) { y[r * a->yr + n0] = 0; return; }
    const int cls = (int)(e & 1);
    const long ar = a->sorted_a ? r : flat / a->top;
    if (ar < 0 || ar >= a->arows) { y[r * a->yr + n0] = 0; return; }
    const long pw = N / a->parts;
    const long nclass = cls ? a->nn1 : a->nn0;
    const long cw = nclass / a->parts;
    const long within = n0 % pw, part = n0 / pw;
    if (within >= cw) { y[r * a->yr + n0] = 0; return; }
    const long wn = part * cw + within;
    const long kc = cls ? a->kk1 : a->kk0;
    const device uchar* wp = cls ? w1 : w0;
    const device uchar* sp = cls ? s1 : s0;
    /* A weight-table operand carries an array of per-expert pointers (stride 0 on the expert
     * axis), so a zero step marks it and its pointer is loaded instead of added to a base. */
    const device uchar* wr = a->wstep[cls] == 0
        ? (const device uchar*)(ulong)((device const ulong*)wp)[e / 2] + wn * a->wrow[cls]
        : wp + (e / 2) * a->wstep[cls] + wn * a->wrow[cls];
    const device uchar* sr = a->sstep[cls] == 0
        ? (const device uchar*)(ulong)((device const ulong*)sp)[e / 2] + wn * a->srow[cls]
        : sp + (e / 2) * a->sstep[cls] + wn * a->srow[cls];
    const device uchar* arp = aq + ar * a->ar;
    const device float* asp = as + ar * a->asr;
    float acc = 0.0f;
    for (long k = 0; k < kc; ++k) {
        const float av = ds_e4m3(arp[k]);
        const float asc = asp[k / a->ag];
        const u32 nib = ((u32)wr[k >> 1] >> ((k & 1) * 4)) & 0xfu;
        const float wv = ds_e2m1(nib) * ds_e8m0(sr[k >> 5]);
        acc += (av * asc) * wv;
    }
    y[r * a->yr + n0] = ds_bf16(acc);
}

/* ---------------- quant_act_fp8 (group 128 or 32, ue8m0 optional) */
struct DsQActA { long M, K, xld, qld, sld; int grp, ue8m0, nkb; };
[[kernel]] void ds_quant_act_fp8(device const ushort* x [[buffer(0)]], device uchar* q [[buffer(1)]],
                                 device float* s [[buffer(2)]], constant DsQActA* a [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    const int kb = (int)(gid % (uint)a->nkb);
    const long row = (long)(gid / (uint)a->nkb);
    if (row >= a->M) return;
    const long c0 = (long)kb * a->grp;
    const long cend = c0 + a->grp < a->K ? c0 + a->grp : a->K;
    float m = 0.0f;
    for (long c = c0; c < cend; ++c) m = ds_maxf(m, fabs(ds_bf(x[row * a->xld + c])));
    const float sc = m > 0.0f ? (a->ue8m0 ? ds_ue8m0_ceil(m * (1.0f / 448.0f)) : m * (1.0f / 448.0f)) : 1.0f;
    s[row * a->sld + kb] = sc;
    const float inv = 1.0f / sc;
    for (long c = c0; c < cend; ++c) {
        const float v = ds_bf(x[row * a->xld + c]) * inv;
        const float vc = v < -448.0f ? -448.0f : (v > 448.0f ? 448.0f : v);
        q[row * a->qld + c] = (uchar)ds_to_e4m3(vc);
    }
}

/* ---------------- row_topk (f32, exact reference selection order; slice 83) */
struct DsTopkA { long ld; int M, N, R, off, has_pairs; };
[[kernel]] void ds_rowtopk_f32(device const float* X [[buffer(0)]],
                               device float* OV [[buffer(1)]],
                               device int* OI [[buffer(2)]],
                               device float* OP [[buffer(3)]],
                               constant DsTopkA* a [[buffer(4)]],
                               uint row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    if ((long)row >= (long)a->M) return;
    const long m = (long)row;
    const int N = a->N, R = a->R;
    const device float* x = X + m * a->ld;
    threadgroup float cv[256];
    threadgroup int ci[256];
    threadgroup float pv;
    threadgroup int pi;
    if (tid == 0) { pv = INFINITY; pi = -1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < R; ++r) {
        const float pvv = pv;
        const int pii = pi;
        float bv = 0.0f;
        int bi = -1;
        for (int i = (int)tid; i < N; i += 256) {
            const float v = x[i];
            if (isnan(v)) continue;
            if (v > pvv) continue;
            if (v == pvv && i <= pii) continue;
            if (bi < 0 || v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        cv[tid] = bv; ci[tid] = bi;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float rv = 0.0f;
            int ri = -1;
            for (int t = 0; t < 256; ++t) {
                const int ti = ci[t];
                if (ti < 0) continue;
                const float tv = cv[t];
                if (ri < 0 || tv > rv || (tv == rv && ti < ri)) { rv = tv; ri = ti; }
            }
            const long o = m * R + r;
            int id = -1;
            float ov = -INFINITY;
            if (ri >= 0) { id = ri + a->off; ov = rv; pv = rv; pi = ri; }
            OV[o] = ov;
            OI[o] = id;
            if (a->has_pairs) {
                OP[2 * o] = as_type<float>(id);
                OP[2 * o + 1] = ov;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
