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
    const u32 m = nib & 7u;
    const float mag = (m < 4u) ? (float)(int)m * 0.5f
                               : as_type<float>(((126u + (m >> 1)) << 23) | ((m & 1u) << 22));
    return (nib & 8u) ? -mag : mag;
}
static constant u32 DS_E4M3_BITS[256] = {
    0x00000000u, 0x3b000000u, 0x3b800000u, 0x3bc00000u, 0x3c000000u, 0x3c200000u, 0x3c400000u, 0x3c600000u,
    0x3c800000u, 0x3c900000u, 0x3ca00000u, 0x3cb00000u, 0x3cc00000u, 0x3cd00000u, 0x3ce00000u, 0x3cf00000u,
    0x3d000000u, 0x3d100000u, 0x3d200000u, 0x3d300000u, 0x3d400000u, 0x3d500000u, 0x3d600000u, 0x3d700000u,
    0x3d800000u, 0x3d900000u, 0x3da00000u, 0x3db00000u, 0x3dc00000u, 0x3dd00000u, 0x3de00000u, 0x3df00000u,
    0x3e000000u, 0x3e100000u, 0x3e200000u, 0x3e300000u, 0x3e400000u, 0x3e500000u, 0x3e600000u, 0x3e700000u,
    0x3e800000u, 0x3e900000u, 0x3ea00000u, 0x3eb00000u, 0x3ec00000u, 0x3ed00000u, 0x3ee00000u, 0x3ef00000u,
    0x3f000000u, 0x3f100000u, 0x3f200000u, 0x3f300000u, 0x3f400000u, 0x3f500000u, 0x3f600000u, 0x3f700000u,
    0x3f800000u, 0x3f900000u, 0x3fa00000u, 0x3fb00000u, 0x3fc00000u, 0x3fd00000u, 0x3fe00000u, 0x3ff00000u,
    0x40000000u, 0x40100000u, 0x40200000u, 0x40300000u, 0x40400000u, 0x40500000u, 0x40600000u, 0x40700000u,
    0x40800000u, 0x40900000u, 0x40a00000u, 0x40b00000u, 0x40c00000u, 0x40d00000u, 0x40e00000u, 0x40f00000u,
    0x41000000u, 0x41100000u, 0x41200000u, 0x41300000u, 0x41400000u, 0x41500000u, 0x41600000u, 0x41700000u,
    0x41800000u, 0x41900000u, 0x41a00000u, 0x41b00000u, 0x41c00000u, 0x41d00000u, 0x41e00000u, 0x41f00000u,
    0x42000000u, 0x42100000u, 0x42200000u, 0x42300000u, 0x42400000u, 0x42500000u, 0x42600000u, 0x42700000u,
    0x42800000u, 0x42900000u, 0x42a00000u, 0x42b00000u, 0x42c00000u, 0x42d00000u, 0x42e00000u, 0x42f00000u,
    0x43000000u, 0x43100000u, 0x43200000u, 0x43300000u, 0x43400000u, 0x43500000u, 0x43600000u, 0x43700000u,
    0x43800000u, 0x43900000u, 0x43a00000u, 0x43b00000u, 0x43c00000u, 0x43d00000u, 0x43e00000u, 0x7fc00000u,
    0x80000000u, 0xbb000000u, 0xbb800000u, 0xbbc00000u, 0xbc000000u, 0xbc200000u, 0xbc400000u, 0xbc600000u,
    0xbc800000u, 0xbc900000u, 0xbca00000u, 0xbcb00000u, 0xbcc00000u, 0xbcd00000u, 0xbce00000u, 0xbcf00000u,
    0xbd000000u, 0xbd100000u, 0xbd200000u, 0xbd300000u, 0xbd400000u, 0xbd500000u, 0xbd600000u, 0xbd700000u,
    0xbd800000u, 0xbd900000u, 0xbda00000u, 0xbdb00000u, 0xbdc00000u, 0xbdd00000u, 0xbde00000u, 0xbdf00000u,
    0xbe000000u, 0xbe100000u, 0xbe200000u, 0xbe300000u, 0xbe400000u, 0xbe500000u, 0xbe600000u, 0xbe700000u,
    0xbe800000u, 0xbe900000u, 0xbea00000u, 0xbeb00000u, 0xbec00000u, 0xbed00000u, 0xbee00000u, 0xbef00000u,
    0xbf000000u, 0xbf100000u, 0xbf200000u, 0xbf300000u, 0xbf400000u, 0xbf500000u, 0xbf600000u, 0xbf700000u,
    0xbf800000u, 0xbf900000u, 0xbfa00000u, 0xbfb00000u, 0xbfc00000u, 0xbfd00000u, 0xbfe00000u, 0xbff00000u,
    0xc0000000u, 0xc0100000u, 0xc0200000u, 0xc0300000u, 0xc0400000u, 0xc0500000u, 0xc0600000u, 0xc0700000u,
    0xc0800000u, 0xc0900000u, 0xc0a00000u, 0xc0b00000u, 0xc0c00000u, 0xc0d00000u, 0xc0e00000u, 0xc0f00000u,
    0xc1000000u, 0xc1100000u, 0xc1200000u, 0xc1300000u, 0xc1400000u, 0xc1500000u, 0xc1600000u, 0xc1700000u,
    0xc1800000u, 0xc1900000u, 0xc1a00000u, 0xc1b00000u, 0xc1c00000u, 0xc1d00000u, 0xc1e00000u, 0xc1f00000u,
    0xc2000000u, 0xc2100000u, 0xc2200000u, 0xc2300000u, 0xc2400000u, 0xc2500000u, 0xc2600000u, 0xc2700000u,
    0xc2800000u, 0xc2900000u, 0xc2a00000u, 0xc2b00000u, 0xc2c00000u, 0xc2d00000u, 0xc2e00000u, 0xc2f00000u,
    0xc3000000u, 0xc3100000u, 0xc3200000u, 0xc3300000u, 0xc3400000u, 0xc3500000u, 0xc3600000u, 0xc3700000u,
    0xc3800000u, 0xc3900000u, 0xc3a00000u, 0xc3b00000u, 0xc3c00000u, 0xc3d00000u, 0xc3e00000u, 0xffc00000u,
};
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

/* Block-parallel stable counting sort, bit-identical to the serial one above: a block of the
 * slots gives its per-expert counts (count), one threadgroup makes the offsets and per-block
 * bases (prefix), and each block then places its own slots in original order (place). One
 * thread an expert inside each block; T/512 blocks run across the GPU. Scratch is
 * B * ne ints for the counts followed by B * ne ints for the per-block bases. */
struct DsScat2A { long T; int ne, base, has_inv, nprot, ep[8]; int B, C; };

[[kernel]] void ds_moe_scatter_count(device const int* ids [[buffer(0)]], device int* sorted [[buffer(1)]],
                                     device int* off [[buffer(2)]], device int* cnt [[buffer(3)]],
                                     device int* inv [[buffer(4)]], device int* scratch [[buffer(5)]],
                                     constant DsScat2A* a [[buffer(6)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_position_in_threadgroup]],
                                     uint nt [[threads_per_threadgroup]]) {
    const int e = (int)tid;
    const long chunk = (long)a->C;
    const long lo = (long)tg * chunk;
    const long hi = min(a->T, lo + chunk);
    int c = 0;
    if (e < a->ne) {
        long i = lo;
        for (; i + 8 <= hi; i += 8) {
            const int x0 = ids[i], x1 = ids[i+1], x2 = ids[i+2], x3 = ids[i+3];
            const int x4 = ids[i+4], x5 = ids[i+5], x6 = ids[i+6], x7 = ids[i+7];
#define SCAT_CNT(x, k) do { const int id = (x) - a->base; \
    if (id >= 0 && id < a->ne && ds_sort_place(id, a->ne, a->nprot, a->ep) == e) ++c; \
    else if (e == 0 && a->has_inv && (id < 0 || id >= a->ne)) inv[(k)] = -1; } while (0)
            SCAT_CNT(x0, i); SCAT_CNT(x1, i+1); SCAT_CNT(x2, i+2); SCAT_CNT(x3, i+3);
            SCAT_CNT(x4, i+4); SCAT_CNT(x5, i+5); SCAT_CNT(x6, i+6); SCAT_CNT(x7, i+7);
#undef SCAT_CNT
        }
        for (; i < hi; ++i) {
            const int id = ids[i] - a->base;
            if (id >= 0 && id < a->ne) { if (ds_sort_place(id, a->ne, a->nprot, a->ep) == e) ++c; }
            else if (e == 0 && a->has_inv) inv[i] = -1;
        }
        scratch[tg * a->ne + e] = c;
    }
}

[[kernel]] void ds_moe_scatter_prefix(device const int* ids [[buffer(0)]], device int* sorted [[buffer(1)]],
                                      device int* off [[buffer(2)]], device int* cnt [[buffer(3)]],
                                      device int* inv [[buffer(4)]], device int* scratch [[buffer(5)]],
                                      constant DsScat2A* a [[buffer(6)]],
                                      uint tid [[thread_position_in_threadgroup]],
                                      uint nt [[threads_per_threadgroup]]) {
    threadgroup int sh_tot[512];
    threadgroup int sh_off[513];
    const int e = (int)tid;
    const int ne = a->ne, B = a->B;
    const int* hist = scratch;
    int* boff = scratch + (long)B * ne;
    if (e < ne) {
        int c = 0;
        for (int b = 0; b < B; ++b) c += hist[b * ne + e];
        sh_tot[e] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        int carry = 0;
        for (int j = 0; j < ne; ++j) {
            sh_off[j] = carry; off[j] = carry; cnt[j] = sh_tot[j]; carry += sh_tot[j];
        }
        sh_off[ne] = carry; off[ne] = carry;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e < ne) {
        int run = sh_off[e];
        for (int b = 0; b < B; ++b) { boff[b * ne + e] = run; run += hist[b * ne + e]; }
    }
    const long carry = (long)sh_off[ne];
    for (long i = carry + (long)tid; i < a->T; i += (long)nt) sorted[i] = -1;
}

[[kernel]] void ds_moe_scatter_place(device const int* ids [[buffer(0)]], device int* sorted [[buffer(1)]],
                                     device int* off [[buffer(2)]], device int* cnt [[buffer(3)]],
                                     device int* inv [[buffer(4)]], device int* scratch [[buffer(5)]],
                                     constant DsScat2A* a [[buffer(6)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_position_in_threadgroup]],
                                     uint nt [[threads_per_threadgroup]]) {
    const int e = (int)tid;
    const int ne = a->ne, B = a->B;
    const int* boff = scratch + (long)B * ne;
    const long chunk = (long)a->C;
    const long lo = (long)tg * chunk;
    const long hi = min(a->T, lo + chunk);
    if (e < ne) {
        int at = boff[tg * ne + e];
        long i = lo;
        for (; i + 8 <= hi; i += 8) {
            const int x0 = ids[i], x1 = ids[i+1], x2 = ids[i+2], x3 = ids[i+3];
            const int x4 = ids[i+4], x5 = ids[i+5], x6 = ids[i+6], x7 = ids[i+7];
#define SCAT_PUT(x, k) do { const int id = (x) - a->base; \
    if (id >= 0 && id < ne && ds_sort_place(id, ne, a->nprot, a->ep) == e) { \
        sorted[at] = (int)(k); if (a->has_inv) inv[(k)] = at; ++at; } \
    else if (e == 0 && a->has_inv && (id < 0 || id >= ne)) inv[(k)] = -1; } while (0)
            SCAT_PUT(x0, i); SCAT_PUT(x1, i+1); SCAT_PUT(x2, i+2); SCAT_PUT(x3, i+3);
            SCAT_PUT(x4, i+4); SCAT_PUT(x5, i+5); SCAT_PUT(x6, i+6); SCAT_PUT(x7, i+7);
#undef SCAT_PUT
        }
        for (; i < hi; ++i) {
            const int id = ids[i] - a->base;
            if (id >= 0 && id < ne && ds_sort_place(id, ne, a->nprot, a->ep) == e) {
                sorted[at] = (int)i; if (a->has_inv) inv[i] = at; ++at;
            } else if (e == 0 && a->has_inv && (id < 0 || id >= ne)) inv[i] = -1;
        }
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
    int has_map, map_pad;
};
/* r is in the expert-sorted row order: the first q with r < off[q+1] (binary search of the
 * monotone offsets; the same e the linear scan picks, including q = 0 for r below off[0]). */
static inline long ds_mx_expert(const device int* off, long r, int ne) {
    int lo = 0, hi = ne - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (r < (long)off[mid + 1]) hi = mid; else lo = mid + 1;
    }
    return (long)lo;
}
/* Slice 126: one pass maps each expert-sorted row to its expert and activation row; the GEMM
 * kernels read the (expert, activation row) pair instead of repeating the binary search. */
[[kernel]] void ds_moe_mxfp4_map(device const int* sorted [[buffer(0)]], device const int* off [[buffer(1)]],
                                 device int* map [[buffer(2)]], constant DsMxMoeA* a [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    const long r = (long)gid;
    if (r >= a->T) return;
    const int flat = sorted[r];
    long e = -1, ar = -1;
    if (flat >= 0) {
        e = (long)off[a->ne] <= r ? -1 : ds_mx_expert(off, r, a->ne);
        if (e >= 0) {
            ar = a->sorted_a ? r : (long)flat / a->top;
            if (ar < 0 || ar >= a->arows) { e = -1; ar = -1; }
        }
    }
    map[2 * r] = (int)e;
    map[2 * r + 1] = (int)ar;
}
[[kernel]] void ds_moe_gemm_mxfp4(device const uchar* aq [[buffer(0)]], device const float* as [[buffer(1)]],
                                  device const uchar* w0 [[buffer(2)]], device const uchar* s0 [[buffer(3)]],
                                  device const uchar* w1 [[buffer(4)]], device const uchar* s1 [[buffer(5)]],
                                  device const int* rin [[buffer(6)]], device const int* off [[buffer(7)]],
                                  device ushort* y [[buffer(8)]], constant DsMxMoeA* a [[buffer(9)]],
                                  uint gid [[thread_position_in_grid]]) {
    const long T = a->T, N = a->N;
    const long r = (long)gid / N, n0 = (long)gid % N;
    if (r >= T) return;
    long e = -1, ar = -1;
    if (a->has_map) {
        e = (long)rin[2 * r]; ar = (long)rin[2 * r + 1];
    } else {
        const long flat = rin[r];
        if (flat >= 0) {
            e = (long)off[a->ne] <= r ? -1 : ds_mx_expert(off, r, a->ne);
            if (e >= 0) ar = a->sorted_a ? r : flat / a->top;
        }
    }
    if (e < 0 || ar < 0 || ar >= a->arows) { y[r * a->yr + n0] = 0; return; }
    const int cls = (int)(e & 1);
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
    /* libref quant_dot order: each 32-value weight group sums raw E4M3*E2M1 products raw, then
     * folds (sub * act_scale) * e8m0_scale into the row accumulator (slice 84). */
    const long ng32 = kc >> 5, ag32 = a->ag >> 5;
    const bool al4 = (((ulong)wr & 3u) == 0);
    float acc = 0.0f;
    for (long gi = 0; gi < ng32; ++gi) {
        const long k0 = gi * 32;
        const float ws = ds_e8m0(sr[gi]);
        const float sa = asp[gi / ag32];
        float sub = 0.0f;
        if (al4) {
            const device u32* w32 = (const device u32*)(wr + (k0 >> 1));
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                u32 w = w32[c];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float av = as_type<float>(DS_E4M3_BITS[arp[k0 + (c << 3) + j]]);
                    const float wv = ds_e2m1(w & 0xfu);
                    w >>= 4;
                    sub += av * wv;
                }
            }
        } else {
            for (int j = 0; j < 32; ++j) {
                const u32 byte = wr[(k0 >> 1) + (j >> 1)];
                const u32 nib = ((j & 1) ? (byte >> 4) : byte) & 0xfu;
                const float av = as_type<float>(DS_E4M3_BITS[arp[k0 + j]]);
                sub += av * ds_e2m1(nib);
            }
        }
        acc += (sub * sa) * ws;
    }
    y[r * a->yr + n0] = ds_bf16(acc);
}

/* ---------------- moe_gemm_mxfp4a8, level-table form: two adjacent output columns a thread
 * share the activation lookup, the 16 E2M1 levels sit in a 64-byte threadgroup table filled once
 * a group. Bit-identical to the scalar form: same values and same k-ascending f32 order per
 * column. Launcher gates it to N % 128 == 0 (an even threadgroup count a row, N/2 % 64 == 0). */
[[kernel]] void ds_moe_gemm_mxfp4_v(device const uchar* aq [[buffer(0)]], device const float* as [[buffer(1)]],
                                    device const uchar* w0 [[buffer(2)]], device const uchar* s0 [[buffer(3)]],
                                    device const uchar* w1 [[buffer(4)]], device const uchar* s1 [[buffer(5)]],
                                    device const int* rin [[buffer(6)]], device const int* off [[buffer(7)]],
                                    device ushort* y [[buffer(8)]], constant DsMxMoeA* a [[buffer(9)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float e2[16];
    if (tid < 16u) e2[tid] = ds_e2m1(tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long T = a->T, N = a->N, NH = N >> 1;
    const long r = (long)gid / NH, nc = (long)gid % NH;
    const long n0 = nc * 2, n1 = n0 + 1;
    if (r >= T) return;
    long e = -1, ar = -1;
    if (a->has_map) {
        e = (long)rin[2 * r]; ar = (long)rin[2 * r + 1];
    } else {
        const long flat = rin[r];
        if (flat >= 0) {
            e = (long)off[a->ne] <= r ? -1 : ds_mx_expert(off, r, a->ne);
            if (e >= 0) ar = a->sorted_a ? r : flat / a->top;
        }
    }
    if (e < 0 || ar < 0 || ar >= a->arows) { y[r * a->yr + n0] = 0; y[r * a->yr + n1] = 0; return; }
    const int cls = (int)(e & 1);
    const long pw = N / a->parts;
    const long nclass = cls ? a->nn1 : a->nn0;
    const long cw = nclass / a->parts;
    const long kc = cls ? a->kk1 : a->kk0;
    const device uchar* wp = cls ? w1 : w0;
    const device uchar* sp = cls ? s1 : s0;
    const long w0i = n0 % pw, p0i = n0 / pw;
    const long w1i = n1 % pw, p1i = n1 / pw;
    const bool v0 = w0i < cw, v1 = w1i < cw;
    const long wn0 = p0i * cw + w0i, wn1 = p1i * cw + w1i;
    if (!v0 && !v1) { y[r * a->yr + n0] = 0; y[r * a->yr + n1] = 0; return; }
    const device uchar* wr0 = a->wstep[cls] == 0
        ? (const device uchar*)(ulong)((device const ulong*)wp)[e / 2] + wn0 * a->wrow[cls]
        : wp + (e / 2) * a->wstep[cls] + wn0 * a->wrow[cls];
    const device uchar* sr0 = a->sstep[cls] == 0
        ? (const device uchar*)(ulong)((device const ulong*)sp)[e / 2] + wn0 * a->srow[cls]
        : sp + (e / 2) * a->sstep[cls] + wn0 * a->srow[cls];
    const device uchar* wr1 = a->wstep[cls] == 0
        ? (const device uchar*)(ulong)((device const ulong*)wp)[e / 2] + wn1 * a->wrow[cls]
        : wp + (e / 2) * a->wstep[cls] + wn1 * a->wrow[cls];
    const device uchar* sr1 = a->sstep[cls] == 0
        ? (const device uchar*)(ulong)((device const ulong*)sp)[e / 2] + wn1 * a->srow[cls]
        : sp + (e / 2) * a->sstep[cls] + wn1 * a->srow[cls];
    const device uchar* arp = aq + ar * a->ar;
    const device float* asp = as + ar * a->asr;
    const long ng32 = kc >> 5, ag32 = a->ag >> 5;
    const bool al4 = v0 && v1 && (((ulong)wr0 & 3u) == 0) && (((ulong)wr1 & 3u) == 0);
    const bool al4a = (((ulong)arp & 3u) == 0);
    float acc0 = 0.0f, acc1 = 0.0f;
    if (al4) {
        for (long gi = 0; gi < ng32; ++gi) {
            const long k0 = gi * 32;
            const float ws0 = ds_e8m0(sr0[gi]);
            const float ws1 = ds_e8m0(sr1[gi]);
            const float sa = asp[gi / ag32];
            const device u32* wa = (const device u32*)(wr0 + (k0 >> 1));
            const device u32* wb = (const device u32*)(wr1 + (k0 >> 1));
            float sub0 = 0.0f, sub1 = 0.0f;
            if (al4a) {
                const device u32* a32 = (const device u32*)(arp + k0);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    u32 w0v = wa[c], w1v = wb[c];
                    const u32 ab0 = a32[c * 2], ab1 = a32[c * 2 + 1];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float av = as_type<float>(DS_E4M3_BITS[(ab0 >> (j * 8)) & 0xffu]);
                        sub0 += av * e2[w0v & 0xfu];
                        sub1 += av * e2[w1v & 0xfu];
                        w0v >>= 4; w1v >>= 4;
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float av = as_type<float>(DS_E4M3_BITS[(ab1 >> (j * 8)) & 0xffu]);
                        sub0 += av * e2[w0v & 0xfu];
                        sub1 += av * e2[w1v & 0xfu];
                        w0v >>= 4; w1v >>= 4;
                    }
                }
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    u32 w0v = wa[c], w1v = wb[c];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float av = as_type<float>(DS_E4M3_BITS[arp[k0 + (c << 3) + j]]);
                        sub0 += av * e2[w0v & 0xfu];
                        sub1 += av * e2[w1v & 0xfu];
                        w0v >>= 4; w1v >>= 4;
                    }
                }
            }
            acc0 += (sub0 * sa) * ws0;
            acc1 += (sub1 * sa) * ws1;
        }
        y[r * a->yr + n0] = ds_bf16(acc0);
        y[r * a->yr + n1] = ds_bf16(acc1);
        return;
    }
    /* one column (or unaligned weight rows): the scalar form per valid column */
    for (int cc = 0; cc < 2; ++cc) {
        const bool val = cc == 0 ? v0 : v1;
        const long nn = cc == 0 ? n0 : n1;
        if (!val) { y[r * a->yr + nn] = 0; continue; }
        const device uchar* wr = cc == 0 ? wr0 : wr1;
        const device uchar* sr = cc == 0 ? sr0 : sr1;
        const bool w4 = (((ulong)wr & 3u) == 0);
        float acc = 0.0f;
        for (long gi = 0; gi < ng32; ++gi) {
            const long k0 = gi * 32;
            const float ws = ds_e8m0(sr[gi]);
            const float sa = asp[gi / ag32];
            float sub = 0.0f;
            if (w4) {
                const device u32* w32 = (const device u32*)(wr + (k0 >> 1));
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    u32 w = w32[c];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float av = as_type<float>(DS_E4M3_BITS[arp[k0 + (c << 3) + j]]);
                        sub += av * e2[w & 0xfu];
                        w >>= 4;
                    }
                }
            } else {
                for (int j = 0; j < 32; ++j) {
                    const u32 byte = wr[(k0 >> 1) + (j >> 1)];
                    const u32 nib = ((j & 1) ? (byte >> 4) : byte) & 0xfu;
                    const float av = as_type<float>(DS_E4M3_BITS[arp[k0 + j]]);
                    sub += av * e2[nib];
                }
            }
            acc += (sub * sa) * ws;
        }
        y[r * a->yr + nn] = ds_bf16(acc);
    }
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
    constexpr int NT = 1024;
    if ((long)row >= (long)a->M) return;
    const long m = (long)row;
    const int N = a->N, R = a->R;
    const device float* x = X + m * a->ld;
    threadgroup float cv[NT / 32];
    threadgroup int ci[NT / 32];
    threadgroup float pv;
    threadgroup int pi;
    if (tid == 0) { pv = INFINITY; pi = -1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < R; ++r) {
        const float pvv = pv;
        const int pii = pi;
        float bv = 0.0f;
        int bi = -1;
        for (int i = (int)tid; i < N; i += NT) {
            const float v = x[i];
            if (isnan(v)) continue;
            if (v > pvv) continue;
            if (v == pvv && i <= pii) continue;
            if (bi < 0 || v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        for (uint o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        if ((tid & 31u) == 0) { cv[tid >> 5] = bv; ci[tid >> 5] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float rv = 0.0f;
            int ri = -1;
            for (int t = 0; t < NT / 32; ++t) {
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


/* ---------------- had_quant_act_i8g: one simdgroup a group (128 or 256 columns), lane l holding
 * 4 columns of each 128-wide block; block FWHT by stages 1,2 inside the lane then 4..64 by
 * simd_shuffle_xor, amax over the group, scale amax/127 and round-to-nearest-even int8. */
struct DsHadA { long M, xp, qp, sp; int ngrp, grp, n128, pad; };
[[kernel]] void ds_had_quant_act_i8g(device const ushort* x [[buffer(0)]], device char* q [[buffer(1)]],
                                     device float* sc [[buffer(2)]], constant DsHadA* a [[buffer(3)]],
                                     uint gid [[thread_position_in_grid]]) {
    const long g = (long)(gid >> 5);
    const int lane = (int)(gid & 31u);
    const long r = g / a->ngrp;
    const int gi = (int)(g - r * a->ngrp);
    if (r >= a->M) return;
    const int n128 = a->grp >> 7;
    float v[8];
    const long k0 = (long)gi * a->grp + (long)lane * 4;
    const device ushort* xr = x + r * a->xp + k0;
    v[0] = ds_bf(xr[0]); v[1] = ds_bf(xr[1]); v[2] = ds_bf(xr[2]); v[3] = ds_bf(xr[3]);
    if (n128 > 1) {
        v[4] = ds_bf(xr[128]); v[5] = ds_bf(xr[129]); v[6] = ds_bf(xr[130]); v[7] = ds_bf(xr[131]);
    } else {
        v[4] = v[5] = v[6] = v[7] = 0.0f;
    }
    for (int hb = 0; hb < n128; ++hb) {
        float* u = v + hb * 4;
        { const float a0 = u[0], a1 = u[1], a2 = u[2], a3 = u[3];
          u[0] = a0 + a1; u[1] = a0 - a1; u[2] = a2 + a3; u[3] = a2 - a3; }
        { const float a0 = u[0], a1 = u[1], a2 = u[2], a3 = u[3];
          u[0] = a0 + a2; u[2] = a0 - a2; u[1] = a1 + a3; u[3] = a1 - a3; }
        for (ushort st = 1; st <= 16; st <<= 1) {
            const bool lower = (lane & (int)st) == 0;
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const float o = simd_shuffle_xor(u[jj], st);
                u[jj] = lower ? (u[jj] + o) : (o - u[jj]);
            }
        }
    }
    float amax = 0.0f;
    for (int jj = 0; jj < n128 * 4; ++jj) {
        const float m = fabs(v[jj]);
        if (m > amax) amax = m;
    }
    for (ushort st = 16; st > 0; st >>= 1) {
        const float o = simd_shuffle_xor(amax, st);
        if (o > amax) amax = o;
    }
    const float amax_r = amax;
    float scl = amax_r > 0.0f ? amax_r * (1.0f / 127.0f) : 1.0f;
    const bool scl_fin = (scl == scl) && scl != INFINITY && scl != -INFINITY;
    float inv = (scl > 0.0f && scl_fin) ? precise::divide(1.0f, scl) : 0.0f;
    const bool inv_fin = (inv == inv) && inv != INFINITY && inv != -INFINITY;
    if (!inv_fin) { scl = 1.0f; inv = 0.0f; }
    if (lane == 0) sc[r * a->sp + gi] = scl;
    for (int jj = 0; jj < n128 * 4; ++jj) {
        float c = v[jj] * inv;
        if (c > 127.0f) c = 127.0f;
        if (c < -128.0f) c = -128.0f;
        long cv = (c == c) ? (long)rint(c) : 0;
        if (cv > 127) cv = 127;
        if (cv < -128) cv = -128;
        q[r * a->qp + k0 + (jj < 4 ? jj : 128 + jj - 4)] = (char)cv;
    }
}

/* ---------------- row_topk bf16: the f32 selection replayed in scalar order on bf16 logits,
 * descending, ties to the lower column, NaN skipped. */
[[kernel]] void ds_rowtopk_bf16(device const ushort* X [[buffer(0)]],
                                device float* OV [[buffer(1)]],
                                device int* OI [[buffer(2)]],
                                device float* OP [[buffer(3)]],
                                constant DsTopkA* a [[buffer(4)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    constexpr int NT = 1024;
    if ((long)row >= (long)a->M) return;
    const long m = (long)row;
    const int N = a->N, R = a->R;
    const device ushort* x = X + m * a->ld;
    threadgroup float cv[NT / 32];
    threadgroup int ci[NT / 32];
    threadgroup float pv;
    threadgroup int pi;
    if (tid == 0) { pv = INFINITY; pi = -1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < R; ++r) {
        const float pvv = pv;
        const int pii = pi;
        float bv = 0.0f;
        int bi = -1;
        for (int i = (int)tid; i < N; i += NT) {
            const float v = ds_bf(x[i]);
            if (isnan(v)) continue;
            if (v > pvv) continue;
            if (v == pvv && i <= pii) continue;
            if (bi < 0 || v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
        }
        for (uint o = 16; o > 0; o >>= 1) {
            const float ov = simd_shuffle_xor(bv, o);
            const int oi = simd_shuffle_xor(bi, o);
            if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) { bv = ov; bi = oi; }
        }
        if ((tid & 31u) == 0) { cv[tid >> 5] = bv; ci[tid >> 5] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float rv = 0.0f;
            int ri = -1;
            for (int t = 0; t < NT / 32; ++t) {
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
