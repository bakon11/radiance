#pragma clang fp contract(off)
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
#include <metal_simdgroup_matrix>
using namespace metal;

typedef ushort u16;
typedef uint u32;
typedef ulong u64;

/* DS41 rows B (slice 74) on Metal: attention / sparse walk / MHC / RoPE / KV.
 * Scalar forms follow the HIP decode band: f32 sums in the rows' order, bf16 only at stores,
 * -ffp-contract(off). Gating must equal the libref host rows. */

static inline u16 ds_bf16_bits_nan(float f) {
    const u32 u = as_type<u32>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x0040u);
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static inline u16 ds_bf16(float f) {
    const u32 u = as_type<u32>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u16)((u >> 16) | 0x0040u);
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static inline u16 f2bf_nq(float f) {
    const u32 u = as_type<u32>(f);
    return (u16)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static inline float ds_bf(u16 h) { return as_type<float>((u32)h << 16); }
static inline float ds_bf_lo(u32 w) { return as_type<float>(w << 16); }
static inline float ds_bf_hi(u32 w) { return as_type<float>(w & 0xffff0000u); }
static inline float ds_maxf(float a, float b) { return (a < b) ? b : a; }
static inline u32 ds_bf16_bits(float f) {
    const u32 u = as_type<u32>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return ((u >> 16) | 0x0040u) & 0xffffu;
    return ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16) & 0xffffu;
}
static inline float ds_round_bf16(float f) { return as_type<float>(ds_bf16_bits(f) << 16); }
/* Eight bf16 products in dim order (the scalar row's fma order, vector loads only). */
static inline float ds_fma8_bf(float d, uint4 q, uint4 k) {
    d = fma(ds_bf_lo(q.x), ds_bf_lo(k.x), d);
    d = fma(ds_bf_hi(q.x), ds_bf_hi(k.x), d);
    d = fma(ds_bf_lo(q.y), ds_bf_lo(k.y), d);
    d = fma(ds_bf_hi(q.y), ds_bf_hi(k.y), d);
    d = fma(ds_bf_lo(q.z), ds_bf_lo(k.z), d);
    d = fma(ds_bf_hi(q.z), ds_bf_hi(k.z), d);
    d = fma(ds_bf_lo(q.w), ds_bf_lo(k.w), d);
    d = fma(ds_bf_hi(q.w), ds_bf_hi(k.w), d);
    return d;
}
/* Eight E4M3 products with one scale, in dim order, through the kernel's 256-entry table. */
static inline float ds_fma8_e4(float d, uint4 q, uint2 cw, float sc,
                               threadgroup const float* e4) {
    d = fma(ds_bf_lo(q.x), e4[cw.x & 255u] * sc, d);
    d = fma(ds_bf_hi(q.x), e4[(cw.x >> 8) & 255u] * sc, d);
    d = fma(ds_bf_lo(q.y), e4[(cw.x >> 16) & 255u] * sc, d);
    d = fma(ds_bf_hi(q.y), e4[(cw.x >> 24) & 255u] * sc, d);
    d = fma(ds_bf_lo(q.z), e4[cw.y & 255u] * sc, d);
    d = fma(ds_bf_hi(q.z), e4[(cw.y >> 8) & 255u] * sc, d);
    d = fma(ds_bf_lo(q.w), e4[(cw.y >> 16) & 255u] * sc, d);
    d = fma(ds_bf_hi(q.w), e4[(cw.y >> 24) & 255u] * sc, d);
    return d;
}
static inline float ds_e4m3(u32 b) {
    const u32 s = (b >> 7) << 31;
    const u32 e = (b >> 3) & 0xfu;
    u32 m = b & 0x7u, u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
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
static inline float ds_e8m0(u32 e) {
    if (e == 0xffu) return as_type<float>(0x7fc00000u);
    return as_type<float>(e ? e << 23 : 0x00400000u);
}
static inline float ds_ue8m0(u32 e) { return as_type<float>((e & 0xffu) << 23); }
static inline int ds_ceil_log2(float v) {
    const u32 u = as_type<u32>(v);
    return (int)((u >> 23) & 0xffu) - 127 + ((u & 0x7fffffu) ? 1 : 0);
}
static inline float ds_pow2(int e) { return as_type<float>((u32)(e + 127) << 23); }
static inline float ds_block_scale(float amax, int fmt, int sc) {
    if (fmt == 0) {
        amax = ds_maxf(amax, 1e-4f);
        const float inv = 1.0f / 448.0f;
        return sc == 0 ? ds_pow2(ds_ceil_log2(amax * inv)) : amax * inv;
    }
    if (sc == 1) {
        amax = ds_maxf(amax, 6.0f * 0x1p-9f);
        return ds_e4m3(ds_to_e4m3(amax / 6.0f));
    }
    amax = ds_maxf(amax, 6.0f * 0x1p-126f);
    const float inv = 1.0f / 6.0f;
    return sc == 0 ? ds_pow2(ds_ceil_log2(amax * inv)) : amax * inv;
}
static inline float ds_e2m1_rt(float v) {
    if (v != v) return 0.0f;
    const bool neg = (as_type<u32>(v) >> 31) != 0;
    const float a = fabs(v);
    const float mag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
    float bm = 0.0f;
    for (int c = 1; c < 8; ++c) {
        const float d = fabs(mag[c] - a), db = fabs(bm - a);
        if (d < db || (d == db && (c & 1) == 0)) bm = mag[c];
    }
    return neg ? -bm : bm;
}
static inline float ds_clamp(float v, float lo, float hi) { return v < lo ? lo : (hi < v ? hi : v); }
static inline float ds_roundtrip(float v, float scale, int fmt) {
    if (fmt == 0) return ds_e4m3(ds_to_e4m3(ds_clamp(v / scale, -448.0f, 448.0f))) * scale;
    return ds_e2m1_rt(ds_clamp(v / scale, -6.0f, 6.0f)) * scale;
}
static inline u32 ds_key(float v) {
    const u32 u = as_type<u32>(v + 0.0f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
static inline int ds_seq_of_row(device const int* cu, long cs, int S, long row) {
    int lo = 0, hi = S;
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        if ((long)cu[(long)mid * cs] <= row) lo = mid;
        else hi = mid;
    }
    return lo;
}
static inline float ds_wave_sum(float v) {
    v = v + simd_shuffle_xor(v, (ushort)16);
    v = v + simd_shuffle_xor(v, (ushort)8);
    v = v + simd_shuffle_xor(v, (ushort)4);
    v = v + simd_shuffle_xor(v, (ushort)2);
    v = v + simd_shuffle_xor(v, (ushort)1);
    return v;
}
static inline float ds_xor_max(u32 a) {
    if (a >= 32) a = (a < simd_shuffle_xor(a, 16)) ? simd_shuffle_xor(a, 16) : a;
    if (a >= 16) a = (a < simd_shuffle_xor(a, 8)) ? simd_shuffle_xor(a, 8) : a;
    if (a >= 8) a = (a < simd_shuffle_xor(a, 4)) ? simd_shuffle_xor(a, 4) : a;
    if (a >= 4) a = (a < simd_shuffle_xor(a, 2)) ? simd_shuffle_xor(a, 2) : a;
    if (a >= 2) a = (a < simd_shuffle_xor(a, 1)) ? simd_shuffle_xor(a, 1) : a;
    return a;
}
static inline float ds_xor_maxf(u32 a, float v) {
    if (a >= 32) { float o = simd_shuffle_xor(v, (ushort)16); if (v < o) v = o; }
    if (a >= 16) { float o = simd_shuffle_xor(v, (ushort)8); if (v < o) v = o; }
    if (a >= 8) { float o = simd_shuffle_xor(v, (ushort)4); if (v < o) v = o; }
    if (a >= 4) { float o = simd_shuffle_xor(v, (ushort)2); if (v < o) v = o; }
    if (a >= 2) { float o = simd_shuffle_xor(v, (ushort)1); if (v < o) v = o; }
    return v;
}

/* ===================================================== index_score (threadgroup a row; 32-head register dots; exact same order as the decode band) */
struct DsScoreA {
    long qr, wr, wc, btr, btc, ps, cs, sr, scs, nblk, cbs, row0;
    int nbt, S, M, Mv, C, H, ratio, slot, kf8;
    float wscale;
    int parts;
    /* Slice 145: candidate-block gather. block 0 = full scan; block 8 = score only kept blocks. */
    int block, bshift, has_keep, pad;
    long kr, kcs;
};
[[kernel]] void ds_index_score(device const ushort* q [[buffer(0)]], device const ushort* w [[buffer(1)]],
                               device const ushort* kc [[buffer(2)]], device const int* bt [[buffer(3)]],
                               device const int* pos [[buffer(4)]], device const int* cu [[buffer(5)]],
                               device float* sc [[buffer(6)]], device const int* keep [[buffer(7)]],
                               constant DsScoreA* a [[buffer(8)]],
                               uint2 row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const long m = (long)row.x;
    if (m >= a->M) return;
    const long what = a->C;
    const long reach = (m < a->Mv) ? (((long)pos[m * a->ps] + 1) / a->ratio) : 0;
    const long limit = reach < what ? reach : what;
    /* A decode row splits its reach over a->parts threadgroups (grid.y): every column is
     * written by one part, so the score is the single-group kernel's bit for bit. */
    const int parts = a->parts > 0 ? a->parts : 1;
    const long chunk = (limit + parts - 1) / parts;
    const long jbeg = (long)row.y * chunk;
    const long jend = jbeg + chunk < limit ? jbeg + chunk : limit;
    device float* srow = sc + m * a->sr;
    threadgroup u32 qsu[2048];
    threadgroup float e4[256];
    threadgroup float wh[32];
    if (m < a->Mv && limit > 0) {
        const int s = ds_seq_of_row(cu, a->cs, a->S, a->row0 + m);
        if (a->H == 32 && a->kf8 != 0) {
            const device u32* qrow = (const device u32*)(q + m * a->qr);
            for (int i = (int)tid; i < 2048; i += 256) qsu[i] = qrow[i];
            e4[tid] = ds_e4m3(tid);
            if (tid < 32) {
                const device ushort* wrow = w + m * a->wr;
                wh[tid] = ds_round_bf16(ds_bf(wrow[(long)tid * a->wc]) * a->wscale);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (long j = jbeg + (long)tid; j < jend; j += 256) {
                const long col = (j * a->ratio) / a->cbs;
                device const ushort* kp = nullptr;
                if (col < a->nbt) {
                    const long blk = bt[(long)s * a->btr + col * a->btc];
                    if (blk >= 0 && blk < a->nblk) {
                        const long off = (blk * a->cbs + (j * a->ratio) % a->cbs) * (long)a->slot;
                        kp = (const device ushort*)((const device uchar*)kc + off);
                    }
                }
                if (!kp) { srow[j * a->scs] = -INFINITY; continue; }
                const device uchar* b = (const device uchar*)kp;
                const u32 s4 = ((const device u32*)(b + 128))[0];
                float d[32];
#pragma unroll
                for (int e = 0; e < 32; ++e) d[e] = 0.0f;
                for (int i = 0; i < 64; ++i) {
                    const float scv = ds_ue8m0(s4 >> (8 * (i >> 4)));
                    const float k0 = e4[b[2 * i]] * scv;
                    const float k1 = e4[b[2 * i + 1]] * scv;
#pragma unroll
                    for (int e = 0; e < 32; ++e) {
                        const u32 qw = qsu[e * 64 + i];
                        d[e] = fma(ds_bf_lo(qw), k0, d[e]);
                        d[e] = fma(ds_bf_hi(qw), k1, d[e]);
                    }
                }
                float acc = 0.0f;
#pragma unroll
                for (int e = 0; e < 32; ++e) {
                    const float dot = ds_round_bf16(d[e]);
                    const float c = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh[e]);
                    acc = acc + c;
                }
                srow[j * a->scs] = ds_round_bf16(acc);
            }
        } else {
            for (long j = jbeg + (long)tid; j < jend; j += 256) {
                const long col = (j * a->ratio) / a->cbs;
                device const ushort* kp = nullptr;
                if (col < a->nbt) {
                    const long blk = bt[(long)s * a->btr + col * a->btc];
                    if (blk >= 0 && blk < a->nblk) {
                        const long off = (blk * a->cbs + (j * a->ratio) % a->cbs) * (long)a->slot;
                        kp = a->kf8 ? (const device ushort*)((const device uchar*)kc + off) : kc + off;
                    }
                }
                if (!kp) { srow[j * a->scs] = -INFINITY; continue; }
                float k[128];
                if (a->kf8) {
                    const device uchar* b = (const device uchar*)kp;
                    const u32 s4 = ((const device u32*)(b + 128))[0];
                    for (int c = 0; c < 8; ++c) {
                        const uint4 v = ((const device uint4*)(b + c * 16))[0];
                        const float scv = ds_ue8m0(s4 >> (8 * (c >> 1)));
                        const u32 cw[4] = { v.x, v.y, v.z, v.w };
                        for (int e = 0; e < 4; ++e) {
                            const float2 lo = float2(ds_e4m3(cw[e] & 0xffu), ds_e4m3((cw[e] >> 8) & 0xffu));
                            const float2 hi = float2(ds_e4m3((cw[e] >> 16) & 0xffu), ds_e4m3((cw[e] >> 24) & 0xffu));
                            k[c * 16 + e * 4 + 0] = lo.x * scv; k[c * 16 + e * 4 + 1] = lo.y * scv;
                            k[c * 16 + e * 4 + 2] = hi.x * scv; k[c * 16 + e * 4 + 3] = hi.y * scv;
                        }
                    }
                } else {
                    for (int c = 0; c < 16; ++c) {
                        const uint4 v = ((const device uint4*)(kp + c * 8))[0];
                        k[c * 8 + 0] = ds_bf_lo(v.x); k[c * 8 + 1] = ds_bf_hi(v.x);
                        k[c * 8 + 2] = ds_bf_lo(v.y); k[c * 8 + 3] = ds_bf_hi(v.y);
                        k[c * 8 + 4] = ds_bf_lo(v.z); k[c * 8 + 5] = ds_bf_hi(v.z);
                        k[c * 8 + 6] = ds_bf_lo(v.w); k[c * 8 + 7] = ds_bf_hi(v.w);
                    }
                }
                const device u32* qrow = (const device u32*)(q + m * a->qr);
                const device ushort* wrow = w + m * a->wr;
                float acc = 0.0f;
                for (int h = 0; h < a->H; ++h) {
                    const device u32* qh = qrow + (long)h * 64;
                    float d = 0.0f;
                    for (int i = 0; i < 64; ++i) {
                        const u32 qw = qh[i];
                        d = fma(ds_bf_lo(qw), k[2 * i], d);
                        d = fma(ds_bf_hi(qw), k[2 * i + 1], d);
                    }
                    const float dot = ds_round_bf16(d);
                    const float whh = ds_round_bf16(ds_bf(wrow[(long)h * a->wc]) * a->wscale);
                    const float c = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * whh);
                    acc = acc + c;
                }
                srow[j * a->scs] = ds_round_bf16(acc);
            }
        }
    }
    /* every column >= reach is -inf; vectorised when the row is contiguous (the score plane is a live width in a cmax-stride plane) */
    if (row.y == 0u && limit < what) {
        if (a->scs == 1) {
            const long e0 = m * a->sr;
            const long aligned = (4L - ((e0 + limit) & 3L)) & 3L;
            const long start = limit + aligned < what ? limit + aligned : what;
            if ((long)tid < start - limit) srow[limit + (long)tid] = -INFINITY;
            if (start < what) {
                const long nvec = (what - start) >> 2;
                for (long v = (long)tid; v < nvec; v += 256) {
                    device float4* p4 = (device float4*)(srow + start + 4L * v);
                    p4->x = -INFINITY; p4->y = -INFINITY; p4->z = -INFINITY; p4->w = -INFINITY;
                }
                const long done = start + 4L * nvec;
                if ((long)tid < what - done) srow[done + (long)tid] = -INFINITY;
            }
        } else {
            for (long j = limit + (long)tid; j < what; j += 256) srow[j * a->scs] = -INFINITY;
        }
    }
}

[[kernel]] void ds_index_score_q4(device const ushort* q [[buffer(0)]], device const ushort* w [[buffer(1)]],
                               device const ushort* kc [[buffer(2)]], device const int* bt [[buffer(3)]],
                               device const int* pos [[buffer(4)]], device const int* cu [[buffer(5)]],
                               device float* sc [[buffer(6)]], device const int* keep [[buffer(7)]],
                               constant DsScoreA* a [[buffer(8)]],
                               uint2 row [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const long m = (long)row.x;
    if (m >= a->M) return;
    const long what = a->C;
    const long reach = (m < a->Mv) ? (((long)pos[m * a->ps] + 1) / a->ratio) : 0;
    const long limit = reach < what ? reach : what;
    /* A decode row splits its reach over a->parts threadgroups (grid.y): every column is
     * written by one part, so the score is the single-group kernel's bit for bit. */
    const int parts = a->parts > 0 ? a->parts : 1;
    const long chunk = (limit + parts - 1) / parts;
    const long jbeg = (long)row.y * chunk;
    const long jend = jbeg + chunk < limit ? jbeg + chunk : limit;
    device float* srow = sc + m * a->sr;
    threadgroup uint4 q4[512];
    threadgroup float e4[256];
    threadgroup float wh[32];
    if (m < a->Mv && limit > 0) {
        const int s = ds_seq_of_row(cu, a->cs, a->S, a->row0 + m);
        if (a->H == 32 && a->kf8 != 0) {
            const device u32* qrow = (const device u32*)(q + m * a->qr);
            threadgroup u32* qsu = (threadgroup u32*)q4;
            for (int i = (int)tid; i < 2048; i += 256) qsu[i] = qrow[i];
            e4[tid] = ds_e4m3(tid);
            if (tid < 32) {
                const device ushort* wrow = w + m * a->wr;
                wh[tid] = ds_round_bf16(ds_bf(wrow[(long)tid * a->wc]) * a->wscale);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (a->block == 8) {
                /* Slice 145: candidate-block gather on the candidate-block layers. Split the row's
                 * blocks over grid.y parts; each part lists its kept blocks (<= topk_blocks <= 2048,
                 * bits set by index_candidates), writes -inf for its unkept blocks and dots only
                 * the kept ones with the same per-d fma order: bit-exact at every kept position. */
                const long nb = (limit + 7) / 8;
                const long b0 = (nb * (long)row.y) / parts;
                const long b1 = (nb * ((long)row.y + 1)) / parts;
                threadgroup ushort blist[2048];
                threadgroup atomic_uint cnt;
                if (tid == 0) atomic_store_explicit(&cnt, 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const device int* krow = keep + m * a->kr;
                for (long b = b0 + (long)tid; b < b1; b += 256) {
                    const u32 bit = ((u32)krow[(b >> 5) * a->kcs] >> (b & 31)) & 1u;
                    if (bit) {
                        const u32 pos = atomic_fetch_add_explicit(&cnt, 1u, memory_order_relaxed);
                        if (pos < 2048u) blist[pos] = (ushort)b;
                    } else {
                        for (int u = 0; u < 8; ++u) {
                            const long j = b * 8 + u;
                            if (j < limit) srow[j * a->scs] = -INFINITY;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const u32 ns = atomic_load_explicit(&cnt, memory_order_relaxed);
                for (u32 q = tid >> 3; q < ns; q += 32u) {
                    const long j = (long)blist[q] * 8 + (long)(tid & 7);
                    if (j >= limit) continue;
                    const long col = (j * a->ratio) / a->cbs;
                    device const ushort* kp = nullptr;
                    if (col < a->nbt) {
                        const long blk = bt[(long)s * a->btr + col * a->btc];
                        if (blk >= 0 && blk < a->nblk) {
                            const long off = (blk * a->cbs + (j * a->ratio) % a->cbs) * (long)a->slot;
                            kp = (const device ushort*)((const device uchar*)kc + off);
                        }
                    }
                    if (!kp) { srow[j * a->scs] = -INFINITY; continue; }
                    const device uchar* b = (const device uchar*)kp;
                    const u32 s4 = ((const device u32*)(b + 128))[0];
                    float d[32];
#pragma unroll
                    for (int e = 0; e < 32; ++e) d[e] = 0.0f;
                    for (int i0 = 0; i0 < 64; i0 += 4) {
                        const uint2 kw = ((const device uint2*)(b + 2 * i0))[0];
                        const float scv = ds_ue8m0(s4 >> (8 * (i0 >> 4)));
                        const float k0a = e4[kw.x & 255u] * scv;
                        const float k1a = e4[(kw.x >> 8) & 255u] * scv;
                        const float k0b = e4[(kw.x >> 16) & 255u] * scv;
                        const float k1b = e4[(kw.x >> 24) & 255u] * scv;
                        const float k0c = e4[kw.y & 255u] * scv;
                        const float k1c = e4[(kw.y >> 8) & 255u] * scv;
                        const float k0d = e4[(kw.y >> 16) & 255u] * scv;
                        const float k1d = e4[(kw.y >> 24) & 255u] * scv;
#pragma unroll
                        for (int e = 0; e < 32; ++e) {
                            const uint4 qv = q4[e * 16 + (i0 >> 2)];
                            d[e] = fma(ds_bf_lo(qv.x), k0a, d[e]);
                            d[e] = fma(ds_bf_hi(qv.x), k1a, d[e]);
                            d[e] = fma(ds_bf_lo(qv.y), k0b, d[e]);
                            d[e] = fma(ds_bf_hi(qv.y), k1b, d[e]);
                            d[e] = fma(ds_bf_lo(qv.z), k0c, d[e]);
                            d[e] = fma(ds_bf_hi(qv.z), k1c, d[e]);
                            d[e] = fma(ds_bf_lo(qv.w), k0d, d[e]);
                            d[e] = fma(ds_bf_hi(qv.w), k1d, d[e]);
                        }
                    }
                    float acc = 0.0f;
#pragma unroll
                    for (int e = 0; e < 32; ++e) {
                        const float dot = ds_round_bf16(d[e]);
                        const float c = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh[e]);
                        acc = acc + c;
                    }
                    srow[j * a->scs] = ds_round_bf16(acc);
                }
            } else {
            for (long j = jbeg + (long)tid; j < jend; j += 256) {
                const long col = (j * a->ratio) / a->cbs;
                device const ushort* kp = nullptr;
                if (col < a->nbt) {
                    const long blk = bt[(long)s * a->btr + col * a->btc];
                    if (blk >= 0 && blk < a->nblk) {
                        const long off = (blk * a->cbs + (j * a->ratio) % a->cbs) * (long)a->slot;
                        kp = (const device ushort*)((const device uchar*)kc + off);
                    }
                }
                if (!kp) { srow[j * a->scs] = -INFINITY; continue; }
                const device uchar* b = (const device uchar*)kp;
                const u32 s4 = ((const device u32*)(b + 128))[0];
                float d[32];
#pragma unroll
                for (int e = 0; e < 32; ++e) d[e] = 0.0f;
                /* Slice 142: 16-byte aligned q per head is read as one uint4 per 4 i (128-bit
                 * threadgroup load, 4x fewer q loads), and the key's 8 dims per i0 group come as
                 * one uint2 instead of 8 byte loads. Same fma operands and per-d order: bit-exact. */
                for (int i0 = 0; i0 < 64; i0 += 4) {
                    const uint2 kw = ((const device uint2*)(b + 2 * i0))[0];
                    const float scv = ds_ue8m0(s4 >> (8 * (i0 >> 4)));
                    const float k0a = e4[kw.x & 255u] * scv;
                    const float k1a = e4[(kw.x >> 8) & 255u] * scv;
                    const float k0b = e4[(kw.x >> 16) & 255u] * scv;
                    const float k1b = e4[(kw.x >> 24) & 255u] * scv;
                    const float k0c = e4[kw.y & 255u] * scv;
                    const float k1c = e4[(kw.y >> 8) & 255u] * scv;
                    const float k0d = e4[(kw.y >> 16) & 255u] * scv;
                    const float k1d = e4[(kw.y >> 24) & 255u] * scv;
#pragma unroll
                    for (int e = 0; e < 32; ++e) {
                        const uint4 qv = q4[e * 16 + (i0 >> 2)];
                        d[e] = fma(ds_bf_lo(qv.x), k0a, d[e]);
                        d[e] = fma(ds_bf_hi(qv.x), k1a, d[e]);
                        d[e] = fma(ds_bf_lo(qv.y), k0b, d[e]);
                        d[e] = fma(ds_bf_hi(qv.y), k1b, d[e]);
                        d[e] = fma(ds_bf_lo(qv.z), k0c, d[e]);
                        d[e] = fma(ds_bf_hi(qv.z), k1c, d[e]);
                        d[e] = fma(ds_bf_lo(qv.w), k0d, d[e]);
                        d[e] = fma(ds_bf_hi(qv.w), k1d, d[e]);
                    }
                }
                float acc = 0.0f;
#pragma unroll
                for (int e = 0; e < 32; ++e) {
                    const float dot = ds_round_bf16(d[e]);
                    const float c = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh[e]);
                    acc = acc + c;
                }
                srow[j * a->scs] = ds_round_bf16(acc);
            }
            }
        } else {
            for (long j = jbeg + (long)tid; j < jend; j += 256) {
                const long col = (j * a->ratio) / a->cbs;
                device const ushort* kp = nullptr;
                if (col < a->nbt) {
                    const long blk = bt[(long)s * a->btr + col * a->btc];
                    if (blk >= 0 && blk < a->nblk) {
                        const long off = (blk * a->cbs + (j * a->ratio) % a->cbs) * (long)a->slot;
                        kp = a->kf8 ? (const device ushort*)((const device uchar*)kc + off) : kc + off;
                    }
                }
                if (!kp) { srow[j * a->scs] = -INFINITY; continue; }
                float k[128];
                if (a->kf8) {
                    const device uchar* b = (const device uchar*)kp;
                    const u32 s4 = ((const device u32*)(b + 128))[0];
                    for (int c = 0; c < 8; ++c) {
                        const uint4 v = ((const device uint4*)(b + c * 16))[0];
                        const float scv = ds_ue8m0(s4 >> (8 * (c >> 1)));
                        const u32 cw[4] = { v.x, v.y, v.z, v.w };
                        for (int e = 0; e < 4; ++e) {
                            const float2 lo = float2(ds_e4m3(cw[e] & 0xffu), ds_e4m3((cw[e] >> 8) & 0xffu));
                            const float2 hi = float2(ds_e4m3((cw[e] >> 16) & 0xffu), ds_e4m3((cw[e] >> 24) & 0xffu));
                            k[c * 16 + e * 4 + 0] = lo.x * scv; k[c * 16 + e * 4 + 1] = lo.y * scv;
                            k[c * 16 + e * 4 + 2] = hi.x * scv; k[c * 16 + e * 4 + 3] = hi.y * scv;
                        }
                    }
                } else {
                    for (int c = 0; c < 16; ++c) {
                        const uint4 v = ((const device uint4*)(kp + c * 8))[0];
                        k[c * 8 + 0] = ds_bf_lo(v.x); k[c * 8 + 1] = ds_bf_hi(v.x);
                        k[c * 8 + 2] = ds_bf_lo(v.y); k[c * 8 + 3] = ds_bf_hi(v.y);
                        k[c * 8 + 4] = ds_bf_lo(v.z); k[c * 8 + 5] = ds_bf_hi(v.z);
                        k[c * 8 + 6] = ds_bf_lo(v.w); k[c * 8 + 7] = ds_bf_hi(v.w);
                    }
                }
                const device u32* qrow = (const device u32*)(q + m * a->qr);
                const device ushort* wrow = w + m * a->wr;
                float acc = 0.0f;
                for (int h = 0; h < a->H; ++h) {
                    const device u32* qh = qrow + (long)h * 64;
                    float d = 0.0f;
                    for (int i = 0; i < 64; ++i) {
                        const u32 qw = qh[i];
                        d = fma(ds_bf_lo(qw), k[2 * i], d);
                        d = fma(ds_bf_hi(qw), k[2 * i + 1], d);
                    }
                    const float dot = ds_round_bf16(d);
                    const float whh = ds_round_bf16(ds_bf(wrow[(long)h * a->wc]) * a->wscale);
                    const float c = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * whh);
                    acc = acc + c;
                }
                srow[j * a->scs] = ds_round_bf16(acc);
            }
        }
    }
    /* every column >= reach is -inf; vectorised when the row is contiguous (the score plane is a live width in a cmax-stride plane) */
    if (row.y == 0u && limit < what) {
        if (a->scs == 1) {
            const long e0 = m * a->sr;
            const long aligned = (4L - ((e0 + limit) & 3L)) & 3L;
            const long start = limit + aligned < what ? limit + aligned : what;
            if ((long)tid < start - limit) srow[limit + (long)tid] = -INFINITY;
            if (start < what) {
                const long nvec = (what - start) >> 2;
                for (long v = (long)tid; v < nvec; v += 256) {
                    device float4* p4 = (device float4*)(srow + start + 4L * v);
                    p4->x = -INFINITY; p4->y = -INFINITY; p4->z = -INFINITY; p4->w = -INFINITY;
                }
                const long done = start + 4L * nvec;
                if ((long)tid < what - done) srow[done + (long)tid] = -INFINITY;
            }
        } else {
            for (long j = limit + (long)tid; j < what; j += 256) srow[j * a->scs] = -INFINITY;
        }
    }
}

/* Slice 128: exact four-key scorer (ds4 #1267 pattern): one SIMD group scores four key columns
 * at a time; 4 SIMD groups cover 16 keys per 128-thread threadgroup. Every lane holds its four
 * E4M3 key values of each of the four key rows in registers, loads the query's four dims once per
 * head and reuses them for four dots. No threadgroup memory or barriers. Per-head math is the
 * q4 kernel's: four fma in dim order (same E4M3*scale operands), simd_sum, bf16 round of the dot,
 * then the doubly-rounded relu(dot)*wh term, accumulated in head order on lane 0 with
 * fp contract(off). The dot reduction is a lane tree (order differs from the scalar chain at f32
 * ulp); bf16 rounding keeps the score exact but for rare ties: row-bench diff reported. */
constant u32 DS_E4TAB[256] = {
0x00000000u,
0x3b000000u,
0x3b800000u,
0x3bc00000u,
0x3c000000u,
0x3c200000u,
0x3c400000u,
0x3c600000u,
0x3c800000u,
0x3c900000u,
0x3ca00000u,
0x3cb00000u,
0x3cc00000u,
0x3cd00000u,
0x3ce00000u,
0x3cf00000u,
0x3d000000u,
0x3d100000u,
0x3d200000u,
0x3d300000u,
0x3d400000u,
0x3d500000u,
0x3d600000u,
0x3d700000u,
0x3d800000u,
0x3d900000u,
0x3da00000u,
0x3db00000u,
0x3dc00000u,
0x3dd00000u,
0x3de00000u,
0x3df00000u,
0x3e000000u,
0x3e100000u,
0x3e200000u,
0x3e300000u,
0x3e400000u,
0x3e500000u,
0x3e600000u,
0x3e700000u,
0x3e800000u,
0x3e900000u,
0x3ea00000u,
0x3eb00000u,
0x3ec00000u,
0x3ed00000u,
0x3ee00000u,
0x3ef00000u,
0x3f000000u,
0x3f100000u,
0x3f200000u,
0x3f300000u,
0x3f400000u,
0x3f500000u,
0x3f600000u,
0x3f700000u,
0x3f800000u,
0x3f900000u,
0x3fa00000u,
0x3fb00000u,
0x3fc00000u,
0x3fd00000u,
0x3fe00000u,
0x3ff00000u,
0x40000000u,
0x40100000u,
0x40200000u,
0x40300000u,
0x40400000u,
0x40500000u,
0x40600000u,
0x40700000u,
0x40800000u,
0x40900000u,
0x40a00000u,
0x40b00000u,
0x40c00000u,
0x40d00000u,
0x40e00000u,
0x40f00000u,
0x41000000u,
0x41100000u,
0x41200000u,
0x41300000u,
0x41400000u,
0x41500000u,
0x41600000u,
0x41700000u,
0x41800000u,
0x41900000u,
0x41a00000u,
0x41b00000u,
0x41c00000u,
0x41d00000u,
0x41e00000u,
0x41f00000u,
0x42000000u,
0x42100000u,
0x42200000u,
0x42300000u,
0x42400000u,
0x42500000u,
0x42600000u,
0x42700000u,
0x42800000u,
0x42900000u,
0x42a00000u,
0x42b00000u,
0x42c00000u,
0x42d00000u,
0x42e00000u,
0x42f00000u,
0x43000000u,
0x43100000u,
0x43200000u,
0x43300000u,
0x43400000u,
0x43500000u,
0x43600000u,
0x43700000u,
0x43800000u,
0x43900000u,
0x43a00000u,
0x43b00000u,
0x43c00000u,
0x43d00000u,
0x43e00000u,
0x7fc00000u,
0x80000000u,
0xbb000000u,
0xbb800000u,
0xbbc00000u,
0xbc000000u,
0xbc200000u,
0xbc400000u,
0xbc600000u,
0xbc800000u,
0xbc900000u,
0xbca00000u,
0xbcb00000u,
0xbcc00000u,
0xbcd00000u,
0xbce00000u,
0xbcf00000u,
0xbd000000u,
0xbd100000u,
0xbd200000u,
0xbd300000u,
0xbd400000u,
0xbd500000u,
0xbd600000u,
0xbd700000u,
0xbd800000u,
0xbd900000u,
0xbda00000u,
0xbdb00000u,
0xbdc00000u,
0xbdd00000u,
0xbde00000u,
0xbdf00000u,
0xbe000000u,
0xbe100000u,
0xbe200000u,
0xbe300000u,
0xbe400000u,
0xbe500000u,
0xbe600000u,
0xbe700000u,
0xbe800000u,
0xbe900000u,
0xbea00000u,
0xbeb00000u,
0xbec00000u,
0xbed00000u,
0xbee00000u,
0xbef00000u,
0xbf000000u,
0xbf100000u,
0xbf200000u,
0xbf300000u,
0xbf400000u,
0xbf500000u,
0xbf600000u,
0xbf700000u,
0xbf800000u,
0xbf900000u,
0xbfa00000u,
0xbfb00000u,
0xbfc00000u,
0xbfd00000u,
0xbfe00000u,
0xbff00000u,
0xc0000000u,
0xc0100000u,
0xc0200000u,
0xc0300000u,
0xc0400000u,
0xc0500000u,
0xc0600000u,
0xc0700000u,
0xc0800000u,
0xc0900000u,
0xc0a00000u,
0xc0b00000u,
0xc0c00000u,
0xc0d00000u,
0xc0e00000u,
0xc0f00000u,
0xc1000000u,
0xc1100000u,
0xc1200000u,
0xc1300000u,
0xc1400000u,
0xc1500000u,
0xc1600000u,
0xc1700000u,
0xc1800000u,
0xc1900000u,
0xc1a00000u,
0xc1b00000u,
0xc1c00000u,
0xc1d00000u,
0xc1e00000u,
0xc1f00000u,
0xc2000000u,
0xc2100000u,
0xc2200000u,
0xc2300000u,
0xc2400000u,
0xc2500000u,
0xc2600000u,
0xc2700000u,
0xc2800000u,
0xc2900000u,
0xc2a00000u,
0xc2b00000u,
0xc2c00000u,
0xc2d00000u,
0xc2e00000u,
0xc2f00000u,
0xc3000000u,
0xc3100000u,
0xc3200000u,
0xc3300000u,
0xc3400000u,
0xc3500000u,
0xc3600000u,
0xc3700000u,
0xc3800000u,
0xc3900000u,
0xc3a00000u,
0xc3b00000u,
0xc3c00000u,
0xc3d00000u,
0xc3e00000u,
0xffc00000u
};
static inline float ds_e4c(u32 b) { return as_type<float>(DS_E4TAB[b & 255u]); }

[[kernel]] void ds_index_score_rows4(device const ushort* q [[buffer(0)]], device const ushort* w [[buffer(1)]],
                                     device const ushort* kc [[buffer(2)]], device const int* bt [[buffer(3)]],
                                     device const int* pos [[buffer(4)]], device const int* cu [[buffer(5)]],
                                     device float* sc [[buffer(6)]], device const int* keep [[buffer(7)]],
                                     constant DsScoreA* a [[buffer(8)]],
                                     uint2 row [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const long m = (long)row.x;
    if (m >= a->M) return;
    const long what = a->C;
    const long reach = (m < a->Mv) ? (((long)pos[m * a->ps] + 1) / a->ratio) : 0;
    const long limit = reach < what ? reach : what;
    const int parts = a->parts > 0 ? a->parts : 1;
    const long chunk = (limit + parts - 1) / parts;
    const long jbeg = (long)row.y * chunk;
    const long jend = jbeg + chunk < limit ? jbeg + chunk : limit;
    device float* srow = sc + m * a->sr;
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    if (m < a->Mv && limit > 0 && jbeg < jend) {
        const int s = ds_seq_of_row(cu, a->cs, a->S, a->row0 + m);
        threadgroup uint4 q4[512];
        threadgroup float wh[32];
        {
            const device u32* qrow = (const device u32*)(q + m * a->qr);
            threadgroup u32* qsu = (threadgroup u32*)q4;
            for (int i = (int)tid; i < 2048; i += 256) qsu[i] = qrow[i];
            if (tid < 32) wh[tid] = ds_round_bf16(ds_bf((w + m * a->wr)[(long)tid * a->wc]) * a->wscale);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const threadgroup u32* qsu = (const threadgroup u32*)q4;
        for (long jb = jbeg + (long)sg * 4; jb < jend; jb += 32) {
            const long j0 = jb, j1 = jb + 1, j2 = jb + 2, j3 = jb + 3;
            const bool jv0 = j0 < jend, jv1 = j1 < jend, jv2 = j2 < jend, jv3 = j3 < jend;
            const device uchar* b0 = nullptr; const device uchar* b1 = nullptr;
            const device uchar* b2 = nullptr; const device uchar* b3 = nullptr;
            if (jv0) {
                const long col = (j0 * a->ratio) / a->cbs;
                if (col < a->nbt) {
                    const long blk = bt[(long)s * a->btr + col * a->btc];
                    if (blk >= 0 && blk < a->nblk)
                        b0 = (const device uchar*)kc + (blk * a->cbs + (j0 * a->ratio) % a->cbs) * (long)a->slot;
                }
            }
            if (jv1) {
                const long col = (j1 * a->ratio) / a->cbs;
                if (col < a->nbt) {
                    const long blk = bt[(long)s * a->btr + col * a->btc];
                    if (blk >= 0 && blk < a->nblk)
                        b1 = (const device uchar*)kc + (blk * a->cbs + (j1 * a->ratio) % a->cbs) * (long)a->slot;
                }
            }
            if (jv2) {
                const long col = (j2 * a->ratio) / a->cbs;
                if (col < a->nbt) {
                    const long blk = bt[(long)s * a->btr + col * a->btc];
                    if (blk >= 0 && blk < a->nblk)
                        b2 = (const device uchar*)kc + (blk * a->cbs + (j2 * a->ratio) % a->cbs) * (long)a->slot;
                }
            }
            if (jv3) {
                const long col = (j3 * a->ratio) / a->cbs;
                if (col < a->nbt) {
                    const long blk = bt[(long)s * a->btr + col * a->btc];
                    if (blk >= 0 && blk < a->nblk)
                        b3 = (const device uchar*)kc + (blk * a->cbs + (j3 * a->ratio) % a->cbs) * (long)a->slot;
                }
            }
            float k00 = 0.f, k01 = 0.f, k02 = 0.f, k03 = 0.f;
            float k10 = 0.f, k11 = 0.f, k12 = 0.f, k13 = 0.f;
            float k20 = 0.f, k21 = 0.f, k22 = 0.f, k23 = 0.f;
            float k30 = 0.f, k31 = 0.f, k32 = 0.f, k33 = 0.f;
            if (b0) {
                const u32 cw = ((const device u32*)(b0 + lane * 4))[0];
                const float scv = ds_ue8m0(((const device u32*)(b0 + 128))[0] >> (8 * (lane >> 3)));
                k00 = ds_e4c(cw & 255u) * scv; k01 = ds_e4c((cw >> 8) & 255u) * scv;
                k02 = ds_e4c((cw >> 16) & 255u) * scv; k03 = ds_e4c((cw >> 24) & 255u) * scv;
            }
            if (b1) {
                const u32 cw = ((const device u32*)(b1 + lane * 4))[0];
                const float scv = ds_ue8m0(((const device u32*)(b1 + 128))[0] >> (8 * (lane >> 3)));
                k10 = ds_e4c(cw & 255u) * scv; k11 = ds_e4c((cw >> 8) & 255u) * scv;
                k12 = ds_e4c((cw >> 16) & 255u) * scv; k13 = ds_e4c((cw >> 24) & 255u) * scv;
            }
            if (b2) {
                const u32 cw = ((const device u32*)(b2 + lane * 4))[0];
                const float scv = ds_ue8m0(((const device u32*)(b2 + 128))[0] >> (8 * (lane >> 3)));
                k20 = ds_e4c(cw & 255u) * scv; k21 = ds_e4c((cw >> 8) & 255u) * scv;
                k22 = ds_e4c((cw >> 16) & 255u) * scv; k23 = ds_e4c((cw >> 24) & 255u) * scv;
            }
            if (b3) {
                const u32 cw = ((const device u32*)(b3 + lane * 4))[0];
                const float scv = ds_ue8m0(((const device u32*)(b3 + 128))[0] >> (8 * (lane >> 3)));
                k30 = ds_e4c(cw & 255u) * scv; k31 = ds_e4c((cw >> 8) & 255u) * scv;
                k32 = ds_e4c((cw >> 16) & 255u) * scv; k33 = ds_e4c((cw >> 24) & 255u) * scv;
            }
            float acc = 0.0f;
            for (int h = 0; h < 32; ++h) {
                const u32 qx = qsu[(long)h * 64 + 2 * lane];
                const u32 qy = qsu[(long)h * 64 + 2 * lane + 1];
                const float q0 = ds_bf_lo(qx), q1 = ds_bf_hi(qx);
                const float q2 = ds_bf_lo(qy), q3 = ds_bf_hi(qy);
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                d0 = fma(q0, k00, d0); d0 = fma(q1, k01, d0); d0 = fma(q2, k02, d0); d0 = fma(q3, k03, d0);
                d1 = fma(q0, k10, d1); d1 = fma(q1, k11, d1); d1 = fma(q2, k12, d1); d1 = fma(q3, k13, d1);
                d2 = fma(q0, k20, d2); d2 = fma(q1, k21, d2); d2 = fma(q2, k22, d2); d2 = fma(q3, k23, d2);
                d3 = fma(q0, k30, d3); d3 = fma(q1, k31, d3); d3 = fma(q2, k32, d3); d3 = fma(q3, k33, d3);
                const float g0 = simd_sum(d0), g1 = simd_sum(d1);
                const float g2 = simd_sum(d2), g3 = simd_sum(d3);
                float gsel = (lane == 0u) ? g0 : ((lane == 1u) ? g1 : ((lane == 2u) ? g2 : g3));
                const float dot = ds_round_bf16(gsel);
                const float c = ds_round_bf16((dot < 0.0f ? 0.0f : dot) * wh[h]);
                {
#pragma clang fp contract(off)
                    acc = acc + c;
                }
            }
            if (lane < 4u) {
                const long jj = jb + (long)lane;
                const bool jv = jj < jend;
                const bool ok = (lane == 0u) ? (b0 != nullptr) : ((lane == 1u) ? (b1 != nullptr) :
                                ((lane == 2u) ? (b2 != nullptr) : (b3 != nullptr)));
                if (jv) srow[jj * a->scs] = ok ? ds_round_bf16(acc) : -INFINITY;
            }
        }
    }
    /* every column >= reach is -inf; same tail fill as ds_index_score_q4 with 128 threads. */
    if (row.y == 0u && limit < what) {
        if (a->scs == 1) {
            const long e0 = m * a->sr;
            const long aligned = (4L - ((e0 + limit) & 3L)) & 3L;
            const long start = limit + aligned < what ? limit + aligned : what;
            if ((long)tid < start - limit) srow[limit + (long)tid] = -INFINITY;
            if (start < what) {
                const long nvec = (what - start) >> 2;
                for (long v = (long)tid; v < nvec; v += 256) {
                    device float4* p4 = (device float4*)(srow + start + 4L * v);
                    p4->x = -INFINITY; p4->y = -INFINITY; p4->z = -INFINITY; p4->w = -INFINITY;
                }
                const long done = start + 4L * nvec;
                if ((long)tid < what - done) srow[done + (long)tid] = -INFINITY;
            }
        } else {
            for (long j = limit + (long)tid; j < what; j += 256) srow[j * a->scs] = -INFINITY;
        }
    }
}


/* ===================================================== index_candidates (one thread a row) */
struct DsCandA {
    long sr, scs, ps, kr, kcs;
    int M, C, block, KB, ratio;
};
[[kernel]] void ds_index_candidates(device const float* sc [[buffer(0)]], device const int* pos [[buffer(1)]],
                                    device int* keep [[buffer(2)]], constant DsCandA* a [[buffer(3)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint t [[thread_position_in_threadgroup]]) {
    if (row >= (uint)a->M) return;
    const long m = (long)row;
    const long C = a->C, block = a->block;
    const long nb = (C + block - 1) / block;
    const long nw = (nb + 31) / 32;
    device int* krow = keep + m * a->kr;
    const long reach = ((long)pos[m * a->ps] + 1) / a->ratio;
    const long pin = (reach >= 1 && (reach - 1) / block < nb) ? (reach - 1) / block : -1;
    device const float* srow = sc + m * a->sr;
    threadgroup u32 taken[2048];
    threadgroup u32 selb[2048];
    threadgroup atomic_uint hist[256];
    threadgroup u32 rk[8];
    threadgroup int rb[8];
    const bool one_thread = (nw > 2048) || (a->KB > 2048);  /* selb holds min(KB, nb) blocks */
    if (one_thread) {   /* blocks past 65536 or KB past 2048: the original rank loop, one thread */
        if (t != 0) return;
        for (long w = 0; w < nw; ++w) krow[w * a->kcs] = 0;
        for (int r = 0; r < a->KB; ++r) {
            u32 top = 0;
            long topb = -1;
            for (long b = 0; b < nb; ++b) {
                const u32 word = (u32)krow[(b >> 5) * a->kcs];
                if ((word >> (b & 31)) & 1u) continue;
                float bs = -INFINITY;
                const long j0 = b * block;
                const long j1 = j0 + block < C ? j0 + block : C;
                for (long j = j0; j < j1; ++j) {
                    const float v = srow[j * a->scs];
                    if (bs < v) bs = v;
                }
                if (b == pin) bs = INFINITY;
                const u32 k = (bs > -INFINITY) ? ds_key(bs) : 0u;
                if (k > top) { top = k; topb = b; }
            }
            if (top == 0 || topb < 0) break;
            krow[(topb >> 5) * a->kcs] =
                (int)((u32)krow[(topb >> 5) * a->kcs] | (1u << (topb & 31)));
        }
        return;
    }
    for (long w = (long)t; w < nw; w += 256) taken[w] = 0;
    /* Radix threshold select over the block keys (same order as the rank loop: key desc, block
     * index asc), 4 byte passes over the per-block max key: O(5*C) score reads instead of
     * KB passes. The block max is recomputed each pass (cheap: block floats) so no nb-key store
     * is needed. Valid blocks are those whose max is not -inf; the pin block keys +inf. */
    const long chunk = (nb + 255) / 256;
    const long j0 = (long)t * chunk;
    const long j1 = (j0 + chunk < nb) ? (j0 + chunk) : nb;
    long need = (long)a->KB;
    u32 prefix = 0u, mask = 0u;
    bool take_all = false;
    for (int pass = 3; pass >= 0; --pass) {
        for (uint i = t; i < 256u; i += 256u)
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int sh = pass * 8;
        for (long b = j0; b < j1; ++b) {
            u32 k;
            if (b == pin) k = 0xFF800000u;
            else {
                float bs = -INFINITY;
                const long q0 = b * block;
                const long q1 = q0 + block < C ? q0 + block : C;
                for (long j = q0; j < q1; ++j) {
                    const float v = srow[j * a->scs];
                    if (bs < v) bs = v;
                }
                k = (bs > -INFINITY) ? ds_key(bs) : 0u;
            }
            if (k == 0u) continue;
            if ((k & mask) != prefix) continue;
            atomic_fetch_add_explicit(&hist[(k >> sh) & 0xffu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            u32 acc = 0u, total = 0u, above = 0u;
            int bsel = -1;
            for (int b = 255; b >= 0; --b) {
                const u32 c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (bsel < 0 && (long)acc + (long)c >= need) { bsel = b; above = acc; }
                acc += c;
                total += c;
            }
            rk[0] = (u32)bsel;
            rk[1] = total;
            rk[2] = above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pass == 3 && (long)rk[1] < need) { take_all = true; break; }
        need -= (long)rk[2];
        prefix |= ((u32)rk[0] << sh);
        mask |= (0xffu << sh);
    }
    if (take_all) { prefix = 0u; mask = 0u; need = 0; }
    u32 ac = 0u, tc = 0u;
    for (long b = j0; b < j1; ++b) {
        u32 k;
        if (b == pin) k = 0xFF800000u;
        else {
            float bs = -INFINITY;
            const long q0 = b * block;
            const long q1 = q0 + block < C ? q0 + block : C;
            for (long j = q0; j < q1; ++j) {
                const float v = srow[j * a->scs];
                if (bs < v) bs = v;
            }
            k = (bs > -INFINITY) ? ds_key(bs) : 0u;
        }
        if (k == 0u) continue;
        if (k < prefix) continue;
        if (k > prefix) ++ac; else ++tc;
    }
    selb[t] = ac;
    selb[256u + t] = tc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        u32 sa = 0u, st = 0u;
        for (uint i = 0u; i < 256u; ++i) {
            const u32 ca = selb[i], cc = selb[256u + i];
            selb[i] = sa;
            selb[256u + i] = st;
            sa += ca;
            st += cc;
        }
        rk[3] = sa;
        rk[4] = st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const u32 aoff = selb[t], toff = selb[256u + t];
    const u32 totalA = rk[3], totalT = rk[4];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long rem = need;
    long nt = (long)toff < rem ? ((rem - (long)toff) < (long)tc ? (rem - (long)toff) : (long)tc) : 0;
    u32 ai = aoff, ti = totalA + toff;
    for (long b = j0; b < j1; ++b) {
        u32 k;
        if (b == pin) k = 0xFF800000u;
        else {
            float bs = -INFINITY;
            const long q0 = b * block;
            const long q1 = q0 + block < C ? q0 + block : C;
            for (long j = q0; j < q1; ++j) {
                const float v = srow[j * a->scs];
                if (bs < v) bs = v;
            }
            k = (bs > -INFINITY) ? ds_key(bs) : 0u;
        }
        if (k == 0u) continue;
        if (k < prefix) continue;
        if (k > prefix) selb[ai++] = (u32)b;
        else if (nt > 0) { selb[ti++] = (u32)b; --nt; }
    }
    const uint nsel = totalA + (uint)((long)totalT < rem ? (long)totalT : rem);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0)
        for (uint i = 0u; i < nsel; ++i) {
            const u32 b = selb[i];
            taken[b >> 5] |= (1u << (b & 31));
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (long w = (long)t; w < nw; w += 256) krow[w * a->kcs] = (int)taken[w];
}

/* ===================================================== index_topk (one thread a row) */
struct DsTopkA {
    long sr, scs, kr, kcs, ps, selr, selc;
    int M, C, K, ratio, block, bshift, has_keep;
};
[[kernel]] void ds_index_topk(device float* sc [[buffer(0)]], device const int* keep [[buffer(1)]],
                              device const int* pos [[buffer(2)]], device int* sel [[buffer(3)]],
                              constant DsTopkA* a [[buffer(4)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint t [[thread_position_in_threadgroup]]) {
    if (row >= (uint)a->M) return;
    const long m = (long)row;
    long reach = (((long)pos[m * a->ps] + 1) / a->ratio);
    if (reach > a->C) reach = a->C;
    if (reach < 0) reach = 0;
    const long C = reach;
    const long K = a->K;
    device float* srow = sc + m * a->sr;
    device const int* krow = a->has_keep ? (keep + m * a->kr) : nullptr;
    device int* srowsel = sel + m * a->selr;
    /* Threadgroup memory: fk is the bitonic keys; fi_store packs the bitonic positions
     * (ushort[4096]) or up to 2048 chosen positions (u32[2048]); when min(K,C) > 2048 the
     * pass-per-rank path writes its chosen positions straight to device sel and sorts there. */
    threadgroup u32 fk[4096];
    threadgroup u32 fi_store[2048];
    threadgroup ushort* fi = (threadgroup ushort*)fi_store;
    threadgroup uint* selpos = fi_store;
    threadgroup u32 rk[8];
    threadgroup int rj[8];
    threadgroup u32 nsel_s;
    threadgroup atomic_uint hist[256];
    /* A short candidate list is one bitonic sort of (key desc, position asc) followed by a
     * position-ascending sort of the top K. Both paths end in the same ascending-position
     * selection list the op contract and libref produce. */
    if (C <= 4096 && K <= 4096) {
        const uint R = (uint)(K < C ? K : C);
        uint N = 1u;
        while (N < (uint)C) N <<= 1;
        if (N <= 4096u) {
            for (uint i = t; i < N; i += 256u) {
                u32 kk = 0;
                uint pp = 0xffffu;
                if ((long)i < C) {
                    bool ok = true;
                    if (a->has_keep) {
                        const u32 b = a->bshift >= 0 ? ((u32)i >> a->bshift)
                                                     : ((u32)i / (u32)a->block);
                        ok = (((u32)krow[((long)(b >> 5)) * a->kcs] >> (b & 31)) & 1u) != 0;
                    }
                    if (ok) {
                        const float v = srow[(long)i * a->scs];
                        if (v > -INFINITY) { kk = ds_key(v); pp = i; }
                    }
                }
                fk[i] = kk;
                fi[i] = (ushort)pp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 2u; k <= N; k <<= 1) {
                for (uint j = k >> 1; j > 0; j >>= 1) {
                    for (uint i = t; i < N; i += 256u) {
                        const uint ixj = i ^ j;
                        if (ixj > i) {
                            const u32 ka = fk[i], kb = fk[ixj];
                            const ushort pa = fi[i], pb = fi[ixj];
                            const bool a_better = ka > kb || (ka == kb && pa < pb);
                            const bool b_better = kb > ka || (kb == ka && pb < pa);
                            const bool up = (i & k) == 0;
                            const bool sw = up ? b_better : a_better;
                            if (sw) { fk[i] = kb; fi[i] = pb; fk[ixj] = ka; fi[ixj] = pa; }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            uint S = 1u;
            while (S < R) S <<= 1;
            for (uint i = t; i < S; i += 256u) {
                if (i >= R) fi[i] = 0xffffu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 2u; k <= S; k <<= 1) {
                for (uint j = k >> 1; j > 0; j >>= 1) {
                    for (uint i = t; i < S; i += 256u) {
                        const uint ixj = i ^ j;
                        if (ixj > i) {
                            const ushort pa = fi[i], pb = fi[ixj];
                            const bool up = (i & k) == 0;
                            const bool sw = up ? (pa > pb) : (pa < pb);
                            if (sw) { fi[i] = pb; fi[ixj] = pa; }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            for (uint r = t; r < R; r += 256u) {
                const ushort p = fi[r];
                srowsel[(long)r * a->selc] = p < (ushort)C ? (int)p : -1;
            }
            for (uint r = R + t; r < (uint)K; r += 256u) srowsel[(long)r * a->selc] = -1;
            return;
        }
    }
    /* Past 4096 positions: radix threshold select (K <= 2048, the decode/prefill case): four byte
     * passes over ds_key(v) narrow the K-th key T, entries above T are taken, then the lowest
     * positions among key == T -- the same (key desc, position asc) selection the pass-per-rank
     * path produces, at O(4C) reads instead of O(K*C). The score plane is left unmodified;
     * index_topk is its last reader (see index_runs() in arch/deepseek41/deepseek41.cpp, and the
     * index_topk schema note). Chosen positions are sorted position-ascending before the store,
     * so the list order is the base bitset path's and the op contract's. When min(K, C) > 2048
     * the 256-thread pass-per-rank loop stays (it marks chosen scores -inf so later ranks skip
     * them, then the caller insertion-sorts the device sel list). */
    const bool tg_sel = (K < C ? K : C) <= 2048;
    if (t == 0) nsel_s = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg_sel) {
        long need = K;
        u32 prefix = 0u, mask = 0u;
        bool take_all = false;
        for (int pass = 3; pass >= 0; --pass) {
            for (uint i = t; i < 256u; i += 256u)
                atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int sh = pass * 8;
            for (long j = (long)t; j < C; j += 256) {
                if (a->has_keep) {
                    const u32 b = a->bshift >= 0 ? ((u32)j >> a->bshift) : ((u32)j / (u32)a->block);
                    if (!(((u32)krow[((long)(b >> 5)) * a->kcs] >> (b & 31)) & 1u)) continue;
                }
                const float v = srow[j * a->scs];
                if (!(v > -INFINITY)) continue;
                const u32 k = ds_key(v);
                if ((k & mask) != prefix) continue;
                atomic_fetch_add_explicit(&hist[(k >> sh) & 0xffu], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                u32 acc = 0u, total = 0u, above = 0u;
                int bsel = -1;
                for (int b = 255; b >= 0; --b) {
                    const u32 c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (bsel < 0 && (long)acc + (long)c >= need) { bsel = b; above = acc; }
                    acc += c;
                    total += c;
                }
                rk[0] = (u32)bsel;
                rk[1] = total;
                rk[2] = above;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (pass == 3 && (long)rk[1] < need) { take_all = true; break; }
            need -= (long)rk[2];
            prefix |= ((u32)rk[0] << sh);
            mask |= (0xffu << sh);
        }
        if (take_all) { prefix = 0u; mask = 0u; need = 0; }
        /* Contiguous slices: the tie list must take the lowest positions in order. */
        const long chunk = (C + 255) / 256;
        const long j0 = (long)t * chunk;
        const long j1 = (j0 + chunk < C) ? (j0 + chunk) : C;
        u32 ac = 0u, tc = 0u;
        for (long j = j0; j < j1; ++j) {
            if (a->has_keep) {
                const u32 b = a->bshift >= 0 ? ((u32)j >> a->bshift) : ((u32)j / (u32)a->block);
                if (!(((u32)krow[((long)(b >> 5)) * a->kcs] >> (b & 31)) & 1u)) continue;
            }
            const float v = srow[j * a->scs];
            if (!(v > -INFINITY)) continue;
            const u32 k = ds_key(v);
            if (k < prefix) continue;
            if (k > prefix) ++ac; else ++tc;
        }
        fi_store[t] = ac;
        fi_store[256u + t] = tc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            u32 sa = 0u, st = 0u;
            for (uint i = 0u; i < 256u; ++i) {
                const u32 ca = fi_store[i], cc = fi_store[256u + i];
                fi_store[i] = sa;
                fi_store[256u + i] = st;
                sa += ca;
                st += cc;
            }
            rk[3] = sa;
            rk[4] = st;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const u32 aoff = fi_store[t], toff = fi_store[256u + t];
        const u32 totalA = rk[3], totalT = rk[4];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const long rem = need;
        long nt = (long)toff < rem ? ((rem - (long)toff) < (long)tc ? (rem - (long)toff) : (long)tc) : 0;
        u32 ai = aoff, ti = totalA + toff;
        for (long j = j0; j < j1; ++j) {
            if (a->has_keep) {
                const u32 b = a->bshift >= 0 ? ((u32)j >> a->bshift) : ((u32)j / (u32)a->block);
                if (!(((u32)krow[((long)(b >> 5)) * a->kcs] >> (b & 31)) & 1u)) continue;
            }
            const float v = srow[j * a->scs];
            if (!(v > -INFINITY)) continue;
            const u32 k = ds_key(v);
            if (k < prefix) continue;
            if (k > prefix) selpos[ai++] = (u32)j;
            else if (nt > 0) { selpos[ti++] = (u32)j; --nt; }
        }
        if (t == 0)
            nsel_s = totalA + (uint)((long)totalT < rem ? (long)totalT : rem);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        for (long r = 0; r < K; ++r) {
            u32 top = 0;
            int topj = -1;
            for (long j = (long)t; j < C; j += 256) {
                if (a->has_keep) {
                    const u32 b = a->bshift >= 0 ? ((u32)j >> a->bshift) : ((u32)j / (u32)a->block);
                    if (!(((u32)krow[((long)(b >> 5)) * a->kcs] >> (b & 31)) & 1u)) continue;
                }
                const float v = srow[j * a->scs];
                if (!(v > -INFINITY)) continue;
                const u32 k = ds_key(v);
                if (k > top) { top = k; topj = (int)j; }
            }
            for (ushort off = 16; off > 0; off >>= 1) {
                const u32 ok = simd_shuffle_xor(top, off);
                const int oj = simd_shuffle_xor(topj, off);
                if (ok > top || (ok == top && oj >= 0 && (topj < 0 || oj < topj))) {
                    top = ok;
                    topj = oj;
                }
            }
            if ((t & 31u) == 0) { rk[t >> 5] = top; rj[t >> 5] = topj; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                u32 bk = rk[0];
                int bj = rj[0];
                for (int w = 1; w < 8; ++w) {
                    const u32 k2 = rk[w];
                    const int j2 = rj[w];
                    if (k2 > bk || (k2 == bk && j2 >= 0 && (bj < 0 || j2 < bj))) { bk = k2; bj = j2; }
                }
                rk[0] = bk;
                rj[0] = bj;
                if (bk != 0 && bj >= 0) {
                    srowsel[(long)nsel_s * a->selc] = bj;
                    ++nsel_s;
                    srow[(long)bj * a->scs] = -INFINITY;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
            if (rk[0] == 0 || rj[0] < 0) break;
        }
    }
    const uint nsel = nsel_s;
    if (tg_sel) {
        if (nsel > 1u) {
            uint S = 1u;
            while (S < nsel) S <<= 1;
            for (uint i = t; i < S; i += 256u)
                if (i >= nsel) selpos[i] = 0xffffffffu;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 2u; k <= S; k <<= 1) {
                for (uint j = k >> 1; j > 0; j >>= 1) {
                    for (uint i = t; i < S; i += 256u) {
                        const uint ixj = i ^ j;
                        if (ixj > i) {
                            const u32 pa = selpos[i], pb = selpos[ixj];
                            const bool up = (i & k) == 0;
                            const bool sw = up ? (pa > pb) : (pa < pb);
                            if (sw) { selpos[i] = pb; selpos[ixj] = pa; }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        for (long rr = (long)t; rr < K; rr += 256)
            srowsel[rr * a->selc] = (rr < (long)nsel) ? (int)selpos[rr] : -1;
    } else {
        /* min(K, C) > 2048 (rare: topk > 2048): the chosen positions are already in
         * device sel in rank order; t0 insertion-sorts them ascending in place. */
        if (nsel > 1u && t == 0) {
            for (uint i = 1; i < nsel; ++i) {
                const int v = srowsel[(long)i * a->selc];
                long j = (long)i;
                while (j > 0 && srowsel[(j - 1) * a->selc] > v) {
                    srowsel[j * a->selc] = srowsel[(j - 1) * a->selc];
                    --j;
                }
                srowsel[j * a->selc] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_device);
        for (long rr = (long)nsel + (long)t; rr < K; rr += 256)
            srowsel[rr * a->selc] = -1;
    }
}

/* ================================================ index_topk multi-part (slice 130) */
/* One threadgroup a row is sequential in its four radix passes (M=4 -> 4 TGs on 80 cores), so a
 * long reach is split over `parts` threadgroups (grid.y): each runs the same radix select on its
 * slice and writes its local top-K positions (-1 padded) to the candidate buffer; merge then
 * selects the global K by (key desc, position asc) and sorts them ascending -- the same set and
 * list order ds_index_topk produces, so the two kernels are bit-identical. */
struct DsTopkPartA {
    long sr, scs, kr, kcs, ps, selr;
    int M, C, K, ratio, block, bshift, has_keep, parts;
};
[[kernel]] void ds_index_topk_part(device const float* sc [[buffer(0)]],
                                   device const int* keep [[buffer(1)]],
                                   device const int* pos [[buffer(2)]],
                                   device int* cand [[buffer(3)]],
                                   constant DsTopkPartA* a [[buffer(4)]],
                                   uint2 g [[threadgroup_position_in_grid]],
                                   uint t [[thread_index_in_threadgroup]]) {
    const long m = (long)g.x;
    if (m >= a->M) return;
    long reach = (((long)pos[m * a->ps] + 1) / a->ratio);
    if (reach > a->C) reach = a->C;
    if (reach < 0) reach = 0;
    const long C = reach;
    const long K = a->K;
    const int parts = a->parts > 0 ? a->parts : 1;
    const long chunk = (C + parts - 1) / parts;
    const long jb = (long)g.y * chunk < C ? (long)g.y * chunk : C;
    const long je = (jb + chunk < C) ? (jb + chunk) : C;
    device const float* srow = sc + m * a->sr;
    device const int* krow = a->has_keep ? (keep + m * a->kr) : nullptr;
    device int* srowsel = cand + m * a->selr + (long)g.y * K;
    threadgroup atomic_uint hist[256];
    threadgroup u32 cnt[512];
    threadgroup u32 rk[8];
    long need = K;
    u32 prefix = 0u, mask = 0u;
    bool take_all = false;
    for (int pass = 3; pass >= 0; --pass) {
        for (uint i = t; i < 256u; i += 256u)
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int sh = pass * 8;
        for (long j = jb + (long)t; j < je; j += 256) {
            if (a->has_keep) {
                const u32 b = a->bshift >= 0 ? ((u32)j >> a->bshift) : ((u32)j / (u32)a->block);
                if (!(((u32)krow[((long)(b >> 5)) * a->kcs] >> (b & 31)) & 1u)) continue;
            }
            const float v = srow[j * a->scs];
            if (!(v > -INFINITY)) continue;
            const u32 k = ds_key(v);
            if ((k & mask) != prefix) continue;
            atomic_fetch_add_explicit(&hist[(k >> sh) & 0xffu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            u32 acc = 0u, total = 0u, above = 0u;
            int bsel = -1;
            for (int b = 255; b >= 0; --b) {
                const u32 c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (bsel < 0 && (long)acc + (long)c >= need) { bsel = b; above = acc; }
                acc += c;
                total += c;
            }
            rk[0] = (u32)bsel;
            rk[1] = total;
            rk[2] = above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pass == 3 && (long)rk[1] < need) { take_all = true; break; }
        need -= (long)rk[2];
        prefix |= ((u32)rk[0] << sh);
        mask |= (0xffu << sh);
    }
    if (take_all) { prefix = 0u; mask = 0u; need = 0; }
    const long ch2 = (je - jb + 255) / 256;
    const long ja = jb + (long)t * ch2;
    const long jz = (ja + ch2 < je) ? (ja + ch2) : je;
    u32 ac = 0u, tc = 0u;
    for (long j = ja; j < jz; ++j) {
        if (a->has_keep) {
            const u32 b = a->bshift >= 0 ? ((u32)j >> a->bshift) : ((u32)j / (u32)a->block);
            if (!(((u32)krow[((long)(b >> 5)) * a->kcs] >> (b & 31)) & 1u)) continue;
        }
        const float v = srow[j * a->scs];
        if (!(v > -INFINITY)) continue;
        const u32 k = ds_key(v);
        if (k < prefix) continue;
        if (k > prefix) ++ac; else ++tc;
    }
    cnt[t] = ac;
    cnt[256u + t] = tc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        u32 sa = 0u, st = 0u;
        for (uint i = 0u; i < 256u; ++i) {
            const u32 ca = cnt[i], cc = cnt[256u + i];
            cnt[i] = sa;
            cnt[256u + i] = st;
            sa += ca;
            st += cc;
        }
        rk[3] = sa;
        rk[4] = st;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const u32 aoff = cnt[t], toff = cnt[256u + t];
    const u32 totalA = rk[3], totalT = rk[4];
    const long rem = need;
    long nt = (long)toff < rem ? ((rem - (long)toff) < (long)tc ? (rem - (long)toff) : (long)tc) : 0;
    u32 ai = aoff, ti = totalA + toff;
    for (long j = ja; j < jz; ++j) {
        if (a->has_keep) {
            const u32 b = a->bshift >= 0 ? ((u32)j >> a->bshift) : ((u32)j / (u32)a->block);
            if (!(((u32)krow[((long)(b >> 5)) * a->kcs] >> (b & 31)) & 1u)) continue;
        }
        const float v = srow[j * a->scs];
        if (!(v > -INFINITY)) continue;
        const u32 k = ds_key(v);
        if (k < prefix) continue;
        if (k > prefix) srowsel[ai++] = (int)j;
        else if (nt > 0) { srowsel[ti++] = (int)j; --nt; }
    }
    const uint ns = totalA + (uint)((long)totalT < rem ? (long)totalT : rem);
    for (long rr = (long)ns + (long)t; rr < K; rr += 256) srowsel[rr] = -1;
}

struct DsTopkMergeA {
    long sr, scs, selr, selc, candr;
    int M, K, parts;
};
[[kernel]] void ds_index_topk_merge(device const float* sc [[buffer(0)]],
                                    device int* sel [[buffer(1)]],
                                    device const int* cand [[buffer(2)]],
                                    constant DsTopkMergeA* a [[buffer(3)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint t [[thread_index_in_threadgroup]]) {
    if (row >= (uint)a->M) return;
    const long m = (long)row;
    const long K = a->K;
    const long N = a->candr;
    device const float* srow = sc + m * a->sr;
    device const int* crow = cand + m * a->candr;
    device int* srowsel = sel + m * a->selr;
    threadgroup atomic_uint hist[256];
    threadgroup u32 cnt[512];
    threadgroup u32 rk[8];
    threadgroup uint selpos[2048];
    long need = K;
    u32 prefix = 0u, mask = 0u;
    u32 pt = 0xffffffffu;
    bool take_all = false;
    for (int pass = 3; pass >= 0; --pass) {
        for (uint i = t; i < 256u; i += 256u)
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int sh = pass * 8;
        for (long i = (long)t; i < N; i += 256) {
            const int p = crow[i];
            if (p < 0) continue;
            const float v = srow[(long)p * a->scs];
            if (!(v > -INFINITY)) continue;
            const u32 k = ds_key(v);
            if ((k & mask) != prefix) continue;
            atomic_fetch_add_explicit(&hist[(k >> sh) & 0xffu], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            u32 acc = 0u, total = 0u, above = 0u;
            int bsel = -1;
            for (int b = 255; b >= 0; --b) {
                const u32 c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (bsel < 0 && (long)acc + (long)c >= need) { bsel = b; above = acc; }
                acc += c;
                total += c;
            }
            rk[0] = (u32)bsel;
            rk[1] = total;
            rk[2] = above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (pass == 3 && (long)rk[1] < need) { take_all = true; break; }
        need -= (long)rk[2];
        prefix |= ((u32)rk[0] << sh);
        mask |= (0xffu << sh);
    }
    if (take_all) { prefix = 0u; mask = 0u; need = 0; }
    /* Ties at the threshold key: the `need` lowest positions (positions are unique per row). */
    if (need > 0) {
        u32 ppre = 0u, pmask = 0u;
        long pneed = need;
        for (int pass = 3; pass >= 0; --pass) {
            for (uint i = t; i < 256u; i += 256u)
                atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const int sh = pass * 8;
            for (long i = (long)t; i < N; i += 256) {
                const int p = crow[i];
                if (p < 0) continue;
                const float v = srow[(long)p * a->scs];
                if (!(v > -INFINITY)) continue;
                if (ds_key(v) != prefix) continue;
                const u32 pk = (u32)p;
                if ((pk & pmask) != ppre) continue;
                atomic_fetch_add_explicit(&hist[(pk >> sh) & 0xffu], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0) {
                u32 acc = 0u, total = 0u, above = 0u;
                int bsel = -1;
                for (int b = 0; b < 256; ++b) {
                    const u32 c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                    if (bsel < 0 && (long)acc + (long)c >= pneed) { bsel = b; above = acc; }
                    acc += c;
                    total += c;
                }
                rk[0] = (u32)bsel;
                rk[1] = total;
                rk[2] = above;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            pneed -= (long)rk[2];
            ppre |= ((u32)rk[0] << sh);
            pmask |= (0xffu << sh);
        }
        pt = ppre;
    }
    const long ch2 = (N + 255) / 256;
    const long ia = (long)t * ch2;
    const long iz = (ia + ch2 < N) ? ia + ch2 : N;
    u32 scnt = 0u;
    for (long i = ia; i < iz; ++i) {
        const int p = crow[i];
        if (p < 0) continue;
        const float v = srow[(long)p * a->scs];
        if (!(v > -INFINITY)) continue;
        const u32 k = ds_key(v);
        if ((k > prefix) || (need > 0 && k == prefix && (u32)p <= pt)) ++scnt;
    }
    cnt[t] = scnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        u32 s = 0u;
        for (uint i = 0u; i < 256u; ++i) {
            const u32 c = cnt[i];
            cnt[i] = s;
            s += c;
        }
        rk[3] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    u32 off = cnt[t];
    const uint ns = rk[3];
    for (long i = ia; i < iz; ++i) {
        const int p = crow[i];
        if (p < 0) continue;
        const float v = srow[(long)p * a->scs];
        if (!(v > -INFINITY)) continue;
        const u32 k = ds_key(v);
        if ((k > prefix) || (need > 0 && k == prefix && (u32)p <= pt)) selpos[off++] = (uint)p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ns > 1u) {
        uint S = 1u;
        while (S < ns) S <<= 1;
        for (uint i = t; i < S; i += 256u)
            if (i >= ns) selpos[i] = 0xffffffffu;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 2u; k <= S; k <<= 1) {
            for (uint j = k >> 1; j > 0; j >>= 1) {
                for (uint i = t; i < S; i += 256u) {
                    const uint ixj = i ^ j;
                    if (ixj > i) {
                        const u32 pa = selpos[i], pb = selpos[ixj];
                        const bool up = (i & k) == 0;
                        const bool sw = up ? (pa > pb) : (pa < pb);
                        if (sw) { selpos[i] = pb; selpos[ixj] = pa; }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    for (long rr = (long)t; rr < K; rr += 256)
        srowsel[rr * a->selc] = (rr < (long)ns) ? (int)selpos[rr] : -1;
}

/* ===================================================== attn_sparse_sink (512 threads a (row, head)) */
struct DsAttnA {
    long qr, outr, wbtr, wbtc, nwblk, cbtr, cbtc, ncblk, selr, selc, wus, ps, cs, sks;
    int nwbt, bs, ncbt, cbs, ratio, S, M, H, win, nk, cslot, lf8, comp;
    float scale;
    int splits;
    long o_cp, o_cst, o_tab, ops;
    int o_rot, o_off, o_block;
    int fuse;
    int vec;
};
/* One threadgroup a (row, head): 512 threads, a query of 512 dims staged to shared memory. Two
 * shared sizes: NKMAX 768 covers the DS41 window + topk (128 + 512) at ~8 KiB, which lets more
 * than one threadgroup live on a core; NKMAX 3072 is the general bound. The max reduction uses
 * the warp tree + 16 shared floats (one barrier instead of nine); the denominators and the output
 * sum keep the scalar key order, so the arithmetic is the slice-81 kernel's. */
template <int NKMAX, int NT>
static inline void ds_attn_body(device const ushort* q, device const ushort* wc,
                                device const int* wbt, device const int* wused,
                                device const ushort* cc, device const int* cbt,
                                device const int* sel, device const int* pos,
                                device const int* cu, device const float* sink,
                                device ushort* out, constant DsAttnA* a,
                                uint grp, uint tid,
                                threadgroup float* sp, threadgroup u32* koff,
                                threadgroup float* red, threadgroup uint4* qv,
                                threadgroup float* e4,
                                threadgroup float* smx_p, threadgroup float* sden_p) {
    const uint m = grp / (uint)a->H, hh = grp % (uint)a->H;
    if (m >= (uint)a->M || hh >= (uint)a->H) return;
    const long lm = (long)m;
    const int s = ds_seq_of_row(cu, a->cs, a->S, lm);
    const long p = pos[lm * a->ps];
    long lr = (long)cu[(long)(s + 1) * a->cs] - 1;
    lr = lr < 0 ? 0 : (lr >= a->M ? a->M - 1 : lr);
    const long first = pos[lr * a->ps] + 1 - (long)wused[(long)s * a->wus];
    const int nk = a->nk, win = a->win;
    threadgroup ushort* qs = (threadgroup ushort*)qv;
    if (tid < 512) qs[tid] = q[lm * a->qr + (long)hh * 512L + tid];
    if (tid < 256) e4[tid] = ds_e4m3(tid);
    const device uchar* cc8 = (const device uchar*)cc;
    const device ushort* cc16 = (const device ushort*)cc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* offsets per key */
    for (int k = (int)tid; k < nk; k += NT) {
        u32 off = 0xffffffffu;
        if (k < win) {
            const long j = p - win + 1 + k;
            const long r = j - first;
            if (j >= 0 && r >= 0 && r / a->bs < a->nwbt) {
                const long blk = wbt[(long)s * a->wbtr + (r / a->bs) * a->wbtc];
                if (blk >= 0 && blk < a->nwblk) off = (u32)((blk * a->bs + r % a->bs) * 512L);
            }
        } else if (a->comp) {
            const long c = sel[lm * a->selr + (long)(k - win) * a->selc];
            if (c >= 0) {
                const long col = (c * a->ratio) / a->cbs;
                if (col < a->ncbt) {
                    const long blk = cbt[(long)s * a->cbtr + col * a->cbtc];
                    if (blk >= 0 && blk < a->ncblk)
                        off = (u32)((blk * a->cbs + (c * a->ratio) % a->cbs) * (long)a->cslot);
                }
            }
        }
        koff[k] = off;
        float score = -INFINITY;
        if (off != 0xffffffffu) {
            float d = 0.0f;
            if (k < win) {
                const device uint4* kp = (const device uint4*)(wc + off);
#pragma unroll 1
                for (int d0 = 0; d0 < 512; d0 += 8)
                    d = ds_fma8_bf(d, qv[d0 >> 3], kp[d0 >> 3]);
            } else if (a->lf8) {
                if ((a->cslot & 15) == 0) {
                    const device uint4* kp = (const device uint4*)(cc8 + off);
#pragma unroll 1
                    for (int g = 0; g < 32; ++g) {
                        const float ksc = e4[cc8[off + 512 + g]];
                        const uint4 cv = kp[g];
                        d = ds_fma8_e4(d, qv[2 * g], uint2{cv.x, cv.y}, ksc, e4);
                        d = ds_fma8_e4(d, qv[2 * g + 1], uint2{cv.z, cv.w}, ksc, e4);
                    }
                } else {
#pragma unroll 1
                    for (int d0 = 0; d0 < 512; ++d0) {
                        const float kv = e4[cc8[off + d0]] * e4[cc8[off + 512 + (d0 >> 4)]];
                        d = fma(ds_bf(qs[d0]), kv, d);
                    }
                }
            } else {
                const device uint4* kp = (const device uint4*)(cc16 + off);
#pragma unroll 1
                for (int d0 = 0; d0 < 512; d0 += 8)
                    d = ds_fma8_bf(d, qv[d0 >> 3], kp[d0 >> 3]);
            }
            score = d * a->scale;
        }
        sp[k] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* max over scores, floored at -1e30 (a NaN never wins) */
    float mx = -1e30f;
    for (int k = (int)tid; k < nk; k += NT) {
        const float v = sp[k];
        if (mx < v) mx = v;
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        const float o = simd_shuffle_xor(mx, off);
        if (mx < o) mx = o;
    }
    if ((tid & 31u) == 0) red[tid >> 5] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mm = red[0];
        for (int w = 1; w < NT / 32; ++w)
            if (mm < red[w]) mm = red[w];
        *smx_p = mm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mxa = *smx_p;
    for (int k = (int)tid; k < nk; k += NT)
        sp[k] = (koff[k] != 0xffffffffu) ? precise::exp(sp[k] - mxa) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = 0.0f;
        for (int k = 0; k < nk; ++k) sum = sum + sp[k];
        sum = sum + precise::exp(sink[(long)hh * a->sks] - mxa);
        *sden_p = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float den = *sden_p;
    if (tid < 512) {
        float acc = 0.0f;
        const int wn = nk < win ? nk : win;
        for (int k = 0; k < wn; ++k) {
            const float pk = sp[k];
            const u32 off = koff[k];
            if (pk != 0.0f && off != 0xffffffffu) {
                const float prod = pk * ds_bf(wc[off + tid]);
                acc = acc + prod;
            }
        }
        if (a->lf8) {
            for (int k = wn; k < nk; ++k) {
                const float pk = sp[k];
                const u32 off = koff[k];
                if (pk != 0.0f && off != 0xffffffffu) {
                    const float kv = e4[cc8[off + tid]] * e4[cc8[off + 512 + (tid >> 4)]];
                    const float prod = pk * kv;
                    acc = acc + prod;
                }
            }
        } else {
            for (int k = wn; k < nk; ++k) {
                const float pk = sp[k];
                const u32 off = koff[k];
                if (pk != 0.0f && off != 0xffffffffu) {
                    const float prod = pk * ds_bf(cc16[off + tid]);
                    acc = acc + prod;
                }
            }
        }
        out[lm * a->outr + (long)hh * 512L + tid] = ds_bf16(acc / den);
    }
}

#define DS_ATTN_KERNEL(NAME, NKMAX, NT)                                                      \
[[kernel]] void NAME(device const ushort* q [[buffer(0)]], device const ushort* wc [[buffer(1)]], \
                     device const int* wbt [[buffer(2)]], device const int* wused [[buffer(3)]], \
                     device const ushort* cc [[buffer(4)]], device const int* cbt [[buffer(5)]], \
                     device const int* sel [[buffer(6)]], device const int* pos [[buffer(7)]],  \
                     device const int* cu [[buffer(8)]], device const float* sink [[buffer(9)]], \
                     device ushort* out [[buffer(10)]], constant DsAttnA* a [[buffer(11)]],     \
                     uint grp [[threadgroup_position_in_grid]],                                 \
                     uint tid [[thread_index_in_threadgroup]]) {                                \
    threadgroup float sp[NKMAX];                                                                \
    threadgroup u32 koff[NKMAX];                                                                \
    threadgroup float red[NT / 32];                                                             \
    threadgroup float smx_s, sden_s;                                                            \
    threadgroup uint4 qv[64];                                                                   \
    threadgroup float e4[256];                                                                  \
    ds_attn_body<NKMAX, NT>(q, wc, wbt, wused, cc, cbt, sel, pos, cu, sink, out, a, grp, tid,   \
                            sp, koff, red, qv, e4, &smx_s, &sden_s);                            \
}
DS_ATTN_KERNEL(ds_attn_sparse_sink, 3072, 512)
DS_ATTN_KERNEL(ds_attn_sparse_sink_768, 768, 640)

/* ===================================================== rope_rows */
struct DsRopeA {
    long xp, cp, cst, ps, M, tab_rows;
    int hd, hrot, off, pairs, gptj;
    float sign;
};
[[kernel]] void ds_rope_rows(device ushort* x [[buffer(0)]], device const float* cs [[buffer(1)]],
                             device const int* pos [[buffer(2)]], constant DsRopeA* a [[buffer(3)]],
                             uint2 gid [[thread_position_in_grid]]) {
    const int q = (int)gid.x;
    const long m = (long)gid.y;
    if (q >= a->pairs || m >= a->M) return;
    const int hh = q / a->hrot, i = q - hh * a->hrot;
    const long ia = (long)hh * a->hd + a->off + (a->gptj ? 2 * i : i);
    const long ib = a->gptj ? ia + 1 : ia + a->hrot;
    const long p = pos[m * a->ps];
    if (p < 0 || p >= a->tab_rows) return;
    const float c = cs[p * a->cp + (long)i * a->cst];
    const float sn = a->sign * cs[p * a->cp + (long)(a->hrot + i) * a->cst];
    device ushort* row = x + m * a->xp;
    const float va = ds_bf(row[ia]), vb = ds_bf(row[ib]);
    row[ia] = ds_bf16(va * c - vb * sn);
    row[ib] = ds_bf16(va * sn + vb * c);
}

/* rope_rows then quant_roundtrip in one pass, in place: quant_group_kernel's shape (a thread a
 * column, rows over grid.y); a rotated column takes its gptj partner (the other lane of its
 * even/odd pair, the same simdgroup) by a shuffle, forms its half of rope_rows' pair and rounds it
 * as rope_rows stores it, then folds the stored value into the block amax. */ 
struct DsRopeRtA {
    long xp, cp, cst, ps, rows, tab_rows, gy;
    int hd, hrot, off, n, block, fmt, sc;
    float sign;
};
[[kernel]] void ds_rope_rows_roundtrip(device ushort* x [[buffer(0)]], device const float* cs [[buffer(1)]],
                                       device const int* pos [[buffer(2)]], constant DsRopeRtA* a [[buffer(3)]],
                                       uint2 grp [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    const int col = (int)(grp.x * 256u + tid);
    const bool in = col < a->n;
    const int hh = col / a->hd, d = col - hh * a->hd - a->off;
    const bool rot = in && d >= 0 && d < 2 * a->hrot;
    const int i = d >> 1;
    const bool is_a = (d & 1) == 0;
    for (long m = (long)grp.y; m < a->rows; m += a->gy) {
        device ushort* row = x + m * a->xp;
        const uint32_t h = in ? (uint32_t)row[col] : 0u;
        const uint32_t hp = (uint32_t)simd_shuffle_xor(h, (ushort)1);
        float v = ds_bf((u16)h);
        const long p = pos[m * a->ps];
        if (rot && p >= 0 && p < a->tab_rows) {
            const float c = cs[p * a->cp + (long)i * a->cst];
            const float sn = a->sign * cs[p * a->cp + (long)(a->hrot + i) * a->cst];
            const float va = is_a ? v : ds_bf((u16)hp), vb = is_a ? ds_bf((u16)hp) : v;
            v = ds_bf(is_a ? ds_bf16(va * c - vb * sn) : ds_bf16(va * sn + vb * c));
        }
        float af = fabs(v);
        af = (af == af) ? af : 0.0f;
        const float amax = ds_xor_maxf((u32)a->block, af);
        if (in) row[col] = ds_bf16(ds_roundtrip(v, ds_block_scale(amax, a->fmt, a->sc), a->fmt));
    }
}

/* rmsnorm (x, w -> y), rope and the quant roundtrip on y, in one pass: rmsnorm_rope_roundtrip's
 * three-launch chain folded into one threadgroup per row (256 threads, col tid + 256k). The row
 * sum is ds_rmsnorm_row's chain and eight-partial order, the normed value is its f2bf_nq store,
 * and the rope pairs are gptj lanes (col, col^1, so one simdgroup shuffle carries the partner);
 * a 32-column block is one warp, so ds_xor_maxf gives quant_row's amax. */
struct DsNormRopeRtA {
    long x_ld, y_ld, cp, cst, ps, rows, tab_rows;
    int hd, hrot, off, n, block, fmt, sc, wf32;
    float eps, wadd, mult, sign;
};
[[kernel]] void ds_norm_rope_rows_roundtrip(device const ushort* x [[buffer(0)]],
                                            device const void* w [[buffer(1)]],
                                            device ushort* y [[buffer(2)]],
                                            device const float* cs [[buffer(3)]],
                                            device const int* pos [[buffer(4)]],
                                            constant DsNormRopeRtA* a [[buffer(5)]],
                                            uint rowg [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]]) {
    const long row = (long)rowg;
    if (row >= a->rows) return;
    const long n = a->n;
    const device ushort* xr = x + row * a->x_ld;
    device ushort* yr = y + row * a->y_ld;
    float ss = 0.0f;
    for (long i = (long)tid; i < n; i += 256) {
        const float v = ds_bf(xr[i]);
        ss = ss + v * v;
    }
    threadgroup float wsum[8];
    const float wv = ds_wave_sum(ss);
    if ((tid & 31u) == 0) wsum[tid >> 5] = wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int q = 0; q < 8; ++q) total = total + wsum[q];
    const float rstd = 1.0f / sqrt(total / (float)n + a->eps);
    const device float* wf = (const device float*)w;
    const device ushort* wb = (const device ushort*)w;
    const long p = pos[row * a->ps];
    const bool pv = p >= 0 && p < a->tab_rows;
    for (long i = (long)tid; i < n; i += 256) {
        const float v = ds_bf(xr[i]);
        const float g = a->wf32 ? wf[i] : ds_bf(wb[i]);
        const uint32_t h = (uint32_t)f2bf_nq(v * rstd * (g + a->wadd) * a->mult);
        const uint32_t hp = (uint32_t)simd_shuffle_xor(h, (ushort)1);
        float vn = ds_bf((u16)h);
        const int hh = (int)i / a->hd, d = (int)i - hh * a->hd - a->off;
        if (pv && d >= 0 && d < 2 * a->hrot) {
            const int pi = d >> 1;
            const bool is_a = (d & 1) == 0;
            const float c = cs[p * a->cp + (long)pi * a->cst];
            const float sn = a->sign * cs[p * a->cp + (long)(a->hrot + pi) * a->cst];
            const float va = is_a ? vn : ds_bf((u16)hp), vb = is_a ? ds_bf((u16)hp) : vn;
            vn = ds_bf(is_a ? ds_bf16(va * c - vb * sn) : ds_bf16(va * sn + vb * c));
        }
        float af = fabs(vn);
        af = (af == af) ? af : 0.0f;
        const float amax = ds_xor_maxf((u32)a->block, af);
        yr[i] = ds_bf16(ds_roundtrip(vn, ds_block_scale(amax, a->fmt, a->sc), a->fmt));
    }
}

/* rmsnorm_rope_roundtrip_store: ds_norm_rope_rows_roundtrip above and kv_store_bf16's scatter of
 * the finished row (its first half k, its second v) into the paged cache at slot_mapping, in one
 * launch: the same row sum, rope pair and quant block, so the row and every stored word are the
 * two kernels' bytes. */
struct DsNormRopeStoreA {
    long x_ld, y_ld, cp, cst, ps, rows, tab_rows, sb, so, sd;
    int hd, hrot, off, n, block, fmt, sc, wf32, sblock;
    float eps, wadd, mult, sign;
};
[[kernel]] void ds_norm_rope_store(device const ushort* x [[buffer(0)]],
                                   device const void* w [[buffer(1)]],
                                   device ushort* y [[buffer(2)]],
                                   device const float* cs [[buffer(3)]],
                                   device const int* pos [[buffer(4)]],
                                   device const int* sm [[buffer(5)]],
                                   device ushort* kv [[buffer(6)]],
                                   constant DsNormRopeStoreA* a [[buffer(7)]],
                                   uint rowg [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    const long row = (long)rowg;
    if (row >= a->rows) return;
    const long n = a->n;
    const device ushort* xr = x + row * a->x_ld;
    device ushort* yr = y + row * a->y_ld;
    float ss = 0.0f;
    for (long i = (long)tid; i < n; i += 256) {
        const float v = ds_bf(xr[i]);
        ss = ss + v * v;
    }
    threadgroup float wsum[8];
    const float wv = ds_wave_sum(ss);
    if ((tid & 31u) == 0) wsum[tid >> 5] = wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int q = 0; q < 8; ++q) total = total + wsum[q];
    const float rstd = 1.0f / sqrt(total / (float)n + a->eps);
    const device float* wf = (const device float*)w;
    const device ushort* wb = (const device ushort*)w;
    const long p = pos[row * a->ps];
    const bool pv = p >= 0 && p < a->tab_rows;
    const int slot = sm[row];
    const long blk = (long)slot / a->sblock, soff = (long)slot % a->sblock;
    const long cb = blk * a->sb + soff * a->so;
    for (long i = (long)tid; i < n; i += 256) {
        const float v = ds_bf(xr[i]);
        const float g = a->wf32 ? wf[i] : ds_bf(wb[i]);
        const uint32_t h = (uint32_t)f2bf_nq(v * rstd * (g + a->wadd) * a->mult);
        const uint32_t hp = (uint32_t)simd_shuffle_xor(h, (ushort)1);
        float vn = ds_bf((u16)h);
        const int hh = (int)i / a->hd, d = (int)i - hh * a->hd - a->off;
        if (pv && d >= 0 && d < 2 * a->hrot) {
            const int pi = d >> 1;
            const bool is_a = (d & 1) == 0;
            const float c = cs[p * a->cp + (long)pi * a->cst];
            const float sn = a->sign * cs[p * a->cp + (long)(a->hrot + pi) * a->cst];
            const float va = is_a ? vn : ds_bf((u16)hp), vb = is_a ? ds_bf((u16)hp) : vn;
            vn = ds_bf(is_a ? ds_bf16(va * c - vb * sn) : ds_bf16(va * sn + vb * c));
        }
        float af = fabs(vn);
        af = (af == af) ? af : 0.0f;
        const float amax = ds_xor_maxf((u32)a->block, af);
        const ushort yb = ds_bf16(ds_roundtrip(vn, ds_block_scale(amax, a->fmt, a->sc), a->fmt));
        yr[i] = yb;
        if (slot >= 0) kv[cb + i * a->sd] = yb;
    }
}

/* ===================================================== softmax_pool */
struct DsPoolA {
    long sp, op, pgs;
    int n, ratio, W, has_page;
};
[[kernel]] void ds_softmax_pool(device const float* st [[buffer(0)]], device ushort* out [[buffer(1)]],
                                device const int* page [[buffer(2)]], constant DsPoolA* a [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
    const int c = (int)gid.x;
    const long w = (long)gid.y;
    if (c >= a->n || w >= a->W) return;
    if (a->has_page && page[w * a->pgs] < 0) return;
    const device float* b = st + w * a->ratio * a->sp;
    float mx = -INFINITY;
    for (int i = 0; i < a->ratio; ++i) {
        const float v = b[(long)i * a->sp + a->n + c];
        if (mx < v) mx = v;
    }
    float den = 0.0f;
    for (int i = 0; i < a->ratio; ++i)
        den = den + precise::exp(b[(long)i * a->sp + a->n + c] - mx);
    float acc = 0.0f;
    for (int i = 0; i < a->ratio; ++i) {
        const float e = precise::exp(b[(long)i * a->sp + a->n + c] - mx);
        const float q = e / den;
        const float prod = q * b[(long)i * a->sp + c];
        acc = acc + prod;
    }
    out[w * a->op + c] = ds_bf16(acc);
}

/* ===================================================== mhc_collapse */
struct DsCollapseA {
    long hp, pp, ps, xp, rows;
    int n, hc;
};
[[kernel]] void ds_mhc_collapse(device const ushort* h [[buffer(0)]], device const float* pre [[buffer(1)]],
                                device ushort* x [[buffer(2)]], constant DsCollapseA* a [[buffer(3)]],
                                uint2 gid [[thread_position_in_grid]]) {
    const int i = (int)gid.x;
    const long r = (long)gid.y;
    if (i >= a->n || r >= a->rows) return;
    float v = 0.0f;
    for (int j = 0; j < a->hc; ++j) {
        const float pj = pre[r * a->pp + (long)j * a->ps];
        const float hj = ds_bf(h[r * a->hp + (long)j * a->n + i]);
        const float prod = pj * hj;
        v = v + prod;
    }
    x[r * a->xp + i] = ds_bf16(v);
}

/* Slice 138: mhc_collapse_rmsnorm in one launch (the same two steps in one threadgroup a row:
 * collapse into x with the collapse kernel's per-column order, fold the stored bf16 into the sum
 * of squares in ds_rmsnorm_row's partition order, then write y). */
struct DsCollapseNormA {
    long hp, pp, ps, xp, y_ld, rows;
    int n, hc, wf32;
    float eps, wadd, mult;
};
template <int HC>
static inline void ds_collapse_norm_body(device const ushort* h, device const float* pre,
                                         device ushort* x, device const void* w, device ushort* y,
                                         constant DsCollapseNormA* a, long m, uint tid,
                                         threadgroup float* wsum) {
    const long n = a->n;
    const device ushort* hr = h + m * a->hp;
    const device float* pr = pre + m * a->pp;
    device ushort* xr = x + m * a->xp;
    float ss = 0.0f;
    for (long i = (long)tid; i < n; i += 256) {
        float v = 0.0f;
#pragma unroll
        for (int j = 0; j < HC; ++j) {
            const float prod = pr[(long)j * a->ps] * ds_bf(hr[(long)j * n + i]);
            v = v + prod;
        }
        const ushort b = ds_bf16(v);
        xr[i] = b;
        const float bv = ds_bf(b);
        ss = ss + bv * bv;
    }
    const float wv = ds_wave_sum(ss);
    if ((tid & 31u) == 0) wsum[tid >> 5] = wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int q = 0; q < 8; ++q) total = total + wsum[q];
    const float rstd = 1.0f / sqrt(total / (float)n + a->eps);
    const device float* wf = (const device float*)w;
    const device ushort* wb = (const device ushort*)w;
    device ushort* yr = y + m * a->y_ld;
    for (long i = (long)tid; i < n; i += 256) {
        const float v2 = ds_bf(xr[i]);
        const float g = a->wf32 ? wf[i] : ds_bf(wb[i]);
        const float o2 = v2 * rstd * (g + a->wadd) * a->mult;
        yr[i] = f2bf_nq(o2);
    }
}
[[kernel]] void ds_mhc_collapse_norm(device const ushort* h [[buffer(0)]], device const float* pre [[buffer(1)]],
                                     device ushort* x [[buffer(2)]], device const void* w [[buffer(3)]],
                                     device ushort* y [[buffer(4)]], constant DsCollapseNormA* a [[buffer(5)]],
                                     uint rowg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const long m = (long)rowg;
    if (m >= a->rows) return;
    threadgroup float wsum[8];
    switch (a->hc) {
        case 2: ds_collapse_norm_body<2>(h, pre, x, w, y, a, m, tid, wsum); break;
        case 3: ds_collapse_norm_body<3>(h, pre, x, w, y, a, m, tid, wsum); break;
        case 4: ds_collapse_norm_body<4>(h, pre, x, w, y, a, m, tid, wsum); break;
        case 5: ds_collapse_norm_body<5>(h, pre, x, w, y, a, m, tid, wsum); break;
        case 6: ds_collapse_norm_body<6>(h, pre, x, w, y, a, m, tid, wsum); break;
        case 7: ds_collapse_norm_body<7>(h, pre, x, w, y, a, m, tid, wsum); break;
        default: ds_collapse_norm_body<8>(h, pre, x, w, y, a, m, tid, wsum); break;
    }
}

/* Slice 138: mhc_post_collapse_rmsnorm with the following mhc_mix fused in one launch (the
 * optional trailing operands). The post/collapse/norm body is ds_post_collapse_norm_body's; the
 * mix reads the out row just written (same thread's columns, the part_q lane chain order over
 * the flattened row, so each thread's chain matches ds_mhc_mix_part_q's), reduces in part_q's
 * eight simdgroup partials and runs fin's arithmetic on thread 0 -- bit-exact with the chain. */
struct DsPostMixA {
    long xp, hp, ptp, cbp, op, pp, pst, x_ld, y_ld, rows;
    long fp, sst, bst, prp2, prs2, pop, pos, cp, cs;
    int n, hc, wf32, iters;
    float eps, wadd, mult, heps;
};
template <int HC>
static inline void ds_pcn_mix_body(device const ushort* xi, device const ushort* h,
                                   device float* post, device float* comb,
                                   device ushort* out, device const float* pre,
                                   device ushort* x, device const void* w, device ushort* y,
                                   device const float* fn, device const float* scale,
                                   device const float* base, device float* preout,
                                   device float* post_out, device float* comb_out,
                                   constant DsPostMixA* a, long m, uint tid,
                                   threadgroup float* wsum, threadgroup float* mpart,
                                   threadgroup float* tb) {
    constexpr int MIX = HC * (HC + 2), NN = HC * HC, Q = MIX + 1;
    const long n = a->n;
    const device float* wf = (const device float*)w;
    const device ushort* wb = (const device ushort*)w;
    float pj[HC], pk[HC], cb[HC][HC];
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        pj[k] = pre[m * a->pp + (long)k * a->pst];
        pk[k] = post[m * a->ptp + (long)k];
#pragma unroll
        for (int j = 0; j < HC; ++j) cb[j][k] = comb[m * a->cbp + (long)j * HC + k];
    }
    const device ushort* xir = xi + m * a->xp;
    const device ushort* hr = h + m * a->hp;
    device ushort* orow = out + m * a->op;
    device ushort* xr = x + (long)m * a->x_ld;
    float ss = 0.0f;
    for (long i = (long)tid; i < n; i += 256) {
        ushort hv[HC];
#pragma unroll
        for (int j = 0; j < HC; ++j) hv[j] = hr[(long)j * n + i];
        const float xv = ds_bf(xir[i]);
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            float u = 0.0f;
#pragma unroll
            for (int j = 0; j < HC; ++j) {
                const float prod = cb[j][k] * ds_bf(hv[j]);
                u = u + prod;
            }
            u = u + pk[k] * xv;
            const ushort o = f2bf_nq(u);
            orow[(long)k * n + i] = o;
            const float od = ds_bf(o);
            const float prod = pj[k] * od;
            v = v + prod;
        }
        const ushort b = ds_bf16(v);
        xr[i] = b;
        const float bv = ds_bf(b);
        ss = ss + bv * bv;
    }
    const float wv = ds_wave_sum(ss);
    if ((tid & 31u) == 0) wsum[tid >> 5] = wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int q = 0; q < 8; ++q) total = total + wsum[q];
    const float rstd = 1.0f / sqrt(total / (float)n + a->eps);
    device ushort* yr = y + m * a->y_ld;
    for (long i = (long)tid; i < n; i += 256) {
        const float v2 = ds_bf(xr[i]);
        const float g = a->wf32 ? wf[i] : ds_bf(wb[i]);
        const float o2 = v2 * rstd * (g + a->wadd) * a->mult;
        yr[i] = f2bf_nq(o2);
    }
    /* the following mhc_mix over the out row: each thread's columns are those part_q's warp lane
     * chains (c = tid, tid+256, ..); wave sums per q, then the eight partials add in order. */
    const long width = n * HC;
    float acc[Q];
#pragma unroll
    for (int j = 0; j < Q; ++j) acc[j] = 0.0f;
    for (long c = (long)tid; c < width; c += 256) {
        const float v = ds_bf(orow[c]);
#pragma unroll
        for (int j = 0; j < MIX; ++j) {
            const float wq = fn[(long)j * a->fp + c];
            acc[j] = acc[j] + v * wq;
        }
        acc[MIX] = acc[MIX] + v * v;
    }
    const uint lane = tid & 31u, sg = tid >> 5;
#pragma unroll
    for (int j = 0; j < Q; ++j) {
        const float s = ds_wave_sum(acc[j]);
        if (lane == 0) mpart[sg * Q + j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < (uint)Q) {
        float s = mpart[tid];
        for (uint u = 1; u < 8; ++u) s = s + mpart[u * Q + tid];
        tb[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    const float inv = 1.0f / sqrt(tb[MIX] / (float)width + a->eps);
    float cf[Q];
#pragma unroll
    for (int j = 0; j < Q; ++j) cf[j] = tb[j] * inv;
    const float s0 = scale[0], s1 = scale[a->sst], s2 = scale[2 * a->sst];
    for (int jl = 0; jl < HC; ++jl) {
        const float bpre = base[(long)jl * a->bst];
        const float zpre = -(cf[jl] * s0 + bpre);
        const float bpost = base[(long)(HC + jl) * a->bst];
        const float zz = cf[HC + jl] * s1 + bpost;
        preout[m * a->prp2 + (long)jl * a->prs2] = 1.0f / (1.0f + precise::exp(zpre)) + a->heps;
        post_out[m * a->pop + (long)jl * a->pos] = 2.0f / (1.0f + precise::exp(-zz));
    }
    float cmat[NN];
#pragma unroll
    for (int e = 0; e < NN; ++e) {
        const float bc = base[(long)(2 * HC + e) * a->bst];
        cmat[e] = cf[2 * HC + e] * s2 + bc;
    }
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        float mxr = -INFINITY;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float v = cmat[r * HC + k];
            if (mxr < v) mxr = v;
        }
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            cmat[r * HC + k] = precise::exp(cmat[r * HC + k] - mxr);
            sum = sum + cmat[r * HC + k];
        }
#pragma unroll
        for (int k = 0; k < HC; ++k) cmat[r * HC + k] = cmat[r * HC + k] / sum + a->heps;
    }
    for (int it = 0; it < a->iters; ++it) {
        if (it) {
#pragma unroll
            for (int r = 0; r < HC; ++r) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < HC; ++k) s = s + cmat[r * HC + k];
                const float den = s + a->heps;
#pragma unroll
                for (int k = 0; k < HC; ++k) cmat[r * HC + k] = cmat[r * HC + k] / den;
            }
        }
#pragma unroll
        for (int col = 0; col < HC; ++col) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < HC; ++j) s = s + cmat[j * HC + col];
            const float den = s + a->heps;
#pragma unroll
            for (int j = 0; j < HC; ++j) cmat[j * HC + col] = cmat[j * HC + col] / den;
        }
    }
#pragma unroll
    for (int e = 0; e < NN; ++e) comb_out[m * a->cp + (long)e * a->cs] = cmat[e];
}
[[kernel]] void ds_pcn_mix(device const ushort* xi [[buffer(0)]], device const ushort* h [[buffer(1)]],
                           device float* post [[buffer(2)]], device float* comb [[buffer(3)]],
                           device ushort* out [[buffer(4)]], device const float* pre [[buffer(5)]],
                           device ushort* x [[buffer(6)]], device const void* w [[buffer(7)]],
                           device ushort* y [[buffer(8)]], device const float* fn [[buffer(9)]],
                           device const float* scale [[buffer(10)]], device const float* base [[buffer(11)]],
                           device float* preout [[buffer(12)]], device float* post_out [[buffer(13)]],
                           device float* comb_out [[buffer(14)]], constant DsPostMixA* a [[buffer(15)]],
                           uint rowg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const long m = (long)rowg;
    if (m >= a->rows) return;
    threadgroup float wsum[8];
    threadgroup float mpart[8 * 81];
    threadgroup float tb[81];
    switch (a->hc) {
        case 2: ds_pcn_mix_body<2>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,a,m,tid,wsum,mpart,tb); break;
        case 3: ds_pcn_mix_body<3>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,a,m,tid,wsum,mpart,tb); break;
        case 4: ds_pcn_mix_body<4>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,a,m,tid,wsum,mpart,tb); break;
        case 5: ds_pcn_mix_body<5>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,a,m,tid,wsum,mpart,tb); break;
        case 6: ds_pcn_mix_body<6>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,a,m,tid,wsum,mpart,tb); break;
        case 7: ds_pcn_mix_body<7>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,a,m,tid,wsum,mpart,tb); break;
        default: ds_pcn_mix_body<8>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,a,m,tid,wsum,mpart,tb); break;
    }
}
/* Slice 138: pcn + mix in one launch. One TG per row runs the pcn part into out/xc/y and stores a
 * device-scope flag; Q TGs per row each do one q (8 warps = the 8 part_q partials, summed 0..7
 * like fin); the last of the Q to pass the row's counter does fin. The q TGs read out across TGs:
 * they spin on the pcn TG's flag and load out with 32-bit device atomic loads (one word a bf16
 * pair), so the launcher requires an even out width and row stride. Scheduling assumes the pcn
 * TG is dispatched and reaches its flag store while the q TGs wait; Metal gives no formal
 * cross-threadgroup dispatch-order guarantee, so the design relies on the decode grid
 * (rows*(Q+1) TGs) being small enough for the pcn TGs to be resident and progressing. */
template <int HC, int TAIL, int SPLIT = 1>
static inline void ds_pcn_mix_qf_fin(device float* post_out, device float* comb_out,
                                     device const float* scale,
                                     device const float* base, device float* preout,
                                     device atomic_uint* rowp, constant DsPostMixA* a, long row, long width) {
    constexpr int MIX = HC * (HC + 2), NN = HC * HC, Q = MIX + 1;
    float tb[Q];
#pragma unroll
    for (int j = 0; j < Q; ++j)
        tb[j] = as_type<float>(atomic_load_explicit(rowp + j, memory_order_relaxed));
    /* rowp[Q+2] counts slice arrivals (S) then slice completions (2S); wait until every slice
     * has read rstd and its ready flag before zeroing, else a late slice reads 0 or spins. */
    if (SPLIT > 1) {
        while (atomic_load_explicit(rowp + Q + 2, memory_order_relaxed) < 2u * (uint)SPLIT) {}
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
    }
#pragma unroll
    for (int j = 0; j < Q + TAIL; ++j) atomic_store_explicit(rowp + j, 0u, memory_order_relaxed);
    const float inv = 1.0f / sqrt(tb[MIX] / (float)width + a->eps);
    float cf[Q];
#pragma unroll
    for (int j = 0; j < Q; ++j) cf[j] = tb[j] * inv;
    const float s0 = scale[0], s1 = scale[a->sst], s2 = scale[2 * a->sst];
    for (int jl = 0; jl < HC; ++jl) {
        const float bpre = base[(long)jl * a->bst];
        const float zpre = -(cf[jl] * s0 + bpre);
        const float bpost = base[(long)(HC + jl) * a->bst];
        const float zz = cf[HC + jl] * s1 + bpost;
        preout[row * a->prp2 + (long)jl * a->prs2] = 1.0f / (1.0f + precise::exp(zpre)) + a->heps;
        post_out[row * a->pop + (long)jl * a->pos] = 2.0f / (1.0f + precise::exp(-zz));
    }
    float cmat[NN];
#pragma unroll
    for (int e = 0; e < NN; ++e) {
        const float bc = base[(long)(2 * HC + e) * a->bst];
        cmat[e] = cf[2 * HC + e] * s2 + bc;
    }
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        float mxr = -INFINITY;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float v = cmat[r * HC + k];
            if (mxr < v) mxr = v;
        }
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            cmat[r * HC + k] = precise::exp(cmat[r * HC + k] - mxr);
            sum = sum + cmat[r * HC + k];
        }
#pragma unroll
        for (int k = 0; k < HC; ++k) cmat[r * HC + k] = cmat[r * HC + k] / sum + a->heps;
    }
    for (int it = 0; it < a->iters; ++it) {
        if (it) {
#pragma unroll
            for (int r = 0; r < HC; ++r) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < HC; ++k) s = s + cmat[r * HC + k];
                const float den = s + a->heps;
#pragma unroll
                for (int k = 0; k < HC; ++k) cmat[r * HC + k] = cmat[r * HC + k] / den;
            }
        }
#pragma unroll
        for (int col = 0; col < HC; ++col) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < HC; ++j) s = s + cmat[j * HC + col];
            const float den = s + a->heps;
#pragma unroll
            for (int j = 0; j < HC; ++j) cmat[j * HC + col] = cmat[j * HC + col] / den;
        }
    }
#pragma unroll
    for (int e = 0; e < NN; ++e) comb_out[row * a->cp + (long)e * a->cs] = cmat[e];
}
template <int HC>
static inline void ds_pcn_mix_qf_body(device const ushort* xi, device const ushort* h,
                                     device float* post, device float* comb,
                                     device ushort* out, device const float* pre,
                                     device ushort* x, device const void* w, device ushort* y,
                                     device const float* fn, device const float* scale,
                                     device const float* base, device float* preout,
                                     device float* post_out, device float* comb_out,
                                     device atomic_uint* scr, constant DsPostMixA* a,
                                     uint grp, uint tid, threadgroup float* tg, threadgroup uint* lastp) {
    constexpr int MIX = HC * (HC + 2), NN = HC * HC, Q = MIX + 1;
    const uint rows = (uint)a->rows;
    const long n = a->n;
    const long width = n * HC;
    if (grp < rows) {
        const long m = (long)grp;
        device atomic_uint* rowp = scr + m * (Q + 2);
        const device float* wf = (const device float*)w;
        const device ushort* wb = (const device ushort*)w;
        float pj[HC], pk[HC], cb[HC][HC];
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            pj[k] = pre[m * a->pp + (long)k * a->pst];
            pk[k] = post[m * a->ptp + (long)k];
#pragma unroll
            for (int j = 0; j < HC; ++j) cb[j][k] = comb[m * a->cbp + (long)j * HC + k];
        }
        const device ushort* xir = xi + m * a->xp;
        const device ushort* hr = h + m * a->hp;
        device ushort* orow = out + m * a->op;
        device ushort* xr = x + (long)m * a->x_ld;
        float ss = 0.0f;
        for (long i = (long)tid; i < n; i += 256) {
            ushort hv[HC];
#pragma unroll
            for (int j = 0; j < HC; ++j) hv[j] = hr[(long)j * n + i];
            const float xv = ds_bf(xir[i]);
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                float u = 0.0f;
#pragma unroll
                for (int j = 0; j < HC; ++j) {
                    const float prod = cb[j][k] * ds_bf(hv[j]);
                    u = u + prod;
                }
                u = u + pk[k] * xv;
                const ushort o = f2bf_nq(u);
                orow[(long)k * n + i] = o;
                const float od = ds_bf(o);
                const float prod = pj[k] * od;
                v = v + prod;
            }
            const ushort b = ds_bf16(v);
            xr[i] = b;
            const float bv = ds_bf(b);
            ss = ss + bv * bv;
        }
        const float wv = ds_wave_sum(ss);
        if ((tid & 31u) == 0) tg[tid >> 5] = wv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (int q = 0; q < 8; ++q) total = total + tg[q];
        const float rstd = 1.0f / sqrt(total / (float)n + a->eps);
        device ushort* yr = y + m * a->y_ld;
        for (long i = (long)tid; i < n; i += 256) {
            const float v2 = ds_bf(xr[i]);
            const float g = a->wf32 ? wf[i] : ds_bf(wb[i]);
            const float o2 = v2 * rstd * (g + a->wadd) * a->mult;
            yr[i] = f2bf_nq(o2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (tid == 0) atomic_store_explicit(rowp + Q + 1, 1u, memory_order_relaxed);
        return;
    }
    const uint g2 = grp - rows;
    const long row = (long)(g2 / Q);
    const uint q = g2 % Q;
    device atomic_uint* rowp = scr + row * (Q + 2);
    const uint lane = tid & 31u, sg = tid >> 5;
    if (tid == 0) {
        while (atomic_load_explicit(rowp + Q + 1, memory_order_relaxed) == 0u) {}
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device atomic_uint* outa = (const device atomic_uint*)(out + row * a->op);
    float acc = 0.0f;
    const long c0 = (long)(sg * 32u + lane);
    for (long c = c0; c < width; c += 256) {
        const uint word = atomic_load_explicit(outa + (c >> 1), memory_order_relaxed);
        const ushort o = (ushort)((word >> ((c & 1u) * 16u)) & 0xffffu);
        const float v = ds_bf(o);
        const float wq = q < (uint)MIX ? fn[(long)q * a->fp + c] : v;
        acc = acc + v * wq;
    }
    const float s = ds_wave_sum(acc);
    if (lane == 0) tg[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t = tg[0];
        for (uint u = 1; u < 8; ++u) t = t + tg[u];
        atomic_store_explicit(rowp + q, as_type<uint>(t), memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (tid == 0) {
        const uint old = atomic_fetch_add_explicit(rowp + Q, 1u, memory_order_relaxed);
        *lastp = (old + 1u == (uint)Q) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!*lastp || tid != 0) return;
    ds_pcn_mix_qf_fin<HC, 2>(post_out, comb_out, scale, base, preout, rowp, a, row, width);
}
[[kernel]] void ds_pcn_mix_qf(device const ushort* xi [[buffer(0)]], device const ushort* h [[buffer(1)]],
                              device float* post [[buffer(2)]], device float* comb [[buffer(3)]],
                              device ushort* out [[buffer(4)]], device const float* pre [[buffer(5)]],
                              device ushort* x [[buffer(6)]], device const void* w [[buffer(7)]],
                              device ushort* y [[buffer(8)]], device const float* fn [[buffer(9)]],
                              device const float* scale [[buffer(10)]], device const float* base [[buffer(11)]],
                              device float* preout [[buffer(12)]], device atomic_uint* scr [[buffer(13)]],
                              device float* post_out [[buffer(14)]], device float* comb_out [[buffer(15)]],
                              constant DsPostMixA* a [[buffer(16)]],
                              uint grp [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg[8];
    threadgroup uint last;
    switch (a->hc) {
        case 2: ds_pcn_mix_qf_body<2>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,scr,a,grp,tid,tg,&last); break;
        case 3: ds_pcn_mix_qf_body<3>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,scr,a,grp,tid,tg,&last); break;
        default: ds_pcn_mix_qf_body<4>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,scr,a,grp,tid,tg,&last); break;
    }
}

/* Slice 161: the qf fold at 512 threads a threadgroup (16 warps) with two q's a threadgroup.
 * The 256-thread q TG scanned width = n*hc in 80 serial columns a thread with an atomic out
 * load and an fn load per column; the loop was latency-bound (fold 4.74 ms/step at M=4). 512
 * threads halve the chain to 40 columns and double the warps, a 4-column unroll issues four
 * loads together, and a q TG now carries QPT=2 q's so each out word is atomic-loaded once for
 * two of the 25 q's (x2 -> 13 TGs a row). The per-column add order is unchanged, but warp
 * partials are 16 per q (summed 0..15 in order) and the pcn TG's thread chains are 512 long,
 * so outputs are a few ulp from ds_pcn_mix_qf's, not bit-identical. Rollback
 * RADIANCE_MHC_FOLD_WIDE=0 keeps the 256-thread single-q kernel. */
/* Slice 175: SPLIT > 1 slices the per-row post+collapse, sum-of-squares and rmsnorm across
 * SPLIT TGs (grid rows*SPLIT): each TG owns a column range (lo,hi), writes out/x, reduces its
 * ss partial into the row's scratch, the last slice turns the partials into rstd and raises the
 * row flag, and every slice then runs y on its own range (plain x reads of its own writes).
 * The out/x bits are the base kernel's; rstd/y drift a few ulp from summing ss in S parts.
 * Rollback RADIANCE_FOLD_SPLITPCN=0 keeps the SPLIT=1 kernel ds_pcn_mix_qfw. */
template <int HC, int SPLIT>
static inline void ds_pcn_mix_qfw_body(device const ushort* xi, device const ushort* h,
                                      device float* post, device float* comb,
                                      device ushort* out, device const float* pre,
                                      device ushort* x, device const void* w, device ushort* y,
                                      device const float* fn, device const float* scale,
                                      device const float* base, device float* preout,
                                      device float* post_out, device float* comb_out,
                                      device atomic_uint* scr, constant DsPostMixA* a,
                                      uint grp, uint tid, threadgroup float* tg, threadgroup uint* lastp) {
    constexpr int MIX = HC * (HC + 2), NN = HC * HC, Q = MIX + 1, QPT = 2;
    constexpr uint NQ = (uint)((Q + QPT - 1) / QPT);
    constexpr int S = SPLIT;
    constexpr int STRIDE = Q + (SPLIT > 1 ? 5 + SPLIT : 2);
    const uint rows = (uint)a->rows;
    const long n = a->n;
    const long width = n * HC;
    if (SPLIT > 1 && grp < rows * (uint)SPLIT) {
        const long m = (long)(grp / (uint)S);
        const uint s = grp % (uint)S;
        device atomic_uint* rowp = scr + m * STRIDE;
        const long lo = (n * (long)s) / S, hi = (n * (long)(s + 1)) / S;
        const device float* wf = (const device float*)w;
        const device ushort* wb = (const device ushort*)w;
        float pj[HC], pk[HC], cb[HC][HC];
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            pj[k] = pre[m * a->pp + (long)k * a->pst];
            pk[k] = post[m * a->ptp + (long)k];
#pragma unroll
            for (int j = 0; j < HC; ++j) cb[j][k] = comb[m * a->cbp + (long)j * HC + k];
        }
        const device ushort* xir = xi + m * a->xp;
        const device ushort* hr = h + m * a->hp;
        device ushort* orow = out + m * a->op;
        device ushort* xr = x + (long)m * a->x_ld;
        float ss = 0.0f;
        for (long i = lo + (long)tid; i < hi; i += 512) {
            ushort hv[HC];
#pragma unroll
            for (int j = 0; j < HC; ++j) hv[j] = hr[(long)j * n + i];
            const float xv = ds_bf(xir[i]);
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                float u = 0.0f;
#pragma unroll
                for (int j = 0; j < HC; ++j) {
                    const float prod = cb[j][k] * ds_bf(hv[j]);
                    u = u + prod;
                }
                u = u + pk[k] * xv;
                const ushort o = f2bf_nq(u);
                orow[(long)k * n + i] = o;
                const float od = ds_bf(o);
                const float prod = pj[k] * od;
                v = v + prod;
            }
            const ushort b = ds_bf16(v);
            xr[i] = b;
            const float bv = ds_bf(b);
            ss = ss + bv * bv;
        }
        const float wv = ds_wave_sum(ss);
        if ((tid & 31u) == 0) tg[tid >> 5] = wv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (int q = 0; q < 16; ++q) total = total + tg[q];
        if (tid == 0)
            atomic_store_explicit(rowp + Q + 3 + s, as_type<uint>(total), memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (tid == 0) {
            const uint old = atomic_fetch_add_explicit(rowp + Q + 2, 1u, memory_order_relaxed);
            if (old + 1u == (uint)S) {
                float tot = 0.0f;
                for (int u = 0; u < S; ++u)
                    tot = tot + as_type<float>(atomic_load_explicit(rowp + Q + 3 + u,
                                                                    memory_order_relaxed));
                const float inv = 1.0f / sqrt(tot / (float)n + a->eps);
                atomic_store_explicit(rowp + Q + 3 + S, as_type<uint>(inv), memory_order_relaxed);
                atomic_store_explicit(rowp + Q + 1, 1u, memory_order_relaxed);
                tg[0] = inv;
                *lastp = 1;
                atomic_fetch_add_explicit(rowp + Q + 2, 1u, memory_order_relaxed);
            } else {
                *lastp = 0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (tid == 0 && *lastp)
            atomic_store_explicit(rowp + Q + 4 + S, 1u, memory_order_relaxed);
        if (!*lastp) {
            if (tid == 0) {
                while (atomic_load_explicit(rowp + Q + 4 + S, memory_order_relaxed) == 0u) {}
                tg[0] = as_type<float>(
                    atomic_load_explicit(rowp + Q + 3 + S, memory_order_relaxed));
                atomic_fetch_add_explicit(rowp + Q + 2, 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        }
        /* tid0 hands rstd to its warps through tg[0] and signals the slice done at the read, so
         * qf's fin may zero the scratch (rowp[Q+2] reaches 2*S) before the y pass runs. */
        const float rstd = tg[0];
        device ushort* yr = y + m * a->y_ld;
        for (long i = lo + (long)tid; i < hi; i += 512) {
            const float v2 = ds_bf(xr[i]);
            const float g = a->wf32 ? wf[i] : ds_bf(wb[i]);
            const float o2 = v2 * rstd * (g + a->wadd) * a->mult;
            yr[i] = f2bf_nq(o2);
        }
        return;
    }
    if (SPLIT > 1) grp -= rows * (uint)(SPLIT - 1);
    if (SPLIT == 1 && grp < rows) {
        const long m = (long)grp;
        device atomic_uint* rowp = scr + m * STRIDE;
        const device float* wf = (const device float*)w;
        const device ushort* wb = (const device ushort*)w;
        float pj[HC], pk[HC], cb[HC][HC];
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            pj[k] = pre[m * a->pp + (long)k * a->pst];
            pk[k] = post[m * a->ptp + (long)k];
#pragma unroll
            for (int j = 0; j < HC; ++j) cb[j][k] = comb[m * a->cbp + (long)j * HC + k];
        }
        const device ushort* xir = xi + m * a->xp;
        const device ushort* hr = h + m * a->hp;
        device ushort* orow = out + m * a->op;
        device ushort* xr = x + (long)m * a->x_ld;
        float ss = 0.0f;
        for (long i = (long)tid; i < n; i += 512) {
            ushort hv[HC];
#pragma unroll
            for (int j = 0; j < HC; ++j) hv[j] = hr[(long)j * n + i];
            const float xv = ds_bf(xir[i]);
            float v = 0.0f;
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                float u = 0.0f;
#pragma unroll
                for (int j = 0; j < HC; ++j) {
                    const float prod = cb[j][k] * ds_bf(hv[j]);
                    u = u + prod;
                }
                u = u + pk[k] * xv;
                const ushort o = f2bf_nq(u);
                orow[(long)k * n + i] = o;
                const float od = ds_bf(o);
                const float prod = pj[k] * od;
                v = v + prod;
            }
            const ushort b = ds_bf16(v);
            xr[i] = b;
            const float bv = ds_bf(b);
            ss = ss + bv * bv;
        }
        const float wv = ds_wave_sum(ss);
        if ((tid & 31u) == 0) tg[tid >> 5] = wv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = 0.0f;
        for (int q = 0; q < 16; ++q) total = total + tg[q];
        const float rstd = 1.0f / sqrt(total / (float)n + a->eps);
        device ushort* yr = y + m * a->y_ld;
        for (long i = (long)tid; i < n; i += 512) {
            const float v2 = ds_bf(xr[i]);
            const float g = a->wf32 ? wf[i] : ds_bf(wb[i]);
            const float o2 = v2 * rstd * (g + a->wadd) * a->mult;
            yr[i] = f2bf_nq(o2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (tid == 0) atomic_store_explicit(rowp + Q + 1, 1u, memory_order_relaxed);
        return;
    }
    const uint g2 = grp - rows;
    const long row = (long)(g2 / NQ);
    const uint q0 = (g2 % NQ) * (uint)QPT;
    device atomic_uint* rowp = scr + row * STRIDE;
    const uint lane = tid & 31u, sg = tid >> 5;
    if (tid == 0) {
        while (atomic_load_explicit(rowp + Q + 1, memory_order_relaxed) == 0u) {}
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device atomic_uint* outa = (const device atomic_uint*)(out + row * a->op);
    float acc[QPT];
#pragma unroll
    for (int i = 0; i < QPT; ++i) acc[i] = 0.0f;
    long c = (long)(sg * 32u + lane);
    for (; c + 1536 < width; c += 2048) {
        uint w[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
            w[u] = atomic_load_explicit(outa + ((c + u * 512) >> 1), memory_order_relaxed);
        float v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u)
            v[u] = ds_bf((ushort)((w[u] >> (((c + u * 512) & 1u) * 16u)) & 0xffffu));
#pragma unroll
        for (int i = 0; i < QPT; ++i) {
            const uint q = q0 + (uint)i;
            if (q < (uint)Q) {
                float fw[4];
                if (q < (uint)MIX) {
                    const device float* fq = fn + (long)q * a->fp;
#pragma unroll
                    for (int u = 0; u < 4; ++u) fw[u] = fq[c + u * 512];
#pragma unroll
                    for (int u = 0; u < 4; ++u) acc[i] = acc[i] + v[u] * fw[u];
                } else {
#pragma unroll
                    for (int u = 0; u < 4; ++u) acc[i] = acc[i] + v[u] * v[u];
                }
            }
        }
    }
    for (; c < width; c += 512) {
        const uint word = atomic_load_explicit(outa + (c >> 1), memory_order_relaxed);
        const ushort o = (ushort)((word >> ((c & 1u) * 16u)) & 0xffffu);
        const float v = ds_bf(o);
#pragma unroll
        for (int i = 0; i < QPT; ++i) {
            const uint q = q0 + (uint)i;
            if (q < (uint)Q) {
                const float wq = q < (uint)MIX ? fn[(long)q * a->fp + c] : v;
                acc[i] = acc[i] + v * wq;
            }
        }
    }
#pragma unroll
    for (int i = 0; i < QPT; ++i) {
        const float s = ds_wave_sum(acc[i]);
        if (lane == 0) tg[i * 16 + sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < QPT; ++i) {
            const uint q = q0 + (uint)i;
            if (q < (uint)Q) {
                float t = tg[i * 16];
                for (uint u = 1; u < 16; ++u) t = t + tg[i * 16 + u];
                atomic_store_explicit(rowp + q, as_type<uint>(t), memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (tid == 0) {
        const uint old = atomic_fetch_add_explicit(rowp + Q, 1u, memory_order_relaxed);
        *lastp = (old + 1u == NQ) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!*lastp || tid != 0) return;
    ds_pcn_mix_qf_fin<HC, (SPLIT > 1 ? 5 + SPLIT : 2), SPLIT>(post_out, comb_out, scale, base,
                                                               preout, rowp, a, row, width);
}
[[kernel]] void ds_pcn_mix_qfw(device const ushort* xi [[buffer(0)]], device const ushort* h [[buffer(1)]],
                               device float* post [[buffer(2)]], device float* comb [[buffer(3)]],
                               device ushort* out [[buffer(4)]], device const float* pre [[buffer(5)]],
                               device ushort* x [[buffer(6)]], device const void* w [[buffer(7)]],
                               device ushort* y [[buffer(8)]], device const float* fn [[buffer(9)]],
                               device const float* scale [[buffer(10)]], device const float* base [[buffer(11)]],
                               device float* preout [[buffer(12)]], device atomic_uint* scr [[buffer(13)]],
                               device float* post_out [[buffer(14)]], device float* comb_out [[buffer(15)]],
                               constant DsPostMixA* a [[buffer(16)]],
                               uint grp [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg[16 * 2];
    threadgroup uint last;
    switch (a->hc) {
        case 2: ds_pcn_mix_qfw_body<2, 1>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,scr,a,grp,tid,tg,&last); break;
        case 3: ds_pcn_mix_qfw_body<3, 1>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,scr,a,grp,tid,tg,&last); break;
        default: ds_pcn_mix_qfw_body<4, 1>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,scr,a,grp,tid,tg,&last); break;
    }
}
/* Slice 175: split-pcn fold, 4 slices a row (grid rows*4 + rows*NQ, scratch STRIDE Q+9). */
[[kernel]] void ds_pcn_mix_qfs4(device const ushort* xi [[buffer(0)]], device const ushort* h [[buffer(1)]],
                                device float* post [[buffer(2)]], device float* comb [[buffer(3)]],
                                device ushort* out [[buffer(4)]], device const float* pre [[buffer(5)]],
                                device ushort* x [[buffer(6)]], device const void* w [[buffer(7)]],
                                device ushort* y [[buffer(8)]], device const float* fn [[buffer(9)]],
                                device const float* scale [[buffer(10)]], device const float* base [[buffer(11)]],
                                device float* preout [[buffer(12)]], device atomic_uint* scr [[buffer(13)]],
                                device float* post_out [[buffer(14)]], device float* comb_out [[buffer(15)]],
                                constant DsPostMixA* a [[buffer(16)]],
                                uint grp [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tg[16 * 2];
    threadgroup uint last;
    switch (a->hc) {
        case 2: ds_pcn_mix_qfw_body<2, 4>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,scr,a,grp,tid,tg,&last); break;
        case 3: ds_pcn_mix_qfw_body<3, 4>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,scr,a,grp,tid,tg,&last); break;
        default: ds_pcn_mix_qfw_body<4, 4>(xi,h,post,comb,out,pre,x,w,y,fn,scale,base,preout,post_out,comb_out,scr,a,grp,tid,tg,&last); break;
    }
}


/* ===================================================== mhc_mix (256 threads a row, HC template) */
struct DsMixA {
    long hp, fp, sst, bst, prp, prs, pop, pos, cp, cs, rows;
    int width, hc, iters;
    float eps, heps;
};
/* The TensorFold hc.metal shape: every thread chains its own columns t, t+256, .. upward, each
 * simdgroup folds its partials, and the eight partials add in order on thread 0. HC is a template
 * so the acc/tot/cmat arrays are registers, not thread-local spills (the slice-74 generic form
 * spent 7.5 ms a call on 5120x4 at rows 1). */
template <int HC>
static inline void ds_mix_body(device const ushort* h, device const float* fn,
                               device const float* scale, device const float* base,
                               device float* pre, device float* post, device float* comb,
                               DsMixA a, long row, uint tid, uint lane, threadgroup float* part) {
    constexpr int MIX = HC * (HC + 2), NN = HC * HC, Q = MIX + 1;
    float acc[MIX + 1];
#pragma unroll
    for (int j = 0; j < Q; ++j) acc[j] = 0.0f;
    for (long i = (long)tid; i < (long)a.width; i += 256) {
        const float v = ds_bf(h[row * a.hp + i]);
#pragma unroll
        for (int j = 0; j < MIX; ++j) {
            const float w = fn[(long)j * a.fp + i];
            acc[j] = acc[j] + v * w;
        }
        acc[MIX] = acc[MIX] + v * v;
    }
    const uint sg = tid >> 5;
#pragma unroll
    for (int j = 0; j < Q; ++j) {
        const float s = ds_wave_sum(acc[j]);
        if (lane == 0) part[sg * Q + j] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    float tot[Q];
#pragma unroll
    for (int j = 0; j < Q; ++j) {
        float s = part[j];
        for (uint u = 1; u < 8; ++u) s = s + part[u * Q + j];
        tot[j] = s;
    }
    const float inv = 1.0f / sqrt(tot[MIX] / (float)a.width + a.eps);
    float cf[Q];
#pragma unroll
    for (int j = 0; j < Q; ++j) cf[j] = tot[j] * inv;
    const float s0 = scale[0], s1 = scale[a.sst], s2 = scale[2 * a.sst];
    for (int jl = 0; jl < HC; ++jl) {
        const float bpre = base[(long)jl * a.bst];
        const float zpre = -(cf[jl] * s0 + bpre);
        const float bpost = base[(long)(HC + jl) * a.bst];
        const float zz = cf[HC + jl] * s1 + bpost;
        pre[row * a.prp + (long)jl * a.prs] = 1.0f / (1.0f + precise::exp(zpre)) + a.heps;
        post[row * a.pop + (long)jl * a.pos] = 2.0f / (1.0f + precise::exp(-zz));
    }
    float cmat[NN];
#pragma unroll
    for (int e = 0; e < NN; ++e) {
        const float bc = base[(long)(2 * HC + e) * a.bst];
        cmat[e] = cf[2 * HC + e] * s2 + bc;
    }
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        float mxr = -INFINITY;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float v = cmat[r * HC + k];
            if (mxr < v) mxr = v;
        }
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            cmat[r * HC + k] = precise::exp(cmat[r * HC + k] - mxr);
            sum = sum + cmat[r * HC + k];
        }
#pragma unroll
        for (int k = 0; k < HC; ++k) cmat[r * HC + k] = cmat[r * HC + k] / sum + a.heps;
    }
    for (int it = 0; it < a.iters; ++it) {
        if (it) {
#pragma unroll
            for (int r = 0; r < HC; ++r) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < HC; ++k) s = s + cmat[r * HC + k];
                const float den = s + a.heps;
#pragma unroll
                for (int k = 0; k < HC; ++k) cmat[r * HC + k] = cmat[r * HC + k] / den;
            }
        }
#pragma unroll
        for (int col = 0; col < HC; ++col) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < HC; ++j) s = s + cmat[j * HC + col];
            const float den = s + a.heps;
#pragma unroll
            for (int j = 0; j < HC; ++j) cmat[j * HC + col] = cmat[j * HC + col] / den;
        }
    }
#pragma unroll
    for (int e = 0; e < NN; ++e) comb[row * a.cp + (long)e * a.cs] = cmat[e];
}
[[kernel]] void ds_mhc_mix(device const ushort* h [[buffer(0)]], device const float* fn [[buffer(1)]],
                           device const float* scale [[buffer(2)]], device const float* base [[buffer(3)]],
                           device float* pre [[buffer(4)]], device float* post [[buffer(5)]],
                           device float* comb [[buffer(6)]], constant DsMixA* a [[buffer(7)]],
                           uint rowg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    const long row = (long)rowg;
    if (row >= a->rows) return;
    const uint lane = tid & 31u;
    threadgroup float part[8 * 81];
    switch (a->hc) {
        case 2: ds_mix_body<2>(h, fn, scale, base, pre, post, comb, *a, row, tid, lane, part); break;
        case 3: ds_mix_body<3>(h, fn, scale, base, pre, post, comb, *a, row, tid, lane, part); break;
        case 4: ds_mix_body<4>(h, fn, scale, base, pre, post, comb, *a, row, tid, lane, part); break;
        case 5: ds_mix_body<5>(h, fn, scale, base, pre, post, comb, *a, row, tid, lane, part); break;
        case 6: ds_mix_body<6>(h, fn, scale, base, pre, post, comb, *a, row, tid, lane, part); break;
        case 7: ds_mix_body<7>(h, fn, scale, base, pre, post, comb, *a, row, tid, lane, part); break;
        default: ds_mix_body<8>(h, fn, scale, base, pre, post, comb, *a, row, tid, lane, part); break;
    }
}

/* Two rows a threadgroup, fn loaded once and reused by both rows; each row keeps the same lane
 * chain, wave sum and eight-partial order, so the outputs are bit-exact with ds_mhc_mix. */
template <int HC>
static inline void ds_mix_body2(device const ushort* h, device const float* fn,
                                device const float* scale, device const float* base,
                                device float* pre, device float* post, device float* comb,
                                DsMixA a, long row0, uint tid, uint lane, threadgroup float* part) {
    constexpr int MIX = HC * (HC + 2), NN = HC * HC, Q = MIX + 1;
    float acc0[MIX + 1], acc1[MIX + 1];
    long row1 = row0 + 1;
    const bool v1 = row1 < a.rows;
#pragma unroll
    for (int j = 0; j < Q; ++j) { acc0[j] = 0.0f; acc1[j] = 0.0f; }
    for (long i = (long)tid; i < (long)a.width; i += 256) {
        const float x0 = ds_bf(h[row0 * a.hp + i]);
        const float x1 = v1 ? ds_bf(h[row1 * a.hp + i]) : 0.0f;
#pragma unroll
        for (int j = 0; j < MIX; ++j) {
            const float w = fn[(long)j * a.fp + i];
            acc0[j] = acc0[j] + x0 * w;
            if (v1) acc1[j] = acc1[j] + x1 * w;
        }
        acc0[MIX] = acc0[MIX] + x0 * x0;
        if (v1) acc1[MIX] = acc1[MIX] + x1 * x1;
    }
    const uint sg = tid >> 5;
#pragma unroll
    for (int j = 0; j < Q; ++j) {
        const float s0 = ds_wave_sum(acc0[j]);
        if (lane == 0) part[(0 * 8 + sg) * Q + j] = s0;
        if (v1) {
            const float s1 = ds_wave_sum(acc1[j]);
            if (lane == 0) part[(1 * 8 + sg) * Q + j] = s1;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    float tot0[Q], tot1[Q];
#pragma unroll
    for (int j = 0; j < Q; ++j) {
        float s = part[(0 * 8 + 0) * Q + j];
        float t = part[(1 * 8 + 0) * Q + j];
        for (uint u = 1; u < 8; ++u) {
            s = s + part[(0 * 8 + u) * Q + j];
            t = t + part[(1 * 8 + u) * Q + j];
        }
        tot0[j] = s; tot1[j] = t;
    }
    for (int rr = 0; rr < 2; ++rr) {
        if (rr == 1 && !v1) break;
        const long row = row0 + rr;
        float tot[Q];
#pragma unroll
        for (int j = 0; j < Q; ++j) tot[j] = rr == 0 ? tot0[j] : tot1[j];
        const float inv = 1.0f / sqrt(tot[MIX] / (float)a.width + a.eps);
        float cf[Q];
#pragma unroll
        for (int j = 0; j < Q; ++j) cf[j] = tot[j] * inv;
        const float sc0 = scale[0], sc1 = scale[a.sst], sc2 = scale[2 * a.sst];
        for (int jl = 0; jl < HC; ++jl) {
            const float bpre = base[(long)jl * a.bst];
            const float zpre = -(cf[jl] * sc0 + bpre);
            const float bpost = base[(long)(HC + jl) * a.bst];
            const float zz = cf[HC + jl] * sc1 + bpost;
            pre[row * a.prp + (long)jl * a.prs] = 1.0f / (1.0f + precise::exp(zpre)) + a.heps;
            post[row * a.pop + (long)jl * a.pos] = 2.0f / (1.0f + precise::exp(-zz));
        }
        float cmat[NN];
#pragma unroll
        for (int e = 0; e < NN; ++e) {
            const float bc = base[(long)(2 * HC + e) * a.bst];
            cmat[e] = cf[2 * HC + e] * sc2 + bc;
        }
#pragma unroll
        for (int r = 0; r < HC; ++r) {
            float mxr = -INFINITY;
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                const float v = cmat[r * HC + k];
                if (mxr < v) mxr = v;
            }
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < HC; ++k) {
                cmat[r * HC + k] = precise::exp(cmat[r * HC + k] - mxr);
                sum = sum + cmat[r * HC + k];
            }
#pragma unroll
            for (int k = 0; k < HC; ++k) cmat[r * HC + k] = cmat[r * HC + k] / sum + a.heps;
        }
        for (int it = 0; it < a.iters; ++it) {
            if (it) {
#pragma unroll
                for (int r = 0; r < HC; ++r) {
                    float sm = 0.0f;
#pragma unroll
                    for (int k = 0; k < HC; ++k) sm = sm + cmat[r * HC + k];
                    const float den = sm + a.heps;
#pragma unroll
                    for (int k = 0; k < HC; ++k) cmat[r * HC + k] = cmat[r * HC + k] / den;
                }
            }
#pragma unroll
            for (int col = 0; col < HC; ++col) {
                float sm = 0.0f;
#pragma unroll
                for (int j = 0; j < HC; ++j) sm = sm + cmat[j * HC + col];
                const float den = sm + a.heps;
#pragma unroll
                for (int j = 0; j < HC; ++j) cmat[j * HC + col] = cmat[j * HC + col] / den;
            }
        }
#pragma unroll
        for (int e = 0; e < NN; ++e) comb[row * a.cp + (long)e * a.cs] = cmat[e];
    }
}
[[kernel]] void ds_mhc_mix_r2(device const ushort* h [[buffer(0)]], device const float* fn [[buffer(1)]],
                              device const float* scale [[buffer(2)]], device const float* base [[buffer(3)]],
                              device float* pre [[buffer(4)]], device float* post [[buffer(5)]],
                              device float* comb [[buffer(6)]], constant DsMixA* a [[buffer(7)]],
                              uint rowg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const long row0 = (long)rowg * 2;
    if (row0 >= a->rows) return;
    const uint lane = tid & 31u;
    threadgroup float part[2 * 8 * 81];
    switch (a->hc) {
        case 2: ds_mix_body2<2>(h, fn, scale, base, pre, post, comb, *a, row0, tid, lane, part); break;
        case 3: ds_mix_body2<3>(h, fn, scale, base, pre, post, comb, *a, row0, tid, lane, part); break;
        case 4: ds_mix_body2<4>(h, fn, scale, base, pre, post, comb, *a, row0, tid, lane, part); break;
        case 5: ds_mix_body2<5>(h, fn, scale, base, pre, post, comb, *a, row0, tid, lane, part); break;
        case 6: ds_mix_body2<6>(h, fn, scale, base, pre, post, comb, *a, row0, tid, lane, part); break;
        case 7: ds_mix_body2<7>(h, fn, scale, base, pre, post, comb, *a, row0, tid, lane, part); break;
        case 8: ds_mix_body2<8>(h, fn, scale, base, pre, post, comb, *a, row0, tid, lane, part); break;
        default: ds_mix_body2<8>(h, fn, scale, base, pre, post, comb, *a, row0, tid, lane, part); break;
    }
}

/* Eight warp chunks per row in separate threadgroups (rows x 8 small groups fill the GPU), then a
 * one-threadgroup finish per row sums the eight partials in the original order. */
template <int HC>
static inline void ds_mix_part_body(device const ushort* h, device const float* fn,
                                    device float* scratch, DsMixA a, long row, uint sg, uint lane) {
    constexpr int MIX = HC * (HC + 2);
    constexpr int Q = MIX + 1;
    float acc[Q];
#pragma unroll
    for (int j = 0; j < Q; ++j) acc[j] = 0.0f;
    const uint tid = sg * 32u + lane;
    for (long i = (long)tid; i < (long)a.width; i += 256) {
        const float v = ds_bf(h[row * a.hp + i]);
#pragma unroll
        for (int j = 0; j < MIX; ++j) {
            const float w = fn[(long)j * a.fp + i];
            acc[j] = acc[j] + v * w;
        }
        acc[MIX] = acc[MIX] + v * v;
    }
    device float* part = scratch + row * 8 * Q + (long)sg * Q;
#pragma unroll
    for (int j = 0; j < Q; ++j) {
        const float s = ds_wave_sum(acc[j]);
        if (lane == 0) part[j] = s;
    }
}
/* Decode rows: one 32-lane threadgroup per (mix j, sg, row) so the grid has rows*8*(MIX+1) warps
 * instead of rows*8; same lane chains and wave sum, so parts and bits match ds_mhc_mix_part. */
template <int HC>
static inline void ds_mix_part_q_body(device const ushort* h, device const float* fn,
                                      device float* scratch, DsMixA a, long row, uint sg, uint q, uint lane) {
    constexpr int MIX = HC * (HC + 2);
    constexpr int Q = MIX + 1;
    float acc = 0.0f;
    const uint tid = sg * 32u + lane;
    for (long i = (long)tid; i < (long)a.width; i += 256) {
        const float v = ds_bf(h[row * a.hp + i]);
        const float w = q < (uint)MIX ? fn[(long)q * a.fp + i] : v;
        acc = acc + v * w;
    }
    const float s = ds_wave_sum(acc);
    if (lane == 0) scratch[row * 8 * Q + (long)sg * Q + (long)q] = s;
}
[[kernel]] void ds_mhc_mix_part_q(device const ushort* h [[buffer(0)]], device const float* fn [[buffer(1)]],
                                  device float* scratch [[buffer(2)]], constant DsMixA* a [[buffer(3)]],
                                  uint grp [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid & 31u;
    switch (a->hc) {
        case 2: { constexpr int Q = 2 * 4 + 1; const uint q = grp % Q; const uint g1 = grp / Q;
            ds_mix_part_q_body<2>(h, fn, scratch, *a, (long)(g1 >> 3), g1 & 7u, q, lane); break; }
        case 3: { constexpr int Q = 3 * 5 + 1; const uint q = grp % Q; const uint g1 = grp / Q;
            ds_mix_part_q_body<3>(h, fn, scratch, *a, (long)(g1 >> 3), g1 & 7u, q, lane); break; }
        case 4: { constexpr int Q = 4 * 6 + 1; const uint q = grp % Q; const uint g1 = grp / Q;
            ds_mix_part_q_body<4>(h, fn, scratch, *a, (long)(g1 >> 3), g1 & 7u, q, lane); break; }
        case 5: { constexpr int Q = 5 * 7 + 1; const uint q = grp % Q; const uint g1 = grp / Q;
            ds_mix_part_q_body<5>(h, fn, scratch, *a, (long)(g1 >> 3), g1 & 7u, q, lane); break; }
        case 6: { constexpr int Q = 6 * 8 + 1; const uint q = grp % Q; const uint g1 = grp / Q;
            ds_mix_part_q_body<6>(h, fn, scratch, *a, (long)(g1 >> 3), g1 & 7u, q, lane); break; }
        case 7: { constexpr int Q = 7 * 9 + 1; const uint q = grp % Q; const uint g1 = grp / Q;
            ds_mix_part_q_body<7>(h, fn, scratch, *a, (long)(g1 >> 3), g1 & 7u, q, lane); break; }
        default: { constexpr int Q = 8 * 10 + 1; const uint q = grp % Q; const uint g1 = grp / Q;
            ds_mix_part_q_body<8>(h, fn, scratch, *a, (long)(g1 >> 3), g1 & 7u, q, lane); break; }
    }
}
[[kernel]] void ds_mhc_mix_part(device const ushort* h [[buffer(0)]], device const float* fn [[buffer(1)]],
                                device float* scratch [[buffer(2)]], constant DsMixA* a [[buffer(3)]],
                                uint rowg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    const long row = (long)(rowg >> 3);
    const uint sg = rowg & 7u;
    if (row >= a->rows) return;
    switch (a->hc) {
        case 2: ds_mix_part_body<2>(h, fn, scratch, *a, row, sg, tid); break;
        case 3: ds_mix_part_body<3>(h, fn, scratch, *a, row, sg, tid); break;
        case 4: ds_mix_part_body<4>(h, fn, scratch, *a, row, sg, tid); break;
        case 5: ds_mix_part_body<5>(h, fn, scratch, *a, row, sg, tid); break;
        case 6: ds_mix_part_body<6>(h, fn, scratch, *a, row, sg, tid); break;
        case 7: ds_mix_part_body<7>(h, fn, scratch, *a, row, sg, tid); break;
        default: ds_mix_part_body<8>(h, fn, scratch, *a, row, sg, tid); break;
    }
}
template <int HC>
static inline void ds_mix_fin_body(device const float* scratch, device const float* scale,
                                   device const float* base, device float* pre, device float* post,
                                   device float* comb, DsMixA a, long row, uint tid,
                                   threadgroup float* tb) {
    constexpr int MIX = HC * (HC + 2), NN = HC * HC, Q = MIX + 1;
    const device float* part = scratch + row * 8 * Q;
    if (tid < (uint)Q) {
        float s = part[tid];
        for (uint u = 1; u < 8; ++u) s = s + part[u * Q + tid];
        tb[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid != 0) return;
    const float inv = 1.0f / sqrt(tb[MIX] / (float)a.width + a.eps);
    float cf[Q];
#pragma unroll
    for (int j = 0; j < Q; ++j) cf[j] = tb[j] * inv;
    const float s0 = scale[0], s1 = scale[a.sst], s2 = scale[2 * a.sst];
    for (int jl = 0; jl < HC; ++jl) {
        const float bpre = base[(long)jl * a.bst];
        const float zpre = -(cf[jl] * s0 + bpre);
        const float bpost = base[(long)(HC + jl) * a.bst];
        const float zz = cf[HC + jl] * s1 + bpost;
        pre[row * a.prp + (long)jl * a.prs] = 1.0f / (1.0f + precise::exp(zpre)) + a.heps;
        post[row * a.pop + (long)jl * a.pos] = 2.0f / (1.0f + precise::exp(-zz));
    }
    float cmat[NN];
#pragma unroll
    for (int e = 0; e < NN; ++e) {
        const float bc = base[(long)(2 * HC + e) * a.bst];
        cmat[e] = cf[2 * HC + e] * s2 + bc;
    }
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        float mxr = -INFINITY;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float v = cmat[r * HC + k];
            if (mxr < v) mxr = v;
        }
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            cmat[r * HC + k] = precise::exp(cmat[r * HC + k] - mxr);
            sum = sum + cmat[r * HC + k];
        }
#pragma unroll
        for (int k = 0; k < HC; ++k) cmat[r * HC + k] = cmat[r * HC + k] / sum + a.heps;
    }
    for (int it = 0; it < a.iters; ++it) {
        if (it) {
#pragma unroll
            for (int r = 0; r < HC; ++r) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < HC; ++k) s = s + cmat[r * HC + k];
                const float den = s + a.heps;
#pragma unroll
                for (int k = 0; k < HC; ++k) cmat[r * HC + k] = cmat[r * HC + k] / den;
            }
        }
#pragma unroll
        for (int col = 0; col < HC; ++col) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < HC; ++j) s = s + cmat[j * HC + col];
            const float den = s + a.heps;
#pragma unroll
            for (int j = 0; j < HC; ++j) cmat[j * HC + col] = cmat[j * HC + col] / den;
        }
    }
#pragma unroll
    for (int e = 0; e < NN; ++e) comb[row * a.cp + (long)e * a.cs] = cmat[e];
}
[[kernel]] void ds_mhc_mix_fin(device const float* scratch [[buffer(0)]], device const float* scale [[buffer(1)]],
                               device const float* base [[buffer(2)]], device float* pre [[buffer(3)]],
                               device float* post [[buffer(4)]], device float* comb [[buffer(5)]],
                               constant DsMixA* a [[buffer(6)]], uint rowg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const long row = (long)rowg;
    if (row >= a->rows) return;
    threadgroup float tb[81];
    switch (a->hc) {
        case 2: ds_mix_fin_body<2>(scratch, scale, base, pre, post, comb, *a, row, tid, tb); break;
        case 3: ds_mix_fin_body<3>(scratch, scale, base, pre, post, comb, *a, row, tid, tb); break;
        case 4: ds_mix_fin_body<4>(scratch, scale, base, pre, post, comb, *a, row, tid, tb); break;
        case 5: ds_mix_fin_body<5>(scratch, scale, base, pre, post, comb, *a, row, tid, tb); break;
        case 6: ds_mix_fin_body<6>(scratch, scale, base, pre, post, comb, *a, row, tid, tb); break;
        case 7: ds_mix_fin_body<7>(scratch, scale, base, pre, post, comb, *a, row, tid, tb); break;
        default: ds_mix_fin_body<8>(scratch, scale, base, pre, post, comb, *a, row, tid, tb); break;
    }
}

/* Slice 138: the decode band's mhc_mix in one launch. The 8*Q part_q warps of a row write their
 * partials (atomic stores to the scratch slots, so they bypass the core caches) and signal a
 * device-scope counter; the warp that takes it to 8*Q-1 loads the 8 per-q partials with atomic
 * loads, sums them sg 0..7 in fin's order and runs fin's arithmetic. hc <= 4 keeps
 * Q = hc*(hc+2)+1 <= 32, the warp's width; the last warp resets its row's counter. */
template <int HC>
static inline void ds_mix_qf_body(device const ushort* h, device const float* fn,
                                  device atomic_uint* scratch, device atomic_uint* cnt,
                                  device const float* scale, device const float* base,
                                  device float* pre, device float* post, device float* comb,
                                  constant DsMixA* a, long row, uint sg, uint q, uint lane,
                                  threadgroup uint* last, threadgroup float* tb) {
    constexpr int MIX = HC * (HC + 2), NN = HC * HC, Q = MIX + 1;
    float acc = 0.0f;
    const uint tid = sg * 32u + lane;
    for (long i = (long)tid; i < (long)a->width; i += 256) {
        const float v = ds_bf(h[row * a->hp + i]);
        const float w = q < (uint)MIX ? fn[(long)q * a->fp + i] : v;
        acc = acc + v * w;
    }
    const float s = ds_wave_sum(acc);
    if (lane == 0) {
        atomic_store_explicit(scratch + row * 8 * Q + (long)sg * Q + (long)q,
                              as_type<uint>(s), memory_order_relaxed);
        const uint old = atomic_fetch_add_explicit(cnt + row, 1u, memory_order_relaxed);
        *last = (old + 1u == 8u * (uint)Q) ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!*last) return;
    if (lane == 0) atomic_fetch_sub_explicit(cnt + row, 8u * (uint)Q, memory_order_relaxed);
    const device atomic_uint* part = scratch + row * 8 * Q;
    if (lane < (uint)Q) {
        float t = as_type<float>(atomic_load_explicit(part + lane, memory_order_relaxed));
        for (uint u = 1; u < 8; ++u)
            t = t + as_type<float>(atomic_load_explicit(part + u * Q + lane, memory_order_relaxed));
        tb[lane] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane != 0) return;
    const float inv = 1.0f / sqrt(tb[MIX] / (float)a->width + a->eps);
    float cf[Q];
#pragma unroll
    for (int j = 0; j < Q; ++j) cf[j] = tb[j] * inv;
    const float s0 = scale[0], s1 = scale[a->sst], s2 = scale[2 * a->sst];
    for (int jl = 0; jl < HC; ++jl) {
        const float bpre = base[(long)jl * a->bst];
        const float zpre = -(cf[jl] * s0 + bpre);
        const float bpost = base[(long)(HC + jl) * a->bst];
        const float zz = cf[HC + jl] * s1 + bpost;
        pre[row * a->prp + (long)jl * a->prs] = 1.0f / (1.0f + precise::exp(zpre)) + a->heps;
        post[row * a->pop + (long)jl * a->pos] = 2.0f / (1.0f + precise::exp(-zz));
    }
    float cmat[NN];
#pragma unroll
    for (int e = 0; e < NN; ++e) {
        const float bc = base[(long)(2 * HC + e) * a->bst];
        cmat[e] = cf[2 * HC + e] * s2 + bc;
    }
#pragma unroll
    for (int r = 0; r < HC; ++r) {
        float mxr = -INFINITY;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            const float v = cmat[r * HC + k];
            if (mxr < v) mxr = v;
        }
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            cmat[r * HC + k] = precise::exp(cmat[r * HC + k] - mxr);
            sum = sum + cmat[r * HC + k];
        }
#pragma unroll
        for (int k = 0; k < HC; ++k) cmat[r * HC + k] = cmat[r * HC + k] / sum + a->heps;
    }
    for (int it = 0; it < a->iters; ++it) {
        if (it) {
#pragma unroll
            for (int r = 0; r < HC; ++r) {
                float s = 0.0f;
#pragma unroll
                for (int k = 0; k < HC; ++k) s = s + cmat[r * HC + k];
                const float den = s + a->heps;
#pragma unroll
                for (int k = 0; k < HC; ++k) cmat[r * HC + k] = cmat[r * HC + k] / den;
            }
        }
#pragma unroll
        for (int col = 0; col < HC; ++col) {
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < HC; ++j) s = s + cmat[j * HC + col];
            const float den = s + a->heps;
#pragma unroll
            for (int j = 0; j < HC; ++j) cmat[j * HC + col] = cmat[j * HC + col] / den;
        }
    }
#pragma unroll
    for (int e = 0; e < NN; ++e) comb[row * a->cp + (long)e * a->cs] = cmat[e];
}
[[kernel]] void ds_mhc_mix_qf(device const ushort* h [[buffer(0)]], device const float* fn [[buffer(1)]],
                              device const float* scale [[buffer(2)]], device const float* base [[buffer(3)]],
                              device float* pre [[buffer(4)]], device float* post [[buffer(5)]],
                              device float* comb [[buffer(6)]], device atomic_uint* scratch [[buffer(7)]],
                              device atomic_uint* cnt [[buffer(8)]], constant DsMixA* a [[buffer(9)]],
                              uint grp [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid & 31u;
    threadgroup uint last;
    threadgroup float tb[81];
    switch (a->hc) {
        case 2: { constexpr int Q = 2 * 4 + 1; const uint q = grp % Q; const uint g1 = grp / Q;
            ds_mix_qf_body<2>(h, fn, scratch, cnt, scale, base, pre, post, comb, a,
                              (long)(g1 >> 3), g1 & 7u, q, lane, &last, tb); break; }
        case 3: { constexpr int Q = 3 * 5 + 1; const uint q = grp % Q; const uint g1 = grp / Q;
            ds_mix_qf_body<3>(h, fn, scratch, cnt, scale, base, pre, post, comb, a,
                              (long)(g1 >> 3), g1 & 7u, q, lane, &last, tb); break; }
        default: { constexpr int Q = 4 * 6 + 1; const uint q = grp % Q; const uint g1 = grp / Q;
            ds_mix_qf_body<4>(h, fn, scratch, cnt, scale, base, pre, post, comb, a,
                              (long)(g1 >> 3), g1 & 7u, q, lane, &last, tb); break; }
    }
}

/* ===================================================== internal rmsnorm row (f32_to_bf16 no quieting) */
struct DsNormA {
    long x_ld, y_ld, n, M;
    int wf32;
    float eps, wadd, mult;
};
[[kernel]] void ds_rmsnorm_row(device const ushort* x [[buffer(0)]], device const void* w [[buffer(1)]],
                               device ushort* y [[buffer(2)]], constant DsNormA* a [[buffer(3)]],
                               uint rowg [[threadgroup_position_in_grid]],
                               uint tid [[thread_position_in_threadgroup]]) {
    const long m = (long)rowg;
    if (m >= a->M) return;
    const long n = a->n;
    float ss = 0.0f;
    for (long i = (long)tid; i < n; i += 256) {
        const float v = ds_bf(x[m * a->x_ld + i]);
        ss = ss + v * v;
    }
    threadgroup float wsum[8];
    const float wv = ds_wave_sum(ss);
    if ((tid & 31u) == 0) wsum[tid >> 5] = wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int q = 0; q < 8; ++q) total = total + wsum[q];
    const float rstd = 1.0f / sqrt(total / (float)n + a->eps);
    const device float* wf = (const device float*)w;
    const device ushort* wb = (const device ushort*)w;
    for (long i = (long)tid; i < n; i += 256) {
        const float v = ds_bf(x[m * a->x_ld + i]);
        const float g = a->wf32 ? wf[i] : ds_bf(wb[i]);
        const float o = v * rstd * (g + a->wadd) * a->mult;
        y[m * a->y_ld + i] = f2bf_nq(o);
    }
}

/* ===================================================== internal quant roundtrip row */
struct DsQuantA {
    long xp, rows, n, block;
    int fmt, sc;
};
[[kernel]] void ds_quant_row(device ushort* x [[buffer(0)]], constant DsQuantA* a [[buffer(1)]],
                             uint rowg [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]]) {
    const long r = (long)rowg;
    if (r >= a->rows) return;
    const long n = a->n, block = a->block;
    const bool group = (block == 1 || block == 2 || block == 4 || block == 8 || block == 16 || block == 32);
    if (group) {
        for (long base = 0; base < n; base += 256) {
            const long col = base + (long)tid;
            const bool in = col < n;
            const float v = in ? ds_bf(x[r * a->xp + col]) : 0.0f;
            float af = fabs(v);
            af = (af == af) ? af : 0.0f;
            float amax = ds_xor_maxf((u32)block, af);
            if (in) x[r * a->xp + col] = ds_bf16(ds_roundtrip(v, ds_block_scale(amax, a->fmt, a->sc), a->fmt));
        }
    } else {
        for (long b = (long)tid; b < n / block; b += 256) {
            device ushort* p = x + r * a->xp + b * block;
            float amax = 0.0f;
            for (long i = 0; i < block; ++i) {
                const float af = fabs(ds_bf(p[i]));
                if (amax < af) amax = af;
            }
            const float scv = ds_block_scale(amax, a->fmt, a->sc);
            for (long i = 0; i < block; ++i) p[i] = ds_bf16(ds_roundtrip(ds_bf(p[i]), scv, a->fmt));
        }
    }
}

/* ===================================================== internal mhc_post row -> out */
struct DsPostA {
    long xp, hp, ptp, cbp, op, rows;
    int n, hc;
};
[[kernel]] void ds_mhc_post(device const ushort* xi [[buffer(0)]], device const ushort* h [[buffer(1)]],
                            device const float* post [[buffer(2)]], device const float* comb [[buffer(3)]],
                            device ushort* out [[buffer(4)]], constant DsPostA* a [[buffer(5)]],
                            uint2 gid [[thread_position_in_grid]]) {
    const long col = (long)gid.x;
    const long m = (long)gid.y;
    const long total = (long)a->hc * a->n;
    if (col >= total || m >= a->rows) return;
    const long k = col / a->n;
    const long i = col - k * a->n;
    float u = 0.0f;
    for (int j = 0; j < a->hc; ++j) {
        const float cb = comb[m * a->cbp + (long)j * a->hc + k];
        const float hval = ds_bf(h[m * a->hp + (long)j * a->n + i]);
        const float prod = cb * hval;
        u = u + prod;
    }
    const float pk = post[m * a->ptp + k];
    const float xv = ds_bf(xi[m * a->xp + i]);
    u = u + pk * xv;
    out[m * a->op + k * a->n + i] = f2bf_nq(u);
}

/* ===================================================== internal mhc_post -> collapse -> rmsnorm */
struct DsPostNormA {
    long xp, hp, ptp, cbp, op, pp, pst, x_ld, y_ld, rows;
    int n, hc, wf32;
    float eps, wadd, mult;
};
/* One threadgroup a row: a thread forms every output stream k for its columns (the post order),
 * stores it, collapses the stored values (pre * out over k), stores x and folds the stored bf16
 * into the sum of squares in the norm's own partition order; the second pass reads x back. */
template <int HC>
static inline void ds_post_collapse_norm_body(device const ushort* xi, device const ushort* h,
                                              device const float* post, device const float* comb,
                                              device ushort* out, device const float* pre,
                                              device ushort* x, device const void* w, device ushort* y,
                                              constant DsPostNormA* a, long m, uint tid,
                                              threadgroup float* wsum) {
    const long n = a->n;
    const device float* wf = (const device float*)w;
    const device ushort* wb = (const device ushort*)w;
    float pj[HC], pk[HC], cb[HC][HC];
#pragma unroll
    for (int k = 0; k < HC; ++k) {
        pj[k] = pre[m * a->pp + (long)k * a->pst];
        pk[k] = post[m * a->ptp + (long)k];
#pragma unroll
        for (int j = 0; j < HC; ++j) cb[j][k] = comb[m * a->cbp + (long)j * HC + k];
    }
    const device ushort* xir = xi + m * a->xp;
    const device ushort* hr = h + m * a->hp;
    device ushort* orow = out + m * a->op;
    device ushort* xr = x + (long)m * a->x_ld;
    float ss = 0.0f;
    for (long i = (long)tid; i < n; i += 256) {
        ushort hv[HC];
#pragma unroll
        for (int j = 0; j < HC; ++j) hv[j] = hr[(long)j * n + i];
        const float xv = ds_bf(xir[i]);
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < HC; ++k) {
            float u = 0.0f;
#pragma unroll
            for (int j = 0; j < HC; ++j) {
                const float prod = cb[j][k] * ds_bf(hv[j]);
                u = u + prod;
            }
            u = u + pk[k] * xv;
            const ushort o = f2bf_nq(u);
            orow[(long)k * n + i] = o;
            const float od = ds_bf(o);
            const float prod = pj[k] * od;
            v = v + prod;
        }
        const ushort b = ds_bf16(v);
        xr[i] = b;
        const float bv = ds_bf(b);
        ss = ss + bv * bv;
    }
    const float wv = ds_wave_sum(ss);
    if ((tid & 31u) == 0) wsum[tid >> 5] = wv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (int q = 0; q < 8; ++q) total = total + wsum[q];
    const float rstd = 1.0f / sqrt(total / (float)n + a->eps);
    device ushort* yr = y + (long)m * a->y_ld;
    for (long i = (long)tid; i < n; i += 256) {
        const float v2 = ds_bf(xr[i]);
        const float g = a->wf32 ? wf[i] : ds_bf(wb[i]);
        const float o2 = v2 * rstd * (g + a->wadd) * a->mult;
        yr[i] = f2bf_nq(o2);
    }
}
[[kernel]] void ds_mhc_post_collapse_norm(device const ushort* xi [[buffer(0)]],
                                          device const ushort* h [[buffer(1)]],
                                          device const float* post [[buffer(2)]],
                                          device const float* comb [[buffer(3)]],
                                          device ushort* out [[buffer(4)]],
                                          device const float* pre [[buffer(5)]],
                                          device ushort* x [[buffer(6)]],
                                          device const void* w [[buffer(7)]],
                                          device ushort* y [[buffer(8)]],
                                          constant DsPostNormA* a [[buffer(9)]],
                                          uint rowg [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    const long m = (long)rowg;
    if (m >= a->rows) return;
    threadgroup float wsum[8];
    switch (a->hc) {
        case 2: ds_post_collapse_norm_body<2>(xi, h, post, comb, out, pre, x, w, y, a, m, tid, wsum); break;
        case 3: ds_post_collapse_norm_body<3>(xi, h, post, comb, out, pre, x, w, y, a, m, tid, wsum); break;
        case 4: ds_post_collapse_norm_body<4>(xi, h, post, comb, out, pre, x, w, y, a, m, tid, wsum); break;
        case 5: ds_post_collapse_norm_body<5>(xi, h, post, comb, out, pre, x, w, y, a, m, tid, wsum); break;
        case 6: ds_post_collapse_norm_body<6>(xi, h, post, comb, out, pre, x, w, y, a, m, tid, wsum); break;
        case 7: ds_post_collapse_norm_body<7>(xi, h, post, comb, out, pre, x, w, y, a, m, tid, wsum); break;
        default: ds_post_collapse_norm_body<8>(xi, h, post, comb, out, pre, x, w, y, a, m, tid, wsum); break;
    }
}

/* ===================================================== dspark_walk_step (one block a sequence) */
static inline u64 walk_key(float score, int gid) {
    u32 b = as_type<u32>(score);
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0ull;
    if ((b << 1) == 0u) b = 0u;
    const u32 ord = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((u64)ord << 32) | (u64)(~(u32)gid);
}
static inline int walk_token(u64 k) { return k ? (int)(~(u32)(k & 0xffffffffull)) : 0; }
static inline float walk_ld(const device uchar* p, int dt, int idx) {
    return dt == 1 ? ((const device float*)p)[idx] : ds_bf(((const device ushort*)p)[idx]);
}
struct DsWalkA {
    long lpitch, astride, ppitch, kpitch, tpitch;
    int S, step, steps, R, V, N, voff, succ_voff, world, has_mm;
    int mm_r_dt, mm_t_dt;
};
[[kernel]] void ds_walk_step(device const float* logits [[buffer(0)]], device const int* anchor [[buffer(1)]],
                             device const uchar* prev [[buffer(2)]], device const ushort* pred [[buffer(3)]],
                             device const ushort* succ [[buffer(4)]], device uchar* keys [[buffer(5)]],
                             device int* tokens [[buffer(6)]], device const uchar* mmr [[buffer(7)]],
                             device const uchar* mmt [[buffer(8)]], constant DsWalkA* a [[buffer(9)]],
                             uint srow [[threadgroup_position_in_grid]],
                             uint tid [[thread_position_in_threadgroup]]) {
    const int s = (int)srow;
    if (s >= a->S) return;
    int p;
    if (a->step == 0) {
        p = anchor[(long)s * a->astride];
    } else {
        const device u64* pv = (const device u64*)prev;
        u64 k = 0ull;
        for (int w = 0; w < a->world; ++w) {
            const u64 v = pv[(long)s * a->ppitch + 2 * w];
            if (k < v) k = v;
        }
        p = walk_token(k);
        if (tid == 0) tokens[(long)s * a->tpitch + a->step - 1] = p;
    }
    if (a->step == a->steps) return;
    float mr0 = 0, mr1 = 0, mr2 = 0, mr3 = 0, mt0 = 0, mt1 = 0, mt2 = 0, mt3 = 0;
    if (a->has_mm) {
        mr0 = walk_ld(mmr, a->mm_r_dt, 0); mr1 = walk_ld(mmr, a->mm_r_dt, 1);
        mr2 = walk_ld(mmr, a->mm_r_dt, 2); mr3 = walk_ld(mmr, a->mm_r_dt, 3);
        mt0 = walk_ld(mmt, a->mm_t_dt, 0); mt1 = walk_ld(mmt, a->mm_t_dt, 1);
        mt2 = walk_ld(mmt, a->mm_t_dt, 2); mt3 = walk_ld(mmt, a->mm_t_dt, 3);
    }
    u64 best = 0ull;
    const device u64* kplane = (const device u64*)keys;
    for (int j = (int)tid; j < a->N; j += 128) {
        float acc = 0.0f;
        const device ushort* wrow = succ + (long)(a->succ_voff + (long)j) * a->R;
        const device ushort* urow = (p >= 0 && p < a->V) ? (pred + (long)p * a->R) : nullptr;
        for (int r = 0; r < a->R; ++r) {
            const float wv = ds_bf(wrow[r]);
            const float uv = urow ? ds_bf(urow[r]) : 0.0f;
            acc = fma(uv, wv, acc);
        }
        float v = logits[(long)((long)s * a->steps + a->step) * a->lpitch + j] + acc;
        if (a->has_mm) {
            const float d0 = ds_maxf(0.0f, mr0 - v);
            const float d1 = ds_maxf(0.0f, v - mr1);
            const float d2 = ds_maxf(0.0f, mr2 - v);
            const float d3 = ds_maxf(0.0f, v - mr3);
            const float p2 = (mt2 * d2) * d2;
            const float p3 = (mt3 * d3) * d3;
            v = v + (mt0 * d0);
            v = v + (mt1 * d1);
            v = v + p2;
            v = v + p3;
        }
        const u64 k = walk_key(v, a->voff + j);
        if (best < k) best = k;
    }
    threadgroup u64 sb[128];
    sb[tid] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint st = 64; st > 0; st >>= 1) {
        if (tid < st) {
            if (sb[tid] < sb[tid + st]) sb[tid] = sb[tid + st];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0 && sb[0] != 0ull) {
        device u64* kp = (device u64*)keys;
        const u64 old = kp[(long)s * a->kpitch];
        if (old < sb[0]) kp[(long)s * a->kpitch] = sb[0];
    }
    (void)kplane;
}


/* ---- slice 75 elem (token_map / stream_gate / quant_roundtrip / entry_store / router /
 * embed_lookup_planes / vit_rope2d / pack3x3 / span_rows) on Metal. Scalar forms follow the
 * HIP rows' f32 order and rounding; bf16 only at stores. */
static inline float ds_f16(u32 h) {
    const u32 s = (h & 0x8000u) << 16;
    const u32 e = (h >> 10) & 0x1fu;
    u32 m = h & 0x3ffu, u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3ffu;
            u = s | ((u32)(113 - sh) << 23) | (m << 13);
        }
    } else if (e == 0x1fu) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e - 15u + 127u) << 23) | (m << 13);
    }
    return as_type<float>(u);
}
static inline float ds_ld_any(u32 dt, const device uchar* p, long i) {
    switch (dt) {
        case 1u: return as_type<float>(((const device u32*)p)[i]);
        case 2u: return ds_f16(((const device ushort*)p)[i]);
        case 3u: return ds_bf(((const device ushort*)p)[i]);
        case 4u: return ds_e4m3(p[i]);
        case 8u: return (float)((const device char*)p)[i];
        case 9u: return (float)p[i];
        case 21u: return ds_e8m0(p[i]);
        default: return 0.0f;
    }
}
static inline void ds_st_dt(u32 dt, device uchar* p, long i, float v) {
    switch (dt) {
        case 1u: ((device u32*)p)[i] = as_type<u32>(v); break;
        case 3u: ((device ushort*)p)[i] = ds_bf16(v); break;
        default: break;
    }
}
static inline u64 ds_rank_key75(float rank, int e) {
    u32 u = as_type<u32>(rank);
    if (u == 0x80000000u) u = 0;
    const u32 m = u & 0x7fffffffu;
    const bool valid = !(m > 0x7f800000u || u == 0xff800000u);
    const u32 k = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return valid ? ((((u64)k) << 32) | (u32)~(u32)e) : 0ull;
}

struct DsTokA { long is, ts, ys, M, nv; };
[[kernel]] void ds_token_map(device const int* ids [[buffer(0)]], device const int* tab [[buffer(1)]],
                             device int* y [[buffer(2)]], constant DsTokA* a [[buffer(3)]],
                             uint gid [[thread_position_in_grid]]) {
    const long m = (long)gid;
    if (m >= a->M) return;
    const long id = ids[m * a->is];
    y[m * a->ys] = (id < 0 || id >= a->nv) ? -1 : tab[id * a->ts];
}

struct DsGateA { long hp, kp, vp, wst, op, mp; int n, hc, rows, has_mask; float eps, ge; };
[[kernel]] void ds_stream_gate_add(device const ushort* h [[buffer(0)]], device const ushort* k [[buffer(1)]],
                                   device const ushort* v [[buffer(2)]], device const float* w [[buffer(3)]],
                                   device ushort* out [[buffer(4)]], device const int* mask [[buffer(5)]],
                                   constant DsGateA* a [[buffer(6)]],
                                   uint grp [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sg;
    const int s = (int)(grp % (uint)a->hc), r = (int)(grp / (uint)a->hc);
    if (r >= a->rows) return;
    const int n = a->n;
    const long base = (long)s * n;
    const long ro = (long)r * a->op + base;
    if (a->has_mask && mask[(long)r * a->mp] != 0) {
        const long rh = (long)r * a->hp + base;
        for (int i = (int)tid; i < n; i += 256) out[ro + i] = h[rh + i];
        return;
    }
    const long rh = (long)r * a->hp + base, rk = (long)r * a->kp + base, rv = (long)r * a->vp;
    const device float* ws = w + (long)s * a->n * a->wst;
    if (tid == 0) {
        float sh = 0.0f, sk = 0.0f, dot = 0.0f;
        int i = 0;
        for (; i + 7 < n; i += 8) {
            const float h0 = ds_bf(h[rh + i + 0]), h1 = ds_bf(h[rh + i + 1]);
            const float h2 = ds_bf(h[rh + i + 2]), h3 = ds_bf(h[rh + i + 3]);
            const float h4 = ds_bf(h[rh + i + 4]), h5 = ds_bf(h[rh + i + 5]);
            const float h6 = ds_bf(h[rh + i + 6]), h7 = ds_bf(h[rh + i + 7]);
            const float k0 = ds_bf(k[rk + i + 0]), k1 = ds_bf(k[rk + i + 1]);
            const float k2 = ds_bf(k[rk + i + 2]), k3 = ds_bf(k[rk + i + 3]);
            const float k4 = ds_bf(k[rk + i + 4]), k5 = ds_bf(k[rk + i + 5]);
            const float k6 = ds_bf(k[rk + i + 6]), k7 = ds_bf(k[rk + i + 7]);
            const float w0 = ws[(long)(i + 0) * a->wst], w1 = ws[(long)(i + 1) * a->wst];
            const float w2 = ws[(long)(i + 2) * a->wst], w3 = ws[(long)(i + 3) * a->wst];
            const float w4 = ws[(long)(i + 4) * a->wst], w5 = ws[(long)(i + 5) * a->wst];
            const float w6 = ws[(long)(i + 6) * a->wst], w7 = ws[(long)(i + 7) * a->wst];
            sh += h0 * h0; sk += k0 * k0; dot += h0 * w0 * k0;
            sh += h1 * h1; sk += k1 * k1; dot += h1 * w1 * k1;
            sh += h2 * h2; sk += k2 * k2; dot += h2 * w2 * k2;
            sh += h3 * h3; sk += k3 * k3; dot += h3 * w3 * k3;
            sh += h4 * h4; sk += k4 * k4; dot += h4 * w4 * k4;
            sh += h5 * h5; sk += k5 * k5; dot += h5 * w5 * k5;
            sh += h6 * h6; sk += k6 * k6; dot += h6 * w6 * k6;
            sh += h7 * h7; sk += k7 * k7; dot += h7 * w7 * k7;
        }
        for (; i < n; ++i) {
            const float hv = ds_bf(h[rh + i]), kv = ds_bf(k[rk + i]);
            sh += hv * hv;
            sk += kv * kv;
            dot += hv * ws[(long)i * a->wst] * kv;
        }
        const float rstd = (1.0f / sqrt(sh / (float)n + a->eps)) * (1.0f / sqrt(sk / (float)n + a->eps));
        float c = dot * rstd * (1.0f / sqrt((float)n));
        const float mag = sqrt(ds_maxf(fabs(c), a->ge));
        const float t = copysign(mag, c);
        sg = 1.0f / (1.0f + precise::exp(-t));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = sg;
    for (int i = (int)tid; i < n; i += 256)
        out[ro + i] = ds_bf16(ds_bf(h[rh + i]) + gate * ds_bf(v[rv + i]));
}

struct DsQrtA { long xp, rows; int n, block, fmt, sc; };
[[kernel]] void ds_quant_roundtrip(device ushort* x [[buffer(0)]], constant DsQrtA* a [[buffer(1)]],
                                   uint gid [[thread_position_in_grid]]) {
    const int nb = a->n / a->block;
    const long row = (long)(gid / (uint)nb);
    const int blk = (int)(gid % (uint)nb);
    if (row >= a->rows) return;
    device ushort* r = x + row * a->xp;
    const int c0 = blk * a->block;
    float amax = 0.0f;
    for (int i = 0; i < a->block; ++i) {
        const float v = ds_bf(r[c0 + i]);
        amax = ds_maxf(amax, fabs(v));
    }
    const float sc = ds_block_scale(amax, a->fmt, a->sc);
    for (int i = 0; i < a->block; ++i) {
        const float v = ds_bf(r[c0 + i]);
        r[c0 + i] = ds_bf16(ds_roundtrip(v, sc, a->fmt));
    }
}

struct DsEntA { long xp, pgs, blocks, W; int n, f, ne, block_size; };
[[kernel]] void ds_entry_store_bf16(device const ushort* x [[buffer(0)]], device const int* page [[buffer(1)]],
                                    device ushort* cache [[buffer(2)]], constant DsEntA* a [[buffer(3)]],
                                    uint gid [[thread_position_in_grid]]) {
    const long w = (long)gid / a->n, i = (long)gid % a->n;
    if (w >= a->W) return;
    const long pg = page[w * a->pgs];
    if (pg < 0 || pg >= a->blocks) return;
    cache[pg * a->n + i] = ds_bf16(ds_bf(x[w * a->xp + i]));
}
static inline u32 ds_kvf_to_e4m3(float f) {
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
static inline int ds_kvf_codes(thread const float* x, int nb, float sc, thread uchar* codes) {
    int exact = 1;
    for (int i = 0; i < nb; ++i) {
        const u32 c = ds_kvf_to_e4m3(x[i] / sc);
        codes[i] = (uchar)c;
        if (as_type<u32>(ds_e4m3(c) * sc) != as_type<u32>(x[i])) exact = 0;
    }
    return exact;
}
static inline uchar ds_kvf_pack_block(int f, thread const float* x, thread uchar* codes) {
    const int nb = f == 1 ? 16 : 32;
    float am = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const float a = x[i] < 0.0f ? -x[i] : x[i];
        if (a > am) am = a;
    }
    if (!(am > 0.0f)) {
        for (int i = 0; i < nb; ++i) codes[i] = (uchar)((as_type<u32>(x[i]) >> 24) & 0x80u);
        return 0;
    }
    if (f == 1) {
        for (int c = 0; c < 7; ++c) {
            const float cand = c == 0 ? 6.0f : c == 1 ? 4.0f : c == 2 ? 3.0f : c == 3 ? 2.0f
                             : c == 4 ? 1.5f : c == 5 ? 1.0f : 0.5f;
            const float sc = am / cand;
            const u32 sb = ds_kvf_to_e4m3(sc);
            if (sb == 0 || as_type<u32>(ds_e4m3(sb)) != as_type<u32>(sc)) continue;
            if (ds_kvf_codes(x, nb, sc, codes)) return (uchar)sb;
        }
        const float sc = (am > 6.0f * 0.001953125f ? am : 6.0f * 0.001953125f) / 6.0f;
        const u32 sb = ds_kvf_to_e4m3(sc);
        (void)ds_kvf_codes(x, nb, ds_e4m3(sb), codes);
        return (uchar)sb;
    }
    int e = (int)((as_type<u32>(am) >> 23) & 0xffu) - 127 - 8;
    if (e < -126) e = -126;
    if (am > 448.0f * as_type<float>((u32)(e + 127) << 23)) ++e;
    (void)ds_kvf_codes(x, nb, as_type<float>((u32)(e + 127) << 23), codes);
    return (uchar)(e + 127);
}
[[kernel]] void ds_entry_store_fp8(device const ushort* x [[buffer(0)]], device const int* page [[buffer(1)]],
                                   device uchar* cache [[buffer(2)]], constant DsEntA* a [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]]) {
    const int nb = a->f == 1 ? 16 : 32, nblk = a->n / nb;
    const int blk = (int)(gid % (uint)nblk);
    const long w = (long)(gid / (uint)nblk);
    if (w >= a->W) return;
    const long pg = page[w * a->pgs];
    if (pg < 0 || pg >= a->blocks) return;
    float v[32];
    const device ushort* xr = x + w * a->xp + (long)blk * nb;
    for (int i = 0; i < nb; ++i) v[i] = ds_bf(xr[i]);
    uchar c[32];
    device uchar* e = cache + pg * a->ne;
    e[a->n + blk] = ds_kvf_pack_block(a->f, v, c);
    for (int i = 0; i < nb; ++i) e[(long)blk * nb + i] = c[i];
    if (blk == nblk - 1)
        for (long i = a->n + nblk; i < a->ne; ++i) e[i] = 0;
}

struct DsRtrA { long lp, bp, bpv, mp, ip, wp, m; int ne, k, score, norm, has_vl, has_mask; float factor; };
[[kernel]] void ds_router_scored(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                                 device const float* bias_vl [[buffer(2)]], device const int* mask [[buffer(3)]],
                                 device int* ids [[buffer(4)]], device float* weights [[buffer(5)]],
                                 constant DsRtrA* a [[buffer(6)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint lane [[thread_position_in_threadgroup]]) {
    const long r = (long)row;
    if (r >= a->m) return;
    const int ne = a->ne, k = a->k;
    const bool swap = a->has_vl && a->has_mask && mask[r * a->mp] != 0;
    const device float* bsel = swap ? bias_vl : bias;
    const long bst = swap ? a->bpv : a->bp;
    threadgroup float p[512];
    threadgroup float rawv[512];
    threadgroup float mx_s, den_s;
    threadgroup u64 lane_best[32], best_s;
    threadgroup int chosen_e[32];
    threadgroup float chosen_w[32];
    for (int e = (int)lane; e < ne; e += 32) {
        const float x = logits[r * a->lp + e];
        rawv[e] = x;
        if (a->score == 2) {
            p[e] = x;
        } else if (a->score == 0 || a->score == 3) {
            p[e] = precise::divide(1.0f, 1.0f + precise::exp(-x));
        } else {
            const float sx = precise::exp(x);
            const float lp = precise::log(1.0f + sx);
            p[e] = sqrt(x > 20.0f ? x : lp);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (a->score == 2) {
        float mx = -1e38f;
        for (int e = (int)lane; e < ne; e += 32) mx = ds_maxf(mx, p[e]);
        for (ushort st = 16; st > 0; st >>= 1) mx = ds_maxf(mx, simd_shuffle_xor(mx, st));
        if (lane == 0) mx_s = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float mxa = mx_s;
        for (int e = (int)lane; e < ne; e += 32) p[e] = precise::exp(p[e] - mxa);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            float den = 0.0f;
            for (int e = 0; e < ne; ++e) den += p[e];
            den_s = den;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float den = den_s;
        for (int e = (int)lane; e < ne; e += 32) p[e] = p[e] / den;
    }
    u64 below = ~0ull;
    for (int j = 0; j < k; ++j) {
        u64 best = 0;
        for (int e = (int)lane; e < ne; e += 32) {
            const float base = a->score == 3 ? rawv[e] : p[e];
            const u64 key = ds_rank_key75(base + bsel[(long)e * bst], e);
            const u64 c = key < below ? key : 0ull;
            if (c > best) best = c;
        }
        lane_best[lane] = best;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            u64 b = 0;
            for (int l = 0; l < 32; ++l) if (lane_best[l] > b) b = lane_best[l];
            best_s = b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const u64 b = best_s;
        const int e = b ? (int)(~(u32)(b & 0xffffffffull)) : 0;
        if (lane == 0) {
            chosen_e[j] = e;
            chosen_w[j] = p[e];
        }
        below = b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0) {
        float total = 0.0f;
        for (int j = 0; j < k; ++j) total += chosen_w[j];
        const float mult = a->norm ? a->factor / (total + 1e-20f) : a->factor;
        for (int j = 0; j < k; ++j) {
            ids[r * a->ip + j] = chosen_e[j];
            weights[r * a->wp + j] = chosen_w[j] * mult;
        }
    }
}

struct DsSwiA { long gp, yp; int n; float limit; };
[[kernel]] void ds_swiglu_clamped(device const ushort* gu [[buffer(0)]], device ushort* y [[buffer(1)]],
                                  constant DsSwiA* a [[buffer(2)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]]) {
    const long r = (long)row;
    for (long i = (long)tid; i < a->n; i += 256) {
        const float raw = ds_bf(gu[r * a->gp + i]);
        const float g = raw < a->limit ? raw : a->limit;
        const float u = ds_clamp(ds_bf(gu[r * a->gp + a->n + i]), -a->limit, a->limit);
        const float o = (g / (1.0f + precise::exp(-g))) * u;
        y[r * a->yp + i] = ds_bf16(o);
    }
}

struct DsVitA { long xp, ca, cb; int D, H, dt; float theta; };
[[kernel]] void ds41_vit_rope2d(device uchar* x [[buffer(0)]], device const int* crd [[buffer(1)]],
                                constant DsVitA* a [[buffer(2)]], uint p [[threadgroup_position_in_grid]],
                                uint tid [[thread_position_in_threadgroup]]) {
    const int D = a->D, H = a->H, rot = D / 2, quad = D / 4;
    const int row = crd[0 * a->ca + (long)p * a->cb];
    const int col = crd[1 * a->ca + (long)p * a->cb];
    const u32 dt = (u32)a->dt;
    for (int h = 0; h < 2 * H; ++h) {
        for (int i = (int)tid; i < rot; i += 64) {
            const int axis = i / quad, j = i % quad;
            const float pos = (float)(axis ? col : row);
            const float inv = 1.0f / precise::pow(a->theta, (float)(2 * j) / (float)rot);
            const float ang = pos * inv;
            const float c = precise::cos(ang), s = precise::sin(ang);
            const long u = (long)p * a->xp + (long)(h * D + i), v = u + rot;
            const float va = ds_ld_any(dt, x, u), vb = ds_ld_any(dt, x, v);
            ds_st_dt(dt, x, u, va * c - vb * s);
            ds_st_dt(dt, x, v, vb * c + va * s);
        }
    }
}

struct DsPackA { long xp, ca, cb, yp, M, N, rows; int K, dt; };
[[kernel]] void ds41_pack3x3(device const uchar* x [[buffer(0)]], device const int* crd [[buffer(1)]],
                             device uchar* y [[buffer(2)]], constant DsPackA* a [[buffer(3)]],
                             uint r [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    long p = 0, rr = 0, h = 0, w = 0, seg = 0;
    int oy = 0, ox = 0;
    while (p < a->M) {
        const long hh = crd[2 * a->ca + p * a->cb], ww = crd[3 * a->ca + p * a->cb];
        if (hh <= 0 || ww <= 0) break;
        const long oh = (hh + a->K - 1) / a->K, ow = (ww + a->K - 1) / a->K;
        if ((long)r < rr + oh * ow) {
            seg = p; h = hh; w = ww;
            oy = (int)(((long)r - rr) / ow);
            ox = (int)(((long)r - rr) % ow);
            break;
        }
        rr += oh * ow;
        p += hh * ww;
    }
    const long nb = (long)a->K * a->K * a->N;
    for (long j = (long)tid; j < nb; j += 256) {
        const long cell = j % ((long)a->K * a->K), jj = j / ((long)a->K * a->K);
        const long yy = (long)oy * a->K + cell / a->K, xx = (long)ox * a->K + cell % a->K;
        float v = 0.0f;
        if (yy < h && xx < w) v = ds_ld_any((u32)a->dt, x, (seg + yy * w + xx) * a->xp + jj);
        ds_st_dt((u32)a->dt, y, (long)r * a->yp + j, v);
    }
}

struct DsSpanA { long n, pitch; };
[[kernel]] void ds41_span_rows(device const ushort* s [[buffer(0)]], device const ushort* nl [[buffer(1)]],
                               device const ushort* e [[buffer(2)]], device ushort* y [[buffer(3)]],
                               constant DsSpanA* a [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
    const long i = (long)gid;
    if (i >= a->n) return;
    y[i] = s[i];
    y[2 * a->pitch + i] = nl[i];
    y[3 * a->pitch + i] = e[i];
}

struct DsEmbA { long ts, rb, sp, ss, xp, V, voff, M; u32 cdt, sdt, tdt; int E, G, has_tab; float mult; };
[[kernel]] void ds_embed_lookup_planes(device const int* tok [[buffer(0)]], device const uchar* codes [[buffer(1)]],
                                       device const uchar* scale [[buffer(2)]], device const uchar* table [[buffer(3)]],
                                       device ushort* x [[buffer(4)]], constant DsEmbA* a [[buffer(5)]],
                                       uint gid [[thread_position_in_grid]]) {
    const int i = (int)(gid % (uint)a->E);
    const long m = (long)(gid / (uint)a->E);
    if (i >= a->E || m >= a->M) return;
    const long id = (long)tok[m * a->ts] - a->voff;
    float val = 0.0f;
    if (id >= 0 && id < a->V) {
        const device uchar* row = codes + id * a->rb;
        int code;
        if (a->cdt == 8u) code = (int)((const device char*)row)[i];
        else if (a->cdt == 9u) code = (int)row[i];
        else {
            const int u = (int)((row[i >> 1] >> ((i & 1) * 4)) & 15);
            code = a->cdt == 16u ? (u ^ 8) - 8 : u;
        }
        const float v = a->has_tab ? ds_ld_any(a->tdt, table, code) : (float)code;
        val = v * ds_ld_any(a->sdt, scale, id * a->sp + (long)(i / a->G) * a->ss) * a->mult;
    }
    x[m * a->xp + i] = ds_bf16(val);
}

/* ========================= slice 155: the vision tower's four missing rows =====================
 * gemm_nt_bias (the tower's stem/qkv/out/mergers), embed_attn (whole noncausal segments),
 * act_mul (silu) and add. Each follows libref's rounding steps: every intermediate result is a
 * bf16 round trip, as the unfused chain of tensors the op replaces would hold. */

/* ---- gemm_nt_bias: C = res + act(bf16(A @ W^T + bias)), four columns a warp, MT rows a tile --- */
struct DsGemmBiasA {
    long x_ld, w_ld, y_ld, r_ld, M, N, K;
    long xoff, woff, yoff, boff, roff;
    int act;
    int has_res;
};

/* MSL has no erf: Abramowitz & Stegun 7.1.26, |error| < 1.5e-7, far inside bf16. */
static inline float ds41_erf(float x) {
    const float s = x < 0.0f ? -1.0f : 1.0f;
    const float a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                             - 0.284496736f) * t + 0.254829592f) * t * precise::exp(-a * a);
    return s * y;
}

/* MSL's tanh NaNs past |x| ~ 44 (its exp(2x) overflows); clamping at 20 is exact for f32. */
static inline float ds41_tanh(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return -1.0f;
    const float e = precise::exp(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

static inline float ds41_gemm_act(int act, float x) {
    if (act == 1) return 0.5f * x * (1.0f + ds41_erf(x * 0.70710678118654752f));
    if (act == 2) {
        const float k0 = 0.7978845608028654f, k1 = 0.044715f;
        return 0.5f * x * (1.0f + ds41_tanh(k0 * (x + k1 * x * x * x)));
    }
    if (act == 3) return x < 0.0f ? 0.2f * x : x;
    if (act == 4) {
        const float sp = x > 20.0f ? x : precise::log(1.0f + precise::exp(x));
        return x * ds41_tanh(sp);
    }
    if (act == 5) return 1.0f / (1.0f + precise::exp(-x));
    if (act == 6) return x < 0.0f ? 0.01f * x : x;
    return x;
}

template <int MT>
static inline void ds41_gemm_bias_body(device const uchar* xb, device const uchar* wb,
                                       device uchar* yb, device const uchar* bb,
                                       device const uchar* rb, constant DsGemmBiasA* a,
                                       uint2 grp, uint tid) {
    const device ushort* x = (const device ushort*)(xb + a->xoff);
    const device ushort* w = (const device ushort*)(wb + a->woff);
    device ushort* y = (device ushort*)(yb + a->yoff);
    const device ushort* bias = (const device ushort*)(bb + a->boff);
    const device ushort* res = (const device ushort*)(rb + a->roff);
    const long n0 = (long)grp.x * 16 + (long)(tid >> 5) * 4;
    if (n0 >= a->N) return;
    const long m0 = (long)grp.y * MT;
    const long cnt = a->M - m0 < MT ? a->M - m0 : MT;
    if (cnt <= 0) return;
    const uint lane = tid & 31u;
    const long K = a->K, x_ld = a->x_ld, w_ld = a->w_ld;
    const bool ok1 = n0 + 1 < a->N, ok2 = n0 + 2 < a->N, ok3 = n0 + 3 < a->N;
    const device ushort* w0p = w + (n0 + 0) * w_ld;
    const device ushort* w1p = w + (ok1 ? n0 + 1 : n0) * w_ld;
    const device ushort* w2p = w + (ok2 ? n0 + 2 : n0) * w_ld;
    const device ushort* w3p = w + (ok3 ? n0 + 3 : n0) * w_ld;
    float acc[4 * MT];
#pragma unroll
    for (int t = 0; t < 4 * MT; ++t) acc[t] = 0.0f;
    for (long k = (long)lane; k < K; k += 32) {
        float xv[MT];
#pragma unroll
        for (int j = 0; j < MT; ++j)
            xv[j] = (long)j < cnt ? ds_bf(x[(m0 + j) * x_ld + k]) : 0.0f;
        const float wv0 = ds_bf(w0p[k]);
        const float wv1 = ok1 ? ds_bf(w1p[k]) : 0.0f;
        const float wv2 = ok2 ? ds_bf(w2p[k]) : 0.0f;
        const float wv3 = ok3 ? ds_bf(w3p[k]) : 0.0f;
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
            const float bv = ds_bf(bias[n0 + c]);
#pragma unroll
            for (int j = 0; j < MT; ++j) {
                if ((long)j < cnt) {
                    const float s = ds_wave_sum(acc[c * MT + j]);
                    if (lane == 0) {
                        float v = ds_round_bf16(s + bv);
                        if (a->act) v = ds_round_bf16(ds41_gemm_act(a->act, v));
                        const long idx = (m0 + j) * a->y_ld + (n0 + c);
                        if (a->has_res) v = ds_round_bf16(ds_bf(res[(m0 + j) * a->r_ld + (n0 + c)]) + v);
                        y[idx] = ds_bf16(v);
                    }
                }
            }
        }
    }
}

[[kernel]] void ds41_gemm_nt_bias_bf16(device const uchar* x [[buffer(0)]],
                                       device const uchar* w [[buffer(1)]],
                                       device uchar* y [[buffer(2)]],
                                       device const uchar* bias [[buffer(3)]],
                                       device const uchar* res [[buffer(4)]],
                                       constant DsGemmBiasA* a [[buffer(5)]],
                                       uint2 grp [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    ds41_gemm_bias_body<8>(x, w, y, bias, res, a, grp, tid);
}

/* ---- act_mul (silu): y = bf16(bf16(silu(a)) * b), row pitches honoured ------------------------ */
struct DsActMulA { long ap, bp, yp, M, n; };
[[kernel]] void ds41_act_mul_bf16(device const ushort* g [[buffer(0)]],
                                  device const ushort* u [[buffer(1)]],
                                  device ushort* y [[buffer(2)]],
                                  constant DsActMulA* a [[buffer(3)]],
                                  uint2 grp [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const long r = (long)grp.y, i = (long)grp.x * 256 + (long)tid;
    if (r >= a->M || i >= a->n) return;
    const float v = ds_bf(g[r * a->ap + i]);
    const float s = ds_round_bf16(v * (1.0f / (1.0f + precise::exp(-v))));
    y[r * a->yp + i] = ds_bf16(s * ds_bf(u[r * a->bp + i]));
}

/* ---- add: y = a + b (b one row broadcasts); with div, rd(rd(a + b) / div) -------------------- */
struct DsAddA { long ap, bp, yp, b_last, M, n; float div; int bcast; };
[[kernel]] void ds41_add_bf16(device const ushort* x [[buffer(0)]],
                              device const ushort* b [[buffer(1)]],
                              device ushort* y [[buffer(2)]],
                              constant DsAddA* a [[buffer(3)]],
                              uint2 grp [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const long r = (long)grp.y, i = (long)grp.x * 256 + (long)tid;
    if (r >= a->M || i >= a->n) return;
    const float u = ds_bf(x[r * a->ap + i]);
    const float v = ds_bf(b[(a->bcast ? 0 : r * a->bp) + i * a->b_last]);
    float s = u + v;
    if (a->div != 1.0f) s = ds_round_bf16(s) / a->div;
    y[r * a->yp + i] = ds_bf16(s);
}

/* ---- embed_attn: whole noncausal segments, head_dim 64, bf16, one warp a query --------------
 * Eight warps of a threadgroup take eight consecutive queries of one head and share the staged
 * K/V tiles when they lie in one segment; a tile that straddles a boundary reads straight from
 * the device. Two passes: the first finds the softmax maximum and sum (online, f32), the second
 * rounds each probability to bf16 and accumulates V in ascending key order, as libref does. */
struct DsEmbedAttnA {
    long qp, kp, vp, op, M, qu;
    int H, G, S;
    float scale;
};
[[kernel]] void ds41_embed_attn_bf16(device const ushort* q [[buffer(0)]],
                                     device const ushort* k [[buffer(1)]],
                                     device const ushort* v [[buffer(2)]],
                                     device const int* cu [[buffer(3)]],
                                     device ushort* out [[buffer(4)]],
                                     constant DsEmbedAttnA* a [[buffer(5)]],
                                     uint2 grp [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ushort sk[32 * 64];
    threadgroup ushort sv[32 * 64];
    threadgroup long t_beg[8], t_end[8];
    threadgroup long sh_beg, sh_end;
    threadgroup int sh_flag;
    const uint w = tid >> 5, lane = tid & 31u;
    const long qi = (long)grp.x * 8 + (long)w;
    const int h = (int)grp.y, H = a->H, G = a->G;
    const int kh = h / G;
    const bool active = qi < a->M && h < H;
    long begin = 0, end = 0;
    if (active) {
        const int s = ds_seq_of_row(cu, a->qu, a->S, qi);
        begin = (long)cu[(long)s * a->qu];
        end = (long)cu[(long)(s + 1) * a->qu];
        if (begin < 0) begin = 0;
        if (end > a->M) end = a->M;
        if (end < begin) end = begin;
    }
    t_beg[w] = begin;
    t_end[w] = end;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        long b0 = 0, e0 = 0;
        bool have = false, same = true;
        for (int i = 0; i < 8; ++i) {
            if ((long)grp.x * 8 + i >= a->M) continue;
            if (!have) { b0 = t_beg[i]; e0 = t_end[i]; have = true; }
            else if (t_beg[i] != b0 || t_end[i] != e0) { same = false; break; }
        }
        sh_beg = b0;
        sh_end = e0;
        sh_flag = (have && same) ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const bool shared = sh_flag != 0;
    const long qrow = qi * a->qp + (long)h * 64;
    const float q0 = active ? ds_bf(q[qrow + (long)lane]) : 0.0f;
    const float q1 = active ? ds_bf(q[qrow + (long)lane + 32]) : 0.0f;
    const long kho = (long)kh * 64;
    float mx = -INFINITY, sum = 0.0f;
    if (shared) {
        for (long j0 = sh_beg; j0 < sh_end; j0 += 32) {
            const int nk = (int)((sh_end - j0 < 32) ? (sh_end - j0) : 32);
            for (int idx = (int)tid; idx < nk * 64; idx += 256) {
                const int kk = idx >> 6, dd = idx & 63;
                sk[idx] = k[(j0 + kk) * a->kp + kho + dd];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (int kk = 0; kk < nk; ++kk) {
                    float dot = q0 * ds_bf(sk[kk * 64 + (int)lane]) +
                                q1 * ds_bf(sk[kk * 64 + (int)lane + 32]);
                    dot = ds_wave_sum(dot);
                    const float sc = ds_round_bf16(ds_round_bf16(dot) * a->scale);
                    if (mx == -INFINITY) { mx = sc; sum = 1.0f; }
                    else if (sc > mx) { sum = sum * precise::exp(mx - sc) + 1.0f; mx = sc; }
                    else sum += precise::exp(sc - mx);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (active) {
        for (long j = begin; j < end; ++j) {
            const device ushort* kr = k + j * a->kp + kho;
            float dot = q0 * ds_bf(kr[(int)lane]) + q1 * ds_bf(kr[(int)lane + 32]);
            dot = ds_wave_sum(dot);
            const float sc = ds_round_bf16(ds_round_bf16(dot) * a->scale);
            if (mx == -INFINITY) { mx = sc; sum = 1.0f; }
            else if (sc > mx) { sum = sum * precise::exp(mx - sc) + 1.0f; mx = sc; }
            else sum += precise::exp(sc - mx);
        }
    }
    float acc0 = 0.0f, acc1 = 0.0f;
    if (shared) {
        for (long j0 = sh_beg; j0 < sh_end; j0 += 32) {
            const int nk = (int)((sh_end - j0 < 32) ? (sh_end - j0) : 32);
            for (int idx = (int)tid; idx < nk * 64; idx += 256) {
                const int kk = idx >> 6, dd = idx & 63;
                const long j = j0 + kk;
                sk[idx] = k[j * a->kp + kho + dd];
                sv[idx] = v[j * a->vp + kho + dd];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (active) {
                for (int kk = 0; kk < nk; ++kk) {
                    float dot = q0 * ds_bf(sk[kk * 64 + (int)lane]) +
                                q1 * ds_bf(sk[kk * 64 + (int)lane + 32]);
                    dot = ds_wave_sum(dot);
                    const float sc = ds_round_bf16(ds_round_bf16(dot) * a->scale);
                    const float p = ds_round_bf16(precise::exp(sc - mx) / sum);
                    acc0 += p * ds_bf(sv[kk * 64 + (int)lane]);
                    acc1 += p * ds_bf(sv[kk * 64 + (int)lane + 32]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (active) {
        for (long j = begin; j < end; ++j) {
            const device ushort* kr = k + j * a->kp + kho;
            const device ushort* vr = v + j * a->vp + kho;
            float dot = q0 * ds_bf(kr[(int)lane]) + q1 * ds_bf(kr[(int)lane + 32]);
            dot = ds_wave_sum(dot);
            const float sc = ds_round_bf16(ds_round_bf16(dot) * a->scale);
            const float p = ds_round_bf16(precise::exp(sc - mx) / sum);
            acc0 += p * ds_bf(vr[(int)lane]);
            acc1 += p * ds_bf(vr[(int)lane + 32]);
        }
    }
    if (active) {
        out[qi * a->op + (long)h * 64 + (long)lane] = ds_bf16(acc0);
        out[qi * a->op + (long)h * 64 + (long)lane + 32] = ds_bf16(acc1);
    }
}

/* ========================= slice 90: attn_sparse_sink over HG heads sharing one KV read ========= */
/* The latent KV vector of a (layer, token) is one 512-value vector read by every query head, and a
 * row's key set (window + top-k) is the same for all heads. One threadgroup now owns (row, HG
 * heads): each key's 512 values are loaded and decoded once and dotted against HG staged queries,
 * and the output pass reads each value once and weights it by HG probabilities. Each head keeps
 * the scalar key/dim order, so its arithmetic is the slice-81 kernel's. */
#define DS_ATTN_INVALID 0xffffffffu

template <int HG, int NKMAX, int NT, bool QH>
static inline void ds_attn_mh_body(device const ushort* q, device const ushort* wc,
                                   device const int* wbt, device const int* wused,
                                   device const ushort* cc, device const int* cbt,
                                   device const int* sel, device const int* pos,
                                   device const int* cu, device const float* sink,
                                   device ushort* out, constant DsAttnA* a,
                                   uint grp, uint tid,
                                   threadgroup float* sp, threadgroup u32* koff,
                                   threadgroup float* red, threadgroup void* qraw,
                                   threadgroup void* e4raw,
                                   threadgroup float* smx, threadgroup float* sden) {
    threadgroup float* qf = (threadgroup float*)qraw;
    threadgroup half* qh = (threadgroup half*)qraw;
    threadgroup float* e4 = (threadgroup float*)e4raw;
    threadgroup half* e4h = (threadgroup half*)e4raw;
#define QV(h, d) (QH ? (float)qh[(h) * 512 + (d)] : qf[(h) * 512 + (d)])
#define EV(idx) (QH ? (float)e4h[(idx)] : e4[(idx)])
    const uint nH = (uint)a->H / (uint)HG;
    const uint m = grp / nH, hg = grp % nH;
    if (m >= (uint)a->M) return;
    const uint hh0 = hg * (uint)HG;
    const long lm = (long)m;
    const int s = ds_seq_of_row(cu, a->cs, a->S, lm);
    const long p = pos[lm * a->ps];
    long lr = (long)cu[(long)(s + 1) * a->cs] - 1;
    lr = lr < 0 ? 0 : (lr >= a->M ? a->M - 1 : lr);
    const long first = pos[lr * a->ps] + 1 - (long)wused[(long)s * a->wus];
    const int nk = a->nk, win = a->win;
    for (int j = (int)tid; j < HG * 512; j += NT) {
        const int h = j >> 9, d = j & 511;
        const float qv = ds_bf(q[lm * a->qr + (long)(hh0 + (uint)h) * 512L + d]);
        if (QH) qh[j] = half(qv); else qf[j] = qv;
    }
    if (tid < 256) { const float ev = ds_e4m3(tid); if (QH) e4h[tid] = half(ev); else e4[tid] = ev; }
    const device uchar* cc8 = (const device uchar*)cc;
    const device ushort* cc16 = (const device ushort*)cc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = (int)tid; k < nk; k += NT) {
        u32 off = 0xffffffffu;
        if (k < win) {
            const long j = p - win + 1 + k;
            const long r = j - first;
            if (j >= 0 && r >= 0 && r / a->bs < a->nwbt) {
                const long blk = wbt[(long)s * a->wbtr + (r / a->bs) * a->wbtc];
                if (blk >= 0 && blk < a->nwblk) off = (u32)((blk * a->bs + r % a->bs) * 512L);
            }
        } else if (a->comp) {
            const long c = sel[lm * a->selr + (long)(k - win) * a->selc];
            if (c >= 0) {
                const long col = (c * a->ratio) / a->cbs;
                if (col < a->ncbt) {
                    const long blk = cbt[(long)s * a->cbtr + col * a->cbtc];
                    if (blk >= 0 && blk < a->ncblk)
                        off = (u32)((blk * a->cbs + (c * a->ratio) % a->cbs) * (long)a->cslot);
                }
            }
        }
        koff[k] = off;
        float d[HG];
        if (off == DS_ATTN_INVALID) {
            for (int h = 0; h < HG; ++h) sp[k * HG + h] = -INFINITY;
            continue;
        }
#pragma unroll
        for (int h = 0; h < HG; ++h) d[h] = 0.0f;
        if (k < win) {
            const device uint4* kp = (const device uint4*)(wc + off);
#pragma unroll 1
            for (int d0 = 0; d0 < 512; d0 += 8) {
                const uint4 kv = kp[d0 >> 3];
                const float k0 = ds_bf_lo(kv.x), k1 = ds_bf_hi(kv.x);
                const float k2 = ds_bf_lo(kv.y), k3 = ds_bf_hi(kv.y);
                const float k4 = ds_bf_lo(kv.z), k5 = ds_bf_hi(kv.z);
                const float k6 = ds_bf_lo(kv.w), k7 = ds_bf_hi(kv.w);
#pragma unroll
                for (int h = 0; h < HG; ++h) {
                    d[h] = fma(QV(h, d0 + 0), k0, d[h]);
                    d[h] = fma(QV(h, d0 + 1), k1, d[h]);
                    d[h] = fma(QV(h, d0 + 2), k2, d[h]);
                    d[h] = fma(QV(h, d0 + 3), k3, d[h]);
                    d[h] = fma(QV(h, d0 + 4), k4, d[h]);
                    d[h] = fma(QV(h, d0 + 5), k5, d[h]);
                    d[h] = fma(QV(h, d0 + 6), k6, d[h]);
                    d[h] = fma(QV(h, d0 + 7), k7, d[h]);
                }
            }
        } else if (a->lf8) {
            if ((a->cslot & 15) == 0) {
                const device uint4* kp = (const device uint4*)(cc8 + off);
#pragma unroll 1
                for (int g = 0; g < 32; ++g) {
                    const float ksc = EV(cc8[off + 512 + g]);
                    const uint4 cv = kp[g];
                    float kv[16];
                    kv[0] = EV(cv.x & 255u) * ksc;
                    kv[1] = EV((cv.x >> 8) & 255u) * ksc;
                    kv[2] = EV((cv.x >> 16) & 255u) * ksc;
                    kv[3] = EV((cv.x >> 24) & 255u) * ksc;
                    kv[4] = EV(cv.y & 255u) * ksc;
                    kv[5] = EV((cv.y >> 8) & 255u) * ksc;
                    kv[6] = EV((cv.y >> 16) & 255u) * ksc;
                    kv[7] = EV((cv.y >> 24) & 255u) * ksc;
                    kv[8] = EV(cv.z & 255u) * ksc;
                    kv[9] = EV((cv.z >> 8) & 255u) * ksc;
                    kv[10] = EV((cv.z >> 16) & 255u) * ksc;
                    kv[11] = EV((cv.z >> 24) & 255u) * ksc;
                    kv[12] = EV(cv.w & 255u) * ksc;
                    kv[13] = EV((cv.w >> 8) & 255u) * ksc;
                    kv[14] = EV((cv.w >> 16) & 255u) * ksc;
                    kv[15] = EV((cv.w >> 24) & 255u) * ksc;
#pragma unroll
                    for (int h = 0; h < HG; ++h) {
                        d[h] = fma(QV(h, 16 * g + 0), kv[0], d[h]);
                        d[h] = fma(QV(h, 16 * g + 1), kv[1], d[h]);
                        d[h] = fma(QV(h, 16 * g + 2), kv[2], d[h]);
                        d[h] = fma(QV(h, 16 * g + 3), kv[3], d[h]);
                        d[h] = fma(QV(h, 16 * g + 4), kv[4], d[h]);
                        d[h] = fma(QV(h, 16 * g + 5), kv[5], d[h]);
                        d[h] = fma(QV(h, 16 * g + 6), kv[6], d[h]);
                        d[h] = fma(QV(h, 16 * g + 7), kv[7], d[h]);
                        d[h] = fma(QV(h, 16 * g + 8), kv[8], d[h]);
                        d[h] = fma(QV(h, 16 * g + 9), kv[9], d[h]);
                        d[h] = fma(QV(h, 16 * g + 10), kv[10], d[h]);
                        d[h] = fma(QV(h, 16 * g + 11), kv[11], d[h]);
                        d[h] = fma(QV(h, 16 * g + 12), kv[12], d[h]);
                        d[h] = fma(QV(h, 16 * g + 13), kv[13], d[h]);
                        d[h] = fma(QV(h, 16 * g + 14), kv[14], d[h]);
                        d[h] = fma(QV(h, 16 * g + 15), kv[15], d[h]);
                    }
                }
            } else {
#pragma unroll 1
                for (int d0 = 0; d0 < 512; ++d0) {
                    const float kv = EV(cc8[off + d0]) * EV(cc8[off + 512 + (d0 >> 4)]);
#pragma unroll
                    for (int h = 0; h < HG; ++h)
                        d[h] = fma(QV(h, d0), kv, d[h]);
                }
            }
        } else {
            const device uint4* kp = (const device uint4*)(cc16 + off);
#pragma unroll 1
            for (int d0 = 0; d0 < 512; d0 += 8) {
                const uint4 kv = kp[d0 >> 3];
                const float k0 = ds_bf_lo(kv.x), k1 = ds_bf_hi(kv.x);
                const float k2 = ds_bf_lo(kv.y), k3 = ds_bf_hi(kv.y);
                const float k4 = ds_bf_lo(kv.z), k5 = ds_bf_hi(kv.z);
                const float k6 = ds_bf_lo(kv.w), k7 = ds_bf_hi(kv.w);
#pragma unroll
                for (int h = 0; h < HG; ++h) {
                    d[h] = fma(QV(h, d0 + 0), k0, d[h]);
                    d[h] = fma(QV(h, d0 + 1), k1, d[h]);
                    d[h] = fma(QV(h, d0 + 2), k2, d[h]);
                    d[h] = fma(QV(h, d0 + 3), k3, d[h]);
                    d[h] = fma(QV(h, d0 + 4), k4, d[h]);
                    d[h] = fma(QV(h, d0 + 5), k5, d[h]);
                    d[h] = fma(QV(h, d0 + 6), k6, d[h]);
                    d[h] = fma(QV(h, d0 + 7), k7, d[h]);
                }
            }
        }
        for (int h = 0; h < HG; ++h) sp[k * HG + h] = d[h] * a->scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    /* max over scores per head, floored at -1e30 (a NaN never wins) */
    float mx[HG];
    for (int h = 0; h < HG; ++h) mx[h] = -1e30f;
    for (int k = (int)tid; k < nk; k += NT) {
        for (int h = 0; h < HG; ++h) {
            const float v = sp[k * HG + h];
            if (mx[h] < v) mx[h] = v;
        }
    }
    for (ushort o = 16; o > 0; o >>= 1) {
        for (int h = 0; h < HG; ++h) {
            const float oo = simd_shuffle_xor(mx[h], o);
            if (mx[h] < oo) mx[h] = oo;
        }
    }
    const uint lane = tid & 31u, wid = tid >> 5;
    if (lane == 0) for (int h = 0; h < HG; ++h) red[h * (NT / 32) + (int)wid] = mx[h];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid < HG) {
        const int h = (int)tid;
        float mm = red[h * (NT / 32)];
        for (int w = 1; w < NT / 32; ++w)
            if (mm < red[h * (NT / 32) + w]) mm = red[h * (NT / 32) + w];
        smx[h] = mm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = (int)tid; k < nk; k += NT) {
        for (int h = 0; h < HG; ++h)
            sp[k * HG + h] = (koff[k] != DS_ATTN_INVALID) ? precise::exp(sp[k * HG + h] - smx[h]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)tid < HG) {
        const int h = (int)tid;
        float sum = 0.0f;
        for (int k = 0; k < nk; ++k) sum = sum + sp[k * HG + h];
        sum = sum + precise::exp(sink[(long)(hh0 + (uint)h) * a->sks] - smx[h]);
        sden[h] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 512) {
        float acc[HG];
#pragma unroll
        for (int h = 0; h < HG; ++h) acc[h] = 0.0f;
        const int wn = nk < win ? nk : win;
        for (int k = 0; k < wn; ++k) {
            const u32 off = koff[k];
            if (off == DS_ATTN_INVALID) continue;
            const float kv = ds_bf(wc[off + tid]);
            if (HG == 4) {
                const float4 p4 = *(threadgroup const float4*)(sp + k * 4);
                const float p0 = p4.x * kv, p1 = p4.y * kv, p2 = p4.z * kv, p3 = p4.w * kv;
                acc[0] = acc[0] + p0; acc[1] = acc[1] + p1; acc[2] = acc[2] + p2; acc[3] = acc[3] + p3;
            } else {
                for (int h = 0; h < HG; ++h) {
                    const float pk = sp[k * HG + h];
                    const float prod = pk * kv;
                    acc[h] = acc[h] + prod;
                }
            }
        }
        /* Zero weights contribute +-0 to a finite sum; KV bytes are finite (ds_to_e4m3 caps at 0x7e),
         * so the all-zero-key skip and per-head zero test of the reference fold into the plain sum. */
        if (a->lf8) {
            for (int k = wn; k < nk; ++k) {
                const u32 off = koff[k];
                if (off == DS_ATTN_INVALID) continue;
                const float kv = EV(cc8[off + tid]) * EV(cc8[off + 512 + (tid >> 4)]);
                if (HG == 4) {
                    const float4 p4 = *(threadgroup const float4*)(sp + k * 4);
                    const float p0 = p4.x * kv, p1 = p4.y * kv, p2 = p4.z * kv, p3 = p4.w * kv;
                    acc[0] = acc[0] + p0; acc[1] = acc[1] + p1; acc[2] = acc[2] + p2; acc[3] = acc[3] + p3;
                } else {
                    for (int h = 0; h < HG; ++h) {
                        const float pk = sp[k * HG + h];
                        const float prod = pk * kv;
                        acc[h] = acc[h] + prod;
                    }
                }
            }
        } else {
            for (int k = wn; k < nk; ++k) {
                const u32 off = koff[k];
                if (off == DS_ATTN_INVALID) continue;
                const float kv = ds_bf(cc16[off + tid]);
                if (HG == 4) {
                    const float4 p4 = *(threadgroup const float4*)(sp + k * 4);
                    const float p0 = p4.x * kv, p1 = p4.y * kv, p2 = p4.z * kv, p3 = p4.w * kv;
                    acc[0] = acc[0] + p0; acc[1] = acc[1] + p1; acc[2] = acc[2] + p2; acc[3] = acc[3] + p3;
                } else {
                    for (int h = 0; h < HG; ++h) {
                        const float pk = sp[k * HG + h];
                        const float prod = pk * kv;
                        acc[h] = acc[h] + prod;
                    }
                }
            }
        }
#pragma unroll
        for (int h = 0; h < HG; ++h)
            out[lm * a->outr + (long)(hh0 + (uint)h) * 512L + tid] = ds_bf16(acc[h] / sden[h]);
    }
}

#undef QV
#undef EV

#define DS_ATTN_MH_KERNEL(NAME, HG, NKMAX, NT)                                                 \
[[kernel]] void NAME(device const ushort* q [[buffer(0)]], device const ushort* wc [[buffer(1)]], \
                     device const int* wbt [[buffer(2)]], device const int* wused [[buffer(3)]],  \
                     device const ushort* cc [[buffer(4)]], device const int* cbt [[buffer(5)]],  \
                     device const int* sel [[buffer(6)]], device const int* pos [[buffer(7)]],     \
                     device const int* cu [[buffer(8)]], device const float* sink [[buffer(9)]],   \
                     device ushort* out [[buffer(10)]], constant DsAttnA* a [[buffer(11)]],        \
                     uint grp [[threadgroup_position_in_grid]],                                    \
                     uint tid [[thread_index_in_threadgroup]]) {                                   \
    threadgroup float4 sp4[(HG) * (NKMAX) / 4];                                                    \
    threadgroup float* sp = (threadgroup float*)sp4;                                               \
    threadgroup u32 koff[(NKMAX)];                                                                 \
    threadgroup float red[(HG) * ((NT) / 32)];                                                     \
    threadgroup float e4[256];                                                                     \
    threadgroup float qf[(HG) * 512];                                                               \
    threadgroup float smx[(HG)];                                                                   \
    threadgroup float sden[(HG)];                                                                  \
    ds_attn_mh_body<HG, NKMAX, NT, false>(q, wc, wbt, wused, cc, cbt, sel, pos, cu, sink, out, a, grp, tid, \
                                   sp, koff, red, (threadgroup void*)qf, (threadgroup void*)e4, smx, sden);                              \
}
DS_ATTN_MH_KERNEL(ds_attn_sparse_sink_mh4_768, 4, 768, 640)

/* mh8 stages q and the E4M3 table as half (QH=true). E4M3 (3 mantissa bits, exp -9..8) is exact
 * in half; bf16 q is exact only while |q| is in half's normal range [2^-14, 65504] (zero too).
 * The six battery contents meet that; a model with q outside it needs QH=false (f32 q). */
#define DS_ATTN_MH8_KERNEL(NAME, NT)                                                           \
[[kernel]] void NAME(device const ushort* q [[buffer(0)]], device const ushort* wc [[buffer(1)]], \
                     device const int* wbt [[buffer(2)]], device const int* wused [[buffer(3)]],  \
                     device const ushort* cc [[buffer(4)]], device const int* cbt [[buffer(5)]],  \
                     device const int* sel [[buffer(6)]], device const int* pos [[buffer(7)]],     \
                     device const int* cu [[buffer(8)]], device const float* sink [[buffer(9)]],   \
                     device ushort* out [[buffer(10)]], constant DsAttnA* a [[buffer(11)]],        \
                     uint grp [[threadgroup_position_in_grid]],                                    \
                     uint tid [[thread_index_in_threadgroup]]) {                                   \
    threadgroup float sp[8 * 640];                                                                 \
    threadgroup u32 koff[640];                                                                     \
    threadgroup float red[8 * ((NT) / 32)];                                                        \
    threadgroup half e4[256];                                                                      \
    threadgroup half qh[8 * 512];                                                                  \
    threadgroup float smx[8];                                                                      \
    threadgroup float sden[8];                                                                     \
    ds_attn_mh_body<8, 640, NT, true>(q, wc, wbt, wused, cc, cbt, sel, pos, cu, sink, out, a, grp, tid, \
                                      sp, koff, red, (threadgroup void*)qh, (threadgroup void*)e4, smx, sden); \
}
DS_ATTN_MH8_KERNEL(ds_attn_sparse_sink_mh8_640, 640)

/* ========================= slice 121: decode attention on simdgroup MMA =========================
 * TF's csa2_sgmm shape over our block-table caches: ds_attn_dec_sgmm is four simdgroups (128
 * threads) a (row, 8 heads): 8x8 bfloat QK^T and f32 PV over the window + selected keys,
 * window/selected block-8 gather through the block table; split-K writes f32 (m, l, 512) parts,
 * ds_attn_dec_sgmm_merge joins them (one threadgroup a (row, head, 128 dims)). Single split stores
 * straight to out. (TF's csa2_attn_dec one-simdgroup-a-head swa kernel was benched and dropped:
 * 3.1-3.8x slower than this one's kernel+merge total at M <= 32; numbers in docs/reports/121-attn-decode-sgmm.md.) */
#if __METAL_VERSION__ >= 310
static inline u32 ds_attn_dec_koff(device const int* wbt, device const int* cbt,
                                   device const int* sel, constant DsAttnA* a,
                                   long lm, long s, long p, long first, int k,
                                   thread int* src) {
    if (k < a->win) {
        const long j = p - a->win + 1 + k;
        const long r = j - first;
        if (j >= 0 && r >= 0 && r / a->bs < a->nwbt) {
            const long blk = wbt[(long)s * a->wbtr + (r / a->bs) * a->wbtc];
            if (blk >= 0 && blk < a->nwblk) {
                *src = 0;
                return (u32)((blk * a->bs + r % a->bs) * 512L);
            }
        }
    } else if (a->comp && k < a->nk) {
        const long c = sel[lm * a->selr + (long)(k - a->win) * a->selc];
        if (c >= 0) {
            const long col = (c * a->ratio) / a->cbs;
            if (col < a->ncbt) {
                const long blk = cbt[(long)s * a->cbtr + col * a->cbtc];
                if (blk >= 0 && blk < a->ncblk) {
                    *src = 1;
                    return (u32)((blk * a->cbs + (c * a->ratio) % a->cbs) * (long)a->cslot);
                }
            }
        }
    }
    *src = -1;
    return DS_ATTN_INVALID;
}

#define DS_SGMM_GRP 8u
#define DS_SGMM_BLK 8u
#define DS_SGMM_STRIDE 136u
#define DS_SGMM_KV_SG (DS_SGMM_BLK * DS_SGMM_STRIDE)
#define DS_SGMM_PART 514u

struct DsSgmmSh {
    float4 sc4[4][16];   /* [sg][head * 8 + key], each simdgroup's K/D partial */
    float4 pf4[16];      /* P 8 heads x 8 keys, f32 */
    float4 mlc4[3][4];   /* head m (row 0), l (row 1), corr (row 2), 8 floats each */
    u32 koff[8];         /* key slot: window element offset or compressed byte/element offset */
    int ksrc[8];         /* 0 window, 1 compressed, -1 absent */
};

static inline float ds_sgmm_max(float a, float b) {
    return (isnan(a) || isnan(b)) ? as_type<float>(0x7fc00000u) : max(a, b);
}
/* Parts go through the device coherent address space (bypass per-core L1 so a merging
 * threadgroup sees every split across cores; atomic loads on the fold cost ~25x and atomic
 * stores another ~10 us), ordered by the seq_cst fences around the arrival counter. */
static inline void ds_part_put(device atomic_uint* p, bool fuse, ulong ix, float v) {
    if (fuse) ((device coherent float*)p)[ix] = v;
    else ((device float*)p)[ix] = v;
}
static inline float ds_part_get(device atomic_uint* p, ulong ix) {
    return ((device coherent float*)p)[ix];
}
static inline void ds_part_put2(device atomic_uint* p, bool fuse, ulong ix, float v0, float v1) {
    const float2 v = float2(v0, v1);
    if (fuse) *(device coherent float2*)((device coherent float*)p + ix) = v;
    else *(device float2*)((device float*)p + ix) = v;
}
static inline float2 ds_part_get2(device atomic_uint* p, ulong ix) {
    return *(const device coherent float2*)((const device coherent float*)p + ix);
}

static inline uint4 ds_sgmm_key8(device const ushort* wc, device const ushort* cc,
                                 constant DsAttnA* a, int src, u32 off, uint dim,
                                 threadgroup const float* e4) {
    if (src == 0) return *(const device uint4*)(wc + (long)off + (long)dim);
    if (a->lf8) {
        const device uchar* cc8 = (const device uchar*)cc;
        const uint2 cw = *(const device uint2*)(cc8 + (long)off + (long)dim);
        const float ksc = e4[cc8[(long)off + 512 + (long)(dim >> 4u)]];
        uint4 v;
        v.x = (u32)ds_bf16(e4[cw.x & 255u] * ksc) | ((u32)ds_bf16(e4[(cw.x >> 8) & 255u] * ksc) << 16);
        v.y = (u32)ds_bf16(e4[(cw.x >> 16) & 255u] * ksc) | ((u32)ds_bf16(e4[(cw.x >> 24) & 255u] * ksc) << 16);
        v.z = (u32)ds_bf16(e4[cw.y & 255u] * ksc) | ((u32)ds_bf16(e4[(cw.y >> 8) & 255u] * ksc) << 16);
        v.w = (u32)ds_bf16(e4[(cw.y >> 16) & 255u] * ksc) | ((u32)ds_bf16(e4[(cw.y >> 24) & 255u] * ksc) << 16);
        return v;
    }
    return *(const device uint4*)(cc + (long)off + (long)dim);
}

static inline void ds_attn_sgmm_body(device const ushort* q, device const ushort* wc,
                                     device const int* wbt, device const int* wused,
                                     device const ushort* cc, device const int* cbt,
                                     device const int* sel, device const int* pos,
                                     device const int* cu, device const float* sink,
                                     device ushort* out, device atomic_uint* parts,
                                     constant DsAttnA* a, uint grp, uint split,
                                     uint sg, uint lane, threadgroup DsSgmmSh& sh,
                                     threadgroup uint4* kv4, threadgroup float* e4) {
    const uint nH = (uint)a->H / DS_SGMM_GRP;
    const uint r = grp / nH, hgi = grp % nH;
    if (r >= (uint)a->M) return;
    const uint h0 = hgi * DS_SGMM_GRP;
    const long lm = (long)r;
    const int s = ds_seq_of_row(cu, a->cs, a->S, lm);
    const long p = pos[lm * a->ps];
    long lr = (long)cu[(long)(s + 1) * a->cs] - 1;
    lr = lr < 0 ? 0 : (lr >= a->M ? a->M - 1 : lr);
    const long first = pos[lr * a->ps] + 1 - (long)wused[(long)s * a->wus];
    const uint d0 = sg * 128u;
    const uint qid = lane >> 2u;
    const uint fm = (qid & 4u) + ((lane >> 1u) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;
    threadgroup float* sc = (threadgroup float*)sh.sc4;
    threadgroup float* p_f = (threadgroup float*)sh.pf4;
    threadgroup float* shm = (threadgroup float*)sh.mlc4;
    threadgroup float* shl = shm + 8;
    threadgroup float* shc = shm + 16;
    threadgroup uint4* kd = kv4 + sg * (DS_SGMM_KV_SG / 8u);  /* this simdgroup's 8 x 136 bf16 */
    threadgroup bfloat* kvb = (threadgroup bfloat*)kd;
    if (sg == 0u && lane < DS_SGMM_GRP) {
        shm[lane] = -1e30f; shl[lane] = 0.0f; shc[lane] = 1.0f;
    }
    for (uint i = sg * 32u + lane; i < 256u; i += 128u) e4[i] = ds_e4m3(i);
    {
        const device ushort* qb = q + lm * a->qr + (long)h0 * 512L;
#pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint row = step * 2u + (lane >> 4u), du = lane & 15u;
            const device ushort* qp = qb + row * 512ul + d0 + 8u * du;
            uint4 v;
            v.x = (u32)qp[0] | ((u32)qp[1] << 16);
            v.y = (u32)qp[2] | ((u32)qp[3] << 16);
            v.z = (u32)qp[4] | ((u32)qp[5] << 16);
            v.w = (u32)qp[6] | ((u32)qp[7] << 16);
            kd[row * 17u + du] = v;
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<bfloat, 8, 8> qm0, qm1, qm2, qm3, qm4, qm5, qm6, qm7, qm8, qm9, qm10, qm11, qm12, qm13, qm14, qm15;
    simdgroup_load(qm0, kvb + 0u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm1, kvb + 1u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm2, kvb + 2u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm3, kvb + 3u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm4, kvb + 4u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm5, kvb + 5u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm6, kvb + 6u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm7, kvb + 7u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm8, kvb + 8u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm9, kvb + 9u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm10, kvb + 10u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm11, kvb + 11u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm12, kvb + 12u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm13, kvb + 13u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm14, kvb + 14u * 8u, DS_SGMM_STRIDE);
    simdgroup_load(qm15, kvb + 15u * 8u, DS_SGMM_STRIDE);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7, acc8, acc9, acc10, acc11, acc12, acc13, acc14, acc15;
    acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc8 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc9 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc14 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc15 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    const int nk = a->nk;
    const int splits = a->splits < 1 ? 1 : a->splits;
    const int per = (nk + splits - 1) / splits;
    const int jb = (int)split * per, je = min(nk, jb + per);
    const uint k_lane = lane >> 4u, du = lane & 15u;
    const uint dim = d0 + 8u * du;
    bool have = false;
    for (int j0 = jb; j0 < je; j0 += 8) {
        if (sg == 0u) {
            int src = -1;
            u32 off = DS_ATTN_INVALID;
            if (lane < DS_SGMM_BLK) {
                const int j = j0 + (int)lane;
                if (j < je) off = ds_attn_dec_koff(wbt, cbt, sel, a, lm, s, p, first, j, &src);
                sh.ksrc[lane] = src;
                sh.koff[lane] = off;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        /* Every 8-key block runs, absent keys masked in the softmax: a shared "any key" flag is a
         * race (a warp reads it after the barrier as simdgroup 0 overwrites it for the next block,
         * and `continue` then skips a block with valid keys -- M=16..40 cases failed at 2-9e-2). */
        have = true;
#pragma unroll
        for (uint step = 0u; step < 4u; ++step) {
            const uint k = step * 2u + k_lane;
            const int src = sh.ksrc[k];
            const uint4 v = src < 0 ? uint4(0u) : ds_sgmm_key8(wc, cc, a, src, sh.koff[k], dim, e4);
            kd[k * 17u + du] = v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float, 8, 8> s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<bfloat, 8, 8> mk0;
        simdgroup_load(mk0, kvb + 0u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm0, mk0, s0);
        simdgroup_load(mk0, kvb + 1u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm1, mk0, s0);
        simdgroup_load(mk0, kvb + 2u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm2, mk0, s0);
        simdgroup_load(mk0, kvb + 3u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm3, mk0, s0);
        simdgroup_load(mk0, kvb + 4u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm4, mk0, s0);
        simdgroup_load(mk0, kvb + 5u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm5, mk0, s0);
        simdgroup_load(mk0, kvb + 6u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm6, mk0, s0);
        simdgroup_load(mk0, kvb + 7u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm7, mk0, s0);
        simdgroup_load(mk0, kvb + 8u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm8, mk0, s0);
        simdgroup_load(mk0, kvb + 9u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm9, mk0, s0);
        simdgroup_load(mk0, kvb + 10u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm10, mk0, s0);
        simdgroup_load(mk0, kvb + 11u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm11, mk0, s0);
        simdgroup_load(mk0, kvb + 12u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm12, mk0, s0);
        simdgroup_load(mk0, kvb + 13u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm13, mk0, s0);
        simdgroup_load(mk0, kvb + 14u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm14, mk0, s0);
        simdgroup_load(mk0, kvb + 15u * 8u, DS_SGMM_STRIDE, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(s0, qm15, mk0, s0);
        simdgroup_store(s0, sc + sg * 64u, 8);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 2u) {
            const uint hl = sg * 4u + (lane >> 3u);
            const uint ki = lane & 7u;
            const uint idx = hl * DS_SGMM_BLK + ki;
            const float v = (sc[idx] + sc[64u + idx]) + (sc[128u + idx] + sc[192u + idx]);
            const bool ok = sh.ksrc[ki] >= 0;
            const float sv = ok ? (v * a->scale) : -INFINITY;
            float bmax = sv;
            bmax = ds_sgmm_max(bmax, simd_shuffle_xor(bmax, (ushort)1));
            bmax = ds_sgmm_max(bmax, simd_shuffle_xor(bmax, (ushort)2));
            bmax = ds_sgmm_max(bmax, simd_shuffle_xor(bmax, (ushort)4));
            const float old_m = shm[hl];
            const float new_m = ds_sgmm_max(old_m, bmax);
            const float corr = isnan(new_m) ? as_type<float>(0x7fc00000u)
                                            : (new_m > old_m ? precise::exp(old_m - new_m) : 1.0f);
            const float pp = ok ? precise::exp(sv - new_m) : 0.0f;
            float bsum = pp;
            bsum += simd_shuffle_xor(bsum, (ushort)1);
            bsum += simd_shuffle_xor(bsum, (ushort)2);
            bsum += simd_shuffle_xor(bsum, (ushort)4);
            p_f[idx] = pp;
            if (ki == 0u) {
                shm[hl] = new_m;
                shl[hl] = shl[hl] * corr + bsum;
                shc[hl] = corr;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const float ch = shc[fm];
            if (simd_any(ch != 1.0f)) {
                acc0.thread_elements()[0] *= ch;
                acc0.thread_elements()[1] *= ch;
                acc1.thread_elements()[0] *= ch;
                acc1.thread_elements()[1] *= ch;
                acc2.thread_elements()[0] *= ch;
                acc2.thread_elements()[1] *= ch;
                acc3.thread_elements()[0] *= ch;
                acc3.thread_elements()[1] *= ch;
                acc4.thread_elements()[0] *= ch;
                acc4.thread_elements()[1] *= ch;
                acc5.thread_elements()[0] *= ch;
                acc5.thread_elements()[1] *= ch;
                acc6.thread_elements()[0] *= ch;
                acc6.thread_elements()[1] *= ch;
                acc7.thread_elements()[0] *= ch;
                acc7.thread_elements()[1] *= ch;
                acc8.thread_elements()[0] *= ch;
                acc8.thread_elements()[1] *= ch;
                acc9.thread_elements()[0] *= ch;
                acc9.thread_elements()[1] *= ch;
                acc10.thread_elements()[0] *= ch;
                acc10.thread_elements()[1] *= ch;
                acc11.thread_elements()[0] *= ch;
                acc11.thread_elements()[1] *= ch;
                acc12.thread_elements()[0] *= ch;
                acc12.thread_elements()[1] *= ch;
                acc13.thread_elements()[0] *= ch;
                acc13.thread_elements()[1] *= ch;
                acc14.thread_elements()[0] *= ch;
                acc14.thread_elements()[1] *= ch;
                acc15.thread_elements()[0] *= ch;
                acc15.thread_elements()[1] *= ch;
            }
        }
        simdgroup_matrix<float, 8, 8> pm0;
        simdgroup_load(pm0, p_f, 8);
        simdgroup_matrix<float, 8, 8> mv0;
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 0u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc0, pm0, mv0, acc0);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 1u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc1, pm0, mv0, acc1);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 2u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc2, pm0, mv0, acc2);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 3u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc3, pm0, mv0, acc3);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 4u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc4, pm0, mv0, acc4);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 5u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc5, pm0, mv0, acc5);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 6u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc6, pm0, mv0, acc6);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 7u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc7, pm0, mv0, acc7);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 8u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc8, pm0, mv0, acc8);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 9u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc9, pm0, mv0, acc9);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 10u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc10, pm0, mv0, acc10);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 11u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc11, pm0, mv0, acc11);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 12u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc12, pm0, mv0, acc12);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 13u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc13, pm0, mv0, acc13);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 14u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc14, pm0, mv0, acc14);
        }
        {
            const uint p0 = *(const threadgroup uint*)(kvb + fm * DS_SGMM_STRIDE + 15u * 8u + fn);
            mv0.thread_elements()[0] = ds_bf_lo(p0);
            mv0.thread_elements()[1] = ds_bf_hi(p0);
            simdgroup_multiply_accumulate(acc15, pm0, mv0, acc15);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (splits > 1) {
        const ulong bh = ((ulong)r * (ulong)splits + (ulong)split) * (ulong)a->H + (ulong)h0;
        if (sg == 0u && lane < DS_SGMM_GRP) {
            const ulong hpi = (bh + (ulong)lane) * (ulong)DS_SGMM_PART;
            if (a->vec) ds_part_put2(parts, a->fuse, hpi, have ? shm[lane] : -INFINITY, have ? shl[lane] : 0.0f);
            else { ds_part_put(parts, a->fuse, hpi, have ? shm[lane] : -INFINITY); ds_part_put(parts, a->fuse, hpi + 1ul, have ? shl[lane] : 0.0f); }
        }
        if (have) {
            const ulong dbi = (bh + (ulong)fm) * (ulong)DS_SGMM_PART + 2ul + d0;
#define DS_PART_STORE(k, v) ds_part_put(parts, a->fuse, dbi + (ulong)(k), (v))
            if (a->vec) {
            ds_part_put2(parts, a->fuse, dbi + (ulong)(0u * 8u + fn), acc0.thread_elements()[0], acc0.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(1u * 8u + fn), acc1.thread_elements()[0], acc1.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(2u * 8u + fn), acc2.thread_elements()[0], acc2.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(3u * 8u + fn), acc3.thread_elements()[0], acc3.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(4u * 8u + fn), acc4.thread_elements()[0], acc4.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(5u * 8u + fn), acc5.thread_elements()[0], acc5.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(6u * 8u + fn), acc6.thread_elements()[0], acc6.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(7u * 8u + fn), acc7.thread_elements()[0], acc7.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(8u * 8u + fn), acc8.thread_elements()[0], acc8.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(9u * 8u + fn), acc9.thread_elements()[0], acc9.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(10u * 8u + fn), acc10.thread_elements()[0], acc10.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(11u * 8u + fn), acc11.thread_elements()[0], acc11.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(12u * 8u + fn), acc12.thread_elements()[0], acc12.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(13u * 8u + fn), acc13.thread_elements()[0], acc13.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(14u * 8u + fn), acc14.thread_elements()[0], acc14.thread_elements()[1]);
            ds_part_put2(parts, a->fuse, dbi + (ulong)(15u * 8u + fn), acc15.thread_elements()[0], acc15.thread_elements()[1]);
            } else {
                ds_part_put(parts, a->fuse, dbi + (ulong)(0u * 8u + fn), acc0.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(0u * 8u + fn + 1u), acc0.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(1u * 8u + fn), acc1.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(1u * 8u + fn + 1u), acc1.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(2u * 8u + fn), acc2.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(2u * 8u + fn + 1u), acc2.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(3u * 8u + fn), acc3.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(3u * 8u + fn + 1u), acc3.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(4u * 8u + fn), acc4.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(4u * 8u + fn + 1u), acc4.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(5u * 8u + fn), acc5.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(5u * 8u + fn + 1u), acc5.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(6u * 8u + fn), acc6.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(6u * 8u + fn + 1u), acc6.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(7u * 8u + fn), acc7.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(7u * 8u + fn + 1u), acc7.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(8u * 8u + fn), acc8.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(8u * 8u + fn + 1u), acc8.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(9u * 8u + fn), acc9.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(9u * 8u + fn + 1u), acc9.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(10u * 8u + fn), acc10.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(10u * 8u + fn + 1u), acc10.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(11u * 8u + fn), acc11.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(11u * 8u + fn + 1u), acc11.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(12u * 8u + fn), acc12.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(12u * 8u + fn + 1u), acc12.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(13u * 8u + fn), acc13.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(13u * 8u + fn + 1u), acc13.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(14u * 8u + fn), acc14.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(14u * 8u + fn + 1u), acc14.thread_elements()[1]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(15u * 8u + fn), acc15.thread_elements()[0]);
                ds_part_put(parts, a->fuse, dbi + (ulong)(15u * 8u + fn + 1u), acc15.thread_elements()[1]);
            }
#undef DS_PART_STORE
        }
        return;
    }
    {
        const uint h = h0 + fm;
        const float mh = shm[fm];
        const float sk = sink[(long)h * a->sks];
        const float top = sk > mh ? sk : mh;
        const float af = precise::exp(mh - top);
        const float e = precise::exp(sk - top);
        const float den = fma(shl[fm], af, e);
        device ushort* obase = out + (ulong)lm * a->outr + (ulong)h * 512ul + d0;
        obase[0u * 8u + fn] = ds_bf16((acc0.thread_elements()[0] * af) / den);
        obase[0u * 8u + fn + 1u] = ds_bf16((acc0.thread_elements()[1] * af) / den);
        obase[1u * 8u + fn] = ds_bf16((acc1.thread_elements()[0] * af) / den);
        obase[1u * 8u + fn + 1u] = ds_bf16((acc1.thread_elements()[1] * af) / den);
        obase[2u * 8u + fn] = ds_bf16((acc2.thread_elements()[0] * af) / den);
        obase[2u * 8u + fn + 1u] = ds_bf16((acc2.thread_elements()[1] * af) / den);
        obase[3u * 8u + fn] = ds_bf16((acc3.thread_elements()[0] * af) / den);
        obase[3u * 8u + fn + 1u] = ds_bf16((acc3.thread_elements()[1] * af) / den);
        obase[4u * 8u + fn] = ds_bf16((acc4.thread_elements()[0] * af) / den);
        obase[4u * 8u + fn + 1u] = ds_bf16((acc4.thread_elements()[1] * af) / den);
        obase[5u * 8u + fn] = ds_bf16((acc5.thread_elements()[0] * af) / den);
        obase[5u * 8u + fn + 1u] = ds_bf16((acc5.thread_elements()[1] * af) / den);
        obase[6u * 8u + fn] = ds_bf16((acc6.thread_elements()[0] * af) / den);
        obase[6u * 8u + fn + 1u] = ds_bf16((acc6.thread_elements()[1] * af) / den);
        obase[7u * 8u + fn] = ds_bf16((acc7.thread_elements()[0] * af) / den);
        obase[7u * 8u + fn + 1u] = ds_bf16((acc7.thread_elements()[1] * af) / den);
        obase[8u * 8u + fn] = ds_bf16((acc8.thread_elements()[0] * af) / den);
        obase[8u * 8u + fn + 1u] = ds_bf16((acc8.thread_elements()[1] * af) / den);
        obase[9u * 8u + fn] = ds_bf16((acc9.thread_elements()[0] * af) / den);
        obase[9u * 8u + fn + 1u] = ds_bf16((acc9.thread_elements()[1] * af) / den);
        obase[10u * 8u + fn] = ds_bf16((acc10.thread_elements()[0] * af) / den);
        obase[10u * 8u + fn + 1u] = ds_bf16((acc10.thread_elements()[1] * af) / den);
        obase[11u * 8u + fn] = ds_bf16((acc11.thread_elements()[0] * af) / den);
        obase[11u * 8u + fn + 1u] = ds_bf16((acc11.thread_elements()[1] * af) / den);
        obase[12u * 8u + fn] = ds_bf16((acc12.thread_elements()[0] * af) / den);
        obase[12u * 8u + fn + 1u] = ds_bf16((acc12.thread_elements()[1] * af) / den);
        obase[13u * 8u + fn] = ds_bf16((acc13.thread_elements()[0] * af) / den);
        obase[13u * 8u + fn + 1u] = ds_bf16((acc13.thread_elements()[1] * af) / den);
        obase[14u * 8u + fn] = ds_bf16((acc14.thread_elements()[0] * af) / den);
        obase[14u * 8u + fn + 1u] = ds_bf16((acc14.thread_elements()[1] * af) / den);
        obase[15u * 8u + fn] = ds_bf16((acc15.thread_elements()[0] * af) / den);
        obase[15u * 8u + fn + 1u] = ds_bf16((acc15.thread_elements()[1] * af) / den);
    }
}

static inline void ds_attn_sgmm_merge_part(device atomic_uint* parts, device const float* sink,
                                           device ushort* out, device const int* pos,
                                           device const float* cs, constant DsAttnA* a,
                                           uint r, uint hh, uint chunk, uint lane) {
    const int splits = a->splits < 1 ? 1 : a->splits;
    const long lm = (long)r;
    const ulong row_base = (ulong)r * (ulong)splits * (ulong)a->H;
    const uint d0 = chunk * 128u;
    float m_max = -INFINITY;
    bool any = false;
    for (int sp = 0; sp < splits; ++sp) {
        const ulong hb = (row_base + (ulong)sp * (ulong)a->H + hh) * (ulong)DS_SGMM_PART;
        const float2 ml = ds_part_get2(parts, hb);
        const float ms = ml.x, ls = ml.y;
        if (ms == -INFINITY && ls == 0.0f) continue;
        m_max = any ? ds_sgmm_max(m_max, ms) : ms;
        any = true;
    }
    float l_tot = 0.0f, a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    const uint off0 = 2u + d0 + 2u * lane, off1 = off0 + 64u;
    for (int sp = 0; sp < splits; ++sp) {
        const ulong hb = (row_base + (ulong)sp * (ulong)a->H + hh) * (ulong)DS_SGMM_PART;
        const float2 ml = ds_part_get2(parts, hb);
        const float ms = ml.x, ls = ml.y;
        if (ms == -INFINITY && ls == 0.0f) continue;
        const float f = precise::exp(ms - m_max);
        l_tot = fma(ls, f, l_tot);
        const float2 t0 = ds_part_get2(parts, hb + off0);
        const float2 t1 = ds_part_get2(parts, hb + off1);
        a0 = fma(t0.x, f, a0);
        a1 = fma(t0.y, f, a1);
        b0 = fma(t1.x, f, b0);
        b1 = fma(t1.y, f, b1);
    }
    const float sk = sink[(long)hh * a->sks];
    const float top = sk > m_max ? sk : m_max;
    const float af = precise::exp(m_max - top);
    const float e = precise::exp(sk - top);
    const float den = fma(l_tot, af, e);
    device ushort* obase = out + (ulong)lm * a->outr + (ulong)hh * 512ul + d0;
    const float v0 = (a0 * af) / den, v1 = (a1 * af) / den;
    const float v2 = (b0 * af) / den, v3 = (b1 * af) / den;
    const bool of = a->o_rot > 0 && a->o_block == 32 && a->M <= 8;
    if (!of) {
        obase[2u * lane] = ds_bf16(v0);
        obase[2u * lane + 1u] = ds_bf16(v1);
        obase[64u + 2u * lane] = ds_bf16(v2);
        obase[64u + 2u * lane + 1u] = ds_bf16(v3);
        return;
    }
    float x0 = ds_bf(ds_bf16(v0)), x1 = ds_bf(ds_bf16(v1));
    float x2 = ds_bf(ds_bf16(v2)), x3 = ds_bf(ds_bf16(v3));
    const long p = pos[lm * a->ops];
    const int hrot = a->o_rot >> 1;
    if (p >= 0 && p < a->o_tab) {
        int d = (int)(d0 + 2u * lane) - a->o_off;
        if (d >= 0 && d < a->o_rot) {
            const int pi = d >> 1;
            const float c = cs[p * a->o_cp + (long)pi * a->o_cst];
            const float sn = -cs[p * a->o_cp + (long)(hrot + pi) * a->o_cst];
            const float va = x0, vb = x1;
            x0 = ds_bf(ds_bf16(va * c - vb * sn));
            x1 = ds_bf(ds_bf16(va * sn + vb * c));
        }
        d = (int)(d0 + 64u + 2u * lane) - a->o_off;
        if (d >= 0 && d < a->o_rot) {
            const int pi = d >> 1;
            const float c = cs[p * a->o_cp + (long)pi * a->o_cst];
            const float sn = -cs[p * a->o_cp + (long)(hrot + pi) * a->o_cst];
            const float va = x2, vb = x3;
            x2 = ds_bf(ds_bf16(va * c - vb * sn));
            x3 = ds_bf(ds_bf16(va * sn + vb * c));
        }
    }
    float af0 = fabs(x0); af0 = (af0 == af0) ? af0 : 0.0f;
    float af1 = fabs(x1); af1 = (af1 == af1) ? af1 : 0.0f;
    float af2 = fabs(x2); af2 = (af2 == af2) ? af2 : 0.0f;
    float af3 = fabs(x3); af3 = (af3 == af3) ? af3 : 0.0f;
    const float am0 = ds_xor_maxf(16u, max(af0, af1));
    const float am1 = ds_xor_maxf(16u, max(af2, af3));
    const float sc0 = ds_block_scale(am0, 0, 0), sc1 = ds_block_scale(am1, 0, 0);
    obase[2u * lane] = ds_bf16(ds_roundtrip(x0, sc0, 0));
    obase[2u * lane + 1u] = ds_bf16(ds_roundtrip(x1, sc0, 0));
    obase[64u + 2u * lane] = ds_bf16(ds_roundtrip(x2, sc1, 0));
    obase[64u + 2u * lane + 1u] = ds_bf16(ds_roundtrip(x3, sc1, 0));
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void ds_attn_dec_sgmm(device const ushort* q [[buffer(0)]], device const ushort* wc [[buffer(1)]],
                      device const int* wbt [[buffer(2)]], device const int* wused [[buffer(3)]],
                      device const ushort* cc [[buffer(4)]], device const int* cbt [[buffer(5)]],
                      device const int* sel [[buffer(6)]], device const int* pos [[buffer(7)]],
                      device const int* cu [[buffer(8)]], device const float* sink [[buffer(9)]],
                      device ushort* out [[buffer(10)]], device atomic_uint* parts [[buffer(11)]],
                      device const float* cs [[buffer(12)]], device atomic_uint* cnt [[buffer(13)]],
                      device const int* pos_rt [[buffer(14)]], constant DsAttnA* a [[buffer(15)]],
                      uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint4 kv4[4u * DS_SGMM_KV_SG / 8u];
    threadgroup DsSgmmSh sh;
    threadgroup float e4[256];
    threadgroup uint arr_s;
    ds_attn_sgmm_body(q, wc, wbt, wused, cc, cbt, sel, pos, cu, sink, out, parts, a, tg.x, tg.y, sg,
                      lane, sh, kv4, e4);
    const uint nH = (uint)a->H / DS_SGMM_GRP;
    const uint rr = tg.x / nH, hgi = tg.x % nH;
    if (a->fuse && a->splits > 1 && rr < (uint)a->M) {
        const uint splits = (uint)a->splits;
        const uint groups = (uint)a->M * nH;
        const uint nt = splits < 8u ? splits : 8u;   /* merging threadgroups per row/head group */
        threadgroup_barrier(mem_flags::mem_device);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
        if (sg == 0u && lane == 0u)
            arr_s = atomic_fetch_add_explicit(cnt + tg.x, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (arr_s + nt >= splits) {
            const uint j0 = arr_s - (splits - nt);
            if (sg == 0u && lane == 0u) {
                uint v = atomic_load_explicit(cnt + tg.x, memory_order_relaxed);
                while (v < splits) v = atomic_load_explicit(cnt + tg.x, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
            const uint h0 = hgi * DS_SGMM_GRP;
            for (uint j = j0; j < DS_SGMM_GRP; j += nt)
                ds_attn_sgmm_merge_part(parts, sink, out, pos_rt, cs, a, rr, h0 + j, sg, lane);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u && lane == 0u) {
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst);
                const uint d = atomic_fetch_add_explicit(cnt + groups + tg.x, 1u, memory_order_relaxed);
                if (d == nt - 1u) {
                    atomic_store_explicit(cnt + tg.x, 0u, memory_order_relaxed);
                    atomic_store_explicit(cnt + groups + tg.x, 0u, memory_order_relaxed);
                }
            }
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(32)]]
void ds_attn_dec_sgmm_merge(device const float* parts [[buffer(0)]],
                            device const float* sink [[buffer(1)]],
                            device ushort* out [[buffer(2)]],
                            constant DsAttnA* a [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint hh = tg.x >> 2u, chunk = tg.x & 3u, r = tg.y;
    if (hh >= (uint)a->H || r >= (uint)a->M || chunk >= 4u) return;
    const int splits = a->splits < 1 ? 1 : a->splits;
    const long lm = (long)r;
    const ulong row_base = (ulong)r * (ulong)splits * (ulong)a->H;
    const uint d0 = chunk * 128u;
    float m_max = -INFINITY;
    bool any = false;
    for (int sp = 0; sp < splits; ++sp) {
        const device float* hp = parts + (row_base + (ulong)sp * (ulong)a->H + hh) * (ulong)DS_SGMM_PART;
        const float2 ml = *(const device float2*)hp;
        const float ms = ml.x, ls = ml.y;
        if (ms == -INFINITY && ls == 0.0f) continue;
        m_max = any ? ds_sgmm_max(m_max, ms) : ms;
        any = true;
    }
    float l_tot = 0.0f, a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    const uint off0 = 2u + d0 + 2u * lane, off1 = off0 + 64u;
    for (int sp = 0; sp < splits; ++sp) {
        const device float* hp = parts + (row_base + (ulong)sp * (ulong)a->H + hh) * (ulong)DS_SGMM_PART;
        const float2 ml = *(const device float2*)hp;
        const float ms = ml.x, ls = ml.y;
        if (ms == -INFINITY && ls == 0.0f) continue;
        const float f = precise::exp(ms - m_max);
        l_tot = fma(ls, f, l_tot);
        const float2 t0 = *(const device float2*)(hp + off0);
        const float2 t1 = *(const device float2*)(hp + off1);
        a0 = fma(t0.x, f, a0);
        a1 = fma(t0.y, f, a1);
        b0 = fma(t1.x, f, b0);
        b1 = fma(t1.y, f, b1);
    }
    const float sk = sink[(long)hh * a->sks];
    const float top = sk > m_max ? sk : m_max;
    const float af = precise::exp(m_max - top);
    const float e = precise::exp(sk - top);
    const float den = fma(l_tot, af, e);
    device ushort* obase = out + (ulong)lm * a->outr + (ulong)hh * 512ul + d0;
    obase[2u * lane] = ds_bf16((a0 * af) / den);
    obase[2u * lane + 1u] = ds_bf16((a1 * af) / den);
    obase[64u + 2u * lane] = ds_bf16((b0 * af) / den);
    obase[64u + 2u * lane + 1u] = ds_bf16((b1 * af) / den);
}
#endif  /* __METAL_VERSION__ >= 310 */

/* ==== nax ==== */
/* ================================ slice 93: Metal 4 matmul2d sparse attention ================================ */
#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace ds_nax {
using namespace metal;
using namespace mpp::tensor_ops;

#define DSNX_UNROLL _Pragma("clang loop unroll(full)")

template <typename T>
using frag = vec<T, 8>;

inline short2 frag_home(ushort l) {
    return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

template <typename T>
inline void frag_get_q(thread frag<T>& f, const device T* p, int ld, int c, short2 home) {
    const device T* q = p + (ulong)home.y * ld + (c + home.x);
    DSNX_UNROLL for (short e = 0; e < 8; ++e) f[e] = q[(e >> 2) * 8 * ld + (e & 3)];
}

inline void frag_put_out(thread const frag<float>& f, device bfloat* p, int ld, int c, short2 home) {
    device bfloat* q = p + (ulong)home.y * ld + (c + home.x);
    DSNX_UNROLL for (short e = 0; e < 8; ++e) q[(e >> 2) * 8 * ld + (e & 3)] = bfloat(f[e]);
}

template <bool TA, bool TB>
inline void mma_16x32(thread frag<float>& lo, thread frag<float>& hi,
                      thread const frag<bfloat>& a, thread const frag<bfloat>& b0,
                      thread const frag<bfloat>& b1) {
    constexpr auto shape = matmul2d_descriptor(
        16, 32, 16, TA, TB, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>,
        metal::remove_addrspace_t<decltype(right)>, float>();
    DSNX_UNROLL for (short e = 0; e < 8; ++e) {
        left[e] = a[e];
        right[e] = b0[e];
        right[8 + e] = b1[e];
        acc[e] = lo[e];
        acc[8 + e] = hi[e];
    }
    op.run(left, right, acc);
    DSNX_UNROLL for (short e = 0; e < 8; ++e) {
        lo[e] = acc[e];
        hi[e] = acc[8 + e];
    }
}

/* Slice 164: K=32 variant of the 16x32 tile (concatenating two K=16 operand halves). The
 * single-simdgroup 16x32x16 op runs at 92 TOPS on the M5 bf16 tensor units, 16x32x32 at 124
 * (row bench tools/bench164.mm, micro shape sweep), and it halves the per-block MMA chain. */
template <bool TA, bool TB>
inline void mma_16x32_32(thread frag<float>& lo, thread frag<float>& hi,
                         thread const frag<bfloat>& a0, thread const frag<bfloat>& a1,
                         thread const frag<bfloat>& b00, thread const frag<bfloat>& b01,
                         thread const frag<bfloat>& b10, thread const frag<bfloat>& b11) {
    constexpr auto shape = matmul2d_descriptor(
        16, 32, 32, TA, TB, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<shape, execution_simdgroup> op;
    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(left)>,
        metal::remove_addrspace_t<decltype(right)>, float>();
    DSNX_UNROLL for (short e = 0; e < 8; ++e) {
        left[e] = a0[e];
        left[8 + e] = a1[e];
        right[e] = b00[e];
        right[8 + e] = b01[e];
        right[16 + e] = b10[e];
        right[24 + e] = b11[e];
        acc[e] = lo[e];
        acc[8 + e] = hi[e];
    }
    op.run(left, right, acc);
    DSNX_UNROLL for (short e = 0; e < 8; ++e) {
        lo[e] = acc[e];
        hi[e] = acc[8 + e];
    }
}

inline float row_max(float v) {
    v = max(v, simd_shuffle_xor(v, ushort(1)));
    return max(v, simd_shuffle_xor(v, ushort(8)));
}
inline float row_sum(float v) {
    v += simd_shuffle_xor(v, ushort(1));
    return v + simd_shuffle_xor(v, ushort(8));
}

/* E4M3 code to float without the threadgroup table: the same values as ds_e4m3, which a lookup
 * in e4[] cost a bank-conflicted threadgroup load per element (128 of the 29.45 ms tile bench at
 * the 22k chunk shape, slice 128). */
inline float e4a(uint b) {
    const uint s = (b & 0x80u) << 24;
    const uint e = (b >> 3) & 0xfu, m = b & 0x7u;
    if (b == 0x7fu || b == 0xffu) return as_type<float>(s | 0x7fc00000u);
    if (e == 0u) return as_type<float>(as_type<uint>((float)m * 0x1p-9f) | s);
    return as_type<float>(s | ((e + 120u) << 23) | (m << 20));
}

/* Slice 128 (KC): the E4M3 codes decoded in arithmetic, no threadgroup table. */
template <bool LF8>
inline bfloat4 load_key4k(const device bfloat* wc_bf, const device uchar* cc8,
                          const device bfloat* cc_bf, uint koff, int kmode, int dim) {
    if (kmode < 0) return bfloat4(bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f));
    if (kmode == 0) {
        return *reinterpret_cast<const device bfloat4*>(wc_bf + koff + dim);
    }
    if (LF8) {
        const float ksc = e4a(cc8[koff + 512 + (dim >> 4)]);
        const device uchar* p = cc8 + koff + dim;
        return bfloat4(bfloat(e4a(p[0]) * ksc), bfloat(e4a(p[1]) * ksc),
                       bfloat(e4a(p[2]) * ksc), bfloat(e4a(p[3]) * ksc));
    }
    return *reinterpret_cast<const device bfloat4*>(cc_bf + koff + dim);
}

/* Slice 136: the pre-widened bf16 key cache (kw): the selected compressed entries are decoded
 * once a call into kw, so the inner QK loop does one 8-byte load a key instead of four byte
 * loads, a scale byte and five e4a decodes (bit-identical; row bench 128's 18.6 ms -> 12.1 ms).
 * The bound is the call's block-table pitch ncbt, the widest selection list the batch holds. */
inline bfloat4 load_key4w(const device bfloat* kw, const device bfloat* wc_bf,
                          uint kslot, uint koff, int kmode, int dim) {
    if (kmode < 0) return bfloat4(bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f));
    if (kmode == 0) return *reinterpret_cast<const device bfloat4*>(wc_bf + koff + dim);
    return *reinterpret_cast<const device bfloat4*>(kw + (ulong)kslot * 512ul + (ulong)dim);
}

/* Slice 99's decode through the e4 table (RADIANCE_ATTN_KC=0). */
template <bool LF8>
inline bfloat4 load_key4(const device bfloat* wc_bf, const device uchar* cc8,
                         const device bfloat* cc_bf, uint koff, int kmode, int dim,
                         threadgroup float* e4) {
    if (kmode < 0) return bfloat4(bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f));
    if (kmode == 0) {
        return *reinterpret_cast<const device bfloat4*>(wc_bf + koff + dim);
    }
    if (LF8) {
        const float ksc = e4[cc8[koff + 512 + (dim >> 4)]];
        const device uchar* p = cc8 + koff + dim;
        return bfloat4(bfloat(e4[p[0]] * ksc), bfloat(e4[p[1]] * ksc),
                       bfloat(e4[p[2]] * ksc), bfloat(e4[p[3]] * ksc));
    }
    return *reinterpret_cast<const device bfloat4*>(cc_bf + koff + dim);
}

/* P2=false: slice 147's single-pass bf16 PV (p1 only, no residual p2 MMA; numerics drift).
 * PN=false: slice 136's [s][lane][i] partial layout (the base arm and layout rollback). */
template <bool LF8, bool KC, bool WIDE = false, bool P2 = true, bool PN = true, bool K32 = false>
inline void ds_attn_sparse_sink_nax_impl(device const ushort* q, device const ushort* wc,
    device const int* wbt, device const int* wused, device const ushort* cc,
    device const int* cbt, device const int* sel, device const int* pos,
    device const int* cu, device const float* sink, device ushort* out,
    constant DsAttnA* a, uint2 tg, uint s, uint lane,
    threadgroup float* partial, threadgroup int* kmode, threadgroup uint* koff,
    threadgroup float* e4, const device bfloat* kw, threadgroup uint* kslot) {
    using namespace ds_nax;
    const uint mrow = tg.y;
    const uint h0 = tg.x * 16u;
    if (mrow >= (uint)a->M) return;
    const long lm = (long)mrow;
    const int sq = ds_seq_of_row(cu, a->cs, a->S, lm);
    const long p = pos[lm * a->ps];
    long lr = (long)cu[(long)(sq + 1) * a->cs] - 1;
    lr = lr < 0 ? 0 : (lr >= a->M ? a->M - 1 : lr);
    const long first = pos[lr * a->ps] + 1 - (long)wused[(long)sq * a->wus];
    frag<float> acc[4][2];
    float m[2], l[2];
    if (!KC) {
        for (int i = (int)(s * 32u + lane); i < 256; i += 128) e4[i] = ds_e4m3(i);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const device bfloat* qb = reinterpret_cast<const device bfloat*>(q);
    const device bfloat* wb = reinterpret_cast<const device bfloat*>(wc);
    const device uchar* cc8 = reinterpret_cast<const device uchar*>(cc);
    const device bfloat* cb = reinterpret_cast<const device bfloat*>(cc);
    // Q pointer per sgroup: lm row, h0 heads, s-group dim slice.
    const device bfloat* qbase = qb + (ulong)lm * a->qr + (long)h0 * 512ul + (int)s * 128;
    const short2 home = frag_home(ushort(lane));
    frag<bfloat> qf[8];
    DSNX_UNROLL for (short t = 0; t < 8; ++t) {
        frag_get_q(qf[t], qbase, 512, 16 * t, home);
    }
    DSNX_UNROLL for (short c = 0; c < 4; ++c) acc[c][0] = acc[c][1] = frag<float>(0.0f);
    m[0] = m[1] = -3.4028234663852886e38f;
    l[0] = l[1] = 0.0f;
    const int nk = a->nk, win = a->win;
    const int d0 = int(s) * 128;
    for (int j0 = 0; j0 < nk; j0 += 32) {
        if (s == 0u) {
            const int j = j0 + int(lane);
            int mode = -1;
            uint o = 0;
            uint kc = 0;
            if (j < nk) {
                if (j < win) {
                    const long jj = p - win + 1 + j;
                    const long r = jj - first;
                    if (jj >= 0 && r >= 0 && r / a->bs < a->nwbt) {
                        const long blk = wbt[(long)sq * a->wbtr + (r / a->bs) * a->wbtc];
                        if (blk >= 0 && blk < a->nwblk) {
                            mode = 0; o = (uint)((blk * a->bs + r % a->bs) * 512L);
                        }
                    }
                } else if (a->comp) {
                    const long c = sel[lm * a->selr + (long)(j - win) * a->selc];
                    if (c >= 0) {
                        const long col = (c * a->ratio) / a->cbs;
                        if (col < a->ncbt) {
                            const long blk = cbt[(long)sq * a->cbtr + col * a->cbtc];
                            if (blk >= 0 && blk < a->ncblk) {
                                mode = 1;
                                kc = (uint)c;
                                o = (uint)((blk * a->cbs + (c * a->ratio) % a->cbs) * (long)a->cslot);
                            }
                        }
                    }
                }
            }
            kmode[lane] = mode;
            koff[lane] = o;
            if (WIDE) kslot[lane] = kc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        /* An all-invalid 32-key block (index_topk fills a row's sel tail with -1) scores -inf for
         * every key: p = 0, m and l unchanged, no acc rescale, so skipping it is bit-identical. */
        if (KC && simd_all(kmode[lane] < 0)) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        frag<float> lo_s = frag<float>(0.0f), hi_s = frag<float>(0.0f);
        /* KC (slice 128): the 32 keys' 128-dim slice decoded once per block, not again for PV.
         * The QK read is dim 16t + home.x..+3, key home.y + 8j; PV reads dim 32c(+16) and key
         * 16kb + home.y (+8) = tkey[2c + {0,1}][2kb + {0,1}], so the two passes hold the same
         * values and PV's loads drop (bit-identical output). */
        bfloat4 tkey[8][4];
        /* Slice 164: the K=32 path reads its four keys' descriptors once a block into registers
         * (each lane only touches keys home.y + {0, 8, 16, 24}) instead of three shared loads a
         * load_key4w call. */
        int km4[4] = {-1, -1, -1, -1};
        uint ko4[4] = {0, 0, 0, 0}, ks4[4] = {0, 0, 0, 0};
        if constexpr (K32) {
            const int kk[4] = {int(home.y), 8 + int(home.y), 16 + int(home.y), 24 + int(home.y)};
            DSNX_UNROLL for (short j = 0; j < 4; ++j) {
                km4[j] = kmode[kk[j]];
                ko4[j] = koff[kk[j]];
                if (WIDE) ks4[j] = kslot[kk[j]];
            }
        }
        DSNX_UNROLL for (short t = 0; t < 8; ++t) {
            const int dim = d0 + int(home.x) + 16 * t;
            const int k0 = int(home.y), k1 = 8 + int(home.y), k2 = 16 + int(home.y), k3 = 24 + int(home.y);
            bfloat4 a0, a1, a2, a3;
            if (WIDE) {
                if constexpr (K32) {
                    a0 = load_key4w(kw, wb, ks4[0], ko4[0], km4[0], dim);
                    a1 = load_key4w(kw, wb, ks4[1], ko4[1], km4[1], dim);
                    a2 = load_key4w(kw, wb, ks4[2], ko4[2], km4[2], dim);
                    a3 = load_key4w(kw, wb, ks4[3], ko4[3], km4[3], dim);
                } else {
                    a0 = load_key4w(kw, wb, kslot[k0], koff[k0], kmode[k0], dim);
                    a1 = load_key4w(kw, wb, kslot[k1], koff[k1], kmode[k1], dim);
                    a2 = load_key4w(kw, wb, kslot[k2], koff[k2], kmode[k2], dim);
                    a3 = load_key4w(kw, wb, kslot[k3], koff[k3], kmode[k3], dim);
                }
                tkey[t][0] = a0; tkey[t][1] = a1; tkey[t][2] = a2; tkey[t][3] = a3;
            } else if (KC) {
                a0 = load_key4k<LF8>(wb, cc8, cb, koff[k0], kmode[k0], dim);
                a1 = load_key4k<LF8>(wb, cc8, cb, koff[k1], kmode[k1], dim);
                a2 = load_key4k<LF8>(wb, cc8, cb, koff[k2], kmode[k2], dim);
                a3 = load_key4k<LF8>(wb, cc8, cb, koff[k3], kmode[k3], dim);
                tkey[t][0] = a0; tkey[t][1] = a1; tkey[t][2] = a2; tkey[t][3] = a3;
            } else {
                a0 = load_key4<LF8>(wb, cc8, cb, koff[k0], kmode[k0], dim, e4);
                a1 = load_key4<LF8>(wb, cc8, cb, koff[k1], kmode[k1], dim, e4);
                a2 = load_key4<LF8>(wb, cc8, cb, koff[k2], kmode[k2], dim, e4);
                a3 = load_key4<LF8>(wb, cc8, cb, koff[k3], kmode[k3], dim, e4);
            }
            if constexpr (!K32) {
                const frag<bfloat> b0 = frag<bfloat>(a0, a1);
                const frag<bfloat> b1 = frag<bfloat>(a2, a3);
                mma_16x32<false, true>(lo_s, hi_s, qf[t], b0, b1);
            }
        }
        if constexpr (K32) {
            DSNX_UNROLL for (short q = 0; q < 4; ++q) {
                const short t0 = 2 * q;
                mma_16x32_32<false, true>(lo_s, hi_s, qf[t0], qf[t0 + 1],
                    frag<bfloat>(tkey[t0][0], tkey[t0][1]), frag<bfloat>(tkey[t0][2], tkey[t0][3]),
                    frag<bfloat>(tkey[t0 + 1][0], tkey[t0 + 1][1]),
                    frag<bfloat>(tkey[t0 + 1][2], tkey[t0 + 1][3]));
            }
        }
        /* Slice 147: partial layout [i][sgroup][lane], so 32 lanes hit 32 distinct banks on both
         * the stores and the reduction reads (was [s][lane][i]: a 16-float lane stride = 2 banks). */
        DSNX_UNROLL for (short e = 0; e < 8; ++e) {
            if (PN) {
                partial[((int)e * 4 + (int)s) * 32 + (int)lane] = lo_s[e];
                partial[((8 + (int)e) * 4 + (int)s) * 32 + (int)lane] = hi_s[e];
            } else {
                partial[((int)s * 32 + (int)lane) * 16 + (int)e] = lo_s[e];
                partial[((int)s * 32 + (int)lane) * 16 + 8 + (int)e] = hi_s[e];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        /* Slice 147: the lane's 8 key-validity bits are read once (the 16 sc entries repeat the 4
         * columns home.x+0..3 and 16+home.x+0..3), not 16 threadgroup kmode loads. */
        uint vm = 0u;
        DSNX_UNROLL for (short j = 0; j < 4; ++j) {
            if (kmode[int(home.x) + j] >= 0) vm |= 1u << j;
            if (kmode[16 + int(home.x) + j] >= 0) vm |= 1u << (4 + j);
        }
        float sc[16];
        DSNX_UNROLL for (short i = 0; i < 16; ++i) {
            const int li = PN ? (((int)i * 4) * 32 + (int)lane) : ((int)lane * 16 + (int)i);
            const float v = PN ? ((partial[li] + partial[li + 32]) +
                                 partial[li + 64]) + partial[li + 96] : ((partial[li] + partial[32 * 16 + li]) +
                                 partial[64 * 16 + li]) + partial[96 * 16 + li];
            const int b = (i < 8 ? 0 : 4) + (i & 3);
            sc[i] = ((vm >> b) & 1u) ? (v * a->scale) : -3.4028234663852886e38f;
        }
        float factor[2];
        DSNX_UNROLL for (short h = 0; h < 2; ++h) {
            float bmax = -3.4028234663852886e38f;
            DSNX_UNROLL for (short i = 0; i < 4; ++i) bmax = max(bmax, max(sc[4 * h + i], sc[8 + 4 * h + i]));
            const float new_max = max(m[h], row_max(bmax));
            factor[h] = (m[h] > -3.4028234663852886e38f) ? precise::exp(m[h] - new_max) : 0.0f;
            m[h] = new_max;
        }
        frag<bfloat> p1[2], p2[2];
        float bsum[2] = {0.0f, 0.0f};
        DSNX_UNROLL for (short i = 0; i < 16; ++i) {
            const short e = i & 7, h = e >> 2, kb = (i < 8) ? 0 : 1;
            const float pv = (sc[i] > -3.4028234663852886e38f) ? precise::exp(sc[i] - m[h]) : 0.0f;
            bsum[h] += pv;
            const bfloat b1 = bfloat(pv);
            p1[kb][e] = b1;
            if (P2) p2[kb][e] = bfloat(pv - float(b1));
        }
        DSNX_UNROLL for (short h = 0; h < 2; ++h) l[h] = l[h] * factor[h] + row_sum(bsum[h]);
        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            DSNX_UNROLL for (short c = 0; c < 4; ++c) {
                DSNX_UNROLL for (short e = 0; e < 8; ++e) {
                    acc[c][0][e] *= factor[e >> 2];
                    acc[c][1][e] *= factor[e >> 2];
                }
            }
        }
        if constexpr (K32) {
            DSNX_UNROLL for (short c = 0; c < 4; ++c) {
                const frag<bfloat> v00 = frag<bfloat>(tkey[2 * c][0], tkey[2 * c][1]);
                const frag<bfloat> v01 = frag<bfloat>(tkey[2 * c + 1][0], tkey[2 * c + 1][1]);
                const frag<bfloat> v10 = frag<bfloat>(tkey[2 * c][2], tkey[2 * c][3]);
                const frag<bfloat> v11 = frag<bfloat>(tkey[2 * c + 1][2], tkey[2 * c + 1][3]);
                mma_16x32_32<false, false>(acc[c][0], acc[c][1], p1[0], p1[1], v00, v01, v10, v11);
                if (P2) mma_16x32_32<false, false>(acc[c][0], acc[c][1], p2[0], p2[1], v00, v01, v10, v11);
            }
        } else {
        DSNX_UNROLL for (short kb = 0; kb < 2; ++kb) {
            DSNX_UNROLL for (short c = 0; c < 4; ++c) {
                bfloat4 va0, vb0, va1, vb1;
                if (KC) {
                    va0 = tkey[2 * c][2 * kb];
                    vb0 = tkey[2 * c][2 * kb + 1];
                    va1 = tkey[2 * c + 1][2 * kb];
                    vb1 = tkey[2 * c + 1][2 * kb + 1];
                } else {
                    const int kA = 16 * kb + int(home.y);
                    const int kB = 16 * kb + int(home.y) + 8;
                    const int dim0 = d0 + 32 * c + int(home.x);
                    const int dim1 = dim0 + 16;
                    va0 = load_key4<LF8>(wb, cc8, cb, koff[kA], kmode[kA], dim0, e4);
                    vb0 = load_key4<LF8>(wb, cc8, cb, koff[kB], kmode[kB], dim0, e4);
                    va1 = load_key4<LF8>(wb, cc8, cb, koff[kA], kmode[kA], dim1, e4);
                    vb1 = load_key4<LF8>(wb, cc8, cb, koff[kB], kmode[kB], dim1, e4);
                }
                const frag<bfloat> v0 = frag<bfloat>(va0, vb0);
                const frag<bfloat> v1 = frag<bfloat>(va1, vb1);
                mma_16x32<false, false>(acc[c][0], acc[c][1], p1[kb], v0, v1);
                if (P2) mma_16x32<false, false>(acc[c][0], acc[c][1], p2[kb], v0, v1);
            }
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const device float* sinkp = sink;
    device bfloat* outb = reinterpret_cast<device bfloat*>(out);
    float scale_out[2];
    DSNX_UNROLL for (short h = 0; h < 2; ++h) {
        const float sk = sinkp[(long)(h0 + (uint)home.y + 8u * (uint)h) * a->sks];
        const float top = (sk > m[h]) ? sk : m[h];
        const float af = (m[h] > -3.4028234663852886e38f) ? precise::exp(m[h] - top) : 0.0f;
        const float es = precise::exp(sk - top);
        scale_out[h] = af / fma(l[h], af, es);
    }
    device bfloat* obase = outb + (ulong)lm * a->outr + (long)h0 * 512ul + d0;
    DSNX_UNROLL for (short c = 0; c < 4; ++c) {
        DSNX_UNROLL for (short j = 0; j < 2; ++j) {
            frag<float> o = acc[c][j];
            DSNX_UNROLL for (short e = 0; e < 8; ++e) o[e] *= scale_out[e >> 2];
            frag_put_out(o, obase, 512, 32 * c + 16 * j, home);
        }
    }
}

}  // namespace ds_nax

#define DSNX_KARGS \
    device const ushort* q [[buffer(0)]], device const ushort* wc [[buffer(1)]], \
    device const int* wbt [[buffer(2)]], device const int* wused [[buffer(3)]], \
    device const ushort* cc [[buffer(4)]], device const int* cbt [[buffer(5)]], \
    device const int* sel [[buffer(6)]], device const int* pos [[buffer(7)]], \
    device const int* cu [[buffer(8)]], device const float* sink [[buffer(9)]], \
    device ushort* out [[buffer(10)]], constant DsAttnA* a [[buffer(11)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint s [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]
/* KC=false keeps slice 99's two key reads (the rollback and the A/B, RADIANCE_ATTN_KC=0). */
[[kernel, max_total_threads_per_threadgroup(128)]] void ds_attn_sparse_sink_nax_lf8(DSNX_KARGS) {
    threadgroup float partial[4][32][16];
    threadgroup int kmode[32];
    threadgroup uint koff[32];
    threadgroup float e4[1];
    ds_nax::ds_attn_sparse_sink_nax_impl<true, true>(q, wc, wbt, wused, cc, cbt, sel, pos, cu, sink, out, a, tg, s,
                                                      lane, &partial[0][0][0], kmode, koff, e4, nullptr, nullptr);
}
[[kernel, max_total_threads_per_threadgroup(128)]] void ds_attn_sparse_sink_nax_lf8_old(DSNX_KARGS) {
    threadgroup float partial[4][32][16];
    threadgroup int kmode[32];
    threadgroup uint koff[32];
    threadgroup float e4[256];
    ds_nax::ds_attn_sparse_sink_nax_impl<true, false>(q, wc, wbt, wused, cc, cbt, sel, pos, cu, sink, out, a, tg, s,
                                                       lane, &partial[0][0][0], kmode, koff, e4, nullptr, nullptr);
}
[[kernel, max_total_threads_per_threadgroup(128)]] void ds_attn_sparse_sink_nax_bf(DSNX_KARGS) {
    threadgroup float partial[4][32][16];
    threadgroup int kmode[32];
    threadgroup uint koff[32];
    threadgroup float e4[1];
    ds_nax::ds_attn_sparse_sink_nax_impl<false, true>(q, wc, wbt, wused, cc, cbt, sel, pos, cu, sink, out, a, tg,
                                                       s, lane, &partial[0][0][0], kmode, koff, e4, nullptr, nullptr);
}
/* Slice 136: the widened-key-cache kernel (kw at buffer 11) and the per-call widener it reads. */
#define DSNX_KARGS_W \
    device const ushort* q [[buffer(0)]], device const ushort* wc [[buffer(1)]], \
    device const int* wbt [[buffer(2)]], device const int* wused [[buffer(3)]], \
    device const ushort* cc [[buffer(4)]], device const int* cbt [[buffer(5)]], \
    device const int* sel [[buffer(6)]], device const int* pos [[buffer(7)]], \
    device const int* cu [[buffer(8)]], device const float* sink [[buffer(9)]], \
    device ushort* out [[buffer(10)]], device const bfloat* kw [[buffer(11)]], \
    constant DsAttnA* a [[buffer(12)]], \
    uint2 tg [[threadgroup_position_in_grid]], uint s [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]]
[[kernel, max_total_threads_per_threadgroup(128)]] void ds_attn_sparse_sink_nax_lf8_w(DSNX_KARGS_W) {
    threadgroup float partial[4][32][16];
    threadgroup int kmode[32];
    threadgroup uint koff[32];
    threadgroup uint kslot[32];
    threadgroup float e4[1];
    ds_nax::ds_attn_sparse_sink_nax_impl<true, true, true>(q, wc, wbt, wused, cc, cbt, sel, pos, cu, sink, out,
        a, tg, s, lane, &partial[0][0][0], kmode, koff, e4, kw, kslot);
}
/* Slice 147: the same wide kernel with a single-pass bf16 PV (P2=false; no residual MMA), the
 * chunk-shape lever: PV MMA count halves (16 -> 8 a block), bit-for-bit differs by PV rounding. */
[[kernel, max_total_threads_per_threadgroup(128)]] void ds_attn_sparse_sink_nax_lf8_ws(DSNX_KARGS_W) {
    threadgroup float partial[4][32][16];
    threadgroup int kmode[32];
    threadgroup uint koff[32];
    threadgroup uint kslot[32];
    threadgroup float e4[1];
    ds_nax::ds_attn_sparse_sink_nax_impl<true, true, true, false, true, true>(q, wc, wbt, wused, cc, cbt, sel, pos, cu,
        sink, out, a, tg, s, lane, &partial[0][0][0], kmode, koff, e4, kw, kslot);
}
/* Slice 164 rollback/A-B arm (RADIANCE_ATTN_K32=0): the slice-147 K=16 kernel. */
[[kernel, max_total_threads_per_threadgroup(128)]] void ds_attn_sparse_sink_nax_lf8_ws16(DSNX_KARGS_W) {
    threadgroup float partial[4][32][16];
    threadgroup int kmode[32];
    threadgroup uint koff[32];
    threadgroup uint kslot[32];
    threadgroup float e4[1];
    ds_nax::ds_attn_sparse_sink_nax_impl<true, true, true, false, true, false>(q, wc, wbt, wused, cc, cbt, sel, pos, cu,
        sink, out, a, tg, s, lane, &partial[0][0][0], kmode, koff, e4, kw, kslot);
}
/* Slice 147 A/B arm + rollback: slice 136's exact numerics (p1+p2 PV) and its old partial layout,
 * the RADIANCE_ATTN_WS=0 path. */
[[kernel, max_total_threads_per_threadgroup(128)]] void ds_attn_sparse_sink_nax_lf8_wb(DSNX_KARGS_W) {
    threadgroup float partial[4][32][16];
    threadgroup int kmode[32];
    threadgroup uint koff[32];
    threadgroup uint kslot[32];
    threadgroup float e4[1];
    ds_nax::ds_attn_sparse_sink_nax_impl<true, true, true, true, false>(q, wc, wbt, wused, cc, cbt, sel, pos, cu,
        sink, out, a, tg, s, lane, &partial[0][0][0], kmode, koff, e4, kw, kslot);
}
/* One threadgroup a logical selection slot c (S == 1): widen its compressed entry to bf16. */
[[kernel, max_total_threads_per_threadgroup(128)]] void ds_attn_widen_lf8(
    device const ushort* cc [[buffer(0)]], device const int* cbt [[buffer(1)]],
    device bfloat* kw [[buffer(2)]], constant DsAttnA* a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    using namespace ds_nax;
    const uint c = tg;
    const int col = (int)(((long)c * a->ratio) / a->cbs);
    const long blk = (col >= 0 && col < a->ncbt) ? (long)cbt[(long)col * a->cbtc] : -1;
    const int dim = (int)lane * 4;
    bfloat4 v = bfloat4(bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f));
    if (blk >= 0 && blk < a->ncblk) {
        const uint koff = (uint)((blk * a->cbs + ((long)c * a->ratio) % a->cbs) * (long)a->cslot);
        const device uchar* cc8 = reinterpret_cast<const device uchar*>(cc);
        const float ksc = e4a(cc8[koff + 512 + (dim >> 4)]);
        const device uchar* p = cc8 + koff + dim;
        v = bfloat4(bfloat(e4a(p[0]) * ksc), bfloat(e4a(p[1]) * ksc),
                    bfloat(e4a(p[2]) * ksc), bfloat(e4a(p[3]) * ksc));
    }
    *reinterpret_cast<device bfloat4*>(kw + (ulong)c * 512ul + (ulong)dim) = v;
}
#undef DSNX_KARGS_W
#undef DSNX_KARGS
#endif

/* ---- slice 123: Mistral/NemoChonk rows (mqa_attn_sparse h256, ple_conv, gdp_chunk, relu2_clamped) */
static inline bool ds_finite_f(float x) { return (x - x == 0.0f) && (x == x); }

/* mqa_attn_sparse head_dim 256: one warp a (row, head); lane L owns dims 8L..8L+7. */
struct DsMqaA {
    long q_r, q_h, o_r, o_h, oq_r, oq_h, os_r, os_h, kv_p, kv_t, sl_r, sl_c, ln_s;
    int M, heads, bs, max_sel, max_slots, oq_g;
    float scale;
};

template <bool FP8>
static inline void ds_mqa_h256_body(device const ushort* q, device const uchar* kv,
                                    device const int* slots, device const int* len,
                                    device ushort* out, device char* oq, device float* os,
                                    constant DsMqaA* a, uint2 wg, uint tid,
                                    threadgroup float* e4) {
    const int r = (int)wg.x, h = (int)wg.y;
    if (r >= a->M || h >= a->heads) return;
    const int lane = (int)tid;
    const int d0 = lane * 8;
    const long qb = (long)r * a->q_r + (long)h * a->q_h + d0;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = ds_bf(q[qb + i]);

    const long live = (long)len[(long)r * a->ln_s];
    const long sl_r = a->sl_r, sl_c = a->sl_c;
    const int max_sel = a->max_sel, max_slots = a->max_slots, bs = a->bs;
    const long kv_p = a->kv_p, kv_t = a->kv_t;
    const int kb_grp = d0 >> 7;

    float m = -INFINITY, l = 0.0f;
    float o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = 0.0f;
    for (long k = 0; k < live && k < max_sel; ++k) {
        const int sl = slots[(long)r * sl_r + k * sl_c];
        if (sl < 0 || sl >= max_slots) continue;
        const long kb = (long)(sl / bs) * kv_p + (long)(sl % bs) * kv_t;
        const device uchar* kp = kv + kb;
        float dot = 0.0f;
        float sk = 1.0f;
        if (FP8) {
            sk = as_type<float>(*((const device uint*)(kp + 512 + 4 * kb_grp)));
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = dot + qv[i] * (e4[kp[d0 + i]] * sk);
        } else {
            const device ushort* krow = (const device ushort*)kp;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = dot + qv[i] * ds_bf(krow[d0 + i]);
        }
        float sd = simd_sum(dot) * a->scale;
        if (sd > m) {
            const float c = (m == -INFINITY || sd == -INFINITY) ? 0.0f : precise::exp(m - sd);
            l *= c;
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] *= c;
            m = sd;
        }
        const float p = (m == -INFINITY) ? 0.0f : ((sd == m) ? 1.0f : precise::exp(sd - m));
        const float pb = ds_round_bf16(p);
        l += p;
        if (FP8) {
            const float sv = as_type<float>(*((const device uint*)(kp + 520 + 4 * kb_grp)));
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = o[i] + pb * (e4[kp[256 + d0 + i]] * sv);
        } else {
            const device ushort* krow = (const device ushort*)kp;
#pragma unroll
            for (int i = 0; i < 8; ++i) o[i] = o[i] + pb * ds_bf(krow[256 + d0 + i]);
        }
    }
    float ob[8];
    if (l == 0.0f) {
#pragma unroll
        for (int i = 0; i < 8; ++i) ob[i] = 0.0f;
    } else {
        const float inv = 1.0f / l;
#pragma unroll
        for (int i = 0; i < 8; ++i) ob[i] = ds_round_bf16(o[i] * inv);
    }
    const long obase = (long)r * a->o_r + (long)h * a->o_h + d0;
#pragma unroll
    for (int i = 0; i < 8; ++i) out[obase + i] = ds_bf16(ob[i]);

    if (a->oq_g != 0) {
        /* 128-wide unnormalised FWHT: 8 within the lane, 4 lanes bits 1..8 (lanes 0-15 / 16-31). */
#pragma unroll
        for (int hh = 1; hh < 8; hh <<= 1)
            for (int i = 0; i < 8; i += 2 * hh)
                for (int j = i; j < i + hh; ++j) {
                    const float aa = ob[j], bb = ob[j + hh];
                    ob[j] = aa + bb;
                    ob[j + hh] = aa - bb;
                }
#pragma unroll
        for (int x = 1; x <= 8; x <<= 1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float peer = simd_shuffle_xor(ob[i], (ushort)x);
                ob[i] = ((lane & x) == 0) ? (ob[i] + peer) : (peer - ob[i]);
            }
        }
        float am = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float av = fabs(ob[i]);
            if (av > am) am = av;
        }
        const bool g128 = (a->oq_g == 128);
        if (g128) {
#pragma unroll
            for (int x = 1; x <= 8; x <<= 1) {
                const float peer = simd_shuffle_xor(am, (ushort)x);
                if (peer > am) am = peer;
            }
        } else {
#pragma unroll
            for (int x = 1; x <= 16; x <<= 1) {
                const float peer = simd_shuffle_xor(am, (ushort)x);
                if (peer > am) am = peer;
            }
        }
        float scl = (am > 0.0f) ? am * (1.0f / 127.0f) : 1.0f;
        float invs = (scl > 0.0f && ds_finite_f(scl)) ? 1.0f / scl : 0.0f;
        if (!ds_finite_f(invs)) { scl = 1.0f; invs = 0.0f; }
        const long oqb = (long)r * a->oq_r + (long)h * a->oq_h + d0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float c = ob[i] * invs;
            if (c > 127.0f) c = 127.0f;
            if (c < -127.0f) c = -127.0f;
            int cv = (c == c) ? (int)rint(c) : 0;
            if (cv > 127) cv = 127;
            if (cv < -127) cv = -127;
            oq[oqb + i] = (char)cv;
        }
        const int gi = g128 ? (lane >> 4) : 0;
        if ((lane & 15) == 0)
            os[(long)r * a->os_r + (long)h * a->os_h + gi] = scl;
    }
}

[[kernel]] void ds_mqa_sparse_h256_bf16(device const ushort* q [[buffer(0)]], device const ushort* kv [[buffer(1)]],
                                        device const int* slots [[buffer(2)]], device const int* len [[buffer(3)]],
                                        device ushort* out [[buffer(4)]], device char* oq [[buffer(5)]],
                                        device float* os [[buffer(6)]], constant DsMqaA* a [[buffer(7)]],
                                        uint2 wg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float e4[1];
    ds_mqa_h256_body<false>(q, (const device uchar*)kv, slots, len, out, oq, os, a, wg, tid, e4);
}

[[kernel]] void ds_mqa_sparse_h256_fp8ds(device const ushort* q [[buffer(0)]], device const uchar* kv [[buffer(1)]],
                                         device const int* slots [[buffer(2)]], device const int* len [[buffer(3)]],
                                         device ushort* out [[buffer(4)]], device char* oq [[buffer(5)]],
                                         device float* os [[buffer(6)]], constant DsMqaA* a [[buffer(7)]],
                                         uint2 wg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float e4[256];
    for (int i = (int)tid; i < 256; i += 32) e4[i] = ds_e4m3((uint)i);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ds_mqa_h256_body<true>(q, kv, slots, len, out, oq, os, a, wg, tid, e4);
}

/* ple_conv: dilated depthwise causal conv + silu (+ optional resid), one thread a (seq, channel). */
struct DsConvA {
    long xld, yld, rld, wrow, wcol, cs_slot, cs_ch, cs_tok, cus, sidx_s, hini_s, nacc_s;
    int n, wid, dil, hist, N, slen_state, has_res, has_sidx, has_hini, has_nacc, has_cs, pad;
};

[[kernel]] void ds_ple_conv_bf16(device const ushort* x [[buffer(0)]], device const ushort* w [[buffer(1)]],
                                 device ushort* cs [[buffer(2)]], device const int* cu [[buffer(3)]],
                                 device const ushort* resid [[buffer(4)]], device const int* sidx [[buffer(5)]],
                                 device const int* hini [[buffer(6)]], device const int* nacc [[buffer(7)]],
                                 device ushort* y [[buffer(8)]], constant DsConvA* a [[buffer(9)]],
                                 uint gid [[thread_position_in_grid]]) {
    const int s = (int)(gid / (uint)a->n);
    const int c = (int)(gid - (uint)s * (uint)a->n);
    if (s >= a->N) return;
    const int bos = cu[(long)s * a->cus], eot = cu[(long)(s + 1) * a->cus];
    const int slen = eot - bos;
    if (slen <= 0) return;
    const int slot = a->has_sidx ? sidx[(long)s * a->sidx_s] : s;
    if (slot < 0) return;
    const bool warm = !a->has_hini || hini[(long)s * a->hini_s] != 0;
    const int off = a->has_nacc ? nacc[(long)s * a->nacc_s] - 1 : 0;
    const int wid = a->wid, dil = a->dil, hist = a->hist;
    const long base = (long)slot * a->cs_slot + (long)c * a->cs_ch;
    float win[16];
    for (int i = 0; i < hist; ++i)
        win[i] = (warm && a->has_cs) ? ds_bf(cs[base + (long)(off + i) * a->cs_tok]) : 0.0f;
    float tap[8];
    for (int j = 0; j < wid; ++j) tap[j] = ds_bf(w[(long)c * a->wrow + (long)j * a->wcol]);
    const long xld = a->xld, yld = a->yld, rld = a->rld;
    for (int t = 0; t < slen; ++t) {
        float acc = 0.0f;
        for (int j = 0; j < wid; ++j) {
            const int src = t - hist + j * dil;
            const float v = (src >= 0) ? ds_bf(x[(long)(bos + src) * xld + c]) : win[src + hist];
            acc = acc + v * tap[j];
        }
        const float act = acc * (1.0f / (1.0f + precise::exp(-acc)));
        const float r = a->has_res ? ds_bf(resid[(long)(bos + t) * rld + c]) : 0.0f;
        y[(long)(bos + t) * yld + c] = ds_bf16(r + act);
    }
    if (a->has_cs && hist > 0) {
        if (a->has_nacc) {
            for (int i = 0; i + 1 < hist; ++i)
                cs[base + (long)i * a->cs_tok] = ds_bf16(win[i + 1]);
            for (int t = 0; t < slen; ++t)
                cs[base + (long)(hist - 1 + t) * a->cs_tok] =
                    ds_bf16(ds_bf(x[(long)(bos + t) * xld + c]));
        } else {
            float keep[16];
            for (int i = 0; i < hist; ++i) {
                const int src = slen - hist + i;
                keep[i] = src >= 0 ? ds_bf(x[(long)(bos + src) * xld + c]) : win[src + hist];
            }
            for (int i = 0; i < hist; ++i) cs[base + (long)i * a->cs_tok] = ds_bf16(keep[i]);
        }
    }
}

/* gdp_chunk: the gated DeltaProduct recurrence over a sequence, one threadgroup a (seq, head),
 * 8 lanes a head_v row with 16 state columns in registers. */
struct DsGdpA {
    long qp, kp, vp, ap, bp, op, ss0, ss1, is0, is1;
    int H, K, V, N, slots, hh, hi, pad, rpg;
    float scale, eps, lower;
};

[[kernel]] void ds_gdp_chunk_bf16(device const ushort* q [[buffer(0)]], device const ushort* k [[buffer(1)]],
                                  device const ushort* v [[buffer(2)]], device const ushort* ga [[buffer(3)]],
                                  device const ushort* gb [[buffer(4)]], device const float* alog [[buffer(5)]],
                                  device const float* dtb [[buffer(6)]], device float* st [[buffer(7)]],
                                  device const int* idx [[buffer(8)]], device const int* cu [[buffer(9)]],
                                  device const int* hini [[buffer(10)]], device ushort* o [[buffer(11)]],
                                  constant DsGdpA* a [[buffer(12)]],
                                  uint2 wg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const int h = (int)wg.x % a->H, s = (int)wg.y, rb = (int)wg.x / a->H;
    if (h >= a->H || s >= a->N) return;
    const int V = a->V, K = a->K, hh = a->hh;
    const int row = rb * a->rpg + ((int)tid >> 3), sub = (int)tid & 7, d0 = sub * 16;
    const int bos = cu[s], eot = cu[s + 1];
    threadgroup float sh[128];
    float S[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) S[i] = 0.0f;
    const long sl = (long)s * a->is0;
    const int slot = idx[sl];
    if (bos < eot && slot >= 0 && slot < a->slots) {
        const bool warm = a->hi == 0 || hini[s] != 0;
        const long sb = (long)slot * a->ss0 + (long)h * a->ss1 + (long)row * K + d0;
        if (warm) {
#pragma unroll
            for (int i = 0; i < 16; ++i) S[i] = st[sb + i];
        }
        for (int t = bos; t < eot; ++t) {
            const float av = ds_bf(ga[(long)t * a->ap + (long)h]);
            const float x = av + dtb[h];
            float sp;
            if (x > 20.0f) sp = x;
            else if (x > 0.0f) sp = x + precise::log(1.0f + precise::exp(-x));
            else sp = precise::log(1.0f + precise::exp(x));
            float dec = -precise::exp(alog[h]) * sp;
            if (dec < a->lower) dec = a->lower;
            const float alpha = precise::exp(dec);
#pragma unroll
            for (int i = 0; i < 16; ++i) S[i] *= alpha;
            for (int j = 0; j < hh; ++j) {
                for (uint i = tid; i < 128u; i += (uint)(a->rpg * 8))
                    sh[i] = ds_bf(k[(long)t * a->kp + (long)(h * hh + j) * K + (long)i]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float kv[16];
                float ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) { kv[i] = sh[d0 + i]; ss = ss + kv[i] * kv[i]; }
                ss = ss + simd_shuffle_xor(ss, (ushort)4);
                ss = ss + simd_shuffle_xor(ss, (ushort)2);
                ss = ss + simd_shuffle_xor(ss, (ushort)1);
                const float rk = 1.0f / precise::sqrt(ss + a->eps);
#pragma unroll
                for (int i = 0; i < 16; ++i) kv[i] *= rk;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) dot = dot + S[i] * kv[i];
                dot = dot + simd_shuffle_xor(dot, (ushort)4);
                dot = dot + simd_shuffle_xor(dot, (ushort)2);
                dot = dot + simd_shuffle_xor(dot, (ushort)1);
                const float bv = ds_bf(gb[(long)t * a->bp + (long)(h * hh + j)]);
                const float bt = 1.0f / (1.0f + precise::exp(-bv));
                const float ve = ds_bf(v[(long)t * a->vp + (long)(h * hh + j) * V + row]);
                const float u = bt * (ve - dot);
#pragma unroll
                for (int i = 0; i < 16; ++i) S[i] = S[i] + u * kv[i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint i = tid; i < 128u; i += (uint)(a->rpg * 8))
                sh[i] = ds_bf(q[(long)t * a->qp + (long)h * K + (long)i]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float qn[16];
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) { qn[i] = sh[d0 + i]; ss = ss + qn[i] * qn[i]; }
            ss = ss + simd_shuffle_xor(ss, (ushort)4);
            ss = ss + simd_shuffle_xor(ss, (ushort)2);
            ss = ss + simd_shuffle_xor(ss, (ushort)1);
            const float rq = a->scale / precise::sqrt(ss + a->eps);
#pragma unroll
            for (int i = 0; i < 16; ++i) qn[i] *= rq;
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) acc = acc + S[i] * qn[i];
            acc = acc + simd_shuffle_xor(acc, (ushort)4);
            acc = acc + simd_shuffle_xor(acc, (ushort)2);
            acc = acc + simd_shuffle_xor(acc, (ushort)1);
            if (sub == 0) o[(long)t * a->op + (long)h * V + row] = ds_bf16(acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) st[sb + i] = S[i];
    } else if (bos < eot) {
        if (sub == 0)
            for (int t = bos; t < eot; ++t) o[(long)t * a->op + (long)h * V + row] = ds_bf16(0.0f);
    }
}

/* relu2_clamped: max(limit tanh(x / limit), 0)^2, optional bf16 round before the square. */
struct DsReluA { long xp, yp, total; int n, round, pad; float limit; };

[[kernel]] void ds_relu2_clamped_bf16(device const ushort* x [[buffer(0)]], device ushort* y [[buffer(1)]],
                                     constant DsReluA* a [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const long i = (long)gid;
    if (i >= a->total) return;
    const long r = i / a->n, c = i - r * a->n;
    const float v = ds_bf(x[r * a->xp + c]);
    const float vp = (v <= 0.0f) ? 0.0f : v;
    float th;
    if (!(vp == vp)) th = vp;
    else if (vp > 20.0f * a->limit) th = 1.0f;
    else th = precise::tanh(vp / a->limit);
    float t = a->limit * th;
    if (a->round != 0) t = ds_round_bf16(t);
    if (!(t >= 0.0f) && t == t) t = 0.0f;
    y[r * a->yp + c] = ds_bf16(t * t);
}

/* Slice 124: Mistral/NemoChonk host rows ported to Metal (wres_read, wres_write,
 * rmsnorm_quant_fp8). Scalar forms follow the HIP rows' arithmetic order and bf16 roundings. */
static inline u16 ds_rne16(float f) { return ds_bf16_bits_nan(f); }
static inline float ds_rnd(float f) { return ds_bf(ds_rne16(f)); }
static inline float ds_sigm(float x) { return 1.0f / (1.0f + precise::exp(-x)); }
static inline float ds_coef(device const uchar* p, int is_bf16, long st, int k) {
    return is_bf16 ? ds_bf(((device const u16*)p)[(long)k * st])
                   : ((device const float*)p)[(long)k * st];
}

struct DsWresReadA { long M, n, ns, sld, yld, lst; int lbf16, pad; };
struct DsWresWriteA {
    long M, n, ns, uld, u2ld, sld, wst, rst;
    int wbf16, rbf16, has_u2, pad;
    float mf;
};
struct DsRmQnA {
    long M, n, xp, rp, sp, qp, yp, nkb;
    int wf32, has_res, has_y, pad;
    float eps, wadd;
};

[[kernel]] void ds_wres_read_bf16(device const ushort* s [[buffer(0)]], device const uchar* logit [[buffer(1)]],
                                  device ushort* y [[buffer(2)]], constant DsWresReadA* a [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]]) {
    const long i = (long)gid;
    const long total = a->M * a->n;
    if (i >= total) return;
    const int ns = (int)a->ns;
    float f[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
        f[k] = k < ns ? ds_rnd(ds_sigm(ds_coef(logit, a->lbf16, a->lst, k))) : 0.0f;
    const long r = i / a->n, c = i - r * a->n;
    float acc = 0.0f;
    for (int k = 0; k < ns; ++k) acc = acc + f[k] * ds_bf(s[r * a->sld + (long)k * a->n + c]);
    y[r * a->yld + c] = ds_rne16(acc);
}

[[kernel]] void ds_wres_write_bf16(device const ushort* u [[buffer(0)]], device const ushort* u2 [[buffer(1)]],
                                   device const uchar* wl [[buffer(2)]], device const uchar* rl [[buffer(3)]],
                                   device ushort* s [[buffer(4)]], constant DsWresWriteA* a [[buffer(5)]],
                                   uint gid [[thread_position_in_grid]]) {
    const long i = (long)gid;
    const long total = a->M * a->n;
    if (i >= total) return;
    const int ns = (int)a->ns;
    float beta[8], gamma[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < ns) {
            const float wv = ds_coef(wl, a->wbf16, a->wst, k);
            const float rv = ds_coef(rl, a->rbf16, a->rst, k);
            beta[k] = ds_rnd(2.0f * ds_sigm(wv));
            gamma[k] = ds_rnd(1.0f - a->mf * ds_sigm(-rv));
        } else {
            beta[k] = gamma[k] = 0.0f;
        }
    }
    const long r = i / a->n, c = i - r * a->n;
    float uv = ds_bf(u[r * a->uld + c]);
    if (a->has_u2) uv = ds_rnd(uv + ds_bf(u2[r * a->u2ld + c]));
    device ushort* srow = s + r * a->sld + c;
    for (int k = 0; k < ns; ++k) {
        device ushort* sk = srow + (long)k * a->n;
        const float kept = ds_rnd(ds_bf(sk[0]) * gamma[k]);
        sk[0] = ds_rne16(kept + uv * beta[k]);
    }
}

[[kernel]] void ds_rmsnorm_quant_fp8_bf16(device const ushort* x [[buffer(0)]], device ushort* res [[buffer(1)]],
                                          device const uchar* w [[buffer(2)]], device uchar* q [[buffer(3)]],
                                          device float* s [[buffer(4)]], device ushort* y [[buffer(5)]],
                                          constant DsRmQnA* a [[buffer(6)]],
                                          uint2 wg [[threadgroup_position_in_grid]],
                                          uint tt [[thread_index_in_threadgroup]]) {
    const long row = (long)wg.x;
    const int t = (int)tt;
    device const ushort* xr = x + row * a->xp;
    device ushort* rr = res + row * a->rp;
    float ss = 0.0f;
    if (a->has_res) {
        for (long i = t; i < a->n; i += 256)
            rr[i] = ds_rne16(ds_bf(rr[i]) + ds_bf(xr[i]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (long i = t; i < a->n; i += 256) { const float v = ds_bf(rr[i]); ss += v * v; }
    } else {
        for (long i = t; i < a->n; i += 256) { const float v = ds_bf(xr[i]); ss += v * v; }
    }
    threadgroup float sh[8];
    const float ws = simd_sum(ss);
    if ((t & 31) == 0) sh[t >> 5] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
#pragma unroll
    for (int wv = 0; wv < 8; ++wv) tot += sh[wv];
    const float rs = 1.0f / sqrt(tot / (float)a->n + a->eps);
    const uint lane = (uint)t & 31u, wave = (uint)t >> 5;
    for (long kb = wave; kb < a->nkb; kb += 8) {
        const long c0 = kb * 128 + (long)lane * 4;
        float v[4];
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (c0 + j < a->n) {
                const float g = a->wf32 ? ((device const float*)w)[c0 + j] : ds_bf(((device const u16*)w)[c0 + j]);
                const float xv = ds_bf(a->has_res ? rr[c0 + j] : xr[c0 + j]);
                const u16 h = ds_rne16(xv * rs * (g + a->wadd));
                v[j] = ds_bf(h);
                if (a->has_y) y[row * a->yp + c0 + j] = h;
            } else {
                v[j] = 0.0f;
            }
            m = max(m, fabs(v[j]));
        }
        m = simd_max(m);
        const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
        if (lane == 0) s[row * a->sp + kb] = sc;
        const float inv = 1.0f / sc;
        if (c0 < a->n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const long cj = c0 + j;
                if (cj < a->n) q[row * a->qp + cj] = (uchar)ds_to_e4m3(v[j] * inv);
            }
        }
    }
}

/* Slice 126: fused wres_read + rmsnorm_quant_fp8 (E4M3) in one pass over the three streams. */
struct DsWresQnA {
    long M, n, ns, sld, lst, qp, sp, yp, nkb;
    int lbf16, wf32, has_y, pad;
    float eps, wadd;
};

[[kernel]] void ds_wres_read_quant_fp8_bf16(device const ushort* ss [[buffer(0)]],
                                           device const uchar* logit [[buffer(1)]],
                                           device const uchar* w [[buffer(2)]],
                                           device uchar* q [[buffer(3)]], device float* sc [[buffer(4)]],
                                           device ushort* y [[buffer(5)]], constant DsWresQnA* a [[buffer(6)]],
                                           uint2 wg [[threadgroup_position_in_grid]],
                                           uint tt [[thread_index_in_threadgroup]]) {
    const long row = (long)wg.x;
    if (row >= a->M) return;
    const int t = (int)tt, ns = (int)a->ns;
    float f[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
        f[k] = k < ns ? ds_rnd(ds_sigm(ds_coef(logit, a->lbf16, a->lst, k))) : 0.0f;
    device const ushort* srow = ss + row * a->sld;
    float ssum = 0.0f;
    for (long i = t; i < a->n; i += 256) {
        float acc = 0.0f;
        for (int k = 0; k < ns; ++k) acc = acc + f[k] * ds_bf(srow[(long)k * a->n + i]);
        const float xv = ds_rnd(acc);
        ssum += xv * xv;
    }
    threadgroup float sh[8];
    const float ws = simd_sum(ssum);
    if ((t & 31) == 0) sh[t >> 5] = ws;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
#pragma unroll
    for (int wv = 0; wv < 8; ++wv) tot += sh[wv];
    const float rs = 1.0f / sqrt(tot / (float)a->n + a->eps);
    const uint lane = (uint)t & 31u, wave = (uint)t >> 5;
    for (long kb = wave; kb < a->nkb; kb += 8) {
        const long c0 = kb * 128 + (long)lane * 4;
        float v[4];
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const long cj = c0 + j;
            if (cj < a->n) {
                float acc = 0.0f;
                for (int k = 0; k < ns; ++k) acc = acc + f[k] * ds_bf(srow[(long)k * a->n + cj]);
                const float xv = ds_rnd(acc);
                const float g = a->wf32 ? ((device const float*)w)[cj] : ds_bf(((device const u16*)w)[cj]);
                const u16 h = ds_rne16(xv * rs * (g + a->wadd));
                v[j] = ds_bf(h);
                if (a->has_y) y[row * a->yp + cj] = h;
            } else {
                v[j] = 0.0f;
            }
            m = max(m, fabs(v[j]));
        }
        m = simd_max(m);
        const float scl = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
        if (lane == 0) sc[row * a->sp + kb] = scl;
        const float inv = 1.0f / scl;
        if (c0 < a->n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const long cj = c0 + j;
                if (cj < a->n) q[row * a->qp + cj] = (uchar)ds_to_e4m3(ds_clamp(v[j] * inv, -448.0f, 448.0f));
            }
        }
    }
}

/* Slice 126: the last Mistral host rows (embed_lookup, hc_enter, kv_store_fp8ds) on Metal. */
struct DsEmbLookupA { long M, E, wr, xr, lst; int V, voff, t64, pad; float mult; };
[[kernel]] void ds_embed_lookup_bf16(device const uchar* tok [[buffer(0)]],
                                     device const ushort* wte [[buffer(1)]], device ushort* x [[buffer(2)]],
                                     constant DsEmbLookupA* a [[buffer(3)]], uint r [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_threadgroup]]) {
    if ((long)r >= a->M) return;
    const long raw = a->t64 ? ((device const long*)tok)[r] : (long)((device const int*)tok)[r];
    const long id = raw - a->voff;
    const long E = a->E;
    if (id < 0 || id >= a->V) {
        for (long c = lane; c < E; c += 256) x[r * a->xr + c] = 0;
        return;
    }
    const device const ushort* src = wte + id * a->wr;
    device ushort* dst = x + r * a->xr;
    for (long c = lane; c < E; c += 256) dst[c] = ds_rne16(ds_bf(src[c]) * a->mult);
}

struct DsHcEnterA { long M, n, xp, hp; int hc, pad; };
[[kernel]] void ds_hc_enter_bf16(device const ushort* x [[buffer(0)]], device ushort* h [[buffer(1)]],
                                 constant DsHcEnterA* a [[buffer(2)]], uint r [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_threadgroup]]) {
    if ((long)r >= a->M) return;
    const long n = a->n;
    for (long c = lane; c < n; c += 256) {
        const ushort v = x[r * a->xp + c];
        for (int k = 0; k < a->hc; ++k) h[r * a->hp + (long)k * n + c] = v;
    }
}

static inline bool ds_fin(float f) { return (as_type<u32>(f) & 0x7f800000u) != 0x7f800000u; }
static inline float ds_ceil_pow2_bits(float x) {
    if (!(x > 0.0f) || !ds_fin(x)) return x;
    const u32 u = (as_type<u32>(x) + 0x7fffffu) & 0x7f800000u;
    return as_type<float>(u);
}

struct DsKvFp8dsA {
    long M, D, bs, slots, kvp, kvt;
    long kper, kpit, vper, vpit;
    int groups, sm64, kdt, pad;
};
[[kernel]] void ds_kv_store_fp8ds(device const uchar* k [[buffer(0)]], device const uchar* v [[buffer(1)]],
                                  device const uchar* sm [[buffer(2)]], device uchar* kv [[buffer(3)]],
                                  constant DsKvFp8dsA* a [[buffer(4)]],
                                  uint tx [[threadgroup_position_in_grid]],
                                  uint tt [[thread_index_in_threadgroup]]) {
    const long t = (long)tx;
    if (t >= a->M) return;
    const long sl = a->sm64 ? ((device const long*)sm)[t] : (long)((device const int*)sm)[t];
    if (sl < 0 || sl >= a->slots) return;
    const long blk = sl / a->bs, off = sl % a->bs;
    device uchar* dst = kv + blk * a->kvp + off * a->kvt;
    const int lane = (int)tt & 31, wave = (int)tt >> 5;
    const long nh = a->groups / 2;
    for (int g = wave; g < a->groups; g += 4) {
        const bool is_v = g >= nh;
        const device uchar* sp = is_v ? v : k;
        const long per = is_v ? a->vper : a->kper, pit = is_v ? a->vpit : a->kpit;
        const long base = (t / per) * pit + (t % per) * a->D + (long)(g - (is_v ? nh : 0)) * 128 + lane * 4;
        float x[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            x[j] = a->kdt == 0 ? ds_bf(((device const ushort*)sp)[base + j])
                 : a->kdt == 1 ? ds_f16(((device const ushort*)sp)[base + j])
                 : ((device const float*)sp)[base + j];
        const float amax = simd_max(max(max(fabs(x[0]), fabs(x[1])), max(fabs(x[2]), fabs(x[3]))));
        const float scl = ds_ceil_pow2_bits(amax / 448.0f);
        const float inv = (scl > 0.0f && ds_fin(scl)) ? (1.0f / scl) : 0.0f;
        const float iv = ds_fin(inv) ? inv : 0.0f;
        device uchar* cp = dst + g * 128 + lane * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) cp[j] = (uchar)ds_to_e4m3(ds_clamp(x[j] * iv, -448.0f, 448.0f));
        if (lane == 0) {
            const u32 sb = as_type<u32>(scl);
            device uchar* z = dst + 2 * a->D + 4 * g;
            z[0] = (uchar)sb; z[1] = (uchar)(sb >> 8); z[2] = (uchar)(sb >> 16); z[3] = (uchar)(sb >> 24);
        }
    }
}

/* gdp_update for V=64 (anchor verify path of Mistral/NemoChonk): fused 4-tap conv+SiLU,
 * fused [a|b] projection, anchor replay + record writes, Householder update. */
struct DsGdpUA {
    long qp, kp, vp, ap, bp, op, ss0, ss1, is0, is1;
    long xp, abp, cwld, cs0, cs1, cs2;
    int H, K, V, N, slots, hh, hi, has_acc, has_cs, has_cidx, has_conv, has_ab, anchor, verify;
    int iw, cslots, cslen, Kin;
    float scale, eps, lower;
};
static inline float ds_sp20(float x) {
    if (x > 20.0f) return x;
    return x > 0.0f ? x + precise::log(1.0f + precise::exp(-x)) : precise::log(1.0f + precise::exp(x));
}
static inline float ds_rsum16(float d, float x[16]) {
#pragma unroll
    for (int i = 0; i < 16; ++i) d = d + x[i];
#pragma unroll
    for (int i = 0; i < 16; ++i) d = d + simd_shuffle_xor(d, (ushort)(1 << i));
    return d;
}

[[kernel]] void ds_gdp_update_bf16(device const ushort* q [[buffer(0)]], device const ushort* k [[buffer(1)]],
                                  device const ushort* v [[buffer(2)]], device const ushort* ga [[buffer(3)]],
                                  device const ushort* gb [[buffer(4)]], device const float* alog [[buffer(5)]],
                                  device const float* dtb [[buffer(6)]], device float* st [[buffer(7)]],
                                  device const int* idx [[buffer(8)]], device const int* cu [[buffer(9)]],
                                  device const int* acc [[buffer(10)]], device const int* hini [[buffer(11)]],
                                  device ushort* o [[buffer(12)]], device const ushort* cw [[buffer(13)]],
                                  device ushort* cs [[buffer(14)]], device const int* cidx [[buffer(15)]],
                                  device const ushort* in_x [[buffer(16)]], device const ushort* ab_w [[buffer(17)]],
                                  constant DsGdpUA* a [[buffer(18)]],
                                  uint2 wg [[threadgroup_position_in_grid]],
                                  uint tt [[thread_index_in_threadgroup]]) {
    const int h = (int)wg.x, s = (int)wg.y;
    if (h >= a->H || s >= a->N) return;
    const int n = a->hh, K = 128, V = a->V;
    const int THR = V * 8;
    const int tid = (int)tt, row = tid >> 3, sub = tid & 7, d0 = sub * 16;
    const int lane = tid & 31, warp = tid >> 5, nwarp = THR / 32;
    const int bos = cu[s], eot = cu[s + 1], len = eot - bos;
    if (len <= 0 || len > 16) return;
    const long sl = (long)s * a->is0;
    const int anc = idx[sl];
    const int fac = a->anchor ? idx[sl + 3 * a->is1] : 0;
    const int cslot = a->has_conv ? (a->has_cidx ? cidx[s] : s) : 0;
    const bool dead = anc < 0 || (a->anchor && fac < 0) || (a->has_conv && cslot < 0);
    int coff = 0;
    bool bad = false;
    if (!dead) {
        bad = anc >= a->slots || (a->anchor && (fac >= a->slots || anc == fac)) ||
              (a->has_conv && cslot >= a->cslots);
        if (a->has_conv) {
            coff = a->has_acc ? acc[s] - 1 : 0;
            bad = bad || coff < 0 || coff > a->cslen - 3;
        }
    }
    if (dead) {
        for (int i = tid; i < len * V; i += THR)
            o[(long)(bos + (i / V)) * a->op + (long)h * V + (i % V)] = ds_bf16(0.0f);
        return;
    }
    if (bad) return;
    const bool warm = a->hi == 0 || hini[s] != 0;
    const int R = 1 + n * (128 + 64 + 1);
    const int max_rec = (64 * 128) / R;
    int na = a->anchor ? (a->has_acc ? acc[s] : 1) : 0;
    if (na < 0) na = 0;
    if (na > max_rec) na = max_rec;

    threadgroup ushort g_q[16][128];
    threadgroup ushort g_kq[4][16][128];
    threadgroup ushort g_v[4][16][64];
    threadgroup float g_rk[16][4];
    threadgroup float g_rq[16];
    threadgroup float g_ab[16][5];
    threadgroup float g_gdec[16];
    threadgroup float g_bt[16][4];
    threadgroup float g_h[128];

    float S[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) S[i] = 0.0f;
    if (warm) {
        const device float* arow = st + (long)anc * a->ss0 + (long)h * a->ss1 + (long)row * 128 + d0;
#pragma unroll
        for (int i = 0; i < 16; ++i) S[i] = arow[i];
    }

    /* 1. q/k/v streams: fused 4-tap depthwise conv + SiLU, or the raw bf16 operands. */
    const int total_ch = 128 + n * 128 + n * 64;
    for (int ti = 0; ti < len; ++ti) {
        for (int lc = tid; lc < total_ch; lc += THR) {
            const device ushort* src;
            long pitch, ecol;
            int gch, jj = -1, dc = lc, cat = 0;
            if (lc < 128) {
                src = q; pitch = a->qp; ecol = (long)h * 128 + lc; gch = h * 128 + lc; dc = lc;
            } else if (lc < 128 + n * 128) {
                int r = lc - 128; jj = r / 128; dc = r - jj * 128;
                src = k; pitch = a->kp; ecol = (long)(h * n + jj) * 128 + dc;
                gch = a->H * 128 + (h * n + jj) * 128 + dc; cat = 1;
            } else {
                int r = lc - 128 - n * 128; jj = r / 64; dc = r - jj * 64;
                src = v; pitch = a->vp; ecol = (long)(h * n + jj) * 64 + dc;
                gch = a->H * 128 + a->H * n * 128 + (h * n + jj) * 64 + dc; cat = 2;
            }
            const ushort rbits = src[(long)(bos + ti) * pitch + ecol];
            ushort obits;
            if (a->has_conv) {
                const device ushort* csp = cs + (long)cslot * a->cs0 + (long)gch * a->cs1;
                const float w0 = ds_bf(cw[(long)gch * a->cwld + 0]), w1 = ds_bf(cw[(long)gch * a->cwld + 1]);
                const float w2 = ds_bf(cw[(long)gch * a->cwld + 2]), w3 = ds_bf(cw[(long)gch * a->cwld + 3]);
                const float cur = ds_bf(rbits);
                const float h0 = (ti >= 3) ? ds_bf(src[(long)(bos + ti - 3) * pitch + ecol])
                                           : (warm ? ds_bf(csp[((long)(coff + ti)) * a->cs2]) : 0.0f);
                const float h1 = (ti >= 2) ? ds_bf(src[(long)(bos + ti - 2) * pitch + ecol])
                                           : (warm ? ds_bf(csp[((long)(coff + ti + 1)) * a->cs2]) : 0.0f);
                const float h2 = (ti >= 1) ? ds_bf(src[(long)(bos + ti - 1) * pitch + ecol])
                                           : (warm ? ds_bf(csp[((long)(coff + ti + 2)) * a->cs2]) : 0.0f);
                float accv = h0 * w0;
                accv = accv + h1 * w1;
                accv = accv + h2 * w2;
                accv = accv + cur * w3;
                const float sil = accv * (1.0f / (1.0f + precise::exp(-accv)));
                obits = ds_bf16(sil);
            } else {
                obits = rbits;
            }
            if (cat == 0) g_q[ti][dc] = obits;
            else if (cat == 1) g_kq[jj][ti][dc] = obits;
            else g_v[jj][ti][dc] = obits;
        }
    }
    if (a->has_conv) {
        for (int lc = tid; lc < total_ch; lc += THR) {
            const device ushort* src; long pitch, ecol; int gch, jj = -1, dc = lc;
            if (lc < 128) {
                src = q; pitch = a->qp; ecol = (long)h * 128 + lc; gch = h * 128 + lc; dc = lc;
            } else if (lc < 128 + n * 128) {
                int r = lc - 128; jj = r / 128; dc = r - jj * 128;
                src = k; pitch = a->kp; ecol = (long)(h * n + jj) * 128 + dc;
                gch = a->H * 128 + (h * n + jj) * 128 + dc;
            } else {
                int r = lc - 128 - n * 128; jj = r / 64; dc = r - jj * 64;
                src = v; pitch = a->vp; ecol = (long)(h * n + jj) * 64 + dc;
                gch = a->H * 128 + a->H * n * 128 + (h * n + jj) * 64 + dc;
            }
            device ushort* csp = cs + (long)cslot * a->cs0 + (long)gch * a->cs1;
            if (a->has_acc) {
                const ushort b1 = warm ? csp[((long)(coff + 1)) * a->cs2] : (ushort)0;
                const ushort b2 = warm ? csp[((long)(coff + 2)) * a->cs2] : (ushort)0;
                csp[0] = b1;
                csp[a->cs2] = b2;
                for (int ti = 0; ti < len; ++ti)
                    if (2 + ti < a->cslen)
                        csp[((long)(2 + ti)) * a->cs2] = src[(long)(bos + ti) * pitch + ecol];
            } else {
                const int ti = len - 1;
                const ushort b1 = (ti >= 2) ? src[(long)(bos + ti - 2) * pitch + ecol]
                               : (warm ? csp[((long)(coff + ti + 1)) * a->cs2] : (ushort)0);
                const ushort b2 = (ti >= 1) ? src[(long)(bos + ti - 1) * pitch + ecol]
                               : (warm ? csp[((long)(coff + ti + 2)) * a->cs2] : (ushort)0);
                csp[0] = b1;
                csp[a->cs2] = b2;
                csp[2 * a->cs2] = src[(long)(bos + ti) * pitch + ecol];
            }
        }
    }

    /* 2. Fused [a|b] projection (or the separate ga/gb operands). */
    if (a->has_ab) {
        const int Kin = a->Kin;
        for (int combo = warp; combo < len * (n + 1); combo += nwarp) {
            const int ti = combo / (n + 1), r = combo - ti * (n + 1);
            const int wrow = (r == 0) ? h : a->H + h * n + (r - 1);
            const device ushort* xrow = in_x + (long)(bos + ti) * a->xp;
            const device ushort* wr = ab_w + (long)wrow * a->abp;
            float acc = 0.0f;
            for (int kk = lane; kk < Kin; kk += 32) acc = acc + ds_bf(xrow[kk]) * ds_bf(wr[kk]);
            const float sum = simd_sum(acc);
            if (lane == 0) g_ab[ti][r] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (a->has_ab) {
        if (tid < len * (n + 1)) {
            const int ti = tid / (n + 1), r = tid - ti * (n + 1);
            const float abval = ds_bf(ds_bf16(g_ab[ti][r]));
            if (r == 0) {
                const float gd = max(-precise::exp(alog[h]) * ds_sp20(abval + dtb[h]), a->lower);
                g_gdec[ti] = gd;
            } else {
                g_bt[ti][r - 1] = 1.0f / (1.0f + precise::exp(-abval));
            }
        }
    } else {
        for (int ti = tid; ti < len * (n + 1); ti += THR) {
            const int tt_i = ti / (n + 1), r = ti - tt_i * (n + 1);
            if (r == 0) {
                const float av = ds_bf(ga[(long)(bos + tt_i) * a->ap + h]);
                g_gdec[tt_i] = max(-precise::exp(alog[h]) * ds_sp20(av + dtb[h]), a->lower);
            } else {
                const float bv = ds_bf(gb[(long)(bos + tt_i) * a->bp + h * n + (r - 1)]);
                g_bt[tt_i][r - 1] = 1.0f / (1.0f + precise::exp(-bv));
            }
        }
    }
    /* 3. L2-normalise each token's q and n keys (128 columns, 4 a lane). */
    for (int combo = warp; combo < len * (n + 1); combo += nwarp) {
        const int ti = combo / (n + 1), r = combo - ti * (n + 1);
        float ss = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const ushort bv = (r < n) ? g_kq[r][ti][lane * 4 + e] : g_q[ti][lane * 4 + e];
            const float fv = ds_bf(bv);
            ss = ss + fv * fv;
        }
        ss = simd_sum(ss);
        const float rf = ((r < n) ? 1.0f : a->scale) / sqrt(ss + a->eps);
        if (lane == 0) {
            if (r < n) g_rk[ti][r] = rf;
            else g_rq[ti] = rf;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 4. Anchor replay from the factor records, and the anchor-state commit. */
    if (a->anchor && warm && na > 0) {
        const device float* fb = st + (long)fac * a->ss0 + (long)h * a->ss1;
        for (int ci = 0; ci < na; ++ci) {
            const long base = (long)ci * R;
            const float alpha = precise::exp(fb[base]);
#pragma unroll
            for (int i = 0; i < 16; ++i) S[i] *= alpha;
            for (int j = 0; j < n; ++j) {
                const long jb = base + 1 + (long)j * (128 + 64 + 1);
                if (tid < 128) g_h[tid] = fb[jb + tid];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) dot = dot + S[i] * g_h[d0 + i];
                dot = dot + simd_shuffle_xor(dot, (ushort)4);
                dot = dot + simd_shuffle_xor(dot, (ushort)2);
                dot = dot + simd_shuffle_xor(dot, (ushort)1);
                const float vv = fb[jb + 128 + row];
                const float bt = fb[jb + 192];
                const float u = bt * (vv - dot);
#pragma unroll
                for (int i = 0; i < 16; ++i) S[i] = S[i] + u * g_h[d0 + i];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    if (a->anchor && (!warm || na > 0)) {
        device float* arow = st + (long)anc * a->ss0 + (long)h * a->ss1 + (long)row * 128 + d0;
#pragma unroll
        for (int i = 0; i < 16; ++i) arow[i] = S[i];
    }

    /* 5. Update each verified token, write the output and (anchor) its factor record. */
    for (int ti = 0; ti < len; ++ti) {
        const float alpha = precise::exp(g_gdec[ti]);
#pragma unroll
        for (int i = 0; i < 16; ++i) S[i] *= alpha;
        for (int j = 0; j < n; ++j) {
            float dot = 0.0f;
            float kv[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                kv[i] = ds_bf(g_kq[j][ti][d0 + i]) * g_rk[ti][j];
                dot = dot + S[i] * kv[i];
            }
            dot = dot + simd_shuffle_xor(dot, (ushort)4);
            dot = dot + simd_shuffle_xor(dot, (ushort)2);
            dot = dot + simd_shuffle_xor(dot, (ushort)1);
            const float vv = ds_bf(g_v[j][ti][row]);
            const float u = g_bt[ti][j] * (vv - dot);
#pragma unroll
            for (int i = 0; i < 16; ++i) S[i] = S[i] + u * kv[i];
        }
        {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) dot = dot + S[i] * ds_bf(g_q[ti][d0 + i]);
            dot = dot + simd_shuffle_xor(dot, (ushort)4);
            dot = dot + simd_shuffle_xor(dot, (ushort)2);
            dot = dot + simd_shuffle_xor(dot, (ushort)1);
            const float outv = g_rq[ti] * dot;
            if (sub == 0) o[(long)(bos + ti) * a->op + (long)h * 64 + (long)row] = ds_bf16(outv);
        }
        if (a->anchor && ti < max_rec && ti < len) {
            device float* fb = st + (long)fac * a->ss0 + (long)h * a->ss1 + (long)ti * R;
            if (tid == 0) fb[0] = g_gdec[ti];
            if (tid < 128) {
                for (int j = 0; j < n; ++j)
                    fb[1 + (long)j * (128 + 64 + 1) + tid] = ds_bf(g_kq[j][ti][tid]) * g_rk[ti][j];
            }
            if (tid < 64) {
                for (int j = 0; j < n; ++j)
                    fb[1 + (long)j * (128 + 64 + 1) + 128 + tid] = ds_bf(g_v[j][ti][tid]);
            }
            if (tid == 0) {
                for (int j = 0; j < n; ++j) fb[1 + (long)j * (128 + 64 + 1) + 192] = g_bt[ti][j];
            }
        }
    }
}
