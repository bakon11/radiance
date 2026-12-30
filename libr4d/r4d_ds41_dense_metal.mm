/* r4d_ds41_dense_metal.mm -- Metal launch path of the DS41 dense rows (slice 77): the plain
 * bf16 gemm_nt (q_b/wo_b), gemm_nt_f32 (compressor), rmsnorm_bf16, mhc_post_bf16, the bf16->bf16
 * staging cast and sample_argmax (slice 85). The MSL is r4d_ds41_dense.metal, embedded at
 * configure time; each shim validates as its generic/HIP row does and launches one pipeline per
 * row. */
#include "r4d_plugin.h"
#include "rad_metal.h"
#include "rad_host_common.h"
#include "rad_yarn.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "r4d_ds41_dense_metal_src.inc"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <map>
#include <mutex>

namespace {

struct DsDenseGemmA { int64_t x_ld, w_ld, y_ld, M, N, K, ng; int64_t xoff, woff, yoff; int32_t yf32; int32_t wmode; };
struct DsDenseNormA { int64_t x_ld, y_ld, n, M; int32_t wmode; float eps, wadd, mult; int64_t xoff, woff, yoff; };
struct DsMhcPostA { int64_t M, n, hc, xp, hp, pp, cp, op; };
struct DsCastA { int64_t xp, yp, n, M, yoff; };
struct DsMulWA { int64_t xp, yp, n, M, xoff, woff, yoff; int32_t has_row; int32_t wf32; };
struct DsArgmaxA { int64_t ld, n, tp, M; };
struct DsKvA { int64_t hd, kp, vp, sb, sh, so, sd, M; int32_t block; };
struct DsFillA { int64_t yp, n, M; float val; };
struct DsGatherA { int64_t xp, yp, n, M, pool, ip; };
struct DsContractA { int64_t hp, xp, n, hc, M; };
struct DsTailA { int64_t n, ratio, ring, T, S, cp, pp, sx, k0, k1, s0, s2, s3; };
struct DsQsaWA { int64_t n, ratio, ring, T, S, cp, pp, sx, sl0, sl2, sl3, bt0, bt1,
                         stg0, stg1, pgp, bpp, ncp, k0, k1, mw; };

enum {
    P_GB = 0, P_GB1 = 1, P_GB2 = 2, P_GB3 = 3, P_GB4 = 4, P_GB5 = 5, P_GB6 = 6,
    P_GF = 7, P_GF1 = 8, P_GF2 = 9, P_GF3 = 10, P_GF4 = 11, P_GF5 = 12, P_GF6 = 13,
    P_FT1, P_FT2, P_FT3, P_FT4, P_NORM, P_MHC, P_CAST, P_ARGMAX, P_KVSTORE, P_FILL_BF16, P_FILL_F32,
    P_GATHER, P_CONTRACT, P_QSA_TAIL, P_QSA_WORK, P_NAX_F32, P_CAST_F32, P_MULW,
    P_COUNT
};
static const char* const kPipeNames[P_COUNT] = {
    "ds_gemm_nt_bf16_m1", "ds_gemm_nt_bf16_m2", "ds_gemm_nt_bf16_m3", "ds_gemm_nt_bf16_m4",
    "ds_gemm_nt_bf16_m5", "ds_gemm_nt_bf16_m6", "ds_gemm_nt_bf16_m8",
    "ds_gemm_nt_f32_m1", "ds_gemm_nt_f32_m2", "ds_gemm_nt_f32_m3", "ds_gemm_nt_f32_m4",
    "ds_gemm_nt_f32_m5", "ds_gemm_nt_f32_m6", "ds_gemm_nt_f32_m8",
    "ds_gemm_nt_f32_t1", "ds_gemm_nt_f32_t2", "ds_gemm_nt_f32_t3", "ds_gemm_nt_f32_t4",
    "ds_rmsnorm_bf16", "ds_mhc_post_bf16", "ds_cast_bf16", "ds_sample_argmax_f32",
    "ds_kv_store_bf16", "ds_fill_bf16", "ds_fill_f32",
    "ds_gather_rows_bf16", "ds_mhc_contract_bf16", "ds_qsa_tail_store_f32", "ds_qsa_work_f32",
    "ds_nax_gemm_nt_f32", "ds_cast_f32_bf16", "ds_mul_weight_bf16",
};

static id<MTLLibrary> g_lib = nil;
static id<MTLComputePipelineState> g_pipes[P_COUNT];
static bool g_inited = false;
static bool g_ok = false;

static void mlog_err(NSError* e) {
    if (!e) return;
    std::fprintf(stderr, "[libr4d metal dense] %s\n", e.localizedDescription.UTF8String);
}

static void dense_scr_release(RadStream s);

static void metal_init() {
    if (g_inited) return;
    g_inited = true;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)rad_metal_device();
        if (!dev) { std::fprintf(stderr, "[libr4d metal dense] no Metal device\n"); return; }
        rad_metal_on_stream_destroy(dense_scr_release);
        NSString* src = [NSString stringWithUTF8String:kDenseMslSource];
        NSError* err = nil;
        MTLCompileOptions* opt = [[MTLCompileOptions alloc] init];
        opt.languageVersion = (MTLLanguageVersion)(4 << 16);
        g_lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!g_lib) { err = nil; g_lib = [dev newLibraryWithSource:src options:nil error:&err]; }
        if (!g_lib) { mlog_err(err); return; }
        bool ok = true;
        for (int i = 0; i < P_COUNT; ++i) {
            id<MTLFunction> fn = [g_lib newFunctionWithName:
                [NSString stringWithUTF8String:kPipeNames[i]]];
            if (!fn) {
                std::fprintf(stderr, "[libr4d metal dense] missing %s\n", kPipeNames[i]);
                if (i == P_NAX_F32) continue;   /* slice 148: optional (M >= 64 gemm_nt_f32 only) */
                ok = false; continue;
            }
            NSError* e2 = nil;
            g_pipes[i] = [dev newComputePipelineStateWithFunction:fn error:&e2];
            if (!g_pipes[i]) { mlog_err(e2); ok = false; }
        }
        g_ok = ok;
    }
}

static int mrun(int which, const char* who, RadStream s, void** bufs, const int64_t* offs, int nb,
                const void* args, size_t args_sz, uint32_t gx, uint32_t gy, uint32_t tg) {
    if (!g_ok) metal_init();
    if (!g_ok) return RAD_E_DEVICE;
    const int rc = rad_metal_dispatch(s, (__bridge void*)g_pipes[which], bufs, offs, nb, args,
                                      args_sz, gx, gy, tg, 1);
    if (rc < 0) std::fprintf(stderr, "[libr4d metal dense] %s: launch %s\n", who, rad_strerror(rc));
    return rc;
}

/* Slice 160: per-stream f32 output scratch for the bf16 gemm_nt NAX path (its tensor
 * accumulator stores f32; the bf16 output is a second cast launch). One retained buffer per
 * stream; on growth the old buffer is CFReleased after the swap (in-flight command buffers
 * retain what they encode) and the map entry is released at stream destroy. */
struct DenseScr { void* buf = nullptr; long cap = 0; };
static std::map<RadStream, DenseScr> g_dscr;
static std::mutex g_dscr_mu;
/* Called by the Metal backend from rad_stream_destroy, after the stream is synced. */
static void dense_scr_release(RadStream s) {
    std::lock_guard<std::mutex> lk(g_dscr_mu);
    auto it = g_dscr.find(s);
    if (it == g_dscr.end()) return;
    if (it->second.buf) CFRelease(it->second.buf);
    g_dscr.erase(it);
}
static void* dense_scr_buf(RadStream s, long need) {
    std::lock_guard<std::mutex> lk(g_dscr_mu);
    DenseScr& e = g_dscr[s];
    if (e.buf && e.cap >= need) return e.buf;
    id<MTLDevice> d = (__bridge id<MTLDevice>)rad_metal_device();
    if (!d) return nullptr;
    const long len = (need + 255) & ~255L;
    id<MTLBuffer> b = nil;
    @autoreleasepool {
        b = [d newBufferWithLength:(NSUInteger)len options:MTLResourceStorageModeShared];
    }
    if (!b) return nullptr;
    void* nb = (void*)CFBridgingRetain(b);
    if (e.buf) CFRelease(e.buf);
    e.buf = nb;
    e.cap = len;
    return e.buf;
}

static int64_t tbytes_extent_d(const RadTensor* t) {
    if (!t || !t->data || t->rank == 0) return 0;
    int64_t last = 0;
    for (uint32_t i = 0; i < t->rank; ++i) {
        const int64_t n = t->shape[i] > 0 ? t->shape[i] - 1 : 0;
        last += n * t->stride[i];
    }
    const int bits = rad_dtype_bits(t->dtype);
    if (bits <= 0) return 0;
    return ((last + 1) * (int64_t)bits + 7) / 8;
}

static int mspan(const void* p, int64_t bytes, void** buf, int64_t* off, const char* who) {
    void* b = nullptr;
    int64_t o = 0;
    if (!p || bytes <= 0 || !rad_metal_span(p, bytes, &b, &o) || !b) {
        std::fprintf(stderr, "[libr4d metal dense] %s: operand %p (%lld bytes) not in a Metal buffer\n",
                     who, p, (long long)bytes);
        return 0;
    }
    *buf = b; *off = o;
    return 1;
}

static int mslice_t(const RadTensor* t, void** buf, int64_t* off, const char* who) {
    if (!t || !t->data) {
        std::fprintf(stderr, "[libr4d metal dense] %s: missing operand\n", who);
        return 0;
    }
    return mspan(t->data, tbytes_extent_d(t), buf, off, who);
}

/* gemm_nt / gemm_nt_f32: C[M,N] = A[M,K] @ W[N,K]^T, pitches honoured. */
int dense_gemm_m(const RadArgs* a, RadStream s, bool f32_op) {
    if (!a || a->n_t < 3 || !a->t) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!x || !w || !y || !x->data || !w->data || !y->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16) return RAD_E_DTYPE;
    int wmode = 0;                                    /* 0 bf16 W, 1 f32 W */
    int yf32 = 0;
    if (!f32_op) {
        if (w->dtype != RAD_BF16 || (y->dtype != RAD_BF16 && y->dtype != RAD_F32))
            return RAD_E_DTYPE;
        yf32 = y->dtype == RAD_F32;
    } else {
        const char* wd = r4d_gets(a, "w_dtype");
        if (!wd || !std::strcmp(wd, "f32")) wmode = 1;
        else if (!std::strcmp(wd, "bf16")) wmode = 0;
        else return RAD_E_DTYPE;
        if (w->dtype != (wmode ? RAD_F32 : RAD_BF16) || y->dtype != RAD_F32)
            return RAD_E_DTYPE;
        yf32 = 1;
    }
    const long long N = r4d_geti_or(a, "N", w->rank == 2 ? w->shape[0] : 0);
    const long long K = r4d_geti_or(a, "K", w->rank == 2 ? w->shape[1] : 0);
    if (N < 1 || K < 1 || N > INT_MAX || K > INT_MAX || w->rank != 2 ||
        w->shape[0] != N || w->shape[1] != K)
        return RAD_E_SHAPE;
    long long M = 0, My = 0, Mb = 0;
    const long long x_ld = r4d_rows_pitch(x, K, &M);
    const long long y_ld = r4d_rows_pitch(y, N, &My);
    const long long w_ld = r4d_rows_pitch(w, K, &Mb);
    if (x_ld < 0 || y_ld < 0 || w_ld < 0) return RAD_E_STRIDE;
    if (M < 1 || My < M || Mb < N || x_ld < K || y_ld < N || w_ld < K || M > INT_MAX)
        return RAD_E_SHAPE;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    const char* who = f32_op ? "gemm_nt_f32" : "gemm_nt";
    if (!mslice_t(x, &bufs[0], &offs[0], who) ||
        !mslice_t(w, &bufs[1], &offs[1], who) ||
        !mslice_t(y, &bufs[2], &offs[2], who))
        return RAD_E_STRIDE;
    const long long ng = (N + 3) / 4;
    if (ng > UINT32_MAX || (long long)M > (long long)UINT32_MAX) return RAD_E_SHAPE;
    DsDenseGemmA args{};
    args.x_ld = x_ld; args.w_ld = w_ld; args.y_ld = y_ld;
    args.M = M; args.N = N; args.K = K; args.ng = ng; args.yf32 = yf32; args.wmode = wmode;
    /* The byte offsets ride in the args (the shader adds them), so each operand binds at offset 0:
     * a setBuffer:offset: past a few GiB pays seconds of GPU page mapping on every cold call. */
    args.xoff = offs[0]; args.woff = offs[1]; args.yoff = offs[2];
    offs[0] = offs[1] = offs[2] = 0;
    /* Slice 148: gemm_nt_f32 (router f32-W + compressor bf16-W) at M >= 64 on Metal 4 tensor ops
     * (64x128x32 half-staged MMA) instead of the scalar c4 warp buckets. Rollback
     * RADIANCE_DENSE_F32_NAX=0 (old path unchanged). */
    static const bool dense_f32_nax = [] {
        const char* e = std::getenv("RADIANCE_DENSE_F32_NAX");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    if (f32_op && dense_f32_nax && M >= 64 && (K % 32) == 0) {
        const long long nm = (M + 63) / 64, nb = (N + 127) / 128;
        if (nm <= UINT32_MAX && nb <= UINT32_MAX && nm * nb <= 0x7fffffffLL) {
            if (!g_inited) metal_init();
            if (g_ok && g_pipes[P_NAX_F32])
                return mrun(P_NAX_F32, who, s, bufs, offs, 3, &args, sizeof args,
                            (uint32_t)nm, (uint32_t)nb, 128);
        }
    }
    /* Slice 160: the plain bf16 gemm_nt (attention q_b/wo_b, indexer q_b) at prefill M >= 64 is
     * still on the scalar c4 warp body; run it on the slice-148 tensor-op kernel with a f32
     * scratch output and cast it to bf16. Rollback RADIANCE_DENSE_BF16_NAX=0. */
    static const bool dense_bf16_nax = [] {
        const char* e = std::getenv("RADIANCE_DENSE_BF16_NAX");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    if (!f32_op && dense_bf16_nax && M >= 64 && (K % 32) == 0 && y->dtype == RAD_BF16) {
        const long long nm = (M + 63) / 64, nb = (N + 127) / 128;
        if (nm <= UINT32_MAX && nb <= UINT32_MAX && nm * nb <= 0x7fffffffLL) {
            if (!g_inited) metal_init();
            void* sb = (g_ok && g_pipes[P_NAX_F32] && g_pipes[P_CAST_F32])
                           ? dense_scr_buf(s, (long)(M * N * 4)) : nullptr;
            if (sb) {
                rad_metal_op_range(s, sb, M * N * 4, 1);
                DsDenseGemmA ga = args;
                ga.y_ld = N; ga.yoff = 0;
                void* sbuf[3] = {bufs[0], bufs[1], sb};
                int64_t soffs[3] = {0, 0, 0};
                int rc = mrun(P_NAX_F32, who, s, sbuf, soffs, 3, &ga, sizeof ga,
                              (uint32_t)nm, (uint32_t)nb, 128);
                if (rc == RAD_OK) {
                    DsCastA ca{N, y_ld, N, M, args.yoff};
                    /* y's slice offset rides in args (cast binds at 0; a huge setBuffer offset cold-maps GBs) */
                    void* cbuf[3] = {sb, bufs[2], nullptr};
                    int64_t coffs[3] = {0, 0, 0};
                    rc = mrun(P_CAST_F32, who, s, cbuf, coffs, 2, &ca, sizeof ca,
                              (uint32_t)((N + 255) / 256), (uint32_t)M, 256);
                }
                if (rc == RAD_OK) return RAD_OK;
            }
        }
    }
    /* Row-tile bucket: M <= 6 gets its exact template, taller matrices tile 8 rows a threadgroup
     * (the weight row read once per tile instead of once per activation row). */
    const int bucket = M == 1 ? 0 : M == 2 ? 1 : M == 3 ? 2 : M == 4 ? 3 : M == 5 ? 4 :
                       M == 6 ? 5 : 6;
    long long gy = bucket < 6 ? 1 : (M + 7) / 8;
    int which = (wmode ? P_GF : P_GB) + bucket;
    if (f32_op && wmode) {
        /* f32 weights only: the guarded f32 templates and P_GF kernels read 32-bit weights;
         * a w_dtype=bf16 weight must keep the P_GB bucket kernel above, where a->yf32 widens
         * the output to f32 */
        /* Enough threadgroups for the card (768 = ~10 groups/core at 80 cores, 4 warps each); at
         * small N the exact MT=M bucket leaves ~100 groups, so split rows over fewer-row tiles
         * instead. The per-warp k order is the same scalar order either way. */
        const long long ng0 = (N + 3) / 4;
        int mt = 0;
        {
            static const int cand_m8[5] = { 8, 4, 3, 2, 1 };
            const int c6[5] = { M >= 6 ? 6 : 0, 4, 3, 2, 1 };
            const int c5[5] = { M >= 5 ? 5 : 0, 4, 3, 2, 1 };
            const int c4[5] = { M >= 4 ? 4 : 0, 3, 2, 1, 1 };
            const int c3[5] = { M >= 3 ? 3 : 0, 2, 1, 1, 1 };
            const int c2[5] = { M >= 2 ? 2 : 0, 1, 1, 1, 1 };
            const int* cand = M > 6 ? cand_m8 : M == 6 ? c6 : M == 5 ? c5 : M == 4 ? c4 :
                              M == 3 ? c3 : M == 2 ? c2 : nullptr;
            mt = 1;
            if (cand) {
                for (int q = 0; q < 5; ++q) {
                    if (cand[q] < 1 || cand[q] == cand[0] && q > 0) continue;
                    const long long mtq = cand[q];
                    if (ng0 * ((M + mtq - 1) / mtq) >= 768) { mt = (int)mtq; break; }
                }
            }
        }
        gy = (M + mt - 1) / mt;
        if (mt > 6) mt = 8;
        if (mt == 8) which = P_GF6;
        else if (mt == M && M <= 6) which = P_GF + bucket;
        else which = mt == 1 ? P_FT1 : mt == 2 ? P_FT2 : mt == 3 ? P_FT3 : P_FT4;
    }
    if (gy > UINT32_MAX) return RAD_E_SHAPE;
    const uint32_t gx = (which == P_GF6 || which == P_GB6) ? (uint32_t)((N + 15) / 16) : (uint32_t)ng;
    return mrun(which, who, s, bufs, offs, 3, &args, sizeof args,
                gx, (uint32_t)gy, 128);
}

/* rmsnorm: y = x * rsqrt(mean(x^2) + eps) * (w + wadd) * mult, bf16 x / y. */
int dense_rmsnorm_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3 || !a->t) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!x || !y || !x->data || !y->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const long long n = r4d_geti_or(a, "n", w && w->rank ? w->shape[w->rank - 1] : 0);
    if (n < 1 || n > INT_MAX) return RAD_E_SHAPE;
    if (w) {
        if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (!r4d_contig(w) || rad_tensor_numel(w) < n) return RAD_E_SHAPE;
    }
    const float eps = (float)r4d_getf(a, "eps", 1e-6);
    const float wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    if (!w && wadd != 0.0f) return RAD_E_INVAL;
    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &M);
    const long long y_ld = r4d_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return RAD_E_STRIDE;
    if (M < 1 || My < M || x_ld < n || y_ld < n || M > INT_MAX) return RAD_E_SHAPE;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "rmsnorm x")) return RAD_E_STRIDE;
    if (w) {
        if (!mslice_t(w, &bufs[1], &offs[1], "rmsnorm w")) return RAD_E_STRIDE;
    } else {
        bufs[1] = bufs[0]; offs[1] = offs[0];
    }
    if (!mslice_t(y, &bufs[2], &offs[2], "rmsnorm y")) return RAD_E_STRIDE;
    DsDenseNormA args{};
    args.x_ld = x_ld; args.y_ld = y_ld; args.n = n; args.M = M;
    args.wmode = !w ? 2 : (w->dtype == RAD_F32 ? 1 : 0);
    args.eps = eps; args.wadd = wadd; args.mult = mult;
    args.xoff = offs[0]; args.woff = offs[1]; args.yoff = offs[2];
    offs[0] = offs[1] = offs[2] = 0;
    return mrun(P_NORM, "rmsnorm", s, bufs, offs, 3, &args, sizeof args,
                (uint32_t)M, 1, 256);
}

}  // namespace

extern "C" int r4d_rad_gemm_nt_bf16(const RadArgs* a, RadStream s) {
    return dense_gemm_m(a, s, false);
}
extern "C" int r4d_rad_gemm_nt_f32_bf16(const RadArgs* a, RadStream s) {
    return dense_gemm_m(a, s, true);
}
extern "C" int r4d_rad_rmsnorm_bf16(const RadArgs* a, RadStream s) {
    return dense_rmsnorm_m(a, s);
}

/* mul_weight (slice 125): y = bf16(x * w), w a scalar or one row, bf16 all through. */
extern "C" int r4d_rad_mul_weight_bf16(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!x || !w || !y || !x->data || !w->data || !y->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16 ||
        (w->dtype != RAD_BF16 && w->dtype != RAD_F32)) return RAD_E_DTYPE;
    const int64_t n = r4d_geti_or(a, "n", y->rank >= 1 ? y->shape[y->rank - 1] : 0);
    if (n < 1 || n > INT_MAX) return RAD_E_SHAPE;
    long long M = 0, Mx = 0, My = 0;
    const long long xp = r4d_rows_pitch(x, n, &Mx), yp = r4d_rows_pitch(y, n, &My);
    if (xp < 0 || yp < 0 || Mx < 1 || My < Mx || xp < n || yp < n) return RAD_E_STRIDE;
    M = Mx;
    if (M > 65535) return RAD_E_SHAPE;
    const int64_t wn = (int64_t)rad_tensor_numel(w);
    const int has_row = wn == n ? 1 : 0;
    if (wn != 1 && wn != n) return RAD_E_SHAPE;
    if (has_row && !r4d_contig(w)) return RAD_E_STRIDE;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "mul_weight x") ||
        !mslice_t(w, &bufs[1], &offs[1], "mul_weight w") ||
        !mslice_t(y, &bufs[2], &offs[2], "mul_weight y")) return RAD_E_STRIDE;
    DsMulWA args{};
    args.xp = xp; args.yp = yp; args.n = n; args.M = M;
    args.xoff = offs[0]; args.woff = offs[1]; args.yoff = offs[2];
    args.has_row = has_row; args.wf32 = w->dtype == RAD_F32 ? 1 : 0;
    offs[0] = offs[1] = offs[2] = 0;
    const int64_t gx = (n + 255) / 256;
    if (gx < 1 || gx > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_MULW, "mul_weight", s, bufs, offs, 3, &args, sizeof args,
                (uint32_t)gx, (uint32_t)M, 256);
}

/* mhc_post (slice 83): out = bf16(comb * h + post * x) in the reference's accumulation order. */
extern "C" int r4d_rad_mhc_post_bf16(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *h = r4d_opt(a, 1), *post = r4d_opt(a, 2),
                    *comb = r4d_opt(a, 3), *out = r4d_opt(a, 4);
    if (!x || !h || !post || !comb || !out ||
        !x->data || !h->data || !post->data || !comb->data || !out->data) return RAD_E_INVAL;
    const int64_t n = r4d_geti_or(a, "n", 0), hc = r4d_geti_or(a, "hc", 0);
    if (n < 1 || n > 16384 || hc < 2 || hc > 8) return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 || h->dtype != RAD_BF16 || out->dtype != RAD_BF16 ||
        post->dtype != RAD_F32 || comb->dtype != RAD_F32) return RAD_E_DTYPE;
    if (x->rank != 2 || h->rank != 2 || post->rank != 2 || comb->rank != 2 || out->rank != 2)
        return RAD_E_SHAPE;
    const int64_t M = x->shape[0];
    if (M < 1 || M > 65535 || out->data == h->data) return RAD_E_SHAPE;
    if (x->shape[1] != n || h->shape[0] != M || h->shape[1] != hc * n ||
        post->shape[0] != M || post->shape[1] != hc ||
        comb->shape[0] != M || comb->shape[1] != hc * hc ||
        out->shape[0] != M || out->shape[1] != hc * n) return RAD_E_SHAPE;
    int64_t Mm = 0, Mh = 0, Mp = 0, Mc = 0, Mo = 0;
    const int64_t xp = r4d_rows_pitch(x, n, &Mm);
    const int64_t hp = r4d_rows_pitch(h, hc * n, &Mh);
    const int64_t pp = r4d_rows_pitch(post, hc, &Mp);
    const int64_t cp = r4d_rows_pitch(comb, hc * hc, &Mc);
    const int64_t op = r4d_rows_pitch(out, hc * n, &Mo);
    if (xp < 0 || hp < 0 || pp < 0 || cp < 0 || op < 0) return RAD_E_STRIDE;
    if (Mm != M || Mh != M || Mp != M || Mc != M || Mo != M) return RAD_E_SHAPE;
    const int64_t total = M * hc * n;
    if (total < 1 || ((total + 255) / 256) > (int64_t)UINT32_MAX) return RAD_E_SHAPE;
    void* bufs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[5] = {0, 0, 0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "mhc_post x") ||
        !mslice_t(h, &bufs[1], &offs[1], "mhc_post h") ||
        !mslice_t(post, &bufs[2], &offs[2], "mhc_post post") ||
        !mslice_t(comb, &bufs[3], &offs[3], "mhc_post comb") ||
        !mslice_t(out, &bufs[4], &offs[4], "mhc_post out")) return RAD_E_STRIDE;
    DsMhcPostA args{};
    args.M = M; args.n = n; args.hc = hc;
    args.xp = xp; args.hp = hp; args.pp = pp; args.cp = cp; args.op = op;
    return mrun(P_MHC, "mhc_post", s, bufs, offs, 5, &args, sizeof args,
                (uint32_t)((total + 255) / 256), 1, 256);
}

/* cast bf16 -> bf16: same-dtype strided row copy (slice 85). */
extern "C" int r4d_rad_cast_bf16(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *y = r4d_opt(a, 1);
    if (!x || !y || !x->data || !y->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const long long n = r4d_geti_or(a, "n", y->rank >= 1 ? y->shape[y->rank - 1] : 0);
    if (n < 1 || n > INT_MAX) return RAD_E_SHAPE;
    long long M = 0, Mx = 0;
    const long long y_ld = r4d_rows_pitch(y, n, &M);
    const long long x_ld = r4d_rows_pitch(x, n, &Mx);
    if (y_ld < 0 || x_ld < 0) return RAD_E_STRIDE;
    if (M < 1 || Mx < M || x_ld < n || y_ld < n || M > UINT32_MAX || n > UINT32_MAX)
        return RAD_E_SHAPE;
    void* bufs[2] = {nullptr, nullptr};
    int64_t offs[2] = {0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "cast x") ||
        !mslice_t(y, &bufs[1], &offs[1], "cast y")) return RAD_E_STRIDE;
    DsCastA args{};
    args.xp = x_ld; args.yp = y_ld; args.n = n; args.M = M;
    return mrun(P_CAST, "cast", s, bufs, offs, 2, &args, sizeof args,
                (uint32_t)((n + 255) / 256), (uint32_t)M, 256);
}

/* sample_argmax (slice 85): greedy pick over f32 logits, ties to the lowest id. */
extern "C" int r4d_rad_sample_argmax_f32(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *lg = r4d_opt(a, 0), *tok = r4d_opt(a, 2);
    if (!lg || !tok || !lg->data || !tok->data) return RAD_E_INVAL;
    if (lg->dtype != RAD_F32 || tok->dtype != RAD_I32) return RAD_E_DTYPE;
    const long long n_vocab = r4d_geti_or(a, "n_vocab", lg->rank >= 1 ? lg->shape[lg->rank - 1] : 0);
    if (n_vocab < 1 || n_vocab > 0x7fffffffLL) return RAD_E_SHAPE;
    /* rows come from the tensor, not the straight-line M param (the engine hands the band max) */
    long long M = 0;
    const long long ld = r4d_rows_pitch(lg, n_vocab, &M);
    if (ld < 0) return RAD_E_STRIDE;
    if (M < 1 || M > 65535 || ld < n_vocab) return RAD_E_SHAPE;
    if (tok->rank < 1 || tok->rank > RAD_MAX_RANK || !r4d_contig(tok) ||
        rad_tensor_numel(tok) < M)
        return RAD_E_SHAPE;
    const long long tp = tok->stride[0];
    void* bufs[2] = {nullptr, nullptr};
    int64_t offs[2] = {0, 0};
    if (!mslice_t(lg, &bufs[0], &offs[0], "sample_argmax lg") ||
        !mslice_t(tok, &bufs[1], &offs[1], "sample_argmax tok")) return RAD_E_STRIDE;
    DsArgmaxA args{};
    args.ld = ld; args.n = n_vocab; args.tp = tp; args.M = M;
    return mrun(P_ARGMAX, "sample_argmax", s, bufs, offs, 2, &args, sizeof args,
                (uint32_t)M, 1, 256);
}

/* kv_store bf16 into a paged bf16 cache (the DS41 window latent cache), bit-exact copy. */
static int kv_store_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *k = r4d_opt(a, 0), *v = r4d_opt(a, 1), *sm = r4d_opt(a, 2), *kv = r4d_opt(a, 3);
    if (!k || !v || !sm || !kv || !k->data || !v->data || !sm->data || !kv->data)
        return RAD_E_INVAL;
    if (k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || kv->dtype != RAD_BF16 ||
        sm->dtype != RAD_I32) return RAD_E_DTYPE;
    const long hd = r4d_geti_or(a, "head_dim", 0);
    const long block = r4d_geti_or(a, "block_size", 0);
    if (hd < 1 || block < 1 || block > 65535 || hd > 4096) return RAD_E_SHAPE;
    if (kv->rank != 4 || kv->shape[1] != 1 || kv->shape[2] != block ||
        kv->shape[3] < 2 * hd || kv->stride[3] != 1) return RAD_E_SHAPE;
    const long M = (long)rad_tensor_numel(sm);
    if (M < 1 || M > 65535) return RAD_E_SHAPE;
    long long kM = 0, vM = 0;
    const long kp = r4d_rows_pitch(k, hd, &kM), vp = r4d_rows_pitch(v, hd, &vM);
    if (kp < 0 || vp < 0 || kM != M || vM != M) return RAD_E_SHAPE;
    void* bufs[4] = {nullptr, nullptr, nullptr, nullptr};
    int64_t offs[4] = {0, 0, 0, 0};
    if (!mslice_t(k, &bufs[0], &offs[0], "kv_store k") ||
        !mslice_t(v, &bufs[1], &offs[1], "kv_store v") ||
        !mslice_t(sm, &bufs[2], &offs[2], "kv_store sm") ||
        !mslice_t(kv, &bufs[3], &offs[3], "kv_store kv")) return RAD_E_STRIDE;
    DsKvA args{};
    args.hd = hd; args.kp = kp; args.vp = vp;
    args.sb = kv->stride[0]; args.sh = kv->stride[1]; args.so = kv->stride[2]; args.sd = kv->stride[3];
    args.M = M; args.block = (int32_t)block;
    return mrun(P_KVSTORE, "kv_store", s, bufs, offs, 4, &args, sizeof args,
                (uint32_t)((hd + 255) / 256), (uint32_t)M, 256);
}

/* fill: a constant into every element of the output rows. */
static int fill_m(const RadArgs* a, RadStream s, bool bf16) {
    if (!a || a->n_t < 1) return RAD_E_INVAL;
    const RadTensor* y = r4d_opt(a, 0);
    if (!y || !y->data) return RAD_E_INVAL;
    if (y->dtype != (bf16 ? RAD_BF16 : RAD_F32)) return RAD_E_DTYPE;
    const long n = r4d_geti_or(a, "n", 0);
    if (n < 1 || n > 1048576) return RAD_E_SHAPE;
    long long M = 0;
    const long yp = r4d_rows_pitch(y, n, &M);
    if (yp < 0 || M < 1 || M > 65535) return RAD_E_SHAPE;
    void* bufs[2] = {nullptr, nullptr};
    int64_t offs[2] = {0, 0};
    if (!mslice_t(y, &bufs[0], &offs[0], "fill y")) return RAD_E_STRIDE;
    DsFillA args{};
    args.yp = yp; args.n = n; args.M = M; args.val = (float)r4d_getf(a, "value", 0.0);
    return mrun(bf16 ? P_FILL_BF16 : P_FILL_F32, "fill", s, bufs, offs, 1, &args, sizeof args,
                (uint32_t)((n + 255) / 256), (uint32_t)M, 256);
}
extern "C" int r4d_rad_kv_store_bf16(const RadArgs* a, RadStream s) { return kv_store_m(a, s); }
extern "C" int r4d_rad_fill_bf16(const RadArgs* a, RadStream s) { return fill_m(a, s, true); }
extern "C" int r4d_rad_fill_f32(const RadArgs* a, RadStream s) { return fill_m(a, s, false); }

static long long dsl_ldi(const RadTensor* t, int64_t off) {
    if (!t || !t->data) return 0;
    if (t->dtype == RAD_I32) return (long long)((const int32_t*)t->data)[off];
    if (t->dtype == RAD_I64) return (long long)((const int64_t*)t->data)[off];
    if (t->dtype == RAD_F32) return (long long)((const float*)t->data)[off];
    return 0;
}

/* gather_rows bf16: pool[idx[m]] -> y[m] (negative idx -> zeros), the reference's exact copy. */
static int gather_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *idx = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!x || !idx || !y || !x->data || !idx->data || !y->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16 || idx->dtype != RAD_I32) return RAD_E_DTYPE;
    const long n = r4d_geti_or(a, "n", y->rank >= 1 ? y->shape[y->rank - 1] : 0);
    if (n < 1 || n > 65536) return RAD_E_SHAPE;
    long long M = 0, pool = 0;
    const long xp = r4d_rows_pitch(x, n, &pool), yp = r4d_rows_pitch(y, n, &M);
    if (xp < 0 || yp < 0 || M < 1 || M > 65535 || pool < 1) return RAD_E_SHAPE;
    if ((long)rad_tensor_numel(idx) < M) return RAD_E_SHAPE;
    const long ip = idx->rank == 1 ? idx->stride[0] : 1;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "gather x") || !mslice_t(idx, &bufs[1], &offs[1], "gather idx") ||
        !mslice_t(y, &bufs[2], &offs[2], "gather y")) return RAD_E_STRIDE;
    DsGatherA args{}; args.xp = xp; args.yp = yp; args.n = n; args.M = M; args.pool = pool; args.ip = ip;
    return mrun(P_GATHER, "gather_rows", s, bufs, offs, 3, &args, sizeof args,
                (uint32_t)((n + 255) / 256), (uint32_t)M, 256);
}

/* mhc_contract bf16: mean of the hc streams, the reference's order and round. */
static int contract_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor *h = r4d_opt(a, 0), *x = r4d_opt(a, 1);
    if (!h || !x || !h->data || !x->data) return RAD_E_INVAL;
    if (h->dtype != RAD_BF16 || x->dtype != RAD_BF16) return RAD_E_DTYPE;
    const long n = r4d_geti_or(a, "n", x->rank >= 1 ? x->shape[x->rank - 1] : 0);
    const long hc = r4d_geti_or(a, "hc", 0);
    if (n < 1 || n > 65536 || hc < 2 || hc > 8) return RAD_E_SHAPE;
    long long M = 0, hM = 0;
    const long xp = r4d_rows_pitch(x, n, &M), hp = r4d_rows_pitch(h, hc * n, &hM);
    if (xp < 0 || hp < 0 || M < 1 || M > 65535 || hM < M) return RAD_E_SHAPE;
    void* bufs[2] = {nullptr, nullptr};
    int64_t offs[2] = {0, 0};
    if (!mslice_t(h, &bufs[0], &offs[0], "contract h") || !mslice_t(x, &bufs[1], &offs[1], "contract x"))
        return RAD_E_STRIDE;
    DsContractA args{}; args.hp = hp; args.xp = xp; args.n = n; args.hc = hc; args.M = M;
    return mrun(P_CONTRACT, "mhc_contract", s, bufs, offs, 2, &args, sizeof args,
                (uint32_t)((n + 255) / 256), (uint32_t)M, 256);
}

/* rope_table: the reference's own double-precision trig and YaRN blend, written at launch (the
 * rows it writes are idempotent per position, so no stream order is needed). */
static int rope_table_m(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor *pos = r4d_opt(a, 0), *cs = r4d_opt(a, 1);
    if (!pos || !cs || !pos->data || !cs->data) return RAD_E_INVAL;
    if (cs->dtype != RAD_F32) return RAD_E_DTYPE;
    const long rot = r4d_geti_or(a, "rot", 0);
    const long head_dim = r4d_geti_or(a, "head_dim", 0);
    const float theta = (float)r4d_getf(a, "theta", 10000.0);
    const float rscale = (float)r4d_getf(a, "scale", 1.0);
    if (rot < 2 || (rot & 1)) return RAD_E_SHAPE;
    long den = rot;
    if (const char* lad = r4d_gets(a, "ladder")) {
        if (!std::strcmp(lad, "rotary")) den = rot;
        else if (!std::strcmp(lad, "head")) { if (head_dim <= 0) return RAD_E_SHAPE; den = head_dim; }
        else return RAD_E_UNSUPPORTED;
    }
    const float factor = (float)r4d_getf(a, "yarn_factor", 0.0);
    RadYarn y{}; y.factor = factor;
    if (factor != 0.0f) {
        y.low = (float)r4d_getf(a, "yarn_low", 0.0);
        y.high = (float)r4d_getf(a, "yarn_high", 0.0);
        y.magnitude = (float)r4d_getf(a, "yarn_magnitude", 1.0);
    }
    if (!rad_yarn_valid(y) || (y.factor != 0.0f && rscale != 1.0f)) return RAD_E_INVAL;
    const int64_t M = rad_tensor_numel(pos);
    if (M <= 0 || (rad_tensor_numel(cs) % rot)) return RAD_E_SHAPE;
    const int64_t rows = rad_tensor_numel(cs) / rot, half = rot / 2;
    if (half <= 0 || half > 1024) return RAD_E_SHAPE;
    float* dst = (float*)cs->data;
    float invb[1024];
    for (int64_t i = 0; i < half; ++i)
        invb[i] = y.frequency(1.0f / rad_host::pow(theta, (float)(2 * i) / (float)den), (int)i);
    auto putrow = [&](int64_t q) {
        const float p = (float)q / (rscale != 0.0f ? rscale : 1.0f);
        const int64_t cb = rad_host::offlin(cs, q * rot);
        for (int64_t i = 0; i < half; ++i) {
            const float ang = p * invb[i];
            dst[cb + i]        = rad_host::cos(ang) * y.magnitude;
            dst[cb + half + i] = rad_host::sin(ang) * y.magnitude;
        }
    };
    /* Rows also filled ahead by count: positions read from the batch can be a step behind
     * (device-produced), so the named rows alone can miss a prefill chunk's rows. Every cos/sin
     * table is canonical per position, so filling the M rows after the highest named position is
     * always safe; deriving that from the batch keeps this stateless. */
    int64_t hi = -1;
    for (int64_t m = 0; m < M; ++m) {
        const int64_t pp = dsl_ldi(pos, rad_host::offlin(pos, m));
        if (pp < 0 || pp >= rows) continue;
        putrow(pp);
        if (pp > hi) hi = pp;
    }
    if (hi >= 0) {
        const int64_t end = hi + M < rows ? hi + M : rows;
        for (int64_t q = hi + 1; q < end; ++q) putrow(q);
    }
    return RAD_OK;
}

/* qsa_tail_store f32: state[sidx[s]][0][pos[t] % ring] = k[t] for the last ring rows. */
static int qsa_tail_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *k = r4d_opt(a, 0), *po = r4d_opt(a, 1), *cu = r4d_opt(a, 2),
                    *st = r4d_opt(a, 3), *sx = r4d_opt(a, 4);
    if (!k || !po || !cu || !st || !sx || !k->data || !po->data || !cu->data || !st->data || !sx->data)
        return RAD_E_INVAL;
    if (k->dtype != RAD_F32 || st->dtype != RAD_F32 || po->dtype != RAD_I32 || cu->dtype != RAD_I32 ||
        sx->dtype != RAD_I32) return RAD_E_DTYPE;
    const long n = r4d_geti_or(a, "n", k->rank == 2 ? k->shape[1] : 0);
    const long ratio = r4d_geti_or(a, "ratio", 0), ring = r4d_geti_or(a, "ring", 0);
    if (n < 1 || n > 65536 || ratio < 1 || ring < ratio) return RAD_E_SHAPE;
    if (k->rank != 2 || k->shape[1] != n || st->rank != 4 || st->shape[1] != 1 ||
        st->shape[2] < ring || st->shape[3] < n) return RAD_E_SHAPE;
    const long T = k->shape[0];
    const long S = (long)rad_tensor_numel(cu) - 1;
    if (T < 1 || T > 65535 || S < 1 || rad_tensor_numel(po) < T || rad_tensor_numel(sx) < S)
        return RAD_E_SHAPE;
    void* bufs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[5] = {0, 0, 0, 0, 0};
    if (!mslice_t(k, &bufs[0], &offs[0], "tail k") || !mslice_t(po, &bufs[1], &offs[1], "tail pos") ||
        !mslice_t(cu, &bufs[2], &offs[2], "tail cu") || !mslice_t(st, &bufs[3], &offs[3], "tail state") ||
        !mslice_t(sx, &bufs[4], &offs[4], "tail sx")) return RAD_E_STRIDE;
    DsTailA args{};
    args.n = n; args.ratio = ratio; args.ring = ring; args.T = T; args.S = S;
    args.cp = cu->rank == 1 ? cu->stride[0] : 1;
    args.pp = po->rank == 1 ? po->stride[0] : 1;
    args.sx = sx->rank >= 2 ? sx->stride[0] : (sx->rank == 1 ? sx->stride[0] : 1);
    args.k0 = k->stride[0]; args.k1 = k->stride[1];
    args.s0 = st->stride[0]; args.s2 = st->stride[2]; args.s3 = st->stride[3];
    return mrun(P_QSA_TAIL, "qsa_tail_store", s, bufs, offs, 5, &args, sizeof args,
                (uint32_t)((n + 255) / 256), (uint32_t)T, 256);
}

/* qsa_work f32: completing blocks per sequence -> page/bpos/nc and staged keys. */
static int qsa_work_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 11) return RAD_E_INVAL;
    const RadTensor *k = r4d_opt(a, 0), *po = r4d_opt(a, 1), *cu = r4d_opt(a, 2),
                    *tl = r4d_opt(a, 3), *sx = r4d_opt(a, 4), *bt = r4d_opt(a, 5), *rp = r4d_opt(a, 6),
                    *stg = r4d_opt(a, 7), *pg = r4d_opt(a, 8), *bp = r4d_opt(a, 9), *nc = r4d_opt(a, 10);
    if (!k || !po || !cu || !tl || !sx || !bt || !stg || !pg || !bp || !nc ||
        !k->data || !po->data || !cu->data || !tl->data || !sx->data || !bt->data ||
        !stg->data || !pg->data || !bp->data || !nc->data) return RAD_E_INVAL;
    if (rp && rp->data) return RAD_E_UNSUPPORTED; /* DS41's compressor has no M-RoPE components */
    if (k->dtype != RAD_F32 || tl->dtype != RAD_F32 || stg->dtype != RAD_F32 ||
        po->dtype != RAD_I32 || cu->dtype != RAD_I32 || sx->dtype != RAD_I32 ||
        bt->dtype != RAD_I32 || pg->dtype != RAD_I32 || bp->dtype != RAD_I32 ||
        nc->dtype != RAD_I32) return RAD_E_DTYPE;
    const long n = r4d_geti_or(a, "n", k->rank == 2 ? k->shape[1] : 0);
    const long ratio = r4d_geti_or(a, "ratio", 0), ring = r4d_geti_or(a, "ring", 0);
    if (n < 1 || n > 65536 || ratio < 1 || ring < ratio) return RAD_E_SHAPE;
    if (k->rank != 2 || k->shape[1] != n || bt->rank != 2 || stg->rank != 2 || tl->rank != 4 ||
        tl->shape[1] != 1 || tl->shape[2] < ring || tl->shape[3] < n) return RAD_E_SHAPE;
    const long T = k->shape[0];
    const long S = (long)rad_tensor_numel(cu) - 1;
    const long mw = (long)rad_tensor_numel(pg);
    if (T < 1 || T > 65535 || S < 1 || mw < 1 || mw > 65535 || rad_tensor_numel(po) < T ||
        rad_tensor_numel(sx) < S || rad_tensor_numel(nc) < S || rad_tensor_numel(bp) < mw) return RAD_E_SHAPE;
    void* bufs[10] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr};
    int64_t offs[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (!mslice_t(k, &bufs[0], &offs[0], "work k") || !mslice_t(po, &bufs[1], &offs[1], "work pos") ||
        !mslice_t(cu, &bufs[2], &offs[2], "work cu") || !mslice_t(tl, &bufs[3], &offs[3], "work tl") ||
        !mslice_t(sx, &bufs[4], &offs[4], "work sx") || !mslice_t(bt, &bufs[5], &offs[5], "work bt") ||
        !mslice_t(stg, &bufs[6], &offs[6], "work stg") || !mslice_t(pg, &bufs[7], &offs[7], "work pg") ||
        !mslice_t(bp, &bufs[8], &offs[8], "work bp") || !mslice_t(nc, &bufs[9], &offs[9], "work nc"))
        return RAD_E_STRIDE;
    DsQsaWA args{};
    args.n = n; args.ratio = ratio; args.ring = ring; args.T = T; args.S = S;
    args.cp = cu->rank == 1 ? cu->stride[0] : 1;
    args.pp = po->rank == 1 ? po->stride[0] : 1;
    args.sx = sx->rank >= 2 ? sx->stride[0] : (sx->rank == 1 ? sx->stride[0] : 1);
    args.sl0 = tl->stride[0]; args.sl2 = tl->stride[2]; args.sl3 = tl->stride[3];
    args.bt0 = bt->stride[0]; args.bt1 = bt->stride[1];
    args.stg0 = stg->stride[0]; args.stg1 = stg->stride[1];
    args.pgp = pg->rank == 1 ? pg->stride[0] : 1;
    args.bpp = bp->rank == 1 ? bp->stride[0] : 1;
    args.ncp = nc->rank == 1 ? nc->stride[0] : 1;
    args.k0 = k->stride[0]; args.k1 = k->stride[1]; args.mw = mw;
    return mrun(P_QSA_WORK, "qsa_work", s, bufs, offs, 10, &args, sizeof args,
                (uint32_t)mw, 1, 256);
}
extern "C" int r4d_rad_gather_rows(const RadArgs* a, RadStream s) { return gather_m(a, s); }
extern "C" int r4d_rad_mhc_contract_bf16(const RadArgs* a, RadStream s) { return contract_m(a, s); }
extern "C" int r4d_rad_rope_table(const RadArgs* a, RadStream s) { return rope_table_m(a, s); }
extern "C" int r4d_rad_qsa_tail_store(const RadArgs* a, RadStream s) { return qsa_tail_m(a, s); }
extern "C" int r4d_rad_qsa_work(const RadArgs* a, RadStream s) { return qsa_work_m(a, s); }

/* Slice 87: compile the dense MSL library at plugin open (load) rather than on the first prefill. */
extern "C" void r4d_ds41_metal_warm_dense(void) { if (rad_metal_device()) metal_init(); }
