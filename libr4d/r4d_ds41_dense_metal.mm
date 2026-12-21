/* r4d_ds41_dense_metal.mm -- Metal launch path of the DS41 dense rows (slice 77): the plain
 * bf16 gemm_nt (q_b/wo_b), gemm_nt_f32 (compressor), rmsnorm_bf16, mhc_post_bf16, the bf16->bf16
 * staging cast and sample_argmax (slice 85). The MSL is r4d_ds41_dense.metal, embedded at
 * configure time; each shim validates as its generic/HIP row does and launches one pipeline per
 * row. */
#include "r4d_plugin.h"
#include "rad_metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "r4d_ds41_dense_metal_src.inc"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdio>

namespace {

struct DsDenseGemmA { int64_t x_ld, w_ld, y_ld, M, N, K, ng; int32_t yf32; };
struct DsDenseNormA { int64_t x_ld, y_ld, n, M; int32_t wmode; float eps, wadd, mult; };
struct DsMhcPostA { int64_t M, n, hc, xp, hp, pp, cp, op; };
struct DsCastA { int64_t xp, yp, n, M; };
struct DsArgmaxA { int64_t ld, n, tp, M; };
struct DsKvA { int64_t hd, kp, vp, sb, sh, so, sd, M; int32_t block; };
struct DsFillA { int64_t yp, n, M; float val; };

enum {
    P_GB = 0, P_GB1 = 1, P_GB2 = 2, P_GB3 = 3, P_GB4 = 4, P_GB5 = 5, P_GB6 = 6,
    P_GF = 7, P_GF1 = 8, P_GF2 = 9, P_GF3 = 10, P_GF4 = 11, P_GF5 = 12, P_GF6 = 13,
    P_FT1, P_FT2, P_FT3, P_FT4, P_NORM, P_MHC, P_CAST, P_ARGMAX, P_KVSTORE, P_FILL_BF16, P_FILL_F32,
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
};

static id<MTLLibrary> g_lib = nil;
static id<MTLComputePipelineState> g_pipes[P_COUNT];
static bool g_inited = false;
static bool g_ok = false;

static void mlog_err(NSError* e) {
    if (!e) return;
    std::fprintf(stderr, "[libr4d metal dense] %s\n", e.localizedDescription.UTF8String);
}

static void metal_init() {
    if (g_inited) return;
    g_inited = true;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)rad_metal_device();
        if (!dev) { std::fprintf(stderr, "[libr4d metal dense] no Metal device\n"); return; }
        NSString* src = [NSString stringWithUTF8String:kDenseMslSource];
        NSError* err = nil;
        g_lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!g_lib) { mlog_err(err); return; }
        bool ok = true;
        for (int i = 0; i < P_COUNT; ++i) {
            id<MTLFunction> fn = [g_lib newFunctionWithName:
                [NSString stringWithUTF8String:kPipeNames[i]]];
            if (!fn) { std::fprintf(stderr, "[libr4d metal dense] missing %s\n", kPipeNames[i]);
                ok = false; continue; }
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
    args.M = M; args.N = N; args.K = K; args.ng = ng; args.yf32 = yf32;
    /* Row-tile bucket: M <= 6 gets its exact template, taller matrices tile 8 rows a threadgroup
     * (the weight row read once per tile instead of once per activation row). */
    const int bucket = M == 1 ? 0 : M == 2 ? 1 : M == 3 ? 2 : M == 4 ? 3 : M == 5 ? 4 :
                       M == 6 ? 5 : 6;
    long long gy = bucket < 6 ? 1 : (M + 7) / 8;
    int which = (wmode ? P_GF : P_GB) + bucket;
    if (f32_op) {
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
    return mrun(which, who, s, bufs, offs, 3, &args, sizeof args,
                (uint32_t)ng, (uint32_t)gy, 128);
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

/* Slice 87: compile the dense MSL library at plugin open (load) rather than on the first prefill. */
extern "C" void r4d_ds41_metal_warm_dense(void) { if (rad_metal_device()) metal_init(); }
