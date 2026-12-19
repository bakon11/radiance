/* r4d_ds41_dense_metal.mm -- Metal launch path of the DS41 dense rows (slice 77): the plain
 * bf16 gemm_nt (q_b/wo_b), gemm_nt_f32 (compressor) and rmsnorm_bf16 ops. The MSL is
 * r4d_ds41_dense.metal, embedded at configure time; each shim validates as its generic/HIP row
 * does and launches one pipeline per row. */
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

enum { P_GEMM_BF16, P_GEMM_F32, P_NORM, P_COUNT };
static const char* const kPipeNames[P_COUNT] = {
    "ds_gemm_nt_bf16", "ds_gemm_nt_f32", "ds_rmsnorm_bf16",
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
    id<MTLComputePipelineState> pipe = g_pipes[which];
    void* qh = rad_metal_queue(s);
    if (!s || !qh) return RAD_E_INVAL;
    int rc = RAD_OK;
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)qh;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
        if (!cb || !enc) { rc = RAD_E_DEVICE; }
        else {
            [enc setComputePipelineState:pipe];
            for (int i = 0; i < nb; ++i)
                [enc setBuffer:(__bridge id<MTLBuffer>)bufs[i] offset:(NSUInteger)offs[i]
                        atIndex:(NSUInteger)i];
            [enc setBytes:args length:args_sz atIndex:(NSUInteger)nb];
            MTLSize g = MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, 1);
            MTLSize t = MTLSizeMake((NSUInteger)tg, 1, 1);
            [enc dispatchThreadgroups:g threadsPerThreadgroup:t];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] == MTLCommandBufferStatusError) { mlog_err([cb error]); rc = RAD_E_DEVICE; }
        }
    }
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
    if (ng > UINT32_MAX || (long long)M > (long long)UINT32_MAX / ng) return RAD_E_SHAPE;
    DsDenseGemmA args{};
    args.x_ld = x_ld; args.w_ld = w_ld; args.y_ld = y_ld;
    args.M = M; args.N = N; args.K = K; args.ng = ng; args.yf32 = yf32;
    return mrun(wmode ? P_GEMM_F32 : P_GEMM_BF16, who, s, bufs, offs, 3, &args, sizeof args,
                (uint32_t)(ng * M), 1, 128);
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
