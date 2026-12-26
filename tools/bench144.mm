// bench144: the coupled-verify step's two slow ops, benched at their real shapes.
// macOS/Metal only; row kernels directly, no radiance build needed. From the repo root:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench144.mm -o /tmp/bench144
//   /tmp/bench144 libr4d/r4d_ds41_dense.metal
// Part A: gemm_nt bf16 N=5120 K=15360 (dspark.fc.weight) at M=1..6 and M=21, the m1..m6 and m8
// row kernels (the row the 5120x15360 dspark.fc op hits). Part B: host sample_topk over
// n_vocab=129280 with n_cand=1024, old (1024 x topk_next) vs one-pass top-k on the same row.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <unistd.h>
#include <algorithm>
struct DsDenseGemm { long x_ld, w_ld, y_ld, M, N, K, ng; long xoff, woff, yoff; int yf32; };

static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static NSMutableArray* keep;
static id<MTLBuffer> mk(size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b) { printf("nil %zu\n", n); exit(1); }
    [keep addObject:b];
    return b;
}
static void fill_bf_us(id<MTLBuffer> b, size_t n, unsigned seed) {
    unsigned short* p = (unsigned short*)[b contents];
    unsigned s = seed;
    for (size_t i = 0; i < n; i++) {
        s = s * 1103515245u + 12345u;
        unsigned e = 124u + (s >> 24) % 5u;
        p[i] = (unsigned short)((((s >> 28) & 1u) << 15) | (e << 7) | ((s >> 16) & 0x7fu));
    }
}
static id<MTLComputePipelineState> pipe(id<MTLLibrary> lib, const char* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { printf("missing %s\n", name); exit(1); }
    NSError* e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!p) { printf("pipe err %s %s\n", name, e.localizedDescription.UTF8String); exit(1); }
    return p;
}
static double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static double time_gemm(id<MTLComputePipelineState> p, id<MTLBuffer> b0, id<MTLBuffer> b1,
                        id<MTLBuffer> b2, DsDenseGemm av, int gx, int gy, int reps, bool threads) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    id<MTLBuffer> bufs[3] = {b0, b1, b2};
    for (int i = 0; i < 3; i++) [e setBuffer:bufs[i] offset:0 atIndex:i];
    [e setBytes:&av length:sizeof av atIndex:3];
    for (int r = 0; r < reps; r++) {
        if (threads) [e dispatchThreads:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        else [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
    [e endEncoding];
    auto t0 = std::chrono::steady_clock::now();
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) printf("err %s\n", cb.error.localizedDescription.UTF8String);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
}

static double time_gemm_at(id<MTLComputePipelineState> p, id<MTLBuffer> b0, id<MTLBuffer> b1,
                           id<MTLBuffer> b2, DsDenseGemm av, int gx, int gy, NSUInteger bind_off) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:b0 offset:0 atIndex:0];
    [e setBuffer:b1 offset:bind_off atIndex:1];
    [e setBuffer:b2 offset:0 atIndex:2];
    [e setBytes:&av length:sizeof av atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding];
    auto t0 = std::chrono::steady_clock::now();
    [cb commit];
    [cb waitUntilCompleted];
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

/* Part B: the host sample_topk shape. libref's loop calls topk_next 1024 times over 129280 logits
 * (1024 x 129280 scalar compares); the one-pass grows a sorted 1024-set from the first 1024
 * columns and then compares each remaining column against the set's smallest value. Ties keep the
 * lower id (strict >), so every id/value pair matches the repeated topk_next contract. */
static inline bool topk_next_ref(const float* v, long n, float* pv, long* pi) {
    float best_v = 0.0f; long best_i = -1;
    for (long i = 0; i < n; ++i) {
        const float x = v[i];
        if (std::isnan(x)) continue;
        if (x > *pv) continue;
        if (x == *pv && i <= *pi) continue;
        if (best_i < 0 || x > best_v) { best_v = x; best_i = i; }
    }
    if (best_i < 0) return false;
    *pv = best_v; *pi = best_i;
    return true;
}
static void sample_topk_loops(const float* v, long n, long k, int32_t* ci, float* cv) {
    float pv = INFINITY; long pi = -1;
    for (long r = 0; r < k; ++r) {
        const bool ok = topk_next_ref(v, n, &pv, &pi);
        ci[r] = ok ? (int32_t)pi : -1;
        cv[r] = ok ? pv : -INFINITY;
    }
}
static void sample_topk_onepass(const float* v, long n, long k, int32_t* ci, float* cv) {
    std::vector<float> tv((size_t)k);
    std::vector<int32_t> ti((size_t)k);
    long n_seed = 0;
    auto insert = [&](float x, int32_t id) {
        long j;
        if (n_seed < k) j = n_seed++;
        else j = k - 1;
        while (j > 0 && x > tv[(size_t)j - 1]) { tv[(size_t)j] = tv[(size_t)j - 1]; ti[(size_t)j] = ti[(size_t)j - 1]; --j; }
        tv[(size_t)j] = x; ti[(size_t)j] = id;
    };
    const long seed = std::min(k, n);
    for (long i = 0; i < seed; ++i) insert(v[i], (int32_t)i);
    for (long i = seed; i < n; ++i)
        if (v[i] > tv[(size_t)k - 1]) insert(v[i], (int32_t)i);
    for (long j = 0; j < k; ++j) {
        ci[j] = j < n_seed ? ti[(size_t)j] : -1;
        cv[j] = j < n_seed ? tv[(size_t)j] : -INFINITY;
    }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        keep = [NSMutableArray new];
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]
                                                   encoding:NSUTF8StringEncoding error:nil];
        NSError* err = nil;
        MTLCompileOptions* opt = [MTLCompileOptions new];
        opt.languageVersion = (MTLLanguageVersion)(4 << 16);
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
        if (!lib) { printf("lib %s\n", err.localizedDescription.UTF8String); return 1; }

        /* Part A: gemm_nt bf16 at N=5120 K=15360. */
        const long N = 5120, K = 15360;
        struct Row { const char* name; long M; int which; int gx; int gy; };
        Row rows[] = {
            {"ds_gemm_nt_bf16_m1", 1, 0, (N + 3) / 4, 1}, {"ds_gemm_nt_bf16_m2", 2, 1, (N + 3) / 4, 1},
            {"ds_gemm_nt_bf16_m3", 3, 2, (N + 3) / 4, 1}, {"ds_gemm_nt_bf16_m4", 4, 3, (N + 3) / 4, 1},
            {"ds_gemm_nt_bf16_m5", 5, 4, (N + 3) / 4, 1}, {"ds_gemm_nt_bf16_m6", 6, 5, (N + 3) / 4, 1},
            {"ds_gemm_nt_bf16_m8", 21, 6, (N + 15) / 16, 3},
        };
        id<MTLBuffer> aw = mk((size_t)N * (size_t)K * 2), ax = mk((size_t)21 * (size_t)K * 2),
                      ay = mk((size_t)21 * (size_t)N * 2);
        fill_bf_us(aw, (size_t)N * (size_t)K, 99);
        fill_bf_us(ax, (size_t)21 * (size_t)K, 77);
        for (Row& r : rows) {
            id<MTLComputePipelineState> p = pipe(lib, r.name);
            DsDenseGemm a{};
            a.x_ld = K; a.w_ld = K; a.y_ld = N; a.M = r.M; a.N = N; a.K = K; a.ng = (N + 3) / 4; a.yf32 = 0;
            a.xoff = 0; a.woff = 0; a.yoff = 0;
            time_gemm(p, ax, aw, ay, a, r.gx, r.gy, 3, false);
            std::vector<double> t;
            for (int i = 0; i < 7; ++i) t.push_back(time_gemm(p, ax, aw, ay, a, r.gx, r.gy, 20, false));
            printf("GEMM_NT_BF16 N=%ld K=%ld M=%ld row=%s gx=%d gy=%d med=%.4f ms\n", N, K, r.M,
                   r.name, r.gx, r.gy, med(t));
        }

        /* The offset trap: the engine's weight arena puts dspark.fc at a ~150 GiB setBuffer offset and
         * that pays a GPU page-mapping cost on every cold launch; adding the same offset in the
         * shader at bind offset 0 does not. 4 GiB already reproduces it, clear of the 150 GiB arena;
         * argv[2] is the offset in MiB (the engine's is ~150000). */
        {
            const NSUInteger big = (NSUInteger)(argc > 2 ? atoll(argv[2]) : 4096) << 20;
            id<MTLBuffer> ow = mk((size_t)big + (size_t)N * (size_t)K * 2);
            unsigned short* wp = (unsigned short*)((unsigned char*)[ow contents] + big);
            unsigned su = 99;
            for (size_t i = 0; i < (size_t)N * (size_t)K; i++) {
                su = su * 1103515245u + 12345u;
                unsigned e = 124u + (su >> 24) % 5u;
                wp[i] = (unsigned short)((((su >> 28) & 1u) << 15) | (e << 7) | ((su >> 16) & 0x7fu));
            }
            id<MTLComputePipelineState> p3 = pipe(lib, "ds_gemm_nt_bf16_m3");
            id<MTLBuffer> y_arm[2] = { mk((size_t)3 * N * 2), mk((size_t)3 * N * 2) };
            for (int arm = 0; arm < 2; ++arm) {
                DsDenseGemm av{}; av.x_ld = K; av.w_ld = K; av.y_ld = N; av.M = 3; av.N = N; av.K = K;
                av.ng = (N + 3) / 4; av.yf32 = 0; av.xoff = 0; av.yoff = 0;
                av.woff = arm == 0 ? 0 : (long)big;
                usleep(2000000);
                printf("GEMM_NT_OFFSET offset=%ld MiB arm=%s cold=%.3f ms\n", (long)(big >> 20),
                       arm == 0 ? "bind-offset" : "arg-offset",
                       time_gemm_at(p3, ax, ow, y_arm[arm], av, (int)((N + 3) / 4), 1, arm == 0 ? big : 0));
            }
            const unsigned short* pa = (const unsigned short*)[y_arm[0] contents];
            const unsigned short* pb = (const unsigned short*)[y_arm[1] contents];
            long ydiff = 0;
            for (long i = 0; i < 3 * N; ++i) ydiff += pa[i] != pb[i];
            printf("GEMM_NT_OFFSET bitdiff=%ld\n", ydiff);
        }

        /* Part B: host sample_topk n_vocab=129280 n_cand=1024. */
        const long nv = 129280, nc = 1024;
        std::vector<float> v((size_t)nv);
        unsigned s = 12345u;
        for (long i = 0; i < nv; ++i) {
            s = s * 1103515245u + 12345u;
            v[(size_t)i] = ((float)(s >> 8) / 16777216.0f) * 4.0f - 2.0f;
            if (i % 4000 == 7) v[(size_t)i] = 9.0f;   /* ties every 4000 */
        }
        std::vector<int32_t> ci((size_t)nc), ci2((size_t)nc);
        std::vector<float> cv((size_t)nc), cv2((size_t)nc);
        for (int w = 0; w < 3; ++w) { sample_topk_loops(v.data(), nv, nc, ci.data(), cv.data()); sample_topk_onepass(v.data(), nv, nc, ci2.data(), cv2.data()); }
        long bad = 0;
        for (long r = 0; r < nc; ++r) if (ci[r] != ci2[r] || memcmp(&cv[r], &cv2[r], 4) != 0) ++bad;
        auto bench = [&](void (*fn)(const float*, long, long, int32_t*, float*), std::vector<int32_t>& ci_, std::vector<float>& cv_) {
            std::vector<double> t;
            for (int i = 0; i < 9; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                fn(v.data(), nv, nc, ci_.data(), cv_.data());
                t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            return med(t);
        };
        printf("SAMPLE_TOPK n_vocab=%ld n_cand=%ld bitdiff=%ld old=%.3f ms onepass=%.3f ms\n", nv, nc,
               bad, bench(sample_topk_loops, ci, cv), bench(sample_topk_onepass, ci2, cv2));
    }
    return 0;
}
