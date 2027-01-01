// bench187: slice-187 Mac prefill MoE 8-row tail tier for q128w2 (candidate kernels
// gg_nax_moe_dev_iq2/iq3_q128w2t8 / ...t8b) vs the slice-184 base (gg_nax_moe_dev_iq2/iq3_q128w2,
// 256 threads) and the slice-146 reference (gg_nax_moe_dev_iq2/iq3_q128w).
// macOS/Metal only, row kernels directly, no radiance build needed. From the repo root:
//   scp tools/bench187.mm hlabs@192.168.1.165:~/m187/ && ssh ... 'cd ~/m187 &&
//     clang++ -O2 -std=c++17 -framework Metal -framework Foundation bench187.mm -o bench187'
//   ~/m187/bench187 <metal path> [reps=9]
// Reuses the real prefill skew dist from bench137/184 (BN/BR/BLO/BHI bucket generator, T=36871,
// 347 active experts, 37 zero, 59 with >160 rows, 201 partial 16-row tail tiles whose rem is 1..8)
// and a 96-row uniform control; measures gate_up iq2/iq3 and down iq2/iq3 at both dists, prints
// interleaved medians (2 warmup + reps) and bit-diff / rel_l2 of each candidate vs the base
// q128w2 (and ref q128w vs base). Run it on the unmodified repo .metal (base vs ref only) or on
// a copy with candidate kernels appended (cand_t8 = per-warp tail8 design, cand_t8b = chunk-level
// tail8 design); missing candidate kernels (e.g. ...t8b if not landed in the repo .metal) are
// skipped with a note.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
#include <string>

struct GgMoeArgs { long x_ld, w_ld, w_es, y_ld, M, N, K, ne, top_k, a_sorted, AR, type, table, nslots; };

static id<MTLDevice> dev; static id<MTLCommandQueue> q; static NSMutableArray* keep;
static id<MTLBuffer> mk(size_t n){ id<MTLBuffer> b=[dev newBufferWithLength:n options:MTLResourceStorageModeShared]; if(!b){printf("nil %zu\n",n);exit(1);} [keep addObject:b]; return b; }
static void fill_u8(id<MTLBuffer> b, size_t n, unsigned seed){ unsigned char* p=(unsigned char*)[b contents]; unsigned s=seed; for(size_t i=0;i<n;i++){ s=s*1103515245u+12345u; p[i]=(unsigned char)((s>>16)&255u); } }
static float bf2f(unsigned short u){ unsigned v=(unsigned)u<<16; float f; memcpy(&f,&v,4); return f; }
static double med(std::vector<double> v){ std::sort(v.begin(),v.end()); return v[v.size()/2]; }

// real prefill skew dist: exact bucket generator from ~/m137/bench137.mm (60 unique MOHIST histograms)
static const int BN[8] = {37, 67, 36, 51, 59, 36, 39, 59};
static const int BR[8] = {0, 261, 446, 1213, 2782, 2825, 4812, 24526};
static const int BLO[8] = {0, 1, 9, 17, 33, 65, 97, 161};
static const int BHI[8] = {0, 8, 16, 32, 64, 96, 160, 1900};
static std::vector<int> bucket_counts(int bi, double* sum_out){
    const int n = BN[bi], R = BR[bi];
    std::vector<double> w(n, 0.0);
    if (n == 0 || R == 0) { *sum_out = 0; return std::vector<int>(n, 0); }
    unsigned s = 7777u + 131u * (unsigned)bi;
    for (int j = 0; j < n; ++j) {
        s = s * 1664525u + 1013904223u;
        double u = (double)(s >> 8) / 16777216.0;
        w[j] = (bi == 7) ? pow((double)(j + 1) / (double)n, -0.5) * (0.6 + 0.8 * u) : (0.75 + 0.5 * u);
    }
    std::vector<int> v(n, 0);
    for (int it = 0; it < 30; ++it) {
        double sw = 0; for (double x : w) sw += x;
        if (sw <= 0) break;
        long tot = 0;
        for (int j = 0; j < n; ++j) {
            double x = w[j] / sw * R;
            int a = (int)std::llround(x);
            if (a < BLO[bi]) a = BLO[bi];
            if (a > BHI[bi]) a = BHI[bi];
            v[j] = a; tot += a;
        }
        long d = R - tot;
        if (d == 0) break;
        for (int k = 0; k < (int)std::abs(d); ++k) {
            int j = (int)((k * 37 + it * 11) % n);
            if (d > 0 && v[j] < BHI[bi]) v[j]++;
            else if (d < 0 && v[j] > BLO[bi]) v[j]--;
        }
    }
    *sum_out = 0; for (int x : v) *sum_out += x;
    return v;
}
static std::vector<int> real_cnt(int NE){
    std::vector<int> cnt(NE, 0); int e = 0;
    for (int bi = 0; bi < 8; ++bi) {
        double ss = 0; std::vector<int> v = bucket_counts(bi, &ss);
        for (size_t j = 0; j < v.size() && e < NE; ++j) cnt[e++] = v[j];
    }
    return cnt;
}
static std::vector<int> unif_cnt(int NE){ std::vector<int> c(NE, 96); return c; }

static id<MTLComputePipelineState> pipe(id<MTLLibrary> lib, const char* name){
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) return nil;
    NSError* e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!p) { printf("pipe err %s %s\n", name, e.localizedDescription.UTF8String); exit(1); }
    return p;
}
static void dispatch1(id<MTLComputePipelineState> p, id<MTLBuffer>* b, GgMoeArgs* a,
                      int gx, int gy){
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p];
        for (int i = 0; i < 6; ++i) [e setBuffer:b[i] offset:0 atIndex:i];
        [e setBytes:a length:sizeof(*a) atIndex:6];
        [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) printf("err %s\n", cb.error.localizedDescription.UTF8String);
    }
}
static double time1(id<MTLComputePipelineState> p, id<MTLBuffer>* b, GgMoeArgs* a,
                    int gx, int gy){
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    for (int i = 0; i < 6; ++i) [e setBuffer:b[i] offset:0 atIndex:i];
    [e setBytes:a length:sizeof(*a) atIndex:6];
    [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    auto t0 = std::chrono::steady_clock::now();
    [cb commit]; [cb waitUntilCompleted];
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
static void add_off(const std::vector<int>& cnt, id<MTLBuffer> bo){
    int* p = (int*)[bo contents]; long r = 0;
    for (size_t i = 0; i < cnt.size(); ++i) { p[i] = (int)r; r += cnt[i]; }
    p[cnt.size()] = (int)r;
}
static void diffbuf(id<MTLBuffer> b0, id<MTLBuffer> b1, size_t n){
    const unsigned short* p0 = (const unsigned short*)[b0 contents];
    const unsigned short* p1 = (const unsigned short*)[b1 contents];
    size_t diff = 0, nonfin = 0; double s2 = 0, d2 = 0, dmax = 0;
    for (size_t i = 0; i < n; ++i) if (p0[i] != p1[i]) {
        diff++; float x = bf2f(p0[i]), y = bf2f(p1[i]);
        if (!std::isfinite(x) || !std::isfinite(y)) { nonfin++; continue; }
        double d = (double)x - (double)y; s2 += (double)x * x; d2 += d * d;
        if (fabs(d) > dmax) dmax = fabs(d);
    }
    printf("   diff %zu/%zu nonfin %zu max|d| %.3e rel_l2 %.3e\n", diff, n, nonfin, dmax, s2 > 0 ? sqrt(d2 / s2) : 0.0);
}
int main(int argc, char** argv){ @autoreleasepool {
    setbuf(stdout, NULL); keep = [NSMutableArray new];
    dev = MTLCreateSystemDefaultDevice(); q = [dev newCommandQueue];
    if (argc < 2) { printf("usage: bench187 i8.metal [reps=9]\n"); return 2; }
    NSError* e = nil;
    NSString* s = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]
                                             encoding:NSUTF8StringEncoding error:&e];
    if (!s) { printf("read %s: %s\n", argv[1], e.localizedDescription.UTF8String); return 1; }
    int reps = argc > 2 ? atoi(argv[2]) : 9;
    MTLCompileOptions* opt = [MTLCompileOptions new]; opt.languageVersion = (MTLLanguageVersion)(4 << 16);
    id<MTLLibrary> lib = [dev newLibraryWithSource:s options:opt error:&e];
    if (!lib) { printf("lib err %s\n", e.localizedDescription.UTF8String); return 1; }
    printf("dev %s maxTgMem=%lu reps=%d threads=256\n", dev.name.UTF8String,
           (unsigned long)dev.maxThreadgroupMemoryLength, reps);

    const long NE = 384, TOPK = 6;
    { std::vector<int> cr = real_cnt((int)NE); long Tr = 0; int z = 0, h = 0, t8 = 0;
      for (int c : cr) { Tr += c; if (c == 0) z++; if (c > 160) h++; if (c > 0 && (c % 16) != 0 && (c % 16) <= 8) t8++; }
      printf("real dist T=%ld active=%d zero=%d hot(>160)=%d tail8_tiles=%d\n", Tr, (int)NE - z, z, h, t8); }
    struct Shape { const char* name; long N, K, bb; int type; };
    const Shape shapes[4] = {
        {"gate_up_iq2", 4608, 5120, 66, 4},
        {"gate_up_iq3", 4608, 5120, 98, 6},
        {"down_iq2",    5120, 2304, 66, 4},
        {"down_iq3",    5120, 2304, 98, 6},
    };
    const char* armn[4] = {"base_w2", "cand_t8", "cand_t8b", "ref_w"};
    for (int si = 0; si < 4; ++si) {
        const Shape& sh = shapes[si];
        const long N = sh.N, K = sh.K, w_ld = K / 256 * sh.bb, w_es = N * w_ld;
        const bool gate = sh.name[0] == 'g';
        const char* bname  = sh.type == 4 ? "gg_nax_moe_dev_iq2_q128w2" : "gg_nax_moe_dev_iq3_q128w2";
        const char* cname  = sh.type == 4 ? "gg_nax_moe_dev_iq2_q128w2t8" : "gg_nax_moe_dev_iq3_q128w2t8";
        const char* c2name = sh.type == 4 ? "gg_nax_moe_dev_iq2_q128w2t8b" : "gg_nax_moe_dev_iq3_q128w2t8b";
        const char* rname  = sh.type == 4 ? "gg_nax_moe_dev_iq2_q128w" : "gg_nax_moe_dev_iq3_q128w";
        id<MTLComputePipelineState> ps[4];
        ps[0] = pipe(lib, bname); ps[1] = pipe(lib, cname); ps[2] = pipe(lib, c2name); ps[3] = pipe(lib, rname);
        if (!ps[0] || !ps[3]) { printf("%s missing base/ref pipe\n", sh.name); return 1; }
        int na = 0; int act[4];
        for (int i = 0; i < 4; ++i) act[i] = ps[i] ? 1 : 0;
        if (!ps[1]) printf("note: %s missing cand_t8, skipped\n", cname);
        if (!ps[2]) printf("note: %s missing cand_t8b, skipped\n", c2name);
        std::vector<int> cntr = real_cnt((int)NE), cntu = unif_cnt((int)NE);
        long Tr = 0, Tu = 0; for (int c : cntr) Tr += c; for (int c : cntu) Tu += c;
        long Tmax = Tr > Tu ? Tr : Tu;
        id<MTLBuffer> bxq = mk((size_t)(Tmax + 128) * K), bxs = mk((size_t)(Tmax + 128) * (K / 128) * 4);
        id<MTLBuffer> bw = mk((size_t)NE * w_es + 256), btab = mk(8 * NE);
        id<MTLBuffer> boffr = mk((NE + 1) * 4), boffu = mk((NE + 1) * 4);
        id<MTLBuffer> by0 = mk((size_t)Tmax * N * 2), by1 = mk((size_t)Tmax * N * 2);
        fill_u8(bxq, (size_t)(Tmax + 128) * K, 11);
        fill_u8(bw, (size_t)NE * w_es, 23);
        memset([btab contents], 0, 8 * NE);
        { float* p = (float*)[bxs contents]; for (size_t i = 0; i < (size_t)(Tmax + 128) * (K / 128); ++i) p[i] = 0.01f; }
        add_off(cntr, boffr); add_off(cntu, boffu);
        id<MTLBuffer> bs[2] = {boffr, boffu}; long Td[2] = {Tr, Tu}; const char* dn[2] = {"real", "uniform96"};
        for (int di = 0; di < 2; ++di) {
            GgMoeArgs a{}; a.x_ld = K; a.w_ld = w_ld; a.w_es = w_es; a.y_ld = N;
            long AR = (Td[di] + TOPK - 1) / TOPK + 1; long xrows = gate ? AR : Td[di];
            a.M = xrows; a.N = N; a.K = K; a.ne = NE; a.top_k = TOPK;
            a.a_sorted = gate ? 0 : 1; a.AR = xrows; a.type = sh.type; a.table = 0;
            a.nslots = (Td[di] + 31) / 32 + NE;
            id<MTLBuffer> b[6] = {bxq, bxs, bw, btab, bs[di], by1};
            const int gx = (int)(N / 64), gy = (int)NE;
            for (int i = 0; i < 4; ++i) if (act[i]) { dispatch1(ps[i], b, &a, gx, gy); dispatch1(ps[i], b, &a, gx, gy); }
            std::vector<double> ts[4];
            for (int r = 0; r < reps; ++r) {
                for (int i = 0; i < 4; ++i) {
                    const int arm = (i + r) & 3;
                    if (!act[arm]) continue;
                    ts[arm].push_back(time1(ps[arm], b, &a, gx, gy));
                }
            }
            const double tb = med(ts[0]);
            for (int i = 0; i < 4; ++i) {
                if (!act[i]) continue;
                const double ti = med(ts[i]);
                printf("%-12s %-9s %-9s %8.3f ms  base/arm %6.3fx  T=%ld\n",
                       sh.name, dn[di], armn[i], ti, tb / ti, Td[di]);
            }
            // exactness: base vs each other arm
            memset([by0 contents], 0, (size_t)Td[di] * N * 2);
            memset([by1 contents], 0, (size_t)Td[di] * N * 2);
            b[5] = by0; dispatch1(ps[0], b, &a, gx, gy);
            const size_t n = (size_t)Td[di] * N;
            for (int i = 1; i < 4; ++i) {
                if (!act[i]) continue;
                memset([by1 contents], 0, (size_t)Td[di] * N * 2);
                b[5] = by1; dispatch1(ps[i], b, &a, gx, gy);
                printf("   %s vs base_w2 (%s %s T=%ld):", armn[i], sh.name, dn[di], Td[di]);
                diffbuf(by0, by1, n);
            }
            fflush(stdout);
        }
        [keep removeAllObjects];
    }
    return 0;
}}
