// bench185: slice-185 prototypes (4-simdgroup shared-tensor attention tile) on the 164 K=32
// kernel, same chunk shape as bench164: M=6144 H=64 D=512 win=128 topk=512 lf8, ratios 1/2.
// Each arm is compiled as the repo r4d_ds41_attn.metal plus the arm's kernel appended, and its
// output compared bit-for-bit against the unmodified kernel:
//   full    tree kernel ds_attn_sparse_sink_nax_lf8_ws (bit-exact reference)
//   4sg_a   prototype A (4-simdgroup shared-tensor tile, 2-way cross-sgroup reduce) — 17.5 ms @M=6144
//   4sg_b   prototype B (4-simdgroup tile, 16 KiB chunked keys; tools/arm185_b.metal)
//   4sg_c   prototype B + 16-key cooperative tile (same bench, arm185_c snippet) — 29.3 ms @M=6144
// macOS/Metal only:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench185.mm -o ~/m185/bench185
//   ~/m185/bench185 libr4d/r4d_ds41_attn.metal tools/arm185_b.metal [M]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>
#include <utility>
#include <algorithm>

struct DsAttnA {
    long qr, outr, wbtr, wbtc, nwblk, cbtr, cbtc, ncblk, selr, selc, wus, ps, cs, sks;
    int nwbt, bs, ncbt, cbs, ratio, S, M, H, win, nk, cslot, lf8, comp;
    float scale;
    int splits;
    long o_cp, o_cst, o_tab, ops;
    int o_rot, o_off, o_block, fuse, vec;
};
static id<MTLDevice> dev;
static id<MTLCommandQueue> q;
static NSMutableArray* keep;
static id<MTLBuffer> mk(size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b) { printf("nil buf %zu\n", n); exit(1); }
    [keep addObject:b];
    return b;
}
static double bench(id<MTLComputePipelineState> pw, id<MTLComputePipelineState> pk,
                    NSArray<id<MTLBuffer>>* bs, int nb, const void* args, size_t asz,
                    int wgx, int kgx, int kgy, int tpt, int reps, bool widen) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    for (int r = 0; r < reps; ++r) {
        if (widen) {
            [e setComputePipelineState:pw];
            /* widen kernel wants cc/cbt/kw at buffers 0/1/2 (r4d_ds41_attn.metal:5538) */
            [e setBuffer:bs[4] offset:0 atIndex:0];
            [e setBuffer:bs[5] offset:0 atIndex:1];
            [e setBuffer:bs[11] offset:0 atIndex:2];
            [e setBytes:args length:asz atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(wgx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [e setComputePipelineState:pk];
        for (int j = 0; j < nb; ++j) [e setBuffer:bs[j] offset:0 atIndex:j];
        [e setBytes:args length:asz atIndex:nb];
        [e dispatchThreadgroups:MTLSizeMake(kgx, kgy, 1) threadsPerThreadgroup:MTLSizeMake(tpt, 1, 1)];
    }
    [e endEncoding];
    auto t0 = std::chrono::steady_clock::now();
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) printf("cb err %s\n", cb.error.localizedDescription.UTF8String);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
}
static float bf2f(unsigned short u) { unsigned v = (unsigned)u << 16; float f; memcpy(&f, &v, 4); return f; }
static float e4a_cpu(unsigned b) {
    unsigned s = (b & 0x80u) << 24, e = (b >> 3) & 0xfu, m = b & 0x7u;
    if (b == 0x7fu || b == 0xffu) { unsigned v = s | 0x7fc00000u; float f; memcpy(&f, &v, 4); return f; }
    if (e == 0u) { float b0 = (float)m * (1.0f / 512.0f); unsigned v; memcpy(&v, &b0, 4); v |= s; float f; memcpy(&f, &v, 4); return f; }
    unsigned v = s | ((e + 120u) << 23) | (m << 20); float f; memcpy(&f, &v, 4); return f;
}
static unsigned short f2bf(float f) {
    unsigned bits; memcpy(&bits, &f, 4);
    if ((bits & 0x7f800000u) == 0x7f800000u && (bits & 0x7fffffu)) return 0x7fc0u; /* Metal canonicalises NaN */
    return (unsigned short)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
static unsigned long long hash_bytes(const void* p, size_t n) {
    const unsigned char* b = (const unsigned char*)p;
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}


int main(int argc, char** argv) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        keep = [NSMutableArray new];
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError* err = nil;
        const char* mpath = argc > 1 ? argv[1] : "libr4d/r4d_ds41_attn.metal";
        const char* apath = argc > 2 ? argv[2] : "tools/arm185_b.metal";
        long M = argc > 3 ? atol(argv[3]) : 6144;
        const long H = 64, D = 512, WIN = 128, TOPK = 512, NK = WIN + TOPK, BS = 16, S = 1;
        NSString* sg0 = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:mpath]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!sg0) { printf("read %s: %s\n", mpath, err.localizedDescription.UTF8String); return 1; }
        NSString* sga = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:apath]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!sga) { printf("read %s: %s\n", apath, err.localizedDescription.UTF8String); return 1; }
        NSString* sgc = [NSString stringWithFormat:@"%@\n%@", sg0, sga];
        MTLCompileOptions* opt = [MTLCompileOptions new];
        opt.languageVersion = (MTLLanguageVersion)(4 << 16);
        id<MTLLibrary> lib0 = [dev newLibraryWithSource:sg0 options:opt error:&err];
        if (!lib0) { printf("lib base err %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLLibrary> libc = [dev newLibraryWithSource:sgc options:opt error:&err];
        if (!libc) { printf("lib cand err %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pwiden = [dev newComputePipelineStateWithFunction:
            [lib0 newFunctionWithName:@"ds_attn_widen_lf8"] error:&err];
        if (!pwiden) { printf("pipe widen err %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pbase = [dev newComputePipelineStateWithFunction:
            [lib0 newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8_ws"] error:&err];
        if (!pbase) { printf("pipe base err %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pcand = [dev newComputePipelineStateWithFunction:
            [libc newFunctionWithName:@"ds_attn_185_b"] error:&err];
        if (!pcand) { printf("pipe cand err %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLBuffer> qb = mk((size_t)M * H * D * 2);
        const long nwblk = (M + BS - 1) / BS;
        id<MTLBuffer> wc = mk((size_t)nwblk * BS * D * 2);
        id<MTLBuffer> wbt = mk((size_t)S * nwblk * 4);
        id<MTLBuffer> wus = mk(4);
        id<MTLBuffer> posb = mk((size_t)M * 4);
        id<MTLBuffer> cub = mk((size_t)(S + 1) * 4);
        id<MTLBuffer> sinkb = mk((size_t)H * 4);
        id<MTLBuffer> selb = mk((size_t)M * TOPK * 4);
        unsigned s = 12345;
        unsigned short* qh = (unsigned short*)[qb contents];
        for (size_t i = 0; i < (size_t)M * H * D; ++i) {
            s = s * 1103515245u + 12345u;
            qh[i] = (unsigned short)(0x3800u | ((s >> 16) & 0x7fu)) | (unsigned short)(((s >> 24) & 1u) << 15);
        }
        s = 777;
        unsigned char* wcp = (unsigned char*)[wc contents];
        for (size_t i = 0; i < (size_t)nwblk * BS * D * 2; i += 4) {
            s = s * 1103515245u + 12345u;
            unsigned v = s; memcpy(wcp + i, &v, 4);
        }
        for (size_t i = 0; i < (size_t)nwblk * BS * D * 2; ++i) if ((wcp[i] & 0x7fu) == 0x7fu) wcp[i] ^= 1u;
        int* wbtp = (int*)[wbt contents];
        for (long i = 0; i < S * nwblk; ++i) wbtp[i] = (int)(i % nwblk);
        ((int*)[wus contents])[0] = 128;
        int* posp = (int*)[posb contents];
        for (long m = 0; m < M; ++m) posp[m] = (int)m;
        int* cup = (int*)[cub contents];
        cup[0] = 0; cup[1] = (int)M;
        float* sinkp = (float*)[sinkb contents];
        for (long h = 0; h < H; ++h) { s = s * 1103515245u + 12345u; sinkp[h] = ((int)(s >> 8) % 2000 - 1000) / 100.0f; }
        const double flops = (double)M * H * NK * D * 4.0;
        int ratiol[] = {1, 2};
        for (int ri = 0; ri < 2; ++ri) {
            const long ratio = ratiol[ri];
            const long cbs = ratio, cslot = 544 / ratio, C = M / ratio, ncblk = C;
            id<MTLBuffer> cc = mk((size_t)ncblk * cbs * cslot);
            id<MTLBuffer> cbt = mk((size_t)S * C * 4);
            id<MTLBuffer> kw = mk((size_t)C * 512 * 2);
            unsigned char* ccp = (unsigned char*)[cc contents];
            s = 99991 + ri;
            for (size_t i = 0; i < (size_t)ncblk * cbs * cslot; i += 4) {
                s = s * 1103515245u + 12345u;
                unsigned v = s; memcpy(ccp + i, &v, 4);
            }
            for (size_t i = 0; i < (size_t)ncblk * cbs * cslot; ++i) if ((ccp[i] & 0x7fu) == 0x7fu) ccp[i] ^= 1u;
            int* cbtp = (int*)[cbt contents];
            for (long i = 0; i < S * C; ++i) cbtp[i] = (int)i;
            int* selp = (int*)[selb contents];
            s = 555 + ri * 31;
            for (long m = 0; m < M; ++m) {
                long avail = (m + 1) / ratio;
                if (avail > C) avail = C;
                long nv = avail < TOPK ? avail : TOPK;
                std::vector<int> v(nv);
                for (long k = 0; k < nv; ++k) { s = s * 1103515245u + 12345u; v[k] = (int)((s >> 8) % (unsigned)avail); }
                for (long k = 0; k < TOPK; ++k) selp[m * TOPK + k] = k < nv ? v[k] : -1;
            }
            DsAttnA a{};
            a.qr = H * D; a.outr = H * D;
            a.wbtr = nwblk; a.wbtc = 1; a.nwblk = nwblk;
            a.cbtr = C; a.cbtc = 1; a.ncblk = ncblk;
            a.selr = TOPK; a.selc = 1;
            a.wus = 1; a.ps = 1; a.cs = 1; a.sks = 1;
            a.nwbt = (int)nwblk; a.bs = (int)BS; a.ncbt = (int)C; a.cbs = (int)cbs;
            a.ratio = (int)ratio; a.S = (int)S; a.M = (int)M; a.H = (int)H;
            a.win = (int)WIN; a.nk = (int)NK; a.cslot = (int)cslot;
            a.lf8 = 1; a.comp = 1; a.scale = 0.0441942f; a.splits = 1;
            id<MTLBuffer> ob0 = mk((size_t)M * H * D * 2);
            NSArray<id<MTLBuffer>>* bs = @[qb, wc, wbt, wus, cc, cbt, selb, posb, cub, sinkb, ob0, kw];
            printf("M=%ld ratio=%ld (%.1f GFLOP/call):\n", M, ratio, flops / 1e9);
            double tb = 1e9;
            for (int r = 0; r < 5; ++r) {
                double t = bench(pwiden, pbase, bs, 12, &a, sizeof a, (int)C, (int)(H / 16), (int)M, 128, 1, true);
                tb = std::min(tb, t);
            }
            const unsigned short* o1 = (const unsigned short*)[ob0 contents];
            std::vector<unsigned short> ref(o1, o1 + (size_t)M * H * D);
            id<MTLBuffer> ob1 = mk((size_t)M * H * D * 2);
            NSArray<id<MTLBuffer>>* bs2 = @[qb, wc, wbt, wus, cc, cbt, selb, posb, cub, sinkb, ob1, kw];
            double tc = 1e9;
            for (int r = 0; r < 5; ++r) {
                double t = bench(pwiden, pcand, bs2, 12, &a, sizeof a, (int)C, (int)(H / 16), (int)M, 128, 1, true);
                tc = std::min(tc, t);
            }
            const unsigned short* o2 = (const unsigned short*)[ob1 contents];
            size_t n = (size_t)M * H * D, bd = 0, nz1 = 0, nz2 = 0;
            double maxabs = 0, se = 0, sr = 0; size_t nanr = 0, nanc = 0, fin = 0;
            for (size_t k = 0; k < n; ++k) {
                if (o1[k] != o2[k]) bd++;
                float a = bf2f(o1[k]), b = bf2f(o2[k]);
                if (std::isnan(a)) nanr++;
                if (std::isnan(b)) nanc++;
                if (std::isnan(a) || std::isnan(b)) continue;
                fin++;
                double d = (double)a - (double)b; double ad = fabs(d);
                if (ad > maxabs) maxabs = ad;
                se += d * d; sr += (double)a * (double)a;
                if (o1[k]) nz1++; if (o2[k]) nz2++;
            }
            printf("  first ref %04x %04x %04x %04x cand %04x %04x %04x %04x nonz %zu/%zu\n", o1[0],o1[1],o1[2],o1[3],o2[0],o2[1],o2[2],o2[3], nz1, nz2);
            printf("  %-8s %6.2f ms (%5.1f TFLOPS) | base %6.2f ms | bitdiff %zu/%zu rel_l2 %.3e maxabs %.3e nanr %zu nanc %zu fin %zu\n",
                   "4sg_b", tc, flops / (tc * 1e-3) / 1e12, tb, bd, n, sr > 0 ? sqrt(se / sr) : 0.0, maxabs, nanr, nanc, fin);
        }
    }
    return 0;
}
