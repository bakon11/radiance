// bench164: where attn_sparse_sink's prefill time goes at the real chunk shape (M=6144, H=64,
// D=512, win=128, topk=512, ratio 1/2, lf8 wide single-pass kernel _ws). Compiles the tree's
// r4d_ds41_attn.metal with small source substitutions for ablation arms:
//   full    tree kernel
//   nomma   mma_16x32's op.run replaced by plain adds (no tensor op; loads+softmax+barriers stay)
//   noload  load_key4w's kw read replaced by a constant (MMA+softmax stay, key memory traffic gone)
//   noexp   precise::exp -> identity (MMA+loads stay, softmax exp gone)
// macOS/Metal only:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench164.mm -o ~/m164/bench164
//   ~/m164/bench164 libr4d/r4d_ds41_attn.metal [M] [selmode] [wused]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <string>
#include <vector>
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
struct BufArr { __strong id<MTLBuffer>* b; };
static double bench(id<MTLComputePipelineState> pw, id<MTLComputePipelineState> pk,
                    BufArr bsv, int nb, const void* args, size_t asz,
                    int wgx, int kgx, int kgy, int tpt, int reps, bool widen) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    for (int r = 0; r < reps; ++r) {
        if (widen) {
            [e setComputePipelineState:pw];
            for (int j = 0; j < 3; ++j) [e setBuffer:bsv.b[j] offset:0 atIndex:j];
            [e setBytes:args length:asz atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(wgx, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [e setComputePipelineState:pk];
        for (int j = 0; j < nb; ++j) [e setBuffer:bsv.b[j] offset:0 atIndex:j];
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
static std::string subst(std::string s, const std::string& from, const std::string& to) {
    size_t p = 0;
    if (from.empty()) return s;
    while ((p = s.find(from, p)) != std::string::npos) { s.replace(p, from.size(), to); p += to.size(); }
    return s;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        keep = [NSMutableArray new];
        dev = MTLCreateSystemDefaultDevice();
        q = [dev newCommandQueue];
        NSError* err = nil;
        const char* mpath = argc > 1 ? argv[1] : "libr4d/r4d_ds41_attn.metal";
        long M = argc > 2 ? atol(argv[2]) : 6144;
        int selmode = argc > 3 ? atoi(argv[3]) : 0;
        long wused = argc > 4 ? atol(argv[4]) : 128;
        const char* vpath = argc > 5 ? argv[5] : nullptr;
        const long H = 64, D = 512, WIN = 128, TOPK = 512, NK = WIN + TOPK, BS = 16, S = 1;
        NSString* sg0 = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:mpath]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!sg0) { printf("read %s: %s\n", mpath, err.localizedDescription.UTF8String); return 1; }
        std::string base = [sg0 UTF8String];

        const char* names[4] = { "full", "nomma", "noload", "noexp" };
        std::vector<std::string> srcs;
        srcs.push_back(base);
        srcs.push_back(subst(base, "op.run(left, right, acc);",
            "DSNX_UNROLL for (short e = 0; e < 8; ++e) { lo[e] += acc[e] + float(left[e]); hi[e] += acc[8 + e] + float(right[e]); }"));
        srcs.push_back(subst(base, "return *reinterpret_cast<const device bfloat4*>(kw + (ulong)kslot * 512ul + (ulong)dim);",
            "return bfloat4(bfloat(0.1f), bfloat(0.2f), bfloat(0.3f), bfloat(0.4f));"));
        srcs.push_back(subst(base, "precise::exp(", "("));

        id<MTLComputePipelineState> pipes[4] = {nil, nil, nil, nil};
        id<MTLComputePipelineState> pwiden = nil;
        for (int i = 0; i < 4; ++i) {
            NSString* sg = [NSString stringWithUTF8String:srcs[i].c_str()];
            MTLCompileOptions* opt = [MTLCompileOptions new];
            opt.languageVersion = (MTLLanguageVersion)(4 << 16);
            id<MTLLibrary> lib = [dev newLibraryWithSource:sg options:opt error:&err];
            if (!lib) { printf("lib %s err %s\n", names[i], err.localizedDescription.UTF8String); return 1; }
            pipes[i] = [dev newComputePipelineStateWithFunction:
                [lib newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8_ws"] error:&err];
            if (!pipes[i]) { printf("pipe %s err %s\n", names[i], err.localizedDescription.UTF8String); return 1; }
            if (i == 0) {
                pwiden = [dev newComputePipelineStateWithFunction:
                    [lib newFunctionWithName:@"ds_attn_widen_lf8"] error:&err];
                if (!pwiden) { printf("pipe widen err %s\n", err.localizedDescription.UTF8String); return 1; }
            }
        }

        std::string vbase;
        id<MTLComputePipelineState> pvar = nil;
        if (vpath) {
            NSString* vs = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:vpath]
                                                      encoding:NSUTF8StringEncoding error:&err];
            if (!vs) { printf("read %s: %s\n", vpath, err.localizedDescription.UTF8String); return 1; }
            vbase = [vs UTF8String];
            MTLCompileOptions* opt = [MTLCompileOptions new];
            opt.languageVersion = (MTLLanguageVersion)(4 << 16);
            id<MTLLibrary> lib = [dev newLibraryWithSource:vs options:opt error:&err];
            if (!lib) { printf("lib var err %s\n", err.localizedDescription.UTF8String); return 1; }
            pvar = [dev newComputePipelineStateWithFunction:
                [lib newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8_ws"] error:&err];
            if (!pvar) { printf("pipe var err %s\n", err.localizedDescription.UTF8String); return 1; }
        }
        id<MTLBuffer> ob2 = mk((size_t)M * H * D * 2);
        id<MTLBuffer> qb = mk((size_t)M * H * D * 2);
        id<MTLBuffer> ob = mk((size_t)M * H * D * 2);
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
        bzero([ob contents], (size_t)M * H * D * 2);
        s = 777;
        unsigned char* wcp = (unsigned char*)[wc contents];
        for (size_t i = 0; i < (size_t)nwblk * BS * D * 2; i += 4) {
            s = s * 1103515245u + 12345u;
            unsigned v = s; memcpy(wcp + i, &v, 4);
        }
        int* wbtp = (int*)[wbt contents];
        for (long i = 0; i < S * nwblk; ++i) wbtp[i] = (int)(i % nwblk);
        ((int*)[wus contents])[0] = (int)wused;
        int* posp = (int*)[posb contents];
        for (long m = 0; m < M; ++m) posp[m] = (int)m;
        int* cup = (int*)[cub contents];
        cup[0] = 0; cup[1] = (int)M;
        float* sinkp = (float*)[sinkb contents];
        for (long h = 0; h < H; ++h) { s = s * 1103515245u + 12345u; sinkp[h] = ((int)(s >> 8) % 2000 - 1000) / 100.0f; }

        const double flops = (double)M * H * NK * D * 4.0;   /* QK + PV 2 flops/MAC */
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
            int* cbtp = (int*)[cbt contents];
            for (long i = 0; i < S * C; ++i) cbtp[i] = (int)i;
            int* selp = (int*)[selb contents];
            s = 555 + ri * 31;
            for (long m = 0; m < M; ++m) {
                long avail = (m + 1) / ratio;
                if (avail > C) avail = C;
                if (selmode == 1) avail = C;
                long nv = avail < TOPK ? avail : TOPK;
                if (selmode >= 3) { long half = selmode < 100 ? TOPK / (selmode - 1) : selmode - 100; if (nv > half) nv = half; }
                std::vector<int> v(nv);
                for (long k = 0; k < nv; ++k) { s = s * 1103515245u + 12345u; v[k] = (int)((s >> 8) % (unsigned)avail); }
                if (selmode == 2) std::sort(v.begin(), v.end());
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
            id<MTLBuffer> bs[12] = {qb, wc, wbt, wus, cc, cbt, selb, posb, cub, sinkb, ob, kw};
            printf("M=%ld ratio=%ld selmode=%d (%.1f GFLOP/call):\n", M, ratio, selmode, flops / 1e9);
            double best[4] = {1e9, 1e9, 1e9, 1e9};
            for (int r = 0; r < 4; ++r)
                for (int i = 0; i < 4; ++i) {
                    double t = bench(pwiden, pipes[i], BufArr{bs}, 12, &a, sizeof a, (int)C, (int)(H / 16),
                                     (int)M, 128, 3, true);
                    if (t < best[i]) best[i] = t;
                }
            if (pvar) {
                bench(pwiden, pipes[0], BufArr{bs}, 12, &a, sizeof a, (int)C, (int)(H / 16),
                      (int)M, 128, 1, true);   /* full arm output into ob for the compare */
                id<MTLBuffer> bsv[12] = {qb, wc, wbt, wus, cc, cbt, selb, posb, cub, sinkb, ob2, kw};
                double tv = 1e9;
                for (int r = 0; r < 4; ++r) {
                    double t = bench(pwiden, pvar, BufArr{bsv}, 12, &a, sizeof a, (int)C,
                                     (int)(H / 16), (int)M, 128, 3, true);
                    if (t < tv) tv = t;
                }
                const unsigned short* o1 = (const unsigned short*)[ob contents];
                const unsigned short* o2 = (const unsigned short*)[ob2 contents];
                size_t n = (size_t)M * H * D, bd = 0;
                double s2 = 0, d2 = 0;
                for (size_t i = 0; i < n; ++i) if (o1[i] != o2[i]) {
                    bd++;
                    float fa = bf2f(o1[i]), fb = bf2f(o2[i]);
                    double d = (double)fa - (double)fb;
                    s2 += (double)fa * fa; d2 += d * d;
                }
                printf("  variant: %.2f ms (%.1f TFLOPS) %.3fx vs full | bitdiff %zu/%zu rel_l2 %.3e\n",
                       tv, flops / (tv * 1e-3) / 1e12, best[0] / tv, bd, n, sqrt(d2 / (s2 > 0 ? s2 : 1)));
            }
            double tw = 1e9;
            {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                for (int r = 0; r < 8; ++r) {
                    [e setComputePipelineState:pwiden];
                    for (int j = 0; j < 3; ++j) [e setBuffer:bs[j] offset:0 atIndex:j];
                    [e setBytes:&a length:sizeof a atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((NSUInteger)C, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [e endEncoding];
                auto t0 = std::chrono::steady_clock::now();
                [cb commit]; [cb waitUntilCompleted];
                tw = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 8;
                (void)tw;
            }
            printf("  widen+attn: full %.2f ms (%.1f TFLOPS) | nomma %.2f | noload %.2f | noexp %.2f | widen-only %.3f\n",
                   best[0], flops / (best[0] * 1e-3) / 1e12, best[1], best[2], best[3], tw);
        }
    }
    return 0;
}
