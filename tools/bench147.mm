// bench147: bitdiff/rel_l2 + timing of slice 147's kernels against slice 136's wide kernel, at the
// 6144-token chunk shape (M, H=64, D=512, win=128, topk=512, both ratios). macOS/Metal only:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench147.mm -o /tmp/bench147
//   /tmp/bench147 libr4d/r4d_ds41_attn.metal [M] [selmode] [wused]
//   e.g. /tmp/bench147 libr4d/r4d_ds41_attn.metal 6144 0 128
// Kernels: _wb = slice 136 exact base (old partial layout, p1+p2 PV) = RADIANCE_ATTN_WS=0 arm;
// _w = new [i][s][lane] partial layout + p1+p2 (layout check: bitdiff 0 vs _wb);
// _ws = new layout + single-pass bf16 PV (p1 only; the default arm, numerics drift vs _wb).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>

struct DsAttnA {
    long qr, outr, wbtr, wbtc, nwblk, cbtr, cbtc, ncblk, selr, selc, wus, ps, cs, sks;
    int nwbt, bs, ncbt, cbs, ratio, S, M, H, win, nk, cslot, lf8, comp;
    float scale;
    int splits;
    long o_cp, o_cst, o_tab, ops;
    int o_rot, o_off, o_block, fuse;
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
static double bench_pair(id<MTLComputePipelineState> pw, BufArr wb, int wnb,
                         id<MTLComputePipelineState> pk, BufArr kb, int knb,
                         const void* args, size_t asz, int wgx, int kgx, int kgy, int tpt, int reps) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    for (int r = 0; r < reps; ++r) {
        [e setComputePipelineState:pw];
        for (int j = 0; j < wnb; ++j) [e setBuffer:wb.b[j] offset:0 atIndex:j];
        [e setBytes:args length:asz atIndex:wnb];
        [e dispatchThreadgroups:MTLSizeMake(wgx, 1, 1) threadsPerThreadgroup:MTLSizeMake(tpt, 1, 1)];
        [e setComputePipelineState:pk];
        for (int j = 0; j < knb; ++j) [e setBuffer:kb.b[j] offset:0 atIndex:j];
        [e setBytes:args length:asz atIndex:knb];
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
static void report(const char* tag, const unsigned short* a, const unsigned short* b, size_t n) {
    size_t bd = 0, nf = 0; double s2 = 0, d2 = 0;
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            bd++;
            float fa = bf2f(a[i]), fb = bf2f(b[i]);
            if (!std::isfinite(fa) || !std::isfinite(fb)) { nf++; continue; }
            double d = (double)fa - (double)fb;
            s2 += (double)fa * (double)fa; d2 += d * d;
        }
    }
    printf("%s bitdiff %zu/%zu rel_l2 %.4e nonfin %zu\n", tag, bd, n, s2 > 0 ? sqrt(d2 / s2) : 0.0, nf);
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
        const long H = 64, D = 512, WIN = 128, TOPK = 512, NK = WIN + TOPK, BS = 16, S = 1;

        NSString* sg = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:mpath]
                                                 encoding:NSUTF8StringEncoding error:&err];
        MTLCompileOptions* opt = [MTLCompileOptions new];
        opt.languageVersion = (MTLLanguageVersion)(4 << 16);
        id<MTLLibrary> lib = [dev newLibraryWithSource:sg options:opt error:&err];
        if (!lib) { printf("lib err %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pwb = [dev newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8_wb"] error:&err];
        if (!pwb) { printf("pipe wb %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pw = [dev newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8_w"] error:&err];
        if (!pw) { printf("pipe w %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pws = [dev newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8_ws"] error:&err];
        if (!pws) { printf("pipe ws %s\n", err.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> pwiden = [dev newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"ds_attn_widen_lf8"] error:&err];
        if (!pwiden) { printf("pipe widen %s\n", err.localizedDescription.UTF8String); return 1; }

        id<MTLBuffer> qb = mk((size_t)M * H * D * 2);
        id<MTLBuffer> ob = mk((size_t)M * H * D * 2);
        id<MTLBuffer> ob2 = mk((size_t)M * H * D * 2);
        id<MTLBuffer> obn = mk((size_t)M * H * D * 2);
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
        bzero([ob2 contents], (size_t)M * H * D * 2);
        bzero([obn contents], (size_t)M * H * D * 2);
        s = 777;
        unsigned char* wcp = (unsigned char*)[wc contents];
        for (size_t i = 0; i < (size_t)nwblk * BS * D * 2; i += 4) {
            s = s * 1103515245u + 12345u;
            unsigned v = s;
            memcpy(wcp + i, &v, 4);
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

        int ratiol[] = {1, 2};
        for (int ri = 0; ri < 2; ++ri) {
            const long ratio = ratiol[ri];
            const long cbs = ratio;
            const long cslot = 544 / ratio;
            const long C = M / ratio;
            const long ncblk = C;
            id<MTLBuffer> cc = mk((size_t)ncblk * cbs * cslot);
            id<MTLBuffer> cbt = mk((size_t)S * C * 4);
            id<MTLBuffer> kw = mk((size_t)C * 512 * 2);
            unsigned char* ccp = (unsigned char*)[cc contents];
            s = 99991 + ri;
            for (size_t i = 0; i < (size_t)ncblk * cbs * cslot; i += 4) {
                s = s * 1103515245u + 12345u;
                unsigned v = s;
                memcpy(ccp + i, &v, 4);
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
                for (long k = 0; k < nv; ++k) {
                    s = s * 1103515245u + 12345u;
                    v[k] = (int)((s >> 8) % (unsigned)avail);
                }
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
            id<MTLBuffer> bsb[12] = {qb, wc, wbt, wus, cc, cbt, selb, posb, cub, sinkb, ob, kw};
            id<MTLBuffer> bsn[12] = {qb, wc, wbt, wus, cc, cbt, selb, posb, cub, sinkb, obn, kw};
            id<MTLBuffer> bss[12] = {qb, wc, wbt, wus, cc, cbt, selb, posb, cub, sinkb, ob2, kw};
            id<MTLBuffer> bswd[3] = {cc, cbt, kw};
            double bestb = 1e9, bestn = 1e9, bests = 1e9;
            for (int r = 0; r < 3; ++r) {
                bench_pair(pwiden, BufArr{bswd}, 3, pwb, BufArr{bsb}, 12, &a, sizeof a, (int)C, (int)(H / 16), (int)M, 128, 1);
                double tb = bench_pair(pwiden, BufArr{bswd}, 3, pwb, BufArr{bsb}, 12, &a, sizeof a, (int)C, (int)(H / 16), (int)M, 128, 3);
                if (tb < bestb) bestb = tb;
                bench_pair(pwiden, BufArr{bswd}, 3, pw, BufArr{bsn}, 12, &a, sizeof a, (int)C, (int)(H / 16), (int)M, 128, 1);
                double tn = bench_pair(pwiden, BufArr{bswd}, 3, pw, BufArr{bsn}, 12, &a, sizeof a, (int)C, (int)(H / 16), (int)M, 128, 3);
                if (tn < bestn) bestn = tn;
                bench_pair(pwiden, BufArr{bswd}, 3, pws, BufArr{bss}, 12, &a, sizeof a, (int)C, (int)(H / 16), (int)M, 128, 1);
                double ts = bench_pair(pwiden, BufArr{bswd}, 3, pws, BufArr{bss}, 12, &a, sizeof a, (int)C, (int)(H / 16), (int)M, 128, 3);
                if (ts < bests) bests = ts;
            }
            bench_pair(pwiden, BufArr{bswd}, 3, pwb, BufArr{bsb}, 12, &a, sizeof a, (int)C, (int)(H / 16), (int)M, 128, 1);
            bench_pair(pwiden, BufArr{bswd}, 3, pw, BufArr{bsn}, 12, &a, sizeof a, (int)C, (int)(H / 16), (int)M, 128, 1);
            bench_pair(pwiden, BufArr{bswd}, 3, pws, BufArr{bss}, 12, &a, sizeof a, (int)C, (int)(H / 16), (int)M, 128, 1);
            const unsigned short* ob1 = (const unsigned short*)[ob contents];
            const unsigned short* on1 = (const unsigned short*)[obn contents];
            const unsigned short* os1 = (const unsigned short*)[ob2 contents];
            printf("M=%ld ratio=%ld selmode=%d: wb %.2f ms | w(layout) %.2f ms (%.3fx) | ws(p1) %.2f ms (%.3fx vs wb)\n",
                   M, ratio, selmode, bestb, bestn, bestb / bestn, bests, bestb / bests);
            size_t n = (size_t)M * H * D;
            report("  w-vs-wb", ob1, on1, n);
            report("  ws-vs-wb", ob1, os1, n);
        }
    }
    return 0;
}
