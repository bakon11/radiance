// bench189: slice-189 Mac prefill mhc family fast paths, bench-first on the production shape
// n=5120 hc=4 iters=20 and the 130k-profile rows (12288 full chunk, 7104 tail, 6144 interval,
// 2560 CED band, 29 tiny tail, 1 decode step). macOS/Metal only; loads one .metal and runs the
// kernels directly, no radiance build. From the repo root:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench189.mm -o ~/m189/bench189
//   ~/m189/bench189 libr4d/r4d_ds41_attn.metal [reps=9] [rows=12288,7104,6144,2560,29,1]
// Arms: r2 (ds_mhc_mix_r2), partfin (ds_mhc_mix_part + ds_mhc_mix_fin), pcn
// (ds_mhc_post_collapse_norm), foldb (pcn then r2, wide-row fold), and when the loaded .metal
// defines them: wv4 (ds_mhc_mix_wv4 + ds_mhc_mix_wv4_fin), pcnv
// (ds_mhc_post_collapse_norm_v), foldc (pcnv + wv4 + fin). Each arm is timed as its dispatch
// sequence (one command buffer + wait per dispatch, 2 warmups then interleaved reps, median).
// Exactness: mix vs partfin (FP32 maxabs/rel_l2/nonfin), pcn vs pcn (BF16 bitdiff), fold vs fold;
// FNV-1a hashes of the outputs; and the profile-weighted Mac pair-family (37 full fold + 40 band
// fold + 3 standalone mix + 1 output plain pcn) with 10*12288 + 7104 + 29 + 15*1 full rows and
// 11*2560 + 29 + 15*1 band rows per weight.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <vector>
#include <algorithm>
#include <string>

struct DsMixA { long hp, fp, sst, bst, prp, prs, pop, pos, cp, cs, rows; int width, hc, iters; float eps, heps; };
struct DsPostNormA { long xp, hp, ptp, cbp, op, pp, pst, x_ld, y_ld, rows; int n, hc, wf32; float eps, wadd, mult; };

static id<MTLDevice> dev; static id<MTLCommandQueue> q; static NSMutableArray* keep;
static id<MTLBuffer> mk(size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b) { printf("nil %zu\n", n); exit(1); }
    [keep addObject:b]; return b;
}
static void fill_bf(id<MTLBuffer> b, size_t n, unsigned seed) {
    unsigned short* p = (unsigned short*)[b contents]; unsigned s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1103515245u + 12345u;
        unsigned e = 124u + (s >> 24) % 5u;
        p[i] = (unsigned short)((((s >> 28) & 1u) << 15) | (e << 7) | ((s >> 16) & 0x7fu));
    }
}
static void fill_f(id<MTLBuffer> b, size_t n, float amp, unsigned seed) {
    float* p = (float*)[b contents]; unsigned s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1103515245u + 12345u;
        p[i] = amp * ((float)((s >> 8) & 0xffff) / 32768.0f - 1.0f);
    }
}
static void fill_w(id<MTLBuffer> b, size_t n) {
    float* p = (float*)[b contents];
    for (size_t i = 0; i < n; ++i) p[i] = 1.0f + 0.1f * (float)(i % 7);
}
static id<MTLComputePipelineState> pipe(id<MTLLibrary> lib, const char* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { printf("missing %s\n", name); exit(1); }
    NSError* e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!p) { printf("pipe err %s %s\n", name, e.localizedDescription.UTF8String); exit(1); }
    return p;
}
static id<MTLComputePipelineState> pipe_opt(id<MTLLibrary> lib, const char* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) return nil;
    NSError* e = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!p) { printf("pipe err %s %s\n", name, e.localizedDescription.UTF8String); exit(1); }
    return p;
}
static uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull; const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
static float bf2f(unsigned short u) { unsigned v = (unsigned)u << 16; float f; memcpy(&f, &v, 4); return f; }
struct Diffs { long diff, nonfin; double maxabs, rel_l2; };
static Diffs diff_u16(id<MTLBuffer> a, id<MTLBuffer> b, size_t n) {
    const unsigned short* x = (const unsigned short*)[a contents];
    const unsigned short* y = (const unsigned short*)[b contents];
    Diffs r{0, 0, 0, 0}; double d2 = 0, s2 = 0;
    for (size_t i = 0; i < n; ++i) if (x[i] != y[i]) {
        ++r.diff; float fx = bf2f(x[i]), fy = bf2f(y[i]);
        if (!std::isfinite(fx) || !std::isfinite(fy)) { ++r.nonfin; continue; }
        double dd = (double)fx - (double)fy; s2 += (double)fx * fx; d2 += dd * dd;
        if (fabs(dd) > r.maxabs) r.maxabs = fabs(dd);
    }
    r.rel_l2 = s2 > 0 ? sqrt(d2 / s2) : 0.0;
    return r;
}
static Diffs diff_u32(id<MTLBuffer> a, id<MTLBuffer> b, size_t n) {
    const uint32_t* x = (const uint32_t*)[a contents];
    const uint32_t* y = (const uint32_t*)[b contents];
    Diffs r{0, 0, 0, 0}; double d2 = 0, s2 = 0;
    for (size_t i = 0; i < n; ++i) if (x[i] != y[i]) {
        ++r.diff; float fx, fy; memcpy(&fx, &x[i], 4); memcpy(&fy, &y[i], 4);
        if (!std::isfinite(fx) || !std::isfinite(fy)) { ++r.nonfin; continue; }
        double dd = (double)fx - (double)fy; s2 += (double)fx * fx; d2 += dd * dd;
        if (fabs(dd) > r.maxabs) r.maxabs = fabs(dd);
    }
    r.rel_l2 = s2 > 0 ? sqrt(d2 / s2) : 0.0;
    return r;
}
struct Call {
    id<MTLComputePipelineState> p = 0; id<MTLBuffer> b[9] = {}; const void* args = nullptr;
    size_t args_sz = 0; int gx = 0, gy = 0, tpt = 0, argi = 9;
};
static void enc1(id<MTLComputeCommandEncoder> e, const Call& c) {
    [e setComputePipelineState:c.p];
    for (int i = 0; i < 9; ++i) if (c.b[i]) [e setBuffer:c.b[i] offset:0 atIndex:i];
    if (c.args) [e setBytes:c.args length:c.args_sz atIndex:c.argi];
    [e dispatchThreadgroups:MTLSizeMake(c.gx, c.gy, 1) threadsPerThreadgroup:MTLSizeMake(c.tpt, 1, 1)];
}
struct Seq { Call c[3]; int n = 0; };
template <class F>
static double time_enc(F enc) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        enc(e); [e endEncoding];
        auto t0 = std::chrono::steady_clock::now();
        [cb commit]; [cb waitUntilCompleted];
        if (cb.error) printf("err %s\n", cb.error.localizedDescription.UTF8String);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
}
static double run_seq(const Seq& s) {
    double t = 0;
    for (int i = 0; i < s.n; ++i)
        t += time_enc([&](id<MTLComputeCommandEncoder> e) { enc1(e, s.c[i]); });
    return t;
}
static void time_all(std::vector<Seq>& seqs, std::vector<double>& meds, int reps) {
    const int na = (int)seqs.size();
    for (int w = 0; w < 2; ++w) for (int a = 0; a < na; ++a) run_seq(seqs[a]);
    std::vector<std::vector<double>> v(na);
    for (int r = 0; r < reps; ++r)
        for (int a = 0; a < na; ++a) v[a].push_back(run_seq(seqs[a]));
    meds.assign(na, 0);
    for (int a = 0; a < na; ++a) { std::sort(v[a].begin(), v[a].end()); meds[a] = v[a][v[a].size() / 2]; }
}
struct RowRes {
    double r2 = 0, partfin = 0, wv4 = 0, pcn = 0, pcnv = 0, foldb = 0, foldc = 0, qf = 0;
    bool has_wv = false, has_pv = false;
};
int main(int argc, char** argv) { @autoreleasepool {
    setbuf(stdout, NULL); keep = [NSMutableArray new];
    dev = MTLCreateSystemDefaultDevice(); q = [dev newCommandQueue];
    if (!dev || argc < 2) { printf("usage: %s attn.metal [reps=9] [rows=12288,7104,6144,2560,29,1]\n", argv[0]); return 1; }
    int reps = argc > 2 ? atoi(argv[2]) : 9;
    long rows[8]; int nrows = 0;
    if (argc > 3) { for (const char* t = strtok(argv[3], ","); t && nrows < 8; t = strtok(NULL, ",")) rows[nrows++] = atol(t); }
    else { long d[6] = {12288, 7104, 6144, 2560, 29, 1}; for (int i = 0; i < 6; ++i) rows[nrows++] = d[i]; }
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]
                                              encoding:NSUTF8StringEncoding error:nil];
    if (!src) { printf("read %s failed\n", argv[1]); return 1; }
    NSError* err = nil; MTLCompileOptions* opt = [MTLCompileOptions new];
    opt.languageVersion = (MTLLanguageVersion)(4 << 16);
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&err];
    if (!lib) { printf("lib %s\n", err.localizedDescription.UTF8String); return 1; }
    id<MTLComputePipelineState> p_r2 = pipe(lib, "ds_mhc_mix_r2"), p_part = pipe(lib, "ds_mhc_mix_part"),
        p_fin = pipe(lib, "ds_mhc_mix_fin"), p_postn = pipe(lib, "ds_mhc_post_collapse_norm");
    id<MTLComputePipelineState> p_wv4 = pipe_opt(lib, "ds_mhc_mix_wv4"),
        p_wv4f = pipe_opt(lib, "ds_mhc_mix_wv4_fin"), p_pv = pipe_opt(lib, "ds_mhc_post_collapse_norm_v"),
        p_mixqf = pipe_opt(lib, "ds_mhc_mix_qf");

    const long n = 5120, hc = 4, iters = 20, mix = hc * (hc + 2), Q = mix + 1, width = hc * n;
    const long chunks = (width + 1023) / 1024;
    long maxrows = 0; for (int i = 0; i < nrows; ++i) if (rows[i] > maxrows) maxrows = rows[i];
    printf("dev %s reps=%d rows_max=%ld n=%ld hc=%ld iters=%ld width=%ld chunks=%ld\n",
           dev.name.UTF8String, reps, maxrows, n, hc, iters, width, chunks);

    id<MTLBuffer> bh = mk((size_t)maxrows * width * 2), bfn = mk((size_t)mix * width * 4),
        bsc = mk(64), bbase = mk(256), bxi = mk((size_t)maxrows * n * 2), bw = mk((size_t)(n + 8) * 4);
    id<MTLBuffer> bpostIn = mk((size_t)maxrows * hc * 4), bcombIn = mk((size_t)maxrows * hc * hc * 4),
        bpreIn = mk((size_t)maxrows * hc * 4);
    id<MTLBuffer> bscr = mk((size_t)(maxrows * chunks * Q * 4 + 65536));
    id<MTLBuffer> bcnt = mk((size_t)(maxrows * 8 * Q * 4 + 65536));
    fill_bf(bh, (size_t)maxrows * width, 31);
    fill_bf(bxi, (size_t)maxrows * n, 37);
    fill_f(bfn, (size_t)mix * width, 0.1f, 11);
    { float* s = (float*)[bsc contents]; s[0] = 0.7f; s[1] = 1.3f; s[2] = 0.9f; }
    fill_f(bbase, (size_t)mix, 0.5f, 17);
    fill_f(bpostIn, (size_t)maxrows * hc, 0.5f, 21);
    fill_f(bpreIn, (size_t)maxrows * hc, 0.5f, 22);
    fill_f(bcombIn, (size_t)maxrows * hc * hc, 0.25f, 23);
    fill_w(bw, (size_t)n + 8);

    id<MTLBuffer> bpre[2], bpost[2], bcomb[2], bout[2], bx[2], by[2];
    for (int i = 0; i < 2; ++i) {
        bpre[i] = mk((size_t)maxrows * hc * 4); bpost[i] = mk((size_t)maxrows * hc * 4);
        bcomb[i] = mk((size_t)maxrows * hc * hc * 4);
        bout[i] = mk((size_t)maxrows * width * 2); bx[i] = mk((size_t)maxrows * n * 2);
        by[i] = mk((size_t)maxrows * n * 2);
        memset([bout[i] contents], 0, (size_t)maxrows * width * 2);
        memset([bx[i] contents], 0, (size_t)maxrows * n * 2);
        memset([by[i] contents], 0, (size_t)maxrows * n * 2);
        memset([bpre[i] contents], 0, (size_t)maxrows * hc * 4);
        memset([bpost[i] contents], 0, (size_t)maxrows * hc * 4);
        memset([bcomb[i] contents], 0, (size_t)maxrows * hc * hc * 4);
    }
    std::vector<RowRes> res(nrows);
    for (int ri = 0; ri < nrows; ++ri) {
        const long M = rows[ri];
        if (M <= 0) continue;
        printf("-- rows=%ld\n", M);
        RowRes& R = res[ri];
        const size_t hnum = (size_t)M * width, nnum = (size_t)M * n;
        DsMixA ma{}; ma.hp = width; ma.fp = width; ma.sst = 1; ma.bst = 1;
        ma.prp = hc; ma.prs = 1; ma.pop = hc; ma.pos = 1; ma.cp = hc * hc; ma.cs = 1;
        ma.rows = M; ma.width = (int)width; ma.hc = (int)hc; ma.iters = (int)iters;
        ma.eps = 1e-20f; ma.heps = 1e-6f;
        DsPostNormA pn{}; pn.xp = n; pn.hp = width; pn.ptp = hc; pn.cbp = hc * hc; pn.op = width;
        pn.pp = hc; pn.pst = 1; pn.x_ld = n; pn.y_ld = n; pn.rows = M; pn.n = (int)n; pn.hc = (int)hc;
        pn.wf32 = 1; pn.eps = 1e-20f; pn.wadd = 0.0f; pn.mult = 1.0f;
        const bool qf_rows = M <= 16 && width > 1024;
        const bool has_wv = p_wv4 && p_wv4f && M >= 128, has_pv = p_pv && M >= 128;
        DsMixA mc = ma; DsPostNormA pvargs = pn;
        // standalone mix base: part+fin; decode small rows use qf
        Call r2c{}; r2c.p = p_r2; r2c.b[0] = bh; r2c.b[1] = bfn; r2c.b[2] = bsc; r2c.b[3] = bbase;
        r2c.b[4] = bpre[0]; r2c.b[5] = bpost[0]; r2c.b[6] = bcomb[0];
        r2c.args = &ma; r2c.args_sz = sizeof ma; r2c.argi = 7; r2c.gx = (int)((M + 1) / 2); r2c.gy = 1; r2c.tpt = 256;
        Call mpc{}; mpc.p = p_part; mpc.b[0] = bh; mpc.b[1] = bfn; mpc.b[2] = bscr;
        mpc.args = &ma; mpc.args_sz = sizeof ma; mpc.argi = 3; mpc.gx = (int)(M * 8); mpc.gy = 1; mpc.tpt = 32;
        Call mfc{}; mfc.p = p_fin; mfc.b[0] = bscr; mfc.b[1] = bsc; mfc.b[2] = bbase;
        mfc.b[3] = bpre[0]; mfc.b[4] = bpost[0]; mfc.b[5] = bcomb[0];
        mfc.args = &ma; mfc.args_sz = sizeof ma; mfc.argi = 6; mfc.gx = (int)M; mfc.gy = 1; mfc.tpt = 128;
        Call wvc{}; wvc.p = p_wv4; wvc.b[0] = bh; wvc.b[1] = bfn; wvc.b[2] = bscr;
        wvc.args = &mc; wvc.args_sz = sizeof mc; wvc.argi = 3;
        wvc.gx = (int)chunks; wvc.gy = (int)((M + 3) / 4); wvc.tpt = 128;
        Call wvfc{}; wvfc.p = p_wv4f; wvfc.b[0] = bscr; wvfc.b[1] = bsc; wvfc.b[2] = bbase;
        wvfc.b[3] = bpre[1]; wvfc.b[4] = bpost[1]; wvfc.b[5] = bcomb[1];
        wvfc.args = &mc; wvfc.args_sz = sizeof mc; wvfc.argi = 6;
        wvfc.gx = (int)((M + 3) / 4); wvfc.gy = 1; wvfc.tpt = 128;
        // pcn base writes arm1 outputs, pcnv writes arm0 outputs
        Call pcn0{}; pcn0.p = p_postn; pcn0.b[0] = bxi; pcn0.b[1] = bh; pcn0.b[2] = bpostIn; pcn0.b[3] = bcombIn;
        pcn0.b[4] = bout[1]; pcn0.b[5] = bpreIn; pcn0.b[6] = bx[1]; pcn0.b[7] = bw; pcn0.b[8] = by[1];
        pcn0.args = &pn; pcn0.args_sz = sizeof pn; pcn0.argi = 9; pcn0.gx = (int)M; pcn0.gy = 1; pcn0.tpt = 256;
        Call pcnv{}; pcnv.p = p_pv; pcnv.b[0] = bxi; pcnv.b[1] = bh; pcnv.b[2] = bpostIn; pcnv.b[3] = bcombIn;
        pcnv.b[4] = bout[0]; pcnv.b[5] = bpreIn; pcnv.b[6] = bx[0]; pcnv.b[7] = bw; pcnv.b[8] = by[0];
        pcnv.args = &pvargs; pcnv.args_sz = sizeof pvargs; pcnv.argi = 9; pcnv.gx = (int)M; pcnv.gy = 1; pcnv.tpt = 128;
        // fold base: postn->out0 then r2(out0)->arm0 mix outs; fold cand: pcnv->out1 then wv4(out1)+fin->arm1
        DsMixA fm = ma; fm.hp = width; fm.fp = width; DsMixA fm_c = fm;
        Call fpn0{}; fpn0.p = p_postn; fpn0.b[0] = bxi; fpn0.b[1] = bh; fpn0.b[2] = bpostIn; fpn0.b[3] = bcombIn;
        fpn0.b[4] = bout[0]; fpn0.b[5] = bpreIn; fpn0.b[6] = bx[0]; fpn0.b[7] = bw; fpn0.b[8] = by[0];
        fpn0.args = &pn; fpn0.args_sz = sizeof pn; fpn0.argi = 9; fpn0.gx = (int)M; fpn0.gy = 1; fpn0.tpt = 256;
        Call fr2{}; fr2.p = p_r2; fr2.b[0] = bout[0]; fr2.b[1] = bfn; fr2.b[2] = bsc; fr2.b[3] = bbase;
        fr2.b[4] = bpre[0]; fr2.b[5] = bpost[0]; fr2.b[6] = bcomb[0];
        fr2.args = &fm; fr2.args_sz = sizeof fm; fr2.argi = 7; fr2.gx = (int)((M + 1) / 2); fr2.gy = 1; fr2.tpt = 256;
        Call fpv{}; fpv.p = p_pv; fpv.b[0] = bxi; fpv.b[1] = bh; fpv.b[2] = bpostIn; fpv.b[3] = bcombIn;
        fpv.b[4] = bout[1]; fpv.b[5] = bpreIn; fpv.b[6] = bx[1]; fpv.b[7] = bw; fpv.b[8] = by[1];
        fpv.args = &pvargs; fpv.args_sz = sizeof pvargs; fpv.argi = 9; fpv.gx = (int)M; fpv.gy = 1; fpv.tpt = 128;
        Call fwv{}; fwv.p = p_wv4; fwv.b[0] = bout[1]; fwv.b[1] = bfn; fwv.b[2] = bscr;
        fwv.args = &fm_c; fwv.args_sz = sizeof fm_c; fwv.argi = 3;
        fwv.gx = (int)chunks; fwv.gy = (int)((M + 3) / 4); fwv.tpt = 128;
        Call fwvf{}; fwvf.p = p_wv4f; fwvf.b[0] = bscr; fwvf.b[1] = bsc; fwvf.b[2] = bbase;
        fwvf.b[3] = bpre[1]; fwvf.b[4] = bpost[1]; fwvf.b[5] = bcomb[1];
        fwvf.args = &fm_c; fwvf.args_sz = sizeof fm_c; fwvf.argi = 6;
        fwvf.gx = (int)((M + 3) / 4); fwvf.gy = 1; fwvf.tpt = 128;

        std::vector<Seq> seqs; std::vector<const char*> names;
        auto add = [&](std::initializer_list<Call> cs, const char* nm) {
            Seq s; s.n = 0; for (const Call& c : cs) s.c[s.n++] = c;
            seqs.push_back(s); names.push_back(nm);
        };
        add({r2c}, "r2");
        if (!qf_rows) add({mpc, mfc}, "partfin");
        if (has_wv) add({wvc, wvfc}, "wv4");
        add({pcn0}, "pcn");
        if (has_pv) add({pcnv}, "pcnv");
        if (M > 8) { add({fpn0, fr2}, "foldb"); if (has_wv && has_pv) add({fpv, fwv, fwvf}, "foldc"); }
        if (qf_rows && p_mixqf) {
            Call qc{}; qc.p = p_mixqf; qc.b[0] = bh; qc.b[1] = bfn; qc.b[2] = bsc; qc.b[3] = bbase;
            qc.b[4] = bpre[0]; qc.b[5] = bpost[0]; qc.b[6] = bcomb[0]; qc.b[7] = bscr; qc.b[8] = bcnt;
            qc.args = &ma; qc.args_sz = sizeof ma; qc.argi = 9; qc.gx = (int)(M * 8 * Q); qc.gy = 1; qc.tpt = 32;
            add({qc}, "mixqf");
        }
        auto sidx = [&](const char* nm) -> int { for (size_t i = 0; i < names.size(); ++i) if (!strcmp(names[i], nm)) return (int)i; return -1; };
        std::vector<double> meds;
        time_all(seqs, meds, reps);
        for (size_t a = 0; a < seqs.size(); ++a) {
            const bool cand = (strstr(names[a], "wv4") && M >= 128 && p_wv4) ||
                              (!strcmp(names[a], "pcnv") && M >= 128 && p_pv) ||
                              (!strcmp(names[a], "foldc"));
            printf("BENCH189 form=%s rows=%ld arm=%s launches=%d med_ms=%.4f\n",
                   names[a], M, cand ? "cand" : "base", seqs[a].n, meds[a]);
            if (!strcmp(names[a], "r2")) R.r2 = meds[a];
            else if (!strcmp(names[a], "partfin")) R.partfin = meds[a];
            else if (!strcmp(names[a], "wv4")) { R.wv4 = meds[a]; R.has_wv = true; }
            else if (!strcmp(names[a], "pcn")) R.pcn = meds[a];
            else if (!strcmp(names[a], "pcnv")) { R.pcnv = meds[a]; R.has_pv = true; }
            else if (!strcmp(names[a], "foldb")) R.foldb = meds[a];
            else if (!strcmp(names[a], "foldc")) R.foldc = meds[a];
            else if (!strcmp(names[a], "mixqf")) R.qf = meds[a];
        }
        if (R.wv4 > 0 && R.partfin > 0)
            printf("BENCH189 ratio form=mix rows=%ld base=%.4f cand=%.4f ratio=%.4f\n", M, R.partfin, R.wv4, R.partfin / R.wv4);
        if (R.pcnv > 0)
            printf("BENCH189 ratio form=pcn rows=%ld base=%.4f cand=%.4f ratio=%.4f\n", M, R.pcn, R.pcnv, R.pcn / R.pcnv);
        if (R.foldc > 0)
            printf("BENCH189 ratio form=fold rows=%ld base=%.4f cand=%.4f ratio=%.4f\n", M, R.foldb, R.foldc, R.foldb / R.foldc);
        if (has_wv) {
            run_seq(seqs[sidx("partfin")]); run_seq(seqs[sidx("wv4")]);
            const size_t tp = (size_t)M * hc, tc = (size_t)M * hc * hc;
            Diffs dp = diff_u32(bpre[0], bpre[1], tp), dq = diff_u32(bpost[0], bpost[1], tp), dc = diff_u32(bcomb[0], bcomb[1], tc);
            printf("BENCH189 exact form=mix rows=%ld pre_diff=%ld/%zu post_diff=%ld/%zu comb_diff=%ld/%zu nonfin=%ld/%ld/%ld maxabs=%.3e/%.3e/%.3e rel_l2=%.3e/%.3e/%.3e\n",
                   M, dp.diff, tp, dq.diff, tp, dc.diff, tc, dp.nonfin, dq.nonfin, dc.nonfin,
                   dp.maxabs, dq.maxabs, dc.maxabs, dp.rel_l2, dq.rel_l2, dc.rel_l2);
            printf("BENCH189 hash form=mix rows=%ld base=%016llx cand=%016llx\n", M,
                   (unsigned long long)fnv([bcomb[0] contents], tc * 4),
                   (unsigned long long)fnv([bcomb[1] contents], tc * 4));
        }
        if (has_pv) {
            run_seq(seqs[sidx("pcn")]); run_seq(seqs[sidx("pcnv")]);
            Diffs dout = diff_u16(bout[1], bout[0], hnum), dx = diff_u16(bx[1], bx[0], nnum), dy = diff_u16(by[1], by[0], nnum);
            printf("BENCH189 exact form=pcn rows=%ld out_diff=%ld/%zu x_diff=%ld/%zu y_diff=%ld/%zu nonfin=%ld/%ld/%ld maxabs=%.3e/%.3e/%.3e rel_l2=%.3e/%.3e/%.3e\n",
                   M, dout.diff, hnum, dx.diff, nnum, dy.diff, nnum, dout.nonfin, dx.nonfin, dy.nonfin,
                   dout.maxabs, dx.maxabs, dy.maxabs, dout.rel_l2, dx.rel_l2, dy.rel_l2);
            printf("BENCH189 hash form=pcn rows=%ld base=%016llx cand=%016llx\n", M,
                   (unsigned long long)fnv([by[1] contents], nnum * 2),
                   (unsigned long long)fnv([by[0] contents], nnum * 2));
        }
        if (M > 8 && has_wv && has_pv) {
            run_seq(seqs[sidx("foldb")]); run_seq(seqs[sidx("foldc")]);
            const size_t tp = (size_t)M * hc, tc = (size_t)M * hc * hc;
            Diffs dout = diff_u16(bout[0], bout[1], hnum), dx = diff_u16(bx[0], bx[1], nnum), dy = diff_u16(by[0], by[1], nnum);
            Diffs dp = diff_u32(bpre[0], bpre[1], tp), dq = diff_u32(bpost[0], bpost[1], tp), dc = diff_u32(bcomb[0], bcomb[1], tc);
            printf("BENCH189 exact form=fold rows=%ld out_diff=%ld/%zu x_diff=%ld/%zu y_diff=%ld/%zu pre_diff=%ld post_diff=%ld comb_diff=%ld/%zu nonfin=%ld/%ld/%ld/%ld/%ld maxabs=%.3e/%.3e/%.3e/%.3e/%.3e rel_l2=%.3e/%.3e/%.3e/%.3e/%.3e\n",
                   M, dout.diff, hnum, dx.diff, nnum, dy.diff, nnum, dp.diff, dq.diff, dc.diff, tc,
                   dout.nonfin, dx.nonfin, dy.nonfin, dp.nonfin, dq.nonfin,
                   dout.maxabs, dx.maxabs, dy.maxabs, dp.maxabs, dq.maxabs,
                   dout.rel_l2, dx.rel_l2, dy.rel_l2, dp.rel_l2, dq.rel_l2);
            printf("BENCH189 hash form=fold rows=%ld base=%016llx cand=%016llx\n", M,
                   (unsigned long long)fnv([bcomb[0] contents], tc * 4),
                   (unsigned long long)fnv([bcomb[1] contents], tc * 4));
        }
    }
    int i12 = -1, i71 = -1, i25 = -1, i29 = -1, i1 = -1;
    for (int i = 0; i < nrows; ++i) {
        if (rows[i] == 12288) i12 = i; else if (rows[i] == 7104) i71 = i; else if (rows[i] == 2560) i25 = i;
        else if (rows[i] == 29) i29 = i; else if (rows[i] == 1) i1 = i;
    }
    if (i12 >= 0 && i71 >= 0 && i25 >= 0 && i29 >= 0 && i1 >= 0) {
        auto full = [](double t12, double t71, double t29, double t1) { return 10 * t12 + t71 + t29 + 15 * t1; };
        auto band = [](double t25, double t29, double t1) { return 11 * t25 + t29 + 15 * t1; };
        auto mixb = [&](int i) { return (rows[i] <= 16) ? (res[i].qf > 0 ? res[i].qf : res[i].r2)
                                                        : (res[i].partfin > 0 ? res[i].partfin : res[i].r2); };
        auto mixc = [&](int i) { return (rows[i] <= 16) ? mixb(i) : (res[i].has_wv ? res[i].wv4 : mixb(i)); };
        auto pcnb = [&](int i) { return res[i].pcn; };
        auto pcnc = [&](int i) { return res[i].has_pv ? res[i].pcnv : res[i].pcn; };
        auto foldb = [&](int i) { return res[i].foldb > 0 ? res[i].foldb : res[i].pcn + res[i].r2; };
        auto foldc = [&](int i) { return res[i].foldc > 0 ? res[i].foldc : foldb(i); };
        const double mbf = full(mixb(i12), mixb(i71), mixb(i29), mixb(i1));
        const double mcf = full(mixc(i12), mixc(i71), mixc(i29), mixc(i1));
        const double mbb = band(mixb(i25), mixb(i29), mixb(i1));
        const double pbf = full(pcnb(i12), pcnb(i71), pcnb(i29), pcnb(i1));
        const double pcf = full(pcnc(i12), pcnc(i71), pcnc(i29), pcnc(i1));
        const double fbf = full(foldb(i12), foldb(i71), foldb(i29), foldb(i1));
        const double fcf = full(foldc(i12), foldc(i71), foldc(i29), foldc(i1));
        const double fbb = band(foldb(i25), foldb(i29), foldb(i1));
        const double fbc = band(foldc(i25), foldc(i29), foldc(i1));
        printf("BENCH189 weighted mix_form base_full=%.3f cand_full=%.3f ratio=%.4f base_band=%.3f\n",
               mbf, mcf, mbf / mcf, mbb);
        printf("BENCH189 weighted pcn_form base_full=%.3f cand_full=%.3f ratio=%.4f\n", pbf, pcf, pbf / pcf);
        printf("BENCH189 weighted fold_form base_full=%.3f cand_full=%.3f ratio=%.4f base_band=%.3f cand_band=%.3f ratio_band=%.4f\n",
               fbf, fcf, fbf / fcf, fbb, fbc, fbb / fbc);
        const double pair_b = 37 * fbf + 40 * fbb + 3 * mbf + pbf;
        const double pair_c = 37 * fcf + 40 * fbc + 3 * mcf + pcf;
        printf("BENCH189 weighted pair_family base_ms=%.3f cand_ms=%.3f ratio=%.4f\n", pair_b, pair_c, pair_b / pair_c);
    }
    printf("done\n");
    return 0;
}}
