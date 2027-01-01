// bench188 -- AMD prefill mhc family call cost on the card: the exported r4d_rad_mhc_mix and
// r4d_rad_mhc_post_collapse_rmsnorm entries at the production prefill shapes (n=5120, hc=4,
// iterations=20) and rows from the 130k spec-OFF profile: 12288 full chunks (10), 7104 tail (1),
// 2560 CED decoder band (11 per band weight), 29 tiny tail (1), 1 decode step (15). Arms select
// RADIANCE_MHC_PREFILL: 0 baseline, 1 pcn vector only, 2 mix WV4 only, 3 both (default).
//   bench188 <libr4d.so> [iters=20] [rows=12288,7104,2560,29,1]
#include "rad_abi.h"
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef int (*Fn)(const RadArgs*, void*);
typedef int64_t (*ScratchFn)(const RadArgs*);

static void chk(hipError_t e, const char* what) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "bench188: %s failed: %s\n", what, hipGetErrorString(e));
    std::exit(1);
}

static uint32_t g_rnd = 0x18818818u;
static uint32_t rnd32() {
    g_rnd ^= g_rnd << 13; g_rnd ^= g_rnd >> 17; g_rnd ^= g_rnd << 5;
    return g_rnd;
}

// bf16 in about [-2, 2) with exponent 127: finite, non-trivial.
static std::vector<uint16_t> bf_bits(size_t n, uint32_t seed) {
    g_rnd = seed;
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = rnd32();
        v[i] = (uint16_t)((r & 0x7fu) | 0x3f80u | ((r & 1u) << 15));
    }
    return v;
}
static std::vector<float> f_vec(size_t n, float amp, uint32_t seed) {
    g_rnd = seed;
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i)
        v[i] = ((float)(rnd32() >> 8) / 16777216.0f * 2.0f - 1.0f) * amp;
    return v;
}
static std::vector<float> w_f32(size_t n) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = 1.0f + 0.1f * (float)(i % 7);
    return v;
}
static std::vector<uint16_t> f32_to_bf16_bits(const std::vector<float>& f) {
    std::vector<uint16_t> v(f.size());
    for (size_t i = 0; i < f.size(); ++i) {
        uint32_t u = 0; std::memcpy(&u, &f[i], 4);
        v[i] = (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
    }
    return v;
}

static void* dev_alloc(size_t bytes, const char* what) {
    void* p = nullptr;
    chk(hipMalloc(&p, bytes), what);
    return p;
}
static void upload(void* d, const void* h, size_t bytes) {
    if (bytes) chk(hipMemcpy(d, h, bytes, hipMemcpyHostToDevice), "H2D");
}
static void download(void* h, const void* d, size_t bytes) {
    if (bytes) chk(hipMemcpy(h, d, bytes, hipMemcpyDeviceToHost), "D2H");
}

static uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}
static long nonfin_f32(const void* p, size_t n) {
    const uint32_t* w = (const uint32_t*)p; long c = 0;
    for (size_t i = 0; i < n; ++i) c += ((w[i] >> 23) & 0xffu) == 0xffu;
    return c;
}
static long nonfin_bf16(const void* p, size_t n) {
    const uint16_t* w = (const uint16_t*)p; long c = 0;
    for (size_t i = 0; i < n; ++i) c += ((w[i] >> 7) & 0xffu) == 0xffu;
    return c;
}
static long bitdiff16(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    const size_t n = a.size() / 2; long c = 0;
    const uint16_t* x = (const uint16_t*)a.data(); const uint16_t* y = (const uint16_t*)b.data();
    for (size_t i = 0; i < n; ++i) c += x[i] != y[i];
    return c;
}
static long bitdiff32(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    const size_t n = a.size() / 4; long c = 0;
    const uint32_t* x = (const uint32_t*)a.data(); const uint32_t* y = (const uint32_t*)b.data();
    for (size_t i = 0; i < n; ++i) c += x[i] != y[i];
    return c;
}

static RadTensor mat2(void* d, uint32_t dt, int64_t r, int64_t c) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c; t.stride[0] = c; t.stride[1] = 1;
    return t;
}
static RadTensor vec1(void* d, uint32_t dt, int64_t n) {
    RadTensor t{}; t.data = d; t.dtype = dt; t.rank = 1;
    t.shape[0] = n; t.stride[0] = 1;
    return t;
}

template <class F>
static void time_launch(F f, int iters, double& min_us, double& avg_us) {
    for (int i = 0; i < 2; ++i) {
        const int rc = f();
        if (rc != RAD_OK) { std::fprintf(stderr, "launch rc=%d\n", rc); std::exit(1); }
    }
    chk(hipStreamSynchronize(nullptr), "warmup sync");
    double best = 1e30, sum = 0.0;
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        const int rc = f();
        chk(hipStreamSynchronize(nullptr), "sync");
        const double us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0).count();
        if (rc != RAD_OK || us <= 0.0) { std::fprintf(stderr, "launch rc=%d\n", rc); std::exit(1); }
        best = std::min(best, us); sum += us;
    }
    min_us = best; avg_us = sum / iters;
}

struct Err { double maxabs, rel_l2; };
static Err err_f32(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    const size_t n = a.size() / 4;
    const float* x = (const float*)a.data(); const float* y = (const float*)b.data();
    double mx = 0.0, l2 = 0.0, ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double)x[i] - (double)y[i]);
        if (d > mx) mx = d;
        l2 += d * d; ref += (double)x[i] * (double)x[i];
    }
    return { mx, ref > 0 ? std::sqrt(l2 / ref) : 0.0 };
}
static double bf_to_f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16; float f = 0.0f; std::memcpy(&f, &u, 4); return (double)f;
}
static Err err_bf16(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    const size_t n = a.size() / 2;
    const uint16_t* x = (const uint16_t*)a.data(); const uint16_t* y = (const uint16_t*)b.data();
    double mx = 0.0, l2 = 0.0, ref = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double xv = bf_to_f(x[i]), d = std::fabs(xv - bf_to_f(y[i]));
        if (d > mx) mx = d;
        l2 += d * d; ref += xv * xv;
    }
    return { mx, ref > 0 ? std::sqrt(l2 / ref) : 0.0 };
}

struct ArmOut {
    double min_us = 0.0, avg_us = 0.0;
    uint64_t hash = 0;
    long nonfin = 0, bitdiff = 0;
    double maxabs = 0.0, rel_l2 = 0.0;
};

static void report(const char* form, long rows, const char* arm, const ArmOut& r) {
    std::printf("BENCH188 form=%s rows=%ld arm=%s min_ms=%.4f avg_ms=%.4f nonfin=%ld bitdiff=%ld maxabs=%.3e rel_l2=%.3e hash=%016llx\n",
                form, rows, arm, r.min_us / 1000.0, r.avg_us / 1000.0, r.nonfin, r.bitdiff,
                r.maxabs, r.rel_l2, (unsigned long long)r.hash);
    std::fflush(stdout);
}

// ---------------------------------------------------------------- mhc_mix
static void run_mix_shape(Fn mix_fn, ScratchFn scr_fn, long M, int iters,
                          ArmOut out[3], const long row_idx[5], long shape_i) {
    const long width = 20480, mix = 24, hc = 4;
    const size_t hN = (size_t)M * (size_t)width;
    std::vector<uint16_t> hh = bf_bits(hN, 0x101u + (uint32_t)M);
    const size_t fnN = (size_t)mix * (size_t)width;
    std::vector<float> hfn = f_vec(fnN, 0.02f, 0x202u + (uint32_t)M);
    std::vector<float> hsc = { 0.1f, 0.1f, 0.1f };
    std::vector<float> hbs = f_vec((size_t)mix, 0.5f, 0x303u + (uint32_t)M);
    const size_t preN = (size_t)M * hc, combN = (size_t)M * hc * hc;
    const size_t preBytes = preN * sizeof(float), combBytes = combN * sizeof(float);
    void* d_h = dev_alloc(hN * 2, "mix h");
    void* d_fn = dev_alloc(fnN * 4, "mix fn");
    void* d_sc = dev_alloc(hsc.size() * 4, "mix sc");
    void* d_bs = dev_alloc(hbs.size() * 4, "mix bs");
    void* d_pre = dev_alloc(preBytes, "mix pre");
    void* d_post = dev_alloc(preBytes, "mix post");
    void* d_comb = dev_alloc(combBytes, "mix comb");
    upload(d_h, hh.data(), hN * 2);
    upload(d_fn, hfn.data(), fnN * 4);
    upload(d_sc, hsc.data(), hsc.size() * 4);
    upload(d_bs, hbs.data(), hbs.size() * 4);
    chk(hipMemset(d_pre, 0, preBytes), "memset pre");
    chk(hipMemset(d_post, 0, preBytes), "memset post");
    chk(hipMemset(d_comb, 0, combBytes), "memset comb");

    RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", 5120), RAD_INT("hc", hc),
                      RAD_INT("iterations", 20), RAD_F64("eps", 1e-20),
                      RAD_F64("hc_eps", 1e-6), RAD_INT("chain", 1) };
    RadTensor ts[7] = {
        mat2(d_h, RAD_BF16, M, width), mat2(d_fn, RAD_F32, mix, width),
        vec1(d_sc, RAD_F32, 3), vec1(d_bs, RAD_F32, mix),
        mat2(d_pre, RAD_F32, M, hc), mat2(d_post, RAD_F32, M, hc),
        mat2(d_comb, RAD_F32, M, hc * hc),
    };
    RadArgs a{}; a.t = ts; a.n_t = 7; a.p = ps; a.n_p = 7; a.world_size = 1;
    const int64_t scb = scr_fn ? scr_fn(&a) : 0;
    void* d_scratch = scb > 0 ? dev_alloc((size_t)scb, "mix scratch") : nullptr;
    a.scratch = d_scratch; a.scratch_bytes = scb;

    const char* arms[3] = { "0", "2", "3" };
    const char* names[3] = { "base", "mix_wv4", "both" };
    std::vector<uint8_t> base_all((size_t)(2 * preBytes + combBytes));
    for (int ai = 0; ai < 3; ++ai) {
        setenv("RADIANCE_MHC_PREFILL", arms[ai], 1);
        time_launch([&] { return mix_fn(&a, nullptr); }, iters, out[ai].min_us, out[ai].avg_us);
        std::vector<uint8_t> cur(base_all.size());
        download(cur.data(), d_pre, preBytes);
        download(cur.data() + preBytes, d_post, preBytes);
        download(cur.data() + 2 * preBytes, d_comb, combBytes);
        out[ai].hash = fnv(cur.data(), cur.size());
        out[ai].nonfin = nonfin_f32(cur.data(), (size_t)preN) * 2 + nonfin_f32(
            cur.data() + 2 * preBytes, combN);
        if (ai == 0) base_all = cur;
        else if (out[ai].hash != out[0].hash) {
            out[ai].bitdiff = bitdiff32(base_all, cur);
            const Err e = err_f32(base_all, cur);
            out[ai].maxabs = e.maxabs; out[ai].rel_l2 = e.rel_l2;
        }
        report("mhc_mix", M, names[ai], out[ai]);
    }
    setenv("RADIANCE_MHC_PREFILL", "3", 1);
    (void)row_idx; (void)shape_i;
    if (d_scratch) hipFree(d_scratch);
    hipFree(d_h); hipFree(d_fn); hipFree(d_sc); hipFree(d_bs);
    hipFree(d_pre); hipFree(d_post); hipFree(d_comb);
}

// ------------------------------------------------------- mhc_post_collapse_rmsnorm
static void run_pcn_shape(Fn pcn_fn, long M, int iters, bool wf32, const char* form,
                          int n_arms, const char* arms[3], const char* names[3], ArmOut out[3]) {
    const long n = 5120, hc = 4, width = hc * n;
    const size_t xiN = (size_t)M * (size_t)n, hN = (size_t)M * (size_t)width;
    std::vector<uint16_t> hxi = bf_bits(xiN, 0x404u + (uint32_t)M);
    std::vector<uint16_t> hh = bf_bits(hN, 0x505u + (uint32_t)M);
    std::vector<float> hpost = f_vec((size_t)M * hc, 0.5f, 0x606u + (uint32_t)M);
    std::vector<float> hcomb = f_vec((size_t)M * hc * hc, 0.25f, 0x707u + (uint32_t)M);
    std::vector<float> hpre = f_vec((size_t)M * hc, 0.5f, 0x808u + (uint32_t)M);
    std::vector<float> hw;
    std::vector<uint16_t> hw16;
    if (wf32) hw = w_f32((size_t)n);
    else hw16 = f32_to_bf16_bits(w_f32((size_t)n));

    const size_t xiB = xiN * 2, hB = hN * 2, outB = hN * 2, xB = xiN * 2, yB = xiN * 2;
    const size_t smallB = (size_t)M * hc * 4, combB = (size_t)M * hc * hc * 4;
    void* d_xi = dev_alloc(xiB, "pcn xi");
    void* d_h = dev_alloc(hB, "pcn h");
    void* d_post = dev_alloc(smallB, "pcn post");
    void* d_comb = dev_alloc(combB, "pcn comb");
    void* d_out = dev_alloc(outB, "pcn out");
    void* d_pre = dev_alloc(smallB, "pcn pre");
    void* d_x = dev_alloc(xB, "pcn x");
    void* d_w = dev_alloc(wf32 ? (size_t)n * 4 : (size_t)n * 2, "pcn w");
    void* d_y = dev_alloc(yB, "pcn y");
    upload(d_xi, hxi.data(), xiB);
    upload(d_h, hh.data(), hB);
    upload(d_post, hpost.data(), smallB);
    upload(d_comb, hcomb.data(), combB);
    upload(d_pre, hpre.data(), smallB);
    upload(d_w, wf32 ? (const void*)hw.data() : (const void*)hw16.data(), wf32 ? (size_t)n * 4 : (size_t)n * 2);

    RadParam ps[] = { RAD_INT("M", M), RAD_INT("n", n), RAD_INT("hc", hc),
                      RAD_F64("eps", 1e-20), RAD_F64("wadd", 0.0), RAD_F64("mult", 1.0),
                      RAD_INT("chain", 1) };
    RadTensor ts[9] = {
        mat2(d_xi, RAD_BF16, M, n), mat2(d_h, RAD_BF16, M, width),
        mat2(d_post, RAD_F32, M, hc), mat2(d_comb, RAD_F32, M, hc * hc),
        mat2(d_out, RAD_BF16, M, width), mat2(d_pre, RAD_F32, M, hc),
        mat2(d_x, RAD_BF16, M, n),
        vec1(d_w, wf32 ? RAD_F32 : RAD_BF16, n),
        mat2(d_y, RAD_BF16, M, n),
    };
    RadArgs a{}; a.t = ts; a.n_t = 9; a.p = ps; a.n_p = 7; a.world_size = 1;

    const size_t total = outB + xB + yB;
    std::vector<uint8_t> base_all(total);
    for (int ai = 0; ai < n_arms; ++ai) {
        setenv("RADIANCE_MHC_PREFILL", arms[ai], 1);
        time_launch([&] { return pcn_fn(&a, nullptr); }, iters, out[ai].min_us, out[ai].avg_us);
        std::vector<uint8_t> cur(total);
        download(cur.data(), d_out, outB);
        download(cur.data() + outB, d_x, xB);
        download(cur.data() + outB + xB, d_y, yB);
        out[ai].hash = fnv(cur.data(), cur.size());
        out[ai].nonfin = nonfin_bf16(cur.data(), (size_t)hN) +
                         nonfin_bf16(cur.data() + outB, xiN) * 2;
        if (ai == 0) base_all = cur;
        else if (out[ai].hash != out[0].hash) {
            out[ai].bitdiff = bitdiff16(base_all, cur);
            const Err e = err_bf16(base_all, cur);
            out[ai].maxabs = e.maxabs; out[ai].rel_l2 = e.rel_l2;
        }
        report(form, M, names[ai], out[ai]);
    }
    setenv("RADIANCE_MHC_PREFILL", "3", 1);
    hipFree(d_xi); hipFree(d_h); hipFree(d_post); hipFree(d_comb);
    hipFree(d_out); hipFree(d_pre); hipFree(d_x); hipFree(d_w); hipFree(d_y);
}

static long find_row(const long rows[5], long x) {
    for (int i = 0; i < 5; ++i) if (rows[i] == x) return i;
    return -1;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: bench188 <libr4d.so> [iters=20] [rows=12288,7104,2560,29,1]\n");
        return 2;
    }
    const char* lib = argv[1];
    const int iters = argc > 2 ? std::atoi(argv[2]) : 20;
    long rows[5] = { 12288, 7104, 2560, 29, 1 };
    if (argc > 3) {
        char buf[256]; std::strncpy(buf, argv[3], sizeof buf - 1); buf[sizeof buf - 1] = 0;
        int k = 0; char* tok = strtok(buf, ",");
        while (tok && k < 5) { rows[k++] = std::atol(tok); tok = strtok(nullptr, ","); }
        while (k < 5) rows[k++] = 0;
    }

    void* h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen(%s): %s\n", lib, dlerror()); return 1; }
    Fn mix_fn = (Fn)dlsym(h, "r4d_rad_mhc_mix");
    ScratchFn scr_fn = (ScratchFn)dlsym(h, "r4d_rad_mhc_mix_scratch");
    Fn pcn_fn = (Fn)dlsym(h, "r4d_rad_mhc_post_collapse_rmsnorm");
    if (!mix_fn || !scr_fn || !pcn_fn) { std::fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }

    ArmOut mix_r[5][3], pcn_r[5][3], pcn16_r[5][2];
    const char* pcn_arms[3] = { "0", "1", "3" };
    const char* pcn_names[3] = { "base", "pcn_vec", "both" };
    const char* p16_arms[2] = { "0", "1" };
    const char* p16_names[2] = { "base", "pcn_vec" };
    const long row_idx[5] = { 0, 0, 0, 0, 0 };

    for (int i = 0; i < 5; ++i) {
        if (rows[i] <= 0) break;
        run_mix_shape(mix_fn, scr_fn, rows[i], iters, mix_r[i], row_idx, i);
        ArmOut o16[3];
        run_pcn_shape(pcn_fn, rows[i], iters, true, "pcn_w32", 3, pcn_arms, pcn_names, pcn_r[i]);
        run_pcn_shape(pcn_fn, rows[i], iters, false, "pcn_w16", 2, p16_arms, p16_names, o16);
        for (int a = 0; a < 2; ++a) pcn16_r[i][a] = o16[a];
    }

    // Weighted family totals from the profile's per-weight call multiplicities (per card; 4 ranks).
    const long r12 = find_row(rows, 12288), r71 = find_row(rows, 7104), r25 = find_row(rows, 2560),
               r29 = find_row(rows, 29), r1 = find_row(rows, 1);
    if (r12 >= 0 && r71 >= 0 && r25 >= 0 && r29 >= 0 && r1 >= 0) {
        const double fam_arms[3] = { 0, 2, 3 };
        const char* fam_names[3] = { "base", "mix_wv4", "both" };
        double mix_tot[3] = { 0, 0, 0 }, pcn_tot[3] = { 0, 0, 0 };
        for (int a = 0; a < 3; ++a) {
            const double t12 = mix_r[r12][a].min_us, t71 = mix_r[r71][a].min_us,
                         t25 = mix_r[r25][a].min_us, t29 = mix_r[r29][a].min_us,
                         t1 = mix_r[r1][a].min_us;
            const double full = 10 * t12 + t71 + t29 + 15 * t1;
            const double band = 11 * t25 + t29 + 15 * t1;
            mix_tot[a] = 4.0 * (40.0 * full + 40.0 * band) / 1000.0;  // ms, 4-rank aggregate
            const double p12 = pcn_r[r12][a].min_us, p71 = pcn_r[r71][a].min_us,
                         p25 = pcn_r[r25][a].min_us, p29 = pcn_r[r29][a].min_us,
                         p1 = pcn_r[r1][a].min_us;
            pcn_tot[a] = 4.0 * (38.0 * (10 * p12 + p71) + 39.0 * (11 * p25) +
                                (10 * p12 + p71 + p29 + 15 * p1)) / 1000.0;
        }
        for (int a = 0; a < 3; ++a)
            std::printf("BENCH188 family form=mhc_mix arm=%s weighted_ms_4rank=%.2f ratio=%.4f\n",
                        fam_names[a], mix_tot[a], mix_tot[0] / mix_tot[a]);
        for (int a = 0; a < 3; ++a)
            std::printf("BENCH188 family form=mhc_pcn arm=%s weighted_ms_4rank=%.2f ratio=%.4f\n",
                        pcn_names[a], pcn_tot[a], pcn_tot[0] / pcn_tot[a]);
        for (int a = 0; a < 3; ++a)
            std::printf("BENCH188 family form=mhc_pair arm=%s weighted_ms_4rank=%.2f ratio=%.4f\n",
                        fam_names[a], mix_tot[a] + pcn_tot[a],
                        (mix_tot[0] + pcn_tot[0]) / (mix_tot[a] + pcn_tot[a]));
    }
    // pcn w16 ratios (measured at every shape; no family weighting).
    for (int i = 0; i < 5; ++i)
        if (rows[i] > 0)
            std::printf("BENCH188 ratio form=pcn_w16 rows=%ld ratio=%.4f bitdiff=%ld\n",
                        rows[i], pcn16_r[i][0].min_us / pcn16_r[i][1].min_us,
                        pcn16_r[i][1].bitdiff);
    dlclose(h);
    return 0;
}
