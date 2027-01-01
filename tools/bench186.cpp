// bench186 -- the Engram projection's q6_K dense GEMM (gemm_nt_ggml) call cost on the card:
// the same libr4d.so entry the plugin exports, at the prefill chunk's N/K/M, with x on the card
// and x in mapped host memory (the Engram gather's arena). Times a call, hashes the output bits.
//   bench186 <libr4d.so> <M> [iters=8] [N=25600] [K=6144]
#include "rad_abi.h"
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef int (*GemmFn)(const RadArgs*, void*);

static void chk(int rc, const char* what) {
    if (rc == hipSuccess) return;
    std::fprintf(stderr, "bench186: %s failed (%d)\n", what, rc);
    std::exit(1);
}

static uint64_t g_s = 0x1861861861861861ull;
static uint32_t rnd32() {
    g_s ^= g_s << 13; g_s ^= g_s >> 7; g_s ^= g_s << 17;
    return (uint32_t)(g_s >> 16);
}

/* FNV-1a over the output bits. */
static uint64_t fnv(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

static RadTensor tensor2d(void* data, uint32_t dtype, int64_t d0, int64_t d1) {
    RadTensor t{};
    t.data = data; t.dtype = dtype; t.rank = 2;
    t.shape[0] = d0; t.shape[1] = d1;
    t.stride[0] = d1; t.stride[1] = 1;
    return t;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: bench186 libr4d.so M [iters=8] [N=25600] [K=6144]\n"); return 2; }
    const char* lib = argv[1];
    const int64_t M = std::atoll(argv[2]);
    const int iters = argc > 3 ? std::atoi(argv[3]) : 8;
    const int64_t N = argc > 4 ? std::atoll(argv[4]) : 25600;
    const int64_t K = argc > 5 ? std::atoll(argv[5]) : 6144;
    const int64_t rb = K / 256 * 210;                    // q6_K: 210 bytes a 256
    const size_t wb = (size_t)N * (size_t)rb, xb = (size_t)M * (size_t)K * 2, yb = (size_t)M * (size_t)N * 2;

    void* h = dlopen(lib, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen(%s): %s\n", lib, dlerror()); return 1; }
    GemmFn gemm = (GemmFn)dlsym(h, "r4d_rad_gemm_nt_ggml_tiled");
    if (!gemm) { std::fprintf(stderr, "dlsym: %s\n", dlerror()); return 1; }

    std::vector<uint8_t> w(wb);
    for (auto& v : w) v = (uint8_t)rnd32();
    std::vector<uint16_t> x((size_t)M * (size_t)K);
    for (auto& v : x) v = (uint16_t)(0x3f00 | (rnd32() & 0x7f));

    void* dW = nullptr; chk(hipMalloc(&dW, wb), "hipMalloc W");
    chk(hipMemcpy(dW, w.data(), wb, hipMemcpyHostToDevice), "hipMemcpy W");
    void* dX = nullptr; chk(hipMalloc(&dX, xb), "hipMalloc X");
    chk(hipMemcpy(dX, x.data(), xb, hipMemcpyHostToDevice), "hipMemcpy X");
    void* hX = nullptr; chk(hipHostMalloc(&hX, xb, hipHostMallocMapped), "hipHostMalloc X");
    std::memcpy(hX, x.data(), xb);
    void* dY = nullptr; chk(hipMalloc(&dY, yb), "hipMalloc Y");
    std::vector<uint16_t> y((size_t)M * (size_t)N);

    const RadParam ps[] = { RAD_INT("M", M), RAD_INT("N", N), RAD_INT("K", K),
                            RAD_STR("type", "q6_K"), RAD_STR("dtype", "bf16") };
    uint64_t hashes[2] = {0, 0};
    const char* modes[2] = { "dev", "host" };
    for (int mode = 0; mode < 2; ++mode) {
        void* xptr = mode ? hX : dX;
        RadTensor ts[3] = { tensor2d(xptr, RAD_BF16, M, K), tensor2d(dW, RAD_U8, N, rb),
                            tensor2d(dY, RAD_BF16, M, N) };
        RadArgs a{};
        a.t = ts; a.n_t = 3; a.p = ps; a.n_p = (int)(sizeof(ps) / sizeof(ps[0])); a.world_size = 1;
        int rc = gemm(&a, nullptr);
        if (rc != RAD_OK) { std::fprintf(stderr, "launch rc=%d mode=%s\n", rc, modes[mode]); return 1; }
        chk(hipStreamSynchronize(nullptr), "sync");
        double best = 1e30, sum = 0;
        for (int i = 0; i < iters; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            rc = gemm(&a, nullptr);
            if (rc != RAD_OK) { std::fprintf(stderr, "launch rc=%d mode=%s\n", rc, modes[mode]); return 1; }
            chk(hipStreamSynchronize(nullptr), "sync");
            double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (us < best) best = us;
            sum += us;
        }
        chk(hipMemcpy(y.data(), dY, yb, hipMemcpyDeviceToHost), "hipMemcpy Y");
        hashes[mode] = fnv(y.data(), yb);
        std::printf("BENCH186 lib=%s M=%lld N=%lld K=%lld q6_K mode=%s min_us=%.1f avg_us=%.1f hash=%016llx\n",
                    lib, (long long)M, (long long)N, (long long)K, modes[mode], best, sum / iters,
                    (unsigned long long)hashes[mode]);
        std::fflush(stdout);
    }
    std::printf("BENCH186 lib=%s M=%lld bits_equal=%d\n", lib, (long long)M, hashes[0] == hashes[1]);
    chk(hipFree(dX), "hipFree");
    chk(hipHostFree(hX), "hipHostFree");
    chk(hipFree(dW), "hipFree");
    chk(hipFree(dY), "hipFree");
    return 0;
}
