/* xf_guard_check -- host check for the gg_xf_convert extent guard in gg_moe_m
 * (r4d_ds41_ggml_metal.mm, helpers in r4d_plugin.h). Boundary geometries whose AR*K overruns
 * the int dispatch grid or whose f32 need wraps 64 bits must be refused as RAD_E_SHAPE before
 * any Metal buffer is sized. Without the guard the same calls fall through to the A operand
 * slice and return RAD_E_STRIDE, so this check fails there.
 *
 *   clang++ -std=c++17 -O2 -I abi data/kbench_rows/xf_guard_check.cpp -o xf_guard_check
 *   ./xf_guard_check build/radiance_home/kernels/libr4d.so
 */
#include "rad_abi.h"
#include <dlfcn.h>
#include <cstdio>
#include <cstring>

/* The plugin's only engine symbols; the guard returns before any of them is called. */
extern "C" {
void* rad_metal_device(void) { return nullptr; }
int rad_metal_span(const void*, int64_t, void**, int64_t*) { return 0; }
int rad_metal_dispatch(RadStream, void*, void* const*, const int64_t*, int, const void*, size_t,
                       uint32_t, uint32_t, uint32_t, int) { return 0; }
}
typedef int (*LaunchFn)(const RadArgs*, RadStream);

static RadTensor mk(void* data, uint32_t dt, int rank, const int64_t* shape, const int64_t* stride) {
    RadTensor t;
    std::memset(&t, 0, sizeof t);
    t.data = data;
    t.dtype = dt;
    t.rank = (uint32_t)rank;
    for (int i = 0; i < rank; ++i) { t.shape[i] = shape[i]; t.stride[i] = stride[i]; }
    return t;
}

/* A moe_gemm_ggml call in the token-sorted form: T = AR routed rows, K whole 256-blocks wide,
 * one expert, N = 1. Data pointers are dummies; only the extents matter. */
static int call_gg_moe(LaunchFn launch, int64_t AR, int64_t K, int64_t x_ld) {
    static void* fake = (void*)0x1000;
    int64_t a_sh[2] = { AR, K }, a_st[2] = { x_ld, 1 };
    int64_t w_sh[3] = { 1, 1, K }, w_st[3] = { K, K, 1 };
    int64_t so_sh[1] = { AR }, so_st[1] = { 1 };
    int64_t of_sh[1] = { 2 }, of_st[1] = { 1 };
    int64_t y_sh[2] = { AR, 1 }, y_st[2] = { 1, 1 };
    RadTensor ts[5] = {
        mk(fake, RAD_BF16, 2, a_sh, a_st),
        mk(fake, RAD_F32, 3, w_sh, w_st),
        mk(fake, RAD_I32, 1, so_sh, so_st),
        mk(fake, RAD_I32, 1, of_sh, of_st),
        mk(fake, RAD_BF16, 2, y_sh, y_st),
    };
    RadParam p[6] = {
        { "N", RAD_P_INT, 1, 0, nullptr, 0.0 },
        { "K", RAD_P_INT, 0, 0, nullptr, 0.0 },
        { "n_expert", RAD_P_INT, 1, 0, nullptr, 0.0 },
        { "top_k", RAD_P_INT, 1, 0, nullptr, 0.0 },
        { "a_order", RAD_P_STR, 0, 0, "sorted", 0.0 },
        { "type", RAD_P_STR, 0, 0, "q5_K", 0.0 },
    };
    p[1].ival = K;
    RadArgs a;
    std::memset(&a, 0, sizeof a);
    a.t = ts; a.n_t = 5; a.p = p; a.n_p = 6;
    a.world_size = 1;
    return launch(&a, nullptr);
}

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: xf_guard_check <libr4d.so>\n"); return 2; }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen(%s): %s\n", argv[1], dlerror()); return 2; }
    LaunchFn launch = (LaunchFn)dlsym(h, "r4d_rad_moe_gemm_ggml_gemv");
    if (!launch) { std::fprintf(stderr, "dlsym: %s\n", dlerror()); return 2; }

    const int64_t kMax64 = 0x7fffffffffffffffLL / 4;
    const int64_t kMaxGrid = 0x7fffffffLL / 256;       /* AR whose AR*256 still fits an int grid */
    struct Case {
        const char* what; int64_t AR, K, x_ld; bool want_shape;
    } cs[] = {
        { "AR*K over int grid",         0x7fffffffLL, 256, 256, true },
        { "f32 need over 64 bits",      3,            256, 1152921504606846976LL, true },
        { "AR*K at the int grid edge",  kMaxGrid,     256, 256, false },
        { "need at the 64-bit edge",    3,            256, (kMax64 - 256) / 2, false },
    };
    int bad = 0;
    for (const Case& c : cs) {
        const int rc = call_gg_moe(launch, c.AR, c.K, c.x_ld);
        const bool ok = c.want_shape ? rc == RAD_E_SHAPE : rc == RAD_E_STRIDE;
        std::printf("%-28s AR=%lld K=%lld x_ld=%lld -> rc=%d (%s) %s\n", c.what, (long long)c.AR,
                    (long long)c.K, (long long)c.x_ld, rc, rad_strerror(rc), ok ? "ok" : "FAIL");
        if (!ok) ++bad;
    }
    std::printf("xf_guard_check: %s\n", bad ? "FAIL" : "all boundary cases ok");
    return bad ? 1 : 0;
}
