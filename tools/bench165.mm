// bench165: the slice-165 attention levers on the 164 K=32 kernel, source-substituted from the
// tree's r4d_ds41_attn.metal (same chunk shape as bench164: M=6144 H=64 D=512 win=128 topk=512
// lf8, ratios 1/2). Each arm is compiled as its own library and its output compared bit-for-bit
// against the unmodified kernel:
//   full     tree kernel (bit-exact reference)
//   nobar    every threadgroup_barrier removed (timing floor of the per-block cross-sgroup sync)
//   nopart   the 4-sgroup partial sum's 4 shared loads replaced by 1 (timing ablation)
//   fast     K=32 key loads fast-pathed when a block's 4 keys share a mode (bit-exact)
//   precomp  key descriptors precomputed once for all blocks (128 threads) + fast (bit-exact)
//   pp       ping-pong partial buffer + end-of-block barrier removed (bit-exact)
//   persistent  QK left + QK/PV destination cooperative tensors held live across blocks (bit-exact)
// macOS/Metal only:
//   clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//     tools/bench165.mm -o ~/m165/bench165
//   ~/m165/bench165 libr4d/r4d_ds41_attn.metal [M]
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

using Edits = std::vector<std::pair<std::string, std::string>>;
static std::string apply(std::string s, const Edits& ed, const char* arm) {
    for (auto& e : ed) {
        size_t p = s.find(e.first);
        if (p == std::string::npos) { printf("arm %s: pattern not found: %.40s\n", arm, e.first.c_str()); exit(1); }
        while (p != std::string::npos) {
            s.replace(p, e.first.size(), e.second);
            p = s.find(e.first, p + e.second.size());
        }
    }
    return s;
}

static const char* kB = "threadgroup_barrier(mem_flags::mem_threadgroup);";

static Edits edits_nobar() {
    return { { kB, ";" } };
}
static Edits edits_nopart() {
    return { { "const float v = PN ? ((partial[li] + partial[li + 32]) +\n"
                     "                                 partial[li + 64]) + partial[li + 96] : ((partial[li] + partial[32 * 16 + li]) +\n"
                     "                                 partial[64 * 16 + li]) + partial[96 * 16 + li];",
               "const float v = partial[li];" } };
}
static const char* kLoad4w =
    "                if constexpr (K32) {\n"
    "                    a0 = load_key4w(kw, wb, ks4[0], ko4[0], km4[0], dim);\n"
    "                    a1 = load_key4w(kw, wb, ks4[1], ko4[1], km4[1], dim);\n"
    "                    a2 = load_key4w(kw, wb, ks4[2], ko4[2], km4[2], dim);\n"
    "                    a3 = load_key4w(kw, wb, ks4[3], ko4[3], km4[3], dim);\n"
    "                } else {";
static const char* kLoadFast =
    "                if constexpr (K32) {\n"
    "                    if (km4[0] == 1 && km4[1] == 1 && km4[2] == 1 && km4[3] == 1) {\n"
    "                        a0 = *reinterpret_cast<const device bfloat4*>(kw + (ulong)ks4[0] * 512ul + (ulong)dim);\n"
    "                        a1 = *reinterpret_cast<const device bfloat4*>(kw + (ulong)ks4[1] * 512ul + (ulong)dim);\n"
    "                        a2 = *reinterpret_cast<const device bfloat4*>(kw + (ulong)ks4[2] * 512ul + (ulong)dim);\n"
    "                        a3 = *reinterpret_cast<const device bfloat4*>(kw + (ulong)ks4[3] * 512ul + (ulong)dim);\n"
    "                    } else if (km4[0] == 0 && km4[1] == 0 && km4[2] == 0 && km4[3] == 0) {\n"
    "                        a0 = *reinterpret_cast<const device bfloat4*>(wb + ko4[0] + dim);\n"
    "                        a1 = *reinterpret_cast<const device bfloat4*>(wb + ko4[1] + dim);\n"
    "                        a2 = *reinterpret_cast<const device bfloat4*>(wb + ko4[2] + dim);\n"
    "                        a3 = *reinterpret_cast<const device bfloat4*>(wb + ko4[3] + dim);\n"
    "                    } else {\n"
    "                        a0 = load_key4w(kw, wb, ks4[0], ko4[0], km4[0], dim);\n"
    "                        a1 = load_key4w(kw, wb, ks4[1], ko4[1], km4[1], dim);\n"
    "                        a2 = load_key4w(kw, wb, ks4[2], ko4[2], km4[2], dim);\n"
    "                        a3 = load_key4w(kw, wb, ks4[3], ko4[3], km4[3], dim);\n"
    "                    }\n"
    "                } else {";
static Edits edits_fast() { return { { kLoad4w, kLoadFast } }; }

static const char* kDescOld =
    "    const int nk = a->nk, win = a->win;\n"
    "    const int d0 = int(s) * 128;\n"
    "    for (int j0 = 0; j0 < nk; j0 += 32) {\n"
    "        if (s == 0u) {\n"
    "            const int j = j0 + int(lane);\n"
    "            int mode = -1;\n"
    "            uint o = 0;\n"
    "            uint kc = 0;\n"
    "            if (j < nk) {\n"
    "                if (j < win) {\n"
    "                    const long jj = p - win + 1 + j;\n"
    "                    const long r = jj - first;\n"
    "                    if (jj >= 0 && r >= 0 && r / a->bs < a->nwbt) {\n"
    "                        const long blk = wbt[(long)sq * a->wbtr + (r / a->bs) * a->wbtc];\n"
    "                        if (blk >= 0 && blk < a->nwblk) {\n"
    "                            mode = 0; o = (uint)((blk * a->bs + r % a->bs) * 512L);\n"
    "                        }\n"
    "                    }\n"
    "                } else if (a->comp) {\n"
    "                    const long c = sel[lm * a->selr + (long)(j - win) * a->selc];\n"
    "                    if (c >= 0) {\n"
    "                        const long col = (c * a->ratio) / a->cbs;\n"
    "                        if (col < a->ncbt) {\n"
    "                            const long blk = cbt[(long)sq * a->cbtr + col * a->cbtc];\n"
    "                            if (blk >= 0 && blk < a->ncblk) {\n"
    "                                mode = 1;\n"
    "                                kc = (uint)c;\n"
    "                                o = (uint)((blk * a->cbs + (c * a->ratio) % a->cbs) * (long)a->cslot);\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            kmode[lane] = mode;\n"
    "            koff[lane] = o;\n"
    "            if (WIDE) kslot[lane] = kc;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        /* An all-invalid 32-key block (index_topk fills a row's sel tail with -1) scores -inf for\n"
    "         * every key: p = 0, m and l unchanged, no acc rescale, so skipping it is bit-identical. */\n"
    "        if (KC && simd_all(kmode[lane] < 0)) {\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            continue;\n"
    "        }";
static const char* kDescNew =
    "    const int nk = a->nk, win = a->win;\n"
    "    const int d0 = int(s) * 128;\n"
    "    const int nblocks = (nk + 31) >> 5;\n"
    "    for (int idx = (int)(s * 32u + lane); idx < nblocks * 32; idx += 128) {\n"
    "        const int j = idx;\n"
    "        int mode = -1;\n"
    "        uint o = 0;\n"
    "        uint kc = 0;\n"
    "        if (j < nk) {\n"
    "            if (j < win) {\n"
    "                const long jj = p - win + 1 + j;\n"
    "                const long r = jj - first;\n"
    "                if (jj >= 0 && r >= 0 && r / a->bs < a->nwbt) {\n"
    "                    const long blk = wbt[(long)sq * a->wbtr + (r / a->bs) * a->wbtc];\n"
    "                    if (blk >= 0 && blk < a->nwblk) {\n"
    "                        mode = 0; o = (uint)((blk * a->bs + r % a->bs) * 512L);\n"
    "                    }\n"
    "                }\n"
    "            } else if (a->comp) {\n"
    "                const long c = sel[lm * a->selr + (long)(j - win) * a->selc];\n"
    "                if (c >= 0) {\n"
    "                    const long col = (c * a->ratio) / a->cbs;\n"
    "                    if (col < a->ncbt) {\n"
    "                        const long blk = cbt[(long)sq * a->cbtr + col * a->cbtc];\n"
    "                        if (blk >= 0 && blk < a->ncblk) {\n"
    "                            mode = 1;\n"
    "                            kc = (uint)c;\n"
    "                            o = (uint)((blk * a->cbs + (c * a->ratio) % a->cbs) * (long)a->cslot);\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        kmode[idx] = mode;\n"
    "        koff[idx] = o;\n"
    "        if (WIDE) kslot[idx] = kc;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (int j0 = 0; j0 < nk; j0 += 32) {\n"
    "        const int blk = j0 >> 5;\n"
    "        threadgroup const int* kmb = kmode + blk * 32;\n"
    "        threadgroup const uint* kob = koff + blk * 32;\n"
    "        threadgroup const uint* ksb = kslot + blk * 32;\n"
    "        if (KC && simd_all(kmb[lane] < 0)) {\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            continue;\n"
    "        }";
static Edits edits_precomp() {
    Edits e = edits_fast();
    e.push_back({ kDescOld, kDescNew });
    e.push_back({ "km4[j] = kmode[kk[j]];\n                ko4[j] = koff[kk[j]];\n                if (WIDE) ks4[j] = kslot[kk[j]];",
                  "km4[j] = kmb[kk[j]];\n                ko4[j] = kob[kk[j]];\n                if (WIDE) ks4[j] = ksb[kk[j]];" });
    e.push_back({ "a0 = load_key4w(kw, wb, kslot[k0], koff[k0], kmode[k0], dim);\n"
                   "                    a1 = load_key4w(kw, wb, kslot[k1], koff[k1], kmode[k1], dim);\n"
                   "                    a2 = load_key4w(kw, wb, kslot[k2], koff[k2], kmode[k2], dim);\n"
                   "                    a3 = load_key4w(kw, wb, kslot[k3], koff[k3], kmode[k3], dim);",
                   "a0 = load_key4w(kw, wb, ksb[k0], kob[k0], kmb[k0], dim);\n"
                   "                    a1 = load_key4w(kw, wb, ksb[k1], kob[k1], kmb[k1], dim);\n"
                   "                    a2 = load_key4w(kw, wb, ksb[k2], kob[k2], kmb[k2], dim);\n"
                   "                    a3 = load_key4w(kw, wb, ksb[k3], kob[k3], kmb[k3], dim);" });
    e.push_back({ "a0 = load_key4k<LF8>(wb, cc8, cb, koff[k0], kmode[k0], dim);\n"
                   "                a1 = load_key4k<LF8>(wb, cc8, cb, koff[k1], kmode[k1], dim);\n"
                   "                a2 = load_key4k<LF8>(wb, cc8, cb, koff[k2], kmode[k2], dim);\n"
                   "                a3 = load_key4k<LF8>(wb, cc8, cb, koff[k3], kmode[k3], dim);",
                   "a0 = load_key4k<LF8>(wb, cc8, cb, kob[k0], kmb[k0], dim);\n"
                   "                a1 = load_key4k<LF8>(wb, cc8, cb, kob[k1], kmb[k1], dim);\n"
                   "                a2 = load_key4k<LF8>(wb, cc8, cb, kob[k2], kmb[k2], dim);\n"
                   "                a3 = load_key4k<LF8>(wb, cc8, cb, kob[k3], kmb[k3], dim);" });
    e.push_back({ "a0 = load_key4<LF8>(wb, cc8, cb, koff[k0], kmode[k0], dim, e4);\n"
                   "                a1 = load_key4<LF8>(wb, cc8, cb, koff[k1], kmode[k1], dim, e4);\n"
                   "                a2 = load_key4<LF8>(wb, cc8, cb, koff[k2], kmode[k2], dim, e4);\n"
                   "                a3 = load_key4<LF8>(wb, cc8, cb, koff[k3], kmode[k3], dim, e4);",
                   "a0 = load_key4<LF8>(wb, cc8, cb, kob[k0], kmb[k0], dim, e4);\n"
                   "                a1 = load_key4<LF8>(wb, cc8, cb, kob[k1], kmb[k1], dim, e4);\n"
                   "                a2 = load_key4<LF8>(wb, cc8, cb, kob[k2], kmb[k2], dim, e4);\n"
                   "                a3 = load_key4<LF8>(wb, cc8, cb, kob[k3], kmb[k3], dim, e4);" });
    e.push_back({ "va0 = load_key4<LF8>(wb, cc8, cb, koff[kA], kmode[kA], dim0, e4);\n"
                   "                    vb0 = load_key4<LF8>(wb, cc8, cb, koff[kB], kmode[kB], dim0, e4);\n"
                   "                    va1 = load_key4<LF8>(wb, cc8, cb, koff[kA], kmode[kA], dim1, e4);\n"
                   "                    vb1 = load_key4<LF8>(wb, cc8, cb, koff[kB], kmode[kB], dim1, e4);",
                   "va0 = load_key4<LF8>(wb, cc8, cb, kob[kA], kmb[kA], dim0, e4);\n"
                   "                    vb0 = load_key4<LF8>(wb, cc8, cb, kob[kB], kmb[kB], dim0, e4);\n"
                   "                    va1 = load_key4<LF8>(wb, cc8, cb, kob[kA], kmb[kA], dim1, e4);\n"
                   "                    vb1 = load_key4<LF8>(wb, cc8, cb, kob[kB], kmb[kB], dim1, e4);" });
    e.push_back({ "if (kmode[int(home.x) + j] >= 0) vm |= 1u << j;\n            if (kmode[16 + int(home.x) + j] >= 0) vm |= 1u << (4 + j);",
                  "if (kmb[int(home.x) + j] >= 0) vm |= 1u << j;\n            if (kmb[16 + int(home.x) + j] >= 0) vm |= 1u << (4 + j);" });
    e.push_back({ "threadgroup int kmode[32];", "threadgroup int kmode[768];" });
    e.push_back({ "threadgroup uint koff[32];", "threadgroup uint koff[768];" });
    e.push_back({ "threadgroup uint kslot[32];", "threadgroup uint kslot[768];" });
    return e;
}
static Edits edits_pp() {
    Edits e;
    e.push_back({ "threadgroup float partial[4][32][16];", "threadgroup float partial[2][4][32][16];" });
    e.push_back({ "&partial[0][0][0]", "&partial[0][0][0][0]" });
    e.push_back({ "        if (KC && simd_all(kmode[lane] < 0)) {\n"
                   "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                   "            continue;\n"
                   "        }",
                  "        if (KC && simd_all(kmode[lane] < 0)) {\n"
                  "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
                  "            continue;\n"
                  "        }\n"
                  "        const int pbase = ((j0 >> 5) & 1) * 2048;" });
    e.push_back({ "            if (PN) {\n"
                   "                partial[((int)e * 4 + (int)s) * 32 + (int)lane] = lo_s[e];\n"
                   "                partial[((8 + (int)e) * 4 + (int)s) * 32 + (int)lane] = hi_s[e];\n"
                   "            } else {\n"
                   "                partial[((int)s * 32 + (int)lane) * 16 + (int)e] = lo_s[e];\n"
                   "                partial[((int)s * 32 + (int)lane) * 16 + 8 + (int)e] = hi_s[e];\n"
                   "            }",
                  "            if (PN) {\n"
                  "                partial[pbase + ((int)e * 4 + (int)s) * 32 + (int)lane] = lo_s[e];\n"
                  "                partial[pbase + ((8 + (int)e) * 4 + (int)s) * 32 + (int)lane] = hi_s[e];\n"
                  "            } else {\n"
                  "                partial[pbase + ((int)s * 32 + (int)lane) * 16 + (int)e] = lo_s[e];\n"
                  "                partial[pbase + ((int)s * 32 + (int)lane) * 16 + 8 + (int)e] = hi_s[e];\n"
                  "            }" });
    e.push_back({ "            const int li = PN ? (((int)i * 4) * 32 + (int)lane) : ((int)lane * 16 + (int)i);",
                  "            const int li = pbase + (PN ? (((int)i * 4) * 32 + (int)lane) : ((int)lane * 16 + (int)i));" });
    e.push_back({ "        threadgroup_barrier(mem_flags::mem_threadgroup);\n    }\n    const device float* sinkp = sink;",
                  "    }\n    const device float* sinkp = sink;" });
    return e;
}
static Edits edits_persistent() {
    Edits e;
    e.push_back({ R"MSL(    m[0] = m[1] = -3.4028234663852886e38f;
    l[0] = l[1] = 0.0f;
    const int nk = a->nk, win = a->win;)MSL", R"MSL(    m[0] = m[1] = -3.4028234663852886e38f;
    l[0] = l[1] = 0.0f;
    /* Slice 165: persistent cooperative tensors for the wide K=32 kernel. The QK left operand is
     * the block-constant Q slice; the QK destination accumulates the four K=32 MMAs and the four
     * PV destinations are the running accumulators across blocks, so a block stages only the
     * changing operands (keys, probabilities) instead of copying the destination tensors in and
     * out of register fragments every MMA (bit-exact: same ops on the same values, same order). */
    static_assert(!(K32 && P2), "K32 path folds only the single-pass PV (P2=false)");
    constexpr auto desc_qk = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;
    auto q_l0 = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto q_l1 = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto q_l2 = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto q_l3 = op_qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto q_r = op_qk.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto q_d = op_qk.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(q_l0)>, metal::remove_addrspace_t<decltype(q_r)>, float>();
    auto p_l = op_pv.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto p_r = op_pv.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto p_a0 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p_l)>, metal::remove_addrspace_t<decltype(p_r)>, float>();
    auto p_a1 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p_l)>, metal::remove_addrspace_t<decltype(p_r)>, float>();
    auto p_a2 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p_l)>, metal::remove_addrspace_t<decltype(p_r)>, float>();
    auto p_a3 = op_pv.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p_l)>, metal::remove_addrspace_t<decltype(p_r)>, float>();
    if constexpr (K32) {
        DSNX_UNROLL for (short e = 0; e < 8; ++e) {
            q_l0[e] = qf[0][e]; q_l0[8 + e] = qf[1][e];
            q_l1[e] = qf[2][e]; q_l1[8 + e] = qf[3][e];
            q_l2[e] = qf[4][e]; q_l2[8 + e] = qf[5][e];
            q_l3[e] = qf[6][e]; q_l3[8 + e] = qf[7][e];
        }
        DSNX_UNROLL for (short e = 0; e < 16; ++e) {
            p_a0[e] = 0.0f; p_a1[e] = 0.0f; p_a2[e] = 0.0f; p_a3[e] = 0.0f;
        }
    }
    const int nk = a->nk, win = a->win;)MSL" });
    e.push_back({ R"MSL(        if constexpr (K32) {
            DSNX_UNROLL for (short q = 0; q < 4; ++q) {
                const short t0 = 2 * q;
                mma_16x32_32<false, true>(lo_s, hi_s, qf[t0], qf[t0 + 1],
                    frag<bfloat>(tkey[t0][0], tkey[t0][1]), frag<bfloat>(tkey[t0][2], tkey[t0][3]),
                    frag<bfloat>(tkey[t0 + 1][0], tkey[t0 + 1][1]),
                    frag<bfloat>(tkey[t0 + 1][2], tkey[t0 + 1][3]));
            }
        })MSL", R"MSL(        if constexpr (K32) {
            DSNX_UNROLL for (short e = 0; e < 16; ++e) q_d[e] = 0.0f;
#define DSNX_QK32(QL, T0) do { \
                const frag<bfloat> b00 = frag<bfloat>(tkey[T0][0], tkey[T0][1]); \
                const frag<bfloat> b01 = frag<bfloat>(tkey[T0][2], tkey[T0][3]); \
                const frag<bfloat> b10 = frag<bfloat>(tkey[T0 + 1][0], tkey[T0 + 1][1]); \
                const frag<bfloat> b11 = frag<bfloat>(tkey[T0 + 1][2], tkey[T0 + 1][3]); \
                DSNX_UNROLL for (short e = 0; e < 8; ++e) { \
                    q_r[e] = b00[e]; q_r[8 + e] = b01[e]; \
                    q_r[16 + e] = b10[e]; q_r[24 + e] = b11[e]; \
                } \
                op_qk.run(QL, q_r, q_d); \
            } while (0)
            DSNX_QK32(q_l0, 0);
            DSNX_QK32(q_l1, 2);
            DSNX_QK32(q_l2, 4);
            DSNX_QK32(q_l3, 6);
#undef DSNX_QK32
            DSNX_UNROLL for (short e = 0; e < 8; ++e) { lo_s[e] = q_d[e]; hi_s[e] = q_d[8 + e]; }
        })MSL" });
    e.push_back({ R"MSL(        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            DSNX_UNROLL for (short c = 0; c < 4; ++c) {
                DSNX_UNROLL for (short e = 0; e < 8; ++e) {
                    acc[c][0][e] *= factor[e >> 2];
                    acc[c][1][e] *= factor[e >> 2];
                }
            }
        })MSL", R"MSL(        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            if constexpr (K32) {
#define DSNX_RESCALE(AC) DSNX_UNROLL for (short e = 0; e < 8; ++e) { \
                    AC[e] *= factor[e >> 2]; AC[8 + e] *= factor[e >> 2]; }
                DSNX_RESCALE(p_a0);
                DSNX_RESCALE(p_a1);
                DSNX_RESCALE(p_a2);
                DSNX_RESCALE(p_a3);
#undef DSNX_RESCALE
            } else {
                DSNX_UNROLL for (short c = 0; c < 4; ++c) {
                    DSNX_UNROLL for (short e = 0; e < 8; ++e) {
                        acc[c][0][e] *= factor[e >> 2];
                        acc[c][1][e] *= factor[e >> 2];
                    }
                }
            }
        })MSL" });
    e.push_back({ R"MSL(        if constexpr (K32) {
            DSNX_UNROLL for (short c = 0; c < 4; ++c) {
                const frag<bfloat> v00 = frag<bfloat>(tkey[2 * c][0], tkey[2 * c][1]);
                const frag<bfloat> v01 = frag<bfloat>(tkey[2 * c + 1][0], tkey[2 * c + 1][1]);
                const frag<bfloat> v10 = frag<bfloat>(tkey[2 * c][2], tkey[2 * c][3]);
                const frag<bfloat> v11 = frag<bfloat>(tkey[2 * c + 1][2], tkey[2 * c + 1][3]);
                mma_16x32_32<false, false>(acc[c][0], acc[c][1], p1[0], p1[1], v00, v01, v10, v11);
                if (P2) mma_16x32_32<false, false>(acc[c][0], acc[c][1], p2[0], p2[1], v00, v01, v10, v11);
            }
        } else {)MSL", R"MSL(        if constexpr (K32) {
            DSNX_UNROLL for (short e = 0; e < 8; ++e) {
                p_l[e] = p1[0][e]; p_l[8 + e] = p1[1][e];
            }
#define DSNX_PV32(AC, C) do { \
                const frag<bfloat> v00 = frag<bfloat>(tkey[2 * (C)][0], tkey[2 * (C)][1]); \
                const frag<bfloat> v01 = frag<bfloat>(tkey[2 * (C) + 1][0], tkey[2 * (C) + 1][1]); \
                const frag<bfloat> v10 = frag<bfloat>(tkey[2 * (C)][2], tkey[2 * (C)][3]); \
                const frag<bfloat> v11 = frag<bfloat>(tkey[2 * (C) + 1][2], tkey[2 * (C) + 1][3]); \
                DSNX_UNROLL for (short e = 0; e < 8; ++e) { \
                    p_r[e] = v00[e]; p_r[8 + e] = v01[e]; \
                    p_r[16 + e] = v10[e]; p_r[24 + e] = v11[e]; \
                } \
                op_pv.run(p_l, p_r, AC); \
            } while (0)
            DSNX_PV32(p_a0, 0);
            DSNX_PV32(p_a1, 1);
            DSNX_PV32(p_a2, 2);
            DSNX_PV32(p_a3, 3);
#undef DSNX_PV32
        } else {)MSL" });
    e.push_back({ R"MSL(    device bfloat* obase = outb + (ulong)lm * a->outr + (long)h0 * 512ul + d0;
    DSNX_UNROLL for (short c = 0; c < 4; ++c) {
        DSNX_UNROLL for (short j = 0; j < 2; ++j) {
            frag<float> o = acc[c][j];
            DSNX_UNROLL for (short e = 0; e < 8; ++e) o[e] *= scale_out[e >> 2];
            frag_put_out(o, obase, 512, 32 * c + 16 * j, home);
        }
    }
})MSL", R"MSL(    device bfloat* obase = outb + (ulong)lm * a->outr + (long)h0 * 512ul + d0;
    if constexpr (K32) {
#define DSNX_OUT(AC, C) do { \
            frag<float> o0, o1; \
            DSNX_UNROLL for (short e = 0; e < 8; ++e) { \
                o0[e] = AC[e] * scale_out[e >> 2]; \
                o1[e] = AC[8 + e] * scale_out[e >> 2]; \
            } \
            frag_put_out(o0, obase, 512, 32 * (C), home); \
            frag_put_out(o1, obase, 512, 32 * (C) + 16, home); \
        } while (0)
        DSNX_OUT(p_a0, 0);
        DSNX_OUT(p_a1, 1);
        DSNX_OUT(p_a2, 2);
        DSNX_OUT(p_a3, 3);
#undef DSNX_OUT
    } else {
    DSNX_UNROLL for (short c = 0; c < 4; ++c) {
        DSNX_UNROLL for (short j = 0; j < 2; ++j) {
            frag<float> o = acc[c][j];
            DSNX_UNROLL for (short e = 0; e < 8; ++e) o[e] *= scale_out[e >> 2];
            frag_put_out(o, obase, 512, 32 * c + 16 * j, home);
        }
    }
    }
})MSL" });
    return e;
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
        const long H = 64, D = 512, WIN = 128, TOPK = 512, NK = WIN + TOPK, BS = 16, S = 1;
        NSString* sg0 = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:mpath]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!sg0) { printf("read %s: %s\n", mpath, err.localizedDescription.UTF8String); return 1; }
        std::string base = [sg0 UTF8String];
        std::vector<std::string> names = { "full", "nobar", "nopart", "fast", "precomp", "pp", "persistent" };
        std::vector<std::string> srcs;
        srcs.push_back(base);
        srcs.push_back(apply(base, edits_nobar(), "nobar"));
        srcs.push_back(apply(base, edits_nopart(), "nopart"));
        srcs.push_back(apply(base, edits_fast(), "fast"));
        srcs.push_back(apply(base, edits_precomp(), "precomp"));
        srcs.push_back(apply(base, edits_pp(), "pp"));
        srcs.push_back(apply(base, edits_persistent(), "persistent"));
        const int NA = (int)names.size();
        std::vector<id<MTLComputePipelineState>> pipes(NA, nil);
        id<MTLComputePipelineState> pwiden = nil;
        for (int i = 0; i < NA; ++i) {
            NSString* sg = [NSString stringWithUTF8String:srcs[i].c_str()];
            MTLCompileOptions* opt = [MTLCompileOptions new];
            opt.languageVersion = (MTLLanguageVersion)(4 << 16);
            id<MTLLibrary> lib = [dev newLibraryWithSource:sg options:opt error:&err];
            if (!lib) { printf("lib %s err %s\n", names[i].c_str(), err.localizedDescription.UTF8String); return 1; }
            pipes[i] = [dev newComputePipelineStateWithFunction:
                [lib newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8_ws"] error:&err];
            if (!pipes[i]) { printf("pipe %s err %s\n", names[i].c_str(), err.localizedDescription.UTF8String); return 1; }
            if (i == 0) {
                pwiden = [dev newComputePipelineStateWithFunction:
                    [lib newFunctionWithName:@"ds_attn_widen_lf8"] error:&err];
                if (!pwiden) { printf("pipe widen err %s\n", err.localizedDescription.UTF8String); return 1; }
            }
        }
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
            const unsigned long long sel_h = hash_bytes([selb contents], (size_t)M * TOPK * 4);
            const unsigned long long pos_h = hash_bytes([posb contents], (size_t)M * 4);
            const unsigned long long cu_h = hash_bytes([cub contents], (size_t)(S + 1) * 4);
            const unsigned long long sink_h = hash_bytes([sinkb contents], (size_t)H * 4);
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
            NSArray<id<MTLBuffer>>* bs = @[qb, wc, wbt, wus, cc, cbt, selb, posb, cub, sinkb, mk((size_t)M * H * D * 2), kw];
            id<MTLBuffer> ob_ref = bs[10];
            printf("M=%ld ratio=%ld (%.1f GFLOP/call):\n", M, ratio, flops / 1e9);
            for (int i = 0; i < NA; ++i) {
                double best = 1e9;
                for (int r = 0; r < 4; ++r) {
                    double t = bench(pwiden, pipes[i], bs, 12, &a, sizeof a, (int)C, (int)(H / 16),
                                     (int)M, 128, 3, true);
                    if (t < best) best = t;
                }
                const unsigned short* o1 = (const unsigned short*)[ob_ref contents];
                size_t n = (size_t)M * H * D, bd = 0;
                if (i > 0) {
                    /* re-load the full-arm output into ob_ref: the timing loop just overwrote it */
                    bench(pwiden, pipes[0], bs, 12, &a, sizeof a, (int)C, (int)(H / 16),
                          (int)M, 128, 1, true);
                    o1 = (const unsigned short*)[ob_ref contents];
                    id<MTLBuffer> obv = mk((size_t)M * H * D * 2);
                    NSMutableArray<id<MTLBuffer>>* bsv = [NSMutableArray arrayWithArray:bs];
                    bsv[10] = obv;
                    bench(pwiden, pipes[i], bsv, 12, &a, sizeof a, (int)C, (int)(H / 16),
                          (int)M, 128, 1, true);
                    const unsigned short* o2 = (const unsigned short*)[obv contents];
                    for (size_t k = 0; k < n; ++k) if (o1[k] != o2[k]) bd++;
                }
                printf("  %-10s %6.2f ms (%5.1f TFLOPS) | bitdiff %zu/%zu\n",
                       names[i].c_str(), best, flops / (best * 1e-3) / 1e12, bd, n);
            }
            {
                const unsigned char* kwp = (const unsigned char*)[kw contents];
                const unsigned short* kw16 = (const unsigned short*)[kw contents];
                const unsigned char* ccp = (const unsigned char*)[cc contents];
                size_t nkw = (size_t)C * 512 * 2, nz = 0, exp_nz = 0, bad = 0;
                for (size_t i = 0; i < nkw; ++i) if (kwp[i]) nz++;
                /* every kw element must match the widen kernel's CPU model */
                for (long c = 0; c < C; ++c) {
                    const int col = (int)(((long)c * a.ratio) / a.cbs);
                    const long blk = (col >= 0 && col < a.ncbt) ? (long)cbtp[(long)col * a.cbtc] : -1;
                    const long koff = (long)(blk * a.cbs + ((long)c * a.ratio) % a.cbs) * (long)a.cslot;
                    const int d0m = (blk >= 0 && blk < a.ncblk) ? 0 : 1;
                    for (int dim = 0; dim < 512; ++dim) {
                        unsigned short exp = 0;
                        if (!d0m) {
                            const float ksc = e4a_cpu(ccp[koff + 512 + (dim >> 4)]);
                            exp = f2bf(e4a_cpu(ccp[koff + dim]) * ksc);
                        }
                        if (exp & 0xffu) exp_nz++;
                        if (exp >> 8) exp_nz++;
                        if (kw16[(size_t)c * 512 + dim] != exp) bad++;
                    }
                }
                /* whole-array hashes of the host inputs that must survive the timing/compare loops */
                const unsigned long long h_sel = hash_bytes([selb contents], (size_t)M * TOPK * 4);
                const unsigned long long h_pos = hash_bytes([posb contents], (size_t)M * 4);
                const unsigned long long h_cu = hash_bytes([cub contents], (size_t)(S + 1) * 4);
                const unsigned long long h_sink = hash_bytes([sinkb contents], (size_t)H * 4);
                const int ok = h_sel == sel_h && h_pos == pos_h && h_cu == cu_h && h_sink == sink_h;
                printf("CHECK M=%ld ratio=%ld kw_nz=%zu (cpu_model=%zu) kw_bad_cpu=%zu cu=%d,%d sink0=%.4f "
                       "pos[M-1]=%d sel0=%d inputs_hash_sel=%llx/%llx pos=%llx/%llx cu=%llx/%llx sink=%llx/%llx ok=%d\n",
                       M, ratio, nz, exp_nz, bad, cup[0], cup[1], sinkp[0], posp[M - 1], selp[0],
                       h_sel, sel_h, h_pos, pos_h, h_cu, cu_h, h_sink, sink_h, ok);
            }
        }
    }
    return 0;
}
