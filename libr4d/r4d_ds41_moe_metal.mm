/* r4d_ds41_moe_metal.mm -- Metal launch path of the MoE scatter/gather, canonical MXFP4 expert
 * GEMM and fp8 activation quantiser (slice 75).  The MSL is r4d_ds41_moe.metal, embedded by
 * CMake; every row validates as its HIP row does and launches one kernel (scatter is a one-
 * threadgpu workgroup with threadgroup counters; coarse scalar paths are shortcut comments). */
#include "r4d_plugin.h"
#include "rad_kv_fp8.h"
#include "rad_metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "r4d_ds41_moe_metal_src.inc"

#include <climits>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

struct DsScatA { int64_t T; int32_t ne, base, has_inv, nprot, ep[8]; };
struct DsScat2A { int64_t T; int32_t ne, base, has_inv, nprot, ep[8]; int32_t B, C; };
struct DsGathA { int64_t M, n, top_k, ye_ld, ew_ld, y_ld, sh_ld, sg_ld;
                 int32_t f32ew, has_sh, sig; };
struct DsMxMoeA {
    int64_t T, N, K, ag, ar, asr, yr, arows;
    int64_t wstep[2], wrow[2], sstep[2], srow[2];
    int32_t ne, top, parts, sorted_a, nn0, nn1, kk0, kk1;
    int32_t has_map, map_pad;
};
struct DsQActA { int64_t M, K, xld, qld, sld; int32_t grp, ue8m0, nkb; };
struct DsHadA { int64_t M, xp, qp, sp; int32_t ngrp, grp, n128, pad; };
struct DsTopkA { int64_t ld; int32_t M, N, R, off, has_pairs; };

enum { P_SCAT, P_GCLR, P_GSCAT, P_GATH, P_MX, P_MX_TG, P_QACT, P_TOPK,
       P_SCAT_CNT, P_SCAT_PRE, P_SCAT_PLACE, P_HADQ, P_TOPK_BF, P_MXMAP, P_COUNT };
static const char* const kPipeNames[P_COUNT] = {
    "ds_moe_scatter", "ds_gather_inv_clear", "ds_gather_inv_scatter", "ds_moe_gather",
    "ds_moe_gemm_mxfp4", "ds_moe_gemm_mxfp4_v", "ds_quant_act_fp8", "ds_rowtopk_f32",
    "ds_moe_scatter_count", "ds_moe_scatter_prefix", "ds_moe_scatter_place",
    "ds_had_quant_act_i8g", "ds_rowtopk_bf16", "ds_moe_mxfp4_map",
};

static id<MTLLibrary> g_lib = nil;
static id<MTLComputePipelineState> g_pipes[P_COUNT];
static bool g_inited = false;
static bool g_ok = false;

static void mlog_err(NSError* e) {
    if (!e) return;
    std::fprintf(stderr, "[libr4d metal moe] %s\n", e.localizedDescription.UTF8String);
}

static void metal_init() {
    if (g_inited) return;
    g_inited = true;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)rad_metal_device();
        if (!dev) { std::fprintf(stderr, "[libr4d metal moe] no Metal device\n"); return; }
        NSString* src = [NSString stringWithUTF8String:kMoeMslSource];
        NSError* err = nil;
        g_lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!g_lib) { mlog_err(err); return; }
        bool ok = true;
        for (int i = 0; i < P_COUNT; ++i) {
            id<MTLFunction> fn = [g_lib newFunctionWithName:
                [NSString stringWithUTF8String:kPipeNames[i]]];
            if (!fn) { std::fprintf(stderr, "[libr4d metal moe] missing %s\n", kPipeNames[i]);
                ok = false; continue; }
            NSError* e2 = nil;
            g_pipes[i] = [dev newComputePipelineStateWithFunction:fn error:&e2];
            if (!g_pipes[i]) { mlog_err(e2); ok = false; }
        }
        g_ok = ok;
    }
}

static int mrun(int which, const char* who, RadStream s, void** bufs, const int64_t* offs, int nb,
                const void* args, size_t args_sz, uint32_t gx, uint32_t gy, uint32_t tg,
                int groups = 0) {
    if (!g_ok) metal_init();
    if (!g_ok) return RAD_E_DEVICE;
    const int rc = rad_metal_dispatch(s, (__bridge void*)g_pipes[which], bufs, offs, nb, args,
                                      args_sz, gx, gy, tg, groups);
    if (rc < 0) std::fprintf(stderr, "[libr4d metal moe] %s: launch %s\n", who, rad_strerror(rc));
    return rc;
}

static int64_t tbytes_extent_m(const RadTensor* t) {
    if (!t || !t->data || t->rank == 0) return 0;
    int64_t last = 0;
    for (uint32_t i = 0; i < t->rank; ++i) {
        const int64_t n = t->shape[i] > 0 ? t->shape[i] - 1 : 0;
        last += n * t->stride[i];
    }
    const int bits = rad_dtype_bits(t->dtype);
    if (bits <= 0) return 0;
    return ((last + 1) * (int64_t)bits + 7) / 8;
}

static int mspan(const void* p, int64_t bytes, void** buf, int64_t* off, const char* who) {
    void* b = nullptr;
    int64_t o = 0;
    if (!p || bytes <= 0 || !rad_metal_span(p, bytes, &b, &o) || !b) {
        std::fprintf(stderr, "[libr4d metal moe] %s: operand %p (%lld bytes) not in a Metal buffer\n",
                     who, p, (long long)bytes);
        return 0;
    }
    *buf = b; *off = o;
    return 1;
}

static int mslice_t(const RadTensor* t, void** buf, int64_t* off, const char* who) {
    if (!t || !t->data) {
        std::fprintf(stderr, "[libr4d metal moe] %s: missing operand\n", who);
        return 0;
    }
    return mspan(t->data, tbytes_extent_m(t), buf, off, who);
}

static int64_t lin_step_elem(const RadTensor* t) {
    if (!t || !t->data || t->rank == 0) return -1;
    if (rad_tensor_is_contiguous(t)) return 1;
    int nd = 0, d = 0;
    for (uint32_t i = 0; i < t->rank; ++i)
        if (t->shape[i] != 1) { ++nd; d = (int)i; }
    return nd == 1 ? t->stride[d] : -1;
}

/* Protect: `protect` is a comma list of local expert indices (strictly ascending, in range). */
static int protect_of(const RadArgs* a, int64_t n_local, DsScatA* out) {
    out->nprot = 0;
    const char* s = r4d_gets(a, "protect");
    if (!s) return RAD_OK;
    long long prev = -1;
    while (*s) {
        char* end = nullptr;
        const long long v = std::strtoll(s, &end, 10);
        if (end == s || v <= prev || v >= n_local || out->nprot >= 8) return RAD_E_SHAPE;
        out->ep[out->nprot++] = (int32_t)v;
        prev = v;
        s = end;
        if (*s == ',') ++s;
        else if (*s) return RAD_E_SHAPE;
    }
    return RAD_OK;
}

static int sort_place_of(int e, int ne, int nprot, const int32_t* ep) {
    int below = 0;
    for (int j = 0; j < nprot; ++j) {
        if (ep[j] == e) return ne - nprot + j;
        below += ep[j] < e;
    }
    return e - below;
}

int moe_scatter_m(const RadArgs* a, RadStream s, bool want_inv) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *ids = r4d_opt(a, 0), *sorted = r4d_opt(a, 1), *off = r4d_opt(a, 2),
                    *cnt = r4d_opt(a, 3);
    if (!ids || !sorted || !off || !cnt || !ids->data || !sorted->data || !off->data || !cnt->data)
        return RAD_E_INVAL;
    const int64_t ne = r4d_geti_or(a, "n_expert", 0), top = r4d_geti_or(a, "top_k", 1);
    if (ne <= 0 || ne > 512 || top <= 0) return RAD_E_SHAPE;
    const int64_t T = rad_tensor_numel(ids);
    if (T <= 0 || ids->dtype != RAD_I32 || sorted->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32) return RAD_E_DTYPE;
    if (!rad_tensor_is_contiguous(ids) || !rad_tensor_is_contiguous(sorted) ||
        !rad_tensor_is_contiguous(off) || !rad_tensor_is_contiguous(cnt)) return RAD_E_STRIDE;
    if (rad_tensor_numel(sorted) < T || rad_tensor_numel(off) < ne + 1 ||
        rad_tensor_numel(cnt) < ne) return RAD_E_SHAPE;
    const int64_t base = r4d_geti_or(a, "expert_base", 0);
    if (base < 0) return RAD_E_SHAPE;
    DsScatA args{};
    args.T = T; args.ne = (int32_t)ne; args.base = (int32_t)base; args.has_inv = 0;
    const int prc = protect_of(a, ne, &args);
    if (prc != RAD_OK) return prc;
    void* bufs[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[6] = {0, 0, 0, 0, 0, 0};
    if (!mslice_t(ids, &bufs[0], &offs[0], "moe_scatter ids") ||
        !mslice_t(sorted, &bufs[1], &offs[1], "moe_scatter sorted") ||
        !mslice_t(off, &bufs[2], &offs[2], "moe_scatter off") ||
        !mslice_t(cnt, &bufs[3], &offs[3], "moe_scatter cnt")) return RAD_E_STRIDE;
    bufs[4] = bufs[0]; offs[4] = offs[0];
    if (want_inv) {
        const RadTensor* inv = r4d_opt(a, 4);
        if (!inv || !inv->data) return RAD_E_INVAL;
        if (inv->dtype != RAD_I32 || !rad_tensor_is_contiguous(inv) || rad_tensor_numel(inv) < T)
            return RAD_E_SHAPE;
        if (!mslice_t(inv, &bufs[4], &offs[4], "moe_scatter inv")) return RAD_E_STRIDE;
        args.has_inv = 1;
    }
    /* T <= 1024 slots (every decode and verify step): the one-threadgroup serial sort is one
     * launch and bit-identical to the block sort below, whose three launches (count, prefix,
     * place) only pay off at prefill T. */
    const int64_t C = 512, B = (T + C - 1) / C, need = B * ne * 2 * (int64_t)sizeof(int32_t);
    void* sb = nullptr;
    int64_t so = 0;
    if (T > 1024 && a->scratch && a->scratch_bytes >= need &&
        mspan(a->scratch, need, &sb, &so, "moe_scatter scratch")) {
        bufs[5] = sb; offs[5] = so;
        DsScat2A a2{};
        a2.T = T; a2.ne = args.ne; a2.base = args.base; a2.has_inv = args.has_inv;
        a2.nprot = args.nprot;
        for (int i = 0; i < args.nprot; ++i) a2.ep[i] = args.ep[i];
        a2.B = (int32_t)B; a2.C = (int32_t)C;
        uint32_t tpt = (uint32_t)(((ne + 31) / 32) * 32);
        if (tpt > 512) tpt = 512;
        int rc = mrun(P_SCAT_CNT, "moe_scatter count", s, bufs, offs, 6, &a2, sizeof a2,
                      (uint32_t)B, 1, tpt, 1);
        if (rc != RAD_OK) return rc;
        rc = mrun(P_SCAT_PRE, "moe_scatter prefix", s, bufs, offs, 6, &a2, sizeof a2, 1, 1, tpt, 1);
        if (rc != RAD_OK) return rc;
        return mrun(P_SCAT_PLACE, "moe_scatter place", s, bufs, offs, 6, &a2, sizeof a2,
                    (uint32_t)B, 1, tpt, 1);
    }
    return mrun(P_SCAT, "moe_scatter", s, bufs, offs, 5, &args, sizeof args, 1, 1, 1);
}

int moe_gather_m(const RadArgs* a, RadStream s, bool given) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *ye = r4d_opt(a, 0), *ew = r4d_opt(a, 1), *sl = r4d_opt(a, 2),
                    *sh = r4d_opt(a, 3), *sg = r4d_opt(a, 4), *Y = r4d_opt(a, 5);
    if (!ye || !ew || !sl || !Y || !ye->data || !ew->data || !sl->data || !Y->data) return RAD_E_INVAL;
    const int64_t n = r4d_geti_or(a, "n", 0), top = r4d_geti_or(a, "top_k", 0);
    if (n <= 0 || top <= 0) return RAD_E_SHAPE;
    if (ye->dtype != RAD_BF16 || (ew->dtype != RAD_BF16 && ew->dtype != RAD_F32) ||
        Y->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (sl->dtype != RAD_I32 || !rad_tensor_is_contiguous(sl)) return RAD_E_STRIDE;
    if ((sh && sh->data) != (sg && sg->data)) return RAD_E_INVAL;
    const bool has_sh = sh && sh->data;
    if (has_sh && (sh->dtype != RAD_BF16 || sg->dtype != RAD_BF16)) return RAD_E_DTYPE;
    int64_t M = 0, Te = 0, Mw = 0, shrows = 0, sgrows = 0;
    const int64_t y_ld = r4d_rows_pitch(Y, n, &M);
    const int64_t ye_ld = r4d_rows_pitch(ye, n, &Te);
    const int64_t ew_ld = r4d_rows_pitch(ew, top, &Mw);
    if (y_ld < 0 || ye_ld < 0 || ew_ld < 0 || M <= 0 || Mw < M) return RAD_E_STRIDE;
    const int64_t T = M * top;
    if (Te < T || rad_tensor_numel(sl) < T) return RAD_E_SHAPE;
    int64_t sh_ld = 0, sg_ld = 0;
    int sig = 0;
    if (has_sh) {
        sh_ld = r4d_rows_pitch(sh, n, &shrows);
        sg_ld = r4d_rows_pitch(sg, 1, &sgrows);
        if (sh_ld < 0 || sg_ld < 0 || shrows < M || sgrows < M) return RAD_E_STRIDE;
        const char* act = r4d_gets(a, "act");
        if (act && !std::strcmp(act, "sigmoid")) sig = 1;
        else if (act && std::strcmp(act, "none")) return RAD_E_UNSUPPORTED;
    }
    DsGathA args{};
    args.M = M; args.n = n; args.top_k = top; args.ye_ld = ye_ld; args.ew_ld = ew_ld;
    args.y_ld = y_ld; args.sh_ld = sh_ld; args.sg_ld = sg_ld;
    args.f32ew = ew->dtype == RAD_F32 ? 1 : 0; args.has_sh = has_sh ? 1 : 0; args.sig = sig;
    void* bufs[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[6] = {0, 0, 0, 0, 0, 0};
    if (!mslice_t(ye, &bufs[0], &offs[0], "moe_gather ye") ||
        !mslice_t(ew, &bufs[1], &offs[1], "moe_gather ew") ||
        !mslice_t(Y, &bufs[5], &offs[5], "moe_gather Y")) return RAD_E_STRIDE;
    bufs[3] = bufs[0]; offs[3] = offs[0];
    bufs[4] = bufs[0]; offs[4] = offs[0];
    if (has_sh) {
        if (!mslice_t(sh, &bufs[3], &offs[3], "moe_gather sh") ||
            !mslice_t(sg, &bufs[4], &offs[4], "moe_gather sg")) return RAD_E_STRIDE;
    }
    const int64_t total = M * n;
    if (total < 1 || total > UINT32_MAX) return RAD_E_SHAPE;
    if (given) {
        if (!mslice_t(sl, &bufs[2], &offs[2], "moe_gather inv")) return RAD_E_STRIDE;
        return mrun(P_GATH, "moe_gather_inv", s, bufs, offs, 6, &args, sizeof args,
                    (uint32_t)total, 1, 64);
    }
    const int64_t need = T * (int64_t)sizeof(int32_t);
    if (!a->scratch || a->scratch_bytes < need) {
        std::fprintf(stderr, "[libr4d metal moe] moe_gather: scratch %lld < %lld\n",
                     (long long)a->scratch_bytes, (long long)need);
        return RAD_E_SCRATCH;
    }
    void* ib = nullptr;
    int64_t io = 0;
    if (!mspan(a->scratch, need, &ib, &io, "moe_gather scratch")) return RAD_E_STRIDE;
    void* clb[1] = {ib};
    int64_t clo[1] = {io};
    int rc = mrun(P_GCLR, "moe_gather clear", s, clb, clo, 1, &args, sizeof args,
                  (uint32_t)T, 1, 256);
    if (rc != RAD_OK) return rc;
    void* scb[2] = {nullptr, ib};
    int64_t sco[2] = {0, io};
    if (!mslice_t(sl, &scb[0], &sco[0], "moe_gather sorted")) return RAD_E_STRIDE;
    rc = mrun(P_GSCAT, "moe_gather scatter", s, scb, sco, 2, &args, sizeof args,
              (uint32_t)T, 1, 256);
    if (rc != RAD_OK) return rc;
    bufs[2] = ib; offs[2] = io;
    return mrun(P_GATH, "moe_gather", s, bufs, offs, 6, &args, sizeof args,
                (uint32_t)total, 1, 64);
}

}  // namespace

/* ---- row callbacks and extern entry points ---- */
extern "C" int r4d_rad_moe_scatter(const RadArgs* a, RadStream s) {
    return moe_scatter_m(a, s, false);
}
extern "C" int r4d_rad_moe_scatter_inv(const RadArgs* a, RadStream s) {
    return moe_scatter_m(a, s, true);
}
extern "C" int64_t r4d_rad_moe_scatter_scratch(const RadArgs* a) {
    const int64_t M = r4d_geti_or(a, "M", 0), top = r4d_geti_or(a, "top_k", 0),
                  ne = r4d_geti_or(a, "n_expert", 0);
    if (M <= 0 || top <= 0 || ne <= 0) return 0;
    const int64_t T = M * top, C = 512, B = (T + C - 1) / C;
    return B * ne * 2 * (int64_t)sizeof(int32_t);
}
extern "C" int r4d_rad_moe_gather(const RadArgs* a, RadStream s) {
    return moe_gather_m(a, s, false);
}
extern "C" int r4d_rad_moe_gather_inv(const RadArgs* a, RadStream s) {
    return moe_gather_m(a, s, true);
}
/* Sized from the frozen geometry's params, which is all the builder hands a scratch hook: a
 * RadArgs with params and no tensors. */
extern "C" int64_t r4d_rad_moe_gather_scratch(const RadArgs* a) {
    const int64_t M = r4d_geti_or(a, "M", 0), top = r4d_geti_or(a, "top_k", 0);
    if (M <= 0 || top <= 0) return 0;
    return M * top * (int64_t)sizeof(int32_t);
}
extern "C" int64_t r4d_rad_moe_mxfp4_scratch(const RadArgs* a) {
    const int64_t M = r4d_geti_or(a, "M", 0), top = r4d_geti_or(a, "top_k", 0);
    if (M <= 0 || top <= 0) return 0;
    return M * top * 8;
}

/* ---- moe_gemm_mxfp4a8 ---- */
namespace {

static int table_of(const RadTensor* t, uint32_t dtype, int bits, int64_t experts, int64_t nn,
                    int64_t kk, int64_t* step, int64_t* row) {
    if (!t || !t->data || t->rank != 3 || t->dtype != dtype || t->shape[0] < experts ||
        t->shape[1] != nn || t->shape[2] != kk || t->stride[2] != 1 || t->stride[1] < kk ||
        ((int64_t)t->stride[1] * bits) % 8) return RAD_E_SHAPE;
    /* stride 0 on the expert axis is a weight table (an array of per-expert pointers): the
     * shader reads the entry's pointer, so there is no base-plus-step stride. */
    if (t->stride[0] != 0 && (t->stride[0] < nn * t->stride[1] ||
                              ((int64_t)t->stride[0] * bits) % 8)) return RAD_E_STRIDE;
    *step = (int64_t)t->stride[0] * bits / 8;
    *row = (int64_t)t->stride[1] * bits / 8;
    return RAD_OK;
}

}  // namespace

extern "C" int r4d_rad_moe_mxfp4(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const RadTensor *aq = r4d_opt(a, 0), *as = r4d_opt(a, 1), *sorted = r4d_opt(a, 4),
                    *off = r4d_opt(a, 5), *y = r4d_opt(a, 8);
    if (!aq || !as || !sorted || !off || !y || !aq->data || !as->data || !sorted->data ||
        !off->data || !y->data) return RAD_E_INVAL;
    const int64_t n0 = r4d_geti_or(a, "N", 0), k0 = r4d_geti_or(a, "K", 0);
    const int64_t nn[2] = {n0, r4d_geti_or(a, "N_odd", n0)};
    const int64_t kk[2] = {k0, r4d_geti_or(a, "K_odd", k0)};
    const int64_t ne = r4d_geti_or(a, "n_expert", 0), top = r4d_geti_or(a, "top_k", 0),
                  parts = r4d_geti_or(a, "parts", 1);
    if (ne < 2 || ne > 512 || top < 1 || top > ne || parts < 1 || parts > INT_MAX ||
        r4d_geti_or(a, "group", 0) != 128) return RAD_E_SHAPE;
    const int64_t ag = r4d_geti_or(a, "a_group", 128);
    if (ag != 128 && ag != 32) return RAD_E_SHAPE;
    const RadTensor* w[2] = {r4d_opt(a, 2), r4d_opt(a, 6)};
    const RadTensor* sc[2] = {r4d_opt(a, 3), r4d_opt(a, 7)};
    DsMxMoeA args{};
    for (int q = 0; q < 2; ++q) {
        if (nn[q] < 1 || nn[q] > INT_MAX - 16 || kk[q] < 128 || kk[q] > INT_MAX || kk[q] % 128 ||
            nn[q] % parts) return RAD_E_SHAPE;
        const int64_t neq = (ne + 1 - q) / 2; /* (ne+1)/2 for q=0, ne/2 for q=1 */
        int rc = table_of(w[q], RAD_FP4E2M1, 4, neq, nn[q], kk[q], &args.wstep[q], &args.wrow[q]);
        if (rc != RAD_OK) return rc;
        const uint32_t sdt = sc[q] ? sc[q]->dtype : 0;
        if (sdt != RAD_U8 && sdt != RAD_E8M0) return RAD_E_DTYPE;
        rc = table_of(sc[q], sdt, 8, neq, nn[q], kk[q] / 32, &args.sstep[q], &args.srow[q]);
        if (rc != RAD_OK) return rc;
    }
    const int64_t N = nn[0] > nn[1] ? nn[0] : nn[1], K = kk[0] > kk[1] ? kk[0] : kk[1];
    if (aq->dtype != RAD_F8E4M3 || as->dtype != RAD_F32 || y->dtype != RAD_BF16 ||
        sorted->dtype != RAD_I32 || off->dtype != RAD_I32) return RAD_E_DTYPE;
    if (aq->rank != 2 || aq->shape[0] > INT_MAX || aq->shape[1] != K || aq->stride[1] != 1 ||
        aq->stride[0] < K || as->rank != 2 || as->shape[0] != aq->shape[0] ||
        as->shape[1] != K / ag || as->stride[1] != 1 || as->stride[0] < K / ag ||
        y->rank != 2 || y->shape[0] < 1 || y->shape[0] > INT_MAX || y->shape[1] != N ||
        y->stride[1] != 1 || y->stride[0] < N || sorted->rank != 1 || sorted->stride[0] != 1 ||
        sorted->shape[0] < y->shape[0] || off->rank != 1 || off->stride[0] != 1 ||
        off->shape[0] < ne + 1) return RAD_E_SHAPE;
    const char* ord = r4d_gets(a, "a_order");
    if (!ord || (std::strcmp(ord, "token") && std::strcmp(ord, "sorted"))) return RAD_E_INVAL;
    const int64_t T = y->shape[0], Arows = aq->shape[0];
    if (T % top || Arows < (std::strcmp(ord, "sorted") == 0 ? T : T / top)) return RAD_E_SHAPE;
    args.T = T; args.N = N; args.K = K; args.ag = ag; args.ar = aq->stride[0];
    args.asr = as->stride[0]; args.yr = y->stride[0]; args.arows = Arows;
    args.ne = (int32_t)ne; args.top = (int32_t)top; args.parts = (int32_t)parts;
    args.sorted_a = !std::strcmp(ord, "sorted");
    args.nn0 = (int32_t)nn[0]; args.nn1 = (int32_t)nn[1];
    args.kk0 = (int32_t)kk[0]; args.kk1 = (int32_t)kk[1];
    void* bufs[9] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    /* A weight-table operand is an array of neq pointers (8 bytes each); a dense table spans
     * tbytes_extent_m. The shader tells them apart by the zero step. */
    auto slice_table = [&](const RadTensor* t, int64_t step, int64_t neq, void** b, int64_t* o,
                           const char* who) -> bool {
        if (!t || !t->data) {
            std::fprintf(stderr, "[libr4d metal moe] %s: missing operand\n", who);
            return false;
        }
        const int64_t bytes = step == 0 ? neq * (int64_t)sizeof(void*) : tbytes_extent_m(t);
        return mspan(t->data, bytes, b, o, who) != 0;
    };
    if (!mslice_t(aq, &bufs[0], &offs[0], "moe_mxfp4 a") ||
        !mslice_t(as, &bufs[1], &offs[1], "moe_mxfp4 as") ||
        !slice_table(w[0], args.wstep[0], (ne + 1) / 2, &bufs[2], &offs[2], "moe_mxfp4 w0") ||
        !slice_table(sc[0], args.sstep[0], (ne + 1) / 2, &bufs[3], &offs[3], "moe_mxfp4 s0") ||
        !slice_table(w[1], args.wstep[1], ne / 2, &bufs[4], &offs[4], "moe_mxfp4 w1") ||
        !slice_table(sc[1], args.sstep[1], ne / 2, &bufs[5], &offs[5], "moe_mxfp4 s1") ||
        !mslice_t(sorted, &bufs[6], &offs[6], "moe_mxfp4 sorted") ||
        !mslice_t(off, &bufs[7], &offs[7], "moe_mxfp4 off") ||
        !mslice_t(y, &bufs[8], &offs[8], "moe_mxfp4 y")) return RAD_E_STRIDE;
    static const bool map_off = [] {
        const char* v = std::getenv("RADIANCE_MOE_MAP");
        return v && v[0] == '0' && !v[1];
    }();
    void* mb = nullptr;
    int64_t mo = 0;
    int has_map = 0;
    if (!map_off && a->scratch && a->scratch_bytes >= T * 8 &&
        mspan(a->scratch, T * 8, &mb, &mo, "moe_mxfp4 map")) {
        void* mapb[3] = {bufs[6], bufs[7], mb};
        int64_t mapo[3] = {offs[6], offs[7], mo};
        args.has_map = 1;
        int rc = mrun(P_MXMAP, "moe_gemm_mxfp4a8 map", s, mapb, mapo, 3, &args, sizeof args,
                      (uint32_t)T, 1, 256);
        if (rc != RAD_OK) return rc;
        bufs[6] = mb; offs[6] = mo;
        has_map = 1;
    }
    (void)has_map;
    const int64_t total = T * N;
    if (total < 1 || total > UINT32_MAX) return RAD_E_SHAPE;
    static const bool moeq_off = [] {
        const char* v = std::getenv("RADIANCE_DRAFTER_MOEQ");
        return v && v[0] == '0' && !v[1];
    }();
    const bool v_form = !moeq_off && (N & 127) == 0;
    return mrun(v_form ? P_MX_TG : P_MX, "moe_gemm_mxfp4a8", s, bufs, offs, 9, &args, sizeof args,
                (uint32_t)(v_form ? total / 2 : total), 1, 64);
}

/* The layout hook: canonical mxfp4 planes stay readable in place, exactly as r4d_layout.cpp's
 * row states; this Metal-only build restates it so the row table links without the HIP
 * translation units. Named ds41_* so the shared r4d_rad_layout_moe_mxfp4 (r4d_layout.cpp, now
 * linked for w2a8) is the only definition of that symbol. */
extern "C" int r4d_ds41_moe_layout_mxfp4(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel,
                                        const RadTensor* pl, int n, RadLayout* out) {
    (void)p; (void)n_p; (void)out;
    if (operand != 2 && operand != 3 && operand != 6 && operand != 7) return RAD_E_UNSUPPORTED;
    const RadEncPlane* c = rad_enc_plane(enc, "codes");
    const RadEncPlane* sc = rad_enc_plane(enc, "scale");
    if (!c || !sc || c->dtype != RAD_FP4E2M1 || sc->dtype != RAD_E8M0 ||
        sc->block[0] != 1 || sc->block[1] != 32) return RAD_E_DTYPE;
    if (n != 1 || !pl || !sel) return RAD_E_SHAPE;
    const int want = (operand == 3 || operand == 7) ? 1 : 0;
    if (sel[0] != want) return RAD_E_SHAPE;
    return RAD_E_UNSUPPORTED;
}

/* ---- quant_act_fp8 / _g32 ---- */
extern "C" int r4d_rad_quant_act_fp8(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *q = r4d_opt(a, 1), *sc = r4d_opt(a, 2);
    if (!x || !q || !sc || !x->data || !q->data || !sc->data) return RAD_E_INVAL;
    const int64_t grp = r4d_geti_or(a, "group", 128);
    if (grp != 128 && grp != 32) return RAD_E_SHAPE;
    const bool ue = r4d_geti_or(a, "ue8m0", 0) != 0;
    if (x->rank < 2 || q->rank != 2 || sc->rank != 2) return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t M = x->shape[0];
    if (M <= 0) return RAD_E_SHAPE;
    const int64_t K = rad_tensor_numel(x) / M;
    const int64_t nkb = (K + grp - 1) / grp;
    if (q->shape[0] != M || q->shape[1] != K || sc->shape[0] != M || sc->shape[1] != nkb)
        return RAD_E_SHAPE;
    const int64_t xp = r4d_row_pitch(x), qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    if (xp < 0 || qp < 0 || sp < 0 || xp < K || qp < K || sp < nkb) return RAD_E_STRIDE;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "quant_act x") ||
        !mslice_t(q, &bufs[1], &offs[1], "quant_act q") ||
        !mslice_t(sc, &bufs[2], &offs[2], "quant_act s")) return RAD_E_STRIDE;
    DsQActA args{};
    args.M = M; args.K = K; args.xld = xp; args.qld = qp; args.sld = sp;
    args.grp = (int32_t)grp; args.ue8m0 = ue ? 1 : 0; args.nkb = (int32_t)nkb;
    const int64_t total = M * nkb;
    if (total < 1 || total > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_QACT, "quant_act_fp8", s, bufs, offs, 3, &args, sizeof args,
                (uint32_t)total, 1, 64);
}

/* ---- row_topk f32 (slice 83): exact per-row top-R, descending, ties to the lower column.
 * The reference's selection is replayed in parallel: every thread scans its strided columns for the
 * best candidate under the previous pick, then a warp tree and thread 0 (the 32 warp winners) reduce
 * with the lower-id tie rule; values are copied bitwise from the row, so any result is the
 * reference's. max under (value, -column) is a total order, so the tree is exact. */
extern "C" int r4d_rad_rowtopk_f32(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *idx = r4d_opt(a, 1), *val = r4d_opt(a, 2);
    if (!x || !idx || !val || !x->data || !idx->data || !val->data) return RAD_E_INVAL;
    if ((x->dtype != RAD_F32 && x->dtype != RAD_BF16) || idx->dtype != RAD_I32 ||
        val->dtype != RAD_F32) return RAD_E_DTYPE;
    const RadTensor* pairs = r4d_opt(a, 3);
    if (pairs && !pairs->data) pairs = nullptr;
    if (pairs && pairs->dtype != RAD_F32) return RAD_E_DTYPE;
    if (pairs && !rad_tensor_is_contiguous(pairs)) return RAD_E_STRIDE;
    const int64_t N = r4d_geti_or(a, "N", x->rank >= 1 ? x->shape[x->rank - 1] : 0);
    const int64_t R = r4d_geti_or(a, "R", 0);
    if (N < 1 || N > 0x7fffffffLL || R < 1 || R > 32) return RAD_E_SHAPE;
    int64_t M = 0;
    const int64_t ld = r4d_rows_pitch(x, N, &M);
    if (ld < 0 || M < 1 || M > 65535) return RAD_E_SHAPE;
    if (!rad_tensor_is_contiguous(idx) || !rad_tensor_is_contiguous(val)) return RAD_E_STRIDE;
    if (rad_tensor_numel(idx) < M * R || rad_tensor_numel(val) < M * R) return RAD_E_SHAPE;
    if (pairs && rad_tensor_numel(pairs) < M * R * 2) return RAD_E_SHAPE;
    void* bufs[4] = {nullptr, nullptr, nullptr, nullptr};
    int64_t offs[4] = {0, 0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "row_topk x") ||
        !mslice_t(val, &bufs[1], &offs[1], "row_topk val") ||
        !mslice_t(idx, &bufs[2], &offs[2], "row_topk idx")) return RAD_E_STRIDE;
    if (pairs) {
        if (!mslice_t(pairs, &bufs[3], &offs[3], "row_topk pairs")) return RAD_E_STRIDE;
    } else {
        bufs[3] = bufs[0]; offs[3] = offs[0];
    }
    DsTopkA args{};
    args.ld = ld; args.M = (int32_t)M; args.N = (int32_t)N; args.R = (int32_t)R;
    args.off = (int32_t)r4d_geti_or(a, "vocab_off", 0);
    args.has_pairs = pairs ? 1 : 0;
    return mrun(x->dtype == RAD_F32 ? P_TOPK : P_TOPK_BF, "row_topk", s, bufs, offs, 4, &args,
                sizeof args, (uint32_t)M * 1024u, 1, 1024);
}

/* ---- had_quant_act_i8g (slice 125): FWHT-128 + per-(row,128) int8 quant on Metal, one simdgroup
 * a 128/256-column group. Same arithmetic as the host launcher it replaces. */
extern "C" int r4d_rad_had_quant_act_i8g_metal(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *q = r4d_opt(a, 1), *sc = r4d_opt(a, 2);
    if (!x || !q || !sc || !x->data || !q->data || !sc->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_I8 || sc->dtype != RAD_F32) return RAD_E_DTYPE;
    const int64_t n = r4d_geti_or(a, "n", 0), g = r4d_geti_or(a, "group", 0);
    if (n <= 0 || (g != 128 && g != 256) || n % g) return RAD_E_SHAPE;
    const int64_t ngrp = n / g;
    int64_t M = 0, Mq = 0, Ms = 0;
    const int64_t xp = r4d_rows_pitch(x, n, &M), qp = r4d_rows_pitch(q, n, &Mq),
                  sp = r4d_rows_pitch(sc, ngrp, &Ms);
    if (xp < 0 || qp < 0 || sp < 0 || M < 1 || Mq < M || Ms < M) return RAD_E_SHAPE;
    const int64_t total = M * ngrp;
    if (total < 1 || total > (int64_t)UINT32_MAX / 32) return RAD_E_SHAPE;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "had_quant x") ||
        !mslice_t(q, &bufs[1], &offs[1], "had_quant q") ||
        !mslice_t(sc, &bufs[2], &offs[2], "had_quant s")) return RAD_E_STRIDE;
    DsHadA args{};
    args.M = M; args.xp = xp; args.qp = qp; args.sp = sp;
    args.ngrp = (int32_t)ngrp; args.grp = (int32_t)g; args.n128 = (int32_t)(g >> 7);
    return mrun(P_HADQ, "had_quant_act_i8g", s, bufs, offs, 3, &args, sizeof args,
                (uint32_t)(total * 32), 1, 32);
}

/* Slice 87: compile the MoE MSL library at plugin open (load) rather than on the first prefill. */
extern "C" void r4d_ds41_metal_warm_moe(void) { if (rad_metal_device()) metal_init(); }
