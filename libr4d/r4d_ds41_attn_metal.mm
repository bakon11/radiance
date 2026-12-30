/* r4d_ds41_attn_metal.mm -- Metal launch path of the DS41 attention, sparse-walk, elem and
 * fused rows (slice 74). The MSL is r4d_ds41_attn.metal, embedded at configure time; the row
 * shims validate as the HIP rows do and launch one pipeline per row. The fused rows are the
 * HIP chain's rows composed on the same bf16 intermediates: each step stores its rounded row
 * to the output tensor and the next step reads it, bit-identical to the HIP row's LDS row. */
#include "r4d_plugin.h"
#include "rad_kv_fp8.h"
#include "rad_metal.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "r4d_ds41_attn_metal_src.inc"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <map>
#include <mutex>
#include <vector>

namespace {

/* ---------------------------------------------------------------- MSL argument layouts */
struct ScoreA {
    int64_t qr, wr, wc, btr, btc, ps, cs, sr, scs, nblk, cbs, row0;
    int32_t nbt, S, M, Mv, C, H, ratio, slot, kf8;
    float wscale;
    int32_t parts;
    int32_t block, bshift, has_keep, pad;
    int64_t kr, kcs;
};
struct CandA {
    int64_t sr, scs, ps, kr, kcs;
    int32_t M, C, block, KB, ratio;
};
struct TopkA {
    int64_t sr, scs, kr, kcs, ps, selr, selc;
    int32_t M, C, K, ratio, block, bshift, has_keep;
};
struct TopkPartA {
    int64_t sr, scs, kr, kcs, ps, selr;
    int32_t M, C, K, ratio, block, bshift, has_keep, parts;
};
struct TopkMergeA {
    int64_t sr, scs, selr, selc, candr;
    int32_t M, K, parts;
};
struct AttnA {
    int64_t qr, outr, wbtr, wbtc, nwblk, cbtr, cbtc, ncblk, selr, selc, wus, ps, cs, sks;
    int32_t nwbt, bs, ncbt, cbs, ratio, S, M, H, win, nk, cslot, lf8, comp;
    float scale;
    int32_t splits;
    int64_t o_cp, o_cst, o_tab, ops;
    int32_t o_rot, o_off, o_block;
    int32_t fuse;
    int32_t vec;
};
struct RopeA {
    int64_t xp, cp, cst, ps, M, tab_rows;
    int32_t hd, hrot, off, pairs, gptj;
    float sign;
};
struct RopeRtA {
    int64_t xp, cp, cst, ps, rows, tab_rows, gy;
    int32_t hd, hrot, off, n, block, fmt, sc;
    float sign;
};
struct NormRopeRtA {
    int64_t x_ld, y_ld, cp, cst, ps, rows, tab_rows;
    int32_t hd, hrot, off, n, block, fmt, sc, wf32;
    float eps, wadd, mult, sign;
};
struct NormRopeStoreA {
    int64_t x_ld, y_ld, cp, cst, ps, rows, tab_rows, sb, so, sd;
    int32_t hd, hrot, off, n, block, fmt, sc, wf32, sblock;
    float eps, wadd, mult, sign;
};
struct PoolA {
    int64_t sp, op, pgs;
    int32_t n, ratio, W, has_page;
};
struct CollapseA {
    int64_t hp, pp, ps, xp, rows;
    int32_t n, hc;
};
struct MixA {
    int64_t hp, fp, sst, bst, prp, prs, pop, pos, cp, cs, rows;
    int32_t width, hc, iters;
    float eps, heps;
};
struct NormA {
    int64_t x_ld, y_ld, n, M;
    int32_t wf32;
    float eps, wadd, mult;
};
struct QuantA {
    int64_t xp, rows, n, block;
    int32_t fmt, sc;
};
struct PostA {
    int64_t xp, hp, ptp, cbp, op, rows;
    int32_t n, hc;
};
struct PostNormA {
    int64_t xp, hp, ptp, cbp, op, pp, pst, x_ld, y_ld, rows;
    int32_t n, hc, wf32;
    float eps, wadd, mult;
};
struct DsCollapseNormA {
    int64_t hp, pp, ps, xp, y_ld, rows;
    int32_t n, hc, wf32;
    float eps, wadd, mult;
};
struct DsPostMixA {
    int64_t xp, hp, ptp, cbp, op, pp, pst, x_ld, y_ld, rows;
    int64_t fp, sst, bst, prp2, prs2, pop, pos, cp, cs;
    int32_t n, hc, wf32, iters;
    float eps, wadd, mult, heps;
};
struct DsSwiA { long gp, yp; int n; float limit; };
struct DsGemmBiasA { int64_t x_ld, w_ld, y_ld, r_ld, M, N, K; int64_t xoff, woff, yoff, boff, roff; int32_t act, has_res; };
struct DsActMulA { int64_t ap, bp, yp, M, n; };
struct DsAddA { int64_t ap, bp, yp, b_last, M, n; float div; int32_t bcast; };
struct DsEmbedAttnA { int64_t qp, kp, vp, op, M, qu; int32_t H, G, S; float scale; };
/* Slice 123: Mistral/NemoChonk rows (layout mirrors the MSL structs). */
struct DsMqaA {
    int64_t q_r, q_h, o_r, o_h, oq_r, oq_h, os_r, os_h, kv_p, kv_t, sl_r, sl_c, ln_s;
    int32_t M, heads, bs, max_sel, max_slots, oq_g;
    float scale;
};
struct DsConvA {
    int64_t xld, yld, rld, wrow, wcol, cs_slot, cs_ch, cs_tok, cus, sidx_s, hini_s, nacc_s;
    int32_t n, wid, dil, hist, N, slen_state, has_res, has_sidx, has_hini, has_nacc, has_cs, pad;
};
struct DsGdpA {
    int64_t qp, kp, vp, ap, bp, op, ss0, ss1, is0, is1;
    int32_t H, K, V, N, slots, hh, hi, pad, rpg;
    float scale, eps, lower;
};
struct DsReluA { int64_t xp, yp, total; int32_t n, round, pad; float limit; };
/* Slice 124: wres_read/write, rmsnorm_quant_fp8, gdp_update (gdp struct added with the kernel). */
struct DsWresReadA { int64_t M, n, ns, sld, yld, lst; int32_t lbf16, pad; };
struct DsWresWriteA {
    int64_t M, n, ns, uld, u2ld, sld, wst, rst;
    int32_t wbf16, rbf16, has_u2, pad;
    float mf;
};
struct DsRmQnA {
    int64_t M, n, xp, rp, sp, qp, yp, nkb;
    int32_t wf32, has_res, has_y, pad;
    float eps, wadd;
};
struct DsGdpUA {
    int64_t qp, kp, vp, ap, bp, op, ss0, ss1, is0, is1;
    int64_t xp, abp, cwld, cs0, cs1, cs2;
    int32_t H, K, V, N, slots, hh, hi, has_acc, has_cs, has_cidx, has_conv, has_ab, anchor, verify;
    int32_t iw, cslots, cslen, Kin;
    float scale, eps, lower;
};
struct DsWresQnA {
    int64_t M, n, ns, sld, lst, qp, sp, yp, nkb;
    int32_t lbf16, wf32, has_y, pad;
    float eps, wadd;
};
struct DsEmbLookupA { int64_t M, E, wr, xr, lst; int32_t V, voff, t64, pad; float mult; };
struct DsHcEnterA { int64_t M, n, xp, hp; int32_t hc, pad; };
struct DsKvFp8dsA {
    int64_t M, D, bs, slots, kvp, kvt;
    int64_t kper, kpit, vper, vpit;
    int32_t groups, sm64, kdt, pad;
};
struct WalkA {
    int64_t lpitch, astride, ppitch, kpitch, tpitch;
    int32_t S, step, steps, R, V, N, voff, succ_voff, world, has_mm;
    int32_t mm_r_dt, mm_t_dt;
};

/* ---------------------------------------------------------------- Metal pipelines */
enum { P_SCORE, P_CAND, P_TOPK, P_ATTN, P_ATTN_S, P_ATTN_MH, P_ATTN_MH8, P_ROPE, P_ROPE_RT, P_POOL, P_COLLAPSE, P_MIX,
       P_NORM, P_QUANT, P_POST, P_POSTN, P_WALK, P_TOKMAP, P_GATE, P_QRT, P_ENTB, P_ENTF, P_RTR,
       P_VIT, P_PACK, P_SPAN, P_EMB, P_SWIGLU, P_MIX_PART, P_MIX_PART_Q, P_MIX_FIN, P_MIX2,
       P_MIX_QF, P_CNORM, P_PCN_MIX, P_PCN_MIX_QF, P_PCN_MIX_QFW, P_PCN_MIX_QFS4, P_NRR, P_NRS, P_TOPK_PART, P_TOPK_MERGE, P_SCORE_Q4, P_SCORE_ROWS4, P_GBIAS, P_EMBED_ATTN, P_ACT_MUL, P_ADD,
       P_MQA_BF, P_MQA_FP8, P_CONV, P_GDP, P_RELU2, P_WRES_R, P_WRES_W, P_RMQ, P_GDP_U,
       P_WRES_Q, P_EMB_BF, P_HC_ENTER, P_KV_FP8DS, P_COUNT };
static const char* const kPipeNames[P_COUNT] = {
    "ds_index_score", "ds_index_candidates", "ds_index_topk", "ds_attn_sparse_sink",
    "ds_attn_sparse_sink_768", "ds_attn_sparse_sink_mh4_768", "ds_attn_sparse_sink_mh8_640", "ds_rope_rows", "ds_rope_rows_roundtrip", "ds_softmax_pool",
    "ds_mhc_collapse", "ds_mhc_mix", "ds_rmsnorm_row", "ds_quant_row", "ds_mhc_post",
    "ds_mhc_post_collapse_norm", "ds_walk_step", "ds_token_map", "ds_stream_gate_add",
    "ds_quant_roundtrip", "ds_entry_store_bf16", "ds_entry_store_fp8", "ds_router_scored",
    "ds41_vit_rope2d", "ds41_pack3x3", "ds41_span_rows", "ds_embed_lookup_planes",
    "ds_swiglu_clamped", "ds_mhc_mix_part", "ds_mhc_mix_part_q", "ds_mhc_mix_fin", "ds_mhc_mix_r2",
    "ds_mhc_mix_qf",
    "ds_mhc_collapse_norm",
    "ds_pcn_mix",
    "ds_pcn_mix_qf",
    "ds_pcn_mix_qfw",
    "ds_pcn_mix_qfs4",
    "ds_norm_rope_rows_roundtrip", "ds_norm_rope_store",
    "ds_index_topk_part", "ds_index_topk_merge", "ds_index_score_q4", "ds_index_score_rows4",
    "ds41_gemm_nt_bias_bf16", "ds41_embed_attn_bf16", "ds41_act_mul_bf16", "ds41_add_bf16",
    "ds_mqa_sparse_h256_bf16", "ds_mqa_sparse_h256_fp8ds", "ds_ple_conv_bf16",
    "ds_gdp_chunk_bf16", "ds_relu2_clamped_bf16", "ds_wres_read_bf16", "ds_wres_write_bf16",
    "ds_rmsnorm_quant_fp8_bf16", "ds_gdp_update_bf16",
    "ds_wres_read_quant_fp8_bf16", "ds_embed_lookup_bf16", "ds_hc_enter_bf16", "ds_kv_store_fp8ds",
};

static id<MTLLibrary> g_lib = nil;
static id<MTLComputePipelineState> g_pipes[P_COUNT];
static id<MTLComputePipelineState> g_pipe_nax_lf8 = nil;
static id<MTLComputePipelineState> g_pipe_nax_lf8_old = nil;
static id<MTLComputePipelineState> g_pipe_nax_bf = nil;
static id<MTLComputePipelineState> g_pipe_nax_lf8_w = nil;
static id<MTLComputePipelineState> g_pipe_nax_lf8_ws = nil;
static id<MTLComputePipelineState> g_pipe_nax_lf8_ws16 = nil;
static id<MTLComputePipelineState> g_pipe_nax_lf8_wb = nil;
static id<MTLComputePipelineState> g_pipe_widen_lf8 = nil;
static id<MTLComputePipelineState> g_pipe_dec_sgmm = nil;
static id<MTLComputePipelineState> g_pipe_dec_merge = nil;
static std::once_flag g_init_once;
static bool g_init_ok = false;

static void attn_kw_release(RadStream s);

static void mlog_err(NSError* e) {
    if (!e) return;
    std::fprintf(stderr, "[libr4d metal] %s\n", e.localizedDescription.UTF8String);
}

static void metal_init() {
    std::call_once(g_init_once, [] {
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)rad_metal_device();
            if (!dev) {
                std::fprintf(stderr, "[libr4d metal] no Metal device\n");
                return;
            }
            rad_metal_on_stream_destroy(attn_kw_release);
            NSString* src = [NSString stringWithUTF8String:kAttnMslSource];
            NSError* err = nil;
            /* MPP tensor ops need MSL 4.0; fall back to the default version (no MPP kernels). */
            MTLCompileOptions* opt = [[MTLCompileOptions alloc] init];
            opt.languageVersion = (MTLLanguageVersion)(4 << 16);
            g_lib = [dev newLibraryWithSource:src options:opt error:&err];
            if (!g_lib) { mlog_err(err); err = nil;
                g_lib = [dev newLibraryWithSource:src options:nil error:&err]; }
            if (!g_lib) { mlog_err(err); return; }
            bool ok = true;
            for (int i = 0; i < P_COUNT; ++i) {
                id<MTLFunction> fn = [g_lib newFunctionWithName:
                    [NSString stringWithUTF8String:kPipeNames[i]]];
                if (!fn) {
                    std::fprintf(stderr, "[libr4d metal] missing kernel %s\n", kPipeNames[i]);
                    ok = false;
                    continue;
                }
                NSError* e2 = nil;
                g_pipes[i] = [dev newComputePipelineStateWithFunction:fn error:&e2];
                if (!g_pipes[i]) { mlog_err(e2); ok = false; }
            }
            g_init_ok = ok;
            if (ok) {
                NSError* e3 = nil;
                id<MTLFunction> fl = [g_lib newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8"];
                if (fl) {
                    g_pipe_nax_lf8 = [dev newComputePipelineStateWithFunction:fl error:&e3];
                    if (!g_pipe_nax_lf8) mlog_err(e3);
                }
                e3 = nil;
                id<MTLFunction> fo = [g_lib newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8_old"];
                if (fo) {
                    g_pipe_nax_lf8_old = [dev newComputePipelineStateWithFunction:fo error:&e3];
                    if (!g_pipe_nax_lf8_old) mlog_err(e3);
                }
                e3 = nil;
                id<MTLFunction> fb = [g_lib newFunctionWithName:@"ds_attn_sparse_sink_nax_bf"];
                if (fb) {
                    g_pipe_nax_bf = [dev newComputePipelineStateWithFunction:fb error:&e3];
                    if (!g_pipe_nax_bf) mlog_err(e3);
                }
                /* Slice 136: widened-key-cache kernels, optional like the other NAX rows. */
                e3 = nil;
                id<MTLFunction> fw = [g_lib newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8_w"];
                if (fw) {
                    g_pipe_nax_lf8_w = [dev newComputePipelineStateWithFunction:fw error:&e3];
                    if (!g_pipe_nax_lf8_w) mlog_err(e3);
                }
                e3 = nil;
                id<MTLFunction> fws = [g_lib newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8_ws"];
                if (fws) {
                    g_pipe_nax_lf8_ws = [dev newComputePipelineStateWithFunction:fws error:&e3];
                    if (!g_pipe_nax_lf8_ws) mlog_err(e3);
                }
                e3 = nil;
                id<MTLFunction> fws16 = [g_lib newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8_ws16"];
                if (fws16) {
                    g_pipe_nax_lf8_ws16 = [dev newComputePipelineStateWithFunction:fws16 error:&e3];
                    if (!g_pipe_nax_lf8_ws16) mlog_err(e3);
                }
                e3 = nil;
                id<MTLFunction> fwb = [g_lib newFunctionWithName:@"ds_attn_sparse_sink_nax_lf8_wb"];
                if (fwb) {
                    g_pipe_nax_lf8_wb = [dev newComputePipelineStateWithFunction:fwb error:&e3];
                    if (!g_pipe_nax_lf8_wb) mlog_err(e3);
                }
                e3 = nil;
                id<MTLFunction> fv = [g_lib newFunctionWithName:@"ds_attn_widen_lf8"];
                if (fv) {
                    g_pipe_widen_lf8 = [dev newComputePipelineStateWithFunction:fv error:&e3];
                    if (!g_pipe_widen_lf8) mlog_err(e3);
                }
                /* Slice 121 decode-band kernels: optional like nax, so an MSL < 3.1 library keeps
                 * the mh4 path. */
                e3 = nil;
                id<MTLFunction> fd = [g_lib newFunctionWithName:@"ds_attn_dec_sgmm"];
                if (fd) {
                    g_pipe_dec_sgmm = [dev newComputePipelineStateWithFunction:fd error:&e3];
                    if (!g_pipe_dec_sgmm) mlog_err(e3);
                }
                e3 = nil;
                fd = [g_lib newFunctionWithName:@"ds_attn_dec_sgmm_merge"];
                if (fd) {
                    g_pipe_dec_merge = [dev newComputePipelineStateWithFunction:fd error:&e3];
                    if (!g_pipe_dec_merge) mlog_err(e3);
                }
            }
        }
    });
}

static id<MTLComputePipelineState> metal_pipe(int which) {
    if (!g_init_ok) metal_init();
    if (!g_init_ok) return nil;
    return g_pipes[which];
}

static int mrun(int which, const char* who, RadStream s, void** bufs, const int64_t* offs, int nb,
                const void* args, size_t args_sz, bool groups, uint32_t gx, uint32_t gy,
                uint32_t tg) {
    id<MTLComputePipelineState> pipe = metal_pipe(which);
    if (!pipe) {
        std::fprintf(stderr, "[libr4d metal] %s: Metal pipelines unavailable\n", who);
        return RAD_E_DEVICE;
    }
    if (r4d_trace_on())
        std::fprintf(stderr, "[libr4d metal] %s: %s grid=%u x %u tg=%u\n", who, kPipeNames[which],
                     gx, gy, tg);
    const int rc = rad_metal_dispatch(s, (__bridge void*)pipe, bufs, offs, nb, args, args_sz,
                                      gx, gy, tg, groups ? 1 : 0);
    if (rc < 0) std::fprintf(stderr, "[libr4d metal] %s: launch %s\n", who, rad_strerror(rc));
    return rc;
}

/* ---------------------------------------------------------------- operand binding */
static int64_t tbytes_extent(const RadTensor* t) {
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
        std::fprintf(stderr, "[libr4d metal] %s: operand %p (%lld bytes) not in a Metal buffer\n",
                     who, p, (long long)bytes);
        return 0;
    }
    *buf = b;
    *off = o;
    return 1;
}

static int mslice_t(const RadTensor* t, void** buf, int64_t* off, const char* who) {
    if (!t || !t->data) {
        std::fprintf(stderr, "[libr4d metal] %s: missing operand\n", who);
        return 0;
    }
    return mspan(t->data, tbytes_extent(t), buf, off, who);
}

static int mslice_adj(const RadTensor* t, int64_t elem_off, void** buf, int64_t* off,
                      const char* who) {
    if (!t || !t->data) return 0;
    const int bits = rad_dtype_bits(t->dtype);
    if (bits <= 0 || (bits & 7)) return 0;
    const int64_t pb = bits / 8;
    const int64_t skip = elem_off * pb;
    const int64_t total = tbytes_extent(t);
    if (skip < 0 || skip >= total) return 0;
    return mspan((const char*)t->data + skip, total - skip, buf, off, who);
}

/* ---------------------------------------------------------------- host helpers */
static int64_t lin_stride_sparse(const RadTensor* t) {
    if (!t || !t->data || t->rank == 0) return -1;
    if (t->rank == 1) return t->stride[0];
    return r4d_contig(t) ? 1 : -1;
}

static int64_t lin_step_elem(const RadTensor* t) {
    if (!t || !t->data || t->rank == 0) return -1;
    if (r4d_contig(t)) return 1;
    int nd = 0, d = 0;
    for (uint32_t i = 0; i < t->rank; ++i)
        if (t->shape[i] != 1) { ++nd; d = (int)i; }
    if (nd != 1) return -1;
    return t->stride[d];
}

static bool is_mat(const RadTensor* t, uint32_t dt, int64_t rows, int64_t cols) {
    return t && t->data && t->dtype == dt && t->rank == 2 && t->shape[0] == rows &&
           t->shape[1] == cols && t->stride[1] == 1 && t->stride[0] >= cols;
}
static bool is_mat_s(const RadTensor* t, uint32_t dt, int64_t rows, int64_t cols) {
    return t && t->data && t->dtype == dt && t->rank == 2 && t->shape[0] == rows &&
           t->shape[1] == cols;
}

/* ---------------------------------------------------------------- index_score */
/* Slice 129: the 8-part cap left decode rows (M <= 16) on 8 of 80 cores. The row bench
 * (M=1 245k: 2.59 -> 0.34 ms/call; M=4 130k: 1.41 -> 0.50) splits up to 128 parts; every
 * column is still written by one part, so the score is bit-equal. RADIANCE_INDEX_SCORE_SPLIT=N
 * caps the parts (8 = slice 125's grid): the same-binary A/B and rollback. */
static int index_score_parts_cap() {
    static const int cap = [] {
        const char* e = std::getenv("RADIANCE_INDEX_SCORE_SPLIT");
        const int v = (e && *e) ? std::atoi(e) : 128;
        return (v >= 1 && v <= 128) ? v : 128;
    }();
    return cap;
}

/* Slice 142: the prefill H=32 lf8 score kernel with uint4 q / uint2 key loads (bit-exact, row
 * bench 1.25x at the 130k chunk M=256). RADIANCE_INDEX_SCORE_Q4=0 restores slice 101's kernel
 * (the same-binary A/B arm and rollback). Read once, like RADIANCE_ATTN_KW. */
static bool index_score_q4_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_INDEX_SCORE_Q4");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    return on;
}

/* Slice 145: candidate-block gather on the candidate-consuming indexer layers (block 8, H 32,
 * kf8, live width >= 32768): only kept blocks are dotted, bit-exact at every kept position.
 * RADIANCE_INDEX_KEEP=0 disables it (A/B arm and rollback): the full scan runs with block 0. */
static bool index_keep_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_INDEX_KEEP");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    return on;
}

/* Slice 128: the four-key-per-SIMD-group scorer (ds4 #1267 pattern) replaces the q4 fast path on
 * H=32 kf8 block-0 full-scan calls: 128-thread TG, 16 keys a TG, no threadgroup memory/barriers.
 * RADIANCE_INDEX_SCORE_ROWS4=0 restores the q4 kernel (same-binary A/B arm and rollback). */
static bool index_rows4_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_INDEX_SCORE_ROWS4");
        return e && e[0] == '1' && e[1] == 0;
    }();
    return on;
}

int index_score_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 7 || !a->t) return RAD_E_INVAL;
    const RadTensor *q = r4d_opt(a, 0), *w = r4d_opt(a, 1), *kc = r4d_opt(a, 2),
                    *bt = r4d_opt(a, 3), *pos = r4d_opt(a, 4), *cu = r4d_opt(a, 5),
                    *sc = r4d_opt(a, 6);
    if (!q || !w || !kc || !bt || !pos || !cu || !sc) return RAD_E_INVAL;
    const long long H = r4d_geti_or(a, "heads", 0), Dm = r4d_geti_or(a, "dim", 0);
    const long long ratio = r4d_geti_or(a, "ratio", 0);
    const long long part = r4d_geti_or(a, "row_part", -1);
    const long long block = r4d_geti_or(a, "block", 0);
    const RadTensor* keep = (a->n_t > 7 && a->t && a->t[7].data) ? &a->t[7] : nullptr;
    const float wscale = (float)r4d_getf(a, "wscale", 0.0);
    const int kf = rad_kvf_parse(r4d_gets(a, "key_format"));
    if (kf != RAD_KVF_BF16 && kf != RAD_KVF_E4M3_UE8M0_32) return RAD_E_UNSUPPORTED;
    const bool kf8 = kf == RAD_KVF_E4M3_UE8M0_32;
    const long long kslots = kf8 ? rad_kvf_bytes(kf, Dm) : Dm;
    if (H < 1 || Dm < 1 || ratio < 1 || Dm % ratio || kslots < 1 || kslots % ratio ||
        !std::isfinite(wscale) || q->rank != 2 || q->shape[0] < 1 || q->shape[1] != H * Dm ||
        w->rank != 2 || w->shape[0] != q->shape[0] || w->shape[1] != H || kc->rank != 4 ||
        kc->shape[1] != 1 || kc->shape[3] * ratio != kslots || kc->shape[2] % ratio ||
        bt->rank != 2 || rad_tensor_numel(pos) != q->shape[0] || rad_tensor_numel(cu) < 2 ||
        sc->rank != 2 || sc->shape[0] < 1 || (part < 0 && sc->shape[0] != q->shape[0]) ||
        sc->shape[1] < 1 || sc->dtype != RAD_F32)
        return RAD_E_SHAPE;
    if (q->dtype != RAD_BF16 || w->dtype != RAD_BF16 ||
        kc->dtype != (kf8 ? RAD_F8E4M3 : RAD_BF16) || bt->dtype != RAD_I32 ||
        pos->dtype != RAD_I32 || cu->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (Dm != 128 || ratio > 16 || (kf8 && !r4d_contig(kc))) return RAD_E_UNSUPPORTED;
    const long long ps = lin_stride_sparse(pos), cs = lin_stride_sparse(cu);
    if (ps < 0 || cs < 0 || q->stride[1] != 1 || (q->stride[0] & 1) ||
        !r4d_aligned(q->data, 4) || !r4d_aligned(kc->data, 16) || q->shape[0] > INT_MAX ||
        sc->shape[1] > INT_MAX / 2 || rad_tensor_numel(cu) - 1 > INT_MAX ||
        bt->shape[1] > INT_MAX || H > INT_MAX / 128 || sc->shape[0] > INT_MAX ||
        (part > 0 && part > (long long)INT_MAX))
        return RAD_E_SHAPE;
    const long long row0 = part > 0 ? part * (long long)sc->shape[0] : 0;
    const long long Mv = row0 < (long long)q->shape[0]
        ? ((long long)q->shape[0] - row0 < (long long)sc->shape[0]
               ? (long long)q->shape[0] - row0 : (long long)sc->shape[0])
        : 0;
    const long long r0 = Mv > 0 ? row0 : 0;
    /* A run's keep holds the run's own rows (the caller slices them), like HIP/ref: only
     * the rows the step holds must be present; q/w/pos span the whole step. */
    if (block > 0) {
        const long long words = ((sc->shape[1] + block - 1) / block + 31) / 32;
        if (block != 8 || !keep || keep->dtype != RAD_I32 || keep->rank != 2 ||
            keep->shape[0] < Mv || keep->shape[1] != words ||
            keep->stride[1] != 1 || keep->stride[0] < words)
            return RAD_E_SHAPE;
    } else if (keep) {
        return RAD_E_SHAPE;
    }
    void* bufs[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (!mslice_adj(q, r0 * q->stride[0], &bufs[0], &offs[0], "index_score q") ||
        !mslice_adj(w, r0 * w->stride[0], &bufs[1], &offs[1], "index_score w") ||
        !mslice_t(kc, &bufs[2], &offs[2], "index_score kc") ||
        !mslice_t(bt, &bufs[3], &offs[3], "index_score bt") ||
        !mslice_adj(pos, r0 * ps, &bufs[4], &offs[4], "index_score pos") ||
        !mslice_t(cu, &bufs[5], &offs[5], "index_score cu") ||
        !mslice_t(sc, &bufs[6], &offs[6], "index_score sc"))
        return RAD_E_STRIDE;
    if (keep) {
        if (!mslice_t(keep, &bufs[7], &offs[7], "index_score keep"))
            return RAD_E_STRIDE;
    } else {
        bufs[7] = bufs[6];
        offs[7] = offs[6];   /* unused slot: block 0 never reads it */
    }
    ScoreA args{};
    args.qr = q->stride[0]; args.wr = w->stride[0]; args.wc = w->stride[1];
    args.btr = bt->stride[0]; args.btc = bt->stride[1];
    args.ps = ps; args.cs = cs; args.sr = sc->stride[0]; args.scs = sc->stride[1];
    args.nblk = kc->shape[0]; args.cbs = kc->shape[2]; args.row0 = row0;
    args.nbt = (int32_t)bt->shape[1]; args.S = (int32_t)(rad_tensor_numel(cu) - 1);
    args.M = (int32_t)sc->shape[0]; args.Mv = (int32_t)Mv; args.C = (int32_t)sc->shape[1];
    args.H = (int32_t)H; args.ratio = (int32_t)ratio; args.slot = (int32_t)(kslots / ratio);
    args.kf8 = kf8 ? 1 : 0; args.wscale = wscale;
    /* Gather runs only on the long-reach, H=32 kf8, block-8 band; every other call keeps block 0
     * (full scan, block-0 path untouched). The launcher validates keep already. */
    const bool gather = block == 8 && keep && kf8 && H == 32 && sc->shape[1] >= 32768 &&
                        index_score_q4_on() && index_keep_on();
    args.block = gather ? (int32_t)block : 0;
    args.bshift = 3; args.has_keep = gather ? 1 : 0; args.pad = 0;
    args.kr = keep ? keep->stride[0] : 0; args.kcs = keep ? keep->stride[1] : 1;
    /* Slice 128: four-key SIMD-group scorer on the H=32 kf8 block-0 fast path; the block-8 gather
     * path and every generic shape keep the q4/old kernels. */
    const bool rows4 = index_rows4_on() && index_score_q4_on() && kf8 && H == 32 && !gather;
    /* Split each row's reach over extra threadgroups (grid.y): few rows (decode) and the prefill
     * runs' 256-row plane alike, so the reach is shared while the grid has headroom. Every column
     * is written by one part, so the score is the single-group kernel's bit for bit. 128 parts
     * (was 8) via index_score_parts_cap() above; keep at least 64 columns a part so short
     * contexts do not pay more setup than work. */
    const uint32_t M = (uint32_t)sc->shape[0];
    const int cap = index_score_parts_cap();
    int want = M > 0 ? (int)(2048 / M) : 1;
    int cols = (int)(sc->shape[1] / 64);
    /* Slice 142: long-context prefill M=256 runs 2048 threadgroups at the old cap (25 waves on
     * 80 cores), so the tail wave leaves cores idle; give the long reach more grid.y parts (same
     * columns one part each, bit-equal) while every part keeps >= 256 columns. 22k rows (C < 32k)
     * and decode stay on the slice-129 parts. */
    if (index_score_q4_on() && M >= 64 && sc->shape[1] >= 32768) {
        want = (int)(8192 / M);
        cols = (int)(sc->shape[1] / 256);
    }
    int parts = want < cap ? want : cap;
    if (parts > cols) parts = cols;
    if (parts < 1) parts = 1;
    args.parts = parts;
    return mrun(rows4 ? P_SCORE_ROWS4 : (index_score_q4_on() ? P_SCORE_Q4 : P_SCORE),
                "index_score", s, bufs, offs, 8, &args, sizeof args, true, M, (uint32_t)parts,
                256);
}

/* ---------------------------------------------------------------- index_candidates */
int index_candidates_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3 || !a->t) return RAD_E_INVAL;
    const RadTensor *sc = r4d_opt(a, 0), *pos = r4d_opt(a, 1), *keep = r4d_opt(a, 2);
    if (!sc || !pos || !keep) return RAD_E_INVAL;
    const long long block = r4d_geti_or(a, "block", 0), kb = r4d_geti_or(a, "topk_blocks", 0);
    const long long ratio = r4d_geti_or(a, "ratio", 0);
    if (block < 1 || kb < 1 || ratio < 1 || sc->rank != 2 || sc->shape[0] < 1 ||
        sc->shape[1] < 1 || rad_tensor_numel(pos) != sc->shape[0] || keep->rank != 2 ||
        keep->shape[0] != sc->shape[0] ||
        keep->shape[1] != (block < 1 || sc->shape[1] < 1 ? 0
                           : ((sc->shape[1] + block - 1) / block + 31) / 32))
        return RAD_E_SHAPE;
    if (sc->dtype != RAD_F32 || pos->dtype != RAD_I32 || keep->dtype != RAD_I32)
        return RAD_E_DTYPE;
    const long long ps = lin_stride_sparse(pos);
    if (ps < 0 || sc->shape[0] > INT_MAX || sc->shape[1] > INT_MAX / 2 || block > INT_MAX)
        return RAD_E_SHAPE;
    void* bufs[4] = {nullptr, nullptr, nullptr, nullptr};
    int64_t offs[4] = {0, 0, 0, 0};
    if (!mslice_t(sc, &bufs[0], &offs[0], "index_candidates sc") ||
        !mslice_t(pos, &bufs[1], &offs[1], "index_candidates pos") ||
        !mslice_t(keep, &bufs[2], &offs[2], "index_candidates keep"))
        return RAD_E_STRIDE;
    CandA args{};
    args.sr = sc->stride[0]; args.scs = sc->stride[1]; args.ps = ps;
    args.kr = keep->stride[0]; args.kcs = keep->stride[1];
    args.M = (int32_t)sc->shape[0]; args.C = (int32_t)sc->shape[1];
    args.block = (int32_t)block; args.KB = (int32_t)(kb < INT_MAX ? kb : INT_MAX);
    args.ratio = (int32_t)(ratio < INT_MAX ? ratio : INT_MAX);
    return mrun(P_CAND, "index_candidates", s, bufs, offs, 3, &args, sizeof args, true,
                (uint32_t)args.M, 1, 256);
}

/* ---------------------------------------------------------------- index_topk */
/* Slice 130: the radix select is one threadgroup a row and sequential in its four passes (M=4 ->
 * 4 TGs on 80 cores), so a long reach (0.46 ms/call x 8 at 130k) is split over `parts`
 * threadgroups: each part writes its local top-K positions to scratch and ds_index_topk_merge
 * selects the same global K (tie order by position, sel tail -1) as the single-group kernel.
 * RADIANCE_INDEX_TOPK_SPLIT=N caps the parts (0 = the old kernel: the same-binary A/B and
 * rollback). */
static int index_topk_parts_cap() {
    static const int cap = [] {
        const char* e = std::getenv("RADIANCE_INDEX_TOPK_SPLIT");
        const int v = (e && *e) ? std::atoi(e) : 8;
        return (v >= 0 && v <= 32) ? v : 8;
    }();
    return cap;
}

static int index_topk_parts(long long M, long long K) {
    const int cap = index_topk_parts_cap();
    if (cap < 2 || M < 1 || M > 32 || K < 1 || K > 2048) return 1;
    long long p = cap;
    if (8192 / K < p) p = 8192 / K;       /* candidate list bound for the merge */
    if (2048 / M < p) p = 2048 / M;       /* grid bound */
    return p >= 2 ? (int)p : 1;
}

int index_topk_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4 || !a->t) return RAD_E_INVAL;
    const RadTensor *sc = r4d_opt(a, 0), *pos = r4d_opt(a, 2), *sel = r4d_opt(a, 3);
    const RadTensor* keep = (a->n_t > 1 && a->t[1].data) ? &a->t[1] : nullptr;
    const long long topk = r4d_geti_or(a, "topk", 0), ratio = r4d_geti_or(a, "ratio", 0);
    const long long block = r4d_geti_or(a, "block", 0);
    if (!sc || !pos || !sel || topk < 1 || ratio < 1 || sc->rank != 2 || sc->shape[0] < 1 ||
        rad_tensor_numel(pos) != sc->shape[0] || sel->rank != 2 ||
        sel->shape[0] != sc->shape[0] || sel->shape[1] != topk ||
        (keep && (block < 1 || block > INT_MAX || keep->rank != 2 ||
                  keep->shape[0] != sc->shape[0] ||
                  keep->shape[1] != ((sc->shape[1] + block - 1) / block + 31) / 32)))
        return RAD_E_SHAPE;
    if (sc->dtype != RAD_F32 || pos->dtype != RAD_I32 || sel->dtype != RAD_I32 ||
        (keep && keep->dtype != RAD_I32))
        return RAD_E_DTYPE;
    const long long ps = lin_stride_sparse(pos);
    if (ps < 0 || sc->shape[0] > INT_MAX || sc->shape[1] < 0 || sc->shape[1] > INT_MAX / 2 ||
        topk > INT_MAX / 2)
        return RAD_E_SHAPE;
    void* bufs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[5] = {0, 0, 0, 0, 0};
    if (!mslice_t(sc, &bufs[0], &offs[0], "index_topk sc") ||
        !mslice_t(pos, &bufs[2], &offs[2], "index_topk pos") ||
        !mslice_t(sel, &bufs[3], &offs[3], "index_topk sel"))
        return RAD_E_STRIDE;
    bufs[1] = bufs[0]; offs[1] = offs[0];
    if (keep && !mslice_t(keep, &bufs[1], &offs[1], "index_topk keep")) return RAD_E_STRIDE;
    TopkA args{};
    args.sr = sc->stride[0]; args.scs = sc->stride[1];
    args.kr = keep ? keep->stride[0] : 0; args.kcs = keep ? keep->stride[1] : 0;
    args.ps = ps; args.selr = sel->stride[0]; args.selc = sel->stride[1];
    args.M = (int32_t)sc->shape[0]; args.C = (int32_t)sc->shape[1];
    args.K = (int32_t)topk; args.ratio = (int32_t)(ratio < INT_MAX ? ratio : INT_MAX);
    args.block = keep ? (int32_t)block : 1;
    args.bshift = -1;
    for (int sh = 0; sh < 31; ++sh)
        if ((1LL << sh) == (long long)args.block) args.bshift = sh;
    args.has_keep = keep ? 1 : 0;
    const uint32_t M = (uint32_t)args.M;
    const int parts = index_topk_parts(sc->shape[0], topk);
    const int64_t need = (int64_t)args.M * parts * topk * 4;
    if (parts > 1 && a->scratch && a->scratch_bytes >= need) {
        void* sb = bufs[3];
        int64_t so = offs[3];
        if (mspan(a->scratch, need, &bufs[3], &offs[3], "index_topk cand")) {
            TopkPartA pa{};
            pa.sr = args.sr; pa.scs = args.scs; pa.kr = args.kr; pa.kcs = args.kcs;
            pa.ps = args.ps; pa.selr = (int64_t)parts * topk;
            pa.M = args.M; pa.C = args.C; pa.K = args.K; pa.ratio = args.ratio;
            pa.block = args.block; pa.bshift = args.bshift; pa.has_keep = args.has_keep;
            pa.parts = parts;
            const int rc = mrun(P_TOPK_PART, "index_topk", s, bufs, offs, 4, &pa, sizeof pa, true,
                                M, (uint32_t)parts, 256);
            if (rc != RAD_OK) return rc;
            TopkMergeA ma{};
            ma.sr = args.sr; ma.scs = args.scs;
            ma.selr = args.selr; ma.selc = args.selc;
            ma.candr = (int64_t)parts * topk;
            ma.M = args.M; ma.K = args.K; ma.parts = parts;
            void* mb[3] = { bufs[0], sb, bufs[3] };
            int64_t mo[3] = { offs[0], so, offs[3] };
            return mrun(P_TOPK_MERGE, "index_topk", s, mb, mo, 3, &ma, sizeof ma, true,
                        M, 1, 256);
        }
    }
    return mrun(P_TOPK, "index_topk", s, bufs, offs, 4, &args, sizeof args, true,
                M, 1, 256);
}

/* ---------------------------------------------------------------- attn_sparse_sink */

/* Split-K parts for the decode band's simdgroup-matrix attention (slice 121). The kernel
 * ds_attn_dec_sgmm has M * (heads/8) threadgroups that sweep window + selected keys; M5U runs one
 * threadgroup per core, so the sweep is always split (4, or 2 past 192 groups) and the f32
 * (m, l, 512) parts are joined by ds_attn_dec_sgmm_merge. Row bench: 1.70-2.61x over mh4 at the
 * selected split (M 1..40; M=32 g=256 picks s2 2.08x, M=40 s2 2.20x). */
/* Slice 140: in the M<=8 decode band the single-split sweep is latency-bound on one core a
 * threadgroup, so split each row's reach over more threadgroups: target 512 (M * H/8 * s)
 * threadgroups, capped at 16. Row bench 22k lf8 H=64 M=4: pair 0.091 / 0.110 ms at 4 splits ->
 * 0.050 / 0.054 ms at 16 (ratio 1 / 2); M=5..8 take 12..8. The band above (9..63) keeps the
 * slice-121 policy. RADIANCE_ATTN_DEC_SPLIT=0 restores the old policy (rollback / A-B arm). */
static bool attn_dec_split_old() {
    static const bool old = [] {
        const char* e = std::getenv("RADIANCE_ATTN_DEC_SPLIT");
        return e && e[0] == '0' && e[1] == 0;
    }();
    return old;
}
/* Slice 151: f32x2 part stores/loads in the decode SGMM. RADIANCE_ATTN_DEC_VEC=0 restores the
 * scalar part I/O (rollback / A-B arm); output bits are identical. */
static bool attn_dec_vec_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_ATTN_DEC_VEC");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    return on;
}
static int attn_dec_splits(long long rows, long long H) {
    const long long g = rows * (H / 8);
    if (rows <= 8 && g > 0 && !attn_dec_split_old()) {
        long long s = 512 / g;
        if (s < 1) s = 1;
        if (s > 16) s = 16;
        return (int)s;
    }
    return g >= 192 ? 2 : 4;
}

/* Largest parts buffer any decode-band launch of `rows_cap` rows and `H` heads needs. The scratch
 * hook sees the band's upper bound (RAD_RANGE M), so it sizes for every row count the gate admits
 * (M < 64); the launcher falls back to one split, which needs no parts, if its live M overruns. */
static int64_t attn_dec_parts_max(long long rows_cap, long long H) {
    if (H < 8 || (H % 8) != 0 || rows_cap < 1) return 0;
    if (rows_cap > 63) rows_cap = 63;
    long long best = 0;
    for (long long r = 1; r <= rows_cap; ++r) {
        const long long s = attn_dec_splits(r, H);
        if (s > 1 && r * s > best) best = r * s;
    }
    return best * H * 514 * (long long)sizeof(float);
}

/* Slice 128: the NAX prefill tile reads each block's 32 keys once (KC) instead of once for QK
 * and again for PV. RADIANCE_ATTN_KC=0 runs slice 99's two-read kernel (the A/B and rollback);
 * read once, like RADIANCE_MOE_QXQ. */
static bool attn_kc_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_ATTN_KC");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    return on;
}

/* Slice 136: the pre-widened bf16 key cache. RADIANCE_ATTN_KW=0 runs slice 128's decode-on-read
 * kernel (the A/B arm and rollback). Read once, like RADIANCE_ATTN_KC. */
static bool attn_kw_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_ATTN_KW");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    return on;
}

/* Slice 147: single-pass bf16 PV (kernel ds_attn_sparse_sink_nax_lf8_ws); RADIANCE_ATTN_WS=0
 * runs slice 136's p1+p2 kernel (the A/B arm and rollback). Read once, like RADIANCE_ATTN_KW. */
static bool attn_ws_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_ATTN_WS");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    return on;
}

/* Slice 164: K=32 prefill sparse-sink tile (ds_attn_sparse_sink_nax_lf8_ws); RADIANCE_ATTN_K32=0
 * runs slice 147's K=16 kernel (the A/B arm and rollback). Read once, like RADIANCE_ATTN_WS. */
static bool attn_k32_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_ATTN_K32");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    return on;
}

/* One widened cache per stream, capacity a power of two of the call's block-table pitch (ncbt x
 * 1 KiB). A grown buffer is retired until the stream is destroyed (no sync point to wait on while
 * a step's batch is open); the sum of the retired sizes is under 2x the final capacity. */
struct AttnKwScr {
    void* buf = nullptr;
    long cap = 0;
    std::vector<void*> old;
};
static std::map<RadStream, AttnKwScr> g_attn_kw;
static std::mutex g_attn_kw_mu;

/* Called by the Metal backend from rad_stream_destroy, after the stream is synced. */
static void attn_kw_release(RadStream s) {
    std::lock_guard<std::mutex> lk(g_attn_kw_mu);
    auto it = g_attn_kw.find(s);
    if (it == g_attn_kw.end()) return;
    if (it->second.buf) CFRelease(it->second.buf);
    for (void* p : it->second.old) CFRelease(p);
    g_attn_kw.erase(it);
}

static void* attn_kw_buf(RadStream s, long need) {
    if (!s || need <= 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_attn_kw_mu);
    AttnKwScr& sc = g_attn_kw[s];
    if (sc.buf && sc.cap >= need) return sc.buf;
    long cap = 4096;
    while (cap < need && cap < (1L << 34)) cap <<= 1;
    if (cap < need) return nullptr;
    id<MTLDevice> d = (__bridge id<MTLDevice>)rad_metal_device();
    if (!d) return nullptr;
    id<MTLBuffer> b = nil;
    @autoreleasepool {
        b = [d newBufferWithLength:(NSUInteger)cap options:MTLResourceStorageModeShared];
    }
    if (!b) return nullptr;
    if (sc.buf) sc.old.push_back(sc.buf);
    sc.buf = (void*)CFBridgingRetain(b);
    sc.cap = cap;
    return sc.buf;
}

/* Slice 138: the decode launch-count fusions (mhc_mix's single launch, and the arch-side folds
 * under the same knob). RADIANCE_DEC_FUSE=0 restores every old arm for the A/B and rollback. */
static bool dec_fuse_on() {
    const char* e = std::getenv("RADIANCE_DEC_FUSE");
    return !(e && e[0] == '0' && e[1] == 0);
}
static bool dec_fuse2_on() {
    const char* e = std::getenv("RADIANCE_DEC_FUSE2");
    return !(e && e[0] == '0' && e[1] == 0);
}
/* Zeroed atomic counters for ds_mhc_mix_qf, one per row; the last warp of a row resets its own
 * counter before returning, so the stream's next call sees zeros. */
struct MixCntScr { void* buf = nullptr; long cap = 0; };
static std::map<RadStream, MixCntScr> g_mix_cnt;
static std::mutex g_mix_cnt_mu;
static void* mix_cnt_buf(RadStream s, long rows) {
    if (!s || rows <= 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_mix_cnt_mu);
    MixCntScr& sc = g_mix_cnt[s];
    const long need = rows * (long)sizeof(uint32_t);
    if (sc.buf && sc.cap >= need) return sc.buf;
    long cap = 4096;
    while (cap < need && cap < (1L << 20)) cap <<= 1;
    id<MTLDevice> d = (__bridge id<MTLDevice>)rad_metal_device();
    if (!d) return nullptr;
    id<MTLBuffer> b = nil;
    @autoreleasepool {
        b = [d newBufferWithLength:(NSUInteger)cap options:MTLResourceStorageModeShared];
        if (b) std::memset([b contents], 0, (size_t)cap);
    }
    if (!b) return nullptr;
    sc.buf = (void*)CFBridgingRetain(b);
    sc.cap = cap;
    return sc.buf;
}

/* Scratch for the wide-row pcn fold fallback: the old mhc_mix part/fin split needs
 * rows * 8 * (mix+1) floats; one persistent buffer per stream, no zeroing needed. */
struct MixScrBuf { void* buf = nullptr; long cap = 0; };
static std::map<RadStream, MixScrBuf> g_mix_scr;
static std::mutex g_mix_scr_mu;
static void* mix_scr_buf(RadStream s, long bytes) {
    if (!s || bytes <= 0) return nullptr;
    std::lock_guard<std::mutex> lk(g_mix_scr_mu);
    MixScrBuf& sc = g_mix_scr[s];
    if (sc.buf && sc.cap >= bytes) return sc.buf;
    long cap = 65536;
    while (cap < bytes && cap < (1L << 28)) cap <<= 1;
    id<MTLDevice> d = (__bridge id<MTLDevice>)rad_metal_device();
    if (!d) return nullptr;
    id<MTLBuffer> b = nil;
    @autoreleasepool {
        b = [d newBufferWithLength:(NSUInteger)cap options:MTLResourceStorageModeShared];
    }
    if (!b) return nullptr;
    sc.buf = (void*)CFBridgingRetain(b);
    sc.cap = cap;
    return sc.buf;
}

int attn_sparse_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 11 || !a->t) return RAD_E_INVAL;
    const RadTensor *q = r4d_opt(a, 0), *wc = r4d_opt(a, 1), *wbt = r4d_opt(a, 2),
                    *wused = r4d_opt(a, 3), *cc = r4d_opt(a, 4), *cbt = r4d_opt(a, 5),
                    *sel = r4d_opt(a, 6), *pos = r4d_opt(a, 7), *cu = r4d_opt(a, 8),
                    *sink = r4d_opt(a, 9), *out = r4d_opt(a, 10), *cs_rt = r4d_opt(a, 11),
                    *pos_rt = r4d_opt(a, 12);
    const long long o_rot = r4d_geti_or(a, "o_rope_rot", 0);
    const long long o_off = r4d_geti_or(a, "o_rope_off", 0);
    const long long o_block = r4d_geti_or(a, "o_rope_block", 0);
    const long long H = r4d_geti_or(a, "heads", 0), D = r4d_geti_or(a, "dim", 0);
    const long long win = r4d_geti_or(a, "window", 0), ratio = r4d_geti_or(a, "ratio", 0);
    const long long topk = r4d_geti_or(a, "topk", 0);
    const float scale = (float)r4d_getf(a, "scale", 0.0);
    const bool comp = ratio > 0;
    const int lf = rad_kvf_parse(r4d_gets(a, "latent_format"));
    if (lf != RAD_KVF_BF16 && lf != RAD_KVF_E4M3_E4M3_16) return RAD_E_UNSUPPORTED;
    const bool lf8 = comp && lf == RAD_KVF_E4M3_E4M3_16;
    const long long cslots = lf8 ? rad_kvf_bytes(lf, D) : D;
    if (!q || !wc || !wbt || !wused || !pos || !cu || !sink || !out) return RAD_E_INVAL;
    if (H < 1 || D < 2 || D > 4096 || win < 1 || ratio < 0 || topk < 0 ||
        !std::isfinite(scale) || scale <= 0 ||
        (comp && (!cc || !cbt || !sel || topk < 1 || D % ratio || cslots < 1 ||
                  cslots % ratio)))
        return RAD_E_SHAPE;
    if (q->rank != 2 || q->shape[0] < 1 || q->shape[1] != H * D || out->rank != 2 ||
        out->shape[0] != q->shape[0] || out->shape[1] != H * D || wc->rank != 4 ||
        wc->shape[1] != 1 || wc->shape[3] != D || wbt->rank != 2 ||
        rad_tensor_numel(pos) != q->shape[0] || rad_tensor_numel(sink) != H ||
        sink->dtype != RAD_F32 || rad_tensor_numel(cu) < 2 ||
        rad_tensor_numel(wused) < rad_tensor_numel(cu) - 1)
        return RAD_E_SHAPE;
    const long long cbs = comp ? cc->shape[2] : 0;
    if (comp && (cc->rank != 4 || cc->shape[1] != 1 || cc->shape[3] * ratio != cslots ||
                 cbs % ratio || cbt->rank != 2 || sel->rank != 2 ||
                 sel->shape[0] != q->shape[0] || sel->shape[1] != topk ||
                 cbt->shape[0] != wbt->shape[0]))
        return RAD_E_SHAPE;
    if (pos_rt && (pos_rt->dtype != RAD_I32 || rad_tensor_numel(pos_rt) < q->shape[0] ||
                   (pos_rt->rank != 1 && pos_rt->rank != 2)))
        return RAD_E_SHAPE;
    if (q->dtype != RAD_BF16 || wc->dtype != RAD_BF16 || out->dtype != RAD_BF16 ||
        wbt->dtype != RAD_I32 || wused->dtype != RAD_I32 || pos->dtype != RAD_I32 ||
        cu->dtype != RAD_I32 ||
        (comp && (cc->dtype != (lf8 ? RAD_F8E4M3 : RAD_BF16) || cbt->dtype != RAD_I32 ||
                  sel->dtype != RAD_I32)))
        return RAD_E_DTYPE;
    if (lf8 && !r4d_contig(cc)) return RAD_E_SHAPE;
    if (o_rot > 0 && (!cs_rt || cs_rt->rank != 2 || cs_rt->dtype != RAD_F32 ||
                      cs_rt->shape[1] != o_rot || o_rot < 2 || (o_rot & 1) || o_off < 0 ||
                      o_off + o_rot > D || o_block != 32 || q->shape[0] > 8 ||
                      !r4d_aligned(cs_rt->data, 4)))
        return RAD_E_SHAPE;
    if (D != 512 || win > 1024 || topk > 2048 || ratio > 64) return RAD_E_UNSUPPORTED;
    const long S = (long)(rad_tensor_numel(cu) - 1);
    const long long ps = lin_stride_sparse(pos), cs = lin_stride_sparse(cu),
                    wus = lin_stride_sparse(wused), sks = lin_stride_sparse(sink);
    const long long ops = pos_rt ? lin_stride_sparse(pos_rt) : ps;
    if (ps < 0 || cs < 0 || wus < 0 || sks < 0 || ops < 0 || q->stride[1] != 1 || out->stride[1] != 1 ||
        (q->stride[0] & 1) || (out->stride[0] & 1) || !r4d_aligned(q->data, 4) ||
        !r4d_aligned(out->data, 4) || !r4d_aligned(wc->data, 16) ||
        (comp && !r4d_aligned(cc->data, 16)) || wbt->shape[0] < S ||
        q->shape[0] > INT_MAX || S > INT_MAX || wbt->shape[1] > INT_MAX ||
        (comp && cbt->shape[1] > INT_MAX) || wc->shape[2] < 1 || wc->shape[2] > INT_MAX ||
        cbs > INT_MAX)
        return RAD_E_SHAPE;
    void* bufs[15] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[15] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (!mslice_t(q, &bufs[0], &offs[0], "attn_sparse_sink q") ||
        !mslice_t(wc, &bufs[1], &offs[1], "attn_sparse_sink wc") ||
        !mslice_t(wbt, &bufs[2], &offs[2], "attn_sparse_sink wbt") ||
        !mslice_t(wused, &bufs[3], &offs[3], "attn_sparse_sink wused") ||
        !mslice_t(pos, &bufs[7], &offs[7], "attn_sparse_sink pos") ||
        !mslice_t(cu, &bufs[8], &offs[8], "attn_sparse_sink cu") ||
        !mslice_t(sink, &bufs[9], &offs[9], "attn_sparse_sink sink") ||
        !mslice_t(out, &bufs[10], &offs[10], "attn_sparse_sink out"))
        return RAD_E_STRIDE;
    bufs[14] = bufs[7]; offs[14] = offs[7];
    if (pos_rt && !mslice_t(pos_rt, &bufs[14], &offs[14], "attn_sparse_sink o_rope_pos"))
        return RAD_E_STRIDE;
    bufs[4] = bufs[0]; offs[4] = offs[0];
    bufs[5] = bufs[0]; offs[5] = offs[0];
    bufs[6] = bufs[0]; offs[6] = offs[0];
    if (comp && (!mslice_t(cc, &bufs[4], &offs[4], "attn_sparse_sink cc") ||
                 !mslice_t(cbt, &bufs[5], &offs[5], "attn_sparse_sink cbt") ||
                 !mslice_t(sel, &bufs[6], &offs[6], "attn_sparse_sink sel")))
        return RAD_E_STRIDE;
    AttnA args{};
    args.qr = q->stride[0]; args.outr = out->stride[0];
    args.wbtr = wbt->stride[0]; args.wbtc = wbt->stride[1]; args.nwblk = wc->shape[0];
    args.cbtr = comp ? cbt->stride[0] : 0; args.cbtc = comp ? cbt->stride[1] : 0;
    args.ncblk = comp ? cc->shape[0] : 0;
    args.selr = comp ? sel->stride[0] : 0; args.selc = comp ? sel->stride[1] : 0;
    args.wus = wus; args.ps = ps; args.cs = cs; args.sks = sks;
    args.nwbt = (int32_t)wbt->shape[1]; args.bs = (int32_t)wc->shape[2];
    args.ncbt = comp ? (int32_t)cbt->shape[1] : 0;
    args.cbs = comp ? (int32_t)cbs : 1;
    args.ratio = comp ? (int32_t)ratio : 1;
    args.S = (int32_t)S; args.M = (int32_t)q->shape[0]; args.H = (int32_t)H;
    args.win = (int32_t)win; args.nk = (int32_t)(win + (comp ? topk : 0));
    args.cslot = comp ? (int32_t)(cslots / ratio) : 0;
    args.lf8 = lf8 ? 1 : 0; args.comp = comp ? 1 : 0; args.scale = scale; args.splits = 1;
    args.o_cp = o_rot > 0 ? cs_rt->stride[0] : 0;
    args.o_cst = o_rot > 0 ? cs_rt->stride[1] : 0;
    args.o_tab = o_rot > 0 ? cs_rt->shape[0] : 0;
    args.ops = (int64_t)ops;
    args.o_rot = (int32_t)o_rot; args.o_off = (int32_t)o_off; args.o_block = (int32_t)o_block;
    args.fuse = 0;
    args.vec = attn_dec_vec_on();
    const bool small = args.nk <= 768;
    /* Prefill rows (M >= 64): 16 heads per threadgroup on Metal 4 tensor units (slice 99). */
    if (!g_init_ok) metal_init();
    /* Decode band (M < 64): TF's csa2_sgmm shape (slice 121), four simdgroup-matrix simdgroups a
     * threadgroup (128 threads, 8 heads), split-K parts + merge; window-only rows (ratio 0) run the
     * same kernel over the window. */
    if (small && q->shape[0] < 64 && (H % 8) == 0 && (!lf8 || (args.cslot & 15) == 0)) {
        if (g_pipe_dec_sgmm) {
            const uint64_t groups = (uint64_t)q->shape[0] * (uint64_t)(H / 8);
            if (groups > UINT32_MAX || H > INT32_MAX / 4) return RAD_E_SHAPE;
            int splits = attn_dec_splits(q->shape[0], H);
            if (splits < 2 && o_rot > 0) splits = 2;
            const int64_t need = (int64_t)q->shape[0] * splits * H * 514 * (int64_t)sizeof(float);
            if (splits > 1 && (!g_pipe_dec_merge || !a->scratch || a->scratch_bytes < need ||
                               !mspan(a->scratch, need, &bufs[11], &offs[11],
                                      "attn_sparse_sink parts"))) {
                if (o_rot > 0) return RAD_E_SCRATCH;
                splits = 1;
            }
            if (splits == 1) { bufs[11] = bufs[0]; offs[11] = offs[0]; }
            args.splits = splits;
            const bool fuse = (o_rot > 0 || (dec_fuse_on() && dec_fuse2_on())) && splits > 1;
            if (fuse) {
                void* cnt = mix_cnt_buf(s, 2L * (long)groups);
                if (!cnt) return RAD_E_NOMEM;
                bufs[13] = cnt; offs[13] = 0;
                args.fuse = 1;
            } else {
                bufs[13] = bufs[0]; offs[13] = bufs[0] ? offs[0] : 0;
            }
            if (o_rot > 0) {
                if (!mslice_t(cs_rt, &bufs[12], &offs[12], "attn_sparse_sink cs")) return RAD_E_STRIDE;
            } else {
                bufs[12] = bufs[0]; offs[12] = bufs[0] ? offs[0] : 0;
            }
            const int rc = rad_metal_dispatch(s, (__bridge void*)g_pipe_dec_sgmm, bufs, offs, 15,
                                              &args, sizeof args, (uint32_t)groups,
                                              (uint32_t)splits, 128, 1);
            if (rc < 0) {
                std::fprintf(stderr, "[libr4d metal] attn_sparse_sink: launch %s", rad_strerror(rc));
                return rc;
            }
            if (splits > 1 && !fuse) {
                void* mb[3] = { bufs[11], bufs[9], bufs[10] };
                int64_t mo[3] = { offs[11], offs[9], offs[10] };
                const int mr = rad_metal_dispatch(s, (__bridge void*)g_pipe_dec_merge, mb, mo, 3,
                                                  &args, sizeof args, (uint32_t)(H * 4),
                                                  (uint32_t)q->shape[0], 32, 1);
                if (mr < 0) {
                    std::fprintf(stderr, "[libr4d metal] attn_sparse_sink: launch %s",
                                 rad_strerror(mr));
                    return mr;
                }
            }
            return rc;
        }
    }
    id<MTLComputePipelineState> pn = lf8 ? g_pipe_nax_lf8 : g_pipe_nax_bf;
    if (lf8 && !attn_kc_on() && g_pipe_nax_lf8_old) pn = g_pipe_nax_lf8_old;
    if (small && pn && q->shape[0] >= 64 && (H % 16) == 0) {
        /* Slice 136: pre-widen the selected compressed entries to bf16 into a per-call buffer of
         * one entry a block-table column (ncbt is this call's bound, S == 1; see attn_kw_buf). */
        if (lf8 && attn_kc_on() && attn_kw_on() && g_pipe_nax_lf8_w && g_pipe_widen_lf8 &&
            S == 1 && args.cbs == args.ratio && args.ncbt > 0 && args.ncbt < INT_MAX) {
            const long nkw = (long)args.ncbt;
            if (void* kwb = attn_kw_buf(s, nkw * 1024L)) {
                void* wb[3] = { bufs[4], bufs[5], kwb };
                int64_t wo[3] = { offs[4], offs[5], 0 };
                const int wr = rad_metal_dispatch(s, (__bridge void*)g_pipe_widen_lf8, wb, wo, 3,
                                                  &args, sizeof args, (uint32_t)nkw, 1, 128, 1);
                if (wr < 0) {
                    std::fprintf(stderr, "[libr4d metal] attn_sparse_sink: widen launch %s",
                                 rad_strerror(wr));
                    std::fputc('\n', stderr);
                    return wr;
                }
                void* b12[12];
                int64_t o12[12];
                for (int i = 0; i < 11; ++i) { b12[i] = bufs[i]; o12[i] = offs[i]; }
                b12[11] = kwb; o12[11] = 0;
                /* Slice 147: single-pass PV kernel when the knob and pipeline are there; off runs
                 * the slice-136 base kernel (old partial layout + p1+p2 PV, exact base numerics). */
                id<MTLComputePipelineState> pw = g_pipe_nax_lf8_w;
                const char* pwn = "ds_attn_sparse_sink_nax_lf8_w";
                if (attn_ws_on() && g_pipe_nax_lf8_ws) {
                    pw = g_pipe_nax_lf8_ws; pwn = "ds_attn_sparse_sink_nax_lf8_ws";
                    if (!attn_k32_on() && g_pipe_nax_lf8_ws16) {
                        pw = g_pipe_nax_lf8_ws16; pwn = "ds_attn_sparse_sink_nax_lf8_ws16";
                    }
                } else if (!attn_ws_on() && g_pipe_nax_lf8_wb) {
                    pw = g_pipe_nax_lf8_wb; pwn = "ds_attn_sparse_sink_nax_lf8_wb";
                }
                if (r4d_trace_on())
                    std::fprintf(stderr, "[libr4d metal] attn_sparse_sink: %s grid=%u x %u tg=128 (widen %ld)\n",
                                 pwn, (unsigned)(H / 16), (unsigned)q->shape[0], nkw);
                const int rc = rad_metal_dispatch(s, (__bridge void*)pw, b12, o12, 12,
                                                  &args, sizeof args, (uint32_t)(H / 16),
                                                  (uint32_t)q->shape[0], 128, 1);
                if (rc < 0) std::fprintf(stderr, "[libr4d metal] attn_sparse_sink: launch %s",
                                         rad_strerror(rc));
                return rc;
            }
        }
        const int rc = rad_metal_dispatch(s, (__bridge void*)pn, bufs, offs, 11, &args,
                                          sizeof args, (uint32_t)(H / 16),
                                          (uint32_t)q->shape[0], 128, 1);
        if (rc < 0) std::fprintf(stderr, "[libr4d metal] attn_sparse_sink: launch %s",
                                 rad_strerror(rc));
        return rc;
    }
    /* Prefill rows (M >= 64): 8 heads per threadgroup share one KV read per key (slice 93). */
    if (small && q->shape[0] >= 64 && (H % 8) == 0 && args.nk <= 640) {
        const uint64_t g8 = (uint64_t)q->shape[0] * (uint64_t)(H / 8);
        if (g8 <= UINT32_MAX)
            return mrun(P_ATTN_MH8, "attn_sparse_sink", s, bufs, offs, 11, &args, sizeof args,
                        true, (uint32_t)g8, 1, 640);
    }
    /* Prefill rows (M >= 8): 4 heads per threadgroup share one KV read per key (slice 90). */
    const bool mh = small && (H % 4) == 0 && q->shape[0] >= 2;
    const uint64_t groups = (uint64_t)q->shape[0] * (uint64_t)(mh ? H / 4 : H);
    if (groups > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(mh ? P_ATTN_MH : (small ? P_ATTN_S : P_ATTN), "attn_sparse_sink", s, bufs, offs,
                11, &args, sizeof args, true, (uint32_t)groups, 1, small ? 640 : 512);
}

/* ---------------------------------------------------------------- rope_rows */
static int rope_launch(const RadTensor* x, const RadTensor* cs, const RadTensor* pos,
                       int64_t xp, int64_t cp, int64_t cst, int64_t ps, int64_t M,
                       int64_t tab_rows, int hd, int hrot, int off, int pairs, int gptj,
                       float sign, RadStream s, const char* who) {
    void* bufs[4] = {nullptr, nullptr, nullptr, nullptr};
    int64_t offs[4] = {0, 0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], who) || !mslice_t(cs, &bufs[1], &offs[1], who) ||
        !mslice_t(pos, &bufs[2], &offs[2], who))
        return RAD_E_STRIDE;
    RopeA args{};
    args.xp = xp; args.cp = cp; args.cst = cst; args.ps = ps; args.M = M;
    args.tab_rows = tab_rows; args.hd = hd; args.hrot = hrot; args.off = off;
    args.pairs = pairs; args.gptj = gptj; args.sign = sign;
    return mrun(P_ROPE, who, s, bufs, offs, 3, &args, sizeof args, false,
                (uint32_t)pairs, (uint32_t)M, 32);
}

int rope_rows_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3 || !a->t) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *cs = r4d_opt(a, 1), *pos = r4d_opt(a, 2);
    if (!x || !cs || !pos) return RAD_E_INVAL;
    const long long nh = r4d_geti_or(a, "n_head", 0), hd = r4d_geti_or(a, "head_dim", 0);
    const long long rot = r4d_geti_or(a, "rot", 0), off = r4d_geti_or(a, "off", -1);
    const long long inv = r4d_geti_or(a, "inverse", -1);
    const char* mode = r4d_gets(a, "mode");
    if (!mode) return RAD_E_UNSUPPORTED;
    const bool gptj = !std::strcmp(mode, "gptj");
    if (!gptj && std::strcmp(mode, "neox")) return RAD_E_UNSUPPORTED;
    if (nh < 1 || hd < 2 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd ||
        (inv != 0 && inv != 1) || nh * hd > INT_MAX)
        return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 || cs->dtype != RAD_F32 || pos->dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (x->rank != 2 || x->shape[0] < 1) return RAD_E_SHAPE;
    const long long M = x->shape[0];
    const long long ps = lin_step_elem(pos);
    if (!is_mat(x, RAD_BF16, M, nh * hd) || cs->rank != 2 || cs->shape[1] != rot ||
        rad_tensor_numel(pos) != M || ps < 0)
        return RAD_E_SHAPE;
    const long half = rot / 2, pairs = nh * half;
    return rope_launch(x, cs, pos, x->stride[0], cs->stride[0], cs->stride[1], ps, M,
                       cs->shape[0], (int)hd, (int)half, (int)off, (int)pairs, gptj ? 1 : 0,
                       inv ? -1.0f : 1.0f, s, "ds41_rope_rows");
}

/* ---------------------------------------------------------------- softmax_pool */
int softmax_pool_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2 || !a->t) return RAD_E_INVAL;
    const RadTensor *st = r4d_opt(a, 0), *out = r4d_opt(a, 1);
    const RadTensor* page = (a->n_t > 2 && a->t[2].data) ? &a->t[2] : nullptr;
    if (!st || !out) return RAD_E_INVAL;
    const long long n = r4d_geti_or(a, "n", 0), ratio = r4d_geti_or(a, "ratio", 0);
    if (n < 1 || n > INT_MAX / 2 || ratio < 1 || ratio > 64 || st->rank != 2 ||
        out->rank != 2 || out->shape[0] < 1 || out->shape[1] != n ||
        st->shape[0] != out->shape[0] * ratio || st->shape[1] != 2 * n ||
        (page && rad_tensor_numel(page) < out->shape[0]))
        return RAD_E_SHAPE;
    if (st->dtype != RAD_F32 || out->dtype != RAD_BF16 || (page && page->dtype != RAD_I32))
        return RAD_E_DTYPE;
    const long long W = out->shape[0];
    long long pgs = 0;
    if (!is_mat(st, RAD_F32, W * ratio, 2 * n) || !is_mat(out, RAD_BF16, W, n) ||
        (page && (pgs = lin_step_elem(page)) < 0))
        return RAD_E_SHAPE;
    void* bufs[4] = {nullptr, nullptr, nullptr, nullptr};
    int64_t offs[4] = {0, 0, 0, 0};
    if (!mslice_t(st, &bufs[0], &offs[0], "softmax_pool stage") ||
        !mslice_t(out, &bufs[1], &offs[1], "softmax_pool out"))
        return RAD_E_STRIDE;
    bufs[2] = bufs[0]; offs[2] = offs[0];
    if (page && !mslice_t(page, &bufs[2], &offs[2], "softmax_pool page")) return RAD_E_STRIDE;
    PoolA args{};
    args.sp = st->stride[0]; args.op = out->stride[0]; args.pgs = pgs;
    args.n = (int32_t)n; args.ratio = (int32_t)ratio; args.W = (int32_t)W;
    args.has_page = page ? 1 : 0;
    return mrun(P_POOL, "softmax_pool", s, bufs, offs, 3, &args, sizeof args, false,
                (uint32_t)n, (uint32_t)W, 32);
}

/* ---------------------------------------------------------------- mhc_mix */
bool mix_params(const RadArgs* a, long long* n, long long* hc, long long* iters, float* eps,
                float* heps) {
    *n = r4d_geti_or(a, "n", 0);
    *hc = r4d_geti_or(a, "hc", 0);
    *iters = r4d_geti_or(a, "iterations", 0);
    *eps = (float)r4d_getf(a, "eps", 0);
    *heps = (float)r4d_getf(a, "hc_eps", 0);
    return *n > 0 && *hc >= 2 && *hc <= 8 && *iters >= 1 && *iters <= 256 &&
           *hc * *n <= (1L << 30) && std::isfinite(*eps) && std::isfinite(*heps) && *eps > 0 &&
           *heps >= 0;
}

int mhc_mix_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    long long n, hc, iters;
    float eps, heps;
    if (!mix_params(a, &n, &hc, &iters, &eps, &heps)) return RAD_E_SHAPE;
    const RadTensor *h = r4d_opt(a, 0), *fn = r4d_opt(a, 1), *sc = r4d_opt(a, 2),
                    *bs = r4d_opt(a, 3), *pre = r4d_opt(a, 4), *post = r4d_opt(a, 5),
                    *comb = r4d_opt(a, 6);
    if (!h || !fn || !sc || !bs || !pre || !post || !comb) return RAD_E_INVAL;
    const long long width = hc * n, mix = hc * (hc + 2);
    if (h->rank != 2 || h->shape[0] < 1) return RAD_E_SHAPE;
    const long long rows = h->shape[0];
    if (h->dtype != RAD_BF16 || fn->dtype != RAD_F32 || sc->dtype != RAD_F32 ||
        bs->dtype != RAD_F32 || pre->dtype != RAD_F32 || post->dtype != RAD_F32 ||
        comb->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (!is_mat(h, RAD_BF16, rows, width) || !is_mat(fn, RAD_F32, mix, width) ||
        sc->rank != 1 || sc->shape[0] != 3 || bs->rank != 1 || bs->shape[0] != mix ||
        !is_mat_s(pre, RAD_F32, rows, hc) || !is_mat_s(post, RAD_F32, rows, hc) ||
        !is_mat_s(comb, RAD_F32, rows, hc * hc))
        return RAD_E_SHAPE;
    void* bufs[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (!mslice_t(h, &bufs[0], &offs[0], "mhc_mix h") ||
        !mslice_t(fn, &bufs[1], &offs[1], "mhc_mix fn") ||
        !mslice_t(sc, &bufs[2], &offs[2], "mhc_mix scale") ||
        !mslice_t(bs, &bufs[3], &offs[3], "mhc_mix base") ||
        !mslice_t(pre, &bufs[4], &offs[4], "mhc_mix pre") ||
        !mslice_t(post, &bufs[5], &offs[5], "mhc_mix post") ||
        !mslice_t(comb, &bufs[6], &offs[6], "mhc_mix comb"))
        return RAD_E_STRIDE;
    MixA args{};
    args.hp = h->stride[0]; args.fp = fn->stride[0]; args.sst = sc->stride[0];
    args.bst = bs->stride[0]; args.prp = pre->stride[0]; args.prs = pre->stride[1];
    args.pop = post->stride[0]; args.pos = post->stride[1]; args.cp = comb->stride[0];
    args.cs = comb->stride[1]; args.rows = rows;
    args.width = (int32_t)width; args.hc = (int32_t)hc; args.iters = (int32_t)iters;
    args.eps = eps; args.heps = heps;
    const int64_t split_need = rows * 8 * (mix + 1) * 4;
    /* Split arm engages iff the caller passes a->scratch with scratch_bytes >= split_need and it
     * resolves to a Metal buffer via mspan; otherwise the fused single-launch kernel below runs. */
    if (a->scratch && a->scratch_bytes >= split_need &&
        mspan(a->scratch, split_need, &bufs[7], &offs[7], "mhc_mix scratch")) {
        if (dec_fuse_on() && hc <= 4 && rows <= 16 && width > 1024) {
            if (void* cnt = mix_cnt_buf(s, rows)) {
                void* qb[9] = {bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6],
                               bufs[7], cnt};
                int64_t qo[9] = {offs[0], offs[1], offs[2], offs[3], offs[4], offs[5], offs[6],
                                 offs[7], 0};
                return mrun(P_MIX_QF, "mhc_mix", s, qb, qo, 9, &args, sizeof args, true,
                            (uint32_t)(rows * 8 * (mix + 1)), 1, 32);
            }
        }
        void* pb[3] = {bufs[0], bufs[1], bufs[7]};
        int64_t po[3] = {offs[0], offs[1], offs[7]};
        const bool qsplit = rows <= 16 && width > 1024;
        int rc = mrun(qsplit ? P_MIX_PART_Q : P_MIX_PART, "mhc_mix", s, pb, po, 3, &args, sizeof args, true,
                      (uint32_t)(qsplit ? rows * 8 * (mix + 1) : rows * 8), 1, 32);
        if (rc != RAD_OK) return rc;
        void* fb[6] = {bufs[7], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6]};
        int64_t fo[6] = {offs[7], offs[2], offs[3], offs[4], offs[5], offs[6]};
        return mrun(P_MIX_FIN, "mhc_mix", s, fb, fo, 6, &args, sizeof args, true,
                    (uint32_t)rows, 1, 128);
    }
    if (rows >= 2)
        return mrun(P_MIX2, "mhc_mix", s, bufs, offs, 7, &args, sizeof args, true,
                    (uint32_t)((rows + 1) / 2), 1, 256);
    return mrun(P_MIX, "mhc_mix", s, bufs, offs, 7, &args, sizeof args, true,
                (uint32_t)rows, 1, 256);
}

/* ---------------------------------------------------------------- mhc_collapse */
static int collapse_launch(const RadTensor* h, const RadTensor* pre, const RadTensor* x,
                           int64_t hp, int64_t pp, int64_t ps, int64_t xp, int64_t rows,
                           int n, int hc, RadStream s, const char* who) {
    void* bufs[4] = {nullptr, nullptr, nullptr, nullptr};
    int64_t offs[4] = {0, 0, 0, 0};
    if (!mslice_t(h, &bufs[0], &offs[0], who) || !mslice_t(pre, &bufs[1], &offs[1], who) ||
        !mslice_t(x, &bufs[2], &offs[2], who))
        return RAD_E_STRIDE;
    CollapseA args{};
    args.hp = hp; args.pp = pp; args.ps = ps; args.xp = xp; args.rows = rows;
    args.n = n; args.hc = hc;
    return mrun(P_COLLAPSE, who, s, bufs, offs, 3, &args, sizeof args, false,
                (uint32_t)n, (uint32_t)rows, 32);
}

int mhc_collapse_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const long long n = r4d_geti_or(a, "n", 0), hc = r4d_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8 || hc * n > INT_MAX) return RAD_E_SHAPE;
    const RadTensor *h = r4d_opt(a, 0), *pre = r4d_opt(a, 1), *x = r4d_opt(a, 2);
    if (!h || !pre || !x) return RAD_E_INVAL;
    if (h->rank != 2 || h->shape[0] < 1) return RAD_E_SHAPE;
    const long long rows = h->shape[0];
    if (h->dtype != RAD_BF16 || pre->dtype != RAD_F32 || x->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (!is_mat(h, RAD_BF16, rows, hc * n) || !is_mat_s(pre, RAD_F32, rows, hc) ||
        !is_mat(x, RAD_BF16, rows, n))
        return RAD_E_SHAPE;
    return collapse_launch(h, pre, x, h->stride[0], pre->stride[0], pre->stride[1],
                           x->stride[0], rows, (int)n, (int)hc, s, "mhc_collapse");
}

/* ---------------------------------------------------------------- internal norm/quant */
static int norm_launch(const RadTensor* x, const RadTensor* w, const RadTensor* y,
                       int64_t x_ld, int64_t y_ld, int64_t n, int64_t rows, bool wf32,
                       float eps, float wadd, float mult, RadStream s, const char* who) {
    void* bufs[4] = {nullptr, nullptr, nullptr, nullptr};
    int64_t offs[4] = {0, 0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], who) || !mslice_t(w, &bufs[1], &offs[1], who) ||
        !mslice_t(y, &bufs[2], &offs[2], who))
        return RAD_E_STRIDE;
    NormA args{};
    args.x_ld = x_ld; args.y_ld = y_ld; args.n = n; args.M = rows;
    args.wf32 = wf32 ? 1 : 0; args.eps = eps; args.wadd = wadd; args.mult = mult;
    return mrun(P_NORM, who, s, bufs, offs, 3, &args, sizeof args, true,
                (uint32_t)rows, 1, 256);
}

static int quant_launch(const RadTensor* x, int64_t xp, int64_t rows, int64_t n, int64_t block,
                        int fmt, int sc, RadStream s, const char* who) {
    void* bufs[2] = {nullptr, nullptr};
    int64_t offs[2] = {0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], who)) return RAD_E_STRIDE;
    QuantA args{};
    args.xp = xp; args.rows = rows; args.n = n; args.block = block;
    args.fmt = fmt; args.sc = sc;
    return mrun(P_QUANT, who, s, bufs, offs, 1, &args, sizeof args, true,
                (uint32_t)rows, 1, 256);
}

/* ---------------------------------------------------------------- rope arg parsing */
struct FzRope {
    int64_t cp, cst, ps, tab_rows;
    int hd, half, off, pairs, gptj;
    float sign;
};

static int fz_rope_args(const RadArgs* a, const RadTensor* x, const RadTensor* cs,
                        const RadTensor* pos, int64_t M, FzRope* r) {
    const long long nh = r4d_geti_or(a, "n_head", 0), hd = r4d_geti_or(a, "head_dim", 0);
    const long long rot = r4d_geti_or(a, "rot", 0), off = r4d_geti_or(a, "off", -1);
    const long long inv = r4d_geti_or(a, "inverse", -1);
    const char* mode = r4d_gets(a, "mode");
    if (!mode) return RAD_E_UNSUPPORTED;
    const bool gptj = !std::strcmp(mode, "gptj");
    if (!gptj && std::strcmp(mode, "neox")) return RAD_E_UNSUPPORTED;
    if (nh < 1 || hd < 2 || rot < 2 || (rot & 1) || off < 0 || off + rot > hd ||
        (inv != 0 && inv != 1) || nh * hd > INT_MAX)
        return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 || cs->dtype != RAD_F32 || pos->dtype != RAD_I32)
        return RAD_E_DTYPE;
    long long ps;
    if (!is_mat(x, RAD_BF16, M, nh * hd) || !cs->data || cs->rank != 2 ||
        cs->shape[1] != rot || rad_tensor_numel(pos) != M || (ps = lin_step_elem(pos)) < 0)
        return RAD_E_SHAPE;
    r->cp = cs->stride[0]; r->cst = cs->stride[1]; r->ps = ps;
    r->tab_rows = cs->shape[0]; r->hd = (int)hd; r->half = (int)(rot / 2);
    r->off = (int)off; r->pairs = (int)(nh * (rot / 2)); r->gptj = gptj ? 1 : 0;
    r->sign = inv ? -1.0f : 1.0f;
    return RAD_OK;
}

static bool fz_quant_fmt(const RadArgs* a, int* fmt, int* sc) {
    const char* fs = r4d_gets(a, "format");
    const char* ss = r4d_gets(a, "scale");
    if (!fs || !ss) return false;
    if (!std::strcmp(fs, "fp8_e4m3")) *fmt = 0;
    else if (!std::strcmp(fs, "fp4_e2m1")) *fmt = 1;
    else return false;
    if (!std::strcmp(ss, "ue8m0")) *sc = 0;
    else if (!std::strcmp(ss, "e4m3") && *fmt == 1) *sc = 1;
    else if (!std::strcmp(ss, "f32") && *fmt == 0) *sc = 2;
    else return false;
    return true;
}

/* ---------------------------------------------------------------- rmsnorm_rope_roundtrip */
int norm_rope_rt_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *y = r4d_opt(a, 2),
                    *cs = r4d_opt(a, 3), *pos = r4d_opt(a, 4);
    if (!x || !w || !y || !cs || !pos) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!r4d_contig(w)) return RAD_E_STRIDE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    const long long n = r4d_geti_or(a, "n", 0);
    if (n <= 0 || n > 16384 || rad_tensor_numel(w) < n) return RAD_E_SHAPE;
    long long M = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &M);
    if (x_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || M > INT_MAX) return RAD_E_SHAPE;
    FzRope r{};
    int rc = fz_rope_args(a, y, cs, pos, M, &r);
    if (rc != RAD_OK) return rc;
    if ((long long)r.hd * (r.pairs / r.half) != n) return RAD_E_SHAPE;
    const long long block = r4d_geti_or(a, "block", 0);
    int fmt, sc;
    if (!fz_quant_fmt(a, &fmt, &sc)) return RAD_E_UNSUPPORTED;
    if (block < 1 || n % block) return RAD_E_SHAPE;
    const float eps = (float)r4d_getf(a, "eps", 1e-6), wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    const bool wf32 = w->dtype == RAD_F32;
    const int64_t y_ld = y->stride[0];
    /* One launch for the chain when the geometry is the fused kernel's: one head (n == head_dim),
     * gptj pairs on adjacent lanes (even head_dim and off) and a 32-column quant block, one warp
     * per block. The fused kernel is the three launches' sums and stores byte for byte. */
    if (r.gptj && r.hd == n && (r.hd & 1) == 0 && (r.off & 1) == 0 && block == 32) {
        void* bufs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
        int64_t offs[5] = {0, 0, 0, 0, 0};
        if (!mslice_t(x, &bufs[0], &offs[0], "norm_rope_rt") ||
            !mslice_t(w, &bufs[1], &offs[1], "norm_rope_rt") ||
            !mslice_t(y, &bufs[2], &offs[2], "norm_rope_rt") ||
            !mslice_t(cs, &bufs[3], &offs[3], "norm_rope_rt") ||
            !mslice_t(pos, &bufs[4], &offs[4], "norm_rope_rt"))
            return RAD_E_STRIDE;
        NormRopeRtA na{};
        na.x_ld = x_ld; na.y_ld = y_ld; na.cp = r.cp; na.cst = r.cst; na.ps = r.ps;
        na.rows = M; na.tab_rows = r.tab_rows;
        na.hd = r.hd; na.hrot = r.half; na.off = r.off; na.n = (int)n;
        na.block = (int)block; na.fmt = fmt; na.sc = sc; na.wf32 = wf32 ? 1 : 0;
        na.eps = eps; na.wadd = wadd; na.mult = mult; na.sign = r.sign;
        return mrun(P_NRR, "norm_rope_rt", s, bufs, offs, 5, &na, sizeof na, true,
                    (uint32_t)M, 1, 256);
    }
    rc = norm_launch(x, w, y, x_ld, y_ld, n, M, wf32, eps, wadd, mult, s, "rmsnorm_rope_rt");
    if (rc != RAD_OK) return rc;
    rc = rope_launch(y, cs, pos, y_ld, r.cp, r.cst, r.ps, M, r.tab_rows, r.hd, r.half,
                     r.off, r.pairs, r.gptj, r.sign, s, "rmsnorm_rope_rt rope");
    if (rc != RAD_OK) return rc;
    return quant_launch(y, y_ld, M, n, block, fmt, sc, s, "rmsnorm_rope_rt quant");
}

/* ---------------------------------------------------------------- rmsnorm_rope_roundtrip_store */
/* rmsnorm_rope_roundtrip and kv_store_bf16 of the row it writes (first half k, second v) in one
 * launch: the fused kernel's band only (one head, gptj, even head_dim and off, block 32, cache
 * head_dim n/2). */
int norm_rope_store_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *y = r4d_opt(a, 2),
                    *cs = r4d_opt(a, 3), *pos = r4d_opt(a, 4), *sm = r4d_opt(a, 5),
                    *kv = r4d_opt(a, 6);
    if (!x || !w || !y || !cs || !pos || !sm || !kv) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16 || sm->dtype != RAD_I32 ||
        kv->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (!r4d_contig(w)) return RAD_E_STRIDE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    const long long n = r4d_geti_or(a, "n", 0);
    if (n <= 0 || n > 16384 || rad_tensor_numel(w) < n) return RAD_E_SHAPE;
    long long M = 0;
    const long long x_ld = r4d_rows_pitch(x, n, &M);
    if (x_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || M > INT_MAX) return RAD_E_SHAPE;
    FzRope r{};
    int rc = fz_rope_args(a, y, cs, pos, M, &r);
    if (rc != RAD_OK) return rc;
    if ((long long)r.hd * (r.pairs / r.half) != n) return RAD_E_SHAPE;
    const long long block = r4d_geti_or(a, "block", 0);
    int fmt, sc;
    if (!fz_quant_fmt(a, &fmt, &sc)) return RAD_E_UNSUPPORTED;
    if (block < 1 || n % block) return RAD_E_SHAPE;
    if (!(r.gptj && r.hd == n && (r.hd & 1) == 0 && (r.off & 1) == 0 && block == 32))
        return RAD_E_SHAPE;
    const long long bs = r4d_geti_or(a, "block_size", 0);
    if (kv->rank != 4 || kv->shape[1] != 1 || kv->shape[2] < 1 || kv->shape[2] > 65535 ||
        kv->shape[2] != bs || kv->shape[3] < n || kv->stride[3] != 1 || sm->rank != 1 ||
        rad_tensor_numel(sm) != M)
        return RAD_E_SHAPE;
    const float eps = (float)r4d_getf(a, "eps", 1e-6), wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    const bool wf32 = w->dtype == RAD_F32;
    void* bufs[7] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[7] = {0, 0, 0, 0, 0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "norm_rope_store") ||
        !mslice_t(w, &bufs[1], &offs[1], "norm_rope_store") ||
        !mslice_t(y, &bufs[2], &offs[2], "norm_rope_store") ||
        !mslice_t(cs, &bufs[3], &offs[3], "norm_rope_store") ||
        !mslice_t(pos, &bufs[4], &offs[4], "norm_rope_store") ||
        !mslice_t(sm, &bufs[5], &offs[5], "norm_rope_store") ||
        !mslice_t(kv, &bufs[6], &offs[6], "norm_rope_store"))
        return RAD_E_STRIDE;
    NormRopeStoreA na{};
    na.x_ld = x_ld; na.y_ld = y->stride[0]; na.cp = r.cp; na.cst = r.cst; na.ps = r.ps;
    na.rows = M; na.tab_rows = r.tab_rows;
    na.sb = kv->stride[0]; na.so = kv->stride[2]; na.sd = kv->stride[3];
    na.hd = r.hd; na.hrot = r.half; na.off = r.off; na.n = (int)n;
    na.block = (int)block; na.fmt = fmt; na.sc = sc; na.wf32 = wf32 ? 1 : 0;
    na.sblock = (int)kv->shape[2];
    na.eps = eps; na.wadd = wadd; na.mult = mult; na.sign = r.sign;
    return mrun(P_NRS, "norm_rope_store", s, bufs, offs, 7, &na, sizeof na, true,
                (uint32_t)M, 1, 256);
}

/* ---------------------------------------------------------------- rope_rows_roundtrip */
int rope_rows_rt_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *cs = r4d_opt(a, 1), *pos = r4d_opt(a, 2);
    if (!x || !cs || !pos) return RAD_E_INVAL;
    if (x->rank != 2 || x->shape[0] < 1) return RAD_E_SHAPE;
    const long long M = x->shape[0];
    FzRope r{};
    int rc = fz_rope_args(a, x, cs, pos, M, &r);
    if (rc != RAD_OK) return rc;
    const long long n = (long long)r.hd * (r.pairs / r.half);
    const long long block = r4d_geti_or(a, "block", 0);
    int fmt, sc;
    if (!fz_quant_fmt(a, &fmt, &sc)) return RAD_E_UNSUPPORTED;
    if (block < 1 || n % block) return RAD_E_SHAPE;
    const int64_t xp = x->stride[0];
    const bool lanes = r.gptj && !(r.hd & 1) && !(r.off & 1) &&
                       (block == 1 || block == 2 || block == 4 || block == 8 || block == 16 ||
                        block == 32);
    if (lanes) {
        void* bufs[3] = {nullptr, nullptr, nullptr};
        int64_t offs[3] = {0, 0, 0};
        if (!mslice_t(x, &bufs[0], &offs[0], "rope_rows_rt") ||
            !mslice_t(cs, &bufs[1], &offs[1], "rope_rows_rt") ||
            !mslice_t(pos, &bufs[2], &offs[2], "rope_rows_rt"))
            return RAD_E_STRIDE;
        RopeRtA args{};
        args.xp = xp; args.cp = r.cp; args.cst = r.cst; args.ps = r.ps;
        args.rows = M; args.tab_rows = r.tab_rows;
        args.gy = M < 65535 ? M : 65535;
        args.hd = r.hd; args.hrot = r.half; args.off = r.off; args.n = (int)n;
        args.block = (int)block; args.fmt = fmt; args.sc = sc; args.sign = r.sign;
        return mrun(P_ROPE_RT, "rope_rows_rt", s, bufs, offs, 3, &args, sizeof args, true,
                    (uint32_t)((n + 255) / 256), (uint32_t)args.gy, 256);
    }
    rc = rope_launch(x, cs, pos, xp, r.cp, r.cst, r.ps, M, r.tab_rows, r.hd, r.half,
                     r.off, r.pairs, r.gptj, r.sign, s, "rope_rows_rt rope");
    if (rc != RAD_OK) return rc;
    return quant_launch(x, xp, M, n, block, fmt, sc, s, "rope_rows_rt quant");
}

/* ---------------------------------------------------------------- mhc_collapse_rmsnorm */
int mhc_collapse_norm_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const long long n = r4d_geti_or(a, "n", 0), hc = r4d_geti_or(a, "hc", 0);
    if (n <= 0 || hc < 2 || hc > 8 || hc * n > INT_MAX) return RAD_E_SHAPE;
    const RadTensor *h = r4d_opt(a, 0), *pre = r4d_opt(a, 1), *x = r4d_opt(a, 2),
                    *w = r4d_opt(a, 3), *y = r4d_opt(a, 4);
    if (!h || !pre || !x || !w || !y) return RAD_E_INVAL;
    if (h->rank != 2 || h->shape[0] < 1) return RAD_E_SHAPE;
    const long long rows = h->shape[0];
    if (h->dtype != RAD_BF16 || pre->dtype != RAD_F32 || x->dtype != RAD_BF16 ||
        y->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (!is_mat(h, RAD_BF16, rows, hc * n) || !is_mat_s(pre, RAD_F32, rows, hc) ||
        !is_mat(x, RAD_BF16, rows, n))
        return RAD_E_SHAPE;
    if (!r4d_contig(w)) return RAD_E_STRIDE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (rad_tensor_numel(w) < n) return RAD_E_SHAPE;
    long long My = 0;
    const long long y_ld = r4d_rows_pitch(y, n, &My);
    if (y_ld < 0) return RAD_E_STRIDE;
    if (My < rows || rows > INT_MAX) return RAD_E_SHAPE;
    const float eps = (float)r4d_getf(a, "eps", 1e-6), wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    if (dec_fuse_on()) {
        void* bufs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
        int64_t offs[5] = {0, 0, 0, 0, 0};
        if (mslice_t(h, &bufs[0], &offs[0], "mhc_collapse_rmsnorm h") &&
            mslice_t(pre, &bufs[1], &offs[1], "mhc_collapse_rmsnorm pre") &&
            mslice_t(x, &bufs[2], &offs[2], "mhc_collapse_rmsnorm x") &&
            mslice_t(w, &bufs[3], &offs[3], "mhc_collapse_rmsnorm w") &&
            mslice_t(y, &bufs[4], &offs[4], "mhc_collapse_rmsnorm y")) {
            DsCollapseNormA ca{};
            ca.hp = h->stride[0]; ca.pp = pre->stride[0]; ca.ps = pre->stride[1];
            ca.xp = x->stride[0]; ca.y_ld = y_ld; ca.rows = rows;
            ca.n = (int)n; ca.hc = (int)hc; ca.wf32 = w->dtype == RAD_F32;
            ca.eps = eps; ca.wadd = wadd; ca.mult = mult;
            return mrun(P_CNORM, "mhc_collapse_rmsnorm", s, bufs, offs, 5, &ca, sizeof ca,
                        true, (uint32_t)rows, 1, 256);
        }
    }
    int rc = collapse_launch(h, pre, x, h->stride[0], pre->stride[0], pre->stride[1],
                             x->stride[0], rows, (int)n, (int)hc, s, "mhc_collapse_rmsnorm");
    if (rc != RAD_OK) return rc;
    return norm_launch(x, w, y, x->stride[0], y_ld, n, rows, w->dtype == RAD_F32, eps,
                       wadd, mult, s, "mhc_collapse_rmsnorm norm");
}

/* ---------------------------------------------------------------- mhc_post_collapse_rmsnorm */
int mhc_post_collapse_norm_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 9) return RAD_E_INVAL;
    const long long n = r4d_geti_or(a, "n", 0), hc = r4d_geti_or(a, "hc", 0);
    if (n <= 0 || n > 16384 || hc < 2 || hc > 8) return RAD_E_SHAPE;
    const RadTensor *xi = r4d_opt(a, 0), *h = r4d_opt(a, 1), *po = r4d_opt(a, 2),
                    *cb = r4d_opt(a, 3), *o = r4d_opt(a, 4), *pre = r4d_opt(a, 5),
                    *x = r4d_opt(a, 6), *w = r4d_opt(a, 7), *y = r4d_opt(a, 8);
    if (!xi || !h || !po || !cb || !o || !pre || !x || !w || !y) return RAD_E_INVAL;
    if (xi->rank != 2 || xi->shape[0] < 1 || xi->shape[0] > 65535) return RAD_E_SHAPE;
    const long long rows = xi->shape[0];
    if (xi->dtype != RAD_BF16 || h->dtype != RAD_BF16 || po->dtype != RAD_F32 ||
        cb->dtype != RAD_F32 || o->dtype != RAD_BF16 || pre->dtype != RAD_F32 ||
        x->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (!is_mat(xi, RAD_BF16, rows, n) || !is_mat(h, RAD_BF16, rows, hc * n) ||
        !is_mat(po, RAD_F32, rows, hc) || !is_mat(cb, RAD_F32, rows, hc * hc) ||
        !is_mat(o, RAD_BF16, rows, hc * n) || o->data == h->data ||
        !is_mat_s(pre, RAD_F32, rows, hc) || !is_mat(x, RAD_BF16, rows, n))
        return RAD_E_SHAPE;
    if (!r4d_contig(w)) return RAD_E_STRIDE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (rad_tensor_numel(w) < n) return RAD_E_SHAPE;
    long long My = 0;
    const long long y_ld = r4d_rows_pitch(y, n, &My);
    if (y_ld < 0) return RAD_E_STRIDE;
    if (My < rows) return RAD_E_SHAPE;
    const float eps = (float)r4d_getf(a, "eps", 1e-6), wadd = (float)r4d_getf(a, "wadd", 0.0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    if (a->n_t >= 15 && dec_fuse_on()) {
        const long long mix = hc * (hc + 2), width = hc * n;
        const RadTensor *pm = r4d_opt(a, 9), *pmo = r4d_opt(a, 10), *cmo = r4d_opt(a, 11),
                        *fn = r4d_opt(a, 12), *sc = r4d_opt(a, 13), *bs = r4d_opt(a, 14);
        const long long iters = r4d_geti_or(a, "iterations", 0);
        const float heps = (float)r4d_getf(a, "hc_eps", 0.0);
        if (pm && fn && sc && bs && iters >= 1 && iters <= 256 && std::isfinite(heps)) {
            if (pm->dtype != RAD_F32 || fn->dtype != RAD_F32 || sc->dtype != RAD_F32 ||
                bs->dtype != RAD_F32 || (pmo && pmo->dtype != RAD_F32) ||
                (cmo && cmo->dtype != RAD_F32))
                return RAD_E_DTYPE;
            if (!is_mat_s(pm, RAD_F32, rows, hc) || !is_mat(fn, RAD_F32, mix, width) ||
                sc->rank != 1 || sc->shape[0] != 3 || bs->rank != 1 || bs->shape[0] != mix ||
                (pmo && !is_mat_s(pmo, RAD_F32, rows, hc)) ||
                (cmo && !is_mat_s(cmo, RAD_F32, rows, hc * hc)))
                return RAD_E_SHAPE;
            /* the mix's outputs are pre_mix/post_mix/comb_mix (a caller without the optional
             * post_mix/comb_mix falls back to writing post/comb in place) */
            const RadTensor *po_out = pmo ? pmo : po, *cb_out = cmo ? cmo : cb;
            void* qb[15] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
            int64_t qo[15] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            if (mslice_t(xi, &qb[0], &qo[0], "pcn_mix xi") &&
                mslice_t(h, &qb[1], &qo[1], "pcn_mix h") &&
                mslice_t(po, &qb[2], &qo[2], "pcn_mix post") &&
                mslice_t(cb, &qb[3], &qo[3], "pcn_mix comb") &&
                mslice_t(o, &qb[4], &qo[4], "pcn_mix out") &&
                mslice_t(pre, &qb[5], &qo[5], "pcn_mix pre") &&
                mslice_t(x, &qb[6], &qo[6], "pcn_mix x") &&
                mslice_t(w, &qb[7], &qo[7], "pcn_mix w") &&
                mslice_t(y, &qb[8], &qo[8], "pcn_mix y") &&
                mslice_t(fn, &qb[9], &qo[9], "pcn_mix fn") &&
                mslice_t(sc, &qb[10], &qo[10], "pcn_mix scale") &&
                mslice_t(bs, &qb[11], &qo[11], "pcn_mix base") &&
                mslice_t(pm, &qb[12], &qo[12], "pcn_mix pre_mix") &&
                mslice_t(po_out, &qb[13], &qo[13], "pcn_mix post_mix") &&
                mslice_t(cb_out, &qb[14], &qo[14], "pcn_mix comb_mix")) {
                DsPostMixA ma{};
                ma.xp = xi->stride[0]; ma.hp = h->stride[0]; ma.ptp = po->stride[0];
                ma.cbp = cb->stride[0]; ma.op = o->stride[0]; ma.pp = pre->stride[0];
                ma.pst = pre->stride[1]; ma.x_ld = x->stride[0]; ma.y_ld = y_ld; ma.rows = rows;
                ma.fp = fn->stride[0]; ma.sst = sc->stride[0]; ma.bst = bs->stride[0];
                ma.prp2 = pm->stride[0]; ma.prs2 = pm->stride[1]; ma.pop = po_out->stride[0];
                ma.pos = po_out->stride[1]; ma.cp = cb_out->stride[0]; ma.cs = cb_out->stride[1];
                ma.n = (int)n; ma.hc = (int)hc; ma.wf32 = w->dtype == RAD_F32 ? 1 : 0;
                ma.iters = (int)iters; ma.eps = eps; ma.wadd = wadd; ma.mult = mult; ma.heps = heps;
                /* the qf kernel loads out as 32-bit atomics over bf16 pairs: even width and row
                 * stride and a 4-byte aligned base; odd shapes fall back to the single-TG pcn+mix. */
                if (rows <= 8 && hc <= 4 && (width & 1) == 0 && (o->stride[0] & 1) == 0 &&
                    (qo[4] & 3) == 0) {
                    const long Q = mix + 1;
                    if (void* cnt = mix_cnt_buf(s, (long)rows * (Q + 2))) {
                        void* nb[16];
                        int64_t no[16];
                        for (int i = 0; i < 13; ++i) { nb[i] = qb[i]; no[i] = qo[i]; }
                        nb[13] = cnt; no[13] = 0;
                        nb[14] = qb[13]; no[14] = qo[13];
                        nb[15] = qb[14]; no[15] = qo[14];
                        /* Slice 161: 512-thread qf fold, two q's a TG (wider warp partials,
                         * 4-column unroll). Rollback RADIANCE_MHC_FOLD_WIDE=0 keeps the
                         * 256-thread single-q kernel. */
                        static const bool fold_wide = [] {
                            const char* e = std::getenv("RADIANCE_MHC_FOLD_WIDE");
                            return !(e && e[0] == '0' && e[1] == 0);
                        }();
                        /* Slice 175: split-pcn fold (4 slices a row, scratch STRIDE Q+9).
                         * Rollback RADIANCE_FOLD_SPLITPCN=0 keeps the base fold. */
                        static const bool fold_splitpcn = [] {
                            const char* e = std::getenv("RADIANCE_FOLD_SPLITPCN");
                            return !(e && e[0] == '0' && e[1] == 0);
                        }();
                        if (fold_wide && fold_splitpcn && metal_pipe(P_PCN_MIX_QFS4)) {
                            const long nq = (Q + 1) / 2;
                            void* sb = mix_cnt_buf(s, (long)rows * (Q + 9));
                            if (sb) {
                                nb[13] = sb; no[13] = 0;
                                return mrun(P_PCN_MIX_QFS4, "mhc_post_collapse_rmsnorm", s, nb, no,
                                            16, &ma, sizeof ma, true,
                                            (uint32_t)(rows * 4 + rows * nq), 1, 512);
                            }
                        }
                        if (fold_wide && metal_pipe(P_PCN_MIX_QFW)) {
                            const long nq = (Q + 1) / 2;
                            return mrun(P_PCN_MIX_QFW, "mhc_post_collapse_rmsnorm", s, nb, no, 16,
                                        &ma, sizeof ma, true, (uint32_t)(rows * (1 + nq)), 1, 512);
                        }
                        return mrun(P_PCN_MIX_QF, "mhc_post_collapse_rmsnorm", s, nb, no, 16, &ma,
                                    sizeof ma, true, (uint32_t)(rows * (Q + 1)), 1, 256);
                    }
                }
                if (rows > 8) {
                    /* Wide rows: the atomic-load fold is for the decode band; run the old pcn then
                     * the split part/fin mix (same arithmetic) and skip the fold's prefill cost. */
                    PostNormA wpa{};
                    wpa.xp = xi->stride[0]; wpa.hp = h->stride[0]; wpa.ptp = po->stride[0];
                    wpa.cbp = cb->stride[0]; wpa.op = o->stride[0]; wpa.pp = pre->stride[0];
                    wpa.pst = pre->stride[1]; wpa.x_ld = x->stride[0]; wpa.y_ld = y_ld;
                    wpa.rows = rows; wpa.n = (int)n; wpa.hc = (int)hc;
                    wpa.wf32 = w->dtype == RAD_F32 ? 1 : 0;
                    wpa.eps = eps; wpa.wadd = wadd; wpa.mult = mult;
                    int rc = mrun(P_POSTN, "mhc_post_collapse_rmsnorm", s, qb, qo, 9, &wpa,
                                  sizeof wpa, true, (uint32_t)rows, 1, 256);
                    if (rc != RAD_OK) return rc;
                    const long need = (long)rows * 8 * (mix + 1) * 4;
                    void* sbuf = nullptr;
                    int64_t soff = 0;
                    if (!(a->scratch && a->scratch_bytes >= need &&
                          mspan(a->scratch, need, &sbuf, &soff, "pcn_mix scratch"))) {
                        sbuf = mix_scr_buf(s, need);
                        soff = 0;
                    }
                    if (!sbuf) return RAD_E_DEVICE;
                    MixA mi{};
                    mi.hp = o->stride[0]; mi.fp = fn->stride[0]; mi.sst = sc->stride[0];
                    mi.bst = bs->stride[0]; mi.prp = pm->stride[0]; mi.prs = pm->stride[1];
                    mi.pop = po_out->stride[0]; mi.pos = po_out->stride[1];
                    mi.cp = cb_out->stride[0]; mi.cs = cb_out->stride[1];
                    mi.rows = rows; mi.width = (int32_t)width;
                    mi.hc = (int32_t)hc; mi.iters = (int32_t)iters; mi.eps = eps; mi.heps = heps;
                    /* Slice 160: the wide-row mix takes the 2-rows-per-threadgroup kernel (fn is
                     * loaded once for two rows, same lane chains/wave order -> bit-equal), instead
                     * of 8 warps per row re-reading fn for every row. Rollback RADIANCE_MHC_WIDE_R2=0. */
                    static const bool mhc_wide_r2 = [] {
                        const char* e = std::getenv("RADIANCE_MHC_WIDE_R2");
                        return !(e && e[0] == '0' && e[1] == 0);
                    }();
                    if (mhc_wide_r2) {
                        void* rb[7] = {qb[4], qb[9], qb[10], qb[11], qb[12], qb[13], qb[14]};
                        int64_t roff[7] = {qo[4], qo[9], qo[10], qo[11], qo[12], qo[13], qo[14]};
                        return mrun(P_MIX2, "mhc_post_collapse_rmsnorm", s, rb, roff, 7, &mi,
                                    sizeof mi, true, (uint32_t)((rows + 1) / 2), 1, 256);
                    }
                    void* pb[3] = {qb[4], qb[9], sbuf};
                    int64_t poff[3] = {qo[4], qo[9], soff};
                    rc = mrun(P_MIX_PART, "mhc_post_collapse_rmsnorm", s, pb, poff, 3, &mi,
                              sizeof mi, true, (uint32_t)(rows * 8), 1, 32);
                    if (rc != RAD_OK) return rc;
                    void* fb[6] = {sbuf, qb[10], qb[11], qb[12], qb[13], qb[14]};
                    int64_t foff[6] = {soff, qo[10], qo[11], qo[12], qo[13], qo[14]};
                    return mrun(P_MIX_FIN, "mhc_post_collapse_rmsnorm", s, fb, foff, 6, &mi,
                                sizeof mi, true, (uint32_t)rows, 1, 128);
                }
                return mrun(P_PCN_MIX, "mhc_post_collapse_rmsnorm", s, qb, qo, 15, &ma, sizeof ma,
                            true, (uint32_t)rows, 1, 256);
            }
        }
    }
    void* bufs[9] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (!mslice_t(xi, &bufs[0], &offs[0], "mhc_post_collapse_rmsnorm xi") ||
        !mslice_t(h, &bufs[1], &offs[1], "mhc_post_collapse_rmsnorm h") ||
        !mslice_t(po, &bufs[2], &offs[2], "mhc_post_collapse_rmsnorm post") ||
        !mslice_t(cb, &bufs[3], &offs[3], "mhc_post_collapse_rmsnorm comb") ||
        !mslice_t(o, &bufs[4], &offs[4], "mhc_post_collapse_rmsnorm out") ||
        !mslice_t(pre, &bufs[5], &offs[5], "mhc_post_collapse_rmsnorm pre") ||
        !mslice_t(x, &bufs[6], &offs[6], "mhc_post_collapse_rmsnorm x") ||
        !mslice_t(w, &bufs[7], &offs[7], "mhc_post_collapse_rmsnorm w") ||
        !mslice_t(y, &bufs[8], &offs[8], "mhc_post_collapse_rmsnorm y"))
        return RAD_E_STRIDE;
    PostNormA pa{};
    pa.xp = xi->stride[0]; pa.hp = h->stride[0]; pa.ptp = po->stride[0];
    pa.cbp = cb->stride[0]; pa.op = o->stride[0];
    pa.pp = pre->stride[0]; pa.pst = pre->stride[1]; pa.x_ld = x->stride[0];
    pa.y_ld = y_ld; pa.rows = rows;
    pa.n = (int)n; pa.hc = (int)hc; pa.wf32 = w->dtype == RAD_F32 ? 1 : 0;
    pa.eps = eps; pa.wadd = wadd; pa.mult = mult;
    return mrun(P_POSTN, "mhc_post_collapse_rmsnorm", s, bufs, offs, 9, &pa, sizeof pa,
                true, (uint32_t)rows, 1, 256);
}

/* ---------------------------------------------------------------- dspark_walk_step */
static int64_t wk_u64_plane(const RadTensor* t, int64_t rows, int64_t width) {
    if (!t || !t->data || t->dtype != RAD_F32 || t->rank != 2) return -1;
    if (t->shape[0] < rows || t->shape[1] < 2 * width) return -1;
    const long long p = r4d_row_pitch(t);
    if (p < 2 * width || (p & 1) || ((uintptr_t)t->data & 7)) return -1;
    return p / 2;
}

int walk_step_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 7) return RAD_E_INVAL;
    const RadTensor *logits = r4d_opt(a, 0), *anchor = r4d_opt(a, 1), *prev = r4d_opt(a, 2),
                    *pred = r4d_opt(a, 3), *succ = r4d_opt(a, 4), *keys = r4d_opt(a, 5),
                    *tokens = r4d_opt(a, 6), *mm_r = r4d_opt(a, 7), *mm_t = r4d_opt(a, 8);
    if (!logits || !anchor || !pred || !succ || !tokens ||
        ((mm_r == nullptr) != (mm_t == nullptr)))
        return RAD_E_INVAL;
    if (mm_r) {
        auto mm_ok = [](const RadTensor* t) {
            return (t->dtype == RAD_F32 || t->dtype == RAD_BF16) && r4d_contig(t) &&
                   rad_tensor_numel(t) >= 4;
        };
        if (!mm_ok(mm_r) || !mm_ok(mm_t)) return RAD_E_SHAPE;
    }
    const long long step = r4d_geti_or(a, "step", -1), steps = r4d_geti_or(a, "steps", 0);
    const long long R = r4d_geti_or(a, "rank", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const long long N = r4d_geti_or(a, "N", 0), voff = r4d_geti_or(a, "vocab_off", 0);
    const long long world = r4d_geti_or(a, "world", 1);
    const long long astride = r4d_geti_or(a, "anchor_stride", 1);
    const long long form = r4d_geti_or(a, "form", 0);
    const long long succ_sharded = r4d_geti_or(a, "succ_sharded", 0);
    if (form < 0 || form > 1 || succ_sharded < 0 || succ_sharded > 1) return RAD_E_INVAL;
    if (steps < 1 || steps > INT_MAX || step < 0 || step > steps || R < 32 || R > 512 ||
        R % 32 || V < 1 || V > INT_MAX - 1 || N < 0 || voff < 0 || voff + N > V ||
        world < 1 || world > 64 || astride < 1)
        return RAD_E_INVAL;
    if (tokens->dtype != RAD_I32 || tokens->rank != 2 || tokens->shape[1] < steps)
        return RAD_E_SHAPE;
    const long long S = tokens->shape[0], tpitch = r4d_row_pitch(tokens);
    if (S < 1 || S > INT_MAX / steps || tpitch < steps) return RAD_E_SHAPE;
    if (anchor->dtype != RAD_I32 || !r4d_contig(anchor) ||
        rad_tensor_numel(anchor) < (S - 1) * astride + 1)
        return RAD_E_SHAPE;
    const long long succ_rows = succ_sharded ? N : V;
    if (pred->dtype != RAD_BF16 || succ->dtype != RAD_BF16 || !r4d_contig(pred) ||
        !r4d_contig(succ) || rad_tensor_numel(pred) < V * R ||
        rad_tensor_numel(succ) < succ_rows * R || ((uintptr_t)succ->data & 15))
        return RAD_E_SHAPE;
    const int succ_voff = succ_sharded ? 0 : (int)voff;
    long long ppitch = 0, kpitch = 0, lpitch = 0;
    if (step > 0 && (ppitch = wk_u64_plane(prev, S, 2 * world)) < 0) return RAD_E_SHAPE;
    if (step < steps) {
        if (!keys || (kpitch = wk_u64_plane(keys, S, 2)) < 0) return RAD_E_SHAPE;
        if (logits->dtype != RAD_F32 || logits->rank != 2 || logits->shape[0] < S * steps ||
            logits->shape[1] < N || (lpitch = r4d_row_pitch(logits)) < N || lpitch < 1)
            return RAD_E_SHAPE;
    }
    const bool has_mm = mm_r != nullptr && step < steps;
    void* bufs[10] = {nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (!mslice_t(logits, &bufs[0], &offs[0], "walk logits") ||
        !mslice_t(anchor, &bufs[1], &offs[1], "walk anchor") ||
        !mslice_t(pred, &bufs[3], &offs[3], "walk pred") ||
        !mslice_t(succ, &bufs[4], &offs[4], "walk succ") ||
        !mslice_t(tokens, &bufs[6], &offs[6], "walk tokens"))
        return RAD_E_STRIDE;
    bufs[2] = bufs[0]; offs[2] = offs[0];
    if (prev && prev->data && !mslice_t(prev, &bufs[2], &offs[2], "walk prev")) return RAD_E_STRIDE;
    bufs[5] = bufs[0]; offs[5] = offs[0];
    if (keys && keys->data && !mslice_t(keys, &bufs[5], &offs[5], "walk keys")) return RAD_E_STRIDE;
    bufs[7] = bufs[0]; offs[7] = offs[0];
    bufs[8] = bufs[0]; offs[8] = offs[0];
    if (mm_r && !mslice_t(mm_r, &bufs[7], &offs[7], "walk mm_r")) return RAD_E_STRIDE;
    if (mm_t && !mslice_t(mm_t, &bufs[8], &offs[8], "walk mm_t")) return RAD_E_STRIDE;
    WalkA args{};
    args.lpitch = lpitch; args.astride = astride; args.ppitch = ppitch;
    args.kpitch = kpitch; args.tpitch = tpitch;
    args.S = (int)S; args.step = (int)step; args.steps = (int)steps; args.R = (int)R;
    args.V = (int)V; args.N = (int)N; args.voff = (int)voff; args.succ_voff = succ_voff;
    args.world = (int)world; args.has_mm = has_mm ? 1 : 0;
    args.mm_r_dt = mm_r ? (int)mm_r->dtype : 0;
    args.mm_t_dt = mm_t ? (int)mm_t->dtype : 0;
    return mrun(P_WALK, "dspark_walk_step", s, bufs, offs, 9, &args, sizeof args, true,
                (uint32_t)S, 1, 128);
}

}  // namespace

/* ---------------------------------------------------------------- row entry points */
extern "C" int r4d_rad_ds41_index_score(const RadArgs* a, RadStream s) {
    return index_score_m(a, s);
}
extern "C" int r4d_rad_ds41_index_candidates(const RadArgs* a, RadStream s) {
    return index_candidates_m(a, s);
}
extern "C" int r4d_rad_ds41_index_topk(const RadArgs* a, RadStream s) {
    return index_topk_m(a, s);
}
extern "C" int64_t r4d_rad_ds41_index_topk_scratch(const RadArgs* a) {
    long long topk = r4d_geti_or(a, "topk", 0), ratio = r4d_geti_or(a, "ratio", 0);
    if (topk < 1 || ratio < 1) return 0;
    long long M = r4d_geti_or(a, "M", 16);
    if (M < 1) M = 16;
    if (M > 32) M = 32;   /* prefill rows (M > 32) run the single-group kernel */
    const int parts = index_topk_parts(M, topk);
    if (parts < 2) return 0;
    return M * parts * topk * 4;
}
extern "C" int64_t r4d_rad_ds41_attn_sparse_sink_scratch(const RadArgs* a) {
    if (!a) return 0;
    const long long H = r4d_geti_or(a, "heads", 0);
    const long long M = r4d_geti_or(a, "M", 0);
    if (H < 8 || (H % 8) != 0 || M < 1) return 0;
    return attn_dec_parts_max(M, H);
}
extern "C" int r4d_rad_ds41_attn_sparse_sink(const RadArgs* a, RadStream s) {
    return attn_sparse_m(a, s);
}
extern "C" int r4d_rad_dspark_walk_step(const RadArgs* a, RadStream s) {
    return walk_step_m(a, s);
}
extern "C" int r4d_rad_ds41_rope_rows(const RadArgs* a, RadStream s) {
    return rope_rows_m(a, s);
}
extern "C" int r4d_rad_softmax_pool(const RadArgs* a, RadStream s) {
    return softmax_pool_m(a, s);
}
extern "C" int r4d_rad_mhc_mix(const RadArgs* a, RadStream s) { return mhc_mix_m(a, s); }
extern "C" int64_t r4d_rad_mhc_mix_scratch(const RadArgs* a) {
    const long long M = r4d_geti_or(a, "M", 0), n = r4d_geti_or(a, "n", 0);
    const long long hc = r4d_geti_or(a, "hc", 0);
    if (M < 1 || n < 1 || hc < 2 || hc > 8 || hc * n > (1LL << 30)) return 0;
    return (int64_t)(M * 8 * (hc * (hc + 2) + 1) * (long long)sizeof(float));
}
extern "C" int r4d_rad_mhc_collapse(const RadArgs* a, RadStream s) {
    return mhc_collapse_m(a, s);
}
extern "C" int r4d_rad_rmsnorm_rope_roundtrip(const RadArgs* a, RadStream s) {
    return norm_rope_rt_m(a, s);
}
extern "C" int r4d_rad_rope_rows_roundtrip(const RadArgs* a, RadStream s) {
    return rope_rows_rt_m(a, s);
}
extern "C" int r4d_rad_rmsnorm_rope_roundtrip_store(const RadArgs* a, RadStream s) {
    return norm_rope_store_m(a, s);
}
extern "C" int r4d_rad_mhc_collapse_rmsnorm(const RadArgs* a, RadStream s) {
    return mhc_collapse_norm_m(a, s);
}
extern "C" int r4d_rad_mhc_post_collapse_rmsnorm(const RadArgs* a, RadStream s) {
    return mhc_post_collapse_norm_m(a, s);
}


/* ---- slice 75 elem host shims (appended after the slice-74 rows) */
namespace {

struct DsTokA { int64_t is, ts, ys, M, nv; };
struct DsGateA { int64_t hp, kp, vp, wst, op, mp; int32_t n, hc, rows, has_mask; float eps, ge; };
struct DsQrtA { int64_t xp, rows; int32_t n, block, fmt, sc; };
struct DsEntA { int64_t xp, pgs, blocks, W; int32_t n, f, ne, block_size; };
struct DsRtrA { int64_t lp, bp, bpv, mp, ip, wp, m; int32_t ne, k, score, norm, has_vl, has_mask; float factor; };
struct DsVitA { int64_t xp, ca, cb; int32_t D, H, dt; float theta; };
struct DsPackA { int64_t xp, ca, cb, yp, M, N, rows; int32_t K, dt; };
struct DsSpanA { int64_t n, pitch; };
struct DsEmbA { int64_t ts, rb, sp, ss, xp, V, voff, M; uint32_t cdt, sdt, tdt; int32_t E, G, has_tab; float mult; };

static int64_t lin_elem_step(const RadTensor* t) {
    if (!t || !t->data || t->rank == 0) return -1;
    if (rad_tensor_is_contiguous(t)) return 1;
    int nd = 0, d = 0;
    for (uint32_t i = 0; i < t->rank; ++i)
        if (t->shape[i] != 1) { ++nd; d = (int)i; }
    return nd == 1 ? t->stride[d] : -1;
}

int token_map_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *tab = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!x || !tab || !y || !x->data || !tab->data || !y->data) return RAD_E_INVAL;
    const int64_t M = rad_tensor_numel(x), nv = r4d_geti_or(a, "n_vocab", 0);
    if (nv < 1 || M < 1 || rad_tensor_numel(tab) != nv || rad_tensor_numel(y) != M)
        return RAD_E_SHAPE;
    if (x->dtype != RAD_I32 || tab->dtype != RAD_I32 || y->dtype != RAD_I32) return RAD_E_DTYPE;
    const int64_t is = lin_elem_step(x), ts = lin_elem_step(tab), ys = lin_elem_step(y);
    if (is < 0 || ts < 0 || ys < 0) return RAD_E_SHAPE;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "token_map x") ||
        !mslice_t(tab, &bufs[1], &offs[1], "token_map tab") ||
        !mslice_t(y, &bufs[2], &offs[2], "token_map y")) return RAD_E_STRIDE;
    DsTokA args{};
    args.is = is; args.ts = ts; args.ys = ys; args.M = M; args.nv = nv;
    if (M > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_TOKMAP, "token_map", s, bufs, offs, 3, &args, sizeof args, false,
                (uint32_t)M, 1, 64);
}

int stream_gate_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *h = r4d_opt(a, 0), *k = r4d_opt(a, 1), *v = r4d_opt(a, 2),
                    *w = r4d_opt(a, 3), *out = r4d_opt(a, 4);
    if (!h || !k || !v || !w || !out || !h->data || !k->data || !v->data || !w->data || !out->data)
        return RAD_E_INVAL;
    const int64_t n = r4d_geti_or(a, "n", 0), hc = r4d_geti_or(a, "hc", 0);
    const float eps = (float)r4d_getf(a, "eps", -1.0), ge = (float)r4d_getf(a, "gate_eps", -1.0);
    if (n < 1 || hc < 1 || hc > 16 || n * hc > INT_MAX || !(eps >= 0) || !(ge >= 0) ||
        h->rank != 2 || h->shape[0] < 1) return RAD_E_SHAPE;
    const int64_t rows = h->shape[0];
    if (h->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || w->dtype != RAD_F32 ||
        out->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!is_mat(h, RAD_BF16, rows, hc * n) || !is_mat(k, RAD_BF16, rows, hc * n) ||
        !is_mat(v, RAD_BF16, rows, n) || !is_mat(out, RAD_BF16, rows, hc * n) ||
        rad_tensor_numel(w) != hc * n) return RAD_E_SHAPE;
    int64_t wst;
    if (w->rank == 1) wst = w->stride[0];
    else if (rad_tensor_is_contiguous(w)) wst = 1;
    else return RAD_E_SHAPE;
    const RadTensor* mk = a->n_t >= 6 ? r4d_opt(a, 5) : nullptr;
    const bool has_mask = mk && mk->data;
    int64_t mp = 0;
    if (has_mask) {
        if (mk->dtype != RAD_I32 || rad_tensor_numel(mk) < rows) return RAD_E_SHAPE;
        mp = lin_elem_step(mk);
        if (mp < 0) return RAD_E_SHAPE;
    }
    void* bufs[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[6] = {0, 0, 0, 0, 0, 0};
    if (!mslice_t(h, &bufs[0], &offs[0], "stream_gate h") ||
        !mslice_t(k, &bufs[1], &offs[1], "stream_gate k") ||
        !mslice_t(v, &bufs[2], &offs[2], "stream_gate v") ||
        !mslice_t(w, &bufs[3], &offs[3], "stream_gate w") ||
        !mslice_t(out, &bufs[4], &offs[4], "stream_gate out")) return RAD_E_STRIDE;
    bufs[5] = bufs[0]; offs[5] = offs[0];
    if (has_mask && !mslice_t(mk, &bufs[5], &offs[5], "stream_gate mask")) return RAD_E_STRIDE;
    DsGateA args{};
    args.hp = h->stride[0]; args.kp = k->stride[0]; args.vp = v->stride[0];
    args.wst = wst; args.op = out->stride[0]; args.mp = mp;
    args.n = (int32_t)n; args.hc = (int32_t)hc; args.rows = (int32_t)rows;
    args.has_mask = has_mask ? 1 : 0; args.eps = eps; args.ge = ge;
    const int64_t total = hc * rows;
    if (total < 1 || total > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_GATE, "stream_gate_add", s, bufs, offs, 6, &args, sizeof args, true,
                (uint32_t)total, 1, 256);
}

int quant_roundtrip_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 1) return RAD_E_INVAL;
    const RadTensor* x = r4d_opt(a, 0);
    if (!x || !x->data) return RAD_E_INVAL;
    const int64_t n = r4d_geti_or(a, "n", 0), block = r4d_geti_or(a, "block", 0);
    const char* fs = r4d_gets(a, "format");
    const char* ss = r4d_gets(a, "scale");
    if (!fs || !ss) return RAD_E_UNSUPPORTED;
    int fmt, sc;
    if (!std::strcmp(fs, "fp8_e4m3")) fmt = 0;
    else if (!std::strcmp(fs, "fp4_e2m1")) fmt = 1;
    else return RAD_E_UNSUPPORTED;
    if (!std::strcmp(ss, "ue8m0")) sc = 0;
    else if (!std::strcmp(ss, "e4m3") && fmt == 1) sc = 1;
    else if (!std::strcmp(ss, "f32") && fmt == 0) sc = 2;
    else return RAD_E_UNSUPPORTED;
    if (n < 1 || block < 1 || n % block || n > INT_MAX || x->rank != 2 || x->shape[0] < 1 ||
        x->shape[1] != n) return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 || !is_mat(x, RAD_BF16, x->shape[0], n)) return RAD_E_SHAPE;
    const int64_t rows = x->shape[0];
    const int64_t total = rows * (n / block);
    if (total < 1 || total > UINT32_MAX) return RAD_E_SHAPE;
    void* bufs[1] = {nullptr};
    int64_t offs[1] = {0};
    if (!mslice_t(x, &bufs[0], &offs[0], "quant_roundtrip x")) return RAD_E_STRIDE;
    DsQrtA args{};
    args.xp = x->stride[0]; args.rows = rows; args.n = (int32_t)n; args.block = (int32_t)block;
    args.fmt = fmt; args.sc = sc;
    return mrun(P_QRT, "quant_roundtrip", s, bufs, offs, 1, &args, sizeof args, false,
                (uint32_t)total, 1, 64);
}

int entry_store_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *page = r4d_opt(a, 1), *cache = r4d_opt(a, 2);
    if (!x || !page || !cache || !x->data || !page->data || !cache->data) return RAD_E_INVAL;
    const int64_t n = r4d_geti_or(a, "n", 0), bs = r4d_geti_or(a, "block_size", 0);
    const int f = rad_kvf_parse(r4d_gets(a, "format"));
    if (f < 0) return RAD_E_UNSUPPORTED;
    const int64_t ne = f ? rad_kvf_bytes(f, n) : n;
    if (n < 1 || n > INT_MAX || ne < 1 || bs < 1 || x->rank != 2 || x->shape[0] < 1 ||
        x->shape[1] != n || rad_tensor_numel(page) < x->shape[0] || cache->rank != 4 ||
        cache->shape[2] != bs || cache->shape[1] * cache->shape[2] * cache->shape[3] != ne)
        return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 || page->dtype != RAD_I32 ||
        cache->dtype != (f ? RAD_F8E4M3 : RAD_BF16)) return RAD_E_DTYPE;
    const int64_t W = x->shape[0];
    if (!is_mat(x, RAD_BF16, W, n)) return RAD_E_SHAPE;
    const int64_t pgs = lin_elem_step(page);
    if (pgs < 0) return RAD_E_SHAPE;
    if (f && !rad_tensor_is_contiguous(cache)) return RAD_E_SHAPE;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "entry_store x") ||
        !mslice_t(page, &bufs[1], &offs[1], "entry_store page") ||
        !mslice_t(cache, &bufs[2], &offs[2], "entry_store cache")) return RAD_E_STRIDE;
    DsEntA args{};
    args.xp = x->stride[0]; args.pgs = pgs; args.blocks = cache->shape[0]; args.W = W;
    args.n = (int32_t)n; args.f = f; args.ne = (int32_t)ne; args.block_size = (int32_t)rad_kvf_block(f);
    const int64_t total = f ? W * (n / rad_kvf_block(f)) : W * n;
    if (total < 1 || total > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(f ? P_ENTF : P_ENTB, "entry_store", s, bufs, offs, 3, &args, sizeof args, false,
                (uint32_t)total, 1, 64);
}

int router_topk_core(const RadArgs* a, RadStream s, int score, bool vl) {
    if (!a || a->n_t < (vl ? 6 : 4)) return RAD_E_INVAL;
    const RadTensor *lg = r4d_opt(a, 0), *bias = r4d_opt(a, 1), *vi = r4d_opt(a, 2),
                    *mk = r4d_opt(a, 3), *ids = r4d_opt(a, vl ? 4 : 2), *w = r4d_opt(a, vl ? 5 : 3);
    if (!lg || !bias || !ids || !w || !lg->data || !bias->data || !ids->data || !w->data) return RAD_E_INVAL;
    if (vl && (!vi || !mk || !vi->data || !mk->data)) return RAD_E_INVAL;
    const int64_t ne = r4d_geti_or(a, "n_expert", 0), k = r4d_geti_or(a, "top_k", 0);
    const float factor = (float)r4d_getf(a, "route_scale", 0);
    const int norm = r4d_geti_or(a, "norm", 0) != 0 ? 1 : 0;
    if (ne < 1 || ne > 512 || k < 1 || k > 32 || k > ne || !std::isfinite(factor) || factor <= 0 ||
        lg->rank != 2 || lg->shape[0] < 1 || lg->shape[1] != ne || bias->rank != 1 ||
        bias->shape[0] != ne || ids->rank != 2 || w->rank != 2 || ids->shape[0] != lg->shape[0] ||
        w->shape[0] != lg->shape[0] || ids->shape[1] != k || w->shape[1] != k)
        return RAD_E_SHAPE;
    if (lg->dtype != RAD_F32 || bias->dtype != RAD_F32 || ids->dtype != RAD_I32 || w->dtype != RAD_F32)
        return RAD_E_DTYPE;
    if (lg->stride[1] != 1 || ids->stride[1] != 1 || w->stride[1] != 1) return RAD_E_SHAPE;
    int64_t bpv = 0, mp = 0;
    if (vl) {
        if (vi->rank != 1 || vi->shape[0] != ne || mk->rank != 1 || mk->shape[0] < lg->shape[0] ||
            vi->dtype != RAD_F32 || mk->dtype != RAD_I32) return RAD_E_SHAPE;
        bpv = vi->stride[0]; mp = mk->stride[0];
    }
    void* bufs[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[6] = {0, 0, 0, 0, 0, 0};
    if (!mslice_t(lg, &bufs[0], &offs[0], "router logits") ||
        !mslice_t(bias, &bufs[1], &offs[1], "router bias") ||
        !mslice_t(ids, &bufs[4], &offs[4], "router ids") ||
        !mslice_t(w, &bufs[5], &offs[5], "router weights")) return RAD_E_STRIDE;
    bufs[2] = bufs[0]; offs[2] = offs[0];
    bufs[3] = bufs[0]; offs[3] = offs[0];
    if (vl) {
        if (!mslice_t(vi, &bufs[2], &offs[2], "router bias_vl") ||
            !mslice_t(mk, &bufs[3], &offs[3], "router mask")) return RAD_E_STRIDE;
    }
    DsRtrA args{};
    args.lp = lg->stride[0]; args.bp = bias->stride[0]; args.bpv = bpv; args.mp = mp;
    args.ip = ids->stride[0]; args.wp = w->stride[0]; args.m = lg->shape[0];
    args.ne = (int32_t)ne; args.k = (int32_t)k; args.score = score; args.norm = norm;
    args.has_vl = vl ? 1 : 0; args.has_mask = vl ? 1 : 0; args.factor = factor;
    if (lg->shape[0] > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_RTR, vl ? "router_scored_topk_vl" : "router_scored_topk", s, bufs, offs, 6,
                &args, sizeof args, true, (uint32_t)lg->shape[0], 1, 32);
}

int router_scored_m75(const RadArgs* a, RadStream s, bool vl) {
    const char* scs = r4d_gets(a, "score");
    if (!scs) return RAD_E_UNSUPPORTED;
    int score;
    if (!std::strcmp(scs, "sigmoid")) score = 0;
    else if (!std::strcmp(scs, "sqrtsoftplus")) score = 1;
    else if (!std::strcmp(scs, "softmax")) score = 2;
    else return RAD_E_UNSUPPORTED;
    return router_topk_core(a, s, score, vl);
}

/* router_sigmoid_topk: the same sigmoid routing with no score string parameter; `logit_bias` 1
 * selects on the raw logit with the sigmoid still the weight (ref's Score::SigmoidLogit). */
int router_sigmoid_m75(const RadArgs* a, RadStream s) {
    return router_topk_core(a, s, r4d_geti_or(a, "logit_bias", 0) ? 3 : 0, false);
}

int vit_rope2d_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *crd = r4d_opt(a, 1);
    if (!x || !crd || !x->data || !crd->data) return RAD_E_INVAL;
    const int64_t m = x->rank == 2 ? x->shape[0] : 0;
    const int D = (int)r4d_geti_or(a, "head_dim", 0), H = (int)r4d_geti_or(a, "n_head", 0);
    const float theta = (float)r4d_getf(a, "theta", 0);
    if (m < 1 || D < 4 || D % 4 || H < 1 || !std::isfinite(theta) || theta <= 0) return RAD_E_SHAPE;
    if (x->rank != 2 || x->shape[0] < m || x->shape[1] != (int64_t)3 * H * D || crd->rank != 2 ||
        crd->shape[0] < 2 || crd->shape[1] < m) return RAD_E_SHAPE;
    if (crd->dtype != RAD_I32 || (x->dtype != RAD_BF16 && x->dtype != RAD_F32)) return RAD_E_DTYPE;
    if (x->stride[1] != 1 || crd->stride[1] != 1) return RAD_E_SHAPE;
    void* bufs[2] = {nullptr, nullptr};
    int64_t offs[2] = {0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "vit_rope2d x") ||
        !mslice_t(crd, &bufs[1], &offs[1], "vit_rope2d crd")) return RAD_E_STRIDE;
    DsVitA args{};
    args.xp = x->stride[0]; args.ca = crd->stride[0]; args.cb = crd->stride[1];
    args.D = D; args.H = H; args.dt = x->dtype == RAD_F32 ? 1 : 3; args.theta = theta;
    if (m > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_VIT, "ds41_vit_rope2d", s, bufs, offs, 2, &args, sizeof args, true,
                (uint32_t)m, 1, 64);
}

int pack3x3_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *crd = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!x || !crd || !y || !x->data || !crd->data || !y->data) return RAD_E_INVAL;
    const int64_t M = x->rank == 2 ? x->shape[0] : 0, N = r4d_geti_or(a, "n", 0);
    const int K = (int)r4d_geti_or(a, "merge", 0);
    if (M < 1 || N < 1 || K < 2 || x->rank != 2 || x->shape[0] != M || x->shape[1] != N ||
        crd->rank != 2 || crd->shape[0] != 4 || crd->shape[1] != M || y->rank != 2 ||
        y->shape[1] != N * K * K) return RAD_E_SHAPE;
    if (crd->dtype != RAD_I32 || x->dtype != y->dtype || (x->dtype != RAD_BF16 && x->dtype != RAD_F32))
        return RAD_E_DTYPE;
    if (y->stride[1] != 1 || x->stride[1] != 1 || crd->stride[1] != 1) return RAD_E_SHAPE;
    const int64_t rows = y->shape[0];
    if (rows < 1 || rows > M) return RAD_E_SHAPE;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "pack3x3 x") ||
        !mslice_t(crd, &bufs[1], &offs[1], "pack3x3 crd") ||
        !mslice_t(y, &bufs[2], &offs[2], "pack3x3 y")) return RAD_E_STRIDE;
    DsPackA args{};
    args.xp = x->stride[0]; args.ca = crd->stride[0]; args.cb = crd->stride[1];
    args.yp = y->stride[0]; args.M = M; args.N = N; args.rows = rows; args.K = K;
    args.dt = x->dtype == RAD_F32 ? 1 : 3;
    if (rows > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_PACK, "ds41_pack3x3", s, bufs, offs, 3, &args, sizeof args, true,
                (uint32_t)rows, 1, 256);
}

int span_rows_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *sp = r4d_opt(a, 0), *nl = r4d_opt(a, 1), *e = r4d_opt(a, 2), *y = r4d_opt(a, 3);
    if (!sp || !nl || !e || !y || !sp->data || !nl->data || !e->data || !y->data) return RAD_E_INVAL;
    const int64_t n = r4d_geti_or(a, "n", 0);
    if (n < 1 || y->rank != 2 || y->shape[0] != 4 || y->shape[1] != n) return RAD_E_SHAPE;
    if (y->dtype != RAD_BF16 || sp->dtype != RAD_BF16 || nl->dtype != RAD_BF16 || e->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (y->stride[1] != 1 || y->stride[0] <= 0) return RAD_E_SHAPE;
    if (rad_tensor_numel(sp) < n || rad_tensor_numel(nl) < n || rad_tensor_numel(e) < n)
        return RAD_E_SHAPE;
    void* bufs[4] = {nullptr, nullptr, nullptr, nullptr};
    int64_t offs[4] = {0, 0, 0, 0};
    if (!mslice_t(sp, &bufs[0], &offs[0], "span_rows s") ||
        !mslice_t(nl, &bufs[1], &offs[1], "span_rows nl") ||
        !mslice_t(e, &bufs[2], &offs[2], "span_rows e") ||
        !mslice_t(y, &bufs[3], &offs[3], "span_rows y")) return RAD_E_STRIDE;
    DsSpanA args{};
    args.n = n; args.pitch = y->stride[0];
    if (n > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_SPAN, "ds41_span_rows", s, bufs, offs, 4, &args, sizeof args, false,
                (uint32_t)n, 1, 64);
}

static bool float_plane_dt75(uint32_t dt) {
    return dt == RAD_F32 || dt == RAD_F16 || dt == RAD_BF16 || dt == RAD_F8E4M3 || dt == RAD_E8M0;
}
static bool table_dt75(uint32_t dt) {
    return dt == RAD_F32 || dt == RAD_F16 || dt == RAD_BF16 || dt == RAD_F8E4M3 || dt == RAD_I8 ||
           dt == RAD_U8;
}
int embed_planes_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *tok = r4d_opt(a, 0), *cd = r4d_opt(a, 1), *sc = r4d_opt(a, 2),
                    *tb = r4d_opt(a, 3), *x = r4d_opt(a, 4);
    if (!tok || !cd || !sc || !x || !tok->data || !cd->data || !sc->data || !x->data) return RAD_E_INVAL;
    const int64_t E = r4d_geti_or(a, "n_embd", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const int64_t G = r4d_geti_or(a, "group", 0), voff = r4d_geti_or(a, "vocab_offset", 0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    if (E <= 0 || E > INT_MAX || V <= 0 || G <= 0 || E % G || voff < 0 || cd->rank != 2 ||
        cd->shape[0] < V || cd->shape[1] != E || sc->rank != 2 || sc->shape[0] < V ||
        sc->shape[1] != E / G) return RAD_E_SHAPE;
    const uint32_t cdt = cd->dtype;
    const int bits = (cdt == RAD_U4 || cdt == RAD_I4) ? 4 : (cdt == RAD_U8 || cdt == RAD_I8) ? 8 : 0;
    if (!bits) return RAD_E_DTYPE;
    const bool tab = tb && tb->data;
    if (tab && (cdt == RAD_I4 || cdt == RAD_I8 || rad_tensor_numel(tb) < ((int64_t)1 << bits)))
        return RAD_E_DTYPE;
    if (!float_plane_dt75(sc->dtype) || (tab && !table_dt75(tb->dtype)) || tok->dtype != RAD_I32 ||
        x->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t rb = rad_dtype_bytes(cdt, E);
    const int64_t nx = rad_tensor_numel(x);
    if (rb <= 0 || nx < E || nx % E) return RAD_E_SHAPE;
    const int64_t M = nx / E;
    int64_t xp;
    if (x->rank == 2 && x->shape[1] == E) {
        if (x->stride[1] != 1) return RAD_E_SHAPE;
        xp = x->stride[0];
    } else if (rad_tensor_is_contiguous(x)) xp = E;
    else return RAD_E_SHAPE;
    const int64_t ts = lin_elem_step(tok);
    if (ts < 0 || rad_tensor_numel(tok) < M) return RAD_E_SHAPE;
    void* bufs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[5] = {0, 0, 0, 0, 0};
    if (!mslice_t(tok, &bufs[0], &offs[0], "embed tok") ||
        !mslice_t(cd, &bufs[1], &offs[1], "embed codes") ||
        !mslice_t(sc, &bufs[2], &offs[2], "embed scale")) return RAD_E_STRIDE;
    bufs[3] = bufs[0]; offs[3] = offs[0];
    if (tab && !mslice_t(tb, &bufs[3], &offs[3], "embed table")) return RAD_E_STRIDE;
    if (!mslice_t(x, &bufs[4], &offs[4], "embed x")) return RAD_E_STRIDE;
    DsEmbA args{};
    args.ts = ts; args.rb = rb; args.sp = sc->stride[0]; args.ss = sc->stride[1]; args.xp = xp;
    args.V = V; args.voff = voff; args.M = M; args.cdt = cdt; args.sdt = sc->dtype;
    args.tdt = tab ? tb->dtype : 0u; args.E = (int32_t)E; args.G = (int32_t)G;
    args.has_tab = tab ? 1 : 0; args.mult = mult;
    const int64_t total = M * E;
    if (total < 1 || total > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_EMB, "embed_lookup_planes", s, bufs, offs, 5, &args, sizeof args, false,
                (uint32_t)total, 1, 64);
}

int swiglu_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2 || !a->t) return RAD_E_INVAL;
    const RadTensor *gu = r4d_opt(a, 0), *y = r4d_opt(a, 1);
    if (!gu || !y || !gu->data || !y->data) return RAD_E_INVAL;
    if (gu->dtype != RAD_BF16 || y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const long long n = r4d_geti_or(a, "n", 0);
    const float limit = (float)r4d_getf(a, "limit", 0);
    if (n < 1 || n > INT_MAX / 2 || !std::isfinite(limit) || limit <= 0 || gu->rank != 2 ||
        y->rank != 2 || gu->shape[0] < 1 || gu->shape[0] > INT_MAX ||
        y->shape[0] != gu->shape[0] || gu->shape[1] != 2 * n || y->shape[1] != n ||
        gu->stride[1] != 1 || y->stride[1] != 1 || gu->stride[0] < 2 * n || y->stride[0] < n)
        return RAD_E_SHAPE;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (!mslice_t(gu, &bufs[0], &offs[0], "swiglu_clamped gu") ||
        !mslice_t(y, &bufs[1], &offs[1], "swiglu_clamped y"))
        return RAD_E_STRIDE;
    DsSwiA args{};
    args.gp = gu->stride[0]; args.yp = y->stride[0]; args.n = (int32_t)n; args.limit = limit;
    return mrun(P_SWIGLU, "swiglu_clamped", s, bufs, offs, 2, &args, sizeof args, true,
                (uint32_t)y->shape[0], 1, 256);
}

/* ---------------------------------------------------------------- slice 155: vision tower rows */

/* gemm_nt_bias: C = res + act(bf16(A @ W^T + bias)); bf16 A / W / bias / C / res. */
int gemm_bias_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5 || !a->t) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *bias = r4d_opt(a, 2),
                    *res = r4d_opt(a, 3), *y = r4d_opt(a, 4);
    if (!x || !w || !bias || !y || !x->data || !w->data || !bias->data || !y->data)
        return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || bias->dtype != RAD_BF16 ||
        y->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    const RadTensor* rv = (res && res->data) ? res : nullptr;
    if (rv && rv->dtype != RAD_BF16) return RAD_E_DTYPE;
    const long long N = r4d_geti_or(a, "N", w->rank == 2 ? w->shape[0] : 0);
    const long long K = r4d_geti_or(a, "K", w->rank == 2 ? w->shape[1] : 0);
    if (N < 1 || K < 1 || N > INT_MAX || K > INT_MAX || w->rank != 2 ||
        w->shape[0] != N || w->shape[1] != K)
        return RAD_E_SHAPE;
    static const char* const kActs[7] = { "none", "gelu", "gelu_tanh", "lrelu", "mish",
                                          "sigmoid", "lrelu001" };
    int act = 0;
    if (const char* as = r4d_gets(a, "act")) {
        act = -1;
        for (int i = 0; i < 7; ++i)
            if (!std::strcmp(as, kActs[i])) { act = i; break; }
        if (act < 0) return RAD_E_INVAL;
    }
    if (bias->rank != 1 || bias->stride[0] != 1 || rad_tensor_numel(bias) < N)
        return RAD_E_SHAPE;
    long long M = 0, Mx = 0, Mb = 0, Mr = 0;
    const long long y_ld = r4d_rows_pitch(y, N, &M);
    const long long x_ld = r4d_rows_pitch(x, K, &Mx);
    const long long w_ld = r4d_rows_pitch(w, K, &Mb);
    if (y_ld < 0 || x_ld < 0 || w_ld < 0) return RAD_E_STRIDE;
    if (M < 1 || M > INT_MAX || Mx < M || Mb < N || x_ld < K || y_ld < N || w_ld < K)
        return RAD_E_SHAPE;
    long long r_ld = y_ld;
    if (rv) {
        r_ld = r4d_rows_pitch(rv, N, &Mr);
        if (r_ld < 0) return RAD_E_STRIDE;
        if (Mr < M || r_ld < N) return RAD_E_SHAPE;
    }
    void* bufs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[5] = {0, 0, 0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "gemm_nt_bias x") ||
        !mslice_t(w, &bufs[1], &offs[1], "gemm_nt_bias w") ||
        !mslice_t(y, &bufs[2], &offs[2], "gemm_nt_bias y") ||
        !mslice_t(bias, &bufs[3], &offs[3], "gemm_nt_bias bias"))
        return RAD_E_STRIDE;
    bufs[4] = bufs[2];
    offs[4] = offs[2];
    if (rv && !mslice_t(rv, &bufs[4], &offs[4], "gemm_nt_bias res")) return RAD_E_STRIDE;
    DsGemmBiasA args{};
    args.x_ld = x_ld; args.w_ld = w_ld; args.y_ld = y_ld; args.r_ld = r_ld;
    args.M = M; args.N = N; args.K = K;
    args.xoff = offs[0]; args.woff = offs[1]; args.yoff = offs[2];
    args.boff = offs[3]; args.roff = offs[4];
    offs[0] = offs[1] = offs[2] = offs[3] = offs[4] = 0;
    args.act = act;
    args.has_res = rv ? 1 : 0;
    const long long nx = (N + 15) / 16, ny = (M + 7) / 8;
    if (nx < 1 || ny < 1 || nx > UINT32_MAX || ny > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_GBIAS, "gemm_nt_bias", s, bufs, offs, 5, &args, sizeof args, true,
                (uint32_t)nx, (uint32_t)ny, 128);
}

/* embed_attn: whole noncausal segments, head_dim 64 bf16, no mask. */
int embed_attn_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5 || !a->t) return RAD_E_INVAL;
    const RadTensor *q = r4d_opt(a, 0), *k = r4d_opt(a, 1), *v = r4d_opt(a, 2),
                    *cu = r4d_opt(a, 3), *out = r4d_opt(a, 4);
    if (!q || !k || !v || !cu || !out || !q->data || !k->data || !v->data || !cu->data ||
        !out->data)
        return RAD_E_INVAL;
    const long long D = r4d_geti_or(a, "head_dim", 0), G = r4d_geti_or(a, "gqa", 1);
    if (D != 64) return RAD_E_UNSUPPORTED;
    if (r4d_geti_or(a, "causal", 0) != 0) return RAD_E_UNSUPPORTED;
    if (q->rank != 2 || k->rank != 2 || v->rank != 2 || out->rank != 2 || cu->rank != 1)
        return RAD_E_SHAPE;
    const long long M = q->shape[0], Wq = q->shape[1];
    if (M < 1 || M > INT_MAX || Wq < D || Wq % D) return RAD_E_SHAPE;
    const long long H = Wq / D;
    if (H < 1 || H > INT_MAX || G < 1 || G > H || H % G) return RAD_E_SHAPE;
    const long long Kw = (H / G) * D;
    if (k->shape[0] != M || v->shape[0] != M || out->shape[0] != M || k->shape[1] != Kw ||
        v->shape[1] != Kw || out->shape[1] != Wq)
        return RAD_E_SHAPE;
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        out->dtype != RAD_BF16 || cu->dtype != RAD_I32)
        return RAD_E_DTYPE;
    const double scd = r4d_getf(a, "scale", 1.0 / std::sqrt((double)D));
    if (!std::isfinite(scd) || scd <= 0.0) return RAD_E_INVAL;
    long long Mq = 0, Mk = 0, Mv = 0, Mo = 0;
    const long long qp = r4d_rows_pitch(q, Wq, &Mq);
    const long long kp = r4d_rows_pitch(k, Kw, &Mk);
    const long long vp = r4d_rows_pitch(v, Kw, &Mv);
    const long long op = r4d_rows_pitch(out, Wq, &Mo);
    if (qp < 0 || kp < 0 || vp < 0 || op < 0) return RAD_E_STRIDE;
    if (Mq < M || Mk < M || Mv < M || Mo < M || qp < Wq || kp < Kw || vp < Kw || op < Wq)
        return RAD_E_SHAPE;
    const long long ncu = (long long)rad_tensor_numel(cu), qu = cu->stride[0];
    if (ncu < 2 || ncu - 1 > INT_MAX || qu < 1) return RAD_E_SHAPE;
    void* bufs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[5] = {0, 0, 0, 0, 0};
    if (!mslice_t(q, &bufs[0], &offs[0], "embed_attn q") ||
        !mslice_t(k, &bufs[1], &offs[1], "embed_attn k") ||
        !mslice_t(v, &bufs[2], &offs[2], "embed_attn v") ||
        !mslice_t(cu, &bufs[3], &offs[3], "embed_attn cu") ||
        !mslice_t(out, &bufs[4], &offs[4], "embed_attn out"))
        return RAD_E_STRIDE;
    DsEmbedAttnA args{};
    args.qp = qp; args.kp = kp; args.vp = vp; args.op = op; args.M = M; args.qu = qu;
    args.H = (int32_t)H; args.G = (int32_t)G; args.S = (int32_t)(ncu - 1);
    args.scale = (float)scd;
    const long long nx = (M + 7) / 8;
    if (nx < 1 || nx > UINT32_MAX || H > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_EMBED_ATTN, "embed_attn", s, bufs, offs, 5, &args, sizeof args, true,
                (uint32_t)nx, (uint32_t)H, 256);
}

/* act_mul: silu(a) rounded, times b, rounded. */
int act_mul_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3 || !a->t) return RAD_E_INVAL;
    const RadTensor *g = r4d_opt(a, 0), *u = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!g || !u || !y || !g->data || !u->data || !y->data) return RAD_E_INVAL;
    const char* ac = r4d_gets(a, "act");
    if (!ac || std::strcmp(ac, "silu")) return RAD_E_UNSUPPORTED;
    if (g->dtype != RAD_BF16 || u->dtype != RAD_BF16 || y->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    const long long n = r4d_geti_or(a, "n", 0);
    if (n < 1 || n > INT_MAX) return RAD_E_SHAPE;
    long long M = 0, Mg = 0, Mu = 0;
    const long long yp = r4d_rows_pitch(y, n, &M);
    const long long gp = r4d_rows_pitch(g, n, &Mg);
    const long long up = r4d_rows_pitch(u, n, &Mu);
    if (yp < 0 || gp < 0 || up < 0) return RAD_E_STRIDE;
    if (M < 1 || M > UINT32_MAX || Mg < M || Mu < M || yp < n || gp < n || up < n)
        return RAD_E_SHAPE;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (!mslice_t(g, &bufs[0], &offs[0], "act_mul a") ||
        !mslice_t(u, &bufs[1], &offs[1], "act_mul b") ||
        !mslice_t(y, &bufs[2], &offs[2], "act_mul y"))
        return RAD_E_STRIDE;
    DsActMulA args{};
    args.ap = gp; args.bp = up; args.yp = yp; args.M = M; args.n = n;
    const long long gx = (n + 255) / 256;
    if (gx < 1 || gx > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_ACT_MUL, "act_mul", s, bufs, offs, 3, &args, sizeof args, true,
                (uint32_t)gx, (uint32_t)M, 256);
}

/* add: y = a + b, one-row broadcast and `div` honoured. */
int add_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3 || !a->t) return RAD_E_INVAL;
    const RadTensor *A = r4d_opt(a, 0), *B = r4d_opt(a, 1), *Y = r4d_opt(a, 2);
    if (!A || !B || !Y || !A->data || !B->data || !Y->data) return RAD_E_INVAL;
    if (A->dtype != RAD_BF16 || B->dtype != RAD_BF16 || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    const long long n = r4d_geti_or(a, "n", 0);
    const double div = r4d_getf(a, "div", 1.0);
    if (n < 1 || n > INT_MAX) return RAD_E_SHAPE;
    if (!std::isfinite(div) || div == 0.0) return RAD_E_INVAL;
    long long M = 0, Ma = 0;
    const long long yp = r4d_rows_pitch(Y, n, &M);
    const long long ap = r4d_rows_pitch(A, n, &Ma);
    if (yp < 0 || ap < 0) return RAD_E_STRIDE;
    if (M < 1 || M > UINT32_MAX || Ma < M || yp < n || ap < n) return RAD_E_SHAPE;
    long long bp = 0, bls = 1;
    int bcast = 0;
    if ((long long)rad_tensor_numel(B) == n && M > 1) {
        bcast = 1;
        bls = B->rank >= 1 ? B->stride[B->rank - 1] : 1;
        if (bls < 1) return RAD_E_STRIDE;
    } else {
        long long Mb = 0;
        bp = r4d_rows_pitch(B, n, &Mb);
        if (bp < 0) return RAD_E_STRIDE;
        if (Mb < M || bp < n) return RAD_E_SHAPE;
    }
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (!mslice_t(A, &bufs[0], &offs[0], "add a") ||
        !mslice_t(B, &bufs[1], &offs[1], "add b") ||
        !mslice_t(Y, &bufs[2], &offs[2], "add y"))
        return RAD_E_STRIDE;
    DsAddA args{};
    args.ap = ap; args.bp = bp; args.yp = yp; args.b_last = bls; args.M = M; args.n = n;
    args.div = (float)div; args.bcast = bcast;
    const long long gx = (n + 255) / 256;
    if (gx < 1 || gx > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_ADD, "add", s, bufs, offs, 3, &args, sizeof args, true,
                (uint32_t)gx, (uint32_t)M, 256);
}

/* ---- Slice 123: Mistral/NemoChonk Metal rows ---- */
static bool mtl_head_rows(const RadTensor* t, int64_t rows, int64_t h, int64_t d, int64_t* rs, int64_t* hs) {
    if (!t || !t->data || t->dtype != RAD_BF16 || t->rank < 2 || t->shape[0] < rows) return false;
    if (t->rank == 3) {
        if (t->shape[1] != h || t->shape[2] != d || t->stride[2] != 1 ||
            t->stride[1] < d || t->stride[0] < h * t->stride[1]) return false;
        *rs = t->stride[0]; *hs = t->stride[1]; return true;
    }
    if (t->rank != 2 || t->shape[1] != h * d || t->stride[1] != 1 ||
        t->stride[0] < h * d) return false;
    *rs = t->stride[0]; *hs = d; return true;
}

static int mqa_m75(const RadArgs* a, RadStream s) {
    const RadTensor *q = r4d_opt(a, 0), *kv = r4d_opt(a, 1), *slots = r4d_opt(a, 2),
        *len = r4d_opt(a, 3), *out = r4d_opt(a, 4), *oq = r4d_opt(a, 5), *os = r4d_opt(a, 6);
    if (!q || !kv || !slots || !len || !out) return RAD_E_INVAL;
    if ((oq != nullptr) != (os != nullptr)) return RAD_E_INVAL;
    int fp8 = 0;
    const char* kvd = r4d_gets(a, "kv_dtype");
    if (kvd && *kvd) {
        if (!std::strcmp(kvd, "fp8_ds")) fp8 = 1;
        else if (std::strcmp(kvd, "bf16")) return RAD_E_UNSUPPORTED;
    }
    const int64_t heads = r4d_geti_or(a, "heads", 0), D = r4d_geti_or(a, "head_dim", 0),
                  bs = r4d_geti_or(a, "block_size", 0);
    if (D != 256 || heads < 1 || heads > 64 || bs < 1) return RAD_E_SHAPE;
    const double scale_d = r4d_getf(a, "scale", 0.0);
    if (!std::isfinite(scale_d) || scale_d <= 0.0) return RAD_E_INVAL;
    const int64_t Mt = q->rank >= 2 ? q->shape[0] : 0;
    const int64_t M = std::min<int64_t>(Mt, r4d_geti_or(a, "M", Mt));
    if (M < 1 || M > 65535) return RAD_E_SHAPE;
    int64_t q_r = 0, q_h = 0, o_r = 0, o_h = 0;
    if (!mtl_head_rows(q, M, heads, D, &q_r, &q_h) || !mtl_head_rows(out, M, heads, D, &o_r, &o_h))
        return RAD_E_SHAPE;
    if (fp8 && kv->dtype != RAD_U8) return RAD_E_DTYPE;
    if (!fp8 && kv->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t row = fp8 ? 2 * D + 8 * (D / 128) : 2 * D;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2] || kv->shape[0] * bs > INT_MAX)
        return RAD_E_SHAPE;
    if (slots->dtype != RAD_I32 || slots->rank != 2 || slots->shape[0] < M || slots->shape[1] < 1 ||
        slots->shape[1] > INT_MAX || slots->stride[1] != 1 || slots->stride[0] < slots->shape[1])
        return RAD_E_SHAPE;
    if (len->dtype != RAD_I32 || len->rank != 1 || len->shape[0] < M || len->stride[0] < 1)
        return RAD_E_SHAPE;
    int64_t oq_r = 0, oq_h = 0, os_r = 0, os_h = 0;
    int32_t qgroup = 0;
    if (oq) {
        if (oq->dtype != RAD_I8 || os->dtype != RAD_F32) return RAD_E_DTYPE;
        int64_t per = 0;
        if (os->rank == 2) {
            if (os->shape[0] < M || os->stride[1] != 1 || os->stride[0] < os->shape[1]) return RAD_E_SHAPE;
            per = os->shape[1];
            if (per != heads && per != 2 * heads) return RAD_E_SHAPE;
            os_r = os->stride[0]; os_h = per == heads ? 1 : 2;
        } else if (os->rank == 3) {
            if (os->shape[0] < M || os->shape[1] != heads || os->shape[2] < 1 || os->stride[2] != 1 ||
                os->stride[1] < 1 || os->shape[2] > 2) return RAD_E_SHAPE;
            per = os->shape[2];
            if (per != 1 && per != 2) return RAD_E_SHAPE;
            os_r = os->stride[0]; os_h = os->stride[1];
        } else return RAD_E_SHAPE;
        qgroup = per == 2 ? 128 : 256;
        if (oq->rank == 2) {
            if (oq->shape[0] < M || oq->shape[1] != heads * D || oq->stride[1] != 1 ||
                oq->stride[0] < heads * D) return RAD_E_SHAPE;
            oq_r = oq->stride[0]; oq_h = D;
        } else if (oq->rank == 3) {
            if (oq->shape[1] != heads || oq->shape[2] != D || oq->stride[2] != 1 ||
                oq->stride[1] < D || oq->stride[0] < heads * oq->stride[1]) return RAD_E_SHAPE;
            oq_r = oq->stride[0]; oq_h = oq->stride[1];
        } else return RAD_E_SHAPE;
    }
    void* bufs[7] = {nullptr};
    int64_t offs[7] = {0};
    if (!mslice_t(q, &bufs[0], &offs[0], "mqa q") || !mslice_t(kv, &bufs[1], &offs[1], "mqa kv") ||
        !mslice_t(slots, &bufs[2], &offs[2], "mqa slots") || !mslice_t(len, &bufs[3], &offs[3], "mqa len") ||
        !mslice_t(out, &bufs[4], &offs[4], "mqa out"))
        return RAD_E_STRIDE;
    if (oq) {
        if (!mslice_t(oq, &bufs[5], &offs[5], "mqa oq") || !mslice_t(os, &bufs[6], &offs[6], "mqa os"))
            return RAD_E_STRIDE;
    } else {
        bufs[5] = bufs[4]; offs[5] = offs[4];
        bufs[6] = bufs[4]; offs[6] = offs[4];
    }
    DsMqaA aa{};
    aa.q_r = q_r; aa.q_h = q_h; aa.o_r = o_r; aa.o_h = o_h;
    aa.oq_r = oq_r; aa.oq_h = oq_h; aa.os_r = os_r; aa.os_h = os_h;
    aa.kv_p = kv->stride[0] * (fp8 ? 1 : 2); aa.kv_t = kv->stride[2] * (fp8 ? 1 : 2);
    aa.sl_r = slots->stride[0]; aa.sl_c = slots->stride[1]; aa.ln_s = len->stride[0];
    aa.M = (int32_t)M; aa.heads = (int32_t)heads; aa.bs = (int32_t)bs;
    aa.max_sel = (int32_t)slots->shape[1]; aa.max_slots = (int32_t)(kv->shape[0] * bs);
    aa.oq_g = qgroup; aa.scale = (float)scale_d;
    return mrun(fp8 ? P_MQA_FP8 : P_MQA_BF, "mqa_attn_sparse", s, bufs, offs, 7, &aa, sizeof aa, true,
                (uint32_t)M, (uint32_t)heads, 32);
}

static int conv_m75(const RadArgs* a, RadStream s) {
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *cs = r4d_opt(a, 2), *cu = r4d_opt(a, 3),
        *resid = r4d_opt(a, 4), *cidx = r4d_opt(a, 5), *hini = r4d_opt(a, 6), *nacc = r4d_opt(a, 7),
        *y = r4d_opt(a, 8);
    if (!x || !w || !cu || !y) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || w->dtype != RAD_BF16 || y->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (resid && resid->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (cs && cs->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (cu->dtype != RAD_I32 || (cidx && cidx->dtype != RAD_I32) || (hini && hini->dtype != RAD_I32) ||
        (nacc && nacc->dtype != RAD_I32)) return RAD_E_DTYPE;
    const int64_t n = r4d_geti_or(a, "n", 0), wid = r4d_geti_or(a, "width", 0),
                  dil = r4d_geti_or(a, "dilation", 1);
    if (n < 1 || n > INT_MAX || wid < 1 || wid > 5 || dil < 1 || dil > 4) return RAD_E_SHAPE;
    const int64_t hist = (wid - 1) * dil;
    if (hist > 16 || cu->rank != 1 || cu->shape[0] < 2 || cu->stride[0] < 1) return RAD_E_SHAPE;
    const long long N = cu->shape[0] - 1;
    if (N < 1 || N * n > 0xffffffffLL) return RAD_E_SHAPE;
    long long T = 0, ty = 0, tr = 0;
    const long long xld = r4d_rows_pitch(x, n, &T);
    const long long yld = r4d_rows_pitch(y, n, &ty);
    if (xld < 0 || yld < 0 || T < 1 || ty < T || xld < n || yld < n) return RAD_E_SHAPE;
    long long rld = 0;
    if (resid) {
        rld = r4d_rows_pitch(resid, n, &tr);
        if (rld < 0 || tr < T || rld < n) return RAD_E_SHAPE;
    }
    if (w->rank != 2 || w->shape[1] != wid || w->shape[0] < n || w->stride[1] < 1 || w->stride[0] < 1)
        return RAD_E_SHAPE;
    int64_t sidx_s = 0, hini_s = 0, nacc_s = 0;
    auto opt_idx = [&](const RadTensor* t, int64_t* st) -> bool {
        if (!t) return true;
        if (t->rank != 1 || t->shape[0] < N || t->stride[0] < 1) return false;
        *st = t->stride[0];
        return true;
    };
    if (!opt_idx(cidx, &sidx_s) || !opt_idx(hini, &hini_s) || !opt_idx(nacc, &nacc_s)) return RAD_E_SHAPE;
    const int has_cs = (cs && hist > 0);
    int64_t cs_slot = 0, cs_ch = 0, cs_tok = 0;
    if (has_cs) {
        if (cs->rank != 3 || cs->shape[1] < n || cs->shape[2] < hist || cs->stride[0] < 1 ||
            cs->stride[1] < 1 || cs->stride[2] < 1) return RAD_E_SHAPE;
        cs_slot = cs->stride[0]; cs_ch = cs->stride[1]; cs_tok = cs->stride[2];
    }
    void* bufs[9] = {nullptr};
    int64_t offs[9] = {0};
    if (!mslice_t(x, &bufs[0], &offs[0], "ple_conv x") || !mslice_t(w, &bufs[1], &offs[1], "ple_conv w") ||
        !mslice_t(cu, &bufs[3], &offs[3], "ple_conv cu") || !mslice_t(y, &bufs[8], &offs[8], "ple_conv y"))
        return RAD_E_STRIDE;
    auto opt_m = [&](const RadTensor* t, int slot, const char* who) -> bool {
        if (t) return mslice_t(t, &bufs[slot], &offs[slot], who);
        bufs[slot] = bufs[8]; offs[slot] = offs[8];
        return true;
    };
    if (has_cs) { if (!mslice_t(cs, &bufs[2], &offs[2], "ple_conv cs")) return RAD_E_STRIDE; }
    else { bufs[2] = bufs[8]; offs[2] = offs[8]; }
    if (!opt_m(resid, 4, "ple_conv resid") || !opt_m(cidx, 5, "ple_conv cidx") ||
        !opt_m(hini, 6, "ple_conv hini") || !opt_m(nacc, 7, "ple_conv nacc")) return RAD_E_STRIDE;
    DsConvA aa{};
    aa.xld = xld; aa.yld = yld; aa.rld = rld; aa.wrow = w->stride[0]; aa.wcol = w->stride[1];
    aa.cs_slot = cs_slot; aa.cs_ch = cs_ch; aa.cs_tok = cs_tok; aa.cus = cu->stride[0];
    aa.sidx_s = sidx_s; aa.hini_s = hini_s; aa.nacc_s = nacc_s;
    aa.n = (int32_t)n; aa.wid = (int32_t)wid; aa.dil = (int32_t)dil; aa.hist = (int32_t)hist;
    aa.N = (int32_t)N; aa.slen_state = (int32_t)hist;
    aa.has_res = resid ? 1 : 0; aa.has_sidx = cidx ? 1 : 0; aa.has_hini = hini ? 1 : 0;
    aa.has_nacc = nacc ? 1 : 0; aa.has_cs = has_cs;
    const long long total = N * n;
    const long long gx = (total + 255) / 256;
    if (gx < 1 || gx > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_CONV, "ple_conv", s, bufs, offs, 9, &aa, sizeof aa, true,
                (uint32_t)gx, 1, 256);
}

static inline int64_t mtl_gdp_rows(const RadTensor* t, int64_t T, int64_t width) {
    if (!t || !t->data || t->rank < 1 || t->shape[0] != T) return -1;
    int64_t inner = 1;
    for (uint32_t i = 1; i < t->rank; ++i) inner *= t->shape[i];
    if (inner != width) return -1;
    int64_t span = 1;
    for (int i = (int)t->rank - 1; i >= 1; --i) {
        if (t->shape[i] != 1 && t->stride[i] != span) return -1;
        span *= t->shape[i];
    }
    return t->rank >= 2 ? t->stride[0] : width;
}

static int gdp_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 12) return RAD_E_INVAL;
    for (int i = 0; i < 10; ++i)
        if (!r4d_opt(a, i)) return RAD_E_INVAL;
    const RadTensor *q = r4d_opt(a, 0), *k = r4d_opt(a, 1), *v = r4d_opt(a, 2), *ga = r4d_opt(a, 3),
        *gb = r4d_opt(a, 4), *al = r4d_opt(a, 5), *dt = r4d_opt(a, 6), *st = r4d_opt(a, 7),
        *idx = r4d_opt(a, 8), *cu = r4d_opt(a, 9), *init = r4d_opt(a, 10), *o = r4d_opt(a, 11);
    if (!o || !o->data) return RAD_E_INVAL;
    const int64_t H = r4d_geti_or(a, "heads", 0), K = r4d_geti_or(a, "head_k", 0),
                  V = r4d_geti_or(a, "head_v", 0), hh = r4d_geti_or(a, "householder", 0);
    if (K != 128 || V < 32 || V > 128 || V % 32 || hh < 2 || hh > 4 || H < 1 || H > 65535)
        return RAD_E_SHAPE;
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || ga->dtype != RAD_BF16 ||
        gb->dtype != RAD_BF16 || o->dtype != RAD_BF16 || al->dtype != RAD_F32 || dt->dtype != RAD_F32 ||
        st->dtype != RAD_F32 || idx->dtype != RAD_I32 || cu->dtype != RAD_I32) return RAD_E_DTYPE;
    if (init && init->dtype != RAD_I32) return RAD_E_DTYPE;
    const double scale_d = r4d_getf(a, "scale", 1.0), eps_d = r4d_getf(a, "l2_eps", 1e-6),
                 lower_d = r4d_getf(a, "lower_bound", -INFINITY);
    if (!std::isfinite(scale_d) || !std::isfinite(eps_d) || eps_d <= 0.0 || std::isnan(lower_d) ||
        lower_d > 0.0) return RAD_E_SHAPE;
    if (cu->rank != 1 || cu->shape[0] < 2 || cu->stride[0] < 1) return RAD_E_SHAPE;
    const int64_t N = cu->shape[0] - 1;
    if (N < 1 || N > 65535) return RAD_E_SHAPE;
    const int64_t T = q->rank >= 1 ? q->shape[0] : 0;
    if (T < 1 || T * hh >= (1LL << 31)) return RAD_E_SHAPE;
    auto fits_i32 = [](int64_t x) { return x >= 0 && x <= 0x7fffffffLL; };
    const int64_t qp = mtl_gdp_rows(q, T, H * K), kp = mtl_gdp_rows(k, T, H * hh * K),
                  vp = mtl_gdp_rows(v, T, H * hh * V), ap = mtl_gdp_rows(ga, T, H),
                  bp = mtl_gdp_rows(gb, T, H * hh), op = mtl_gdp_rows(o, T, H * V);
    if (qp < 0 || kp < 0 || vp < 0 || ap < 0 || bp < 0 || op < 0) return RAD_E_SHAPE;
    if (!fits_i32(qp) || !fits_i32(kp) || !fits_i32(vp) || !fits_i32(ap) || !fits_i32(bp) || !fits_i32(op))
        return RAD_E_STRIDE;
    if (r4d_numel(al) != H || r4d_numel(dt) != H || !r4d_contig(al) || !r4d_contig(dt))
        return RAD_E_SHAPE;
    if (st->rank != 4 || st->shape[1] != H || st->shape[2] != V || st->shape[3] != K ||
        !fits_i32(st->shape[0]) || st->stride[3] != 1 || st->stride[2] != K ||
        st->stride[0] < 1 || st->stride[1] < 1 || !fits_i32(st->stride[0]) || !fits_i32(st->stride[1]))
        return RAD_E_SHAPE;
    if (idx->rank != 2 || idx->shape[0] < N || idx->shape[1] < 1 || !fits_i32(idx->shape[1]) ||
        !fits_i32(idx->stride[0]) || idx->stride[1] < 1) return RAD_E_SHAPE;
    if (init && (r4d_numel(init) < N || !r4d_contig(init))) return RAD_E_SHAPE;
    void* bufs[12] = {nullptr};
    int64_t offs[12] = {0};
    if (!mslice_t(q, &bufs[0], &offs[0], "gdp q") || !mslice_t(k, &bufs[1], &offs[1], "gdp k") ||
        !mslice_t(v, &bufs[2], &offs[2], "gdp v") || !mslice_t(ga, &bufs[3], &offs[3], "gdp a") ||
        !mslice_t(gb, &bufs[4], &offs[4], "gdp b") || !mslice_t(al, &bufs[5], &offs[5], "gdp alog") ||
        !mslice_t(dt, &bufs[6], &offs[6], "gdp dtb") || !mslice_t(st, &bufs[7], &offs[7], "gdp state") ||
        !mslice_t(idx, &bufs[8], &offs[8], "gdp idx") || !mslice_t(cu, &bufs[9], &offs[9], "gdp cu") ||
        !mslice_t(o, &bufs[11], &offs[11], "gdp out"))
        return RAD_E_STRIDE;
    if (init) {
        if (!mslice_t(init, &bufs[10], &offs[10], "gdp init")) return RAD_E_STRIDE;
    } else { bufs[10] = bufs[11]; offs[10] = offs[11]; }
    DsGdpA aa{};
    aa.qp = qp; aa.kp = kp; aa.vp = vp; aa.ap = ap; aa.bp = bp; aa.op = op;
    aa.ss0 = st->stride[0]; aa.ss1 = st->stride[1]; aa.is0 = idx->stride[0]; aa.is1 = idx->stride[1];
    aa.H = (int32_t)H; aa.K = (int32_t)K; aa.V = (int32_t)V; aa.N = (int32_t)N;
    aa.slots = (int32_t)st->shape[0]; aa.hh = (int32_t)hh; aa.hi = init ? 1 : 0;
    const int64_t splits = (V % 16) == 0 ? V / 16 : 1, rpg = V / splits;
    aa.rpg = (int32_t)rpg;
    aa.scale = (float)scale_d; aa.eps = (float)eps_d; aa.lower = (float)lower_d;
    return mrun(P_GDP, "gdp_chunk", s, bufs, offs, 12, &aa, sizeof aa, true,
                (uint32_t)(H * splits), (uint32_t)N, (uint32_t)(rpg * 8));
}

static int relu2_m75(const RadArgs* a, RadStream s) {
    const RadTensor *x = r4d_opt(a, 0), *y = r4d_opt(a, 1);
    if (!x || !y) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const int64_t n = r4d_geti_or(a, "n", 0);
    const double lim = r4d_getf(a, "limit", 0.0);
    const int round = r4d_geti_or(a, "round", 0) != 0 ? 1 : 0;
    if (n < 1 || n > INT_MAX || !std::isfinite(lim) || lim <= 0.0) return RAD_E_SHAPE;
    long long M = 0, Mx = 0;
    const long long yp = r4d_rows_pitch(y, n, &M), xp = r4d_rows_pitch(x, n, &Mx);
    if (yp < 0 || xp < 0) return RAD_E_STRIDE;
    if (M < 1 || Mx < M || yp < n || xp < n) return RAD_E_SHAPE;
    const int64_t total = (int64_t)M * n;
    if (total < 1 || total > 0xffffffffLL) return RAD_E_SHAPE;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (!mslice_t(x, &bufs[0], &offs[0], "relu2 x") || !mslice_t(y, &bufs[1], &offs[1], "relu2 y"))
        return RAD_E_SHAPE;
    DsReluA aa{};
    aa.xp = xp; aa.yp = yp; aa.total = total; aa.n = (int32_t)n; aa.round = round; aa.limit = (float)lim;
    const long long gx = (total + 255) / 256;
    if (gx < 1 || gx > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_RELU2, "relu2_clamped", s, bufs, offs, 2, &aa, sizeof aa, true,
                (uint32_t)gx, 1, 256);
}

/* Slice 124: NemoChonk wide-residual read/write and rmsnorm_quant_fp8 on Metal. */
static int wres_read_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *st = r4d_opt(a, 0), *r = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!st || !r || !y || !st->data || !r->data || !y->data) return RAD_E_INVAL;
    if (st->dtype != RAD_BF16 || y->dtype != RAD_BF16 || (r->dtype != RAD_F32 && r->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    const int64_t n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    if (n < 1 || ns < 1 || ns > 8 || n > INT32_MAX || ns * n > INT32_MAX) return RAD_E_SHAPE;
    long long rows = 0, srows = 0;
    const long long yld = r4d_rows_pitch(y, n, &rows), sld = r4d_rows_pitch(st, ns * n, &srows);
    if (yld < 0 || sld < 0) return RAD_E_STRIDE;
    if (rows < 1 || srows < rows || r4d_numel(r) < ns) return RAD_E_SHAPE;
    const long long lst = r->rank >= 1 && r->stride[r->rank - 1] > 0 ? r->stride[r->rank - 1] : 1;
    if (rows > INT32_MAX || lst > INT32_MAX) return RAD_E_STRIDE;
    void* bufs[4] = {nullptr};
    int64_t offs[4] = {0};
    if (!mslice_t(st, &bufs[0], &offs[0], "wres_read s") || !mslice_t(r, &bufs[1], &offs[1], "wres_read logits") ||
        !mslice_t(y, &bufs[2], &offs[2], "wres_read y"))
        return RAD_E_STRIDE;
    DsWresReadA aa{};
    aa.M = rows; aa.n = n; aa.ns = ns; aa.sld = sld; aa.yld = yld; aa.lst = lst;
    aa.lbf16 = r->dtype == RAD_BF16 ? 1 : 0;
    const long long total = rows * n, gx = (total + 255) / 256;
    if (gx < 1 || gx > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_WRES_R, "wres_read", s, bufs, offs, 3, &aa, sizeof aa, true,
                (uint32_t)gx, 1, 256);
}

static int wres_write_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *u = r4d_opt(a, 0), *u2 = r4d_opt(a, 1), *wl = r4d_opt(a, 2), *rl = r4d_opt(a, 3),
                    *st = r4d_opt(a, 4);
    if (!u || !wl || !rl || !st || !u->data || !st->data) return RAD_E_INVAL;
    if (u->dtype != RAD_BF16 || st->dtype != RAD_BF16 || (u2 && u2->dtype != RAD_BF16) ||
        (wl->dtype != RAD_F32 && wl->dtype != RAD_BF16) || (rl->dtype != RAD_F32 && rl->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    const int64_t n = r4d_geti_or(a, "n", 0), ns = r4d_geti_or(a, "streams", 0);
    if (n < 1 || ns < 1 || ns > 8 || n > INT32_MAX || ns * n > INT32_MAX) return RAD_E_SHAPE;
    const double mf = r4d_getf(a, "max_forget", -1.0);
    if (!(mf >= 0.0 && mf <= 1.0)) return RAD_E_INVAL;
    long long rows = 0, urows = 0, u2rows = 0;
    const long long sld = r4d_rows_pitch(st, ns * n, &rows), uld = r4d_rows_pitch(u, n, &urows);
    const long long u2ld = u2 ? r4d_rows_pitch(u2, n, &u2rows) : 0;
    if (sld < 0 || uld < 0 || u2ld < 0) return RAD_E_STRIDE;
    if (rows < 1 || urows < rows || (u2 && u2rows < rows) || r4d_numel(wl) < ns || r4d_numel(rl) < ns)
        return RAD_E_SHAPE;
    const long long wst = wl->rank >= 1 && wl->stride[wl->rank - 1] > 0 ? wl->stride[wl->rank - 1] : 1;
    const long long rst = rl->rank >= 1 && rl->stride[rl->rank - 1] > 0 ? rl->stride[rl->rank - 1] : 1;
    if (rows > INT32_MAX || wst > INT32_MAX || rst > INT32_MAX) return RAD_E_STRIDE;
    void* bufs[6] = {nullptr};
    int64_t offs[6] = {0};
    if (!mslice_t(u, &bufs[0], &offs[0], "wres_write u") || !mslice_t(wl, &bufs[2], &offs[2], "wres_write wl") ||
        !mslice_t(rl, &bufs[3], &offs[3], "wres_write rl") || !mslice_t(st, &bufs[4], &offs[4], "wres_write s"))
        return RAD_E_STRIDE;
    const bool has_u2 = u2 && u2->data;
    if (has_u2) {
        if (!mslice_t(u2, &bufs[1], &offs[1], "wres_write u2")) return RAD_E_STRIDE;
    } else {
        bufs[1] = bufs[0]; offs[1] = offs[0];
    }
    DsWresWriteA aa{};
    aa.M = rows; aa.n = n; aa.ns = ns; aa.uld = uld; aa.u2ld = u2ld; aa.sld = sld; aa.wst = wst; aa.rst = rst;
    aa.wbf16 = wl->dtype == RAD_BF16 ? 1 : 0; aa.rbf16 = rl->dtype == RAD_BF16 ? 1 : 0;
    aa.has_u2 = has_u2 ? 1 : 0; aa.mf = (float)mf;
    const long long total = rows * n, gx = (total + 255) / 256;
    if (gx < 1 || gx > UINT32_MAX) return RAD_E_SHAPE;
    return mrun(P_WRES_W, "wres_write", s, bufs, offs, 5, &aa, sizeof aa, true,
                (uint32_t)gx, 1, 256);
}

static int rmsnorm_quant_fp8_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *rs = r4d_opt(a, 1), *w = r4d_opt(a, 2), *q = r4d_opt(a, 3),
                    *sc = r4d_opt(a, 4), *y = r4d_opt(a, 5);
    if (!x || !w || !q || !sc || !x->data || !w->data || !q->data || !sc->data) return RAD_E_INVAL;
    rs = rs && rs->data ? rs : nullptr;
    y = y && y->data ? y : nullptr;
    if (x->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32 ||
        (w->dtype != RAD_F32 && w->dtype != RAD_BF16) || (rs && rs->dtype != RAD_BF16) ||
        (y && y->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (x->rank != 2 || q->rank != 2 || sc->rank != 2 || (rs && rs->rank != 2) || (y && y->rank != 2))
        return RAD_E_SHAPE;
    const int64_t M = x->shape[0], n = x->shape[1];
    if (M < 1 || n < 1 || (n & 3) || M > INT32_MAX || n > INT32_MAX) return RAD_E_SHAPE;
    if (r4d_geti_or(a, "group", 128) != 128 || r4d_numel(w) != n) return RAD_E_SHAPE;
    const int64_t nkb = (n + 127) / 128;
    if (q->shape[0] != M || q->shape[1] != n || sc->shape[0] != M || sc->shape[1] != nkb) return RAD_E_SHAPE;
    if (y && (y->shape[0] != M || y->shape[1] != n)) return RAD_E_SHAPE;
    if (rs && (rs->shape[0] != M || rs->shape[1] != n)) return RAD_E_SHAPE;
    const long long xp = r4d_row_pitch(x), qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc);
    const long long yp = y ? r4d_row_pitch(y) : 0, rp = rs ? r4d_row_pitch(rs) : 0;
    if (xp < 0 || qp < 0 || sp < 0 || yp < 0 || rp < 0) return RAD_E_STRIDE;
    if (xp > INT32_MAX || qp > INT32_MAX || sp > INT32_MAX || yp > INT32_MAX || rp > INT32_MAX)
        return RAD_E_STRIDE;
    void* bufs[7] = {nullptr};
    int64_t offs[7] = {0};
    if (!mslice_t(x, &bufs[0], &offs[0], "rmsnorm_quant x") || !mslice_t(w, &bufs[2], &offs[2], "rmsnorm_quant w") ||
        !mslice_t(q, &bufs[3], &offs[3], "rmsnorm_quant q") || !mslice_t(sc, &bufs[4], &offs[4], "rmsnorm_quant scale"))
        return RAD_E_STRIDE;
    if (rs) {
        if (!mslice_t(rs, &bufs[1], &offs[1], "rmsnorm_quant res")) return RAD_E_STRIDE;
    } else {
        bufs[1] = bufs[0]; offs[1] = offs[0];
    }
    if (y) {
        if (!mslice_t(y, &bufs[5], &offs[5], "rmsnorm_quant y")) return RAD_E_STRIDE;
    } else {
        bufs[5] = bufs[0]; offs[5] = offs[0];
    }
    DsRmQnA aa{};
    aa.M = M; aa.n = n; aa.xp = xp; aa.rp = rp; aa.sp = sp; aa.qp = qp; aa.yp = yp; aa.nkb = nkb;
    aa.wf32 = w->dtype == RAD_F32 ? 1 : 0; aa.has_res = rs ? 1 : 0; aa.has_y = y ? 1 : 0;
    aa.eps = (float)r4d_getf(a, "eps", 1e-6); aa.wadd = (float)r4d_getf(a, "wadd", 0.0);
    return mrun(P_RMQ, "rmsnorm_quant_fp8", s, bufs, offs, 6, &aa, sizeof aa, true,
                (uint32_t)M, 1, 256);
}

/* Slice 126: fused wres_read + rmsnorm_quant_fp8. */
static int wres_quant_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *st = r4d_opt(a, 0), *lg = r4d_opt(a, 1), *w = r4d_opt(a, 2);
    const RadTensor *q = r4d_opt(a, 3), *sc = r4d_opt(a, 4), *y = r4d_opt(a, 5);
    if (!st || !lg || !w || !q || !sc || !st->data || !lg->data || !w->data || !q->data ||
        !sc->data) return RAD_E_INVAL;
    y = y && y->data ? y : nullptr;
    if (st->dtype != RAD_BF16 || q->dtype != RAD_F8E4M3 || sc->dtype != RAD_F32 ||
        (lg->dtype != RAD_F32 && lg->dtype != RAD_BF16) ||
        (w->dtype != RAD_F32 && w->dtype != RAD_BF16) || (y && y->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (st->rank != 2 || q->rank != 2 || sc->rank != 2 || (y && y->rank != 2)) return RAD_E_SHAPE;
    const int64_t M = q->shape[0], n = q->shape[1], ns = r4d_geti_or(a, "streams", 0);
    if (M < 1 || n < 1 || ns < 1 || ns > 8 || (n & 127) || M > INT32_MAX || n > INT32_MAX ||
        r4d_geti_or(a, "group", 128) != 128 || rad_tensor_numel(w) != (uint64_t)n ||
        r4d_numel(lg) < (uint64_t)ns) return RAD_E_SHAPE;
    const int64_t nkb = n / 128;
    if (sc->shape[0] != M || sc->shape[1] != nkb || (y && (y->shape[0] != M || y->shape[1] != n)))
        return RAD_E_SHAPE;
    long long srows = 0, sld = r4d_rows_pitch(st, ns * n, &srows);
    const long long qp = r4d_row_pitch(q), sp = r4d_row_pitch(sc), yp = y ? r4d_row_pitch(y) : 0;
    if (sld < 0 || qp < 0 || sp < 0 || yp < 0 || srows < M || sld > INT32_MAX || qp > INT32_MAX ||
        sp > INT32_MAX || yp > INT32_MAX) return RAD_E_STRIDE;
    const long long lst = lg->rank >= 1 && lg->stride[lg->rank - 1] > 0 ? lg->stride[lg->rank - 1] : 1;
    void* bufs[7] = {nullptr};
    int64_t offs[7] = {0};
    if (!mslice_t(st, &bufs[0], &offs[0], "wres_q s") || !mslice_t(lg, &bufs[1], &offs[1], "wres_q logit") ||
        !mslice_t(w, &bufs[2], &offs[2], "wres_q w") || !mslice_t(q, &bufs[3], &offs[3], "wres_q q") ||
        !mslice_t(sc, &bufs[4], &offs[4], "wres_q scale")) return RAD_E_STRIDE;
    if (y) {
        if (!mslice_t(y, &bufs[5], &offs[5], "wres_q y")) return RAD_E_STRIDE;
    } else { bufs[5] = bufs[0]; offs[5] = offs[0]; }
    DsWresQnA aa{};
    aa.M = M; aa.n = n; aa.ns = ns; aa.sld = sld; aa.lst = lst; aa.qp = qp; aa.sp = sp; aa.yp = yp;
    aa.nkb = nkb; aa.lbf16 = lg->dtype == RAD_BF16 ? 1 : 0; aa.wf32 = w->dtype == RAD_F32 ? 1 : 0;
    aa.has_y = y ? 1 : 0; aa.eps = (float)r4d_getf(a, "eps", 1e-6);
    aa.wadd = (float)r4d_getf(a, "wadd", 0.0);
    return mrun(P_WRES_Q, "wres_read_rmsnorm_quant_fp8", s, bufs, offs, 6, &aa, sizeof aa, true,
                (uint32_t)M, 1, 256);
}

/* Slice 126: embed_lookup (plain bf16 table) on Metal. */
static int embed_lookup_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *tok = r4d_opt(a, 0), *wte = r4d_opt(a, 1), *x = r4d_opt(a, 2);
    if (!tok || !wte || !x || !tok->data || !wte->data || !x->data) return RAD_E_INVAL;
    const int64_t E = r4d_geti_or(a, "n_embd", 0), V = r4d_geti_or(a, "n_vocab", 0),
                  voff = r4d_geti_or(a, "vocab_offset", 0);
    if (E < 1 || V < 1 || voff < 0 || E > INT32_MAX || V > INT32_MAX || voff > INT32_MAX)
        return RAD_E_SHAPE;
    if ((tok->dtype != RAD_I32 && tok->dtype != RAD_I64) || wte->dtype != RAD_BF16 ||
        x->dtype != RAD_BF16) return RAD_E_DTYPE;
    long long M = 0, wrows = 0;
    const long long xr = r4d_rows_pitch(x, E, &M), wr = r4d_rows_pitch(wte, E, &wrows);
    if (xr < 0 || wr < 0) return RAD_E_STRIDE;
    if (M < 1 || wrows < V || rad_tensor_numel(tok) < (uint64_t)M || !r4d_contig(tok) ||
        xr > INT32_MAX || wr > INT32_MAX || M * E > 0xffffffffLL) return RAD_E_SHAPE;
    void* bufs[4] = {nullptr};
    int64_t offs[4] = {0};
    if (!mslice_t(tok, &bufs[0], &offs[0], "embed tok") || !mslice_t(wte, &bufs[1], &offs[1], "embed wte") ||
        !mslice_t(x, &bufs[2], &offs[2], "embed x")) return RAD_E_STRIDE;
    DsEmbLookupA aa{};
    aa.M = M; aa.E = E; aa.wr = wr; aa.xr = xr; aa.lst = 1; aa.V = (int32_t)V; aa.voff = (int32_t)voff;
    aa.t64 = tok->dtype == RAD_I64 ? 1 : 0; aa.mult = (float)r4d_getf(a, "mult", 1.0);
    if (M * E > 0xffffffffLL) return RAD_E_SHAPE;
    const uint32_t gx = (uint32_t)M;
    return mrun(P_EMB_BF, "embed_lookup", s, bufs, offs, 3, &aa, sizeof aa, true,
                gx, 1, 256);
}

/* Slice 126: hc_enter on Metal. */
static int hc_enter_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *h = r4d_opt(a, 1);
    if (!x || !h || !x->data || !h->data) return RAD_E_INVAL;
    const int64_t n = r4d_geti_or(a, "n", 0), hc = r4d_geti_or(a, "hc", 0);
    if (n < 1 || hc < 2 || hc > 8 || n > INT32_MAX || x->dtype != RAD_BF16 || h->dtype != RAD_BF16)
        return RAD_E_SHAPE;
    long long M = 0, hrows = 0;
    const long long xp = r4d_rows_pitch(x, n, &M), hp = r4d_rows_pitch(h, hc * n, &hrows);
    if (xp < 0 || hp < 0) return RAD_E_STRIDE;
    if (M < 1 || hrows < M || xp < n || hp < hc * n || xp > INT32_MAX || hp > INT32_MAX ||
        M * n > 0xffffffffLL) return RAD_E_SHAPE;
    void* bufs[3] = {nullptr};
    int64_t offs[3] = {0};
    if (!mslice_t(x, &bufs[0], &offs[0], "hc_enter x") || !mslice_t(h, &bufs[1], &offs[1], "hc_enter h"))
        return RAD_E_STRIDE;
    DsHcEnterA aa{};
    aa.M = M; aa.n = n; aa.xp = xp; aa.hp = hp; aa.hc = (int32_t)hc;
    const uint32_t gx = (uint32_t)M;
    return mrun(P_HC_ENTER, "hc_enter", s, bufs, offs, 2, &aa, sizeof aa, true,
                gx, 1, 256);
}

/* Slice 126: kv_store_fp8ds on Metal. */
static int kv_store_fp8ds_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 4) return RAD_E_INVAL;
    const RadTensor *k = r4d_opt(a, 0), *v = r4d_opt(a, 1), *sm = r4d_opt(a, 2), *kv = r4d_opt(a, 3);
    if (!k || !v || !sm || !kv || !k->data || !v->data || !sm->data || !kv->data)
        return RAD_E_INVAL;
    const int64_t D = r4d_geti_or(a, "head_dim", 0), bs = r4d_geti_or(a, "block_size", 0);
    if (D < 128 || D % 128 || D > 4096 || bs < 1 || bs > INT32_MAX) return RAD_E_SHAPE;
    if ((k->dtype != RAD_BF16 && k->dtype != RAD_F16 && k->dtype != RAD_F32) || v->dtype != k->dtype)
        return RAD_E_DTYPE;
    if (kv->dtype != RAD_U8 || (sm->dtype != RAD_I32 && sm->dtype != RAD_I64)) return RAD_E_DTYPE;
    const int64_t groups = 2 * D / 128, row = 2 * D + 4 * groups;
    if (kv->rank != 4 || kv->shape[0] < 1 || kv->shape[1] != 1 || kv->shape[2] != bs ||
        kv->shape[3] < row || kv->stride[3] != 1 || kv->stride[2] < row ||
        kv->stride[0] < bs * kv->stride[2]) return RAD_E_SHAPE;
    if (sm->rank < 1 || sm->stride[sm->rank - 1] != 1) return RAD_E_SHAPE;
    for (int i = (int)sm->rank - 2; i >= 0; --i)
        if (sm->stride[i] != sm->stride[i + 1] * sm->shape[i + 1]) return RAD_E_SHAPE;
    const long long Mt = (long long)rad_tensor_numel(sm);
    const int64_t pm = r4d_geti_or(a, "M", 0);
    const long long M = pm > 0 && pm < Mt ? pm : Mt;
    if (M < 1 || M > INT32_MAX) return RAD_E_SHAPE;
    auto parse_rows = [&](const RadTensor* t, long long* rows, long long* per, long long* pit) -> bool {
        if (t->rank == 3 && t->shape[0] >= 1 && t->shape[1] == 1 && t->shape[2] == D &&
            t->stride[2] == 1 && t->stride[0] >= D) {
            *rows = t->shape[0]; *per = 1; *pit = t->stride[0]; return true;
        }
        if (t->rank == 2 && t->shape[0] >= 1 && t->shape[1] >= D && t->shape[1] % D == 0 &&
            t->stride[1] == 1 && t->stride[0] >= t->shape[1]) {
            *rows = t->shape[0]; *per = t->shape[1] / D; *pit = t->stride[0]; return true;
        }
        return false;
    };
    long long kr = 0, vrow = 0, kper = 0, kpit = 0, vper = 0, vpit = 0;
    if (!parse_rows(k, &kr, &kper, &kpit) || !parse_rows(v, &vrow, &vper, &vpit))
        return RAD_E_SHAPE;
    if (kr < M || vrow < M || kpit > INT32_MAX || vpit > INT32_MAX) return RAD_E_SHAPE;
    const long long slots = kv->shape[0] * bs;
    if (slots < 1 || kpit < D || vpit < D || kv->stride[0] > INT32_MAX || kv->stride[2] > INT32_MAX)
        return RAD_E_SHAPE;
    void* bufs[5] = {nullptr};
    int64_t offs[5] = {0};
    if (!mslice_t(k, &bufs[0], &offs[0], "kv_fp8 k") || !mslice_t(v, &bufs[1], &offs[1], "kv_fp8 v") ||
        !mslice_t(sm, &bufs[2], &offs[2], "kv_fp8 slots") || !mslice_t(kv, &bufs[3], &offs[3], "kv_fp8 cache"))
        return RAD_E_STRIDE;
    DsKvFp8dsA aa{};
    aa.M = M; aa.D = D; aa.bs = bs; aa.slots = slots; aa.kvp = kv->stride[0]; aa.kvt = kv->stride[2];
    aa.kper = kper; aa.kpit = kpit; aa.vper = vper; aa.vpit = vpit;
    aa.groups = (int32_t)groups; aa.sm64 = sm->dtype == RAD_I64 ? 1 : 0;
    aa.kdt = k->dtype == RAD_BF16 ? 0 : (k->dtype == RAD_F16 ? 1 : 2);
    return mrun(P_KV_FP8DS, "kv_store_fp8ds", s, bufs, offs, 4, &aa, sizeof aa, true,
                (uint32_t)M, 1, 128);
}

/* Slice 124: gdp_update on Metal (fused conv + fused [a|b] anchor verify path; V=64). */
static int gdp_update_m75(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 13) return RAD_E_INVAL;
    const RadTensor *q = r4d_opt(a, 0), *k = r4d_opt(a, 1), *v = r4d_opt(a, 2), *ga = r4d_opt(a, 3),
                    *gb = r4d_opt(a, 4), *al = r4d_opt(a, 5), *dt = r4d_opt(a, 6), *st = r4d_opt(a, 7),
                    *idx = r4d_opt(a, 8), *cu = r4d_opt(a, 9), *acc = r4d_opt(a, 10), *hini = r4d_opt(a, 11),
                    *o = r4d_opt(a, 12);
    if (!q || !k || !v || !al || !dt || !st || !idx || !cu || !o || !q->data || !o->data) return RAD_E_INVAL;
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 || o->dtype != RAD_BF16 ||
        al->dtype != RAD_F32 || dt->dtype != RAD_F32 || st->dtype != RAD_F32 || idx->dtype != RAD_I32 ||
        cu->dtype != RAD_I32 || (acc && acc->dtype != RAD_I32) || (hini && hini->dtype != RAD_I32))
        return RAD_E_DTYPE;
    const RadTensor* cw = a->n_t > 13 ? r4d_opt(a, 13) : nullptr;
    const RadTensor* cs = a->n_t > 14 ? r4d_opt(a, 14) : nullptr;
    const RadTensor* cidx = a->n_t > 15 ? r4d_opt(a, 15) : nullptr;
    const RadTensor* in_x = a->n_t > 16 ? r4d_opt(a, 16) : nullptr;
    const RadTensor* ab_w = a->n_t > 17 ? r4d_opt(a, 17) : nullptr;
    const RadTensor* zg = a->n_t > 18 ? r4d_opt(a, 18) : nullptr;
    const RadTensor* gw = a->n_t > 19 ? r4d_opt(a, 19) : nullptr;
    const RadTensor* oq = a->n_t > 20 ? r4d_opt(a, 20) : nullptr;
    const RadTensor* os = a->n_t > 21 ? r4d_opt(a, 21) : nullptr;
    if ((zg && zg->data) || (gw && gw->data) || (oq && oq->data) || (os && os->data))
        return RAD_E_UNSUPPORTED;
    const int64_t H = r4d_geti_or(a, "heads", 0), K = r4d_geti_or(a, "head_k", 0),
                  V = r4d_geti_or(a, "head_v", 0), hh = r4d_geti_or(a, "householder", 0);
    if (K != 128 || V != 64 || hh < 1 || hh > 4 || H < 1 || H > 65535) return RAD_E_SHAPE;
    const char* mds = r4d_gets(a, "mode");
    const int verify = mds && !std::strcmp(mds, "verify");
    const char* sfs = r4d_gets(a, "state_form");
    const int anchor = sfs && !std::strcmp(sfs, "anchor");
    const double scale_d = r4d_getf(a, "scale", 1.0), eps_d = r4d_getf(a, "l2_eps", 1e-6),
                 lower_d = r4d_getf(a, "lower_bound", -INFINITY);
    if (!std::isfinite(scale_d) || !std::isfinite(eps_d) || eps_d <= 0.0 || std::isnan(lower_d) ||
        lower_d > 0.0) return RAD_E_SHAPE;
    if (!cu->data || cu->rank != 1 || cu->shape[0] < 2 || cu->stride[0] != 1) return RAD_E_SHAPE;
    const long long N = cu->shape[0] - 1;
    if (N < 1 || N > 65535) return RAD_E_SHAPE;
    const long long T = q->rank >= 1 ? q->shape[0] : 0;
    if (T < 1 || T * hh >= (1LL << 31)) return RAD_E_SHAPE;
    auto fits_i32 = [](long long x) { return x >= 0 && x <= 0x7fffffffLL; };
    const long long qp = mtl_gdp_rows(q, T, H * K), kp = mtl_gdp_rows(k, T, H * hh * K),
                  vp = mtl_gdp_rows(v, T, H * hh * V), op = mtl_gdp_rows(o, T, H * V);
    if (qp < 0 || kp < 0 || vp < 0 || op < 0) return RAD_E_SHAPE;
    const bool has_ab = in_x && in_x->data && ab_w && ab_w->data;
    if ((in_x && in_x->data) && !(ab_w && ab_w->data)) return RAD_E_INVAL;
    if ((ab_w && ab_w->data) && !(in_x && in_x->data)) return RAD_E_INVAL;
    long long ap = 0, bp = 0;
    if (!has_ab) {
        if (!ga || !gb || !ga->data || !gb->data || ga->dtype != RAD_BF16 || gb->dtype != RAD_BF16)
            return RAD_E_INVAL;
        ap = mtl_gdp_rows(ga, T, H);
        bp = mtl_gdp_rows(gb, T, H * hh);
        if (ap < 0 || bp < 0) return RAD_E_SHAPE;
    }
    const bool has_conv = cw || cs || cidx;
    long long cwld = 0, cs0 = 0, cs1 = 0, cs2 = 0, cslots = 0, cslen = 0;
    if (has_conv) {
        if (!cw || !cs || !cw->data || !cs->data) return RAD_E_INVAL;
        if (cw->dtype != RAD_BF16 || cs->dtype != RAD_BF16 || (cidx && cidx->dtype != RAD_I32))
            return RAD_E_DTYPE;
        const long long conv_dim = H * K + H * hh * K + H * hh * V;
        if (cw->rank != 2 || cw->shape[0] < conv_dim || cw->shape[1] != 4 || cw->stride[1] != 1)
            return RAD_E_SHAPE;
        cwld = cw->stride[0];
        if (cs->rank != 3 || cs->shape[1] < conv_dim || cs->shape[2] < 3) return RAD_E_SHAPE;
        cs0 = cs->stride[0]; cs1 = cs->stride[1]; cs2 = cs->stride[2];
        cslots = cs->shape[0]; cslen = cs->shape[2];
        if (cidx && (r4d_numel(cidx) < N || cidx->stride[cidx->rank - 1] != 1)) return RAD_E_SHAPE;
    }
    long long xp = 0, abp = 0, Kin = 0;
    if (has_ab) {
        if (in_x->dtype != RAD_BF16 || ab_w->dtype != RAD_BF16) return RAD_E_DTYPE;
        if (in_x->rank != 2 || in_x->shape[0] != T || in_x->shape[1] < 1 || in_x->stride[1] != 1)
            return RAD_E_SHAPE;
        Kin = in_x->shape[1];
        if (ab_w->rank != 2 || ab_w->shape[0] != H + H * hh || ab_w->shape[1] != Kin ||
            ab_w->stride[1] != 1) return RAD_E_SHAPE;
        xp = in_x->stride[0]; abp = ab_w->stride[0];
    }
    if (!fits_i32(qp) || !fits_i32(kp) || !fits_i32(vp) || !fits_i32(ap) || !fits_i32(bp) ||
        !fits_i32(op) || !fits_i32(cwld) || !fits_i32(cs0) || !fits_i32(cs1) || !fits_i32(cs2) ||
        !fits_i32(xp) || !fits_i32(abp) || !fits_i32(Kin) || Kin > INT32_MAX)
        return RAD_E_STRIDE;
    if (r4d_numel(al) != H || r4d_numel(dt) != H || !r4d_contig(al) || !r4d_contig(dt))
        return RAD_E_SHAPE;
    if (st->rank != 4 || st->shape[1] != H || st->shape[2] != V || st->shape[3] != K ||
        st->stride[3] != 1 || st->stride[2] != K) return RAD_E_SHAPE;
    if (idx->rank != 2 || idx->shape[0] < N || idx->shape[1] < (anchor ? 4 : 1)) return RAD_E_SHAPE;
    if (acc && (r4d_numel(acc) < (uint64_t)N || !r4d_contig(acc))) return RAD_E_SHAPE;
    if (hini && (r4d_numel(hini) < (uint64_t)N || !r4d_contig(hini))) return RAD_E_SHAPE;
    void* bufs[18] = {nullptr};
    int64_t offs[18] = {0};
    bool ok = mslice_t(q, &bufs[0], &offs[0], "gdp q") && mslice_t(k, &bufs[1], &offs[1], "gdp k") &&
              mslice_t(v, &bufs[2], &offs[2], "gdp v") && mslice_t(al, &bufs[5], &offs[5], "gdp alog") &&
              mslice_t(dt, &bufs[6], &offs[6], "gdp dtb") && mslice_t(st, &bufs[7], &offs[7], "gdp state") &&
              mslice_t(idx, &bufs[8], &offs[8], "gdp idx") && mslice_t(cu, &bufs[9], &offs[9], "gdp cu") &&
              mslice_t(o, &bufs[12], &offs[12], "gdp out");
    if (!ok) return RAD_E_STRIDE;
    if (has_ab) {
        ok = mslice_t(in_x, &bufs[16], &offs[16], "gdp in_x") && mslice_t(ab_w, &bufs[17], &offs[17], "gdp ab_w");
        if (!ok) return RAD_E_STRIDE;
        bufs[3] = bufs[0]; offs[3] = offs[0];
        bufs[4] = bufs[0]; offs[4] = offs[0];
    } else {
        ok = mslice_t(ga, &bufs[3], &offs[3], "gdp a") && mslice_t(gb, &bufs[4], &offs[4], "gdp b");
        if (!ok) return RAD_E_STRIDE;
        bufs[16] = bufs[0]; offs[16] = offs[0];
        bufs[17] = bufs[0]; offs[17] = offs[0];
    }
    if (has_conv) {
        ok = mslice_t(cw, &bufs[13], &offs[13], "gdp cw") && mslice_t(cs, &bufs[14], &offs[14], "gdp cs");
        if (!ok) return RAD_E_STRIDE;
        if (cidx && cidx->data) {
            if (!mslice_t(cidx, &bufs[15], &offs[15], "gdp cidx")) return RAD_E_STRIDE;
        } else {
            bufs[15] = bufs[0]; offs[15] = offs[0];
        }
    } else {
        bufs[13] = bufs[0]; offs[13] = offs[0];
        bufs[14] = bufs[0]; offs[14] = offs[0];
        bufs[15] = bufs[0]; offs[15] = offs[0];
    }
    const bool has_acc = acc && acc->data;
    if (has_acc) {
        if (!mslice_t(acc, &bufs[10], &offs[10], "gdp acc")) return RAD_E_STRIDE;
    } else {
        bufs[10] = bufs[0]; offs[10] = offs[0];
    }
    const bool has_hini = hini && hini->data;
    if (has_hini) {
        if (!mslice_t(hini, &bufs[11], &offs[11], "gdp init")) return RAD_E_STRIDE;
    } else {
        bufs[11] = bufs[0]; offs[11] = offs[0];
    }
    DsGdpUA aa{};
    aa.qp = qp; aa.kp = kp; aa.vp = vp; aa.ap = ap; aa.bp = bp; aa.op = op;
    aa.ss0 = st->stride[0]; aa.ss1 = st->stride[1];
    aa.is0 = idx->stride[0]; aa.is1 = idx->stride[1];
    aa.xp = xp; aa.abp = abp; aa.cwld = cwld; aa.cs0 = cs0; aa.cs1 = cs1; aa.cs2 = cs2;
    aa.H = (int32_t)H; aa.K = (int32_t)K; aa.V = (int32_t)V; aa.N = (int32_t)N;
    aa.slots = (int32_t)st->shape[0]; aa.hh = (int32_t)hh; aa.hi = has_hini ? 1 : 0;
    aa.has_acc = has_acc ? 1 : 0; aa.has_cs = has_conv ? 1 : 0;
    aa.has_cidx = (cidx && cidx->data) ? 1 : 0; aa.has_conv = has_conv ? 1 : 0;
    aa.has_ab = has_ab ? 1 : 0; aa.anchor = anchor; aa.verify = verify;
    aa.iw = (int32_t)idx->shape[1]; aa.cslots = (int32_t)cslots; aa.cslen = (int32_t)cslen;
    aa.Kin = (int32_t)Kin;
    aa.scale = (float)scale_d; aa.eps = (float)eps_d; aa.lower = (float)lower_d;
    return mrun(P_GDP_U, "gdp_update", s, bufs, offs, 18, &aa, sizeof aa, true,
                (uint32_t)H, (uint32_t)N, (uint32_t)(V * 8));
}

}  // namespace

extern "C" int r4d_rad_token_map(const RadArgs* a, RadStream s) { return token_map_m75(a, s); }
extern "C" int r4d_rad_mqa_attn_sparse_h256_metal(const RadArgs* a, RadStream s) { return mqa_m75(a, s); }
extern "C" int r4d_rad_ple_conv_bf16_metal(const RadArgs* a, RadStream s) { return conv_m75(a, s); }
extern "C" int r4d_rad_gdp_chunk_bf16_metal(const RadArgs* a, RadStream s) { return gdp_m75(a, s); }
extern "C" int r4d_rad_relu2_clamped_bf16_metal(const RadArgs* a, RadStream s) { return relu2_m75(a, s); }
extern "C" int r4d_rad_wres_read_bf16_metal(const RadArgs* a, RadStream s) { return wres_read_m75(a, s); }
extern "C" int r4d_rad_wres_write_bf16_metal(const RadArgs* a, RadStream s) { return wres_write_m75(a, s); }
extern "C" int r4d_rad_rmsnorm_quant_fp8_metal(const RadArgs* a, RadStream s) { return rmsnorm_quant_fp8_m75(a, s); }
extern "C" int r4d_rad_wres_read_quant_fp8_metal(const RadArgs* a, RadStream s) { return wres_quant_m75(a, s); }
extern "C" int r4d_rad_embed_lookup_bf16_metal(const RadArgs* a, RadStream s) { return embed_lookup_m75(a, s); }
extern "C" int r4d_rad_hc_enter_bf16_metal(const RadArgs* a, RadStream s) { return hc_enter_m75(a, s); }
extern "C" int r4d_rad_kv_store_fp8ds_metal(const RadArgs* a, RadStream s) { return kv_store_fp8ds_m75(a, s); }
extern "C" int r4d_rad_gdp_update_bf16_metal(const RadArgs* a, RadStream s) { return gdp_update_m75(a, s); }
extern "C" int r4d_rad_stream_gate_add(const RadArgs* a, RadStream s) { return stream_gate_m75(a, s); }
extern "C" int r4d_rad_quant_roundtrip(const RadArgs* a, RadStream s) { return quant_roundtrip_m75(a, s); }
extern "C" int r4d_rad_entry_store(const RadArgs* a, RadStream s) { return entry_store_m75(a, s); }
extern "C" int r4d_rad_router_scored_topk(const RadArgs* a, RadStream s) { return router_scored_m75(a, s, false); }
extern "C" int r4d_rad_router_scored_topk_vl(const RadArgs* a, RadStream s) { return router_scored_m75(a, s, true); }
extern "C" int r4d_rad_router_sigmoid_topk(const RadArgs* a, RadStream s) { return router_sigmoid_m75(a, s); }
extern "C" int r4d_rad_ds41_vit_rope2d(const RadArgs* a, RadStream s) { return vit_rope2d_m75(a, s); }
extern "C" int r4d_rad_ds41_pack3x3(const RadArgs* a, RadStream s) { return pack3x3_m75(a, s); }
extern "C" int r4d_rad_ds41_span_rows(const RadArgs* a, RadStream s) { return span_rows_m75(a, s); }
extern "C" int r4d_rad_embed_lookup_planes(const RadArgs* a, RadStream s) { return embed_planes_m75(a, s); }
extern "C" int r4d_rad_swiglu_clamped(const RadArgs* a, RadStream s) { return swiglu_m75(a, s); }
extern "C" int r4d_rad_gemm_nt_bias(const RadArgs* a, RadStream s) { return gemm_bias_m75(a, s); }
extern "C" int r4d_rad_embed_attn(const RadArgs* a, RadStream s) { return embed_attn_m75(a, s); }
extern "C" int r4d_rad_act_mul(const RadArgs* a, RadStream s) { return act_mul_m75(a, s); }
extern "C" int r4d_rad_add(const RadArgs* a, RadStream s) { return add_m75(a, s); }

/* Slice 87: compile the attention MSL library at plugin open (load) rather than on the first prefill. */
extern "C" void r4d_ds41_metal_warm_attn(void) { if (rad_metal_device()) metal_init(); }
