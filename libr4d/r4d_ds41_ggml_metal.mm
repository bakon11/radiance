/* r4d_ds41_ggml_metal.mm -- Metal launch path of the ggml GEMMs, logits and embedding rows.
 *
 * The kernels are MSL (r4d_ds41_ggml.metal, embedded below at configure time) behind the same
 * row ABI the HIP rows use: RadArgs* and RadStream. Each thread owns one output element (dense and
 * MoE) or one 8-value dequantised group (embed), with f32 products and sum, and every weight value
 * dequantised by llama.cpp's formula for the type (Gg<T> mirrors the HIP template field for field).
 */
#include "r4d_plugin.h"
#include "r4d_args.h"
#include "rad_metal.h"
#include "rad_planes.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "r4d_ds41_ggml_metal_src.inc"
#include "r4d_ds41_ggml_i8_metal_src.inc"
#include "r4d_ds41_ggml_dec_metal_src.inc"
#include "r4d_ds41_ggml_fuse_metal_src.inc"

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <mutex>
#include <map>

namespace {

struct GgTypeM { const char* name; int t, qk, bb; };
const GgTypeM kGgTypesM[] = {
    { "q8_0", 0, 32, 34 },    { "q5_K", 1, 256, 176 },   { "q6_K", 2, 256, 210 },
    { "iq4_nl", 3, 32, 18 },  { "iq2_xxs", 4, 256, 66 }, { "iq1_s", 5, 256, 50 },
    { "iq3_xxs", 6, 256, 98 },
};
const GgTypeM* gg_type_m(const char* s) {
    if (!s) return nullptr;
    for (const GgTypeM& t : kGgTypesM)
        if (!std::strcmp(t.name, s)) return &t;
    return nullptr;
}

bool gg_inner1(const RadTensor* t) { return t->rank < 2 || t->shape[t->rank - 1] == 1 || t->stride[t->rank - 1] == 1; }

struct GgMatArgsM { long x_ld; long w_ld; long y_ld; long M; long N; long K; long type; };
struct GgRopeArgsM { long x_ld, w_ld, y_ld, M, N, K, type;
                     long rot, off, hd, cp, cst, ps, tab; unsigned long csp, psp; };
struct GgGatedArgsM { long x_ld, w_ld, y_ld, M, N, K, type; float limit; };
struct GgMoeArgsM { long x_ld; long w_ld; long w_es; long y_ld; long M; long N; long K;
                    long ne; long top_k; long a_sorted; long AR; long type; long table;
                    long nslots; long nn; float limit; };
/* Slice 120 down_reduce_combpost: the gather's pitches and the post/collapse/norm's. */
struct GgCpArgsM {
    long ye_ld, ew_ld, sh_ld, sg_ld;
    long hp, ptp, cbp, op, pp, pst, x_ld, y_ld;
    int M, n, top_k, hc, f32ew, has_sh, sig, wf32;
    float eps, wadd, mult;
};
struct GgEmbedArgsM { long w_ld; long x_ld; long E; long V; long M; long voff; long type; long mult_bits; };

static id<MTLLibrary> g_lib = nil;
static id<MTLLibrary> g_lib_i8 = nil;
static id<MTLLibrary> g_lib_dec = nil;
static id<MTLLibrary> g_lib_fuse = nil;
static id<MTLComputePipelineState> g_pipe_dense_bf16 = nil;
static id<MTLComputePipelineState> g_pipe_dense_f32 = nil;
static id<MTLComputePipelineState> g_pipe_moe = nil;
static id<MTLComputePipelineState> g_pipe_embed = nil;
static id<MTLComputePipelineState> g_pipe_mv[5] = {nil, nil, nil, nil, nil};
static id<MTLComputePipelineState> g_pipe_mvb[5] = {nil, nil, nil, nil, nil};
static id<MTLComputePipelineState> g_pipe_mv_f32[5] = {nil, nil, nil, nil, nil};
static id<MTLComputePipelineState> g_pipe_mvb_f32[5] = {nil, nil, nil, nil, nil};
static id<MTLComputePipelineState> g_pipe_tile[4] = {nil, nil, nil, nil};
static id<MTLComputePipelineState> g_pipe_moe_tile[2] = {nil, nil};
static id<MTLComputePipelineState> g_pipe_nax_tile[4] = {nil, nil, nil, nil};
static id<MTLComputePipelineState> g_pipe_nax_moe[2] = {nil, nil};
static id<MTLComputePipelineState> g_pipe_nax_moe_i8[2] = {nil, nil};
static id<MTLComputePipelineState> g_pipe_mma_q8 = nil;
static id<MTLComputePipelineState> g_pipe_moe_dev[2] = {nil, nil};
static id<MTLComputePipelineState> g_pipe_moe_dev_m2[2] = {nil, nil};
static id<MTLComputePipelineState> g_pipe_moe_dev_hot[2] = {nil, nil};
static id<MTLComputePipelineState> g_pipe_moe_dev_q128[2] = {nil, nil};
static id<MTLComputePipelineState> g_pipe_moe_dev_q128w[2] = {nil, nil};
static id<MTLComputePipelineState> g_pipe_moe_qm = nil;
static id<MTLComputePipelineState> g_pipe_unpack[3] = {nil, nil, nil};
static id<MTLComputePipelineState> g_pipe_unp128[3] = {nil, nil, nil};
static id<MTLComputePipelineState> g_pipe_qx = nil;
static id<MTLComputePipelineState> g_pipe_qx128 = nil;
static id<MTLComputePipelineState> g_pipe_dense_i8 = nil;
static id<MTLComputePipelineState> g_pipe_dense_i8_q128 = nil;
/* slice 120: Mistral i8a8h GEMM + logits_gemm Metal rows. */
static id<MTLComputePipelineState> g_pipe_i8a8h_nax = nil;
static id<MTLComputePipelineState> g_pipe_i8a8h_row = nil;
static id<MTLComputePipelineState> g_pipe_lg_i8 = nil;
/* slice 122: w2a8 2-bit draft-head GEMM (M 1, 2, 4-row kernel variants). */
static id<MTLComputePipelineState> g_pipe_w2a8[3] = {nil, nil, nil};
static id<MTLComputePipelineState> g_pipe_dec[2] = {nil, nil};
static id<MTLComputePipelineState> g_pipe_col[5] = {};  /* slice 112 dense column GEMV, M 2..6 */
static id<MTLComputePipelineState> g_pipe_slot[2] = {nil, nil};
static id<MTLComputePipelineState> g_pipe_gated[2] = {nil, nil};
/* Slice 149: slot-list build + slot-grid GEMV (grid.z = slot, indirect dispatch). */
static id<MTLComputePipelineState> g_pipe_sl = nil;
static id<MTLComputePipelineState> g_pipe_slg[2] = {nil, nil};
static id<MTLComputePipelineState> g_pipe_slgg[2] = {nil, nil};
static id<MTLComputePipelineState> g_pipe_cp = nil;
static id<MTLComputePipelineState> g_pipe_warr[5][2] = {};
static id<MTLComputePipelineState> g_pipe_g8[5] = {};
static id<MTLComputePipelineState> g_pipe_rope[5] = {};
static id<MTLComputePipelineState> g_pipe_ggated[5] = {};
static id<MTLComputePipelineState> g_pipe_nb[3] = {};  /* slice 150 narrow-B verify GEMM, q8/q5/q6 */
static id<MTLComputePipelineState> g_pipe_mrow[2][3] = {};  /* slice 179 multi-row M 7..32 GEMV */
static std::once_flag g_init_once;
static bool g_init_ok = false;

static void mlog_err(NSError* e) {
    if (!e) return;
    std::fprintf(stderr, "[libr4d metal] %s\n", e.localizedDescription.UTF8String);
}

static id<MTLComputePipelineState> make_pipe(id<MTLDevice> dev, NSString* name) {
    id<MTLFunction> fn = [g_lib newFunctionWithName:name];
    if (!fn) {
        std::fprintf(stderr, "[libr4d metal] missing kernel %s\n", name.UTF8String);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) mlog_err(err);
    return p;
}

static id<MTLComputePipelineState> make_pipe_i8(id<MTLDevice> dev, NSString* name) {
    if (!g_lib_i8) return nil;
    id<MTLFunction> fn = [g_lib_i8 newFunctionWithName:name];
    if (!fn) return nil;
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) mlog_err(err);
    return p;
}

static id<MTLComputePipelineState> make_pipe_dec(id<MTLDevice> dev, NSString* name) {
    if (!g_lib_dec) return nil;
    id<MTLFunction> fn = [g_lib_dec newFunctionWithName:name];
    if (!fn) return nil;
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) mlog_err(err);
    return p;
}

static id<MTLComputePipelineState> make_pipe_fuse(id<MTLDevice> dev, NSString* name) {
    if (!g_lib_fuse) return nil;
    id<MTLFunction> fn = [g_lib_fuse newFunctionWithName:name];
    if (!fn) return nil;
    NSError* err = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) mlog_err(err);
    return p;
}

static void metal_init() {
    std::call_once(g_init_once, [] {
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)rad_metal_device();
            if (!dev) {
                std::fprintf(stderr, "[libr4d metal] no Metal device\n");
                return;
            }
            NSString* src = [NSString stringWithUTF8String:kGgMslSource];
            NSError* err = nil;
            /* MPP tensor ops need MSL 4.0; fall back to the default version (no MPP kernels). */
            MTLCompileOptions* opt = [[MTLCompileOptions alloc] init];
            opt.languageVersion = (MTLLanguageVersion)(4 << 16);
            g_lib = [dev newLibraryWithSource:src options:opt error:&err];
            if (!g_lib) { mlog_err(err); err = nil;
                g_lib = [dev newLibraryWithSource:src options:nil error:&err]; }
            if (!g_lib) { mlog_err(err); return; }
            {
                NSString* src8 = [NSString stringWithUTF8String:kGgI8MslSource];
                NSError* e8 = nil;
                g_lib_i8 = [dev newLibraryWithSource:src8 options:opt error:&e8];
                if (!g_lib_i8) { mlog_err(e8); e8 = nil;
                    g_lib_i8 = [dev newLibraryWithSource:src8 options:nil error:&e8]; }
                if (!g_lib_i8) mlog_err(e8);
            }
            {
                NSString* srcd = [NSString stringWithUTF8String:kGgDecMslSource];
                NSError* ed = nil;
                g_lib_dec = [dev newLibraryWithSource:srcd options:opt error:&ed];
                if (!g_lib_dec) { mlog_err(ed); ed = nil;
                    g_lib_dec = [dev newLibraryWithSource:srcd options:nil error:&ed]; }
                if (!g_lib_dec) mlog_err(ed);
            }
            {
                NSString* srcf = [NSString stringWithUTF8String:kGgFuseMslSource];
                NSError* ef = nil;
                g_lib_fuse = [dev newLibraryWithSource:srcf options:opt error:&ef];
                if (!g_lib_fuse) { mlog_err(ef); ef = nil;
                    g_lib_fuse = [dev newLibraryWithSource:srcf options:nil error:&ef]; }
                if (!g_lib_fuse) mlog_err(ef);
            }
            g_pipe_dense_bf16 = make_pipe(dev, @"gg_dense_bf16");
            g_pipe_dense_f32  = make_pipe(dev, @"gg_dense_f32");
            g_pipe_moe        = make_pipe(dev, @"gg_moe_bf16");
            g_pipe_embed      = make_pipe(dev, @"gg_embed_bf16");
            g_pipe_mv[0]      = make_pipe(dev, @"gg_mv32_256_bf16");
            g_pipe_mv[1]      = make_pipe(dev, @"gg_mv16_512_bf16");
            g_pipe_mv[2]      = make_pipe(dev, @"gg_mv12_640_bf16");
            g_pipe_mv[3]      = make_pipe(dev, @"gg_mv10_768_bf16");
            g_pipe_mv[4]      = make_pipe(dev, @"gg_mv8_1024_bf16");
            g_pipe_mvb[0]     = make_pipe(dev, @"gg_mvb_256_bf16");
            g_pipe_mvb[1]     = make_pipe(dev, @"gg_mvb_512_bf16");
            g_pipe_mvb[2]     = make_pipe(dev, @"gg_mvb_640_bf16");
            g_pipe_mvb[3]     = make_pipe(dev, @"gg_mvb_768_bf16");
            g_pipe_mvb[4]     = make_pipe(dev, @"gg_mvb_1024_bf16");
            g_pipe_mv_f32[0]  = make_pipe(dev, @"gg_mv32_256_f32");
            g_pipe_mv_f32[1]  = make_pipe(dev, @"gg_mv16_512_f32");
            g_pipe_mv_f32[2]  = make_pipe(dev, @"gg_mv12_640_f32");
            g_pipe_mv_f32[3]  = make_pipe(dev, @"gg_mv10_768_f32");
            g_pipe_mv_f32[4]  = make_pipe(dev, @"gg_mv8_1024_f32");
            g_pipe_mvb_f32[0] = make_pipe(dev, @"gg_mvb_256_f32");
            g_pipe_mvb_f32[1] = make_pipe(dev, @"gg_mvb_512_f32");
            g_pipe_mvb_f32[2] = make_pipe(dev, @"gg_mvb_640_f32");
            g_pipe_mvb_f32[3] = make_pipe(dev, @"gg_mvb_768_f32");
            g_pipe_mvb_f32[4] = make_pipe(dev, @"gg_mvb_1024_f32");
            g_pipe_tile[0]    = make_pipe(dev, @"gg_tile_q8_bf16");
            g_pipe_tile[1]    = make_pipe(dev, @"gg_tile_q5_bf16");
            g_pipe_tile[2]    = make_pipe(dev, @"gg_tile_q6_bf16");
            g_pipe_tile[3]    = make_pipe(dev, @"gg_tile_q6_f32");
            g_pipe_mrow[0][0] = make_pipe(dev, @"gg_mrow_q8_bf16");
            g_pipe_mrow[0][1] = make_pipe(dev, @"gg_mrow_q5_bf16");
            g_pipe_mrow[0][2] = make_pipe(dev, @"gg_mrow_q6_bf16");
            g_pipe_mrow[1][2] = make_pipe(dev, @"gg_mrow_q6_f32");
            g_pipe_moe_tile[0] = make_pipe(dev, @"gg_moe_tile_iq2_bf16");
            g_pipe_moe_tile[1] = make_pipe(dev, @"gg_moe_tile_iq3_bf16");
            g_pipe_nax_tile[0] = make_pipe(dev, @"gg_nax_dense_q8_bf16");
            g_pipe_nax_tile[1] = make_pipe(dev, @"gg_nax_dense_q5_bf16");
            g_pipe_nax_tile[2] = make_pipe(dev, @"gg_nax_dense_q6_bf16");
            g_pipe_nax_tile[3] = make_pipe(dev, @"gg_nax_dense_q6_f32");
            g_pipe_nax_moe[0] = make_pipe(dev, @"gg_nax_moe_iq2_bf16");
            g_pipe_nax_moe[1] = make_pipe(dev, @"gg_nax_moe_iq3_bf16");
            g_pipe_nax_moe_i8[0] = make_pipe_i8(dev, @"gg_nax_moe_i8_iq2");
            g_pipe_nax_moe_i8[1] = make_pipe_i8(dev, @"gg_nax_moe_i8_iq3");
            g_pipe_moe_dev[0] = make_pipe_i8(dev, @"gg_nax_moe_dev_iq2");
            g_pipe_moe_dev[1] = make_pipe_i8(dev, @"gg_nax_moe_dev_iq3");
            g_pipe_moe_dev_m2[0] = make_pipe_i8(dev, @"gg_nax_moe_dev_iq2_m2");
            g_pipe_moe_dev_m2[1] = make_pipe_i8(dev, @"gg_nax_moe_dev_iq3_m2");
            g_pipe_moe_dev_hot[0] = make_pipe_i8(dev, @"gg_nax_moe_dev_iq2_hot");
            g_pipe_moe_dev_hot[1] = make_pipe_i8(dev, @"gg_nax_moe_dev_iq3_hot");
            g_pipe_moe_dev_q128[0] = make_pipe_i8(dev, @"gg_nax_moe_dev_iq2_q128");
            g_pipe_moe_dev_q128[1] = make_pipe_i8(dev, @"gg_nax_moe_dev_iq3_q128");
            g_pipe_moe_dev_q128w[0] = make_pipe_i8(dev, @"gg_nax_moe_dev_iq2_q128w");
            g_pipe_moe_dev_q128w[1] = make_pipe_i8(dev, @"gg_nax_moe_dev_iq3_q128w");
            g_pipe_moe_qm = make_pipe_i8(dev, @"gg_quant_moesort_i8");
            g_pipe_unpack[0] = make_pipe(dev, @"gg_unpack_i8_q8");
            g_pipe_unpack[1] = make_pipe(dev, @"gg_unpack_i8_q5");
            g_pipe_unpack[2] = make_pipe(dev, @"gg_unpack_i8_q6");
            g_pipe_unp128[0] = make_pipe(dev, @"gg_unpack_i8_128_q8");
            g_pipe_unp128[1] = make_pipe(dev, @"gg_unpack_i8_128_q5");
            g_pipe_unp128[2] = make_pipe(dev, @"gg_unpack_i8_128_q6");
            g_pipe_qx = make_pipe_i8(dev, @"gg_quant_x_i8");
            g_pipe_qx128 = make_pipe_i8(dev, @"gg_quant_x_i8_128");
            g_pipe_dense_i8 = make_pipe_i8(dev, @"gg_nax_dense_i8");
            g_pipe_dense_i8_q128 = make_pipe_i8(dev, @"gg_nax_dense_i8_q128");
            g_pipe_i8a8h_nax = make_pipe_i8(dev, @"gg_nax_gemm_i8a8h");
            g_pipe_i8a8h_row = make_pipe_i8(dev, @"gg_i8a8h_row");
            g_pipe_lg_i8 = make_pipe_i8(dev, @"gg_logits_i8");
            g_pipe_w2a8[0] = make_pipe_i8(dev, @"gg_w2a8_gemv1");
            g_pipe_w2a8[1] = make_pipe_i8(dev, @"gg_w2a8_gemv2");
            g_pipe_w2a8[2] = make_pipe_i8(dev, @"gg_w2a8_gemv4");
            if (g_lib_dec) {
                id<MTLFunction> fd0 = [g_lib_dec newFunctionWithName:@"gg_dec_moe_iq2_bf16"];
                id<MTLFunction> fd1 = [g_lib_dec newFunctionWithName:@"gg_dec_moe_iq3_bf16"];
                if (fd0) g_pipe_dec[0] = [dev newComputePipelineStateWithFunction:fd0 error:nil];
                if (fd1) g_pipe_dec[1] = [dev newComputePipelineStateWithFunction:fd1 error:nil];
                for (int m = 2; m <= 6; ++m) {
                    id<MTLFunction> fb = [g_lib_dec newFunctionWithName:
                        [NSString stringWithFormat:@"gg_col_m%d_bf16", m]];
                    if (fb) g_pipe_col[m - 2] = [dev newComputePipelineStateWithFunction:fb error:nil];
                }
                const char* tn[2] = {"iq2", "iq3"};
                for (int t = 0; t < 2; ++t) {
                    g_pipe_slot[t] = make_pipe_dec(dev, [NSString stringWithFormat:
                                               @"gg_dec_moe_slots_%s", tn[t]]);
                    g_pipe_gated[t] = make_pipe_dec(dev, [NSString stringWithFormat:
                                               @"gg_dec_moe_gated_%s", tn[t]]);
                    g_pipe_slg[t] = make_pipe_dec(dev, [NSString stringWithFormat:
                                               @"gg_dec_moe_slg_%s", tn[t]]);
                    g_pipe_slgg[t] = make_pipe_dec(dev, [NSString stringWithFormat:
                                               @"gg_dec_moe_slgg_%s", tn[t]]);
                }
                g_pipe_sl = make_pipe_dec(dev, @"gg_dec_moe_slotlist");
                g_pipe_cp = make_pipe_dec(dev, @"gg_dec_down_combpost");
                g_pipe_mma_q8 = make_pipe_dec(dev, @"gg_mmawk8_q8_bf16");
                g_pipe_nb[0] = make_pipe_dec(dev, @"gg_nb_q8_bf16");
                g_pipe_nb[1] = make_pipe_dec(dev, @"gg_nb_q5_bf16");
                g_pipe_nb[2] = make_pipe_dec(dev, @"gg_nb_q6_bf16");
            }
            for (int m = 2; m <= 6; ++m) {
                g_pipe_warr[m - 2][0] = make_pipe(dev, [NSString stringWithFormat:@"gg_warr_m%d_bf16", m]);
                g_pipe_warr[m - 2][1] = make_pipe(dev, [NSString stringWithFormat:@"gg_warr_m%d_f32", m]);
                g_pipe_g8[m - 2] = make_pipe(dev, [NSString stringWithFormat:@"gg_g8_m%d_bf16", m]);
            }
            g_init_ok = g_pipe_dense_bf16 && g_pipe_dense_f32 && g_pipe_moe && g_pipe_embed &&
                        g_pipe_mv[0] && g_pipe_mv[1] && g_pipe_mv[2] && g_pipe_mv[3] && g_pipe_mv[4] &&
                        g_pipe_mvb[0] && g_pipe_mvb[1] && g_pipe_mvb[2] && g_pipe_mvb[3] && g_pipe_mvb[4] &&
                        g_pipe_mv_f32[0] && g_pipe_mv_f32[1] && g_pipe_mv_f32[2] && g_pipe_mv_f32[3] &&
                        g_pipe_mv_f32[4] && g_pipe_mvb_f32[0] && g_pipe_mvb_f32[1] && g_pipe_mvb_f32[2] &&
                        g_pipe_mvb_f32[3] && g_pipe_mvb_f32[4] && g_pipe_tile[0] && g_pipe_tile[1] &&
                        g_pipe_tile[2] && g_pipe_tile[3] && g_pipe_moe_tile[0] && g_pipe_moe_tile[1];
            for (int m = 0; m < 5; ++m) {
                g_pipe_rope[m] = make_pipe_fuse(dev, [NSString stringWithFormat:@"gg_col_rope_m%d_bf16", m + 2]);
                g_pipe_ggated[m] = make_pipe_fuse(dev, [NSString stringWithFormat:@"gg_warr_gated_m%d_bf16", m + 2]);
            }
            for (int m = 0; m < 5; ++m) g_init_ok = g_init_ok && g_pipe_warr[m][0] && g_pipe_warr[m][1] && g_pipe_g8[m];
        }
    });
}

static id<MTLComputePipelineState> metal_pipe(int which) {
    if (!g_init_ok && which >= 0) metal_init();
    if (!g_init_ok) return nil;
    switch (which) {
        case 0: return g_pipe_dense_bf16;
        case 1: return g_pipe_dense_f32;
        case 2: return g_pipe_moe;
        case 3: return g_pipe_embed;
        case 4: return g_pipe_mv[0];
        case 5: return g_pipe_mv[1];
        case 6: return g_pipe_mv[2];
        case 7: return g_pipe_mv[3];
        case 8: return g_pipe_mv[4];
        case 9: return g_pipe_mvb[0];
        case 10: return g_pipe_mvb[1];
        case 11: return g_pipe_mvb[2];
        case 12: return g_pipe_mvb[3];
        case 13: return g_pipe_mvb[4];
        case 14: return g_pipe_mv_f32[0];
        case 15: return g_pipe_mv_f32[1];
        case 16: return g_pipe_mv_f32[2];
        case 17: return g_pipe_mv_f32[3];
        case 18: return g_pipe_mv_f32[4];
        case 19: return g_pipe_mvb_f32[0];
        case 20: return g_pipe_mvb_f32[1];
        case 21: return g_pipe_mvb_f32[2];
        case 22: return g_pipe_mvb_f32[3];
        case 23: return g_pipe_mvb_f32[4];
        case 24: return g_pipe_tile[0];
        case 25: return g_pipe_tile[1];
        case 26: return g_pipe_tile[2];
        case 27: return g_pipe_tile[3];
        case 28: return g_pipe_moe_tile[0];
        case 29: return g_pipe_moe_tile[1];
        case 45: return g_pipe_nax_tile[0];
        case 46: return g_pipe_nax_tile[1];
        case 47: return g_pipe_nax_tile[2];
        case 48: return g_pipe_nax_tile[3];
        case 49: return g_pipe_nax_moe[0];
        case 50: return g_pipe_nax_moe[1];
        case 51: return g_pipe_nax_moe_i8[0];
        case 52: return g_pipe_nax_moe_i8[1];
        case 53: return g_pipe_dec[0];
        case 54: return g_pipe_dec[1];
        case 55: return g_pipe_moe_qm;
        case 30: case 31: case 32: case 33: case 34: return g_pipe_warr[which - 30][0];
        case 35: case 36: case 37: case 38: case 39: return g_pipe_warr[which - 35][1];
        case 40: case 41: case 42: case 43: case 44: return g_pipe_g8[which - 40];
        default: return nil;
    }
}

static int metal_slice(const void* p, int64_t bytes, void** buf, int64_t* off, const char* who) {
    void* b = nullptr;
    int64_t o = 0;
    if (!p || !rad_metal_span(p, bytes, &b, &o) || !b) {
        std::fprintf(stderr, "[libr4d metal] %s: operand %p (%lld bytes) is not in a Metal buffer\n",
                     who, p, (long long)bytes);
        return RAD_E_STRIDE;
    }
    *buf = b;
    *off = o;
    return RAD_OK;
}

/* Append the dispatch to the stream's open encoder (rad_metal.h, batched command buffer). */
static int metal_launch(const char* who, id<MTLComputePipelineState> pipe, RadStream s,
                        void** bufs, const int64_t* offs, int nb, const void* args, size_t args_sz,
                        int gx, int gy, bool groups = false, int tpt = 32) {
    if (!pipe) {
        std::fprintf(stderr, "[libr4d metal] %s: Metal pipelines unavailable\n", who);
        return RAD_E_DEVICE;
    }
    const int rc = rad_metal_dispatch(s, (__bridge void*)pipe, bufs, offs, nb, args, args_sz,
                                      (uint32_t)gx, (uint32_t)gy, (uint32_t)tpt, groups ? 1 : 0);
    if (rc < 0) std::fprintf(stderr, "[libr4d metal] %s: launch %s\n", who, rad_strerror(rc));
    return rc;
}

/* Slice 149: per-stream scratch for the compact slot list and its indirect grid args (a few
 * hundred bytes; no free -- shortcut: streams are few and the max T is small). */
struct GgMoeSlScr { void* slots = nullptr; long scap = 0; void* ind = nullptr; long icap = 0; };
static std::map<RadStream, GgMoeSlScr> g_slscr;
static std::mutex g_slscr_mu;

static void* gg_sl_buf(void** slot, long* cap, long need) {
    if (*slot && *cap >= need) return *slot;
    id<MTLDevice> d = (__bridge id<MTLDevice>)rad_metal_device();
    if (!d) return nullptr;
    const long len = (need + 255) & ~255L;
    id<MTLBuffer> b = nil;
    @autoreleasepool {
        b = [d newBufferWithLength:(NSUInteger)len options:MTLResourceStorageModeShared];
    }
    if (!b) return nullptr;
    *slot = (void*)CFBridgingRetain(b);
    *cap = need;
    return *slot;
}

struct GgSlArgsM { long tiles; long ne; };

/* One kernel dispatch with a GPU-written grid (MTLDispatchThreadgroupsIndirectArguments at
 * indbuf): the slot count is only known on the device, so grid.z = nslots comes from the
 * build kernel in the same encoder. */
static int metal_launch_indirect(const char* who, id<MTLComputePipelineState> pipe, RadStream s,
                                 void** bufs, const int64_t* offs, int nb, const void* args,
                                 size_t args_sz, void* indbuf, int tpt) {
    if (!pipe) {
        std::fprintf(stderr, "[libr4d metal] %s: Metal pipelines unavailable\n", who);
        return RAD_E_DEVICE;
    }
    id<MTLComputeCommandEncoder> enc =
        (__bridge id<MTLComputeCommandEncoder>)rad_metal_encoder(s);
    if (!enc) return RAD_E_DEVICE;
    @autoreleasepool {
        [enc setComputePipelineState:pipe];
        for (int i = 0; i < nb; ++i)
            [enc setBuffer:(__bridge id<MTLBuffer>)bufs[i] offset:(NSUInteger)offs[i]
                    atIndex:(NSUInteger)i];
        if (args_sz) [enc setBytes:args length:args_sz atIndex:(NSUInteger)nb];
        [enc dispatchThreadgroupsWithIndirectBuffer:(__bridge id<MTLBuffer>)indbuf
                             indirectBufferOffset:0
                              threadsPerThreadgroup:MTLSizeMake((NSUInteger)tpt, 1, 1)];
    }
    return RAD_OK;
}

/* Build slots[] from the scatter's off[] prefix, then launch the slot-grid GEMV: grid
 * (tiles, 1, nslots) with grid.z = slot. bufs[4] is the off[] (build input); the GEMV gets the
 * slots buffer at the same index. Same arithmetic as the routed-row slot kernel -> bit-identical. */
static int gg_slg_launch(RadStream s, id<MTLComputePipelineState> pipe, void** bufs,
                         const int64_t* offs, const GgMoeArgsM* ma, long tiles, long T, int tpt) {
    void *slb = nullptr, *indb = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_slscr_mu);
        GgMoeSlScr& sc = g_slscr[s];
        slb = gg_sl_buf(&sc.slots, &sc.scap, T * 8);
        indb = gg_sl_buf(&sc.ind, &sc.icap, 64);
    }
    if (!slb || !indb) return RAD_E_DEVICE;
    /* Per-stream scratch shared by every slot GEMV on this stream: both launch kinds announce
     * it so the live schedule orders another op using it (slice 163). */
    rad_metal_op_range(s, slb, T * 8, 1);
    rad_metal_op_range(s, indb, 64, 1);
    const GgSlArgsM sa{tiles, ma->ne};
    void* sb[3] = {bufs[4], slb, indb};
    int64_t so[3] = {offs[4], 0, 0};
    const int rc = metal_launch("moe_slotlist", g_pipe_sl, s, sb, so, 3, &sa, sizeof sa,
                                1, 1, true, 32);
    if (rc != RAD_OK) return rc;
    void* nb[6] = {bufs[0], bufs[1], bufs[2], bufs[3], slb, bufs[5]};
    int64_t no[6] = {offs[0], offs[1], offs[2], offs[3], 0, offs[5]};
    return metal_launch_indirect("moe_gemm_ggml", pipe, s, nb, no, 6, ma, sizeof *ma, indb, tpt);
}

/* The weight operand: native blocks (u8, [N,K] declared or [N, row bytes]) or the float logical
 * form [N, K]. Sets the kernel type and row stride in bytes, as the HIP rows do. */
int gg_weight2_m(const RadTensor* w, const GgTypeM* gt, long long N, long long K, int* ty, long long* ld) {
    if (!w || !w->data || w->rank != 2 || w->shape[0] != N) return RAD_E_SHAPE;
    const long long rb = K / gt->qk * gt->bb;
    if (w->dtype == RAD_U8) {
        if (w->shape[1] != rb && w->shape[1] != K) return RAD_E_SHAPE;
        *ty = gt->t;
        *ld = rb;
        return RAD_OK;
    }
    if (w->dtype == RAD_F32) {
        if (w->shape[1] != K || !gg_inner1(w)) return RAD_E_SHAPE;
        *ty = 7;
        *ld = (long long)w->stride[0] * 4;
        return RAD_OK;
    }
    return RAD_E_DTYPE;
}

/* Projection rows in one dispatch: pointers are GPU addresses of the caller's bindings. With
 * `nn[i]` (and `yl[i]`) per slot, one dispatch can carry rows of different N: slice i's columns
 * are `nn[i]` of them, at its own output pitch. */
struct GgG8ArgsM { long x_ld, w_ld, y_ld, M, N, K, type; long nn[8], yl[8]; unsigned long long xp[8], wp[8], yp[8]; };
static uint64_t gg_gpu_addr(void* b, int64_t o) {
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b;
    return (uint64_t)[mb gpuAddress] + (uint64_t)o;
}
struct GgG8Pend {
    long x_ld = 0, w_ld = 0, y_ld = 0, M = 0, N = 0, K = 0;
    int ty = 0, n = 0;
    bool replay = false;   /* a flush already carried some pending ranges: re-announce at this flush */
    void* xb[8] = {};
    void* wb[8] = {};
    void* yb[8] = {};
    int64_t xo[8] = {}, wo[8] = {}, yo[8] = {};
    const void* xh[8] = {};   /* host pointers of the operand slices, for rad_metal_op_range */
    const void* yh[8] = {};
};
/* One pending batch per stream (stream-owned, not a single global): no cross-stream flush path.
 * Entries are kept until process exit: ~0.5 KiB each; shortcut: a stream destroyed with a partial
 * batch drops it, upgrade if callers ever issue fewer than 8 same-shape rows before a stream switch. */
static std::map<RadStream, GgG8Pend> g_g8s;
static std::mutex g_g8s_mu;
static int gg_g8_flush(GgG8Pend& p, RadStream s) {
    if (p.n == 0) return RAD_OK;
    /* The dispatch that writes these slices is about to be encoded, not the slices' own ops:
     * announce their read/write ranges now so the live Metal hazard schedule bars the flush
     * against whatever is in flight (a slice dropped when an earlier flush carried its ranges). */
    if (p.replay) {
        const int64_t xbytes = ((p.M - 1) * p.x_ld + p.K) * 2;
        const int64_t ybytes = ((p.M - 1) * p.y_ld + p.N) * 2;
        for (int i = 0; i < p.n; ++i) {
            rad_metal_op_range(s, p.xh[i], xbytes, 0);
            rad_metal_op_range(s, p.yh[i], ybytes, 1);
        }
    }
    int rc = RAD_OK;
    if (p.n == 8) {
        GgG8ArgsM A{};
        A.x_ld = p.x_ld; A.w_ld = p.w_ld; A.y_ld = p.y_ld;
        A.M = p.M; A.N = p.N; A.K = p.K; A.type = p.ty;
        for (int i = 0; i < 8; ++i) {
            A.nn[i] = p.N; A.yl[i] = p.y_ld;
            A.xp[i] = gg_gpu_addr(p.xb[i], p.xo[i]);
            A.wp[i] = gg_gpu_addr(p.wb[i], p.wo[i]);
            A.yp[i] = gg_gpu_addr(p.yb[i], p.yo[i]);
        }
        rc = metal_launch("gemm_nt_ggml", g_pipe_g8[p.M - 2], s, nullptr, nullptr, 0,
                          &A, sizeof A, (int)(8 * p.N), 1, true, 32);
    } else {
        for (int i = 0; i < p.n && rc == RAD_OK; ++i) {
            void* bufs[3] = {p.xb[i], p.wb[i], p.yb[i]};
            int64_t offs[3] = {p.xo[i], p.wo[i], p.yo[i]};
            GgMatArgsM ma{p.x_ld, p.w_ld, p.y_ld, p.M, p.N, p.K, p.ty};
            rc = metal_launch("gemm_nt_ggml", g_pipe_warr[p.M - 2][0], s, bufs, offs, 3,
                              &ma, sizeof ma, (int)p.N, 1, true, 32);
        }
    }
    p.n = 0;
    p.replay = false;
    return rc;
}

/* Slice 126: dense W4A8 scratch. One set per stream (the prefill step issues sequential calls on
 * one stream); buffers grow monotonically and the old one is kept alive, never freed (leak bounded
 * by the largest call this process ever makes). shortcut: per-stream scratch + no free, upgrade
 * if streams run concurrently or memory accounting must see these few hundred MiB. */
struct GgI8Scr {
    void* x = nullptr;  long xcap = 0;
    void* xs = nullptr; long xscap = 0;
    void* w = nullptr;  long wcap = 0;
    void* ws = nullptr; long wscap = 0;
};
static std::map<RadStream, GgI8Scr> g_i8scr;
static std::mutex g_i8scr_mu;

static void* gg_i8_buf(void** slot, long* cap, long need) {
    if (*slot && *cap >= need) return *slot;
    id<MTLDevice> d = (__bridge id<MTLDevice>)rad_metal_device();
    if (!d) return nullptr;
    const long len = (need + 255) & ~255L;
    id<MTLBuffer> b = nil;
    @autoreleasepool {
        b = [d newBufferWithLength:(NSUInteger)len options:MTLResourceStorageModeShared];
    }
    if (!b) return nullptr;
    *slot = (void*)CFBridgingRetain(b);
    *cap = need;
    return *slot;
}

struct GgQxArgsM { long x_ld, K, M, Mp, ns; };
struct GgUnpackArgsM { long w_ld, N, K, ns; };
struct GgI8MatArgsM { long x_ld, w_ld, y_ld, M, N, K, type; };
struct GgQmArgsM { long x_ld, K, T, Tp, ns, top_k, a_sorted, AR; };

/* Slice 135: the 128-K block W4A8 path (per-128 x/w scales, K=128 int8 MMA, one apply per
 * block). RADIANCE_DENSE_K128=0 restores the slice-126 per-32 path (A/B arm and rollback). */
static bool gg_dense_k128_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_DENSE_K128");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    return on;
}

static int gg_dense_i8_m(RadStream s, void* const* bufs, const int64_t* offs,
                         const GgMatArgsM& ma, int ty, long M, long N, long K) {
    if (!g_pipe_dense_i8 || !g_pipe_qx || ty < 0 || ty > 2 || !g_pipe_unpack[ty]) return RAD_E_DEVICE;
    const long Mp = (M + 63) & ~63L;
    const long ns = K / 32;
    if (gg_dense_k128_on() && g_pipe_qx128 && g_pipe_dense_i8_q128 && g_pipe_unp128[ty]) {
        const long ns4 = K / 128;
        void *xb4 = nullptr, *xsb4 = nullptr, *wb4 = nullptr, *wsb4 = nullptr;
        {
            std::lock_guard<std::mutex> lk(g_i8scr_mu);
            GgI8Scr& sc = g_i8scr[s];
            xb4 = gg_i8_buf(&sc.x, &sc.xcap, Mp * K);
            xsb4 = gg_i8_buf(&sc.xs, &sc.xscap, Mp * ns4 * 4);
            wb4 = gg_i8_buf(&sc.w, &sc.wcap, N * K);
            wsb4 = gg_i8_buf(&sc.ws, &sc.wscap, ns4 * N * 4);
        }
        if (xb4 && xsb4 && wb4 && wsb4) {
            int rc = RAD_OK;
            rad_metal_op_range(s, xb4, Mp * K, 1);
            rad_metal_op_range(s, xsb4, Mp * ns4 * 4, 1);
            rad_metal_op_range(s, wb4, N * K, 1);
            rad_metal_op_range(s, wsb4, ns4 * N * 4, 1);
            {
                GgQxArgsM qa{ma.x_ld, K, M, Mp, ns4};
                void* qb[3] = {bufs[0], xb4, xsb4};
                int64_t qo[3] = {offs[0], 0, 0};
                rc = metal_launch("gg_quant_x_i8_128", g_pipe_qx128, s, qb, qo, 3, &qa, sizeof qa,
                                  (int)ns4, (int)(Mp / 16), true, 256);
            }
            if (rc == RAD_OK) {
                GgUnpackArgsM ua{ma.w_ld, N, K, ns4};
                void* ub[3] = {bufs[1], wb4, wsb4};
                int64_t uo[3] = {offs[1], 0, 0};
                const long tot = N * ns4;
                rc = metal_launch("gg_unpack_i8_128", g_pipe_unp128[ty], s, ub, uo, 3, &ua, sizeof ua,
                                  (int)((tot + 255) / 256), 1, true, 256);
            }
            if (rc == RAD_OK) {
                GgI8MatArgsM ga{K, K, ma.y_ld, M, N, K, ty};
                void* gb[5] = {xb4, xsb4, wb4, wsb4, bufs[2]};
                int64_t go[5] = {0, 0, 0, 0, offs[2]};
                const long nm = (M + 63) / 64, nb = (N + 127) / 128;
                return metal_launch("gg_nax_dense_i8_q128", g_pipe_dense_i8_q128, s, gb, go, 5, &ga,
                                    sizeof ga, (int)nm, (int)nb, true, 256);
            }
        }
    }
    void *xb = nullptr, *xsb = nullptr, *wb = nullptr, *wsb = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_i8scr_mu);
        GgI8Scr& sc = g_i8scr[s];
        xb = gg_i8_buf(&sc.x, &sc.xcap, Mp * K);
        xsb = gg_i8_buf(&sc.xs, &sc.xscap, Mp * ns * 4);
        wb = gg_i8_buf(&sc.w, &sc.wcap, N * K);
        wsb = gg_i8_buf(&sc.ws, &sc.wscap, ns * N * 4);
    }
    if (!xb || !xsb || !wb || !wsb) return RAD_E_DEVICE;
    rad_metal_op_range(s, xb, Mp * K, 1);
    rad_metal_op_range(s, xsb, Mp * ns * 4, 1);
    rad_metal_op_range(s, wb, N * K, 1);
    rad_metal_op_range(s, wsb, ns * N * 4, 1);
    {
        GgQxArgsM qa{ma.x_ld, K, M, Mp, ns};
        void* qb[3] = {bufs[0], xb, xsb};
        int64_t qo[3] = {offs[0], 0, 0};
        const int rc = metal_launch("gg_quant_x_i8", g_pipe_qx, s, qb, qo, 3, &qa, sizeof qa,
                                    (int)ns, (int)(Mp / 32), true, 128);
        if (rc < 0) return rc;
    }
    {
        GgUnpackArgsM ua{ma.w_ld, N, K, ns};
        void* ub[3] = {bufs[1], wb, wsb};
        int64_t uo[3] = {offs[1], 0, 0};
        const long tot = N * ns;
        const int rc = metal_launch("gg_unpack_i8", g_pipe_unpack[ty], s, ub, uo, 3, &ua, sizeof ua,
                                    (int)((tot + 255) / 256), 1, true, 256);
        if (rc < 0) return rc;
    }
    GgI8MatArgsM ga{K, K, ma.y_ld, M, N, K, ty};
    void* gb[5] = {xb, xsb, wb, wsb, bufs[2]};
    int64_t go[5] = {0, 0, 0, 0, offs[2]};
    const long nm = (M + 63) / 64, nb = (N + 127) / 128;
    return metal_launch("gg_nax_dense_i8", g_pipe_dense_i8, s, gb, go, 5, &ga, sizeof ga,
                        (int)nm, (int)nb, true, 256);
}

int gg_gemm_m(const RadArgs* a, RadStream s, const char* nN, const char* nK, bool logits) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!x || !w || !y || !x->data || !w->data || !y->data) return RAD_E_INVAL;
    const GgTypeM* gt = gg_type_m(r4d_gets(a, "type"));
    if (!gt) return RAD_E_DTYPE;
    const long long N = r4d_geti_or(a, nN, 0), K = r4d_geti_or(a, nK, 0);
    if (N <= 0 || K <= 0 || K % gt->qk || N > 0x7fffffffLL || K > 0x7fffffffLL) return RAD_E_SHAPE;
    if (x->rank != 2 || x->dtype != RAD_BF16 || x->shape[1] != K || !gg_inner1(x)) return RAD_E_SHAPE;
    const long long M = x->shape[0], Mb = r4d_geti_or(a, "M", 0);
    if (M <= 0 || M > 0x7fffffffLL || (Mb > 0 && M > Mb)) return RAD_E_SHAPE;
    if (y->rank != 2 || y->dtype != (logits ? (uint32_t)RAD_F32 : (uint32_t)RAD_BF16) ||
        y->shape[1] != N || y->shape[0] < M || !gg_inner1(y))
        return RAD_E_SHAPE;
    int ty = 0;
    long long w_ld = 0;
    const int rc = gg_weight2_m(w, gt, N, K, &ty, &w_ld);
    if (rc != RAD_OK) return rc;
    const long long x_ld = M > 1 ? x->stride[0] : K, y_ld = M > 1 ? y->stride[0] : N;

    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    const long long wrb = ty == 7 ? K * 4 : K / gt->qk * gt->bb;
    const long long xbytes = ((M - 1) * x_ld + K) * 2;
    const long long wbytes = (N - 1) * w_ld + wrb;
    const long long ybytes = ((M - 1) * y_ld + N) * (logits ? 4 : 2);
    if (metal_slice(x->data, xbytes, &bufs[0], &offs[0], "gemm_nt_ggml x") != RAD_OK ||
        metal_slice(w->data, wbytes, &bufs[1], &offs[1], "gemm_nt_ggml w") != RAD_OK ||
        metal_slice(y->data, ybytes, &bufs[2], &offs[2], "gemm_nt_ggml y") != RAD_OK)
        return RAD_E_STRIDE;
    GgMatArgsM ma{(long)x_ld, (long)w_ld, (long)y_ld, (long)M, (long)N, (long)K, (long)ty};
    /* Decode attn_output_a.g0..g7: eight same-shape projections on sliced rows; batch eight
     * consecutive calls on one stream into one dispatch. Only sliced model tensors match (x_ld>K, y_ld>N). */
    const bool g8ok = M >= 2 && M <= 6 && K <= 8192 && !logits && N == 1024 && K == 4096 &&
                      x_ld > K && y_ld > N && ty >= 0 && ty <= 6;
    {
        std::lock_guard<std::mutex> lk(g_g8s_mu);
        auto it = g_g8s.find(s);
        if (g8ok) {
            if (it == g_g8s.end()) it = g_g8s.emplace(s, GgG8Pend{}).first;
            GgG8Pend& p = it->second;
            if (p.n > 0 &&
                (p.x_ld != x_ld || p.w_ld != w_ld || p.y_ld != y_ld ||
                 p.M != M || p.N != N || p.K != K || p.ty != ty)) {
                const int frc = gg_g8_flush(p, s);
                if (frc != RAD_OK) return frc;
                /* This flush carried the new slice's hazard ranges; its own later flush must
                 * announce them again (the dispatch_begin after it set hz_cur_disp). */
                p.replay = true;
            }
            if (p.n == 0) {
                p.x_ld = x_ld; p.w_ld = w_ld; p.y_ld = y_ld;
                p.M = M; p.N = N; p.K = K; p.ty = ty;
            }
            const int i = p.n++;
            p.xb[i] = bufs[0]; p.xo[i] = offs[0];
            p.wb[i] = bufs[1]; p.wo[i] = offs[1];
            p.yb[i] = bufs[2]; p.yo[i] = offs[2];
            p.xh[i] = x->data;
            p.yh[i] = y->data;
            if (p.n == 8) return gg_g8_flush(p, s);
            return RAD_OK;
        }
        if (it != g_g8s.end() && it->second.n > 0) {
            const int frc = gg_g8_flush(it->second, s);
            if (frc != RAD_OK) return frc;
        }
    }
    /* M = 1: exact-order multi-row threadgroup kernel (see gg_mv_rows): R rows share one
     * threadgroup, one 32-lane warp a row, sized to the 32 KiB threadgroup-memory pool. Logits
     * write f32 (pipes +10), gemm_nt_ggml bf16. */
    if (M == 1 && K <= 8192) {
        const long long ng = K / 8;  /* group sums a row: uk * 4 */
        const int which = ng <= 256 ? 4 : ng <= 512 ? 5 : ng <= 640 ? 6 : ng <= 768 ? 7 : 8;
        const long long R = which == 4 ? 32 : which == 5 ? 16 : which == 6 ? 12 : which == 7 ? 10 : 8;
        return metal_launch("gemm_nt_ggml", metal_pipe(which + (logits ? 10 : 0)), s, bufs, offs, 3,
                            &ma, sizeof ma, (int)((N + R - 1) / R), 1, true, (int)(R * 32));
    }
    /* Slice 112: the wide/short-K verify band (32768x1280 engram_kv) takes the column kernel
     * (one thread an output column, all M rows sharing the decoded weight in registers): it
     * beats slice 119's 32-chain gg_warr_row 1.38x in the row bench and keeps gg_dot's scalar
     * (block, unit, group) order. Narrow N and the logits head stay on gg_warr_row. */
    if (M >= 2 && M <= 6 && K <= 8192 && ty >= 0 && ty <= 2 &&
        !logits && N >= 16384 && K <= 2560) {
        if (!g_init_ok) metal_init();
        id<MTLComputePipelineState> pc = g_init_ok ? g_pipe_col[M - 2] : nil;
        if (pc)
            return metal_launch("gemm_nt_ggml", pc, s, bufs, offs, 3, &ma, sizeof ma,
                                (int)((N + 31) / 32), 1, true, 32);
    }
    /* Slice 132: q8_0 decode-band (M=6) GEMV on the simdgroup tensor path (unit-lane smem
     * MMA; 1.32x row bench at 5120x2304). Deterministic re-baseline (fp32 sum order, <=4 ulp).
     * RADIANCE_GG_MMA_Q8=0 keeps gg_warr. Gate stays in the decode band: never M>=64 prefill. */
    static const bool gg_mma_q8 = [] {
        const char* e = std::getenv("RADIANCE_GG_MMA_Q8");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    if (gg_mma_q8 && M == 6 && ty == 0 && !logits && (N % 8) == 0 && (K % 32) == 0 && K <= 8192) {
        if (!g_init_ok) metal_init();
        id<MTLComputePipelineState> pm = g_init_ok ? g_pipe_mma_q8 : nil;
        if (pm)
            return metal_launch("gemm_nt_ggml", pm, s, bufs, offs, 3, &ma, sizeof ma,
                                (int)((N + 7) / 8), 1, true, 256);
    }
    /* Slice 150: narrow-B verify GEMM (M=4 greedy verify band) on Metal 4 matmul2d 8x32x32.
     * Row bench150 on M5 Ultra: slower than gg_warr_m4 on every dense row at M=4 (see report
     * 150), so the gate stays closed unless RADIANCE_GG_NARROW=1 (opt-in probe; default off =
     * old bit-identical path). Deterministic half-staging MMA (not bit-exact). */
    static const bool gg_narrow = [] {
        const char* e = std::getenv("RADIANCE_GG_NARROW");
        return e && e[0] == '1' && e[1] == 0;
    }();
    if (gg_narrow && M == 4 && ty >= 0 && ty <= 2 && !logits && K <= 8192 && (K % 256) == 0) {
        if (!g_init_ok) metal_init();
        id<MTLComputePipelineState> pn = g_init_ok ? g_pipe_nb[ty] : nil;
        if (pn)
            return metal_launch("gemm_nt_ggml", pn, s, bufs, offs, 3, &ma, sizeof ma,
                                (int)((N + 31) / 32), 1, true, 128);
    }
    /* M = 2..6 batch: warp per output row, lane l owns the chain of 32-value weight units
     * U = l, l+32, ... (TensorFold's 32-chain + 5-step-tree order, no smem, no barrier). */
    if (M >= 2 && M <= 6 && K <= 8192) {
        const int mi = (int)M - 2;
        return metal_launch("gemm_nt_ggml", metal_pipe(30 + mi + (logits ? 5 : 0)), s, bufs, offs, 3,
                            &ma, sizeof ma, (int)N, 1, true, 32);
    }
    /* Slice 179: M 7..32 verify band — the multi-row shared-weight GEMV (one warp per output
     * column and 8-row block; the whole band in one launch and one weight decode per 8 rows,
     * bit-identical per row to the gg_warr_m* chunks it replaces). Logits stays on ty 2 f32.
     * RADIANCE_GG_MROW=0 rolls back to the chunk / tiled dispatch. */
    static const bool gg_mrow = [] {
        const char* e = std::getenv("RADIANCE_GG_MROW");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    if (gg_mrow && M >= 7 && M <= 32 && K <= 8192 && ty >= 0 && ty <= 2 &&
        (!logits || ty == 2)) {
        if (!g_init_ok) metal_init();
        id<MTLComputePipelineState> pm = g_init_ok ? g_pipe_mrow[logits ? 1 : 0][ty] : nil;
        const long long gx = (N + 3) / 4, gy = (M + 7) / 8;
        if (pm && gx * gy <= 0x7fffffffLL)
            return metal_launch("gemm_nt_ggml", pm, s, bufs, offs, 3, &ma, sizeof ma,
                                (int)(gx * gy), 1, true, 128);
    }
    /* M 7..63 decode batch (multi-stream rows): split into <=6-row chunks on the M<=6
     * shared-weight kernels at their row offsets, so one weight decode serves up to six rows
     * (the gg_dense fallback decodes every row's weight again). Env rollback RADIANCE_GG_BATCH=0. */
    static const bool gg_batch = [] {
        const char* e = std::getenv("RADIANCE_GG_BATCH");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    /* Slice 168: the 8-slot verify band (M 17..63 dense GEMVs) takes the gg_tile_* kernels when
     * the grid is wide enough to fill the card (N >= 16384, or the vocab head): one weight pass a
     * 128-column tile instead of the ceil(M/6) chunk launches below. The non-nax gg_tile_* pipes
     * (24..27) stage fp32 weights in gg_dot's scalar order; the nax half matmul2d pipes (45..48)
     * round q6_K/q5_K weights to 11 bits and drift (slice 100). The N=1024/5120/1280 bands lose on
     * the tiled grid's TG count, so they keep the chunks: slot 168 profile. M <= 16 keeps the
     * existing fast path. The partial-last-tile rows are the prefill M>=64 path's own tail case.
     * RADIANCE_GG_TILED_M=0 rolls back. */
    static const bool gg_tiled_m = [] {
        const char* e = std::getenv("RADIANCE_GG_TILED_M");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    if (gg_tiled_m && M >= 17 && M <= 63 && K <= 8192 && (K % 32) == 0 &&
        ((!logits && ty >= 0 && ty <= 2 && N >= 16384) || (logits && ty == 2))) {
        const int which = ty == 0 ? 24 : ty == 1 ? 25 : (logits ? 27 : 26);
        const long long nm = (M + 63) / 64, nb = (N + 127) / 128;
        if (nm * nb <= 0x7fffffffLL)
            return metal_launch("gemm_nt_ggml", metal_pipe(which), s, bufs, offs, 3, &ma,
                                sizeof ma, (int)(nm * nb), 1, true, 512);
    }
    if (gg_batch && M >= 7 && M <= 63 && K <= 8192 && ty >= 0 && ty <= 6) {
        long long r0 = 0;
        while (r0 < M) {
            const int c = (int)std::min<long long>(6, M - r0);
            void* cb[3] = {bufs[0], bufs[1], bufs[2]};
            int64_t co[3] = {offs[0] + r0 * x_ld * 2, offs[1], offs[2] + r0 * y_ld * (logits ? 4 : 2)};
            GgMatArgsM bm = ma;
            bm.M = c;
            if (c == 1) {
                const long long ng = K / 8;
                const int which = ng <= 256 ? 4 : ng <= 512 ? 5 : ng <= 640 ? 6 : ng <= 768 ? 7 : 8;
                const long long R = which == 4 ? 32 : which == 5 ? 16 : which == 6 ? 12 : which == 7 ? 10 : 8;
                const int rc = metal_launch("gemm_nt_ggml", metal_pipe(which + (logits ? 10 : 0)), s,
                                            cb, co, 3, &bm, sizeof bm, (int)((N + R - 1) / R), 1, true,
                                            (int)(R * 32));
                if (rc != RAD_OK) return rc;
            } else {
                const int rc = metal_launch("gemm_nt_ggml", metal_pipe(30 + (c - 2) + (logits ? 5 : 0)), s,
                                            cb, co, 3, &bm, sizeof bm, (int)N, 1, true, 32);
                if (rc != RAD_OK) return rc;
            }
            r0 += c;
        }
        return RAD_OK;
    }
    /* M >= 64 prefill: BM=64 x 128-col tiled kernels (gg_tile_*), same arithmetic as gg_dot.
     * Only q8_0 / q5_K / q6_K have a tiled instantiation (q6_K f32 writes logits). */
    if (M >= 64) {
        static const bool dense_i8 = [] {
            const char* e = std::getenv("RADIANCE_DENSE_I8");
            return !(e && e[0] == '0' && e[1] == 0);
        }();
        if (dense_i8 && !logits && ty >= 0 && ty <= 2 && (K % 128) == 0 && (N % 128) == 0) {
            const int r8 = gg_dense_i8_m(s, bufs, offs, ma, ty, (long)M, (long)N, (long)K);
            if (r8 == RAD_OK) return RAD_OK;
        }
        const int which = ty == 0 ? 24 : ty == 1 ? 25 : ty == 2 ? (logits ? 27 : 26) : -1;
        const int nax = ty == 0 ? 0 : ty == 1 ? 1 : ty == 2 ? (logits ? 3 : 2) : -1;
        const long long nm = (M + 63) / 64, nb = (N + 127) / 128;
        if (nax >= 0 && (K % 32) == 0 && nm * nb <= 0x7fffffffLL) {
            id<MTLComputePipelineState> pn = metal_pipe(45 + nax);
            if (pn)
                return metal_launch("gemm_nt_ggml", pn, s, bufs, offs, 3, &ma, sizeof ma,
                                    (int)nm, (int)nb, true, 128);
        }
        if (which >= 0 && nm * nb <= 0x7fffffffLL)
            return metal_launch("gemm_nt_ggml", metal_pipe(which), s, bufs, offs, 3, &ma, sizeof ma,
                                (int)(nm * nb), 1, true, 512);
    }
    return metal_launch("gemm_nt_ggml", metal_pipe(logits ? 1 : 0), s, bufs, offs, 3, &ma,
                        sizeof ma, (int)N, (int)M);
}

/* `gemm_nt_ggml_rope`: one GGUF linear of M 2..6 (gg_col_m<M>'s column kernel) with the q_rope
 * epilogue on the bf16 column it writes: y = rope_rows(q_b(x)), ds41_rope_rows' gptj adjacent-pair
 * arithmetic, in one launch. Operands a, b, cos_sin, positions, y. */
int gg_gemm_rope_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *cs = r4d_opt(a, 2),
                    *pos = r4d_opt(a, 3), *y = r4d_opt(a, 4);
    if (!x || !w || !cs || !pos || !y || !x->data || !w->data || !cs->data || !pos->data || !y->data)
        return RAD_E_INVAL;
    const GgTypeM* gt = gg_type_m(r4d_gets(a, "type"));
    if (!gt) return RAD_E_DTYPE;
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    const long long rot = r4d_geti_or(a, "rot", 0), off = r4d_geti_or(a, "off", 0),
                    hd = r4d_geti_or(a, "head_dim", 0);
    if (N <= 0 || K <= 0 || K % gt->qk || N > 0x7fffffffLL || K > 0x7fffffffLL) return RAD_E_SHAPE;
    if (rot < 2 || (rot & 1) || off < 0 || (off & 1) || off + rot > hd || hd <= 0 || N % hd)
        return RAD_E_SHAPE;
    if (x->rank != 2 || x->dtype != RAD_BF16 || x->shape[1] != K || !gg_inner1(x)) return RAD_E_SHAPE;
    const long long M = x->shape[0], Mb = r4d_geti_or(a, "M", 0);
    if (M < 2 || M > 6 || (Mb > 0 && M > Mb)) return RAD_E_SHAPE;
    if (y->rank != 2 || y->dtype != RAD_BF16 || y->shape[1] != N || y->shape[0] < M || !gg_inner1(y))
        return RAD_E_SHAPE;
    if (cs->rank != 2 || cs->dtype != RAD_F32 || cs->shape[0] < 1 || cs->shape[1] != rot ||
        cs->stride[0] < 0 || cs->stride[1] < 0 || pos->dtype != RAD_I32 ||
        pos->rank < 1 || pos->rank > 2 || pos->shape[0] < M || pos->stride[0] < 0 ||
        (pos->rank == 2 && (pos->shape[1] != 1 || pos->stride[1] < 0)))
        return RAD_E_SHAPE;
    int ty = 0;
    long long w_ld = 0;
    const int rc = gg_weight2_m(w, gt, N, K, &ty, &w_ld);
    if (rc != RAD_OK) return rc;
    if (ty < 0 || ty > 2) return RAD_E_DTYPE;
    if (!g_init_ok) metal_init();
    id<MTLComputePipelineState> pc = g_init_ok ? g_pipe_rope[M - 2] : nil;
    if (!pc) return RAD_E_NOKERNEL;
    const long long x_ld = M > 1 ? x->stride[0] : K, y_ld = M > 1 ? y->stride[0] : N;
    const long long ps = pos->stride[0];
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    const long long wrb = K / gt->qk * gt->bb;
    if (metal_slice(x->data, ((M - 1) * x_ld + K) * 2, &bufs[0], &offs[0], "gemm_nt_ggml_rope x") != RAD_OK ||
        metal_slice(w->data, (N - 1) * w_ld + wrb, &bufs[1], &offs[1], "gemm_nt_ggml_rope w") != RAD_OK ||
        metal_slice(y->data, ((M - 1) * y_ld + N) * 2, &bufs[2], &offs[2], "gemm_nt_ggml_rope y") != RAD_OK)
        return RAD_E_STRIDE;
    void *cb = nullptr, *pb = nullptr;
    int64_t co = 0, po = 0;
    /* The kernel reads every cs table row a guarded position names (up to p < shape[0]) and
     * pos[m * ps] for every row; validate those actual spans, not just the first element. */
    const int64_t cs_bytes = ((cs->shape[0] - 1) * cs->stride[0] + (rot - 1) * cs->stride[1] + 1) * 4;
    const int64_t pos_bytes = ((M - 1) * ps + 1) * 4;
    if (metal_slice(cs->data, cs_bytes, &cb, &co, "gemm_nt_ggml_rope cs") != RAD_OK ||
        metal_slice(pos->data, pos_bytes, &pb, &po, "gemm_nt_ggml_rope pos") != RAD_OK)
        return RAD_E_STRIDE;
    GgRopeArgsM ra{};
    ra.x_ld = (long)x_ld; ra.w_ld = (long)w_ld; ra.y_ld = (long)y_ld;
    ra.M = (long)M; ra.N = (long)N; ra.K = (long)K; ra.type = (long)ty;
    ra.rot = (long)rot; ra.off = (long)off; ra.hd = (long)hd;
    ra.cp = (long)cs->stride[0]; ra.cst = (long)cs->stride[1];
    ra.ps = (long)ps; ra.tab = (long)cs->shape[0];
    ra.csp = gg_gpu_addr(cb, co); ra.psp = gg_gpu_addr(pb, po);
    return metal_launch("gemm_nt_ggml_rope", pc, s, bufs, offs, 3, &ra, sizeof ra,
                        (int)((N + 31) / 32), 1, true, 32);
}

/* `gemm_nt_ggml_gated`: gate_up GGUF linear (N rows: gate half then up half) with the clamped
 * SwiGLU epilogue over the bf16 pair, gg_warr_row's order for both rows; y [M, N/2]. */
int gg_gemm_gated_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!x || !w || !y || !x->data || !w->data || !y->data) return RAD_E_INVAL;
    const GgTypeM* gt = gg_type_m(r4d_gets(a, "type"));
    if (!gt) return RAD_E_DTYPE;
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    const float limit = (float)r4d_getf(a, "limit", 0.0);
    if (N <= 0 || (N & 1) || K <= 0 || K % gt->qk || N > 0x7fffffffLL || K > 0x7fffffffLL ||
        !(limit > 0.0f) || !std::isfinite(limit))
        return RAD_E_SHAPE;
    if (x->rank != 2 || x->dtype != RAD_BF16 || x->shape[1] != K || !gg_inner1(x)) return RAD_E_SHAPE;
    const long long M = x->shape[0], Mb = r4d_geti_or(a, "M", 0);
    if (M < 2 || M > 6 || (Mb > 0 && M > Mb)) return RAD_E_SHAPE;
    const long long nn = N / 2;
    if (y->rank != 2 || y->dtype != RAD_BF16 || y->shape[1] != nn || y->shape[0] < M || !gg_inner1(y))
        return RAD_E_SHAPE;
    int ty = 0;
    long long w_ld = 0;
    const int rc = gg_weight2_m(w, gt, N, K, &ty, &w_ld);
    if (rc != RAD_OK) return rc;
    if (ty < 0 || ty > 2) return RAD_E_DTYPE;
    if (!g_init_ok) metal_init();
    id<MTLComputePipelineState> pc = g_init_ok ? g_pipe_ggated[M - 2] : nil;
    if (!pc) return RAD_E_NOKERNEL;
    const long long x_ld = M > 1 ? x->stride[0] : K, y_ld = M > 1 ? y->stride[0] : nn;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    const long long wrb = K / gt->qk * gt->bb;
    if (metal_slice(x->data, ((M - 1) * x_ld + K) * 2, &bufs[0], &offs[0], "gemm_nt_ggml_gated x") != RAD_OK ||
        metal_slice(w->data, (N - 1) * w_ld + wrb, &bufs[1], &offs[1], "gemm_nt_ggml_gated w") != RAD_OK ||
        metal_slice(y->data, ((M - 1) * y_ld + nn) * 2, &bufs[2], &offs[2], "gemm_nt_ggml_gated y") != RAD_OK)
        return RAD_E_STRIDE;
    GgGatedArgsM ga{};
    ga.x_ld = (long)x_ld; ga.w_ld = (long)w_ld; ga.y_ld = (long)y_ld;
    ga.M = (long)M; ga.N = (long)N; ga.K = (long)K; ga.type = (long)ty;
    ga.limit = limit;
    return metal_launch("gemm_nt_ggml_gated", pc, s, bufs, offs, 3, &ga, sizeof ga,
                        (int)nn, 1, true, 64);
}

/* `gemm_nt_ggml2`: two GGUF linears of one M, K and type in one dispatch (the decode wave):
 * y0 = x . w0^T at N0 and y1 = x . w1^T at N1, each slice gg_gemm_m's own gg_warr_row band for
 * it alone. Only the decode band (M 2..6); the caller takes gemm_nt_ggml twice otherwise. Same
 * kernel as the attn_output_a.g0..g7 batch (gg_g8_m*). */
int gg_multi2_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *w0 = r4d_opt(a, 1), *w1 = r4d_opt(a, 2),
                    *y0 = r4d_opt(a, 3), *y1 = r4d_opt(a, 4);
    if (!x || !w0 || !w1 || !y0 || !y1 || !x->data || !w0->data || !w1->data || !y0->data ||
        !y1->data)
        return RAD_E_INVAL;
    const GgTypeM* gt = gg_type_m(r4d_gets(a, "type"));
    if (!gt) return RAD_E_DTYPE;
    const long long N0 = r4d_geti_or(a, "N0", 0), N1 = r4d_geti_or(a, "N1", 0),
                    K = r4d_geti_or(a, "K", 0);
    if (N0 <= 0 || N1 <= 0 || K <= 0 || K % gt->qk) return RAD_E_SHAPE;
    if (x->rank != 2 || x->dtype != RAD_BF16 || x->shape[1] != K || !gg_inner1(x)) return RAD_E_SHAPE;
    const long long M = x->shape[0];
    if (M < 2 || M > 6) return RAD_E_SHAPE;
    int ty0 = 0, ty1 = 0;
    long long wl0 = 0, wl1 = 0;
    /* One kind across the slot: both native blocks of `type`, or both the [N, K] f32 form (ty 7). */
    if (gg_weight2_m(w0, gt, N0, K, &ty0, &wl0) != RAD_OK ||
        gg_weight2_m(w1, gt, N1, K, &ty1, &wl1) != RAD_OK || ty1 != ty0 ||
        (ty0 != gt->t && ty0 != 7))
        return RAD_E_SHAPE;
    if (y0->rank != 2 || y0->dtype != RAD_BF16 || y0->shape[1] != N0 || y0->shape[0] < M ||
        !gg_inner1(y0))
        return RAD_E_SHAPE;
    if (y1->rank != 2 || y1->dtype != RAD_BF16 || y1->shape[1] != N1 || y1->shape[0] < M ||
        !gg_inner1(y1))
        return RAD_E_SHAPE;
    const long long x_ld = M > 1 ? x->stride[0] : K;
    const long long wrb = ty0 == 7 ? K * 4 : K / gt->qk * gt->bb;
    void* xb = nullptr; int64_t xo = 0;
    void* w0b = nullptr; int64_t w0o = 0;
    void* w1b = nullptr; int64_t w1o = 0;
    void* y0b = nullptr; int64_t y0o = 0;
    void* y1b = nullptr; int64_t y1o = 0;
    if (metal_slice(x->data, ((M - 1) * x_ld + K) * 2, &xb, &xo, "gemm_nt_ggml2 x") != RAD_OK ||
        metal_slice(w0->data, (N0 - 1) * wl0 + wrb, &w0b, &w0o, "gemm_nt_ggml2 w0") != RAD_OK ||
        metal_slice(w1->data, (N1 - 1) * wl1 + wrb, &w1b, &w1o, "gemm_nt_ggml2 w1") != RAD_OK ||
        metal_slice(y0->data, ((M - 1) * y0->stride[0] + N0) * 2, &y0b, &y0o,
                    "gemm_nt_ggml2 y0") != RAD_OK ||
        metal_slice(y1->data, ((M - 1) * y1->stride[0] + N1) * 2, &y1b, &y1o,
                    "gemm_nt_ggml2 y1") != RAD_OK)
        return RAD_E_STRIDE;
    if (!g_init_ok) metal_init();
    id<MTLComputePipelineState> pg = g_init_ok ? g_pipe_g8[M - 2] : nil;
    if (!pg) return RAD_E_DEVICE;
    GgG8ArgsM A{};
    A.x_ld = x_ld; A.w_ld = wl0; A.y_ld = y0->stride[0];
    A.M = M; A.N = 0; A.K = K; A.type = ty0;
    A.nn[0] = N0; A.yl[0] = y0->stride[0];
    A.nn[1] = N1; A.yl[1] = y1->stride[0];
    A.xp[0] = gg_gpu_addr(xb, xo); A.wp[0] = gg_gpu_addr(w0b, w0o);
    A.yp[0] = gg_gpu_addr(y0b, y0o);
    A.xp[1] = A.xp[0]; A.wp[1] = gg_gpu_addr(w1b, w1o); A.yp[1] = gg_gpu_addr(y1b, y1o);
    return metal_launch("gemm_nt_ggml2", pg, s, nullptr, nullptr, 0, &A, sizeof A,
                        (int)(N0 + N1), 1, true, 32);
}

/* `gemm_nt_ggml8`: eight GGUF linears of one M, N, K and type in one dispatch: each slice its
 * own a, w and y. attn_output_a's eight output groups (decode wave, M 2..6); the same gg_g8
 * kernel as gemm_nt_ggml2 and the 2-way path. */
int gg_multi8_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 24) return RAD_E_INVAL;
    const RadTensor* xs[8];
    const RadTensor* ws[8];
    const RadTensor* ys[8];
    for (int i = 0; i < 8; ++i) {
        xs[i] = r4d_opt(a, i);
        ws[i] = r4d_opt(a, 8 + i);
        ys[i] = r4d_opt(a, 16 + i);
        if (!xs[i] || !ws[i] || !ys[i] || !xs[i]->data || !ws[i]->data || !ys[i]->data)
            return RAD_E_INVAL;
    }
    const GgTypeM* gt = gg_type_m(r4d_gets(a, "type"));
    if (!gt) return RAD_E_DTYPE;
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    if (N <= 0 || N > INT_MAX || K <= 0 || K % gt->qk) return RAD_E_SHAPE;
    const int64_t M = xs[0]->shape[0];
    if (M < 2 || M > 6) return RAD_E_SHAPE;
    const long long x_ld = xs[0]->stride[0];
    void* xb[8]; int64_t xo[8];
    void* wb[8]; int64_t wo[8];
    void* yb[8]; int64_t yo[8];
    long long wl = 0, wrb = 0, yl = 0;
    int ty = -1;
    for (int i = 0; i < 8; ++i) {
        int tyi = 0;
        long long wli = 0;
        /* One kind across the slots: native blocks of `type`, or the [N, K] f32 form (ty 7). */
        if (gg_weight2_m(ws[i], gt, N, K, &tyi, &wli) != RAD_OK || (tyi != gt->t && tyi != 7) ||
            (ty >= 0 && tyi != ty))
            return RAD_E_SHAPE;
        ty = tyi;
        if (i == 0) { wl = wli; wrb = tyi == 7 ? K * 4 : K / gt->qk * gt->bb; }
        if (wli != wl) return RAD_E_SHAPE;
        if (xs[i]->rank != 2 || xs[i]->dtype != RAD_BF16 || xs[i]->shape[1] != K ||
            xs[i]->shape[0] != M || xs[i]->stride[0] != x_ld || !gg_inner1(xs[i]))
            return RAD_E_SHAPE;
        if (ys[i]->rank != 2 || ys[i]->dtype != RAD_BF16 || ys[i]->shape[1] != N ||
            ys[i]->shape[0] < M || !gg_inner1(ys[i]))
            return RAD_E_SHAPE;
        if (i == 0) yl = ys[i]->stride[0];
        if (ys[i]->stride[0] != yl) return RAD_E_SHAPE;
        if (metal_slice(xs[i]->data, ((M - 1) * x_ld + K) * 2, &xb[i], &xo[i], "gemm_nt_ggml8 x") != RAD_OK ||
            metal_slice(ws[i]->data, (N - 1) * wl + wrb, &wb[i], &wo[i], "gemm_nt_ggml8 w") != RAD_OK ||
            metal_slice(ys[i]->data, ((M - 1) * yl + N) * 2, &yb[i], &yo[i], "gemm_nt_ggml8 y") != RAD_OK)
            return RAD_E_STRIDE;
    }
    if (!g_init_ok) metal_init();
    id<MTLComputePipelineState> pg = g_init_ok ? g_pipe_g8[M - 2] : nil;
    if (!pg) return RAD_E_DEVICE;
    GgG8ArgsM A{};
    A.x_ld = x_ld; A.w_ld = wl; A.y_ld = yl;
    A.M = M; A.N = 0; A.K = K; A.type = ty;
    for (int i = 0; i < 8; ++i) {
        A.nn[i] = N; A.yl[i] = yl;
        A.xp[i] = gg_gpu_addr(xb[i], xo[i]); A.wp[i] = gg_gpu_addr(wb[i], wo[i]);
        A.yp[i] = gg_gpu_addr(yb[i], yo[i]);
    }
    return metal_launch("gemm_nt_ggml8", pg, s, nullptr, nullptr, 0, &A, sizeof A,
                        (int)(8 * N), 1, true, 32);
}

int gg_moe_m(const RadArgs* a, RadStream s, bool gated = false) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *A_ = r4d_opt(a, 0), *W = r4d_opt(a, 1), *so = r4d_opt(a, 2), *of = r4d_opt(a, 3),
                    *Y = r4d_opt(a, 4);
    if (!A_ || !W || !so || !of || !Y || !A_->data || !W->data || !so->data || !of->data || !Y->data)
        return RAD_E_INVAL;
    const GgTypeM* gt = gg_type_m(r4d_gets(a, "type"));
    if (!gt) return RAD_E_DTYPE;
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    const long long ne = r4d_geti_or(a, "n_expert", 0), top_k = r4d_geti_or(a, "top_k", 0);
    const char* ord = r4d_gets(a, "a_order");
    const bool a_sorted = ord && !std::strcmp(ord, "sorted");
    if (ord && !a_sorted && std::strcmp(ord, "token")) return RAD_E_UNSUPPORTED;
    if (N <= 0 || K <= 0 || K % gt->qk || ne <= 0 || ne > 1024 || top_k <= 0 ||
        N > 0x7fffffffLL || K > 0x7fffffffLL)
        return RAD_E_SHAPE;
    if (A_->rank != 2 || A_->dtype != RAD_BF16 || A_->shape[1] != K || !gg_inner1(A_)) return RAD_E_SHAPE;
    const long long Yw = gated ? N / 2 : N;
    if (gated && (N & 1)) return RAD_E_SHAPE;
    if (Y->rank != 2 || Y->dtype != RAD_BF16 || Y->shape[1] != Yw || !gg_inner1(Y)) return RAD_E_SHAPE;
    const long long T = Y->shape[0], AR = A_->shape[0];
    if (T <= 0 || AR <= 0 || T > 0x7fffffffLL || AR > 0x7fffffffLL) return RAD_E_SHAPE;
    if ((so->dtype != RAD_I32 && so->dtype != RAD_U32) ||
        (of->dtype != RAD_I32 && of->dtype != RAD_U32) || !r4d_contig(so) || !r4d_contig(of))
        return RAD_E_DTYPE;
    if (r4d_numel(so) < T || r4d_numel(of) < ne + 1) return RAD_E_SHAPE;
    if (W->rank != 3 || W->shape[0] < ne || W->shape[1] != N) return RAD_E_SHAPE;
    const long long rb = K / gt->qk * gt->bb;
    int ty = 0;
    long long w_ld = 0, w_es = 0;
    const bool table = W->stride[0] == 0;
    if (W->dtype == RAD_U8) {
        if (W->shape[2] != rb && W->shape[2] != K) return RAD_E_SHAPE;
        ty = gt->t;
        w_ld = rb;
        w_es = N * rb;
    } else if (W->dtype == RAD_F32) {
        if (W->shape[2] != K || W->stride[2] != 1) return RAD_E_SHAPE;
        ty = 7;
        w_ld = (long long)W->stride[1] * 4;
        w_es = (long long)W->stride[0] * 4;
    } else {
        return RAD_E_DTYPE;
    }
    const long long x_ld = AR > 1 ? A_->stride[0] : K, y_ld = T > 1 ? Y->stride[0] : Yw;
    /* 64-bit x extent of the A slice: AR, K cap at 0x7fffffff. */
    const long long xf_elems = r4d_gg_xf_elems(AR, K, x_ld);
    if (!xf_elems) return RAD_E_SHAPE;
    const long long xf_grid = r4d_gg_xf_grid(AR, K);
    if (!xf_grid) return RAD_E_SHAPE;   /* AR*K overruns the int dispatch grid */

    void* bufs[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[6] = {0, 0, 0, 0, 0, 0};
    const long long wrb = ty == 7 ? K * 4 : rb;
    const long long xbytes = xf_elems * 2;
    const long long ybytes = ((T - 1) * y_ld + Yw) * 2;
    if (metal_slice(A_->data, xbytes, &bufs[0], &offs[0], "moe_gemm_ggml a") != RAD_OK ||
        metal_slice(so->data, T * 4, &bufs[3], &offs[3], "moe_gemm_ggml sorted") != RAD_OK ||
        metal_slice(of->data, (ne + 1) * 4, &bufs[4], &offs[4], "moe_gemm_ggml off") != RAD_OK ||
        metal_slice(Y->data, ybytes, &bufs[5], &offs[5], "moe_gemm_ggml y") != RAD_OK)
        return RAD_E_STRIDE;
    if (table) {
        if (metal_slice(W->data, ne * 8, &bufs[1], &offs[1], "moe_gemm_ggml wtab") != RAD_OK)
            return RAD_E_STRIDE;
        bufs[2] = bufs[1]; offs[2] = offs[1];
    } else {
        const long long wbytes = (ne - 1) * w_es + (N - 1) * w_ld + wrb;
        if (metal_slice(W->data, wbytes, &bufs[1], &offs[1], "moe_gemm_ggml w") != RAD_OK)
            return RAD_E_STRIDE;
        bufs[2] = bufs[1]; offs[2] = offs[1];
    }
    GgMoeArgsM ma{(long)x_ld, (long)w_ld, (long)w_es, (long)y_ld, (long)T, (long)N, (long)K,
                  (long)ne, (long)top_k, (long)(a_sorted ? 1 : 0), (long)AR, (long)ty, (long)(table ? 1 : 0),
                  (long)((T + 31) / 32 + ne), (long)Yw, (float)r4d_getf(a, "limit", 0.0)};
    /* Slice 149: compact slot list + grid.z = slot (indirect dispatch); RADIANCE_MOE_SLOTS=0
     * rolls back to the slice-120/116 routed-row grids. */
    static const bool moe_slots = [] {
        const char* e = std::getenv("RADIANCE_MOE_SLOTS");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    /* Slice 120: gate_up with the clamped SwiGLU epilogue (gg_dec_moe_gated_iq2/iq3) -- the
     * arch issues this op only inside the 116 sparse decode band and only for iq2/iq3 experts. */
    if (gated) {
        const int mtg = ty == 4 ? 0 : ty == 6 ? 1 : -1;
        const long long nb = (Yw + 15) / 16;
        const long long nbc = K / 128;
        const int ks = (nbc % 8 == 0) ? 8 : ((nbc % 6 == 0) ? 6 : 8);
        if (mtg < 0 || !g_pipe_gated[mtg] || (K % 128) || nb > 0x7fffffffLL) return RAD_E_SHAPE;
        if (moe_slots && g_pipe_sl && g_pipe_slgg[mtg] && T > 3LL * (long)top_k)
            return gg_slg_launch(s, g_pipe_slgg[mtg], bufs, offs, &ma, (long)nb, (long)T, 32 * ks);
        return metal_launch("moe_gemm_ggml", g_pipe_gated[mtg], s, bufs, offs, 6, &ma, sizeof ma,
                            (int)nb, (int)T, true, 32 * ks);
    }
    /* Prefill band (>=16 source tokens' routed rows: T = AR*top_k; the doc 16/17-token tails are
     * T=96/102): NAX MoE kernel for ~q2/~q3 experts; slots past the last block scan off[] and
     * exit. Slice 98 lowered this from 24*ne; a gate in routed rows catches the 6-token decode verify
     * batch (T=36) and the 13-token code prompt (T=78), where the M=64 tile is wasted and decode
     * slows 27% (measured). Slice 106 picks BM=16/32/64 per expert from its routed row count
     * (skewed routing: most experts are <=32 rows, a few carry hundreds). */
    const int mt = ty == 4 ? 0 : ty == 6 ? 1 : -1;
    /* int8 pays its extra weight decode/scale when an expert averages >=16 rows; the doc main chunk
     * (36.5 rows/expert) takes it (slice 98 lowered this from 64*ne). */
    if (mt >= 0 && T >= 16LL * ne) {
        const long long nb = (N + 127) / 128;
        id<MTLComputePipelineState> pi8 = metal_pipe(51 + mt);
        if (pi8 && (K % 256) == 0 && nb <= 0x7fffffffLL && ne <= 0x7fffffffLL) {
            /* Slice 127: quantize activation rows once into the expert-sorted order (per 128-K
             * block, the same arithmetic the tile duplicated per expert and output tile) and run
             * the tile on device int8 A with the x scale applied once per 128-K block.
             * RADIANCE_MOE_QXQ=0 keeps the per-tile bf16 path (A/B and rollback). */
            static const bool moe_qxq = [] {
                const char* e = std::getenv("RADIANCE_MOE_QXQ");
                return !(e && e[0] == '0' && e[1] == 0);
            }();
            const long long nbc = K / 128, Tp = T + 128;
            id<MTLComputePipelineState> pq = metal_pipe(55);
            /* Slice 131: merged head+tail tile (single weight staging for 65..96-row experts,
             * s7 decode, bf16x4 stores). RADIANCE_MOE_M2=0 rolls back to the slice-127 tile. */
            static const bool moe_m2 = [] {
                const char* e = std::getenv("RADIANCE_MOE_M2");
                return !(e && e[0] == '0' && e[1] == 0);
            }();
            /* Slice 134: hot-expert tile (128 rows per weight-staging pass, >96 rows). Bit-identical
             * to m2; RADIANCE_MOE_HOT=0 rolls back to the slice-131 m2 kernel. */
            static const bool moe_hot = [] {
                const char* e = std::getenv("RADIANCE_MOE_HOT");
                return !(e && e[0] == '0' && e[1] == 0);
            }();
            /* Slice 137: 128-K W4A8 apply lever (requant per-32 scales to one 128-K scale, one
             * K=128 int8MMA + one apply per block; lossy rel_l2 ~1.9e-2 vs m2, under the 3e-2
             * moe kbench tol). Gated to the i8 prefill band (outer T >= 16*ne, iq2/iq3, K % 256);
             * RADIANCE_MOE_Q128=0 restores the per-32 hot/m2 kernels. */
            static const bool moe_q128 = [] {
                const char* e = std::getenv("RADIANCE_MOE_Q128");
                return !(e && e[0] == '0' && e[1] == 0);
            }();
            /* Slice 146: 64-col warp-active q128 tile (16x64x128 per-simdgroup MMA, idle warps
             * skip MMA, 128-row chunks). Bit-identical to slice-137 q128; RADIANCE_MOE_Q128W=0
             * rolls back to the slice-137 q128 kernel. Needs N % 64 == 0 (panel width). */
            static const bool moe_q128w = [] {
                const char* e = std::getenv("RADIANCE_MOE_Q128W");
                return !(e && e[0] == '0' && e[1] == 0);
            }();
            const bool use_w = moe_q128w && moe_q128 && g_pipe_moe_dev_q128w[mt] &&
                               (N % 64) == 0 && (K % 128) == 0;
            id<MTLComputePipelineState> pmoe = use_w ? g_pipe_moe_dev_q128w[mt]
                                          : (moe_q128 && g_pipe_moe_dev_q128[mt]) ? g_pipe_moe_dev_q128[mt]
                                          : (moe_hot && g_pipe_moe_dev_hot[mt]) ? g_pipe_moe_dev_hot[mt]
                                          : (moe_m2 && g_pipe_moe_dev_m2[mt]) ? g_pipe_moe_dev_m2[mt]
                                                                              : g_pipe_moe_dev[mt];
            const long long ngrid = use_w ? (N / 64) : nb;
            const bool useq = moe_qxq && pq && pmoe &&
                              (long long)((Tp + 7) / 8) * nb <= 0xffffffffLL;
            if (useq) {
                void *xb = nullptr, *xsb = nullptr;
                {
                    std::lock_guard<std::mutex> lk(g_i8scr_mu);
                    GgI8Scr& sc = g_i8scr[s];
                    xb = gg_i8_buf(&sc.x, &sc.xcap, Tp * K);
                    xsb = gg_i8_buf(&sc.xs, &sc.xscap, Tp * nbc * 4);
                }
                if (xb && xsb) {
                    rad_metal_op_range(s, xb, Tp * K, 1);
                    rad_metal_op_range(s, xsb, Tp * nbc * 4, 1);
                    GgQmArgsM qa{(long)x_ld, (long)K, (long)T, (long)Tp, (long)nbc,
                                 (long)top_k, (long)(a_sorted ? 1 : 0), (long)AR};
                    void* qb[5] = {bufs[0], bufs[3], xb, xsb, nullptr};
                    int64_t qo[5] = {offs[0], offs[3], 0, 0, 0};
                    const int rc = metal_launch("gg_quant_moesort_i8", pq, s, qb, qo, 4, &qa,
                                                sizeof qa, (int)nbc, (int)((Tp + 7) / 8),
                                                true, 128);
                    if (rc == RAD_OK) {
                        void* mb[6] = {xb, xsb, bufs[1], bufs[2], bufs[4], bufs[5]};
                        int64_t mo[6] = {0, 0, offs[1], offs[2], offs[4], offs[5]};
                        return metal_launch("moe_gemm_ggml", pmoe, s, mb, mo, 6,
                                            &ma, sizeof ma, (int)ngrid, (int)ne, true, 256);
                    }
                }
            }
            return metal_launch("moe_gemm_ggml", pi8, s, bufs, offs, 6, &ma, sizeof ma,
                                (int)nb, (int)ne, true, 256);
        }
    }
    /* Slice 158: widen the sparse slot band from T <= 6*top_k (single-stream M<=6: 36 on DS41)
     * to 64 token rows (T <= 64*top_k = 384), still inside the sparse routing region T < 4*ne.
     * Multi-stream decode N=2..8 at M=4 verify is T=48/96/192 on DS41 and now keeps per-expert
     * shared-weight slots. Checked before the NAX prefill tile (T >= 16*top_k previously caught
     * T=96/192 here). The 64-row cap keeps skewed multi-request prompt prefill (T~950, >64 rows)
     * on the NAX 64-row tile, which skips empty experts and measured 34 % faster prompt_ms there;
     * the T=768 uniform row bench still favours the slot GEMV, so the cap is the skewed-routing
     * crossover, not the uniform one. T < 0x10000 keeps the 16-bit slot-list start/cnt packing
     * valid. RADIANCE_MOE_SLOTS_WIDE=0 restores the old T <= 6*top_k gate. */
    static const bool moe_slots_wide = [] {
        const char* e = std::getenv("RADIANCE_MOE_SLOTS_WIDE");
        return !(e && e[0] == '0' && e[1] == 0);
    }();
    static const bool moe_slots_dbg = [] {
        const char* e = std::getenv("RADIANCE_MOE_SLOTS_DBG");
        return e && e[0] == '1' && e[1] == 0;
    }();
    if (mt >= 0 && T < 4LL * ne && T < 0x10000LL &&
        (moe_slots_wide ? T <= 64LL * top_k : T <= 6LL * top_k)) {
        const long long nb = (N + 15) / 16;
        const long long nbc = K / 128;
        const int ks = (nbc % 8 == 0) ? 8 : ((nbc % 6 == 0) ? 6 : 8);
        if (nb <= 0x7fffffffLL && g_pipe_slot[mt]) {
            const bool list = moe_slots && g_pipe_sl && g_pipe_slg[mt] &&
                              T > 3LL * (long)top_k;
            if (moe_slots_dbg) {
                static long shown = -1;
                if (T != shown) {
                    shown = T;
                    std::fprintf(stderr, "[libr4d metal] moe_gemm_ggml slot path T=%lld ne=%lld "
                                 "list=%d (slice 158 wide gate)\n", T, ne, list ? 1 : 0);
                }
            }
            if (list)
                return gg_slg_launch(s, g_pipe_slg[mt], bufs, offs, &ma, (long)nb, (long)T, 32 * ks);
            return metal_launch("moe_gemm_ggml", g_pipe_slot[mt], s, bufs, offs, 6, &ma, sizeof ma,
                                (int)nb, (int)T, true, 32 * ks);
        }
    }
    if (mt >= 0 && T >= 16LL * top_k) {
        const long long nb = (N + 127) / 128;
        id<MTLComputePipelineState> pn = metal_pipe(49 + mt);
        if (pn && (K % 32) == 0 && nb <= 0x7fffffffLL && ne <= 0x7fffffffLL)
            return metal_launch("moe_gemm_ggml", pn, s, bufs, offs, 6, &ma, sizeof ma,
                                (int)nb, (int)ne, true, 128);
        if (ma.nslots * nb <= 0x7fffffffLL)
            return metal_launch("moe_gemm_ggml", metal_pipe(28 + mt), s, bufs, offs, 6, &ma,
                                sizeof ma, (int)(ma.nslots * nb), 1, true, 256);
    }
    /* Decode-band tensor GEMV (slices 109/113), fallback when the slot kernels are unavailable:
     * iq2/iq3 experts, M<=6 tokens (T <= 6*top_k), dense routing (T >= 4*n_expert) and wide N
     * (N >= 3072: the tensor path only beats the scalar row from ~N=2560 at K=5120). */
    if (mt >= 0 && T <= 6LL * top_k && T >= 4LL * ne && N >= 3072LL) {
        const long long nb = (N + 127) / 128;
        id<MTLComputePipelineState> pd = metal_pipe(53 + mt);
        if (pd && nb <= 0x7fffffffLL)
            return metal_launch("moe_gemm_ggml", pd, s, bufs, offs, 6, &ma, sizeof ma,
                                (int)nb, (int)T, true, 256);
    }
    /* Decode band: the bf16 activation goes straight into the kernel (no f32 scratch pass). */
    return metal_launch("moe_gemm_ggml", g_pipe_moe, s, bufs, offs, 6, &ma, sizeof ma, (int)N, (int)T);
}

/* Slice 120 down_reduce_combpost: moe_gather (+ shared fold) + mhc_post + collapse + rmsnorm in
 * one kernel (bit-exact to moe_gather + mhc_post_collapse_rmsnorm). Operands: ye, ew, inv, sh,
 * sg, h, post, comb, out, pre, x, w, y. */
int gg_gather_cp_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 13) return RAD_E_INVAL;
    const long long n = r4d_geti_or(a, "n", 0), hc = r4d_geti_or(a, "hc", 0),
                    top = r4d_geti_or(a, "top_k", 0);
    if (n <= 0 || n > 16384 || hc < 2 || hc > 8 || top <= 0) return RAD_E_SHAPE;
    const RadTensor *ye = r4d_opt(a, 0), *ew = r4d_opt(a, 1), *sl = r4d_opt(a, 2),
                    *sh = r4d_opt(a, 3), *sg = r4d_opt(a, 4), *h = r4d_opt(a, 5),
                    *po = r4d_opt(a, 6), *cb = r4d_opt(a, 7), *o = r4d_opt(a, 8),
                    *pre = r4d_opt(a, 9), *x = r4d_opt(a, 10), *w = r4d_opt(a, 11),
                    *Y = r4d_opt(a, 12);
    if (!ye || !ew || !sl || !h || !po || !cb || !o || !pre || !x || !w || !Y) return RAD_E_INVAL;
    if (!ye->data || !ew->data || !sl->data || !h->data || !po->data || !cb->data || !o->data ||
        !pre->data || !x->data || !w->data || !Y->data) return RAD_E_INVAL;
    if (x->rank != 2 || x->shape[0] < 1 || x->shape[0] > 65535 || x->shape[1] != n) return RAD_E_SHAPE;
    const long long rows = x->shape[0], T = rows * top;
    if (ye->dtype != RAD_BF16 || (ew->dtype != RAD_BF16 && ew->dtype != RAD_F32) ||
        sl->dtype != RAD_I32 || h->dtype != RAD_BF16 || po->dtype != RAD_F32 ||
        cb->dtype != RAD_F32 || o->dtype != RAD_BF16 || pre->dtype != RAD_F32 ||
        x->dtype != RAD_BF16 || Y->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!gg_inner1(sl) || r4d_numel(sl) < T || !r4d_contig(w) || r4d_numel(w) < n) return RAD_E_SHAPE;
    const bool has_sh = sh && sh->data && sg && sg->data;
    if ((sh && sh->data) != (sg && sg->data)) return RAD_E_INVAL;
    long long Mw = 0, Te = 0, My = 0, shrows = 0, sgrows = 0;
    const long long ew_ld = r4d_rows_pitch(ew, top, &Mw);
    const long long ye_ld = r4d_rows_pitch(ye, n, &Te);
    const long long y_ld = r4d_rows_pitch(Y, n, &My);
    if (ew_ld < 0 || ye_ld < 0 || y_ld < 0 || Mw < rows || Te < T || My < rows) return RAD_E_STRIDE;
    if (h->rank != 2 || h->shape[0] < rows || h->shape[1] != hc * n ||
        po->rank != 2 || po->shape[0] < rows || po->shape[1] != hc ||
        cb->rank != 2 || cb->shape[0] < rows || cb->shape[1] != hc * hc ||
        o->rank != 2 || o->shape[0] < rows || o->shape[1] != hc * n ||
        pre->rank != 2 || pre->shape[0] < rows || pre->shape[1] != hc)
        return RAD_E_SHAPE;
    long long sh_ld = 0, sg_ld = 0;
    int sig = 0;
    if (has_sh) {
        sh_ld = r4d_rows_pitch(sh, n, &shrows);
        sg_ld = r4d_rows_pitch(sg, 1, &sgrows);
        if (sh_ld < 0 || sg_ld < 0 || shrows < rows || sgrows < rows) return RAD_E_STRIDE;
        const char* act = r4d_gets(a, "act");
        if (act && !std::strcmp(act, "sigmoid")) sig = 1;
        else if (act && std::strcmp(act, "none")) return RAD_E_UNSUPPORTED;
    }
    void* bufs[13] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[13] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    if (metal_slice(ye->data, ((T > 0 ? T : 1) - 1) * ye_ld * 2 + n * 2, &bufs[0], &offs[0], "gather_combpost ye") != RAD_OK)
        return RAD_E_STRIDE;
    if (metal_slice(ew->data, (rows - 1) * ew_ld * (ew->dtype == RAD_F32 ? 4 : 2) + top * (ew->dtype == RAD_F32 ? 4 : 2), &bufs[1], &offs[1], "gather_combpost ew") != RAD_OK)
        return RAD_E_STRIDE;
    if (metal_slice(sl->data, T * 4, &bufs[2], &offs[2], "gather_combpost inv") != RAD_OK)
        return RAD_E_STRIDE;
    if (has_sh) {
        if (metal_slice(sh->data, (rows - 1) * sh_ld * 2 + n * 2, &bufs[3], &offs[3], "gather_combpost sh") != RAD_OK ||
            metal_slice(sg->data, (rows - 1) * sg_ld * 2 + 2, &bufs[4], &offs[4], "gather_combpost sg") != RAD_OK)
            return RAD_E_STRIDE;
    } else {
        bufs[3] = bufs[0]; offs[3] = offs[0];
        bufs[4] = bufs[0]; offs[4] = offs[0];
    }
    if (metal_slice(h->data, (rows - 1) * h->stride[0] * 2 + hc * n * 2, &bufs[5], &offs[5], "gather_combpost h") != RAD_OK ||
        metal_slice(po->data, ((rows - 1) * po->stride[0] + hc) * 4, &bufs[6], &offs[6], "gather_combpost post") != RAD_OK ||
        metal_slice(cb->data, ((rows - 1) * cb->stride[0] + hc * hc) * 4, &bufs[7], &offs[7], "gather_combpost comb") != RAD_OK ||
        metal_slice(o->data, ((rows - 1) * o->stride[0] + hc * n) * 2, &bufs[8], &offs[8], "gather_combpost out") != RAD_OK ||
        metal_slice(pre->data, ((rows - 1) * pre->stride[0] + (hc - 1) * pre->stride[1] + 1) * 4, &bufs[9], &offs[9], "gather_combpost pre") != RAD_OK ||
        metal_slice(x->data, ((rows - 1) * x->stride[0] + n) * 2, &bufs[10], &offs[10], "gather_combpost x") != RAD_OK ||
        metal_slice(w->data, r4d_numel(w) * (w->dtype == RAD_F32 ? 4 : 2), &bufs[11], &offs[11], "gather_combpost w") != RAD_OK ||
        metal_slice(Y->data, ((rows - 1) * y_ld + n) * 2, &bufs[12], &offs[12], "gather_combpost y") != RAD_OK)
        return RAD_E_STRIDE;
    GgCpArgsM cp{};
    cp.ye_ld = ye_ld; cp.ew_ld = ew_ld; cp.sh_ld = sh_ld; cp.sg_ld = sg_ld;
    cp.hp = h->stride[0]; cp.ptp = po->stride[0]; cp.cbp = cb->stride[0]; cp.op = o->stride[0];
    cp.pp = pre->stride[0]; cp.pst = pre->stride[1]; cp.x_ld = x->stride[0]; cp.y_ld = y_ld;
    cp.M = (int)rows; cp.n = (int)n; cp.top_k = (int)top; cp.hc = (int)hc;
    cp.f32ew = ew->dtype == RAD_F32 ? 1 : 0; cp.has_sh = has_sh ? 1 : 0; cp.sig = sig;
    cp.wf32 = w->dtype == RAD_F32 ? 1 : 0;
    cp.eps = (float)r4d_getf(a, "eps", 1e-6);
    cp.wadd = (float)r4d_getf(a, "wadd", 0.0);
    cp.mult = (float)r4d_getf(a, "mult", 1.0);
    return metal_launch("moe_gather_combpost", g_pipe_cp, s, bufs, offs, 13, &cp, sizeof cp,
                        (int)rows, 1, true, 256);
}

int gg_embed_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const RadTensor *tok = r4d_opt(a, 0), *w = r4d_opt(a, 1), *x = r4d_opt(a, 2);
    if (!tok || !w || !x || !tok->data || !w->data || !x->data) return RAD_E_INVAL;
    const GgTypeM* gt = gg_type_m(r4d_gets(a, "type"));
    if (!gt) return RAD_E_DTYPE;
    const long long E = r4d_geti_or(a, "n_embd", 0), V = r4d_geti_or(a, "n_vocab", 0);
    const long long voff = r4d_geti_or(a, "vocab_offset", 0);
    if (E <= 0 || V <= 0 || voff < 0 || E % gt->qk || E > 0x7fffffffLL || V > 0x7fffffffLL)
        return RAD_E_SHAPE;
    if (tok->dtype != RAD_I32 || !r4d_contig(tok)) return RAD_E_DTYPE;
    if (x->dtype != RAD_BF16) return RAD_E_DTYPE;
    if (!w->data || w->rank != 2 || w->shape[0] < V) return RAD_E_SHAPE;
    const long long rb = E / gt->qk * gt->bb;
    int ty = 0;
    long long w_ld = 0;
    if (w->dtype == RAD_U8) {
        if (w->shape[1] != rb && w->shape[1] != E) return RAD_E_SHAPE;
        ty = gt->t;
        w_ld = rb;
    } else if (w->dtype == RAD_F32) {
        if (w->shape[1] != E || !gg_inner1(w)) return RAD_E_SHAPE;
        ty = 7;
        w_ld = (long long)w->stride[0] * 4;
    } else {
        return RAD_E_DTYPE;
    }
    long long M = 0;
    const long long x_ld = r4d_rows_pitch(x, E, &M);
    if (x_ld < 0) return RAD_E_STRIDE;
    if (M <= 0 || M > 0x7fffffffLL || r4d_numel(tok) < M) return RAD_E_SHAPE;
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    uint32_t mult_bits = 0;
    std::memcpy(&mult_bits, &mult, 4);
    const long long wrb = ty == 7 ? E * 4 : rb;
    const long long wbytes = (V - 1) * w_ld + wrb;
    const long long xbytes = ((M - 1) * x_ld + E) * 2;
    void* bufs[3] = {nullptr, nullptr, nullptr};
    int64_t offs[3] = {0, 0, 0};
    if (metal_slice(tok->data, M * 4, &bufs[0], &offs[0], "embed_lookup_ggml tok") != RAD_OK ||
        metal_slice(w->data, wbytes, &bufs[1], &offs[1], "embed_lookup_ggml w") != RAD_OK ||
        metal_slice(x->data, xbytes, &bufs[2], &offs[2], "embed_lookup_ggml x") != RAD_OK)
        return RAD_E_STRIDE;
    GgEmbedArgsM ma{(long)w_ld, (long)x_ld, (long)E, (long)V, (long)M, (long)voff, (long)ty,
                    (long)mult_bits};
    return metal_launch("embed_lookup_ggml", metal_pipe(3), s, bufs, offs, 3, &ma,
                        sizeof ma, (int)(E / 8), (int)M);
}

/* Slice 120: gemm_nt_q dtype i8a8h (Mistral trunk). Weights are plane views ("codes" i8 and
 * "scale" bf16, group 128); xq/xs are had_quant_act_i8g's row-major pair. Bind every buffer at
 * offset 0 (byte offsets ride in args) so no cold setBuffer offset mapping. */
struct I8A8HA { long x_ld, w_ld, y_ld, xs_ld, ws_ld, M, N, K;
                long xoff, woff, xsoff, wsoff, yoff; };
struct GgW2A8A { long x_ld, y_ld, xs_ld, M, N, K;
                 long xoff, woff, xsoff, wsoff, yoff, asumoff; };
struct GgLogitsA { long x_ld, w_ld, ws_ld, y_ld, M, N, K;
                   long xoff, woff, wsoff, yoff; int wmode; int smode; };

static int i8a8h_gemm_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 5) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *xs = r4d_opt(a, 1), *w = r4d_opt(a, 2),
                    *ws = r4d_opt(a, 3), *y = r4d_opt(a, 4);
    if (!x || !xs || !w || !ws || !y || !x->data || !xs->data || !w->data ||
        !ws->data || !y->data) return RAD_E_INVAL;
    if (x->dtype != RAD_I8 || xs->dtype != RAD_F32 || w->dtype != RAD_I8 ||
        ws->dtype != RAD_BF16 || y->dtype != RAD_BF16) return RAD_E_DTYPE;
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    const long long ngg = r4d_geti_or(a, "group", 128);
    if (N < 1 || K < 1 || (K % 128) || ngg != 128) return RAD_E_SHAPE;
    const long long ns4 = K / 128;
    long long M = 0, My = 0, Mw = 0, Mxs = 0, Mws = 0;
    const long long x_ld = r4d_rows_pitch(x, K, &M);
    const long long y_ld = r4d_rows_pitch(y, N, &My);
    const long long w_ld = r4d_rows_pitch(w, K, &Mw);
    const long long xs_ld = r4d_rows_pitch(xs, ns4, &Mxs);
    const long long ws_ld = r4d_rows_pitch(ws, ns4, &Mws);
    if (x_ld < 0 || y_ld < 0 || w_ld < 0 || xs_ld < 0 || ws_ld < 0) return RAD_E_STRIDE;
    if (M < 1 || My < M || Mxs < M || Mw < N || Mws < N) return RAD_E_SHAPE;
    void* bufs[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[5] = {0, 0, 0, 0, 0};
    if (metal_slice(x->data, ((M - 1) * x_ld + K), &bufs[0], &offs[0], "i8a8h x") != RAD_OK ||
        metal_slice(xs->data, (((M - 1) * xs_ld + ns4) * 4), &bufs[1], &offs[1], "i8a8h xs") != RAD_OK ||
        metal_slice(w->data, ((N - 1) * w_ld + K), &bufs[2], &offs[2], "i8a8h w") != RAD_OK ||
        metal_slice(ws->data, (((N - 1) * ws_ld + ns4) * 2), &bufs[3], &offs[3], "i8a8h ws") != RAD_OK ||
        metal_slice(y->data, (((M - 1) * y_ld + N) * 2), &bufs[4], &offs[4], "i8a8h y") != RAD_OK)
        return RAD_E_STRIDE;
    I8A8HA arg{};
    arg.x_ld = x_ld; arg.w_ld = w_ld; arg.y_ld = y_ld;
    arg.xs_ld = xs_ld; arg.ws_ld = ws_ld; arg.M = M; arg.N = N; arg.K = K;
    arg.xoff = offs[0]; arg.woff = offs[2]; arg.xsoff = offs[1]; arg.wsoff = offs[3]; arg.yoff = offs[4];
    const int64_t z5[5] = {0, 0, 0, 0, 0};
    if (!g_init_ok) metal_init();
    if (g_init_ok && g_pipe_i8a8h_nax && M >= 64 && (N % 128) == 0) {
        const long long nm = (M + 63) / 64, nb = N / 128;
        if (nm <= INT32_MAX && nb <= INT32_MAX)
            return metal_launch("gemm_nt_q_i8a8h", g_pipe_i8a8h_nax, s, bufs, z5, 5,
                                &arg, sizeof arg, (int)nm, (int)nb, true, 256);
    }
    if (g_init_ok && g_pipe_i8a8h_row)
        return metal_launch("gemm_nt_q_i8a8h", g_pipe_i8a8h_row, s, bufs, z5, 5,
                            &arg, sizeof arg, (int)((N + 3) / 4), (int)((M + 7) / 8), true, 128);
    return RAD_E_DEVICE;
}

/* Slice 122: gemm_nt_q dtype w2a8 (MTP 2-bit draft head). Weight = r4d.w2a8.frag.g128 bytes
 * (N*K/4), b_scale = r4d.w2a8.sz.g128 (N*(K/128)*4) dwords; activation x i8 in quant_act_i8's
 * step order, xs f32 one per row, asum f32 [K/128][mpad]. Fold in libref order (bit-exact). */
static int w2a8_gemm_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 6) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *xs = r4d_opt(a, 1), *w = r4d_opt(a, 2),
                    *ws = r4d_opt(a, 3), *y = r4d_opt(a, 4), *asum = r4d_opt(a, 5);
    if (!x || !xs || !w || !ws || !y || !asum || !x->data || !xs->data || !w->data ||
        !ws->data || !y->data || !asum->data) return RAD_E_INVAL;
    if (x->dtype != RAD_I8 || xs->dtype != RAD_F32 || y->dtype != RAD_BF16 ||
        asum->dtype != RAD_F32) return RAD_E_DTYPE;
    const long long N = r4d_geti_or(a, "N", 0), K = r4d_geti_or(a, "K", 0);
    const long long ngg = r4d_geti_or(a, "group", 0);
    if (N < 1 || K < 1 || (K % 128) || (N % 16) || ngg != 128) return RAD_E_SHAPE;
    long long M = 0, My = 0, Mxs = 0;
    const long long x_ld = r4d_rows_pitch(x, K, &M);
    const long long y_ld = r4d_rows_pitch(y, N, &My);
    const long long xs_ld = r4d_rows_pitch(xs, 1, &Mxs);
    if (x_ld < 0 || y_ld < 0 || xs_ld < 0) return RAD_E_STRIDE;
    if (M < 1 || My < M || Mxs < M) return RAD_E_SHAPE;
    const long long G = K / 128, mpad = (M + 15) / 16 * 16;
    if (!r4d_contig(asum) || rad_tensor_numel(asum) < G * mpad) return RAD_E_SHAPE;
    void* bufs[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int64_t offs[6] = {0, 0, 0, 0, 0, 0};
    if (metal_slice(x->data, ((M - 1) * x_ld + K), &bufs[0], &offs[0], "w2a8 x") != RAD_OK ||
        metal_slice(xs->data, (M * xs_ld * 4), &bufs[1], &offs[1], "w2a8 xs") != RAD_OK ||
        metal_slice(w->data, (N * K / 4), &bufs[2], &offs[2], "w2a8 w") != RAD_OK ||
        metal_slice(ws->data, (N * G * 4), &bufs[3], &offs[3], "w2a8 ws") != RAD_OK ||
        metal_slice(y->data, (((M - 1) * y_ld + N) * 2), &bufs[4], &offs[4], "w2a8 y") != RAD_OK ||
        metal_slice(asum->data, (G * mpad * 4), &bufs[5], &offs[5], "w2a8 asum") != RAD_OK)
        return RAD_E_STRIDE;
    GgW2A8A arg{};
    arg.x_ld = x_ld; arg.y_ld = y_ld; arg.xs_ld = xs_ld; arg.M = M; arg.N = N; arg.K = K;
    arg.xoff = offs[0]; arg.woff = offs[2]; arg.xsoff = offs[1]; arg.wsoff = offs[3];
    arg.yoff = offs[4]; arg.asumoff = offs[5];
    if (!g_init_ok) metal_init();
    const int which = M == 1 ? 0 : M == 2 ? 1 : 2;
    const int MT = M == 1 ? 1 : M == 2 ? 2 : 4;
    const id<MTLComputePipelineState> p = g_pipe_w2a8[which];
    if (!g_init_ok || !p) return RAD_E_DEVICE;
    const int64_t z6[6] = {0, 0, 0, 0, 0, 0};
    return metal_launch("gemm_nt_q_w2a8", p, s, bufs, z6, 6, &arg, sizeof arg,
                        (int)((N + 127) / 128), (int)((M + MT - 1) / MT), true, 128);
}

/* Slice 120: logits_gemm over an int8 joined head (codes i8 + scale bf16 per (row,128 K), no
 * transform) or a plain bf16 head. One warp a vocabulary row, MT=1 for single-token prefill. */
static int logits_i8_m(const RadArgs* a, RadStream s) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const RadTensor *x = r4d_opt(a, 0), *w = r4d_opt(a, 1), *y = r4d_opt(a, 2);
    if (!x || !w || !y || !x->data || !w->data || !y->data) return RAD_E_INVAL;
    if (x->dtype != RAD_BF16 || y->dtype != RAD_F32) return RAD_E_DTYPE;
    const long long N = r4d_geti_or(a, "n_vocab", 0), K = r4d_geti_or(a, "n_embd", 0);
    if (N < 1 || K < 256 || (K % 128)) return RAD_E_SHAPE;
    long long M = 0, My = 0;
    const long long x_ld = r4d_rows_pitch(x, K, &M);
    const long long y_ld = r4d_rows_pitch(y, N, &My);
    if (x_ld < 0 || y_ld < 0) return RAD_E_STRIDE;
    if (M < 1 || My < M) return RAD_E_SHAPE;
    void* bufs[4] = {nullptr, nullptr, nullptr, nullptr};
    int64_t offs[4] = {0, 0, 0, 0};
    if (metal_slice(x->data, (((M - 1) * x_ld + K) * 2), &bufs[0], &offs[0], "logits x") != RAD_OK ||
        metal_slice(y->data, (((M - 1) * y_ld + N) * 4), &bufs[3], &offs[3], "logits y") != RAD_OK)
        return RAD_E_STRIDE;
    GgLogitsA arg{};
    arg.x_ld = x_ld; arg.y_ld = y_ld; arg.M = M; arg.N = N; arg.K = K;
    arg.xoff = offs[0]; arg.yoff = offs[3];
    const RadPlanesHeader* h = rad_planes_header(w->data);
    if (h) {
        const RadPlanesEntry *ec = nullptr, *es = nullptr;
        rad_planes_find(w->data, "codes", &ec);
        rad_planes_find(w->data, "scale", &es);
        if (!ec || !es || h->transform[0] != '\0' || ec->dtype != RAD_I8 ||
            ec->block[0] != 1 || ec->block[1] != 1 || es->block[0] != 1 || es->block[1] != 128 ||
            ec->rows != N || ec->cols != K || es->rows != N || es->cols != K / 128)
            return RAD_E_DTYPE;
        if (metal_slice(w->data, h->bytes, &bufs[1], &offs[1], "logits w") != RAD_OK)
            return RAD_E_STRIDE;
        bufs[2] = bufs[1]; offs[2] = offs[1];
        arg.woff = offs[1] + ec->offset;
        arg.wsoff = offs[1] + es->offset;
        arg.w_ld = ec->row_bytes;
        arg.ws_ld = es->row_bytes;
        arg.wmode = 1;
        arg.smode = es->dtype == RAD_BF16 ? 0 : es->dtype == RAD_F16 ? 1 : es->dtype == RAD_F32 ? 2 : -1;
        if (arg.smode < 0) return RAD_E_DTYPE;
    } else {
        return RAD_E_DTYPE;
    }
    if (!g_init_ok) metal_init();
    const id<MTLComputePipelineState> p = g_pipe_lg_i8;
    if (!g_init_ok || !p) return RAD_E_DEVICE;
    const int64_t z4[4] = {0, 0, 0, 0};
    return metal_launch("logits_gemm_i8", p, s, bufs, z4, 4, &arg, sizeof arg,
                        (int)((N + 3) / 4), (int)((M + 31) / 32), true, 128);
}

}  // namespace

extern "C" int r4d_rad_gemm_nt_ggml_gemv(const RadArgs* a, RadStream s) {
    return gg_gemm_m(a, s, "N", "K", false);
}
extern "C" int r4d_rad_gemm_i8a8h_metal(const RadArgs* a, RadStream s) {
    return i8a8h_gemm_m(a, s);
}
extern "C" int r4d_rad_gemm_w2a8_metal(const RadArgs* a, RadStream s) {
    return w2a8_gemm_m(a, s);
}
extern "C" int r4d_rad_logits_i8_metal(const RadArgs* a, RadStream s) {
    return logits_i8_m(a, s);
}
extern "C" int r4d_rad_gemm_nt_ggml_tiled(const RadArgs* a, RadStream s) {
    return gg_gemm_m(a, s, "N", "K", false);
}
extern "C" int r4d_rad_gemm_nt_ggml2(const RadArgs* a, RadStream s) { return gg_multi2_m(a, s); }
extern "C" int r4d_rad_gemm_nt_ggml_rope(const RadArgs* a, RadStream s) { return gg_gemm_rope_m(a, s); }
extern "C" int r4d_rad_gemm_nt_ggml_gated(const RadArgs* a, RadStream s) { return gg_gemm_gated_m(a, s); }
extern "C" int r4d_rad_gemm_nt_ggml8(const RadArgs* a, RadStream s) { return gg_multi8_m(a, s); }
extern "C" int r4d_rad_logits_gemm_ggml_gemv(const RadArgs* a, RadStream s) {
    return gg_gemm_m(a, s, "n_vocab", "n_embd", true);
}
extern "C" int r4d_rad_logits_gemm_ggml_tiled(const RadArgs* a, RadStream s) {
    return gg_gemm_m(a, s, "n_vocab", "n_embd", true);
}
extern "C" int r4d_rad_moe_gemm_ggml_gemv(const RadArgs* a, RadStream s) { return gg_moe_m(a, s); }
extern "C" int r4d_rad_moe_gemm_ggml_tiled(const RadArgs* a, RadStream s) { return gg_moe_m(a, s); }
extern "C" int r4d_rad_moe_gemm_ggml_gated(const RadArgs* a, RadStream s) { return gg_moe_m(a, s, true); }
extern "C" int r4d_rad_moe_gather_combpost(const RadArgs* a, RadStream s) { return gg_gather_cp_m(a, s); }
extern "C" int r4d_rad_embed_lookup_ggml(const RadArgs* a, RadStream s) { return gg_embed_m(a, s); }

/* Slice 87: compile the ggml MSL library at plugin open (load) rather than on the first prefill. */
extern "C" void r4d_ds41_metal_warm_ggml(void) { if (rad_metal_device()) metal_init(); }
