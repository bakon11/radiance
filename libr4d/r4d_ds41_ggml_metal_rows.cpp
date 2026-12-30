/* r4d_ds41_ggml_metal_rows.cpp -- the Metal build's row table: the DS41 ggml rows (slice 73),
 * the attention, sparse-walk and elem rows (slice 74), and the MoE/quant rows (slice 75)
 * declared against libr4d's row ABI.  Only the rows the Metal build serves are in kKernels; the
 * launchers live in r4d_ds41_ggml_metal.mm, r4d_ds41_attn_metal.mm and r4d_ds41_moe_metal.mm. */
#include "r4d_plugin.h"
#include "rad_planes.h"
#include "rad_host_planes.h"
#include "r4d_args.h"
#include "rad_op_schemas.h"
#include "rad_abi_layout.h"
#include "rad_row_macros.h"
#include "rad_host_common.h"

#include <cstring>
#include <thread>

/* Slice 123: Metal launchers + the fp8_ds mqa shape hook (libref's shape fn refuses fp8_ds). */
extern "C" int r4d_rad_mqa_attn_sparse_h256_metal(const RadArgs*, RadStream);
extern "C" int r4d_rad_ple_conv_bf16_metal(const RadArgs*, RadStream);
extern "C" int r4d_rad_gdp_chunk_bf16_metal(const RadArgs*, RadStream);
extern "C" int r4d_rad_relu2_clamped_bf16_metal(const RadArgs*, RadStream);
extern "C" int r4d_rad_wres_read_bf16_metal(const RadArgs*, RadStream);
extern "C" int r4d_rad_wres_write_bf16_metal(const RadArgs*, RadStream);
extern "C" int r4d_rad_rmsnorm_quant_fp8_metal(const RadArgs*, RadStream);
extern "C" int r4d_rad_wres_read_quant_fp8_metal(const RadArgs*, RadStream);
extern "C" int r4d_rad_embed_lookup_bf16_metal(const RadArgs*, RadStream);
extern "C" int r4d_rad_hc_enter_bf16_metal(const RadArgs*, RadStream);
extern "C" int r4d_rad_kv_store_fp8ds_metal(const RadArgs*, RadStream);
extern "C" int r4d_shape_wres_read_rmsnorm_quant_fp8(const RadParam*, int, int, RadOpdDesc*);
extern "C" int64_t r4d_rad_moe_mxfp4_scratch(const RadArgs*);
extern "C" int r4d_rad_gdp_update_bf16_metal(const RadArgs*, RadStream);
extern "C" int r4d_rad_had_quant_act_i8g_metal(const RadArgs*, RadStream);
extern "C" int r4d_rad_router_sigmoid_topk(const RadArgs*, RadStream);
extern "C" int r4d_rad_mul_weight_bf16(const RadArgs*, RadStream);
extern "C" int r4d_shape_mqa_attn_sparse(const RadParam*, int, int, RadOpdDesc*);

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

/* Exact RTNE f32 -> bf16 x8: the same rule as rad_f32_to_bf16 (NaN keeps its top bits with the
 * quiet bit set), packed two float32x4 into eight bf16. */
#if defined(__ARM_NEON) || defined(__aarch64__)
static inline uint16x8_t host_bf16x8(float32x4_t a, float32x4_t b) {
    uint32x4_t ua = vreinterpretq_u32_f32(a), ub = vreinterpretq_u32_f32(b);
    const uint32x4_t rnd = vdupq_n_u32(0x7fffu), one = vdupq_n_u32(1u);
    const uint32x4_t absthr = vdupq_n_u32(0x7f800000u), quiet = vdupq_n_u32(0x0040u);
    uint32x4_t na = vcgtq_u32(vandq_u32(ua, vdupq_n_u32(0x7fffffffu)), absthr);
    uint32x4_t nb = vcgtq_u32(vandq_u32(ub, vdupq_n_u32(0x7fffffffu)), absthr);
    uint32x4_t ra = vaddq_u32(vaddq_u32(ua, rnd), vandq_u32(vshrq_n_u32(ua, 16), one));
    uint32x4_t rb = vaddq_u32(vaddq_u32(ub, rnd), vandq_u32(vshrq_n_u32(ub, 16), one));
    uint32x4_t ya = vbslq_u32(na, vorrq_u32(vshrq_n_u32(ua, 16), quiet), vshrq_n_u32(ra, 16));
    uint32x4_t yb = vbslq_u32(nb, vorrq_u32(vshrq_n_u32(ub, 16), quiet), vshrq_n_u32(rb, 16));
    return vcombine_u16(vmovn_u32(ya), vmovn_u32(yb));
}

template <bool TAB>
static inline void host_embed_emit16(uint8x16_t p, float32x4_t vsg, float32x4_t vmult,
                                     int8x16_t vtbl, uint16_t* dst) {
    float32x4_t f0, f1, f2, f3;
    if (TAB) {
        const int8x16_t g = vqtbl1q_s8(vtbl, p);
        const int16x8_t l16 = vmovl_s8(vget_low_s8(g));
        const int16x8_t h16 = vmovl_s8(vget_high_s8(g));
        f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(l16)));
        f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(l16)));
        f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h16)));
        f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(h16)));
    } else {
        const uint16x8_t l16 = vmovl_u8(vget_low_u8(p));
        const uint16x8_t h16 = vmovl_u8(vget_high_u8(p));
        f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(l16)));
        f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(l16)));
        f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(h16)));
        f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(h16)));
    }
    f0 = vmulq_f32(vmulq_f32(f0, vsg), vmult);
    f1 = vmulq_f32(vmulq_f32(f1, vsg), vmult);
    f2 = vmulq_f32(vmulq_f32(f2, vsg), vmult);
    f3 = vmulq_f32(vmulq_f32(f3, vsg), vmult);
    vst1q_u16(dst, host_bf16x8(f0, f1));
    vst1q_u16(dst + 8, host_bf16x8(f2, f3));
}

/* n_embd 256, group 32, contiguous row: eight 32-value groups, each 16 code bytes -> 32 bf16. */
template <bool TAB>
static inline void host_embed_row256(const uint8_t* row, const uint16_t* sc, uint16_t* dst,
                                     int8x16_t vtbl, float mult) {
    const float32x4_t vmult = vdupq_n_f32(mult);
    for (int g = 0; g < 8; ++g) {
        const float32x4_t vsg = vdupq_n_f32(rad_f16_to_f32(sc[g]));
        const uint8x16_t b = vld1q_u8(row + g * 16);
        const uint8x16_t lo = vandq_u8(b, vdupq_n_u8(15));
        const uint8x16_t hi = vshrq_n_u8(b, 4);
        const uint8x16_t p0 = vzip1q_u8(lo, hi);
        const uint8x16_t p1 = vzip2q_u8(lo, hi);
        host_embed_emit16<TAB>(p0, vsg, vmult, vtbl, dst + g * 32);
        host_embed_emit16<TAB>(p1, vsg, vmult, vtbl, dst + g * 32 + 16);
    }
}
#endif

#define R4D_DS41_SPECS
#include "r4d_ds41_ggml.inc"
#include "r4d_ds41_sparse.inc"
#include "r4d_ds41_walk.inc"
#include "r4d_ds41_elem.inc"
#undef R4D_DS41_SPECS

/* Slice 75 MoE/quant rows: the constraints libr4d's table states for these rows, restated here
 * because this Metal-only translation unit does not compile r4d_rows.cpp. */
static const RadConstraint cMetalMoeScatter[] = {
    C_GE("M", 1), C_GE("n_expert", 1), C_LE("n_expert", 512), C_GE("top_k", 1),
};
static const RadConstraint cMetalMoeMx[] = {
    C_GE("M", 1), C_LE("M", 32767), C_GE("N", 1), C_DIV("K", 128), C_GE("n_expert", 2),
    C_LE("n_expert", 512), C_GE("top_k", 1), C_LE("top_k", 32), C_EQ("group", 128),
    C_IN("dtype", "mxfp4a8"),
};
static const RadConstraint cMetalMoeGather[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("top_k", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalQuantFp8[] = {
    C_DIV("n", 4), C_EQ("group", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalQuantFp8G32[] = {
    C_DIV("n", 32), C_EQ("group", 32), C_IN("dtype", "bf16"),
};
/* Slice 77 dense rows: the plain gemm_nt, gemm_nt_f32 and rmsnorm as the DS41 graph issues them. */
static const RadConstraint cMetalGemmNt[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalGemmNtF32[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 1), C_IN("dtype", "bf16"),
};
/* Slice 155: the vision tower's four ref ops as Metal rows (r4d_ds41_attn.metal). */
static const RadConstraint cMetalGemmBias[] = {
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 1), C_IN("dtype", "bf16"),
    C_IN("act", "none gelu gelu_tanh lrelu mish sigmoid lrelu001"),
};
static const RadConstraint cMetalEmbedAttn[] = {
    C_GE("M", 1), C_LE("M", 2147483647), C_EQ("head_dim", 64), C_EQ("causal", 0),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalActMul[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("act", "silu"), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalAdd[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalRmsnorm[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
/* Slice 120: Mistral 5 Nano's int8 trunk (gemm_nt_q i8a8h, group 128) and int8/bf16 logits head. */
static const RadConstraint cMetalGemmI8A8H[] = {
    C_GE("M", 1), C_GE("N", 16), C_GE("K", 128), C_DIV("K", 128),
    C_EQ("group", 128), C_IN("dtype", "i8a8h"),
};
/* Slice 122: the MTP draft head's 2-bit grid, declared exactly as libr4d's HIP row cGemmNtW2A8. */
static const RadConstraint cMetalGemmW2A8[] = {
    C_DIV("K", 128), C_DIV("N", 16), C_EQ("group", R4D_W2_GROUP), C_IN("dtype", "w2a8"),
};
static const RadConstraint cMetalLogitsGemm[] = {
    C_DIV("n_embd", 128), C_IN("dtype", "bf16"),
};
static int metal_layout_i8_logits(const RadParam*, int, int, const RadEncoding*, const int*,
                                 const RadTensor*, int, RadLayout*);
static int metal_relayout_i8_logits(const RadParam*, int, int, const RadEncoding*, const int*,
                                    const RadTensor*, int, void*, int64_t);
static int metal_unrelayout_i8_logits(const RadParam*, int, int, const RadEncoding*, const int*,
                                      const void*, int64_t, const RadTensor*, int);
extern "C" int r4d_ds41_moe_layout_mxfp4(const RadParam*, int, int, const RadEncoding*, const int*,
                                         const RadTensor*, int, RadLayout*);
static const RadConstraint cMetalSwiglu[] = { C_IN("dtype", "bf16") };
/* Slice 122 decode glue: the two-linear projection wave and the window key's norm, rope, round
 * trip and cache scatter. The waves split by block size like gemm_nt_ggml's rows: the 256-value
 * block types with K a multiple of 256, the 32-value ones with K a multiple of 32. */
static const RadConstraint cMetalGgml2Qk256[] = {
    C_GE("M", 2), C_LE("M", 6), C_GE("K", 256), C_DIV("K", 256), C_GE("N0", 1), C_GE("N1", 1),
    C_IN("type", "q5_K q6_K iq2_xxs iq1_s iq3_xxs"), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalGgml2Qk32[] = {
    C_GE("M", 2), C_LE("M", 6), C_GE("K", 32), C_DIV("K", 32), C_GE("N0", 1), C_GE("N1", 1),
    C_IN("type", "q8_0 iq4_nl"), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalGgml8Qk256[] = {
    C_GE("M", 2), C_LE("M", 6), C_GE("K", 256), C_DIV("K", 256), C_GE("N", 1),
    C_IN("type", "q5_K q6_K iq2_xxs iq1_s iq3_xxs"), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalGgml8Qk32[] = {
    C_GE("M", 2), C_LE("M", 6), C_GE("K", 32), C_DIV("K", 32), C_GE("N", 1),
    C_IN("type", "q8_0 iq4_nl"), C_IN("dtype", "bf16"),
};
/* Slice 141 decode glue folds: GGUF linear + rope (M 2..6, gptj, even off) and gate_up GGUF
 * linear + clamped SwiGLU (M 2..6, N even). Block-size split as gemm_nt_ggml's rows. */
static const RadConstraint cMetalGgmlRopeQk256[] = {
    C_GE("M", 2), C_LE("M", 6), C_GE("K", 256), C_DIV("K", 256), C_GE("N", 1),
    C_GE("head_dim", 2), C_GE("rot", 2), C_DIV("rot", 2), C_GE("off", 0), C_DIV("off", 2),
    C_IN("type", "q5_K q6_K"), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalGgmlRopeQk32[] = {
    C_GE("M", 2), C_LE("M", 6), C_GE("K", 32), C_DIV("K", 32), C_GE("N", 1),
    C_GE("head_dim", 2), C_GE("rot", 2), C_DIV("rot", 2), C_GE("off", 0), C_DIV("off", 2),
    C_IN("type", "q8_0"), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalGgmlGatedQk256[] = {
    C_GE("M", 2), C_LE("M", 6), C_GE("K", 256), C_DIV("K", 256), C_GE("N", 2), C_DIV("N", 2),
    C_IN("type", "q5_K q6_K"), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalGgmlGatedQk32[] = {
    C_GE("M", 2), C_LE("M", 6), C_GE("K", 32), C_DIV("K", 32), C_GE("N", 2), C_DIV("N", 2),
    C_IN("type", "q8_0"), C_IN("dtype", "bf16"),
};
/* Slice 141-fix: the folded attn_sparse_sink the arch selects only where Metal's decode SGMM
 * merge really runs the rope + roundtrip epilogue. M <= 6 is the bench-tested merge band (m 7..8
 * keep the two-launch chain; their splits=9/8 spin barrier was outside the tested set). */
static const RadConstraint cMetalAttnSinkFold[] = {
    C_GE("M", 1), C_LE("M", 6), C_GE("heads", 8), C_DIV("heads", 8), C_EQ("dim", 512),
    C_GE("window", 1), C_LE("window", 1024), C_GE("ratio", 0), C_LE("ratio", 64),
    C_GE("topk", 0), C_LE("topk", 2048), C_IN("dtype", "bf16"),
    C_GE("o_rope_rot", 2), C_DIV("o_rope_rot", 2), C_GE("o_rope_off", 0),
    C_EQ("o_rope_block", 32),
};
/* The launcher's band: one head (n == head_dim), block 32, an even off, gptj, fp8_e4m3/ue8m0. */
static const RadConstraint cMetalNormRopeStore[] = {
    C_GE("M", 1), C_EQ("n_head", 1), C_GE("head_dim", 2), C_GE("rot", 2),
    C_DIV("rot", 2), C_GE("off", 0), C_DIV("off", 2), C_GE("inverse", 0), C_LE("inverse", 1),
    C_IN("mode", "gptj"), C_EQ("block", 32), C_GE("block_size", 1), C_GE("n", 32),
    C_LE("n", 16384), C_DIV("n", 32), C_IN("format", "fp8_e4m3"), C_IN("scale", "ue8m0"),
    C_IN("dtype", "bf16"),
};
/* Slice 83 DSpark proposal row: exact per-row top-R selection as libref, f32 or bf16 logits. */
static const RadConstraint cMetalRowTopkF32[] = {
    C_GE("N", 1), C_GE("M", 1), C_LE("M", 65535), C_GE("R", 1), C_LE("R", 32),
    C_IN("dtype", "f32 bf16"),
};
static const RadConstraint cMetalMhcPlain[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 1), C_LE("n", 16384),
    C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
};
/* Slice 85: the same-dtype bf16 staging copy and the greedy argmax. */
static const RadConstraint cMetalCastBf16[] = {
    C_IN("from", "bf16"), C_IN("to", "bf16"),
};
static const RadConstraint cMetalSampleArgmax[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n_vocab", 1),
};
/* Slice 123: Mistral/NemoChonk prefill rows ported from the HIP tables (Metal-only additions). */
static const RadConstraint cMetalMqaSparseBf16[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1),
                                                     C_LE("heads", 64), C_EQ("head_dim", 256),
                                                     C_GE("block_size", 1), C_IN("dtype", "bf16"),
                                                     C_IN("kv_dtype", "bf16") };
static const RadConstraint cMetalMqaSparseFp8ds[] = { C_GE("M", 1), C_LE("M", 65535), C_GE("heads", 1),
                                                      C_LE("heads", 64), C_EQ("head_dim", 256),
                                                      C_GE("block_size", 1), C_IN("dtype", "bf16"),
                                                      C_IN("kv_dtype", "fp8_ds") };
static const RadConstraint cMetalPleConv[] = { C_IN("dtype", "bf16"), C_GE("width", 1), C_LE("width", 5),
                                               C_GE("dilation", 1), C_LE("dilation", 4) };
static const RadConstraint cMetalGdpChunk[] = {
    C_EQ("head_k", 128), C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 2), C_LE("householder", 4), C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalRelu2Clamped[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
/* Slice 125: learned scalar / one-row gain multiply, bf16 in and out. */
static const RadConstraint cMetalMulWeight[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n", 1), C_LE("n", 16777216), C_IN("dtype", "bf16"),
};
/* Slice 125: sigmoid correction-bias routing on Metal (the scored router's sigmoid arm). */
static const RadConstraint cRouterSigmoidMetal[] = {
    C_GE("M", 1), C_LE("M", 65535), C_GE("n_expert", 1), C_LE("n_expert", 512),
    C_GE("top_k", 1), C_LE("top_k", 32), C_IN("dtype", "f32"),
};
/* Slice 124: NemoChonk wide-residual read/write and the fused norm+fp8 quantiser. */
static const RadConstraint cMetalWres[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("streams", 1), C_LE("streams", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalWresQ[] = {
    C_GE("M", 1), C_GE("n", 1), C_GE("streams", 1), C_LE("streams", 8), C_EQ("group", 128),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalEmbedBf16[] = {
    C_GE("M", 1), C_GE("n_embd", 1), C_LE("n_embd", 65536), C_GE("n_vocab", 1),
    C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalHcPlain[] = {
    C_GE("n", 1), C_LE("n", 65536), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalKvStoreFp8ds[] = {
    C_GE("M", 1), C_GE("head_dim", 128), C_LE("head_dim", 4096), C_DIV("head_dim", 128),
    C_GE("block_size", 1),
};
static const RadConstraint cMetalGdpUpdate[] = {
    C_EQ("head_k", 128), C_GE("head_v", 32), C_LE("head_v", 128), C_DIV("head_v", 32),
    C_GE("householder", 1), C_LE("householder", 4), C_GE("heads", 1), C_LE("heads", 65535),
    C_IN("mode", "prefill verify"), C_IN("dtype", "bf16"),
};
/* Slice 91: the DS41 window cache store and the constant fill rows. */
static const RadConstraint cMetalKvStoreBf16[] = {
    C_EQ("head_dim", 256), C_EQ("n_head_kv", 1), C_EQ("block_size", 16), C_IN("kv_dtype", "bf16"),
};
static const RadConstraint cMetalFillBf16[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalFillF32[] = {
    C_GE("M", 1), C_GE("n", 1), C_IN("dtype", "f32"),
};
/* Slice 91: the per-step DS41 host ops moved to Metal rows. */
static const RadConstraint cMetalGatherRows[] = {
    C_GE("n", 1), C_LE("n", 65536), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalMhcContract[] = {
    C_GE("n", 1), C_LE("n", 65536), C_GE("hc", 2), C_LE("hc", 8), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalRopeTable[] = {
    C_GE("rot", 2), C_IN("dtype", "f32"),
};
static const RadConstraint cMetalQsaTail[] = {
    C_EQ("n", 1024), C_EQ("ratio", 2), C_GE("ring", 1), C_IN("dtype", "f32"),
};
static const RadConstraint cMetalQsaWork[] = {
    C_EQ("n", 1024), C_EQ("ratio", 2), C_GE("ring", 1), C_IN("dtype", "f32"),
};

/* Host fast row for the Engram affine-plane gather: u4 codes, f16 per-group scale, optional i8
 * codebook, bf16 out -- DeepSeek-V4.1's mapped 103 GiB table.  Reformulates nothing: the same
 * `v * scale * mult` and the same one bf16 rounding libref does, the inner loop specialised and
 * spread over a few CPU threads when the operand is the flat contiguous form. */
static int r4d_host_embed_planes(const RadArgs* a, RadStream) {
    if (!a || a->n_t < 5 || !rad_arg_in(a, 0) || !rad_arg_in(a, 1) || !rad_arg_in(a, 2) ||
        !rad_arg_in(a, 4))
        return RAD_E_INVAL;
    const RadTensor *tok = r4d_opt(a, 0), *cd = r4d_opt(a, 1), *sc = r4d_opt(a, 2),
                    *tb = r4d_opt(a, 3), *x = r4d_opt(a, 4);
    const bool tab = tb && tb->data != nullptr;
    const int64_t E = r4d_geti_or(a, "n_embd", 0), V = r4d_geti_or(a, "n_vocab", 0),
                  G = r4d_geti_or(a, "group", 0);
    const int64_t voff = r4d_geti_or(a, "vocab_offset", 0);
    const float mult = (float)r4d_getf(a, "mult", 1.0);
    if (E <= 0 || V <= 0 || G <= 0 || E % G || voff < 0 || cd->rank != 2 || cd->shape[0] < V ||
        cd->shape[1] != E || sc->rank != 2 || sc->shape[0] < V || sc->shape[1] != E / G)
        return RAD_E_SHAPE;
    const uint32_t cdt = cd->dtype;
    const int bits = (cdt == RAD_U4 || cdt == RAD_I4) ? 4 : (cdt == RAD_U8 || cdt == RAD_I8) ? 8 : 0;
    if (!bits) return RAD_E_DTYPE;
    if (tab && (cdt == RAD_I4 || cdt == RAD_I8 || rad_tensor_numel(tb) < (int64_t)1 << bits))
        return RAD_E_DTYPE;
    const int64_t rb = rad_dtype_bytes(cdt, E), nx = rad_tensor_numel(x), M = nx / E;
    if (rb <= 0 || M <= 0 || nx % E || rad_tensor_numel(tok) < M) return RAD_E_SHAPE;
    /* Out-of-range ids are zero rows, as the generic Metal and HIP kernels do (no pre-scan error). */

    const int64_t ss = rad_host::laststride(sc);
    const bool fast = cdt == RAD_U4 && sc->dtype == RAD_F16 && (!tab || tb->dtype == RAD_I8) &&
                      x->dtype == RAD_BF16 && E % 16 == 0 && E / G <= 64 &&
                      rad_tensor_is_contiguous(cd) && rad_tensor_is_contiguous(x);
    float lut[256];
    const int nl = tab ? 1 << bits : 0;
    for (int c = 0; c < nl; ++c) lut[c] = rad_load_f32(tb->data, tb->dtype, c);

    if (fast) {
        const bool tok_i32 = tok->dtype == RAD_I32 && rad_tensor_is_contiguous(tok);
        const int32_t* tok32 = tok_i32 ? (const int32_t*)tok->data : nullptr;
        const int ng = (int)(E / G);
#if defined(__ARM_NEON) || defined(__aarch64__)
        const bool vneon = E == 256 && G == 32 && ss == 1;
#endif
        auto rows = [&](int64_t lo, int64_t hi) {
            for (int64_t m = lo; m < hi; ++m) {
                const int64_t id = (tok32 ? (int64_t)tok32[m]
                                          : rad_host::ld_int(tok->dtype, tok->data,
                                                             rad_host::offlin(tok, m))) - voff;
                uint16_t* dst = (uint16_t*)x->data + m * E;
                if (id < 0 || id >= V) {
                    for (int64_t i = 0; i < E; ++i) dst[i] = 0;
                    continue;
                }
                const uint8_t* row = (const uint8_t*)cd->data + id * rb;
                const int64_t sb = rad_host::rowoff(sc, id, E / G);
#if defined(__ARM_NEON) || defined(__aarch64__)
                if (vneon) {
                    const uint16_t* scp = (const uint16_t*)sc->data + sb;
                    if (tab) host_embed_row256<true>(row, scp, dst, vld1q_s8((const int8_t*)tb->data), mult);
                    else host_embed_row256<false>(row, scp, dst, vdupq_n_s8(0), mult);
                    continue;
                }
#endif
                if (tab) {
                    for (int64_t g = 0, i0 = 0; g < ng; ++g, i0 += G) {
                        const float sg = rad_f16_to_f32(((const uint16_t*)sc->data)[sb + (int64_t)g * ss]);
                        for (int64_t i = i0; i < i0 + G; ++i) {
                            const int code = (row[i >> 1] >> ((i & 1) * 4)) & 15;
                            dst[i] = rad_f32_to_bf16((lut[code] * sg) * mult);
                        }
                    }
                } else {
                    for (int64_t g = 0, i0 = 0; g < ng; ++g, i0 += G) {
                        const float sg = rad_f16_to_f32(((const uint16_t*)sc->data)[sb + (int64_t)g * ss]);
                        for (int64_t i = i0; i < i0 + G; ++i) {
                            const int code = (row[i >> 1] >> ((i & 1) * 4)) & 15;
                            dst[i] = rad_f32_to_bf16(((float)code * sg) * mult);
                        }
                    }
                }
            }
        };
        const unsigned hw = std::thread::hardware_concurrency();
        int nth = (int)(hw ? hw : 1u);
        if (nth > 8) nth = 8;
        /* decode's few rows each fault their own mapped row pages from storage; one thread
         * a row overlaps those faults (12 sequential faults ~1 ms, 6 threads ~0.3 ms). */
        if (M < 512) nth = (int)(M > 8 ? 8 : M);
        if (nth <= 1) {
            rows(0, M);
        } else {
            std::thread th[8];
            for (int t = 1; t < nth; ++t) {
                const int64_t lo = M * t / nth, hi = M * (t + 1) / nth;
                th[t] = std::thread(rows, lo, hi);
            }
            rows(0, M / nth);
            for (int t = 1; t < nth; ++t) th[t].join();
        }
        return RAD_OK;
    }

    for (int64_t m = 0; m < M; ++m) {
        const int64_t id = rad_host::ld_int(tok->dtype, tok->data, rad_host::offlin(tok, m)) - voff;
        const int64_t xb = rad_host::rowoff(x, m, E), xs = rad_host::laststride(x);
        if (id < 0 || id >= V) {
            for (int64_t i = 0; i < E; ++i) rad_store_f32(x->data, x->dtype, xb + i * xs, 0.0f);
            continue;
        }
        const uint8_t* row = (const uint8_t*)cd->data + id * rb;
        const int64_t sb = rad_host::rowoff(sc, id, E / G);
        for (int64_t i = 0; i < E; ++i) {
            int code;
            if (bits == 8) {
                code = cdt == RAD_I8 ? (int)(int8_t)row[i] : (int)row[i];
            } else {
                const int u = (row[i >> 1] >> ((i & 1) * 4)) & 15;
                code = cdt == RAD_I4 ? (u ^ 8) - 8 : u;
            }
            const float v = tab ? lut[code] : (float)code;
            const float y = (v * rad_load_f32(sc->data, sc->dtype, sb + (i / G) * ss)) * mult;
            rad_store_f32(x->data, x->dtype, xb + i * xs, y);
        }
    }
    return RAD_OK;
}

/* Slice 120: the two MoE decode fusions, Metal only (the gated gate_up and the gather+combpost). */
static const RadConstraint cMetalGgGated[] = {
    C_GE("M", 1), C_LE("M", 6), C_GE("N", 1), C_DIV("N", 2), C_GE("K", 256), C_DIV("K", 256),
    C_GE("n_expert", 1), C_LE("n_expert", 1024), C_GE("top_k", 1), C_IN("a_order", "token"),
    C_IN("type", "iq2_xxs iq3_xxs"), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalGatherCombpost[] = {
    C_GE("M", 1), C_LE("M", 6), C_GE("n", 1), C_LE("n", 16384), C_GE("hc", 2), C_LE("hc", 8),
    C_GE("top_k", 1), C_IN("dtype", "bf16"),
};
static const RadConstraint cHostEmbedPlanes[] = {
    C_EQ("n_embd", 256), C_EQ("group", 32), C_IN("dtype", "bf16"),
};
/* Slice 119: the IQ8R trunk's activation quantiser, a Metal row with a CPU-side launcher
 * (unified memory: the same MTLBuffer is coherent host RAM). NemoChonk-Nano's plugin gates its
 * int8 trunk on rad_op_declared("had_quant_act_i8g"), which asks for a device row even when
 * --debug-accept-reference-kernels would let the op fall back to libref. */
static const RadConstraint cMetalHadQuantAct[] = {
    C_DIV("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cMetalHadQuantActWide[] = {
    C_DIV("n", 256), C_EQ("group", 256), C_IN("dtype", "bf16"),
};

static const RadKernelInfo kKernels[] = {
#define R4D_DS41_ROWS
#include "r4d_ds41_ggml.inc"
#include "r4d_ds41_sparse.inc"
#include "r4d_ds41_walk.inc"
#include "r4d_ds41_elem.inc"
#undef R4D_DS41_ROWS
    ROW_DEV_NOTUNE("ds41_attn_sparse_sink_fold_d512_bf16", "attn_sparse_sink_fold", "attn",
        "attn_sparse_sink with the gptj rope_rows(inverse 1) and fp8_e4m3/ue8m0 block-32 roundtrip epilogue folded into the decode SGMM merge",
        "M <= 6, dim 512, heads a multiple of 8 >= 8, nk <= 768, lf8 cslot a multiple of 16; Metal decode SGMM band (split-K parts then merge), so a non-Metal or non-band build has no row and the arch keeps the two-op chain",
        "as attn_sparse_sink: bf16 q / caches / out (or E4M3 compressed cache), f32 cos_sin, i32 positions or optional o_rope_pos",
        R4D_PRIO_ONLY, cMetalAttnSinkFold, r4d_rad_ds41_attn_sparse_sink, r4d_rad_ds41_attn_sparse_sink_scratch,
        nullptr, nullptr, r4d_shape_attn_sparse_sink),
    /* Slice 138-fix3: the 15-operand pcn+mix fold as its own capability op, declared only by this
     * Metal table so the arch gates it through rad_op_declared; HIP and host keep the 9-operand
     * mhc_post_collapse_rmsnorm form. */
    ROW_DEV_NOTUNE("mhc_post_collapse_rmsnorm_fold_bf16", "mhc_post_collapse_rmsnorm_fold", "norm",
        "mhc_post (x, h, post, comb -> out), mhc_collapse (out, pre -> xc), rmsnorm (xc, w -> y) and the following mhc_mix over out into pre_mix/post_mix/comb_mix, in one launch",
        "M 1..65535, n 1..16384, hc 2..8; rmsnorm_bf16's workgroup a row (r4d_act_threads)",
        "bf16 x, h, out, xc and y, f32 post, comb and pre, f32 or bf16 w, f32 fn/scale/base and pre_mix/post_mix/comb_mix",
        R4D_PRIO_ONLY, cDs41PostCollapseNorm, r4d_rad_mhc_post_collapse_rmsnorm,
        r4d_rad_mhc_mix_scratch, nullptr, nullptr, r4d_shape_mhc_post_collapse_rmsnorm),    ROW_DEV_NOTUNE("moe_scatter_i32", "moe_scatter", "moe",
        "a stable counting sort of the routing slots by expert, with the offsets and the histogram",
        "n_expert <= 512; the Metal path is a serial stable offset pass (decode T)",
        "i32 throughout",
        R4D_PRIO_ONLY, cMetalMoeScatter, r4d_rad_moe_scatter, r4d_rad_moe_scatter_scratch, nullptr,
        nullptr, r4d_shape_moe_scatter),
    ROW_DEV_NOTUNE("moe_scatter_inv_i32", "moe_scatter_inv", "moe",
        "moe_scatter's stable counting sort, also writing every slot's row in the sort",
        "n_expert <= 512; as moe_scatter on Metal",
        "i32 throughout",
        R4D_PRIO_ONLY, cMetalMoeScatter, r4d_rad_moe_scatter_inv, r4d_rad_moe_scatter_scratch,
        nullptr, nullptr, r4d_shape_moe_scatter_inv),
    ROW_DEV_NOTUNE("moe_gather_bf16", "moe_gather", "moe",
        "the weighted scatter back to token order, summing a token's slots in ascending slot order",
        "any M and n; the inverse permutation is built in scratch rather than searched",
        "bf16 in and out",
        R4D_PRIO_ONLY, cMetalMoeGather, r4d_rad_moe_gather, r4d_rad_moe_gather_scratch, nullptr,
        nullptr, r4d_shape_moe_gather),
    ROW_DEV_NOTUNE("moe_gather_inv_bf16", "moe_gather_inv", "moe",
        "moe_gather over the slot table moe_scatter_inv wrote: no prepass and no scan of the sort",
        "any M and n; the given inverse table is read directly",
        "bf16 in and out, f32 or bf16 routing weights",
        R4D_PRIO_ONLY, cMetalMoeGather, r4d_rad_moe_gather_inv, nullptr, nullptr, nullptr,
        r4d_shape_moe_gather_inv),
    ROW_DEV_NOTUNE("moe_gather_combpost_bf16", "moe_gather_combpost", "moe",
        "moe_gather_inv's weighted slot sum and shared fold, then mhc_post, collapse and rmsnorm, "
        "one threadgroup a row: bit-identical to moe_gather + mhc_post_collapse_rmsnorm",
        "M <= 6 rows, n <= 16384, hc 2..8; one threadgroup a row (Metal decode band); not wired: \nthe one-TG-per-row form benches 0.66x against the gather + pcn pair at T=6 (slice 120)",
        "bf16 in and out, f32 post/comb/pre/eps, f32 or bf16 routing weights",
        R4D_PRIO_ONLY, cMetalGatherCombpost, r4d_rad_moe_gather_combpost, nullptr, nullptr, nullptr,
        r4d_shape_moe_gather_combpost),
    ROW_DEV_NOTUNE("moe_gemm_mxfp4a8", "moe_gemm_q", "moe",
        "canonical MXFP4 experts decoded into exact fused f32 products, scales folded per 32 values",
        "K multiple 128, parity tables, token and sorted order, parts and narrower odd experts, a_group 128 or 32",
        "E2M1 and E8M0 weights, E4M3 activations and f32 scales, bf16 output",
        R4D_PRIO_ONLY, cMetalMoeMx, r4d_rad_moe_mxfp4, r4d_rad_moe_mxfp4_scratch, r4d_ds41_moe_layout_mxfp4, nullptr,
        r4d_shape_moe_mxfp4),
    ROW_DEV_NOTUNE("quant_act_fp8", "quant_act_fp8", "quant",
        "per-(row, 128-column) symmetric E4M3 quantisation of a bf16 activation",
        "n a multiple of 4, group 128; a ragged last group is written zero-padded",
        "bf16 in, E4M3 out in plain row-major order with an f32 scale per (row, 128 columns)",
        R4D_PRIO_ONLY, cMetalQuantFp8, r4d_rad_quant_act_fp8, nullptr, nullptr, nullptr,
        r4d_shape_quant_act_fp8),
    ROW_DEV_NOTUNE("quant_act_fp8_g32", "quant_act_fp8", "quant",
        "per-(row, 32-column) symmetric E4M3 quantisation (mxfp8) of a bf16 activation",
        "n a multiple of 32, group 32; supports ue8m0=1 for power-of-two ceil E8M0 scaling",
        "bf16 in, E4M3 out in plain row-major order with an f32 scale per (row, 32 columns)",
        R4D_PRIO_ONLY, cMetalQuantFp8G32, r4d_rad_quant_act_fp8, nullptr, nullptr, nullptr,
        r4d_shape_quant_act_fp8),
    ROW_DEV_NOTUNE("gemm_bf16_nt", "gemm_nt", "gemm",
        "C[M,N] = A[M,K] @ W[N,K]^T, one simdgroup a column: 32 lanes over K, f32 accumulate",
        "any M, N and K; row pitches honoured for A, W and C",
        "bf16 A / W / C, f32 accumulate",
        R4D_PRIO_ONLY, cMetalGemmNt, r4d_rad_gemm_nt_bf16, nullptr, nullptr, nullptr,
        r4d_shape_gemm_nt),
    ROW_DEV_NOTUNE("gemm_i8a8h_metal", "gemm_nt_q", "gemm",
        "int8 rotated-128 trunk GEMM: prefill M>=64 on 64x128x128 i8 tensor ops, small M one thread a column (8-row tiles), int32 sub per 128-group folded to f32",
        "any M; K a multiple of 128; N a multiple of 16 (prefill path also wants N a multiple of 128); group 128; dtype i8a8h",
        "i8 A with f32 scale per (row, 128 K), i8 W row-major with bf16 scale per (row, 128 K), bf16 C; fold ((sub * xs) * ws) in libref order (bit-exact)",
        R4D_PRIO_ONLY, cMetalGemmI8A8H, r4d_rad_gemm_i8a8h_metal, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("gemm_w2a8_nt_metal", "gemm_nt_q", "gemm",
        "2-bit asymmetric draft-head GEMM: one thread a vocabulary column, packed 16-row tiles, exact int32 per 128-group folded (dot - zero*asum) in libref order",
        "K multiple of 128, N multiple of 16; group 128; dtype w2a8",
        "u2 codes + f16 scale + u8 zero in r4d.w2a8.frag/sz.g128 layouts, i8 x in step order, f32 row scale, f32 group sums, bf16 y",
        R4D_PRIO_ONLY, cMetalGemmW2A8, r4d_rad_gemm_w2a8_metal, nullptr,
        r4d_rad_layout_w2a8, r4d_rad_relayout_w2a8, nullptr, r4d_rad_unrelayout_w2a8),
    ROW_DEV_NOTUNE("logits_gemm_i8_metal", "logits_gemm", "vocab",
        "one warp a vocabulary row (MT=1 prefill / MT=8 verify), int8 codes with a bf16/f16/f32 scale per (row, 128 K) or plain bf16 head",
        "any M; n_embd a multiple of 128; int8 head unrotated joined codes+scale (group 128) or bf16 head",
        "bf16 x, f32 logits; per-128 group dot folded with the weight scale, warp sum at the end",
        R4D_PRIO_ONLY, cMetalLogitsGemm, r4d_rad_logits_i8_metal, nullptr,
        metal_layout_i8_logits, metal_relayout_i8_logits, nullptr, metal_unrelayout_i8_logits),
    ROW_DEV_NOTUNE("gemm_bf16_nt_bias", "gemm_nt_bias", "gemm",
        "C = res + act(bf16(A @ W^T + bias)): four columns a warp over 8-row tiles",
        "any M, N, K; bf16 A / W / bias / C / res; res may be the output itself",
        "bf16 operands, f32 accumulate, one bf16 rounding after bias, act and residual each",
        R4D_PRIO_ONLY, cMetalGemmBias, r4d_rad_gemm_nt_bias, nullptr, nullptr, nullptr,
        r4d_shape_gemm_nt_bias),
    ROW_DEV_NOTUNE("embed_attn_h64_bf16", "embed_attn", "attn",
        "whole noncausal segments, QK and probabilities rounded to bf16, head_dim 64",
        "head_dim 64, any M and head count, gqa dividing it; eight queries a threadgroup share staged K/V in one segment",
        "bf16 q / k / v / out, i32 cu_seqlens, f32 accumulate",
        R4D_PRIO_ONLY, cMetalEmbedAttn, r4d_rad_embed_attn, nullptr, nullptr, nullptr,
        nullptr),
    ROW_DEV_NOTUNE("act_mul_bf16", "act_mul", "elem",
        "y = bf16(bf16(silu(a)) * b), row pitches honoured",
        "any M and n; silu only; a and b may be column slices of one fused row",
        "bf16 in and out, f32 arithmetic",
        R4D_PRIO_ONLY, cMetalActMul, r4d_rad_act_mul, nullptr, nullptr, nullptr,
        r4d_shape_binary),
    ROW_DEV_NOTUNE("add_bf16", "add", "elem",
        "y = a + b, the one-row broadcast form, with `div` dividing the rounded sum",
        "any M and n; bf16 only",
        "bf16 in and out, f32 arithmetic",
        R4D_PRIO_ONLY, cMetalAdd, r4d_rad_add, nullptr, nullptr, nullptr,
        r4d_shape_binary),
    ROW_DEV_NOTUNE("gemm_nt_ggml2_qk256_bf16", "gemm_nt_ggml2", "gemm",
        "two gemm_nt_ggml of one M, K and type in one launch, each slice its own N, over the 256-value block types",
        "M 2..6, K a multiple of 256; N0, N1 row counts; bf16 out",
        "bf16 a and y0/y1; q5_K, q6_K, iq2_xxs, iq1_s or iq3_xxs blocks, or the f32 logical form",
        R4D_PRIO_ONLY, cMetalGgml2Qk256, r4d_rad_gemm_nt_ggml2, nullptr,
        r4d_ds41_ggml_layout, r4d_ds41_ggml_relayout, r4d_shape_gemm_nt_ggml2,
        r4d_ds41_ggml_unrelayout),
    ROW_DEV_NOTUNE("gemm_nt_ggml2_qk32_bf16", "gemm_nt_ggml2", "gemm",
        "gemm_nt_ggml2 over the 32-value block types", "M 2..6, K a multiple of 32; N0, N1 row counts; bf16 out",
        "bf16 a and y0/y1; q8_0 or iq4_nl blocks, or the f32 logical form",
        R4D_PRIO_ONLY, cMetalGgml2Qk32, r4d_rad_gemm_nt_ggml2, nullptr,
        r4d_ds41_ggml_layout, r4d_ds41_ggml_relayout, r4d_shape_gemm_nt_ggml2,
        r4d_ds41_ggml_unrelayout),
    ROW_DEV_NOTUNE("gemm_nt_ggml8_qk256_bf16", "gemm_nt_ggml8", "gemm",
        "eight gemm_nt_ggml of one M, N, K and type in one launch, each slice its own a, w and y, over the 256-value block types",
        "M 2..6, K a multiple of 256; N rows a slice, 8 slices; bf16 out",
        "bf16 a0..a7 and y0..y7; q5_K, q6_K, iq2_xxs, iq1_s or iq3_xxs blocks, or the f32 logical form",
        R4D_PRIO_ONLY, cMetalGgml8Qk256, r4d_rad_gemm_nt_ggml8, nullptr,
        r4d_ds41_ggml_layout, r4d_ds41_ggml_relayout, r4d_shape_gemm_nt_ggml8,
        r4d_ds41_ggml_unrelayout),
    ROW_DEV_NOTUNE("gemm_nt_ggml8_qk32_bf16", "gemm_nt_ggml8", "gemm",
        "gemm_nt_ggml8 over the 32-value block types",
        "M 2..6, K a multiple of 32; N rows a slice, 8 slices; bf16 out",
        "bf16 a0..a7 and y0..y7; q8_0 or iq4_nl blocks, or the f32 logical form",
        R4D_PRIO_ONLY, cMetalGgml8Qk32, r4d_rad_gemm_nt_ggml8, nullptr,
        r4d_ds41_ggml_layout, r4d_ds41_ggml_relayout, r4d_shape_gemm_nt_ggml8,
        r4d_ds41_ggml_unrelayout),
    ROW_DEV_NOTUNE("gemm_nt_ggml_rope_qk256_bf16", "gemm_nt_ggml_rope", "gemm",
        "a GGUF linear (gg_col_m<M> arithmetic) with the q_rope gptj epilogue on the bf16 column it writes",
        "M 2..6, K a multiple of 256, N multiple of head_dim; off even, rot even; bf16 out",
        "bf16 a and y; f32 cos_sin [rows, rot] and i32 positions; q5_K or q6_K blocks, or the f32 logical form",
        R4D_PRIO_ONLY, cMetalGgmlRopeQk256, r4d_rad_gemm_nt_ggml_rope, nullptr,
        r4d_ds41_ggml_layout, r4d_ds41_ggml_relayout, r4d_shape_gemm_nt_ggml_rope,
        r4d_ds41_ggml_unrelayout),
    ROW_DEV_NOTUNE("gemm_nt_ggml_rope_qk32_bf16", "gemm_nt_ggml_rope", "gemm",
        "gemm_nt_ggml_rope over the 32-value block types",
        "M 2..6, K a multiple of 32, N multiple of head_dim; off even, rot even; bf16 out",
        "bf16 a and y; f32 cos_sin [rows, rot] and i32 positions; q8_0 blocks, or the f32 logical form",
        R4D_PRIO_ONLY, cMetalGgmlRopeQk32, r4d_rad_gemm_nt_ggml_rope, nullptr,
        r4d_ds41_ggml_layout, r4d_ds41_ggml_relayout, r4d_shape_gemm_nt_ggml_rope,
        r4d_ds41_ggml_unrelayout),
    ROW_DEV_NOTUNE("gemm_nt_ggml_gated_qk256_bf16", "gemm_nt_ggml_gated", "gemm",
        "a gate_up GGUF linear (gg_warr_row arithmetic for both rows) with the clamped SwiGLU epilogue",
        "M 2..6, K a multiple of 256, N even (gate in rows 0..N/2, up in N/2..N); bf16 out",
        "bf16 a and y [M, N/2]; q5_K or q6_K blocks, or the f32 logical form; limit > 0",
        R4D_PRIO_ONLY, cMetalGgmlGatedQk256, r4d_rad_gemm_nt_ggml_gated, nullptr,
        r4d_ds41_ggml_layout, r4d_ds41_ggml_relayout, r4d_shape_gemm_nt_ggml_gated,
        r4d_ds41_ggml_unrelayout),
    ROW_DEV_NOTUNE("gemm_nt_ggml_gated_qk32_bf16", "gemm_nt_ggml_gated", "gemm",
        "gemm_nt_ggml_gated over the 32-value block types",
        "M 2..6, K a multiple of 32, N even; bf16 out",
        "bf16 a and y [M, N/2]; q8_0 blocks, or the f32 logical form; limit > 0",
        R4D_PRIO_ONLY, cMetalGgmlGatedQk32, r4d_rad_gemm_nt_ggml_gated, nullptr,
        r4d_ds41_ggml_layout, r4d_ds41_ggml_relayout, r4d_shape_gemm_nt_ggml_gated,
        r4d_ds41_ggml_unrelayout),
    ROW_DEV_NOTUNE("rmsnorm_rope_roundtrip_store_bf16", "rmsnorm_rope_roundtrip_store", "norm",
        "rmsnorm_rope_roundtrip then kv_store of the row it wrote, in one launch",
        "any M; n_head 1 (head_dim == n), n a multiple of 32 <= 16384, rot and off even with off + rot <= head_dim, block 32, gptj, fp8_e4m3/ue8m0; the cache's block_size is its shape[2]",
        "bf16 x, y and cache, f32 or bf16 w, f32 cos_sin, i32 positions and slot_mapping",
        R4D_PRIO_ONLY, cMetalNormRopeStore, r4d_rad_rmsnorm_rope_roundtrip_store, nullptr,
        nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("gemm_nt_f32_bf16", "gemm_nt_f32", "gemm",
        "BF16 activations times F32 or BF16 weights, F32 accumulation and output",
        "any M, N and K; row pitches honoured",
        "bf16 A, f32 or bf16 W, f32 Y",
        R4D_PRIO_ONLY, cMetalGemmNtF32, r4d_rad_gemm_nt_f32_bf16, nullptr, nullptr, nullptr,
        r4d_shape_gemm_nt_f32),
    ROW_DEV_NOTUNE("rmsnorm_bf16", "rmsnorm", "norm",
        "root-mean-square norm with a gain, one threadgroup a row, two passes over it",
        "any M and n; gain f32, bf16 or absent; wadd and mult",
        "bf16 x / y, f32 or bf16 gain, fp32 reduction",
        R4D_PRIO_ONLY, cMetalRmsnorm, r4d_rad_rmsnorm_bf16, nullptr, nullptr, nullptr,
        r4d_shape_rmsnorm),
    ROW_DEV_NOTUNE("swiglu_clamped_bf16", "swiglu_clamped", "elem",
        "asymmetrically clipped SwiGLU, one threadgroup a row",
        "positive finite limit; pitched rows",
        "bf16 in and out, fp32 arithmetic",
        R4D_PRIO_ONLY, cMetalSwiglu, r4d_rad_swiglu_clamped, nullptr, nullptr, nullptr,
        r4d_shape_silu_mul),
    ROW_DEV_NOTUNE("rowtopk_f32", "row_topk", "select",
        "exact per-row top-R of an f32 or bf16 matrix, descending, ties to the lower column",
        "M <= 65535, N <= 2^31-1, R <= 32; one threadgroup a row, selection replayed in scalar order",
        "f32 or bf16 in, f32 values + i32 columns out, optional f32 pairs",
        R4D_PRIO_ONLY, cMetalRowTopkF32, r4d_rad_rowtopk_f32, nullptr, nullptr, nullptr,
        r4d_shape_row_topk),
    ROW_DEV_NOTUNE("mhc_post_bf16", "mhc_post", "norm",
        "manifold residual source-to-destination update, the comb mix then the post-scaled branch",
        "M <= 65535, n <= 16384, hc 2..8; one thread an output, pitched rows honoured",
        "bf16 x/h/out, f32 post/comb, f32 accumulation, bf16 round-to-nearest-even",
        R4D_PRIO_ONLY, cMetalMhcPlain, r4d_rad_mhc_post_bf16, nullptr, nullptr, nullptr,
        r4d_shape_mhc_post),
    ROW_DEV_NOTUNE("cast_bf16_bf16", "cast", "elem",
        "y = x, bf16 to bf16: the same-dtype staging copy, a strided row copy",
        "any M and n; row pitches read off the operands",
        "bf16 in and out, the reference's ldt/stt round trip",
        R4D_PRIO_ONLY, cMetalCastBf16, r4d_rad_cast_bf16, nullptr, nullptr, nullptr,
        r4d_shape_cast),
    ROW_DEV_NOTUNE("sample_argmax_f32", "sample_argmax", "sample",
        "greedy argmax over a logits row, lowest id wins ties, NaN skipped",
        "M <= 65535, any vocabulary; one threadgroup a row",
        "f32 logits, RadSampleParams, i32 tokens out",
        R4D_PRIO_ONLY, cMetalSampleArgmax, r4d_rad_sample_argmax_f32, nullptr, nullptr, nullptr,
        r4d_shape_sample_argmax),
    ROW_DEV_NOTUNE("kv_store_bf16", "kv_store", "attn",
        "scatter k and v into a paged bf16 cache, the values copied bit for bit",
        "head_dim 256, one kv head, block 16; a negative slot stores nothing",
        "bf16 k / v / cache, i32 slot mapping",
        R4D_PRIO_ONLY, cMetalKvStoreBf16, r4d_rad_kv_store_bf16, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("fill_bf16", "fill", "elem",
        "constant fill of bf16 rows, the reference's f32->bf16 rounding",
        "any rows and n; row pitches honoured",
        "bf16 out, f32 value",
        R4D_PRIO_ONLY, cMetalFillBf16, r4d_rad_fill_bf16, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("fill_f32", "fill", "elem",
        "constant fill of f32 rows",
        "any rows and n; row pitches honoured",
        "f32 out, f32 value",
        R4D_PRIO_ONLY, cMetalFillF32, r4d_rad_fill_f32, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("gather_rows_bf16", "gather_rows", "elem",
        "pool[idx[m]] -> y[m], negative idx zeroes the row",
        "any rows and n; row pitches honoured",
        "bf16 in and out, i32 idx",
        R4D_PRIO_ONLY, cMetalGatherRows, r4d_rad_gather_rows, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("mhc_contract_bf16", "mhc_contract", "norm",
        "mean over the hc manifold streams, rounded once to bf16",
        "n <= 65536, hc 2..8; row pitches honoured",
        "bf16 h and x",
        R4D_PRIO_ONLY, cMetalMhcContract, r4d_rad_mhc_contract_bf16, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("rope_table_f32", "rope_table", "attn",
        "cos/sin rows for the positions a step names, the reference's double trig and YaRN blend",
        "rot >= 2 even, f32 table; positions read on the host at launch (rows are idempotent)",
        "f32 cos/sin out",
        R4D_PRIO_ONLY, cMetalRopeTable, r4d_rad_rope_table, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("qsa_tail_store_f32", "qsa_tail_store", "attn",
        "state[sidx[s]][0][pos[t] % ring] = k[t] for the last ring rows of each sequence",
        "n 1024, ratio 2, f32 entries; ring >= ratio",
        "f32 k and state, i32 pos/cu/sidx",
        R4D_PRIO_ONLY, cMetalQsaTail, r4d_rad_qsa_tail_store, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("qsa_work_f32", "qsa_work", "attn",
        "the completing blocks' page/bpos/nc and staged raw keys",
        "n 1024, ratio 2, f32 entries; ring >= ratio; no M-RoPE components",
        "f32 k/tail/stage, i32 pos/cu/sidx/bt/page/bpos/nc",
        R4D_PRIO_ONLY, cMetalQsaWork, r4d_rad_qsa_work, nullptr, nullptr, nullptr, nullptr),
    { "host_embed_planes_ds41", "embed_lookup_planes", "vocab",
      "affine-plane gather from the mapped table, specialised for bf16 output",
      "n_embd 256, group 32, bf16 out; every other form uses libref",
      "u4 codes, f16 scales, i8 codebook (other dtypes: generic fallback)",
      RAD_DOMAIN_HOST, 60, ROW(cHostEmbedPlanes), NOTUNE,
      nullptr, nullptr, r4d_host_embed_planes, nullptr, nullptr, nullptr, nullptr },
    ROW_DEV_NOTUNE("had_quant_act_i8g", "had_quant_act_i8g", "quant",
        "a 128-wide Hadamard along K, then per-(row, 128-column) symmetric int8 quantisation; one simdgroup a group on Metal (slice 125)",
        "n a multiple of 128 and group 128",
        "bf16 in, int8 out row-major with an f32 scale of amax/127 per (row, 128 columns); factor of 128 left to the weight's scale (dtype i8a8h)",
        R4D_PRIO_ONLY, cMetalHadQuantAct, r4d_rad_had_quant_act_i8g_metal),
    ROW_DEV_NOTUNE("had_quant_act_iq8r", "had_quant_act_i8g", "quant",
        "had_quant_act_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its own, one int8 scale for the pair; one simdgroup a group on Metal (slice 125)",
        "n a multiple of 256 and group 256",
        "bf16 in, int8 out row-major with an f32 scale of amax/127 per (row, 256 columns); factor of 128 left to the weight's scale",
        R4D_PRIO_ONLY, cMetalHadQuantActWide, r4d_rad_had_quant_act_i8g_metal),
    /* Slice 123: Mistral/NemoChonk prefill rows (mqa_attn_sparse h256, ple_conv, gdp_chunk, relu2_clamped). */
    ROW_DEV_NOTUNE("mqa_attn_sparse_h256_bf16_metal", "mqa_attn_sparse", "attn",
        "sparse MQA over per-row token slots, distinct K and V, no positions: one warp a (row, head), 8 dims a lane",
        "head_dim=256, one K/V head [K | V], heads 1..64, block_size>=1, M<=65535; bf16 cache",
        "bf16 q, cache & out, i32 slots & length; f32 online softmax, p rounded to bf16 before PV",
        R4D_PRIO_ONLY, cMetalMqaSparseBf16, r4d_rad_mqa_attn_sparse_h256_metal, nullptr, nullptr, nullptr,
        r4d_shape_mqa_attn_sparse),
    ROW_DEV_NOTUNE("mqa_attn_sparse_h256_fp8ds_metal", "mqa_attn_sparse", "attn",
        "the same over kv_store_fp8ds's 528-byte rows (K/V e4m3 + 4 f32 scales), dequantised exactly per 8-dim lane chunk",
        "head_dim=256, kv_dtype=fp8_ds, heads 1..64, block_size>=1, M<=65535; u8 cache",
        "bf16 q & out, u8 cache, i32 slots & length; f32 online softmax, p rounded to bf16 before PV",
        R4D_PRIO_ONLY, cMetalMqaSparseFp8ds, r4d_rad_mqa_attn_sparse_h256_metal, nullptr, nullptr, nullptr,
        r4d_shape_mqa_attn_sparse),
    ROW_DEV_NOTUNE("ple_conv_bf16_metal", "ple_conv", "norm",
        "PLE's dilated depthwise conv, silu and optional residual add; one thread a (seq, channel)",
        "width 1..5 and dilation 1..4 ((width-1)*dilation <= 16), varlen cu; bf16 state",
        "bf16 x/w/y/resid and conv state, i32 cu, slot index, has_init and num_accepted",
        R4D_PRIO_ONLY, cMetalPleConv, r4d_rad_ple_conv_bf16_metal, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("gdp_chunk_k128_bf16_metal", "gdp_chunk", "gdn",
        "gated DeltaProduct prefill: the sequential gated recurrence over a varlen sequence, one threadgroup a (seq, head), 8 lanes a head_v row with 16 state columns in registers",
        "head_k 128, head_v a multiple of 32 up to 128, householder 2..4, any M and heads, varlen",
        "bf16 q/k/v/a/b and out, f32 A_log/dt_bias, f32 state (3-step recurrence, f32 math)",
        R4D_PRIO_ONLY, cMetalGdpChunk, r4d_rad_gdp_chunk_bf16_metal, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("relu2_clamped_bf16_metal", "relu2_clamped", "elem",
        "Mistral's clamped_relu2: max(limit tanh(x / limit), 0)^2, `round` rounding the clamp to bf16 before the square",
        "any M and n; each operand at its own row pitch",
        "bf16 in and out, f32 arithmetic",
        R4D_PRIO_ONLY, cMetalRelu2Clamped, r4d_rad_relu2_clamped_bf16_metal, nullptr, nullptr, nullptr,
        r4d_shape_unary),
    ROW_DEV_NOTUNE("mul_weight_bf16_metal", "mul_weight", "elem",
        "activation times a learned scalar or one-row gain; one thread an element, fp32 multiply and one bf16 round",
        "M <= 65535, n <= 2^24; weight one element or n elements (bf16 or f32, contiguous)",
        "bf16 x and y, bf16 or f32 weight; offsets carried in the args",
        R4D_PRIO_ONLY, cMetalMulWeight, r4d_rad_mul_weight_bf16, nullptr, nullptr, nullptr,
        r4d_shape_mul_weight),
    ROW_DEV_NOTUNE("router_sigmoid_topk_f32", "router_sigmoid_topk", "moe",
        "sigmoid correction-bias routing: scores from the logits, bias selects, raw sigmoid scores weight; logit_bias 1 selects on the raw logit; one threadgroup a row",
        "M <= 65535, n_expert <= 512, top_k <= 32; f32 logits, bias and weights; i32 ids",
        "f32 logits, bias and weights; i32 ids",
        R4D_PRIO_ONLY, cRouterSigmoidMetal, r4d_rad_router_sigmoid_topk, nullptr, nullptr, nullptr,
        r4d_shape_router_sigmoid_topk),
    /* Slice 124: the NemoChonk host rows on Metal (wres_read, wres_write, rmsnorm_quant_fp8). */
    ROW_DEV_NOTUNE("wres_read_bf16_metal", "wres_read", "norm",
        "NemoChonk's wide-residual read port: y = sum_k round(sigmoid(r_k)) s_k over the packed streams",
        "any M and n, streams 1..8; f32 or bf16 logits",
        "bf16 streams and output, f32 arithmetic, one bf16 rounding at the store",
        R4D_PRIO_ONLY, cMetalWres, r4d_rad_wres_read_bf16_metal, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("wres_write_bf16_metal", "wres_write", "norm",
        "NemoChonk's wide-residual write port, in place: s_k = round(round(s_k gamma_k) + U beta_k), U = u or round(u + u2)",
        "any M and n, streams 1..8, optional u2; f32 or bf16 logits",
        "bf16 operands and streams, f32 arithmetic, bf16 roundings as the host row",
        R4D_PRIO_ONLY, cMetalWres, r4d_rad_wres_write_bf16_metal, nullptr, nullptr, nullptr, nullptr),
    ROW_DEV_NOTUNE("rmsnorm_quant_fp8_bf16_metal", "rmsnorm_quant_fp8", "quant",
        "RMS norm and the fp8 activation quantiser in one pass over the row, plus the bf16 norm output the unfused pair wrote",
        "n a multiple of 4, group 128; gain f32 or bf16; optional residual and optional bf16 out",
        "bf16 in, E4M3 out with an f32 scale per (row, 128 columns); codes over the bf16-rounded norm output",
        R4D_PRIO_ONLY, cMetalQuantFp8, r4d_rad_rmsnorm_quant_fp8_metal, nullptr, nullptr, nullptr, nullptr),
    /* Slice 124: gdp_update on Metal (fused conv + [a|b] anchor verify path, V=64). */
    ROW_DEV_NOTUNE("gdp_update_k128_bf16_metal", "gdp_update", "gdn",
        "gated DeltaProduct verify: fused causal conv+SiLU and [a|b] projection, anchor replay from factor records, Householder update and factor writes; one threadgroup a (seq, head)",
        "head_k 128, head_v 64, householder 1..4, heads>=1, bf16, varlen verify rows; state_form anchor",
        "bf16 q/k/v/out and conv/ab weights, f32 A_log/dt_bias/state, f32 math",
        R4D_PRIO_ONLY, cMetalGdpUpdate, r4d_rad_gdp_update_bf16_metal, nullptr, nullptr, nullptr, nullptr),
    /* Slice 126: the wres_read+rmsnorm_quant_fp8 fusion and the last host rows on Metal. */
    ROW_DEV_NOTUNE("wres_read_quant_fp8_bf16_metal", "wres_read_rmsnorm_quant_fp8", "quant",
        "wide-residual read port and RMSNorm + E4M3 quantiser in one pass over the streams; byte-identical to wres_read then rmsnorm_quant_fp8",
        "n a multiple of 128, group 128, streams 1..8; optional bf16 norm out",
        "bf16 streams, f32 or bf16 logit and gain, E4M3 out + f32 scale per (row, 128 columns)",
        R4D_PRIO_ONLY, cMetalWresQ, r4d_rad_wres_read_quant_fp8_metal, nullptr, nullptr, nullptr,
        r4d_shape_wres_read_rmsnorm_quant_fp8),
    ROW_DEV_NOTUNE("embed_lookup_bf16_metal", "embed_lookup", "vocab",
        "plain bf16 table gather with optional mult; one thread an element",
        "M >= 1, n_embd <= 65536, n_vocab >= 1, contiguous i32/i64 token ids",
        "bf16 wte and x, i32/i64 token ids, f32 mult; out-of-range ids zeroed",
        R4D_PRIO_ONLY, cMetalEmbedBf16, r4d_rad_embed_lookup_bf16_metal, nullptr, nullptr, nullptr,
        r4d_shape_embed_lookup),
    ROW_DEV_NOTUNE("hc_enter_bf16_metal", "hc_enter", "norm",
        "hc identical copies of x into the wide residual stream; one thread an element",
        "any M and n, hc 2..8; pitched rows honoured",
        "bf16 x and h",
        R4D_PRIO_ONLY, cMetalHcPlain, r4d_rad_hc_enter_bf16_metal, nullptr, nullptr, nullptr,
        r4d_shape_hc_enter),
    ROW_DEV_NOTUNE("kv_store_fp8ds_metal", "kv_store_fp8ds", "attn",
        "one K/V head into the FP8 row at a power-of-two scale per 128-wide group: a threadgroup a token, a wave a group",
        "head_dim a multiple of 128 up to 4096; cache [pages, 1, block_size, >= 2 head_dim + 8 head_dim / 128]; a negative or out-of-range slot stores nothing",
        "bf16/f16/f32 k & v, i32/i64 slot mapping, u8 cache; libref's bytes",
        R4D_PRIO_ONLY, cMetalKvStoreFp8ds, r4d_rad_kv_store_fp8ds_metal, nullptr, nullptr, nullptr,
        nullptr),
};

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libr4d",
    "0.5.0",
    "the RDNA4 kernel library's Metal DS41 rows: ggml GEMMs, attention, sparse walk, elem, MoE and quant",
    "metal",
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" void r4d_ds41_metal_warm_ggml(void);
extern "C" void r4d_ds41_metal_warm_attn(void);
extern "C" void r4d_ds41_metal_warm_dense(void);
extern "C" void r4d_ds41_metal_warm_moe(void);

/* The four MSL libraries are compiled from source on first use. Do it here, at plugin open, so the
 * first prefill is not the one paying it (slice 87: 0.6 s of library setup was charged to the
 * first request's embed_lookup_ggml and token_map). */
extern "C" int rad_plugin_open(void) {
    r4d_ds41_metal_warm_ggml();
    r4d_ds41_metal_warm_attn();
    r4d_ds41_metal_warm_dense();
    r4d_ds41_metal_warm_moe();
    return RAD_OK;
}

extern "C" int rad_kernel_count(void) { return NELEM(kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < rad_kernel_count() ? &kKernels[i] : nullptr;
}

static const RadKernelSchemaSubset& plugin_schemas(void) {
    static const RadKernelSchemaSubset sub = rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return sub;
}
extern "C" int rad_kernel_schema_count(void) { return plugin_schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const RadKernelSchemaSubset& sub = plugin_schemas();
    return i >= 0 && i < sub.count ? sub.items[i] : nullptr;
}

/* Which Metal rows touch nothing but their operands and scratch (rad_abi.h): the live concurrent
 * schedule (slice 163) leaves independent ops in flight between memoryBarriers. Per-stream
 * scratch of the launchers (moe slot list, dense i8) is noted with rad_metal_op_range; rows
 * whose per-stream state lives beside the operands (split counters, mix counters) stay ordered
 * opaque. gemm_nt_ggml stays concurrent: its cross-op g8 batch (g_g8s) re-announces the
 * pending slices' ranges at the flushing dispatch (r4d_ds41_ggml_metal.mm). */
extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k || !k->name) return 0;
    static const char* const kStateful[] = {
        "mhc_mix", "mhc_post_collapse", "ds41_attn_sparse_sink", "attn_sparse_sink",
    };
    for (const char* p : kStateful)
        if (std::strncmp(k->name, p, std::strlen(p)) == 0) return 0;
    return 1;
}

/* Slice 120: the int8 lm_head layout the Metal logits row reads is the canonical joined-planes
 * form ("rad.planes": header + codes i8 + scale bf16 planes): the same bytes ref_logit_rerank
 * reads, so the weight is stored once for both. A plain bf16 head stays as it is (UNSUPPORTED). */
static int metal_layout_i8_logits(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                  const int* sel, const RadTensor* pl, int n, RadLayout* out) {
    (void)p; (void)n_p;
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != 1) return RAD_E_UNSUPPORTED;
    if (!enc) return RAD_E_DTYPE;
    if (rad_enc_is(enc, "plain")) {
        const RadEncPlane* pc = rad_enc_plane(enc, "codes");
        return (pc && pc->dtype == RAD_BF16 && n == 1) ? RAD_E_UNSUPPORTED : RAD_E_DTYPE;
    }
    if (!rad_host_planes::enc_scaled_rows(enc, sel, n)) return RAD_E_DTYPE;
    if (enc->plane[sel[0]].dtype != RAD_I8 || enc->plane[sel[1]].dtype != RAD_BF16) return RAD_E_DTYPE;
    return rad_planes_layout(enc, sel, pl, n, out);
}
static int metal_relayout_i8_logits(const RadParam*, int, int operand, const RadEncoding* enc,
                                    const int* sel, const RadTensor* pl, int n, void* dst,
                                    int64_t dst_bytes) {
    if (operand != 1) return RAD_E_UNSUPPORTED;
    return rad_planes_relayout(enc, sel, pl, n, dst, dst_bytes);
}
static int metal_unrelayout_i8_logits(const RadParam*, int, int operand, const RadEncoding* enc,
                                      const int* sel, const void* src, int64_t src_bytes,
                                      const RadTensor* pl, int n) {
    if (operand != 1) return RAD_E_UNSUPPORTED;
    return rad_planes_unrelayout(enc, sel, src, src_bytes, pl, n);
}
