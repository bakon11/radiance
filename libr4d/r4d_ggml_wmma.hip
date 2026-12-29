// r4d_ggml_wmma.hip -- gemm_nt_ggml / logits_gemm_ggml at decode heights (M <= 48) over IQ2_XXS and
// Q8_0 blocks with the bf16 WMMA, gfx1201. The weight is llama.cpp's blocks row after row, as
// r4d_ds41_ggml_layout stores it; x is bf16, y bf16 (gemm) or f32 (logits).
//
// Shared by both types: one block is one 16-column tile (16 weight rows n) and 8 waves that split K
// (wave, wave + 8, ... over a type's unit of work). The weight is the WMMA B operand: lane
// (n = lane % 16, half h = lane / 16) holds 8 k of column n, and in the D fragment the 8 values of a
// lane share that column, so one block scale a lane folds into the f32 accumulator with an FMA after
// the WMMAs of the scale's 32 k. The weight values are exact in bf16 (IQ2_XXS: +-grid 8, 25, 43;
// Q8_0: int8), so each product is exact and only the f32 sums round, in an order that depends on K
// alone: a row's bits are the same at every M, as the decode kernel's are.
//
// IQ2_XXS: a 66-byte block a 256 k. Half h loads units 4h..4h+3 (32 bytes), permlanex16 hands over
// the other four. A group's 8 bf16 are the grid row (LDS table, 256 x 8 bf16) XOR its sign mask (LDS,
// 128 masks with the parity bit), db = d (0.5 + scale) 0.25 as llama.cpp, exact in f32.
// Q8_0: a 34-byte block a 32 k; a wave owns quads of 4 blocks (136 bytes of a row), half h loads
// blocks 2h, 2h+1 (68 bytes) and hands the other half its k-half words. An int8 becomes bf16 by a
// magic-number float (2^23 + v + 128, minus 2^23 + 128), exact.
#include "r4d.h"
#include "r4d_chain.h"
#include "r4d_emit.h"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdlib>

namespace {
typedef float v4f __attribute__((ext_vector_type(4)));
#if defined(RAD_HIP_STRICT_BUILTINS)   // r4d_dt16.h: the builtin names its bf16 operands short
typedef short v8s __attribute__((ext_vector_type(8)));
#define R4D_WMMA_A(x) __builtin_bit_cast(v8s, x)   // the same 16 bytes, read as an A fragment
#else
#define R4D_WMMA_A(x) (x)
#endif
typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned u4 __attribute__((ext_vector_type(4)));
typedef unsigned u2 __attribute__((ext_vector_type(2)));
typedef unsigned u4a4 __attribute__((ext_vector_type(4), aligned(4)));
typedef u2 __attribute__((aligned(2))) u2a2;
typedef __attribute__((address_space(1))) const u2a2* gu2a2;
typedef uint16_t __attribute__((aligned(2))) u16a2;
constexpr int KW = 8;

constexpr uint64_t kGwIq2xxsGrid[256] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x08080808082b0808ull,
    0x08080808082b082bull, 0x08080808082b2b08ull, 0x08080808082b2b2bull, 0x0808080819080819ull,
    0x0808080819081908ull, 0x0808080819190808ull, 0x0808080819192b08ull, 0x08080808192b0819ull,
    0x08080808192b1908ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b082b2bull,
    0x080808082b2b082bull, 0x0808081908080819ull, 0x0808081908081908ull, 0x0808081908190808ull,
    0x0808081908191919ull, 0x0808081919080808ull, 0x080808192b081908ull, 0x080808192b192b08ull,
    0x0808082b08080808ull, 0x0808082b0808082bull, 0x0808082b082b082bull, 0x0808082b2b08082bull,
    0x0808190808080819ull, 0x0808190808081908ull, 0x0808190808190808ull, 0x08081908082b0819ull,
    0x08081908082b1908ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819082b08ull,
    0x08081908192b0808ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b190808ull,
    0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull, 0x0808191908082b08ull,
    0x08081919082b0808ull, 0x080819191908192bull, 0x08081919192b2b19ull, 0x080819192b080808ull,
    0x080819192b190819ull, 0x0808192b08082b19ull, 0x0808192b08190808ull, 0x0808192b19080808ull,
    0x0808192b2b081908ull, 0x0808192b2b2b1908ull, 0x08082b0808080808ull, 0x08082b0808081919ull,
    0x08082b0808082b08ull, 0x08082b0808191908ull, 0x08082b08082b2b08ull, 0x08082b0819080819ull,
    0x08082b0819081908ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b082b082b08ull,
    0x08082b1908081908ull, 0x08082b1919080808ull, 0x08082b2b0808082bull, 0x08082b2b08191908ull,
    0x0819080808080819ull, 0x0819080808081908ull, 0x0819080808190808ull, 0x08190808082b0819ull,
    0x0819080819080808ull, 0x08190808192b0808ull, 0x081908082b081908ull, 0x081908082b190808ull,
    0x081908082b191919ull, 0x0819081908080808ull, 0x0819081908082b08ull, 0x08190819082b0808ull,
    0x0819081919190808ull, 0x0819081919192b2bull, 0x081908192b080808ull, 0x0819082b082b1908ull,
    0x0819082b19081919ull, 0x0819190808080808ull, 0x0819190808082b08ull, 0x08191908082b0808ull,
    0x08191908082b1919ull, 0x0819190819082b19ull, 0x081919082b080808ull, 0x0819191908192b08ull,
    0x08191919192b082bull, 0x0819192b08080808ull, 0x0819192b0819192bull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b0808190808ull, 0x08192b0819080808ull, 0x08192b082b080819ull,
    0x08192b1908080808ull, 0x08192b1908081919ull, 0x08192b192b2b0808ull, 0x08192b2b19190819ull,
    0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808082b2bull, 0x082b080819081908ull,
    0x082b0808192b0819ull, 0x082b08082b080808ull, 0x082b08082b08082bull, 0x082b0819082b2b19ull,
    0x082b081919082b08ull, 0x082b082b08080808ull, 0x082b082b0808082bull, 0x082b190808080819ull,
    0x082b190808081908ull, 0x082b190808190808ull, 0x082b190819080808ull, 0x082b19081919192bull,
    0x082b191908080808ull, 0x082b191919080819ull, 0x082b1919192b1908ull, 0x082b192b2b190808ull,
    0x082b2b0808082b08ull, 0x082b2b08082b0808ull, 0x082b2b082b191908ull, 0x082b2b2b19081908ull,
    0x1908080808080819ull, 0x1908080808081908ull, 0x1908080808190808ull, 0x1908080808192b08ull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x1908080819080808ull, 0x1908080819082b08ull,
    0x190808081919192bull, 0x19080808192b0808ull, 0x190808082b080819ull, 0x190808082b081908ull,
    0x190808082b190808ull, 0x1908081908080808ull, 0x19080819082b0808ull, 0x19080819192b0819ull,
    0x190808192b080808ull, 0x190808192b081919ull, 0x1908082b08080819ull, 0x1908082b08190808ull,
    0x1908082b19082b08ull, 0x1908082b1919192bull, 0x1908082b192b2b08ull, 0x1908190808080808ull,
    0x1908190808082b08ull, 0x19081908082b0808ull, 0x190819082b080808ull, 0x190819082b192b19ull,
    0x190819190819082bull, 0x19081919082b1908ull, 0x1908192b08080808ull, 0x19082b0808080819ull,
    0x19082b0808081908ull, 0x19082b0808190808ull, 0x19082b0819080808ull, 0x19082b0819081919ull,
    0x19082b1908080808ull, 0x19082b1919192b08ull, 0x19082b19192b0819ull, 0x19082b192b08082bull,
    0x19082b2b19081919ull, 0x19082b2b2b190808ull, 0x1919080808080808ull, 0x1919080808082b08ull,
    0x1919080808190819ull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x191908082b080808ull,
    0x191908082b082b08ull, 0x1919081908081908ull, 0x191908191908082bull, 0x191908192b2b1908ull,
    0x1919082b2b190819ull, 0x191919082b190808ull, 0x191919082b19082bull, 0x1919191908082b2bull,
    0x1919192b08080819ull, 0x1919192b19191908ull, 0x19192b0808080808ull, 0x19192b0808190819ull,
    0x19192b0808192b19ull, 0x19192b08192b1908ull, 0x19192b1919080808ull, 0x19192b2b08082b08ull,
    0x192b080808081908ull, 0x192b080808190808ull, 0x192b080819080808ull, 0x192b0808192b2b08ull,
    0x192b081908080808ull, 0x192b081919191919ull, 0x192b082b08192b08ull, 0x192b082b192b0808ull,
    0x192b190808080808ull, 0x192b190808081919ull, 0x192b191908190808ull, 0x192b19190819082bull,
    0x192b19192b081908ull, 0x192b2b081908082bull, 0x2b08080808080808ull, 0x2b0808080808082bull,
    0x2b08080808082b2bull, 0x2b08080819080819ull, 0x2b0808082b08082bull, 0x2b08081908081908ull,
    0x2b08081908192b08ull, 0x2b08081919080808ull, 0x2b08082b08190819ull, 0x2b08190808080819ull,
    0x2b08190808081908ull, 0x2b08190808190808ull, 0x2b08190808191919ull, 0x2b08190819080808ull,
    0x2b081908192b0808ull, 0x2b08191908080808ull, 0x2b0819191908192bull, 0x2b0819192b191908ull,
    0x2b08192b08082b19ull, 0x2b08192b19080808ull, 0x2b08192b192b0808ull, 0x2b082b080808082bull,
    0x2b082b1908081908ull, 0x2b082b2b08190819ull, 0x2b19080808081908ull, 0x2b19080808190808ull,
    0x2b190808082b1908ull, 0x2b19080819080808ull, 0x2b1908082b2b0819ull, 0x2b1908190819192bull,
    0x2b1908192b080808ull, 0x2b19082b19081919ull, 0x2b19190808080808ull, 0x2b191908082b082bull,
    0x2b19190819081908ull, 0x2b19191919190819ull, 0x2b192b082b080819ull, 0x2b192b19082b0808ull,
    0x2b2b08080808082bull, 0x2b2b080819190808ull, 0x2b2b08082b081919ull, 0x2b2b081908082b19ull,
    0x2b2b082b08080808ull, 0x2b2b190808192b08ull, 0x2b2b2b0819190808ull, 0x2b2b2b1908081908ull,
};

__device__ __forceinline__ unsigned swap16(unsigned v) {
    return (unsigned)__builtin_amdgcn_permlanex16((int)v, (int)v, 0x76543210, (int)0xfedcba98, true, false);
}
/* IEEE half -> float exactly (subnormals, infinities, NaN payloads), as r4d_ds41_ggml's gg_h2f. */
__device__ __forceinline__ float h2f(uint32_t h) {
    const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    const float sub = __uint_as_float(__float_as_uint((float)m * 0x1p-24f) | s);
    const uint32_t nb = e == 0x1fu ? (s | 0x7f800000u | (m << 13)) : (s | ((e + 112u) << 23) | (m << 13));
    return e == 0u ? sub : __uint_as_float(nb);
}
__device__ __forceinline__ unsigned bfi(int v) { return __float_as_uint((float)v) >> 16; }
/* The two tables, built at compile time: 256 grid rows as 8 bf16 (8, 25, 43 are 0x4100, 0x41C8,
 * 0x422C), then 128 sign masks (bit 7 the parity of the 7 sign bits, as ksigns_iq2xs). */
struct GwTab { uint32_t v[384][4]; };
constexpr uint32_t gw_bf(uint32_t b) { return b == 0x08u ? 0x4100u : b == 0x19u ? 0x41C8u : 0x422Cu; }
constexpr GwTab gw_make() {
    GwTab t{};
    for (int i = 0; i < 256; ++i)
        for (int j = 0; j < 4; ++j) {
            const uint64_t e = kGwIq2xxsGrid[i];
            t.v[i][j] = gw_bf((uint32_t)(e >> (16 * j)) & 0xffu) | (gw_bf((uint32_t)(e >> (16 * j + 8)) & 0xffu) << 16);
        }
    for (int i = 0; i < 128; ++i) {
        uint32_t pc = 0;
        for (int b = 0; b < 7; ++b) pc += (uint32_t)(i >> b) & 1u;
        const uint32_t sg = (uint32_t)i | ((pc & 1u) << 7);
        for (int j = 0; j < 4; ++j) t.v[256 + i][j] = (((sg >> (2 * j)) & 1u) << 15) | (((sg >> (2 * j + 1)) & 1u) << 31);
    }
    return t;
}
__constant__ __attribute__((aligned(16))) GwTab kGwTab = gw_make();
/* Word j of sign mask `sx` (7 sign bits, bit 7 their parity) computed instead of read from the
 * table's second half: bit 2j in bit 15, bit 2j + 1 in bit 31. The table's words for every code
 * (checked below), so a WMMA reads the same operand with one load fewer. */
__host__ __device__ constexpr uint32_t gw_sign_word(uint32_t sx, int j) {
    const uint32_t sg = sx | (((uint32_t)__builtin_popcount(sx) & 1u) << 7);
    return ((sg << (15 - 2 * j)) | (sg << (30 - 2 * j))) & 0x80008000u;
}
constexpr bool gw_sign_words_ok() {
    const GwTab t = gw_make();
    for (uint32_t i = 0; i < 128; ++i)
        for (int j = 0; j < 4; ++j)
            if (gw_sign_word(i, j) != t.v[256 + i][j]) return false;
    return true;
}
static_assert(gw_sign_words_ok(), "gw_sign_word must give kGwTab's sign words");
/* One wave's share of a 16-column tile: weight row `row` (column n of the lane), activation row
 * `xr` of the lane's token (null: a row of zeros), blocks wave, wave + KW, ... The gemm and the moe
 * kernel both run this, so an expert's output row has the bits of the gemm's for that row.
 * UL (the moe kernel): every lane loads, xr is never null and a `dead` lane turns what it loaded
 * into the zeros a null xr gives; the same A, so the same bits. SA: the sign words computed
 * (gw_sign_word), the same values. */
template <int MR, bool UL = false, bool SA = false>
__device__ __forceinline__ v8f iq2w_tile(const uint8_t* __restrict__ row,
                                         const __hip_bfloat16* __restrict__ xr, int K, int wave, int kw, int h,
                                         bool dead = false) {
    v8f acc;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nb = K >> 8;
    const u4* gt = (const u4*)(const void*)&kGwTab;   /* constant memory, read through the vector cache */
    u2 wv[4] = {};
    uint32_t dv = 0;
    auto load = [&](int b) {
        const uint8_t* blk = row + (size_t)b * 66;
        dv = *(const u16a2*)blk;
#pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] = *(gu2a2)(const void*)(blk + 2 + 8 * (4 * h + i));
    };
    if (wave < nb) load(wave);
    for (int b = wave; b < nb; b += kw) {
        u2 own[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) own[i] = wv[i];
        const float d = h2f(dv);
        if (b + kw < nb) load(b + kw);
        u2 rcv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { rcv[i].x = swap16(own[i].x); rcv[i].y = swap16(own[i].y); }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const u2 au = ((u >> 2) == h) ? own[u & 3] : rcv[u & 3];
            const float db = d * (0.5f + (float)(au.y >> 28)) * 0.25f;
            v8f dd;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int G = 2 * s + h;
                const unsigned gi = (au.x >> (8 * G)) & 255u, sx = (au.y >> (7 * G)) & 127u;
                u4 sw;
                if constexpr (SA) {
                    sw.x = gw_sign_word(sx, 0); sw.y = gw_sign_word(sx, 1);
                    sw.z = gw_sign_word(sx, 2); sw.w = gw_sign_word(sx, 3);
                } else {
                    sw = gt[256 + sx];
                }
                const u4 bw = gt[gi] ^ sw;
                const v4f bf = __builtin_bit_cast(v4f, bw);
                v4f a = {0.f, 0.f, 0.f, 0.f};
                if constexpr (UL) {
                    a = *(const v4f*)(xr + b * 256 + u * 32 + s * 16 + h * 8);
                    if (dead) a = v4f{0.f, 0.f, 0.f, 0.f};
                } else if (xr) a = *(const v4f*)(xr + b * 256 + u * 32 + s * 16 + h * 8);
                dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(R4D_WMMA_A(a), R4D_WMMA_A(bf), s ? dd : zero);
            }
#pragma unroll
            for (int j = 0; j < MR; ++j) acc[j] = __builtin_fmaf(dd[j], db, acc[j]);
        }
    }
    return acc;
}

/* Waves a tile: 8, or the 256-k blocks of a row where fewer (a short K leaves no wave idle: the block
 * then holds 8 / kw tiles). Depends on K alone, so the sum order does too. */
__host__ __device__ __forceinline__ int iq2w_kw(int K) {
    const int nb = K >> 8;
    if (nb >= 8) return (nb & 7) == 0 ? 8 : (nb & 3) == 0 ? 4 : 8;
    return nb >= 4 ? 4 : nb >= 2 ? 2 : 1;
}
/* The tile's kw partials summed in a fixed order, row r < M written to yrow(r)[n0 + column]. */
template <typename OT, typename F>
__device__ __forceinline__ void tile_out(float (*sP)[16][16], const v8f& acc, int wave, int kw, int c, int h,
                                         int M, F&& yrow, int n0, bool live) {
#pragma unroll
    for (int j = 0; j < 8; ++j) sP[wave][h * 8 + j][c] = acc[j];
    __syncthreads();
    const int w0 = wave - wave % kw, ln = (int)threadIdx.x - w0 * 32;   /* this tile's waves, my index */
    for (int e = ln; e < 256 && live; e += kw * 32) {
        const int r = e >> 4, cc = e & 15;
        if (r >= M) continue;
        float sum = 0.f;
        for (int w = 0; w < kw; ++w) sum += sP[w0 + w][r][cc];
        OT* yp = yrow(r) + n0 + cc;
        if constexpr (sizeof(OT) == 4) *yp = sum;
        else *yp = __float2bfloat16(sum);
    }
}

/* CH `r4dchain`: the chained form (r4d_chain.h), here and in the two kernels below; no block of
 * these returns before its add. */
template <int MT, int MR, typename OT, class CH>
__global__ __launch_bounds__(KW * 32) void iq2w_kernel(const uint8_t* __restrict__ W,
        const __hip_bfloat16* __restrict__ x, long x_ld, OT* __restrict__ y, long y_ld, int M, int N, int K) {
    static_assert(MT == 1, "one 16-row token tile a launch");
    if (CH::on) r4d_chain_wait();
    __shared__ float sP[KW][16][16];
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int kw = iq2w_kw(K), tile = blockIdx.x * (KW / kw) + wave / kw;
    const bool live = tile * 16 < N;
    const int n0 = (live ? tile : 0) * 16;
    v8f acc = iq2w_tile<MR>(W + (size_t)(n0 + c) * (K >> 8) * 66,
                            c < M ? x + (size_t)c * x_ld : nullptr, K, wave % kw, kw, h);
    tile_out<OT>(sP, acc, wave, kw, c, h, M, [&](int r) { return y + (size_t)r * y_ld; }, n0, live);
    if (CH::on) r4d_chain_done();
}

/* moe_gemm_ggml over IQ2_XXS experts: block (tile, y) takes the y-th expert that has rows and every
 * gridDim.y-th after it (gridDim.y = min(ne, T), a slot a block, is one expert a block), each in
 * passes of 16 of its sorted rows. a row reads a[row(i)] (a_order), a dropped slot a row of zeros.
 * The experts with rows are a bit each in LDS, found in one round of loads by all the waves, and a
 * pass costs one barrier; the tile loads without a branch. A lane without a token reads x's row 0
 * (AR >= 1), its rows are not written. */
constexpr int kGwNe = 1024;   /* experts a launch, a bit each in the block's LDS: gg_moe's kGgMaxExpert */
template <class CH>
__global__ __launch_bounds__(KW * 32) void iq2w_moe_kernel(const uint8_t* __restrict__ W,
        const uint8_t* const* __restrict__ Wtab, long long w_es, const __hip_bfloat16* __restrict__ x,
        long x_ld, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, int T, int ne,
        int top_k, int a_sorted, int AR, __hip_bfloat16* __restrict__ y, long y_ld, int N, int K) {
    if (CH::on) r4d_chain_wait();
    /* A pass's partials alternate between two slots: a slow wave still sums pass p while a fast one
     * writes p + 1. */
    __shared__ float sP[2][KW][16][16];
    __shared__ unsigned s_has[kGwNe / 32];
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int kw = iq2w_kw(K), tile = blockIdx.x * (KW / kw) + wave / kw;
    const bool live = tile * 16 < N;
    const int n0 = (live ? tile : 0) * 16;
    const int L = ne < T ? ne : T;   /* the experts that can have rows */
    for (int wi = wave; wi * 32 < ne; wi += KW) {
        const int e = wi * 32 + lane;
        bool has = false;
        if (e < ne) {
            int a = off[e], b = off[e + 1];
            a = a < 0 ? 0 : (a > T ? T : a);
            b = b < a ? a : (b > T ? T : b);
            has = b > a;
        }
        const unsigned bal = (unsigned)__ballot(has);
        if (lane == 0) s_has[wi] = bal;
    }
    __syncthreads();
    int skip = (int)blockIdx.y, k = 0, pp = 0;   /* block-uniform: every wave walks the same bits */
    for (int wi = 0; wi * 32 < ne && k < L; ++wi) {
        for (unsigned m = (unsigned)__builtin_amdgcn_readfirstlane((int)s_has[wi]); m && k < L; m &= m - 1u) {
            ++k;
            if (skip) { --skip; continue; }
            skip = (int)gridDim.y - 1;
            const int e = wi * 32 + __builtin_ctz(m);
            int r0 = __builtin_amdgcn_readfirstlane(off[e]), r1 = __builtin_amdgcn_readfirstlane(off[e + 1]);
            r0 = r0 < 0 ? 0 : (r0 > T ? T : r0);
            r1 = r1 < r0 ? r0 : (r1 > T ? T : r1);
            const uint8_t* we = Wtab ? Wtab[e] : W + (size_t)e * w_es;
            const uint8_t* row = we + (size_t)(n0 + c) * (K >> 8) * 66;
            for (int p0 = r0; p0 < r1; p0 += 16, ++pp) {
                const int Mp = r1 - p0 < 16 ? r1 - p0 : 16;
                const __hip_bfloat16* xr = x;
                bool dead = false;   /* a dropped slot */
                if (c < Mp) {
                    const int i = p0 + c, flat = sorted[i];
                    const int tok = flat < 0 ? -1 : (a_sorted ? i : flat / top_k);
                    if (tok >= 0 && tok < AR) xr = x + (size_t)tok * x_ld;
                    else dead = true;
                }
                const v8f acc = iq2w_tile<8, true>(row, xr, K, wave % kw, kw, h, dead);
                tile_out<__hip_bfloat16>(sP[pp & 1], acc, wave, kw, c, h, Mp,
                                         [&](int r) { return y + (size_t)(p0 + r) * y_ld; }, n0, live);
            }
        }
    }
    /* Zero dropped / remote-EP slots outside [off[0], off[ne]) so stale arena values never leak. */
    if (blockIdx.y == 0 && live && (wave % kw) == 0 && h == 0) {
        int lo0 = __builtin_amdgcn_readfirstlane(off[0]);
        int hi0 = __builtin_amdgcn_readfirstlane(off[ne]);
        lo0 = lo0 < 0 ? 0 : (lo0 > T ? T : lo0);
        hi0 = hi0 < lo0 ? lo0 : (hi0 > T ? T : hi0);
        const __hip_bfloat16 z = __float2bfloat16(0.f);
        for (int r = 0; r < lo0; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
        for (int r = hi0; r < T; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
    }
    if (CH::on) r4d_chain_done();
}

/* iq2w_moe_kernel's passes, each the same tile of the same expert rows in the same order, so the
 * same bytes, with two changes. The block's first thread lists its passes in LDS once (expert,
 * first row, rows: one word a pass), so the waves no longer walk the expert bits between passes
 * (the walk kept the kernel at 175 VGPRs, 8 waves a SIMD; listed, 10), and the tile computes its
 * sign words (iq2w_tile's SA). The host keeps the walking kernel when a block's passes could
 * outgrow the list. */
constexpr int kGwListMax = 320;
template <class CH>
__global__ __launch_bounds__(KW * 32) void iq2w_moe_sa_kernel(const uint8_t* __restrict__ W,
        const uint8_t* const* __restrict__ Wtab, long long w_es, const __hip_bfloat16* __restrict__ x,
        long x_ld, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, int T, int ne,
        int top_k, int a_sorted, int AR, __hip_bfloat16* __restrict__ y, long y_ld, int N, int K) {
    if (CH::on) r4d_chain_wait();
    __shared__ float sP[2][KW][16][16];
    __shared__ unsigned s_has[kGwNe / 32];
    __shared__ int s_pass[kGwListMax];
    __shared__ int s_np;
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int kw = iq2w_kw(K), tile = blockIdx.x * (KW / kw) + wave / kw;
    const bool live = tile * 16 < N;
    const int n0 = (live ? tile : 0) * 16;
    const int L = ne < T ? ne : T;
    for (int wi = wave; wi * 32 < ne; wi += KW) {
        const int e = wi * 32 + lane;
        bool has = false;
        if (e < ne) {
            int a = off[e], b = off[e + 1];
            a = a < 0 ? 0 : (a > T ? T : a);
            b = b < a ? a : (b > T ? T : b);
            has = b > a;
        }
        const unsigned bal = (unsigned)__ballot(has);
        if (lane == 0) s_has[wi] = bal;
    }
    __syncthreads();
    if (threadIdx.x == 0) {   /* the passes iq2w_moe_kernel's walk takes, in its order */
        int skip = (int)blockIdx.y, k = 0, np = 0;
        for (int wi = 0; wi * 32 < ne && k < L; ++wi)
            for (unsigned m = s_has[wi]; m && k < L; m &= m - 1u) {
                ++k;
                if (skip) { --skip; continue; }
                skip = (int)gridDim.y - 1;
                const int e = wi * 32 + __builtin_ctz(m);
                int r0 = off[e], r1 = off[e + 1];
                r0 = r0 < 0 ? 0 : (r0 > T ? T : r0);
                r1 = r1 < r0 ? r0 : (r1 > T ? T : r1);
                for (int p0 = r0; p0 < r1 && np < kGwListMax; p0 += 16)
                    s_pass[np++] = e | (p0 << 10) | (((r1 - p0 < 16 ? r1 - p0 : 16) - 1) << 20);
            }
        s_np = np;
    }
    __syncthreads();
    const int np = __builtin_amdgcn_readfirstlane(s_np);
    for (int q = 0; q < np; ++q) {
        const int pk = __builtin_amdgcn_readfirstlane(s_pass[q]);
        const int e = pk & 1023, p0 = (pk >> 10) & 1023, Mp = (pk >> 20) + 1;
        const uint8_t* we = Wtab ? Wtab[e] : W + (size_t)e * w_es;
        const uint8_t* row = we + (size_t)(n0 + c) * (K >> 8) * 66;
        const __hip_bfloat16* xr = x;
        bool dead = false;   /* a dropped slot */
        if (c < Mp) {
            const int i = p0 + c, flat = sorted[i];
            const int tok = flat < 0 ? -1 : (a_sorted ? i : flat / top_k);
            if (tok >= 0 && tok < AR) xr = x + (size_t)tok * x_ld;
            else dead = true;
        }
        const v8f acc = iq2w_tile<8, true, true>(row, xr, K, wave % kw, kw, h, dead);
        tile_out<__hip_bfloat16>(sP[q & 1], acc, wave, kw, c, h, Mp,
                                 [&](int r) { return y + (size_t)(p0 + r) * y_ld; }, n0, live);
    }
    /* Zero dropped / remote-EP slots outside [off[0], off[ne]) so stale arena values never leak. */
    if (blockIdx.y == 0 && live && (wave % kw) == 0 && h == 0) {
        int lo0 = __builtin_amdgcn_readfirstlane(off[0]);
        int hi0 = __builtin_amdgcn_readfirstlane(off[ne]);
        lo0 = lo0 < 0 ? 0 : (lo0 > T ? T : lo0);
        hi0 = hi0 < lo0 ? lo0 : (hi0 > T ? T : hi0);
        const __hip_bfloat16 z = __float2bfloat16(0.f);
        for (int r = 0; r < lo0; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
        for (int r = hi0; r < T; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
    }
    if (CH::on) r4d_chain_done();
}

/* A one-token launch whose rows hold 9 to 14 256-k blocks (DeepSeek V4's down projection: 9; 16
 * measured slower than iq2w_moe_sa_kernel).
 * iq2w_tile's 8 waves hand the blocks past the eighth to waves 0.., so the tile takes two block
 * times; here nb waves take one block each. A block's per-unit WMMA result for the pass's row (dd[0] of lanes 0-15) and its scale go to LDS; partial w then folds blocks w, w + 8
 * unit by unit with iq2w_tile's fmaf chain, and the 8 partials are summed in tile_out's order: the
 * same bits. A pass is one routed row (a row's bits don't depend on the tile's other rows), so any
 * routing is right; one token is where it is faster. Sign words computed (gw_sign_word). */
constexpr int kGwDxMaxNb = 14;
template <class CH>
__global__ __launch_bounds__(kGwDxMaxNb * 32) void iq2w_moe_dx_kernel(const uint8_t* __restrict__ W,
        const uint8_t* const* __restrict__ Wtab, long long w_es, const __hip_bfloat16* __restrict__ x,
        long x_ld, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, int T, int ne,
        int top_k, int a_sorted, int AR, __hip_bfloat16* __restrict__ y, long y_ld, int N, int K) {
    if (CH::on) r4d_chain_wait();
    __shared__ unsigned s_has[kGwNe / 32];
    __shared__ int s_pass[kGwListMax];
    __shared__ int s_np;
    const int nb = K >> 8;   /* = the block's waves */
    extern __shared__ __attribute__((aligned(16))) float dx_smem[];
    float* s_dd = dx_smem;                        /* [nb][8][16] */
    float* s_db = s_dd + nb * 8 * 16;             /* [nb][8][16] */
    float* s_acc = s_db + nb * 8 * 16;            /* [KW][16] */
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const bool live = (int)blockIdx.x * 16 < N;
    const int n0 = (live ? (int)blockIdx.x : 0) * 16;
    const int L = ne < T ? ne : T;
    for (int wi = wave; wi * 32 < ne; wi += nb) {
        const int e = wi * 32 + lane;
        bool has = false;
        if (e < ne) {
            int a = off[e], b = off[e + 1];
            a = a < 0 ? 0 : (a > T ? T : a);
            b = b < a ? a : (b > T ? T : b);
            has = b > a;
        }
        const unsigned bal = (unsigned)__ballot(has);
        if (lane == 0) s_has[wi] = bal;
    }
    __syncthreads();
    if (threadIdx.x == 0) {   /* iq2w_moe_kernel's walk of the experts, each expert's rows a pass apiece */
        int skip = (int)blockIdx.y, k = 0, np = 0;
        for (int wi = 0; wi * 32 < ne && k < L; ++wi)
            for (unsigned m = s_has[wi]; m && k < L; m &= m - 1u) {
                ++k;
                if (skip) { --skip; continue; }
                skip = (int)gridDim.y - 1;
                const int e = wi * 32 + __builtin_ctz(m);
                int r0 = off[e], r1 = off[e + 1];
                r0 = r0 < 0 ? 0 : (r0 > T ? T : r0);
                r1 = r1 < r0 ? r0 : (r1 > T ? T : r1);
                for (int i = r0; i < r1 && np < kGwListMax; ++i) s_pass[np++] = e | (i << 10);
            }
        s_np = np;
    }
    __syncthreads();
    const int np = __builtin_amdgcn_readfirstlane(s_np);
    const u4* gt = (const u4*)(const void*)&kGwTab;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    u2 wv[4] = {};
    uint32_t dv = 0;
    auto load = [&](int q) {   /* this wave's block of pass q's weight row */
        const int e = __builtin_amdgcn_readfirstlane(s_pass[q]) & 1023;
        const uint8_t* we = Wtab ? Wtab[e] : W + (size_t)e * w_es;
        const uint8_t* blk = we + ((size_t)(n0 + c) * nb + wave) * 66;
        dv = *(const u16a2*)blk;
#pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] = *(gu2a2)(const void*)(blk + 2 + 8 * (4 * h + i));
    };
    if (np > 0) load(0);
    for (int q = 0; q < np; ++q) {
        const int i = __builtin_amdgcn_readfirstlane(s_pass[q]) >> 10;
        const __hip_bfloat16* xr = x;
        bool dead = false;   /* a dropped slot */
        if (c == 0) {
            const int flat = sorted[i];
            const int tok = flat < 0 ? -1 : (a_sorted ? i : flat / top_k);
            if (tok >= 0 && tok < AR) xr = x + (size_t)tok * x_ld;
            else dead = true;
        }
        u2 own[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) own[k] = wv[k];
        const float d = h2f(dv);
        if (q + 1 < np) load(q + 1);
        u2 rcv[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { rcv[k].x = swap16(own[k].x); rcv[k].y = swap16(own[k].y); }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const u2 au = ((u >> 2) == h) ? own[u & 3] : rcv[u & 3];
            const float db = d * (0.5f + (float)(au.y >> 28)) * 0.25f;
            v8f dd;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int G = 2 * s + h;
                const unsigned gi = (au.x >> (8 * G)) & 255u, sx = (au.y >> (7 * G)) & 127u;
                u4 sw;
                sw.x = gw_sign_word(sx, 0); sw.y = gw_sign_word(sx, 1);
                sw.z = gw_sign_word(sx, 2); sw.w = gw_sign_word(sx, 3);
                const u4 bw = gt[gi] ^ sw;
                const v4f bf = __builtin_bit_cast(v4f, bw);
                v4f a = *(const v4f*)(xr + wave * 256 + u * 32 + s * 16 + h * 8);
                if (dead) a = v4f{0.f, 0.f, 0.f, 0.f};
                dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(R4D_WMMA_A(a), R4D_WMMA_A(bf), s ? dd : zero);
            }
            /* Only lanes 0..15 store: the reduction reads these 16 slots (one per column
             * cc = lane & 15 of the pass row's dd[0] and its scale); lanes 16..31 are not
             * written. */
            if (lane < 16) {
                s_dd[(wave * 8 + u) * 16 + lane] = dd[0];
                s_db[(wave * 8 + u) * 16 + lane] = db;
            }
        }
        __syncthreads();
        if ((int)threadIdx.x < KW * 16) {   /* partial w of column cc: blocks w, w + 8, unit by unit */
            const int w = threadIdx.x >> 4, cc = threadIdx.x & 15;
            float acc = 0.f;
            for (int j = w; j < nb; j += KW)
#pragma unroll
                for (int u = 0; u < 8; ++u) acc = __builtin_fmaf(s_dd[(j * 8 + u) * 16 + cc], s_db[(j * 8 + u) * 16 + cc], acc);
            s_acc[w * 16 + cc] = acc;
        }
        __syncthreads();
        if (threadIdx.x < 16 && live) {
            float sum = 0.f;
            for (int w = 0; w < KW; ++w) sum += s_acc[w * 16 + threadIdx.x];
            y[(size_t)i * y_ld + n0 + threadIdx.x] = __float2bfloat16(sum);
        }
    }
    /* Zero dropped / remote-EP slots outside [off[0], off[ne]) so stale arena values never leak. */
    if (blockIdx.y == 0 && live && wave == 0 && h == 0) {
        int lo0 = __builtin_amdgcn_readfirstlane(off[0]);
        int hi0 = __builtin_amdgcn_readfirstlane(off[ne]);
        lo0 = lo0 < 0 ? 0 : (lo0 > T ? T : lo0);
        hi0 = hi0 < lo0 ? lo0 : (hi0 > T ? T : hi0);
        const __hip_bfloat16 z = __float2bfloat16(0.f);
        for (int r = 0; r < lo0; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
        for (int r = hi0; r < T; ++r)
            if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
    }
    if (CH::on) r4d_chain_done();
}

/* One token's gate_up (AR 1: every live row reads x row 0) through iq2w_moe_sa_kernel's passes, with
 * the operands that are not weights in LDS: the 256 grid rows and x row 0. Vector-memory loads return
 * in issue order, and iq2w_tile issues the next block's weights before this block's table and x
 * loads, so every WMMA also waits for that DRAM load; LDS reads do not. One token routes at most one
 * row to an expert (its picks are distinct), so a pass has one row: then only acc[0] is folded (D row
 * 0; rows past the pass's are never written), and a pass with no dropped slot skips the zeroing
 * selects, which would leave A unchanged. The same WMMAs, row 0's fmaf chain and the partial sums in
 * tile_out's order: the same bits. A pass of more rows folds all 8, as iq2w_tile does. */
constexpr int kGwLsMaxK = 5120;   /* x row 0 in LDS: 10 KB */
constexpr int kGwLsRows = 8;      /* a pass's rows, T <= 8 */
/* Tiles a block, one after the other. A block's setup (the table and x copied to LDS, the expert
 * list) is about as long as one 16-column tile of a one-token pass, so two tiles share it; each
 * tile's passes are the one-tile kernel's, in the same order, so the bytes do not change. Three or
 * four leave too few blocks to fill the card on short rows. */
constexpr int kGwLsTiles = 2;
/* IQ3 one-token tiles a block (its own constant: the table and x copy is smaller a block). */
constexpr int kGwI3Tiles = 2;
template <int MR, bool DK>
__device__ __forceinline__ v8f iq2w_tile_lds(const uint8_t* __restrict__ row, const u4* sg,
                                             const __hip_bfloat16* xr, int K, int wave, int kw, int h, bool dead) {
    v8f acc;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nb = K >> 8;
    u2 wv[4] = {};
    uint32_t dv = 0;
    auto load = [&](int b) {
        const uint8_t* blk = row + (size_t)b * 66;
        dv = *(const u16a2*)blk;
#pragma unroll
        for (int i = 0; i < 4; ++i) wv[i] = *(gu2a2)(const void*)(blk + 2 + 8 * (4 * h + i));
    };
    if (wave < nb) load(wave);
    for (int b = wave; b < nb; b += kw) {
        u2 own[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) own[i] = wv[i];
        const float d = h2f(dv);
        if (b + kw < nb) load(b + kw);
        u2 rcv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { rcv[i].x = swap16(own[i].x); rcv[i].y = swap16(own[i].y); }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const u2 au = ((u >> 2) == h) ? own[u & 3] : rcv[u & 3];
            const float db = d * (0.5f + (float)(au.y >> 28)) * 0.25f;
            v8f dd;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int G = 2 * s + h;
                const unsigned gi = (au.x >> (8 * G)) & 255u, sx = (au.y >> (7 * G)) & 127u;
                u4 sw;
                sw.x = gw_sign_word(sx, 0); sw.y = gw_sign_word(sx, 1);
                sw.z = gw_sign_word(sx, 2); sw.w = gw_sign_word(sx, 3);
                const u4 bw = sg[gi] ^ sw;
                const v4f bf = __builtin_bit_cast(v4f, bw);
                v4f a = *(const v4f*)(xr + b * 256 + u * 32 + s * 16 + h * 8);
                if constexpr (DK) { if (dead) a = v4f{0.f, 0.f, 0.f, 0.f}; }
                dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(R4D_WMMA_A(a), R4D_WMMA_A(bf), s ? dd : zero);
            }
#pragma unroll
            for (int j = 0; j < MR; ++j) acc[j] = __builtin_fmaf(dd[j], db, acc[j]);
        }
    }
    return acc;
}

template <class CH>
__global__ __launch_bounds__(KW * 32) void iq2w_moe_ls_kernel(const uint8_t* __restrict__ W,
        const uint8_t* const* __restrict__ Wtab, long long w_es, const __hip_bfloat16* __restrict__ x,
        long x_ld, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, int T, int ne,
        int top_k, int a_sorted, int AR, __hip_bfloat16* __restrict__ y, long y_ld, int N, int K) {
    if (CH::on) r4d_chain_wait();
    __shared__ float sP[2][KW][16];
    __shared__ unsigned s_has[kGwNe / 32];
    __shared__ int s_pass[kGwListMax];
    __shared__ int s_np;
    __shared__ u4 s_grid[256];
    __shared__ u4 s_x[kGwLsMaxK / 8];
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int kw = iq2w_kw(K);
    const int L = ne < T ? ne : T;
    const u4* gt = (const u4*)(const void*)&kGwTab;
    s_grid[threadIdx.x] = gt[threadIdx.x];   /* 256 threads, the 256 grid rows */
    for (int i = threadIdx.x; i < K / 8; i += KW * 32) s_x[i] = ((const u4*)(const void*)x)[i];
    const __hip_bfloat16* xs = (const __hip_bfloat16*)(const void*)s_x;
    for (int wi = wave; wi * 32 < ne; wi += KW) {
        const int e = wi * 32 + lane;
        bool has = false;
        if (e < ne) {
            int a = off[e], b = off[e + 1];
            a = a < 0 ? 0 : (a > T ? T : a);
            b = b < a ? a : (b > T ? T : b);
            has = b > a;
        }
        const unsigned bal = (unsigned)__ballot(has);
        if (lane == 0) s_has[wi] = bal;
    }
    __syncthreads();
    if (threadIdx.x == 0) {   /* iq2w_moe_sa_kernel's list of passes */
        int skip = (int)blockIdx.y, k = 0, np = 0;
        for (int wi = 0; wi * 32 < ne && k < L; ++wi)
            for (unsigned m = s_has[wi]; m && k < L; m &= m - 1u) {
                ++k;
                if (skip) { --skip; continue; }
                skip = (int)gridDim.y - 1;
                const int e = wi * 32 + __builtin_ctz(m);
                int r0 = off[e], r1 = off[e + 1];
                r0 = r0 < 0 ? 0 : (r0 > T ? T : r0);
                r1 = r1 < r0 ? r0 : (r1 > T ? T : r1);
                for (int p0 = r0; p0 < r1 && np < kGwListMax; p0 += 16)
                    s_pass[np++] = e | (p0 << 10) | (((r1 - p0 < 16 ? r1 - p0 : 16) - 1) << 20);
            }
        s_np = np;
    }
    __syncthreads();
    const int np = __builtin_amdgcn_readfirstlane(s_np);
    int qq = 0;   /* the block's passes over both tiles: sP's two buffers alternate */
    for (int tl = 0; tl < kGwLsTiles; ++tl) {
        const int tile = ((int)blockIdx.x * kGwLsTiles + tl) * (KW / kw) + wave / kw;
        const bool live = tile * 16 < N;
        const int n0 = (live ? tile : 0) * 16;
        for (int q = 0; q < np; ++q, ++qq) {
            const int pk = __builtin_amdgcn_readfirstlane(s_pass[q]);
            const int e = pk & 1023, p0 = (pk >> 10) & 1023, Mp = (pk >> 20) + 1;
            const uint8_t* we = Wtab ? Wtab[e] : W + (size_t)e * w_es;
            const uint8_t* row = we + (size_t)(n0 + c) * (K >> 8) * 66;
            /* AR == 1: every live row of the pass is token 0, so all rows of the tile get the
             * same dot product; one row a wave in P, the reduction writes live rows and zeroes the
             * dropped slots. */
            const v8f acc = iq2w_tile_lds<1, false>(row, s_grid, xs, K, wave % kw, kw, h, false);
            float (*P)[16] = sP[qq & 1];
            if (h == 0) P[wave][c] = acc[0];
            __syncthreads();
            const int w0 = wave - wave % kw, ln = (int)threadIdx.x - w0 * 32;
            for (int ee = ln; ee < kGwLsRows * 16 && live; ee += kw * 32) {
                const int r = ee >> 4, cc = ee & 15;
                if (r >= Mp) continue;
                float sum = 0.f;
                for (int w = 0; w < kw; ++w) sum += P[w0 + w][cc];
                const int i = p0 + r, flat = sorted[i];
                const int tok = flat < 0 ? -1 : (a_sorted ? i : flat / top_k);
                const bool alive = tok >= 0 && tok < AR;
                y[(size_t)i * y_ld + n0 + cc] = __float2bfloat16(alive ? sum : 0.f);
            }
        }
        /* Zero dropped / remote-EP slots outside [off[0], off[ne]) so stale arena values never leak. */
        if (blockIdx.y == 0 && live && (wave % kw) == 0 && h == 0) {
            int lo0 = __builtin_amdgcn_readfirstlane(off[0]);
            int hi0 = __builtin_amdgcn_readfirstlane(off[ne]);
            lo0 = lo0 < 0 ? 0 : (lo0 > T ? T : lo0);
            hi0 = hi0 < lo0 ? lo0 : (hi0 > T ? T : hi0);
            const __hip_bfloat16 z = __float2bfloat16(0.f);
            for (int r = 0; r < lo0; ++r)
                if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
            for (int r = hi0; r < T; ++r)
                if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
        }
    }
    if (CH::on) r4d_chain_done();
}


__device__ __forceinline__ unsigned bf_pair(unsigned u, int i) {   // bytes i, i+1 of u (v + 128) -> 2 bf16
    const float f0 = __uint_as_float(__builtin_amdgcn_perm(0x4B4B4B4Bu, u, 0x040C0C00u + i)) - 8388736.0f;
    const float f1 = __uint_as_float(__builtin_amdgcn_perm(0x4B4B4B4Bu, u, 0x040C0C00u + i + 1)) - 8388736.0f;
    return __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
}
__device__ __forceinline__ v4f dec8_q8(unsigned lo, unsigned hi) {   // 8 int8 (k order) -> 8 bf16
    lo ^= 0x80808080u; hi ^= 0x80808080u;
    u4 o; o.x = bf_pair(lo, 0); o.y = bf_pair(lo, 2); o.z = bf_pair(hi, 0); o.w = bf_pair(hi, 2);
    return __builtin_bit_cast(v4f, o);
}
template <int MT, int MR, typename OT, class CH>
__global__ __launch_bounds__(KW * 32) void q8w_kernel(const uint8_t* __restrict__ W,
        const __hip_bfloat16* __restrict__ x, long x_ld, OT* __restrict__ y, long y_ld, int M, int N, int K) {
    if (CH::on) r4d_chain_wait();
    __shared__ float sP[KW][MT][16][16];
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int n = blockIdx.x * 16 + c;
    const int nq = K >> 7;
    const uint8_t* __restrict__ row = W + (size_t)n * (size_t)(K >> 5) * 34 + 68 * h;
    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[t][j] = 0.f;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    u4a4 D0 = {}, D1 = {}, D2 = {}, D3 = {};
    unsigned D4 = 0;
#define Q8W_LOAD(q) do { const uint8_t* p_ = row + (size_t)(q) * 136; \
        D0 = *(const u4a4*)(p_); D1 = *(const u4a4*)(p_ + 16); D2 = *(const u4a4*)(p_ + 32); \
        D3 = *(const u4a4*)(p_ + 48); D4 = *(const unsigned*)(p_ + 64); } while (0)
    if (wave < nq) Q8W_LOAD(wave);
    for (int q = wave; q < nq; q += KW) {
        const unsigned C[17] = {D0.x, D0.y, D0.z, D0.w, D1.x, D1.y, D1.z, D1.w, D2.x, D2.y, D2.z, D2.w,
                                D3.x, D3.y, D3.z, D3.w, D4};
        if (q + KW < nq) Q8W_LOAD(q + KW);
        // my two blocks (2h, 2h+1): block A bytes 0..33, block B bytes 34..67 of my 68.
        // qs dwords (aligned): A: bytes 2+4i -> alignbyte(C[i+1], C[i], 2); B: C[9+i].
        unsigned qa[8], qb[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { qa[i] = __builtin_amdgcn_alignbyte(C[i + 1], C[i], 2); qb[i] = C[9 + i]; }
        const unsigned dA = C[0] & 0xffffu, dB = C[8] >> 16;
        // the partner (other half) needs, of each of my blocks, its own k-half of both steps:
        // step s, half hh: qs dwords 4s + 2hh, 4s + 2hh + 1.  I send hh = 1 - h, receive mine.
        unsigned ra[4], rb[4];
#pragma unroll
        for (int s = 0; s < 2; ++s)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                ra[2*s+e] = swap16(h ? qa[4*s + e] : qa[4*s + 2 + e]);
                rb[2*s+e] = swap16(h ? qb[4*s + e] : qb[4*s + 2 + e]);
            }
        const unsigned rdA = swap16(dA), rdB = swap16(dB);
#pragma unroll
        for (int j = 0; j < 4; ++j) {   // block j of the quad: owner half j >> 1
            const bool mine = (j >> 1) == h;
            const bool isB = j & 1;
            const float db = h2f(mine ? (isB ? dB : dA) : (isB ? rdB : rdA));
            v8f dd[MT];
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                unsigned lo, hi;
                if (mine) {
                    const unsigned a0 = isB ? qb[4*s] : qa[4*s], a1 = isB ? qb[4*s + 1] : qa[4*s + 1];
                    const unsigned a2 = isB ? qb[4*s + 2] : qa[4*s + 2], a3 = isB ? qb[4*s + 3] : qa[4*s + 3];
                    lo = h ? a2 : a0; hi = h ? a3 : a1;
                }
                else      { lo = isB ? rb[2*s] : ra[2*s]; hi = isB ? rb[2*s + 1] : ra[2*s + 1]; }
                const v4f bf = dec8_q8(lo, hi);
                const int k0 = q * 128 + j * 32 + s * 16 + h * 8;
#pragma unroll
                for (int t = 0; t < MT; ++t) {
                    const int m = t * 16 + c;
                    v4f a = {0.f, 0.f, 0.f, 0.f};
                    if (m < M) a = *(const v4f*)(x + (size_t)m * x_ld + k0);
                    dd[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(R4D_WMMA_A(a), R4D_WMMA_A(bf), s ? dd[t] : zero);
                }
            }
#pragma unroll
            for (int t = 0; t < MT; ++t)
#pragma unroll
                for (int jj = 0; jj < MR; ++jj) acc[t][jj] = __builtin_fmaf(dd[t][jj], db, acc[t][jj]);
        }
    }
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int j = 0; j < 8; ++j) sP[wave][t][h * 8 + j][c] = acc[t][j];
    __syncthreads();
    for (int e = threadIdx.x; e < MT * 256; e += KW * 32) {
        const int t = e >> 8, r = (e >> 4) & 15, cc = e & 15;
        const int m = t * 16 + r;
        if (m >= M) continue;
        float sum = 0.f;
#pragma unroll
        for (int w = 0; w < KW; ++w) sum += sP[w][t][r][cc];
        if constexpr (sizeof(OT) == 4) y[(size_t)m * y_ld + blockIdx.x * 16 + cc] = sum;
        else y[(size_t)m * y_ld + blockIdx.x * 16 + cc] = __float2bfloat16(sum);
    }
    if (CH::on) r4d_chain_done();
}

/* ================================================================== IQ3_XXS WMMA decode
 * One block is 98 bytes a 256 k: d (f16), 8 units of codes (8 bytes: per group of 8 values two
 * grid bytes) and 8 units of aux (4 bytes: top 4 bits scale, four 7-bit sign masks). A lane (c, h)
 * holds column c of the tile and half h of the 16 k of a WMMA step; each block it loads its half
 * (units 4h..4h+3) of codes and aux, and the partner lane hands over the other four. Per unit the
 * two steps s = 0, 1 read group G = 2s + h's two grid entries (each four bf16 grid values, exact
 * in bf16) and the sign words computed by gw_sign_word (no sign table). The weight values are
 * the grid with the sign bit, so the WMMA sums x * grid and the unit's db folds in with an fma,
 * as the IQ2 tile does. */
__constant__ __attribute__((aligned(16))) uint32_t kIwIq3xxsGrid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};

__host__ __device__ __forceinline__ int iq3w_kw(int K) {
    const int nb = K >> 8;
    if (nb >= 8) return (nb & 7) == 0 ? 8 : (nb & 3) == 0 ? 4 : ((nb & 1) == 0 ? 4 : 2);
    return nb >= 4 ? 4 : nb >= 2 ? 2 : 1;
}
__device__ __forceinline__ void iq3w_group(const u2* sg, uint32_t cw, uint32_t ax, int h, int s, u4& bw) {
    const uint32_t gi0 = (cw >> (16 * h)) & 255u;
    const uint32_t gi1 = (cw >> (16 * h + 8)) & 255u;
    const u2 g0 = sg[gi0], g1 = sg[gi1];
    const uint32_t sx = (ax >> (7 * (2 * s + h))) & 127u;
    bw.x = g0.x ^ gw_sign_word(sx, 0);
    bw.y = g0.y ^ gw_sign_word(sx, 1);
    bw.z = g1.x ^ gw_sign_word(sx, 2);
    bw.w = g1.y ^ gw_sign_word(sx, 3);
}
template <int MR>
__device__ __forceinline__ v8f iq3w_tile(const uint8_t* __restrict__ row, const u2* sg,
                                         const __hip_bfloat16* __restrict__ xr, int K, int wave, int kw, int h) {
    v8f acc;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nb = K >> 8;
    u2 cw[4] = {};
    uint32_t ax[4] = {};
    uint32_t dv = 0;
    auto load = [&](int b) {
        const uint8_t* blk = row + (size_t)b * 98;
        dv = *(const u16a2*)blk;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int u = 4 * h + i;
            cw[i] = *(gu2a2)(const void*)(blk + 2 + 8 * u);
            const uint8_t* ap = blk + 66 + 4 * u;
            ax[i] = (uint32_t)*(const u16a2*)ap | ((uint32_t)*(const u16a2*)(ap + 2) << 16);
        }
    };
    if (wave < nb) load(wave);
    for (int b = wave; b < nb; b += kw) {
        u2 own[4];
        uint32_t oax[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { own[i] = cw[i]; oax[i] = ax[i]; }
        const float d = h2f(dv);
        if (b + kw < nb) load(b + kw);
        u2 rcv[4];
        uint32_t rax[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            rcv[i].x = swap16(own[i].x); rcv[i].y = swap16(own[i].y);
            rax[i] = swap16(oax[i]);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const bool mine = (u >> 2) == h;
            const u2 cu = mine ? own[u & 3] : rcv[u & 3];
            const uint32_t au = mine ? oax[u & 3] : rax[u & 3];
            const float db = d * (0.5f + (float)(au >> 28)) * 0.5f;
            v8f dd;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                u4 bw;
                iq3w_group(sg, s ? cu.y : cu.x, au, h, s, bw);
                const v4f bf = __builtin_bit_cast(v4f, bw);
                v4f a = {0.f, 0.f, 0.f, 0.f};
                if (xr) a = *(const v4f*)(xr + b * 256 + u * 32 + s * 16 + h * 8);
                dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bf, s ? dd : zero);
            }
#pragma unroll
            for (int j = 0; j < MR; ++j) acc[j] = __builtin_fmaf(dd[j], db, acc[j]);
        }
    }
    return acc;
}
template <int MR, bool DK>
__device__ __forceinline__ v8f iq3w_tile_lds(const uint8_t* __restrict__ row, const u2* sg,
                                             const __hip_bfloat16* xr, int K, int wave, int kw, int h, bool dead) {
    v8f acc;
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nb = K >> 8;
    u2 cw[4] = {};
    uint32_t ax[4] = {};
    uint32_t dv = 0;
    auto load = [&](int b) {
        const uint8_t* blk = row + (size_t)b * 98;
        dv = *(const u16a2*)blk;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int u = 4 * h + i;
            cw[i] = *(gu2a2)(const void*)(blk + 2 + 8 * u);
            const uint8_t* ap = blk + 66 + 4 * u;
            ax[i] = (uint32_t)*(const u16a2*)ap | ((uint32_t)*(const u16a2*)(ap + 2) << 16);
        }
    };
    if (wave < nb) load(wave);
    for (int b = wave; b < nb; b += kw) {
        u2 own[4];
        uint32_t oax[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { own[i] = cw[i]; oax[i] = ax[i]; }
        const float d = h2f(dv);
        if (b + kw < nb) load(b + kw);
        u2 rcv[4];
        uint32_t rax[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            rcv[i].x = swap16(own[i].x); rcv[i].y = swap16(own[i].y);
            rax[i] = swap16(oax[i]);
        }
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const bool mine = (u >> 2) == h;
            const u2 cu = mine ? own[u & 3] : rcv[u & 3];
            const uint32_t au = mine ? oax[u & 3] : rax[u & 3];
            const float db = d * (0.5f + (float)(au >> 28)) * 0.5f;
            v8f dd;
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                u4 bw;
                iq3w_group(sg, s ? cu.y : cu.x, au, h, s, bw);
                const v4f bf = __builtin_bit_cast(v4f, bw);
                v4f a = *(const v4f*)(xr + b * 256 + u * 32 + s * 16 + h * 8);
                if constexpr (DK) { if (dead) a = v4f{0.f, 0.f, 0.f, 0.f}; }
                dd = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bf, s ? dd : zero);
            }
#pragma unroll
            for (int j = 0; j < MR; ++j) acc[j] = __builtin_fmaf(dd[j], db, acc[j]);
        }
    }
    return acc;
}
template <int MT, int MR, typename OT, class CH>
__global__ __launch_bounds__(KW * 32) void iq3w_kernel(const uint8_t* __restrict__ W,
        const __hip_bfloat16* __restrict__ x, long x_ld, OT* __restrict__ y, long y_ld, int M, int N, int K) {
    static_assert(MT == 1, "one 16-row token tile a launch");
    if (CH::on) r4d_chain_wait();
    __shared__ float sP[KW][16][16];
    __shared__ u2 sg[256];
    if (threadIdx.x < 256) {
        const uint32_t g = kIwIq3xxsGrid[threadIdx.x];
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t b0 = (g >> (8 * t)) & 255u, b1 = (g >> (8 * (2 + t))) & 255u;
            w0 |= (__float_as_uint((float)b0) >> 16) << (16 * t);
            w1 |= (__float_as_uint((float)b1) >> 16) << (16 * t);
        }
        sg[threadIdx.x].x = w0; sg[threadIdx.x].y = w1;
    }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int kw = iq3w_kw(K), tile = blockIdx.x * (KW / kw) + wave / kw;
    const bool live = tile * 16 < N;
    const int n0 = (live ? tile : 0) * 16;
    v8f acc = iq3w_tile<MR>(W + (size_t)(n0 + c) * (K >> 8) * 98,
                            sg, c < M ? x + (size_t)c * x_ld : nullptr, K, wave % kw, kw, h);
    tile_out<OT>(sP, acc, wave, kw, c, h, M, [&](int r) { return y + (size_t)r * y_ld; }, n0, live);
    if (CH::on) r4d_chain_done();
}
/* IQ3_XXS one-token decode: the ls kernel's structure (x row 0 in LDS, the grid table in LDS, the
 * live experts walked in LDS, two tiles a block), with the IQ3 tile. Dynamic LDS sized to K. */
template <class CH>
__global__ __launch_bounds__(KW * 32) void iq3w_moe_ls_kernel(const uint8_t* __restrict__ W,
        const uint8_t* const* __restrict__ Wtab, long long w_es, const __hip_bfloat16* __restrict__ x,
        long x_ld, const int32_t* __restrict__ sorted, const int32_t* __restrict__ off, int T, int ne,
        int top_k, int a_sorted, int AR, __hip_bfloat16* __restrict__ y, long y_ld, int N, int K) {
    if (CH::on) r4d_chain_wait();
    extern __shared__ __attribute__((aligned(16))) uint8_t g3_smem[];
    u2* s_grid = (u2*)(void*)g3_smem;                                   /* 256 entries, 2 KB */
    u4* s_x = (u4*)(void*)(g3_smem + 2048);                             /* K / 8 u4 */
    float* sP = (float*)(void*)(g3_smem + 2048 + 2 * K);                /* [2][KW][16] */
    unsigned* s_has = (unsigned*)(void*)((uint8_t*)sP + 2 * KW * 16 * 4);
    int* s_pass = (int*)(s_has + kGwNe / 32);
    int* s_np = s_pass + kGwListMax;
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int c = lane & 15, h = lane >> 4;
    const int kw = iq3w_kw(K);
    const int L = ne < T ? ne : T;
    if (threadIdx.x < 256) {
        const uint32_t g = kIwIq3xxsGrid[threadIdx.x];
        uint32_t w0 = 0, w1 = 0;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint32_t b0 = (g >> (8 * t)) & 255u, b1 = (g >> (8 * (2 + t))) & 255u;
            w0 |= (__float_as_uint((float)b0) >> 16) << (16 * t);
            w1 |= (__float_as_uint((float)b1) >> 16) << (16 * t);
        }
        s_grid[threadIdx.x].x = w0; s_grid[threadIdx.x].y = w1;
    }
    for (int i = threadIdx.x; i < K / 8; i += KW * 32) s_x[i] = ((const u4*)(const void*)x)[i];
    const __hip_bfloat16* xs = (const __hip_bfloat16*)(const void*)s_x;
    for (int wi = wave; wi * 32 < ne; wi += KW) {
        const int e = wi * 32 + lane;
        bool has = false;
        if (e < ne) {
            int a = off[e], b = off[e + 1];
            a = a < 0 ? 0 : (a > T ? T : a);
            b = b < a ? a : (b > T ? T : b);
            has = b > a;
        }
        const unsigned bal = (unsigned)__ballot(has);
        if (lane == 0) s_has[wi] = bal;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int skip = (int)blockIdx.y, k = 0, np = 0;
        for (int wi = 0; wi * 32 < ne && k < L; ++wi)
            for (unsigned m = s_has[wi]; m && k < L; m &= m - 1u) {
                ++k;
                if (skip) { --skip; continue; }
                skip = (int)gridDim.y - 1;
                const int e = wi * 32 + __builtin_ctz(m);
                int r0 = off[e], r1 = off[e + 1];
                r0 = r0 < 0 ? 0 : (r0 > T ? T : r0);
                r1 = r1 < r0 ? r0 : (r1 > T ? T : r1);
                for (int p0 = r0; p0 < r1 && np < kGwListMax; p0 += 16)
                    s_pass[np++] = e | (p0 << 10) | (((r1 - p0 < 16 ? r1 - p0 : 16) - 1) << 20);
            }
        *s_np = np;
    }
    __syncthreads();
    const int np = __builtin_amdgcn_readfirstlane(*s_np);
    int qq = 0;
    for (int tl = 0; tl < kGwI3Tiles; ++tl) {
        const int tile = ((int)blockIdx.x * kGwI3Tiles + tl) * (KW / kw) + wave / kw;
        const bool live = tile * 16 < N;
        const int n0 = (live ? tile : 0) * 16;
        for (int q = 0; q < np; ++q, ++qq) {
            const int pk = __builtin_amdgcn_readfirstlane(s_pass[q]);
            const int e = pk & 1023, p0 = (pk >> 10) & 1023, Mp = (pk >> 20) + 1;
            const uint8_t* we = Wtab ? Wtab[e] : W + (size_t)e * w_es;
            const uint8_t* row = we + (size_t)(n0 + c) * (K >> 8) * 98;
            const v8f acc = iq3w_tile_lds<1, false>(row, s_grid, xs, K, wave % kw, kw, h, false);
            float* P = sP + (qq & 1) * KW * 16;
            if (h == 0) P[wave * 16 + c] = acc[0];
            __syncthreads();
            const int w0 = wave - wave % kw, ln = (int)threadIdx.x - w0 * 32;
            for (int ee = ln; ee < kGwLsRows * 16 && live; ee += kw * 32) {
                const int r = ee >> 4, cc = ee & 15;
                if (r >= Mp) continue;
                float sum = 0.f;
                for (int w = 0; w < kw; ++w) sum += P[(w0 + w) * 16 + cc];
                const int i = p0 + r, flat = sorted[i];
                const int tok = flat < 0 ? -1 : (a_sorted ? i : flat / top_k);
                const bool alive = tok >= 0 && tok < AR;
                y[(size_t)i * y_ld + n0 + cc] = __float2bfloat16(alive ? sum : 0.f);
            }
        }
        if (blockIdx.y == 0 && live && (wave % kw) == 0 && h == 0) {
            int lo0 = __builtin_amdgcn_readfirstlane(off[0]);
            int hi0 = __builtin_amdgcn_readfirstlane(off[ne]);
            lo0 = lo0 < 0 ? 0 : (lo0 > T ? T : lo0);
            hi0 = hi0 < lo0 ? lo0 : (hi0 > T ? T : hi0);
            const __hip_bfloat16 z = __float2bfloat16(0.f);
            for (int r = 0; r < lo0; ++r)
                if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
            for (int r = hi0; r < T; ++r)
                if (sorted[r] < 0) y[(size_t)r * y_ld + n0 + c] = z;
        }
    }
    if (CH::on) r4d_chain_done();
}

/* Rows in passes of 16 (one 16-row token tile a launch): the weight is read once a pass. */
template <typename OT, class CH>
int launch(int ty, const uint8_t* w, const __hip_bfloat16* x, long x_ld, OT* y, long y_ld, int M,
           int N, int K, RadStream s) {
    const int tpb = ty ? 8 / (ty == 2 ? iq3w_kw(K) : iq2w_kw(K)) : 1;
    const dim3 g((unsigned)((N / 16 + tpb - 1) / tpb)), b(KW * 32);
    for (int m0 = 0; m0 < M; m0 += 16) {
        const int Mp = M - m0 < 16 ? M - m0 : 16;
        const __hip_bfloat16* xp = x + (size_t)m0 * x_ld;
        OT* yp = y + (size_t)m0 * y_ld;
        int rc;
#define GW_L(KER, MR) R4D_EMIT(s, (KER<1, MR, OT, CH>), g, b, 0, w, xp, x_ld, yp, y_ld, Mp, N, K)
        if (ty == 1) rc = Mp == 1 ? GW_L(iq2w_kernel, 1) : Mp <= 2 ? GW_L(iq2w_kernel, 2) : Mp <= 4 ? GW_L(iq2w_kernel, 4) : GW_L(iq2w_kernel, 8);
        else if (ty == 2) rc = Mp == 1 ? GW_L(iq3w_kernel, 1) : Mp <= 2 ? GW_L(iq3w_kernel, 2) : Mp <= 4 ? GW_L(iq3w_kernel, 4) : GW_L(iq3w_kernel, 8);
        else     rc = Mp == 1 ? GW_L(q8w_kernel, 1) : Mp <= 2 ? GW_L(q8w_kernel, 2) : Mp <= 4 ? GW_L(q8w_kernel, 4) : GW_L(q8w_kernel, 8);
#undef GW_L
        if (rc != RAD_OK) return rc;
    }
    return RAD_OK;
}
}  // namespace

/* 1 when the shape is not served here (the caller runs its own kernel), else RAD_OK or an error.
 * w_ld: the weight's row bytes, which must be the blocks' (K / qk * block bytes). `chain`: the
 * chained forms (r4d_chain.h). */
extern "C" int r4d_ggml_wmma_gemm(int ty, const void* w, long long w_ld, const void* x, long long x_ld,
                                  void* y, long long y_ld, int f32out, int M, int N, int K, RadStream s,
                                  int chain) {
    if (M < 1 || N < 16 || N % 16 || K < 256) return 1;
    if (ty == 1 ? (K % 256 || w_ld != (long long)(K / 256) * 66)
        : ty == 2 ? (K % 256 || w_ld != (long long)(K / 256) * 98)
                  : (K % 128 || w_ld != (long long)(K / 32) * 34)) return 1;
    if (((uintptr_t)w & 3u) || ((uintptr_t)x & 15u) || (x_ld & 7)) return 1;
    const uint8_t* wb = (const uint8_t*)w;
    const __hip_bfloat16* xb = (const __hip_bfloat16*)x;
#define GW_CH(OT) (chain ? launch<OT, r4dchain>(ty, wb, xb, (long)x_ld, (OT*)y, (long)y_ld, M, N, K, s) \
                        : launch<OT, R4dUnchained>(ty, wb, xb, (long)x_ld, (OT*)y, (long)y_ld, M, N, K, s))
    if (f32out) return GW_CH(float);
    return GW_CH(__hip_bfloat16);
#undef GW_CH
}

/* moe_gemm_ggml over IQ2_XXS experts in the decode band; 1 = not served. W: experts back to back
 * (w_es bytes apart) or, with Wtab, a table of expert pointers. */
extern "C" int r4d_ggml_wmma_moe(const void* W, const void* const* Wtab, long long w_ld, long long w_es,
                                 const void* x, long long x_ld, const int32_t* sorted, const int32_t* off,
                                 int T, int ne, int top_k, int a_sorted, int AR, void* y, long long y_ld,
                                 int N, int K, RadStream s, int chain) {
    if (T < 1 || ne < 1 || ne > kGwNe || AR < 1 || N < 16 || N % 16 || K < 256 || K % 256) return 1;
    if (w_ld != (long long)(K / 256) * 66) return 1;
    if (((uintptr_t)x & 15u) || (x_ld & 7)) return 1;
    const int L = ne < T ? ne : T;
    const int nb = K / 256, tpb = 8 / iq2w_kw(K);
    const unsigned gx = (unsigned)((N / 16 + tpb - 1) / tpb);
    /* A one-token launch (T <= top_k) whose rows hold 9 to 14 blocks takes iq2w_moe_dx_kernel, a
     * wave a block. iq2w_moe_sa_kernel takes rows of at least 4 blocks (3 measured slower) whose
     * passes fit its list (a pass's first row takes 10 bits). Both give the same bytes as the
     * walking kernel. */
    const bool dx = iq2w_kw(K) == 8 && nb > KW && nb <= kGwDxMaxNb && (T <= top_k || AR <= 2) && T <= kGwListMax;
    const bool sa = nb >= 4 && T <= 1023 && L + (T + 15) / 16 + 1 <= kGwListMax;
    /* With fewer rows than experts (T < ne, a decode step) most of the L slots find no expert with
     * rows (one chat on a 156-expert rank of three: 2.2 of 6 live, the other slots' blocks a
     * quarter of the launch's time), so the rows of blocks walk the experts that have rows
     * instead: the same tiles of the same experts, the same bits. The grid keeps 256 blocks where
     * it had them, so a short N still fills the card. T >= ne keeps a slot a block. */
    /* Blocks a launch's gy: when fewer rows than experts, a block walks a share of the live
     * experts. Pick the share that minimizes waves x experts-a-block (cap: blocks a card), so the
     * last partial wave is small and each block's expert count is balanced. */
    const auto pick_gy = [&](unsigned base, unsigned cap) {
        int best = L;
        long long bestc = (long long)1 << 62;
        for (int gy = 1; gy <= L; ++gy) {
            const long long waves = ((long long)base * gy + cap - 1) / cap;
            const long long per = (L + gy - 1) / gy;
            const long long c = waves * per;
            if (c < bestc) { bestc = c; best = gy; }
        }
        return (unsigned)best;
    };
    unsigned gy = (unsigned)L;
    if (T < ne) {
        gy = pick_gy(gx, 96u);
    } else if (sa) {
        /* With T >= ne the slots still outnumber the experts with rows when most slots are other
         * ranks' (whole experts dealt over the ranks: DeepSeek-V4.1 on four, 96 experts and a
         * quarter of T = 6 rows live, 14 to 26 of the 96 at 12 to 30 rows), and a slot a block took
         * 1.45x the walking grid's time at 18 to 30 rows. The host does not know the live count, so
         * the walk serves the whole band its list holds; a launch it cannot hold keeps a slot a
         * block. */
        gy = (gx + 255u) / gx;
        if (gy > (unsigned)L) gy = (unsigned)L;
    }
    const dim3 g(gx, gy), b(KW * 32);
    if (dx) {
        const unsigned dxl = (unsigned)nb * 1024u + 512u;
        const unsigned cap = (65536u / dxl) * 32u;
        const dim3 gd(gx, T < ne ? pick_gy(gx, cap) : gy);
        const dim3 bd(nb * 32);
#define GW_MOE_DX(CH) R4D_EMIT(s, iq2w_moe_dx_kernel<CH>, gd, bd, nb * 1024u + 512u, (const uint8_t*)W, (const uint8_t* const*)Wtab, w_es, \
                              (const __hip_bfloat16*)x, (long)x_ld, sorted, off, T, ne, top_k, a_sorted, AR,      \
                              (__hip_bfloat16*)y, (long)y_ld, N, K)
        return chain ? GW_MOE_DX(r4dchain) : GW_MOE_DX(R4dUnchained);
#undef GW_MOE_DX
    }
    /* iq2w_moe_sa_kernel on either grid: its first thread lists the passes of the experts the
     * block takes, one slot's or the live ones a walking block visits, in the walking kernel's
     * order. One token's gate_up gains most: iq2w_moe_ls_kernel is faster walking the live experts
     * than on a slot a block, where most blocks find no expert with rows. The SA form measured
     * slower at DeepSeek's 52-row decode, so it is held off until that is understood. */
    constexpr bool kGwSa = false;
    if (sa) {
        /* One token's rows (one x row): iq2w_moe_ls_kernel, the same bytes. */
        if (AR == 1 && T <= kGwLsRows && K <= kGwLsMaxK) {
            const unsigned glx = (gx + kGwLsTiles - 1) / kGwLsTiles;
            const dim3 gl(glx, T < ne ? pick_gy(glx, 96u) : gy);
#define GW_MOE_LS(CH) R4D_EMIT(s, iq2w_moe_ls_kernel<CH>, gl, b, 0, (const uint8_t*)W, (const uint8_t* const*)Wtab, w_es, \
                              (const __hip_bfloat16*)x, (long)x_ld, sorted, off, T, ne, top_k, a_sorted, AR,      \
                              (__hip_bfloat16*)y, (long)y_ld, N, K)
            return chain ? GW_MOE_LS(r4dchain) : GW_MOE_LS(R4dUnchained);
#undef GW_MOE_LS
        }
        if (kGwSa) {
#define GW_MOE_SA(CH) R4D_EMIT(s, iq2w_moe_sa_kernel<CH>, g, b, 0, (const uint8_t*)W, (const uint8_t* const*)Wtab, w_es, \
                              (const __hip_bfloat16*)x, (long)x_ld, sorted, off, T, ne, top_k, a_sorted, AR,      \
                              (__hip_bfloat16*)y, (long)y_ld, N, K)
        return chain ? GW_MOE_SA(r4dchain) : GW_MOE_SA(R4dUnchained);
#undef GW_MOE_SA
        }
    }
#define GW_MOE(CH) R4D_EMIT(s, iq2w_moe_kernel<CH>, g, b, 0, (const uint8_t*)W, (const uint8_t* const*)Wtab, w_es, \
                           (const __hip_bfloat16*)x, (long)x_ld, sorted, off, T, ne, top_k, a_sorted, AR,     \
                           (__hip_bfloat16*)y, (long)y_ld, N, K)
    return chain ? GW_MOE(r4dchain) : GW_MOE(R4dUnchained);
#undef GW_MOE
}

/* moe_gemm_ggml over IQ3_XXS experts in the decode band (one token's rows, K <= 5120); 1 = not
 * served. The same tile code as r4d_ggml_wmma_gemm's IQ3 band, so a row's bits match it. */
extern "C" int r4d_ggml_wmma_moe_iq3(const void* W, const void* const* Wtab, long long w_ld, long long w_es,
                                     const void* x, long long x_ld, const int32_t* sorted, const int32_t* off,
                                     int T, int ne, int top_k, int a_sorted, int AR, void* y, long long y_ld,
                                     int N, int K, RadStream s, int chain) {
    if (T < 1 || ne < 1 || ne > kGwNe || AR != 1 || N < 16 || N % 16 || K < 256 || K % 256 || K > kGwLsMaxK) return 1;
    if (T > kGwLsRows || w_ld != (long long)(K / 256) * 98) return 1;
    if (((uintptr_t)x & 15u) || (x_ld & 7)) return 1;
    const int L = ne < T ? ne : T;
    const unsigned lds = (unsigned)((2048 + 2 * K + 2 * KW * 16 * 4 + kGwNe / 32 * 4 + kGwListMax * 4 + 4 + 15) / 16 * 16);
    const int tpb = 8 / iq3w_kw(K);
    const unsigned gx = (unsigned)((N / 16 + tpb - 1) / tpb);
    const unsigned glx = (gx + kGwI3Tiles - 1) / kGwI3Tiles;
    unsigned gy = (unsigned)L;
    if (T < ne) {
        const unsigned cap = (65536u / lds) * 32u;
        int best = L;
        long long bestc = (long long)1 << 62;
        for (int g = 1; g <= L; ++g) {
            const long long waves = ((long long)glx * g + cap - 1) / cap;
            const long long per = (L + g - 1) / g;
            const long long c = waves * per;
            if (c < bestc) { bestc = c; best = g; }
        }
        gy = (unsigned)best;
    }
    const dim3 gl(glx, gy), b(KW * 32);
#define GW_MOE_I3(CH) R4D_EMIT(s, iq3w_moe_ls_kernel<CH>, gl, b, lds, (const uint8_t*)W, (const uint8_t* const*)Wtab, w_es, \
                              (const __hip_bfloat16*)x, (long)x_ld, sorted, off, T, ne, top_k, a_sorted, AR,      \
                              (__hip_bfloat16*)y, (long)y_ld, N, K)
    return chain ? GW_MOE_I3(r4dchain) : GW_MOE_I3(R4dUnchained);
#undef GW_MOE_I3
}
