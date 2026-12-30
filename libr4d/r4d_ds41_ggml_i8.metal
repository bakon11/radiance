#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

constant uint kIq2xxsGrid[512] = {
    0x08080808u, 0x08080808u, 0x0808082bu, 0x08080808u, 0x08081919u, 0x08080808u, 0x08082b08u, 0x08080808u, 0x08082b2bu, 0x08080808u, 0x08190819u, 0x08080808u, 0x08191908u, 0x08080808u, 0x082b0808u, 0x08080808u,
    0x082b082bu, 0x08080808u, 0x082b2b08u, 0x08080808u, 0x082b2b2bu, 0x08080808u, 0x19080819u, 0x08080808u, 0x19081908u, 0x08080808u, 0x19190808u, 0x08080808u, 0x19192b08u, 0x08080808u, 0x192b0819u, 0x08080808u,
    0x192b1908u, 0x08080808u, 0x2b080808u, 0x08080808u, 0x2b08082bu, 0x08080808u, 0x2b082b2bu, 0x08080808u, 0x2b2b082bu, 0x08080808u, 0x08080819u, 0x08080819u, 0x08081908u, 0x08080819u, 0x08190808u, 0x08080819u,
    0x08191919u, 0x08080819u, 0x19080808u, 0x08080819u, 0x2b081908u, 0x08080819u, 0x2b192b08u, 0x08080819u, 0x08080808u, 0x0808082bu, 0x0808082bu, 0x0808082bu, 0x082b082bu, 0x0808082bu, 0x2b08082bu, 0x0808082bu,
    0x08080819u, 0x08081908u, 0x08081908u, 0x08081908u, 0x08190808u, 0x08081908u, 0x082b0819u, 0x08081908u, 0x082b1908u, 0x08081908u, 0x19080808u, 0x08081908u, 0x1908082bu, 0x08081908u, 0x19082b08u, 0x08081908u,
    0x192b0808u, 0x08081908u, 0x2b080819u, 0x08081908u, 0x2b081908u, 0x08081908u, 0x2b190808u, 0x08081908u, 0x2b2b1908u, 0x08081908u, 0x08080808u, 0x08081919u, 0x0808082bu, 0x08081919u, 0x08082b08u, 0x08081919u,
    0x082b0808u, 0x08081919u, 0x1908192bu, 0x08081919u, 0x192b2b19u, 0x08081919u, 0x2b080808u, 0x08081919u, 0x2b190819u, 0x08081919u, 0x08082b19u, 0x0808192bu, 0x08190808u, 0x0808192bu, 0x19080808u, 0x0808192bu,
    0x2b081908u, 0x0808192bu, 0x2b2b1908u, 0x0808192bu, 0x08080808u, 0x08082b08u, 0x08081919u, 0x08082b08u, 0x08082b08u, 0x08082b08u, 0x08191908u, 0x08082b08u, 0x082b2b08u, 0x08082b08u, 0x19080819u, 0x08082b08u,
    0x19081908u, 0x08082b08u, 0x19190808u, 0x08082b08u, 0x1919082bu, 0x08082b08u, 0x2b082b08u, 0x08082b08u, 0x08081908u, 0x08082b19u, 0x19080808u, 0x08082b19u, 0x0808082bu, 0x08082b2bu, 0x08191908u, 0x08082b2bu,
    0x08080819u, 0x08190808u, 0x08081908u, 0x08190808u, 0x08190808u, 0x08190808u, 0x082b0819u, 0x08190808u, 0x19080808u, 0x08190808u, 0x192b0808u, 0x08190808u, 0x2b081908u, 0x08190808u, 0x2b190808u, 0x08190808u,
    0x2b191919u, 0x08190808u, 0x08080808u, 0x08190819u, 0x08082b08u, 0x08190819u, 0x082b0808u, 0x08190819u, 0x19190808u, 0x08190819u, 0x19192b2bu, 0x08190819u, 0x2b080808u, 0x08190819u, 0x082b1908u, 0x0819082bu,
    0x19081919u, 0x0819082bu, 0x08080808u, 0x08191908u, 0x08082b08u, 0x08191908u, 0x082b0808u, 0x08191908u, 0x082b1919u, 0x08191908u, 0x19082b19u, 0x08191908u, 0x2b080808u, 0x08191908u, 0x08192b08u, 0x08191919u,
    0x192b082bu, 0x08191919u, 0x08080808u, 0x0819192bu, 0x0819192bu, 0x0819192bu, 0x08080819u, 0x08192b08u, 0x08081908u, 0x08192b08u, 0x08190808u, 0x08192b08u, 0x19080808u, 0x08192b08u, 0x2b080819u, 0x08192b08u,
    0x08080808u, 0x08192b19u, 0x08081919u, 0x08192b19u, 0x2b2b0808u, 0x08192b19u, 0x19190819u, 0x08192b2bu, 0x08080808u, 0x082b0808u, 0x0808082bu, 0x082b0808u, 0x08082b2bu, 0x082b0808u, 0x19081908u, 0x082b0808u,
    0x192b0819u, 0x082b0808u, 0x2b080808u, 0x082b0808u, 0x2b08082bu, 0x082b0808u, 0x082b2b19u, 0x082b0819u, 0x19082b08u, 0x082b0819u, 0x08080808u, 0x082b082bu, 0x0808082bu, 0x082b082bu, 0x08080819u, 0x082b1908u,
    0x08081908u, 0x082b1908u, 0x08190808u, 0x082b1908u, 0x19080808u, 0x082b1908u, 0x1919192bu, 0x082b1908u, 0x08080808u, 0x082b1919u, 0x19080819u, 0x082b1919u, 0x192b1908u, 0x082b1919u, 0x2b190808u, 0x082b192bu,
    0x08082b08u, 0x082b2b08u, 0x082b0808u, 0x082b2b08u, 0x2b191908u, 0x082b2b08u, 0x19081908u, 0x082b2b2bu, 0x08080819u, 0x19080808u, 0x08081908u, 0x19080808u, 0x08190808u, 0x19080808u, 0x08192b08u, 0x19080808u,
    0x082b0819u, 0x19080808u, 0x082b1908u, 0x19080808u, 0x19080808u, 0x19080808u, 0x19082b08u, 0x19080808u, 0x1919192bu, 0x19080808u, 0x192b0808u, 0x19080808u, 0x2b080819u, 0x19080808u, 0x2b081908u, 0x19080808u,
    0x2b190808u, 0x19080808u, 0x08080808u, 0x19080819u, 0x082b0808u, 0x19080819u, 0x192b0819u, 0x19080819u, 0x2b080808u, 0x19080819u, 0x2b081919u, 0x19080819u, 0x08080819u, 0x1908082bu, 0x08190808u, 0x1908082bu,
    0x19082b08u, 0x1908082bu, 0x1919192bu, 0x1908082bu, 0x192b2b08u, 0x1908082bu, 0x08080808u, 0x19081908u, 0x08082b08u, 0x19081908u, 0x082b0808u, 0x19081908u, 0x2b080808u, 0x19081908u, 0x2b192b19u, 0x19081908u,
    0x0819082bu, 0x19081919u, 0x082b1908u, 0x19081919u, 0x08080808u, 0x1908192bu, 0x08080819u, 0x19082b08u, 0x08081908u, 0x19082b08u, 0x08190808u, 0x19082b08u, 0x19080808u, 0x19082b08u, 0x19081919u, 0x19082b08u,
    0x08080808u, 0x19082b19u, 0x19192b08u, 0x19082b19u, 0x192b0819u, 0x19082b19u, 0x2b08082bu, 0x19082b19u, 0x19081919u, 0x19082b2bu, 0x2b190808u, 0x19082b2bu, 0x08080808u, 0x19190808u, 0x08082b08u, 0x19190808u,
    0x08190819u, 0x19190808u, 0x08192b19u, 0x19190808u, 0x082b0808u, 0x19190808u, 0x2b080808u, 0x19190808u, 0x2b082b08u, 0x19190808u, 0x08081908u, 0x19190819u, 0x1908082bu, 0x19190819u, 0x2b2b1908u, 0x19190819u,
    0x2b190819u, 0x1919082bu, 0x2b190808u, 0x19191908u, 0x2b19082bu, 0x19191908u, 0x08082b2bu, 0x19191919u, 0x08080819u, 0x1919192bu, 0x19191908u, 0x1919192bu, 0x08080808u, 0x19192b08u, 0x08190819u, 0x19192b08u,
    0x08192b19u, 0x19192b08u, 0x192b1908u, 0x19192b08u, 0x19080808u, 0x19192b19u, 0x08082b08u, 0x19192b2bu, 0x08081908u, 0x192b0808u, 0x08190808u, 0x192b0808u, 0x19080808u, 0x192b0808u, 0x192b2b08u, 0x192b0808u,
    0x08080808u, 0x192b0819u, 0x19191919u, 0x192b0819u, 0x08192b08u, 0x192b082bu, 0x192b0808u, 0x192b082bu, 0x08080808u, 0x192b1908u, 0x08081919u, 0x192b1908u, 0x08190808u, 0x192b1919u, 0x0819082bu, 0x192b1919u,
    0x2b081908u, 0x192b1919u, 0x1908082bu, 0x192b2b08u, 0x08080808u, 0x2b080808u, 0x0808082bu, 0x2b080808u, 0x08082b2bu, 0x2b080808u, 0x19080819u, 0x2b080808u, 0x2b08082bu, 0x2b080808u, 0x08081908u, 0x2b080819u,
    0x08192b08u, 0x2b080819u, 0x19080808u, 0x2b080819u, 0x08190819u, 0x2b08082bu, 0x08080819u, 0x2b081908u, 0x08081908u, 0x2b081908u, 0x08190808u, 0x2b081908u, 0x08191919u, 0x2b081908u, 0x19080808u, 0x2b081908u,
    0x192b0808u, 0x2b081908u, 0x08080808u, 0x2b081919u, 0x1908192bu, 0x2b081919u, 0x2b191908u, 0x2b081919u, 0x08082b19u, 0x2b08192bu, 0x19080808u, 0x2b08192bu, 0x192b0808u, 0x2b08192bu, 0x0808082bu, 0x2b082b08u,
    0x08081908u, 0x2b082b19u, 0x08190819u, 0x2b082b2bu, 0x08081908u, 0x2b190808u, 0x08190808u, 0x2b190808u, 0x082b1908u, 0x2b190808u, 0x19080808u, 0x2b190808u, 0x2b2b0819u, 0x2b190808u, 0x0819192bu, 0x2b190819u,
    0x2b080808u, 0x2b190819u, 0x19081919u, 0x2b19082bu, 0x08080808u, 0x2b191908u, 0x082b082bu, 0x2b191908u, 0x19081908u, 0x2b191908u, 0x19190819u, 0x2b191919u, 0x2b080819u, 0x2b192b08u, 0x082b0808u, 0x2b192b19u,
    0x0808082bu, 0x2b2b0808u, 0x19190808u, 0x2b2b0808u, 0x2b081919u, 0x2b2b0808u, 0x08082b19u, 0x2b2b0819u, 0x08080808u, 0x2b2b082bu, 0x08192b08u, 0x2b2b1908u, 0x19190808u, 0x2b2b2b08u, 0x08081908u, 0x2b2b2b19u,
};
constant uint kIq3xxsGrid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u, 0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u, 0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu, 0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u, 0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu, 0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu, 0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u, 0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu, 0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u, 0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu, 0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u, 0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u, 0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu, 0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu, 0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u, 0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu, 0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};
struct GgMoeArgs { long x_ld; long w_ld; long w_es; long y_ld; long M; long N; long K;
                   long ne; long top_k; long a_sorted; long AR; long type; long table;
                   long nslots; };
struct GgEmbedArgs { long w_ld; long x_ld; long E; long V; long M; long voff; long type; long mult_bits; };

/* Block and field offsets are 2-byte aligned: read 16 bits at a time, not bytes. */
static inline uint gg_ld16(const device uchar* p) {
    return (uint)*(const device ushort*)p;
}
static inline uint gg_ld32(const device uchar* p) {
    const device ushort* q = (const device ushort*)p;
    return (uint)q[0] | ((uint)q[1] << 16);
}
static inline uint gg_byte(uint w, int i) { return (w >> (8 * i)) & 0xffu; }
static inline int gg_sbyte(uint w, int i) {
    uint b = (w >> (8 * i)) & 0xffu;
    return (b & 0x80u) ? (int)(b | 0xffffff00u) : (int)b;
}

/* IEEE half -> float exactly, as lq::ggml::f16_to_f32 (subnormals, infinities, NaN). */
static inline float gg_h2f(uint h) {
    const uint s = (h & 0x8000u) << 16;
    const uint e = (h >> 10) & 0x1fu;
    const uint m = h & 0x3ffu;
    const float sub = as_type<float>(as_type<uint>((float)m * 0x1p-24f) | s);
    const uint nb = e == 0x1fu ? (s | 0x7f800000u | (m << 13))
                                : (s | ((e + 112u) << 23) | (m << 13));
    return e == 0u ? sub : as_type<float>(nb);
}

/* Rounded once to bf16 as bf16_hi_rne_nan: RNE with NaN kept quiet. */
static inline ushort gg_bf16(float v) {
    const uint u = as_type<uint>(v);
    const uint r = u + 0x7fffu + ((u >> 16) & 1u);
    const uint is_nan = ((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x7fffffu) != 0u);
    return (ushort)((is_nan ? (u | 0x400000u) : r) >> 16);
}
static inline float gg_bf2f(ushort b) { return as_type<float>((uint)b << 16); }
static inline int gg_tile_min(int a, int b) { return a < b ? a : b; }

constant uint2 kSign8[256] = {
    {0x00000000u, 0x00000000u}, {0x000000ffu, 0x00000000u}, {0x0000ff00u, 0x00000000u}, {0x0000ffffu, 0x00000000u},
    {0x00ff0000u, 0x00000000u}, {0x00ff00ffu, 0x00000000u}, {0x00ffff00u, 0x00000000u}, {0x00ffffffu, 0x00000000u},
    {0xff000000u, 0x00000000u}, {0xff0000ffu, 0x00000000u}, {0xff00ff00u, 0x00000000u}, {0xff00ffffu, 0x00000000u},
    {0xffff0000u, 0x00000000u}, {0xffff00ffu, 0x00000000u}, {0xffffff00u, 0x00000000u}, {0xffffffffu, 0x00000000u},
    {0x00000000u, 0x000000ffu}, {0x000000ffu, 0x000000ffu}, {0x0000ff00u, 0x000000ffu}, {0x0000ffffu, 0x000000ffu},
    {0x00ff0000u, 0x000000ffu}, {0x00ff00ffu, 0x000000ffu}, {0x00ffff00u, 0x000000ffu}, {0x00ffffffu, 0x000000ffu},
    {0xff000000u, 0x000000ffu}, {0xff0000ffu, 0x000000ffu}, {0xff00ff00u, 0x000000ffu}, {0xff00ffffu, 0x000000ffu},
    {0xffff0000u, 0x000000ffu}, {0xffff00ffu, 0x000000ffu}, {0xffffff00u, 0x000000ffu}, {0xffffffffu, 0x000000ffu},
    {0x00000000u, 0x0000ff00u}, {0x000000ffu, 0x0000ff00u}, {0x0000ff00u, 0x0000ff00u}, {0x0000ffffu, 0x0000ff00u},
    {0x00ff0000u, 0x0000ff00u}, {0x00ff00ffu, 0x0000ff00u}, {0x00ffff00u, 0x0000ff00u}, {0x00ffffffu, 0x0000ff00u},
    {0xff000000u, 0x0000ff00u}, {0xff0000ffu, 0x0000ff00u}, {0xff00ff00u, 0x0000ff00u}, {0xff00ffffu, 0x0000ff00u},
    {0xffff0000u, 0x0000ff00u}, {0xffff00ffu, 0x0000ff00u}, {0xffffff00u, 0x0000ff00u}, {0xffffffffu, 0x0000ff00u},
    {0x00000000u, 0x0000ffffu}, {0x000000ffu, 0x0000ffffu}, {0x0000ff00u, 0x0000ffffu}, {0x0000ffffu, 0x0000ffffu},
    {0x00ff0000u, 0x0000ffffu}, {0x00ff00ffu, 0x0000ffffu}, {0x00ffff00u, 0x0000ffffu}, {0x00ffffffu, 0x0000ffffu},
    {0xff000000u, 0x0000ffffu}, {0xff0000ffu, 0x0000ffffu}, {0xff00ff00u, 0x0000ffffu}, {0xff00ffffu, 0x0000ffffu},
    {0xffff0000u, 0x0000ffffu}, {0xffff00ffu, 0x0000ffffu}, {0xffffff00u, 0x0000ffffu}, {0xffffffffu, 0x0000ffffu},
    {0x00000000u, 0x00ff0000u}, {0x000000ffu, 0x00ff0000u}, {0x0000ff00u, 0x00ff0000u}, {0x0000ffffu, 0x00ff0000u},
    {0x00ff0000u, 0x00ff0000u}, {0x00ff00ffu, 0x00ff0000u}, {0x00ffff00u, 0x00ff0000u}, {0x00ffffffu, 0x00ff0000u},
    {0xff000000u, 0x00ff0000u}, {0xff0000ffu, 0x00ff0000u}, {0xff00ff00u, 0x00ff0000u}, {0xff00ffffu, 0x00ff0000u},
    {0xffff0000u, 0x00ff0000u}, {0xffff00ffu, 0x00ff0000u}, {0xffffff00u, 0x00ff0000u}, {0xffffffffu, 0x00ff0000u},
    {0x00000000u, 0x00ff00ffu}, {0x000000ffu, 0x00ff00ffu}, {0x0000ff00u, 0x00ff00ffu}, {0x0000ffffu, 0x00ff00ffu},
    {0x00ff0000u, 0x00ff00ffu}, {0x00ff00ffu, 0x00ff00ffu}, {0x00ffff00u, 0x00ff00ffu}, {0x00ffffffu, 0x00ff00ffu},
    {0xff000000u, 0x00ff00ffu}, {0xff0000ffu, 0x00ff00ffu}, {0xff00ff00u, 0x00ff00ffu}, {0xff00ffffu, 0x00ff00ffu},
    {0xffff0000u, 0x00ff00ffu}, {0xffff00ffu, 0x00ff00ffu}, {0xffffff00u, 0x00ff00ffu}, {0xffffffffu, 0x00ff00ffu},
    {0x00000000u, 0x00ffff00u}, {0x000000ffu, 0x00ffff00u}, {0x0000ff00u, 0x00ffff00u}, {0x0000ffffu, 0x00ffff00u},
    {0x00ff0000u, 0x00ffff00u}, {0x00ff00ffu, 0x00ffff00u}, {0x00ffff00u, 0x00ffff00u}, {0x00ffffffu, 0x00ffff00u},
    {0xff000000u, 0x00ffff00u}, {0xff0000ffu, 0x00ffff00u}, {0xff00ff00u, 0x00ffff00u}, {0xff00ffffu, 0x00ffff00u},
    {0xffff0000u, 0x00ffff00u}, {0xffff00ffu, 0x00ffff00u}, {0xffffff00u, 0x00ffff00u}, {0xffffffffu, 0x00ffff00u},
    {0x00000000u, 0x00ffffffu}, {0x000000ffu, 0x00ffffffu}, {0x0000ff00u, 0x00ffffffu}, {0x0000ffffu, 0x00ffffffu},
    {0x00ff0000u, 0x00ffffffu}, {0x00ff00ffu, 0x00ffffffu}, {0x00ffff00u, 0x00ffffffu}, {0x00ffffffu, 0x00ffffffu},
    {0xff000000u, 0x00ffffffu}, {0xff0000ffu, 0x00ffffffu}, {0xff00ff00u, 0x00ffffffu}, {0xff00ffffu, 0x00ffffffu},
    {0xffff0000u, 0x00ffffffu}, {0xffff00ffu, 0x00ffffffu}, {0xffffff00u, 0x00ffffffu}, {0xffffffffu, 0x00ffffffu},
    {0x00000000u, 0xff000000u}, {0x000000ffu, 0xff000000u}, {0x0000ff00u, 0xff000000u}, {0x0000ffffu, 0xff000000u},
    {0x00ff0000u, 0xff000000u}, {0x00ff00ffu, 0xff000000u}, {0x00ffff00u, 0xff000000u}, {0x00ffffffu, 0xff000000u},
    {0xff000000u, 0xff000000u}, {0xff0000ffu, 0xff000000u}, {0xff00ff00u, 0xff000000u}, {0xff00ffffu, 0xff000000u},
    {0xffff0000u, 0xff000000u}, {0xffff00ffu, 0xff000000u}, {0xffffff00u, 0xff000000u}, {0xffffffffu, 0xff000000u},
    {0x00000000u, 0xff0000ffu}, {0x000000ffu, 0xff0000ffu}, {0x0000ff00u, 0xff0000ffu}, {0x0000ffffu, 0xff0000ffu},
    {0x00ff0000u, 0xff0000ffu}, {0x00ff00ffu, 0xff0000ffu}, {0x00ffff00u, 0xff0000ffu}, {0x00ffffffu, 0xff0000ffu},
    {0xff000000u, 0xff0000ffu}, {0xff0000ffu, 0xff0000ffu}, {0xff00ff00u, 0xff0000ffu}, {0xff00ffffu, 0xff0000ffu},
    {0xffff0000u, 0xff0000ffu}, {0xffff00ffu, 0xff0000ffu}, {0xffffff00u, 0xff0000ffu}, {0xffffffffu, 0xff0000ffu},
    {0x00000000u, 0xff00ff00u}, {0x000000ffu, 0xff00ff00u}, {0x0000ff00u, 0xff00ff00u}, {0x0000ffffu, 0xff00ff00u},
    {0x00ff0000u, 0xff00ff00u}, {0x00ff00ffu, 0xff00ff00u}, {0x00ffff00u, 0xff00ff00u}, {0x00ffffffu, 0xff00ff00u},
    {0xff000000u, 0xff00ff00u}, {0xff0000ffu, 0xff00ff00u}, {0xff00ff00u, 0xff00ff00u}, {0xff00ffffu, 0xff00ff00u},
    {0xffff0000u, 0xff00ff00u}, {0xffff00ffu, 0xff00ff00u}, {0xffffff00u, 0xff00ff00u}, {0xffffffffu, 0xff00ff00u},
    {0x00000000u, 0xff00ffffu}, {0x000000ffu, 0xff00ffffu}, {0x0000ff00u, 0xff00ffffu}, {0x0000ffffu, 0xff00ffffu},
    {0x00ff0000u, 0xff00ffffu}, {0x00ff00ffu, 0xff00ffffu}, {0x00ffff00u, 0xff00ffffu}, {0x00ffffffu, 0xff00ffffu},
    {0xff000000u, 0xff00ffffu}, {0xff0000ffu, 0xff00ffffu}, {0xff00ff00u, 0xff00ffffu}, {0xff00ffffu, 0xff00ffffu},
    {0xffff0000u, 0xff00ffffu}, {0xffff00ffu, 0xff00ffffu}, {0xffffff00u, 0xff00ffffu}, {0xffffffffu, 0xff00ffffu},
    {0x00000000u, 0xffff0000u}, {0x000000ffu, 0xffff0000u}, {0x0000ff00u, 0xffff0000u}, {0x0000ffffu, 0xffff0000u},
    {0x00ff0000u, 0xffff0000u}, {0x00ff00ffu, 0xffff0000u}, {0x00ffff00u, 0xffff0000u}, {0x00ffffffu, 0xffff0000u},
    {0xff000000u, 0xffff0000u}, {0xff0000ffu, 0xffff0000u}, {0xff00ff00u, 0xffff0000u}, {0xff00ffffu, 0xffff0000u},
    {0xffff0000u, 0xffff0000u}, {0xffff00ffu, 0xffff0000u}, {0xffffff00u, 0xffff0000u}, {0xffffffffu, 0xffff0000u},
    {0x00000000u, 0xffff00ffu}, {0x000000ffu, 0xffff00ffu}, {0x0000ff00u, 0xffff00ffu}, {0x0000ffffu, 0xffff00ffu},
    {0x00ff0000u, 0xffff00ffu}, {0x00ff00ffu, 0xffff00ffu}, {0x00ffff00u, 0xffff00ffu}, {0x00ffffffu, 0xffff00ffu},
    {0xff000000u, 0xffff00ffu}, {0xff0000ffu, 0xffff00ffu}, {0xff00ff00u, 0xffff00ffu}, {0xff00ffffu, 0xffff00ffu},
    {0xffff0000u, 0xffff00ffu}, {0xffff00ffu, 0xffff00ffu}, {0xffffff00u, 0xffff00ffu}, {0xffffffffu, 0xffff00ffu},
    {0x00000000u, 0xffffff00u}, {0x000000ffu, 0xffffff00u}, {0x0000ff00u, 0xffffff00u}, {0x0000ffffu, 0xffffff00u},
    {0x00ff0000u, 0xffffff00u}, {0x00ff00ffu, 0xffffff00u}, {0x00ffff00u, 0xffffff00u}, {0x00ffffffu, 0xffffff00u},
    {0xff000000u, 0xffffff00u}, {0xff0000ffu, 0xffffff00u}, {0xff00ff00u, 0xffffff00u}, {0xff00ffffu, 0xffffff00u},
    {0xffff0000u, 0xffffff00u}, {0xffff00ffu, 0xffffff00u}, {0xffffff00u, 0xffffff00u}, {0xffffffffu, 0xffffff00u},
    {0x00000000u, 0xffffffffu}, {0x000000ffu, 0xffffffffu}, {0x0000ff00u, 0xffffffffu}, {0x0000ffffu, 0xffffffffu},
    {0x00ff0000u, 0xffffffffu}, {0x00ff00ffu, 0xffffffffu}, {0x00ffff00u, 0xffffffffu}, {0x00ffffffu, 0xffffffffu},
    {0xff000000u, 0xffffffffu}, {0xff0000ffu, 0xffffffffu}, {0xff00ff00u, 0xffffffffu}, {0xff00ffffu, 0xffffffffu},
    {0xffff0000u, 0xffffffffu}, {0xffff00ffu, 0xffffffffu}, {0xffffff00u, 0xffffffffu}, {0xffffffffu, 0xffffffffu},

};
constant uchar kParity128[128] = {
    0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0,
    1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1,
    1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1,
    0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0,
    1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1,
    0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0,
    0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0,
    1, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1,
};

template <int T>
static inline void gg_w_grp_i8(const thread uint* raw, threadgroup signed char* dst, int G) {
    if constexpr (T == 4) {
        const uint r1 = raw[1], r2 = raw[2];
        const uint gi = gg_byte(r1, G);
        const uint sx = (r2 >> (7 * G)) & 127u;
        const uint sg = sx | ((uint)kParity128[sx] << 7);
        const uint2 gb = *(const constant uint2*)(kIq2xxsGrid + 2 * gi);
        const uint2 m = kSign8[sg];
        const uint2 v = { (gb.x ^ m.x) + (m.x & 0x01010101u),
                          (gb.y ^ m.y) + (m.y & 0x01010101u) };
        *(threadgroup uint2*)(dst + 8 * G) = v;
    } else {
        const uint aux = raw[3];
        const uint cw = raw[1 + (G >> 1)];
        const uint gi0 = gg_byte(cw, 2 * (G & 1)), gi1 = gg_byte(cw, 2 * (G & 1) + 1);
        const uint sx = (aux >> (7 * G)) & 127u;
        const uint sg = sx | ((uint)kParity128[sx] << 7);
        const uint2 gb = { kIq3xxsGrid[gi0], kIq3xxsGrid[gi1] };
        const uint2 m = kSign8[sg];
        const uint2 v = { (gb.x ^ m.x) + (m.x & 0x01010101u),
                          (gb.y ^ m.y) + (m.y & 0x01010101u) };
        *(threadgroup uint2*)(dst + 8 * G) = v;
    }
}

/* Two consecutive 32-K units of one GGUF block: load d once, 16 contiguous scale/grid bytes. */
template <int T>
static inline void gg_w_tile_i8_2u(const device uchar* blk, int u0, threadgroup signed char* dst,
                                   threadgroup float* wsc) {
    const uint d = gg_ld16(blk);
    for (int du = 0; du < 2; ++du) {
        const int u = u0 + du;
        uint raw[4];
        if constexpr (T == 4) {
            raw[1] = gg_ld32(blk + 2 + 8 * u);
            raw[2] = gg_ld32(blk + 6 + 8 * u);
            raw[0] = d;
        } else {
            raw[1] = gg_ld32(blk + 2 + 8 * u);
            raw[2] = gg_ld32(blk + 6 + 8 * u);
            raw[3] = gg_ld32(blk + 66 + 4 * u);
            raw[0] = d;
        }
        float db;
        if constexpr (T == 4) db = gg_h2f(raw[0]) * (0.5f + (float)(raw[2] >> 28)) * 0.25f;
        else db = gg_h2f(raw[0]) * (0.5f + (float)(raw[3] >> 28)) * 0.5f;
        threadgroup signed char* d2 = dst + 32 * du;
        gg_w_grp_i8<T>(raw, d2, 0);
        gg_w_grp_i8<T>(raw, d2, 1);
        gg_w_grp_i8<T>(raw, d2, 2);
        gg_w_grp_i8<T>(raw, d2, 3);
        wsc[du * 128] = db;
    }
}

/* Slice 131: parity-folded sign table for iq2/iq3 (bit0..6 = signs; 8th = even-parity sign,
 * folded into kSign7P so the per-unit decode drops the parity load/shift/or). */
constant uint2 kSign7P[128] = {
    {0x00000000u, 0x00000000u}, {0x000000ffu, 0xff000000u}, {0x0000ff00u, 0xff000000u}, {0x0000ffffu, 0x00000000u},
    {0x00ff0000u, 0xff000000u}, {0x00ff00ffu, 0x00000000u}, {0x00ffff00u, 0x00000000u}, {0x00ffffffu, 0xff000000u},
    {0xff000000u, 0xff000000u}, {0xff0000ffu, 0x00000000u}, {0xff00ff00u, 0x00000000u}, {0xff00ffffu, 0xff000000u},
    {0xffff0000u, 0x00000000u}, {0xffff00ffu, 0xff000000u}, {0xffffff00u, 0xff000000u}, {0xffffffffu, 0x00000000u},
    {0x00000000u, 0xff0000ffu}, {0x000000ffu, 0x000000ffu}, {0x0000ff00u, 0x000000ffu}, {0x0000ffffu, 0xff0000ffu},
    {0x00ff0000u, 0x000000ffu}, {0x00ff00ffu, 0xff0000ffu}, {0x00ffff00u, 0xff0000ffu}, {0x00ffffffu, 0x000000ffu},
    {0xff000000u, 0x000000ffu}, {0xff0000ffu, 0xff0000ffu}, {0xff00ff00u, 0xff0000ffu}, {0xff00ffffu, 0x000000ffu},
    {0xffff0000u, 0xff0000ffu}, {0xffff00ffu, 0x000000ffu}, {0xffffff00u, 0x000000ffu}, {0xffffffffu, 0xff0000ffu},
    {0x00000000u, 0xff00ff00u}, {0x000000ffu, 0x0000ff00u}, {0x0000ff00u, 0x0000ff00u}, {0x0000ffffu, 0xff00ff00u},
    {0x00ff0000u, 0x0000ff00u}, {0x00ff00ffu, 0xff00ff00u}, {0x00ffff00u, 0xff00ff00u}, {0x00ffffffu, 0x0000ff00u},
    {0xff000000u, 0x0000ff00u}, {0xff0000ffu, 0xff00ff00u}, {0xff00ff00u, 0xff00ff00u}, {0xff00ffffu, 0x0000ff00u},
    {0xffff0000u, 0xff00ff00u}, {0xffff00ffu, 0x0000ff00u}, {0xffffff00u, 0x0000ff00u}, {0xffffffffu, 0xff00ff00u},
    {0x00000000u, 0x0000ffffu}, {0x000000ffu, 0xff00ffffu}, {0x0000ff00u, 0xff00ffffu}, {0x0000ffffu, 0x0000ffffu},
    {0x00ff0000u, 0xff00ffffu}, {0x00ff00ffu, 0x0000ffffu}, {0x00ffff00u, 0x0000ffffu}, {0x00ffffffu, 0xff00ffffu},
    {0xff000000u, 0xff00ffffu}, {0xff0000ffu, 0x0000ffffu}, {0xff00ff00u, 0x0000ffffu}, {0xff00ffffu, 0xff00ffffu},
    {0xffff0000u, 0x0000ffffu}, {0xffff00ffu, 0xff00ffffu}, {0xffffff00u, 0xff00ffffu}, {0xffffffffu, 0x0000ffffu},
    {0x00000000u, 0xffff0000u}, {0x000000ffu, 0x00ff0000u}, {0x0000ff00u, 0x00ff0000u}, {0x0000ffffu, 0xffff0000u},
    {0x00ff0000u, 0x00ff0000u}, {0x00ff00ffu, 0xffff0000u}, {0x00ffff00u, 0xffff0000u}, {0x00ffffffu, 0x00ff0000u},
    {0xff000000u, 0x00ff0000u}, {0xff0000ffu, 0xffff0000u}, {0xff00ff00u, 0xffff0000u}, {0xff00ffffu, 0x00ff0000u},
    {0xffff0000u, 0xffff0000u}, {0xffff00ffu, 0x00ff0000u}, {0xffffff00u, 0x00ff0000u}, {0xffffffffu, 0xffff0000u},
    {0x00000000u, 0x00ff00ffu}, {0x000000ffu, 0xffff00ffu}, {0x0000ff00u, 0xffff00ffu}, {0x0000ffffu, 0x00ff00ffu},
    {0x00ff0000u, 0xffff00ffu}, {0x00ff00ffu, 0x00ff00ffu}, {0x00ffff00u, 0x00ff00ffu}, {0x00ffffffu, 0xffff00ffu},
    {0xff000000u, 0xffff00ffu}, {0xff0000ffu, 0x00ff00ffu}, {0xff00ff00u, 0x00ff00ffu}, {0xff00ffffu, 0xffff00ffu},
    {0xffff0000u, 0x00ff00ffu}, {0xffff00ffu, 0xffff00ffu}, {0xffffff00u, 0xffff00ffu}, {0xffffffffu, 0x00ff00ffu},
    {0x00000000u, 0x00ffff00u}, {0x000000ffu, 0xffffff00u}, {0x0000ff00u, 0xffffff00u}, {0x0000ffffu, 0x00ffff00u},
    {0x00ff0000u, 0xffffff00u}, {0x00ff00ffu, 0x00ffff00u}, {0x00ffff00u, 0x00ffff00u}, {0x00ffffffu, 0xffffff00u},
    {0xff000000u, 0xffffff00u}, {0xff0000ffu, 0x00ffff00u}, {0xff00ff00u, 0x00ffff00u}, {0xff00ffffu, 0xffffff00u},
    {0xffff0000u, 0x00ffff00u}, {0xffff00ffu, 0xffffff00u}, {0xffffff00u, 0xffffff00u}, {0xffffffffu, 0x00ffff00u},
    {0x00000000u, 0xffffffffu}, {0x000000ffu, 0x00ffffffu}, {0x0000ff00u, 0x00ffffffu}, {0x0000ffffu, 0xffffffffu},
    {0x00ff0000u, 0x00ffffffu}, {0x00ff00ffu, 0xffffffffu}, {0x00ffff00u, 0xffffffffu}, {0x00ffffffu, 0x00ffffffu},
    {0xff000000u, 0x00ffffffu}, {0xff0000ffu, 0xffffffffu}, {0xff00ff00u, 0xffffffffu}, {0xff00ffffu, 0x00ffffffu},
    {0xffff0000u, 0xffffffffu}, {0xffff00ffu, 0x00ffffffu}, {0xffffff00u, 0x00ffffffu}, {0xffffffffu, 0xffffffffu},
};

template <int T>
static inline void gg_w_grp_s7(const thread uint* raw, threadgroup signed char* dst, int G) {
    if constexpr (T == 4) {
        const uint gi = gg_byte(raw[1], G);
        const uint sx = (raw[2] >> (7 * G)) & 127u;
        const uint2 gb = *(const constant uint2*)(kIq2xxsGrid + 2 * gi);
        const uint2 m = kSign7P[sx];
        const uint2 v = { (gb.x ^ m.x) + (m.x & 0x01010101u),
                          (gb.y ^ m.y) + (m.y & 0x01010101u) };
        *(threadgroup uint2*)(dst + 8 * G) = v;
    } else {
        const uint cw = raw[1 + (G >> 1)];
        const uint gi0 = gg_byte(cw, 2 * (G & 1)), gi1 = gg_byte(cw, 2 * (G & 1) + 1);
        const uint sx = (raw[3] >> (7 * G)) & 127u;
        const uint2 gb = { kIq3xxsGrid[gi0], kIq3xxsGrid[gi1] };
        const uint2 m = kSign7P[sx];
        const uint2 v = { (gb.x ^ m.x) + (m.x & 0x01010101u),
                          (gb.y ^ m.y) + (m.y & 0x01010101u) };
        *(threadgroup uint2*)(dst + 8 * G) = v;
    }
}

template <int T>
static inline void gg_w_tile_s7_2u(const device uchar* blk, int u0, threadgroup signed char* dst,
                                   threadgroup float* wsc) {
    const uint d = gg_ld16(blk);
    for (int du = 0; du < 2; ++du) {
        const int u = u0 + du;
        uint raw[4];
        raw[1] = gg_ld32(blk + 2 + 8 * u);
        raw[2] = gg_ld32(blk + 6 + 8 * u);
        raw[0] = d;
        if constexpr (T != 4) raw[3] = gg_ld32(blk + 66 + 4 * u);
        float db;
        if constexpr (T == 4) db = gg_h2f(raw[0]) * (0.5f + (float)(raw[2] >> 28)) * 0.25f;
        else db = gg_h2f(raw[0]) * (0.5f + (float)(raw[3] >> 28)) * 0.5f;
        threadgroup signed char* d2 = dst + 32 * du;
        gg_w_grp_s7<T>(raw, d2, 0);
        gg_w_grp_s7<T>(raw, d2, 1);
        gg_w_grp_s7<T>(raw, d2, 2);
        gg_w_grp_s7<T>(raw, d2, 3);
        wsc[du * 128] = db;
    }
}

/* TF tile: 256 threads / 8 sg, N=128; K=32 MMA slices per GGUF per-32 db, per-128 xsc;
 * scale apply in registers on the probed cooperative layout (no sm.c round-trip):
 * BM/8 groups g of 4 cols, n = nbase + 64*((g>>1)&1) + j, m = mbase + 8*(g&1) + 32*(g>>2).
 * Slice 106: the same layout formula holds for BM=16/32/64 (probed on M5), so a sparse
 * expert (<=16 or <=32 routed rows) runs a narrow tile instead of a padded BM=64 one. */
template <int T, int BM>
static inline void gg_nax_moe_i8(const device ushort* x, const device uchar* w,
                                 const device ulong* wtab, const device int* sorted,
                                 const device int* off, device ushort* y, constant GgMoeArgs* a,
                                 threadgroup signed char* sm_a, threadgroup signed char* sm_b,
                                 threadgroup float* sm_xsc, threadgroup float* sm_wsc,
                                 threadgroup int* tok_s, uint tid, uint sg, uint lane,
                                 uint gn, uint e) {
    constexpr int NG = BM / 8;
    const int ne = (int)a->ne;
    if ((int)e >= ne) return;
    const long o0 = off[e], o1 = off[e + 1];
    if (o1 <= o0) return;
    const int N = (int)a->N, K = (int)a->K;
    const int n0 = (int)gn * 128, nv = gg_tile_min(128, N - n0);
    const device uchar* wb = a->table ? (const device uchar*)(ulong)wtab[e]
                                      : w + (long)e * a->w_es;
    const int n_bc = K / 128;
    const bool xaligned = ((a->x_ld & 7) == 0) && ((((ulong)x) & 15ul) == 0);
    using namespace mpp::tensor_ops;
    constexpr auto D = matmul2d_descriptor(BM, 128, 32, false, true, false,
                                           matmul2d_descriptor::mode::multiply);
    matmul2d<D, execution_simdgroups<8>> op;
    auto tAd = tensor(sm_a, dextents<int32_t, 2>(32, BM), array<int, 2>{1, 128});
    auto tBd = tensor(sm_b, dextents<int32_t, 2>(32, 128), array<int, 2>{1, 128});
    auto cgd = op.template get_destination_cooperative_tensor<decltype(tAd), decltype(tBd), int32_t>();
    const short z0 = 0;
    const auto co0 = cgd.get_multidimensional_index(z0);
    const int nbase0 = (int)co0[0], mbase0 = (int)co0[1];
#define GG_I8_APPLY(CG, ACC, G)                                                               \
    do {                                                                                      \
        const int _m = ((G) >> 2) * 32 + mbase0 + 8 * ((G) & 1);                              \
        if (_m < rows) {                                                                      \
            const float4 _wv = ((G) >> 1) & 1 ? wv1 : wv0;                                    \
            const float4 _cv = float4((float)(CG)[4 * (G)], (float)(CG)[4 * (G) + 1],         \
                                      (float)(CG)[4 * (G) + 2], (float)(CG)[4 * (G) + 3]);     \
            (ACC) = fma(_cv, _wv * sm_xsc[_m], (ACC));                                        \
        }                                                                                     \
    } while (0)
#define GG_I8_STORE(ACC, G)                                                                   \
    do {                                                                                      \
        const int _m = ((G) >> 2) * 32 + mbase0 + 8 * ((G) & 1);                              \
        if (_m < rows) {                                                                      \
            const int _nb = nbase0 + 64 * (((G) >> 1) & 1);                                   \
            const long _row = (long)(m0 + _m) * a->y_ld + n0;                                 \
            const float4 _av = (ACC);                                                         \
            if (_nb + 0 < nv) yb[_row + _nb + 0] = bfloat(_av.x);                             \
            if (_nb + 1 < nv) yb[_row + _nb + 1] = bfloat(_av.y);                             \
            if (_nb + 2 < nv) yb[_row + _nb + 2] = bfloat(_av.z);                             \
            if (_nb + 3 < nv) yb[_row + _nb + 3] = bfloat(_av.w);                             \
        }                                                                                     \
    } while (0)
    for (long m0 = o0; m0 < o1; m0 += BM) {
        const int rows = (int)gg_tile_min(BM, o1 - m0);
        if ((int)tid < rows) {
            const int row = (int)m0 + (int)tid;
            const int flat = sorted[row];
            const long tok = a->a_sorted ? (long)row : (flat < 0 ? -1 : (long)flat / a->top_k);
            tok_s[tid] = (tok >= 0 && tok < a->AR) ? (int)tok : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float4 acc[NG];
#pragma unroll
        for (int G = 0; G < NG; ++G) acc[G] = float4(0.0f);
        for (int bc = 0; bc < n_bc; ++bc) {
            const int c0 = bc * 128;
            /* 16 lanes per row, 8 bf16 per lane: vec load, 16-lane amax, per-128 quant. */
            const int hid = (int)(lane >> 4), l16 = (int)(lane & 15);
            for (int it = 0; it < BM / 16; ++it) {
                const int m = (int)sg + 8 * (2 * it + hid);
                threadgroup signed char* dst = sm_a + m * 128 + l16 * 8;
                const int tok = (m < rows) ? tok_s[m] : -1;
                if (tok >= 0) {
                    const device ushort* xr = x + (long)tok * a->x_ld + c0 + l16 * 8;
                    float v0, v1, v2, v3, v4, v5, v6, v7;
                    if (xaligned) {
                        const uint4 u = *(const device uint4*)xr;
                        v0 = gg_bf2f((ushort)u.x); v1 = gg_bf2f((ushort)(u.x >> 16));
                        v2 = gg_bf2f((ushort)u.y); v3 = gg_bf2f((ushort)(u.y >> 16));
                        v4 = gg_bf2f((ushort)u.z); v5 = gg_bf2f((ushort)(u.z >> 16));
                        v6 = gg_bf2f((ushort)u.w); v7 = gg_bf2f((ushort)(u.w >> 16));
                    } else {
                        v0 = gg_bf2f(xr[0]); v1 = gg_bf2f(xr[1]);
                        v2 = gg_bf2f(xr[2]); v3 = gg_bf2f(xr[3]);
                        v4 = gg_bf2f(xr[4]); v5 = gg_bf2f(xr[5]);
                        v6 = gg_bf2f(xr[6]); v7 = gg_bf2f(xr[7]);
                    }
                    float amax = max(max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))),
                                     max(max(fabs(v4), fabs(v5)), max(fabs(v6), fabs(v7))));
                    amax = max(amax, simd_shuffle_xor(amax, (ushort)1));
                    amax = max(amax, simd_shuffle_xor(amax, (ushort)2));
                    amax = max(amax, simd_shuffle_xor(amax, (ushort)4));
                    amax = max(amax, simd_shuffle_xor(amax, (ushort)8));
                    const float xs = (amax > 0.0f) ? precise::divide(amax, 127.0f) : 0.0f;
                    const float inv = (amax > 0.0f) ? precise::divide(1.0f, xs) : 0.0f;
                    const float4 q0 = rint(float4(v0, v1, v2, v3) * inv);
                    const float4 q1 = rint(float4(v4, v5, v6, v7) * inv);
                    const char4 c0v = char4(q0), c1v = char4(q1);
                    *(threadgroup uint2*)dst = uint2(as_type<uint>(c0v), as_type<uint>(c1v));
                    if (l16 == 0) sm_xsc[m] = xs;
                } else {
                    *(threadgroup uint2*)dst = uint2(0u, 0u);
                    if (l16 == 0) sm_xsc[m] = 0.0f;
                }
            }
            {
                const int rw = (int)tid >> 1, par = (int)tid & 1;
                const int u0 = 2 * par;
                threadgroup signed char* brow = sm_b + rw * 128;
                if (rw < nv) {
                    const long b = (long)(c0 / 256);
                    const int bu = (c0 % 256) / 32 + u0;
                    const device uchar* blk = wb + (long)(n0 + rw) * a->w_ld + b * ((T == 4) ? 66 : 98);
                    gg_w_tile_i8_2u<T>(blk, bu, brow + 32 * u0, sm_wsc + u0 * 128 + rw);
                } else {
                    for (int k = 0; k < 8; ++k) {
                        ((threadgroup uint*)(brow + 32 * u0))[k] = 0u;
                        ((threadgroup uint*)(brow + 32 * (u0 + 1)))[k] = 0u;
                    }
                    sm_wsc[u0 * 128 + rw] = 0.0f;
                    sm_wsc[(u0 + 1) * 128 + rw] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int u = 0; u < 4; ++u) {
                const int wu = u * 128;
                const float4 wv0 = *(threadgroup const float4*)(sm_wsc + wu + nbase0);
                float4 wv1 = wv0;
                if constexpr (BM > 16)
                    wv1 = *(threadgroup const float4*)(sm_wsc + wu + nbase0 + 64);
                auto tB = tensor(sm_b + u * 32, dextents<int32_t, 2>(32, 128), array<int, 2>{1, 128});
                auto tA = tensor(sm_a + u * 32, dextents<int32_t, 2>(32, BM), array<int, 2>{1, 128});
                auto cg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
                op.run(tA, tB, cg);
                GG_I8_APPLY(cg, acc[0], 0);
                GG_I8_APPLY(cg, acc[1], 1);
                if constexpr (NG > 2) {
                    GG_I8_APPLY(cg, acc[2], 2);
                    GG_I8_APPLY(cg, acc[3], 3);
                }
                if constexpr (NG > 4) {
                    GG_I8_APPLY(cg, acc[4], 4);
                    GG_I8_APPLY(cg, acc[5], 5);
                    GG_I8_APPLY(cg, acc[6], 6);
                    GG_I8_APPLY(cg, acc[7], 7);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device bfloat* yb = (device bfloat*)y;
        GG_I8_STORE(acc[0], 0);
        GG_I8_STORE(acc[1], 1);
        if constexpr (NG > 2) {
            GG_I8_STORE(acc[2], 2);
            GG_I8_STORE(acc[3], 3);
        }
        if constexpr (NG > 4) {
            GG_I8_STORE(acc[4], 4);
            GG_I8_STORE(acc[5], 5);
            GG_I8_STORE(acc[6], 6);
            GG_I8_STORE(acc[7], 7);
        }
    }
#undef GG_I8_APPLY
#undef GG_I8_STORE
}

/* Slice 106: per-expert narrow tile. Routed experts are skewed (a 2337-token doc layer:
 * ~60-75 % of the 384 experts have <=32 rows, a few carry >400), so a padded BM=64 tile wastes
 * more than half the MMA rows on the sparse ones. BM=16/32/64 are bit-identical (same per-row
 * K order and scale apply; bench bitdiff 0) and the branch is uniform per threadgroup. */
#define GG_NAX_MOE_I8_KERNEL(NAME, T)                                                       \
[[kernel]] void NAME(device const ushort* x [[buffer(0)]], device const uchar* w [[buffer(1)]], \
                     device const ulong* wtab [[buffer(2)]],                                    \
                     device const int* sorted [[buffer(3)]],                                    \
                     device const int* off [[buffer(4)]], device ushort* y [[buffer(5)]],       \
                     constant GgMoeArgs* a [[buffer(6)]],                                       \
                     uint2 tg [[threadgroup_position_in_grid]],                                 \
                     uint tid [[thread_index_in_threadgroup]],                                  \
                     uint sg [[simdgroup_index_in_threadgroup]],                                \
                     uint lane [[thread_index_in_simdgroup]]) {                                 \
    threadgroup signed char sm_a[64 * 128];                                                     \
    threadgroup signed char sm_b[128 * 128];                                                    \
    threadgroup float sm_xsc[64];                                                               \
    threadgroup float sm_wsc[4 * 128];                                                          \
    threadgroup int tok_s[64];                                                                  \
    const long hrows = ((int)tg.y < (int)a->ne) ? (off[tg.y + 1] - off[tg.y]) : 0;              \
    if (hrows <= 16)                                                                            \
        gg_nax_moe_i8<T, 16>(x, w, wtab, sorted, off, y, a, sm_a, sm_b, sm_xsc, sm_wsc, tok_s,  \
                             tid, sg, lane, tg.x, tg.y);                                        \
    else if (hrows <= 32)                                                                       \
        gg_nax_moe_i8<T, 32>(x, w, wtab, sorted, off, y, a, sm_a, sm_b, sm_xsc, sm_wsc, tok_s,  \
                             tid, sg, lane, tg.x, tg.y);                                        \
    else                                                                                        \
        gg_nax_moe_i8<T, 64>(x, w, wtab, sorted, off, y, a, sm_a, sm_b, sm_xsc, sm_wsc, tok_s,  \
                             tid, sg, lane, tg.x, tg.y);                                        \
}
GG_NAX_MOE_I8_KERNEL(gg_nax_moe_i8_iq2, 4)
GG_NAX_MOE_I8_KERNEL(gg_nax_moe_i8_iq3, 6)

/* ================================ slice 127: prefill MoE i8, sorted device activations ======
 * gg_quant_moesort_i8 quantizes the activation rows once per call (per 128-K block, the same
 * arithmetic the old tile repeated per expert and per output tile) directly into the expert-sorted
 * row order: gate_up gathers token rows via sorted[] (flat / top_k), down's rows already are the
 * sorted slots. The MoE tile then reads A from device memory (no sm_a staging, no per-tile quant)
 * and accumulates the four 32-K weight-scale slices of a 128-K block in f32 registers before
 * applying the per-128 x scale once (was four times). Same per-slice arithmetic; only the x-scale
 * multiply is applied after the four-slice sum instead of inside each slice. */
struct GgQmArgs { long x_ld; long K; long T; long Tp; long ns; long top_k; long a_sorted; long AR; };

[[kernel]] void gg_quant_moesort_i8(device const ushort* x [[buffer(0)]],
                                    device const int* sorted [[buffer(1)]],
                                    device signed char* xq [[buffer(2)]],
                                    device float* xs [[buffer(3)]],
                                    constant GgQmArgs* a [[buffer(4)]],
                                    uint2 tg [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
    const long row = (long)tg.y * 8 + (long)(tid >> 4);
    if (row >= a->Tp) return;
    const int K = (int)a->K, ns = (int)a->ns;
    const int l16 = (int)(tid & 15);
    const int col = (int)tg.x * 128 + l16 * 8;
    int tok = -1;
    if (row < a->T) {
        if (a->a_sorted) tok = (int)row;
        else {
            const int flat = sorted[row];
            tok = flat < 0 ? -1 : (int)(flat / a->top_k);
        }
        if (tok >= (int)a->AR) tok = -1;
    }
    const device ushort* xr = x + (long)tok * a->x_ld + col;
    float v0, v1, v2, v3, v4, v5, v6, v7;
    if (tok >= 0) {
        if (((a->x_ld & 7) == 0) && ((((ulong)x) & 15ul) == 0)) {
            const uint4 u = *(const device uint4*)xr;
            v0 = gg_bf2f((ushort)u.x); v1 = gg_bf2f((ushort)(u.x >> 16));
            v2 = gg_bf2f((ushort)u.y); v3 = gg_bf2f((ushort)(u.y >> 16));
            v4 = gg_bf2f((ushort)u.z); v5 = gg_bf2f((ushort)(u.z >> 16));
            v6 = gg_bf2f((ushort)u.w); v7 = gg_bf2f((ushort)(u.w >> 16));
        } else {
            v0 = gg_bf2f(xr[0]); v1 = gg_bf2f(xr[1]);
            v2 = gg_bf2f(xr[2]); v3 = gg_bf2f(xr[3]);
            v4 = gg_bf2f(xr[4]); v5 = gg_bf2f(xr[5]);
            v6 = gg_bf2f(xr[6]); v7 = gg_bf2f(xr[7]);
        }
    } else {
        for (int t = 0; t < 8; ++t) { v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = 0.0f; }
    }
    float amax = max(max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3))),
                     max(max(fabs(v4), fabs(v5)), max(fabs(v6), fabs(v7))));
    amax = max(amax, simd_shuffle_xor(amax, (ushort)1));
    amax = max(amax, simd_shuffle_xor(amax, (ushort)2));
    amax = max(amax, simd_shuffle_xor(amax, (ushort)4));
    amax = max(amax, simd_shuffle_xor(amax, (ushort)8));
    const float xsc = (amax > 0.0f) ? precise::divide(amax, 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? precise::divide(1.0f, xsc) : 0.0f;
    const float4 q0 = rint(float4(v0, v1, v2, v3) * inv);
    const float4 q1 = rint(float4(v4, v5, v6, v7) * inv);
    const char4 c0v = char4(q0), c1v = char4(q1);
    *(device uint2*)(xq + row * K + col) = uint2(as_type<uint>(c0v), as_type<uint>(c1v));
    if (l16 == 0) xs[row * ns + (int)tg.x] = xsc;
}

template <int T, int BM>
static inline void gg_nax_moe_dev_tile(device signed char* xq, const device float* xs,
                                       const device uchar* w, const device ulong* wtab,
                                       device ushort* y, constant GgMoeArgs* a,
                                       threadgroup signed char* sm_b, threadgroup float* sm_xsc,
                                       threadgroup float* sm_wsc, uint tid, uint sg, uint lane,
                                       uint gn, uint e, long m0, int rows) {
    constexpr int NG = BM / 8;
    const int N = (int)a->N, K = (int)a->K;
    const int n0 = (int)gn * 128, nv = gg_tile_min(128, N - n0);
    const device uchar* wb = a->table ? (const device uchar*)(ulong)wtab[e]
                                      : w + (long)e * a->w_es;
    const int n_bc = K / 128;
    using namespace mpp::tensor_ops;
    constexpr auto D = matmul2d_descriptor(BM, 128, 32, false, true, false,
                                           matmul2d_descriptor::mode::multiply);
    matmul2d<D, execution_simdgroups<8>> op;
    auto tAd = tensor(xq, dextents<int32_t, 2>(32, BM), array<int, 2>{1, K});
    auto tBd = tensor(sm_b, dextents<int32_t, 2>(32, 128), array<int, 2>{1, 128});
    auto cgd = op.template get_destination_cooperative_tensor<decltype(tAd), decltype(tBd), int32_t>();
    const short z0 = 0;
    const auto co0 = cgd.get_multidimensional_index(z0);
    const int nbase0 = (int)co0[0], mbase0 = (int)co0[1];
#define GG_DV_SUM(CG, SUM, G)                                                                 \
    do {                                                                                      \
        const int _m = ((G) >> 2) * 32 + mbase0 + 8 * ((G) & 1);                              \
        if (_m < rows) {                                                                      \
            const float4 _wv = ((G) >> 1) & 1 ? wv1 : wv0;                                    \
            (SUM) = fma(float4((float)(CG)[4 * (G)], (float)(CG)[4 * (G) + 1],                \
                               (float)(CG)[4 * (G) + 2], (float)(CG)[4 * (G) + 3]),           \
                       _wv, (SUM));                                                           \
        }                                                                                     \
    } while (0)
#define GG_DV_SC(ACC, SUM, G)                                                                 \
    do {                                                                                      \
        const int _m = ((G) >> 2) * 32 + mbase0 + 8 * ((G) & 1);                              \
        if (_m < rows) {                                                                      \
            const float _xs = sm_xsc[_m];                                                     \
            (ACC) = fma((SUM), float4(_xs, _xs, _xs, _xs), (ACC));                            \
        }                                                                                     \
    } while (0)
#define GG_DV_STORE(ACC, G)                                                                   \
    do {                                                                                      \
        const int _m = ((G) >> 2) * 32 + mbase0 + 8 * ((G) & 1);                              \
        if (_m < rows) {                                                                      \
            const int _nb = nbase0 + 64 * (((G) >> 1) & 1);                                   \
            const long _row = (long)(m0 + _m) * a->y_ld + n0;                                 \
            const float4 _av = (ACC);                                                         \
            if (_nb + 0 < nv) yb[_row + _nb + 0] = bfloat(_av.x);                             \
            if (_nb + 1 < nv) yb[_row + _nb + 1] = bfloat(_av.y);                             \
            if (_nb + 2 < nv) yb[_row + _nb + 2] = bfloat(_av.z);                             \
            if (_nb + 3 < nv) yb[_row + _nb + 3] = bfloat(_av.w);                             \
        }                                                                                     \
    } while (0)
    {
        float4 acc[NG];
#pragma unroll
        for (int G = 0; G < NG; ++G) acc[G] = float4(0.0f);
        for (int bc = 0; bc < n_bc; ++bc) {
            const int c0 = bc * 128;
            if ((int)tid < BM)
                sm_xsc[tid] = ((int)tid < rows) ? xs[(long)(m0 + tid) * n_bc + bc] : 0.0f;
            {
                const int rw = (int)tid >> 1, par = (int)tid & 1;
                const int u0 = 2 * par;
                threadgroup signed char* brow = sm_b + rw * 128;
                if (rw < nv) {
                    const long b = (long)(c0 / 256);
                    const int bu = (c0 % 256) / 32 + u0;
                    const device uchar* blk = wb + (long)(n0 + rw) * a->w_ld + b * ((T == 4) ? 66 : 98);
                    gg_w_tile_i8_2u<T>(blk, bu, brow + 32 * u0, sm_wsc + u0 * 128 + rw);
                } else {
                    for (int k = 0; k < 8; ++k) {
                        ((threadgroup uint*)(brow + 32 * u0))[k] = 0u;
                        ((threadgroup uint*)(brow + 32 * (u0 + 1)))[k] = 0u;
                    }
                    sm_wsc[u0 * 128 + rw] = 0.0f;
                    sm_wsc[(u0 + 1) * 128 + rw] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float4 sum[NG];
#pragma unroll
            for (int G = 0; G < NG; ++G) sum[G] = float4(0.0f);
            for (int u = 0; u < 4; ++u) {
                const int wu = u * 128;
                const float4 wv0 = *(threadgroup const float4*)(sm_wsc + wu + nbase0);
                float4 wv1 = wv0;
                if constexpr (BM > 16)
                    wv1 = *(threadgroup const float4*)(sm_wsc + wu + nbase0 + 64);
                auto tB = tensor(sm_b + u * 32, dextents<int32_t, 2>(32, 128), array<int, 2>{1, 128});
                auto tA = tensor(xq + (long)m0 * K + c0 + u * 32, dextents<int32_t, 2>(32, BM),
                                 array<int, 2>{1, K});
                auto cg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
                op.run(tA, tB, cg);
                GG_DV_SUM(cg, sum[0], 0);
                GG_DV_SUM(cg, sum[1], 1);
                if constexpr (NG > 2) {
                    GG_DV_SUM(cg, sum[2], 2);
                    GG_DV_SUM(cg, sum[3], 3);
                }
                if constexpr (NG > 4) {
                    GG_DV_SUM(cg, sum[4], 4);
                    GG_DV_SUM(cg, sum[5], 5);
                    GG_DV_SUM(cg, sum[6], 6);
                    GG_DV_SUM(cg, sum[7], 7);
                }
            }
            GG_DV_SC(acc[0], sum[0], 0);
            GG_DV_SC(acc[1], sum[1], 1);
            if constexpr (NG > 2) {
                GG_DV_SC(acc[2], sum[2], 2);
                GG_DV_SC(acc[3], sum[3], 3);
            }
            if constexpr (NG > 4) {
                GG_DV_SC(acc[4], sum[4], 4);
                GG_DV_SC(acc[5], sum[5], 5);
                GG_DV_SC(acc[6], sum[6], 6);
                GG_DV_SC(acc[7], sum[7], 7);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device bfloat* yb = (device bfloat*)y;
        GG_DV_STORE(acc[0], 0);
        GG_DV_STORE(acc[1], 1);
        if constexpr (NG > 2) {
            GG_DV_STORE(acc[2], 2);
            GG_DV_STORE(acc[3], 3);
        }
        if constexpr (NG > 4) {
            GG_DV_STORE(acc[4], 4);
            GG_DV_STORE(acc[5], 5);
            GG_DV_STORE(acc[6], 6);
            GG_DV_STORE(acc[7], 7);
        }
    }
#undef GG_DV_SUM
#undef GG_DV_SC
#undef GG_DV_STORE
}

#define GG_NAX_MOE_DEV_KERNEL(NAME, T)                                                      \
[[kernel]] void NAME(device signed char* xq [[buffer(0)]],                                 \
                     device const float* xs [[buffer(1)]],                                  \
                     device const uchar* w [[buffer(2)]],                                   \
                     device const ulong* wtab [[buffer(3)]],                                \
                     device const int* off [[buffer(4)]], device ushort* y [[buffer(5)]],   \
                     constant GgMoeArgs* a [[buffer(6)]],                                   \
                     uint2 tg [[threadgroup_position_in_grid]],                             \
                     uint tid [[thread_index_in_threadgroup]],                              \
                     uint sg [[simdgroup_index_in_threadgroup]],                            \
                     uint lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup signed char sm_b[128 * 128];                                                \
    threadgroup float sm_xsc[64];                                                           \
    threadgroup float sm_wsc[4 * 128];                                                      \
    const long hrows = ((int)tg.y < (int)a->ne) ? (off[tg.y + 1] - off[tg.y]) : 0;          \
    long m0 = off[tg.y < (int)a->ne ? (int)tg.y : 0];                                       \
    long rem = hrows;                                                                       \
    while (rem > 0) {                                                                       \
        if (rem > 64) {                                                                     \
            gg_nax_moe_dev_tile<T, 64>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,         \
                                       tid, sg, lane, tg.x, tg.y, m0, 64);                  \
            m0 += 64; rem -= 64;                                                            \
        } else if (rem <= 16) {                                                             \
            gg_nax_moe_dev_tile<T, 16>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,         \
                                       tid, sg, lane, tg.x, tg.y, m0, (int)rem);            \
            rem = 0;                                                                        \
        } else if (rem <= 32) {                                                             \
            gg_nax_moe_dev_tile<T, 32>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,         \
                                       tid, sg, lane, tg.x, tg.y, m0, (int)rem);            \
            rem = 0;                                                                        \
        } else {                                                                            \
            gg_nax_moe_dev_tile<T, 64>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,         \
                                       tid, sg, lane, tg.x, tg.y, m0, (int)rem);            \
            rem = 0;                                                                        \
        }                                                                                   \
    }                                                                                       \
}
GG_NAX_MOE_DEV_KERNEL(gg_nax_moe_dev_iq2, 4)
GG_NAX_MOE_DEV_KERNEL(gg_nax_moe_dev_iq3, 6)

/* Slice 131: 22k prefill MoE tile (m2). Routing is Pareto: on the 6144-token chunk most rows
 * sit in a few hot experts (97..thousands of rows) beside ~100 experts with <=64 rows, so the
 * slice-127 palette re-staged weights every 64 rows and staged small experts twice. m2:
 *  - pair<T,BM1>: head BM64 + tail BM1 (16/32) share ONE weight staging pass per 128-K block;
 *    >96 rows loop pair32 chunks (96 rows/pass) -> 1.5x fewer staging passes on hot experts;
 *  - every tile (single BM 8/16/32/64 and pair) decodes with the parity-folded s7 signs, applies
 *    x in the slice FMA (acc += cg*(wv*xs): no sum[] array, fits the 128-reg budget) and stores
 *    via 8-byte bf16x4 vectors on full tiles.
 * Association differs from the slice-127 sum path -> <=1 bf16 ULP on ~0.02% of outputs. */
template <int T, int BM>
static inline void gg_nax_moe_dev_m2_tile(device signed char* xq, const device float* xs,
                                          const device uchar* w, const device ulong* wtab,
                                          device ushort* y, constant GgMoeArgs* a,
                                          threadgroup signed char* sm_b,
                                          threadgroup float* sm_xsc, threadgroup float* sm_wsc,
                                          uint tid, uint sg, uint lane, uint gn, uint e,
                                          long m0, int rows) {
    constexpr int NG = BM / 8;
    const int N = (int)a->N, K = (int)a->K;
    const int n0 = (int)gn * 128, nv = gg_tile_min(128, N - n0);
    const device uchar* wb = a->table ? (const device uchar*)(ulong)wtab[e]
                                      : w + (long)e * a->w_es;
    const int n_bc = K / 128;
    using namespace mpp::tensor_ops;
    constexpr auto D = matmul2d_descriptor(BM, 128, 32, false, true, false,
                                           matmul2d_descriptor::mode::multiply);
    matmul2d<D, execution_simdgroups<8>> op;
    auto tAd = tensor(xq, dextents<int32_t, 2>(32, BM), array<int, 2>{1, K});
    auto tBd = tensor(sm_b, dextents<int32_t, 2>(32, 128), array<int, 2>{1, 128});
    auto cgd = op.template get_destination_cooperative_tensor<decltype(tAd), decltype(tBd), int32_t>();
    const short z0 = 0;
    const auto co0 = cgd.get_multidimensional_index(z0);
    const int nb0 = (int)co0[0], mb0 = (int)co0[1];
    float4 acc[NG];
#pragma unroll
    for (int G = 0; G < NG; ++G) acc[G] = float4(0.0f);
#define GG_M2_SUM(CG, ACC, G)                                                                 \
    do {                                                                                      \
        const float4 _wv = NG > 2 && (((G) >> 1) & 1) ? wv1 : wv0;                            \
        (ACC) = fma(float4((float)(CG)[4*(G)], (float)(CG)[4*(G)+1], (float)(CG)[4*(G)+2],   \
                           (float)(CG)[4*(G)+3]),                                             \
                    _wv * sm_xsc[((G) >> 2) * 32 + mb0 + 8 * ((G) & 1)], (ACC));              \
    } while (0)
#define GG_M2_ST(ACC, G)                                                                      \
    do {                                                                                      \
        const int _m = ((G) >> 2) * 32 + mb0 + 8 * ((G) & 1);                                 \
        if (_m < rows) {                                                                      \
            const int _nb = nb0 + 64 * (((G) >> 1) & 1);                                      \
            const long _row = (long)(m0 + _m) * a->y_ld + n0;                                 \
            const float4 _av = (ACC);                                                         \
            if (nv == 128 && (a->y_ld & 3) == 0) {                                            \
                uint2 wv2 = { (uint)gg_bf16(_av.x) | ((uint)gg_bf16(_av.y) << 16),            \
                              (uint)gg_bf16(_av.z) | ((uint)gg_bf16(_av.w) << 16) };          \
                *(device uint2*)(yb + _row + _nb) = wv2;                                      \
            } else {                                                                          \
                if (_nb + 0 < nv) yb[_row + _nb + 0] = bfloat(_av.x);                         \
                if (_nb + 1 < nv) yb[_row + _nb + 1] = bfloat(_av.y);                         \
                if (_nb + 2 < nv) yb[_row + _nb + 2] = bfloat(_av.z);                         \
                if (_nb + 3 < nv) yb[_row + _nb + 3] = bfloat(_av.w);                         \
            }                                                                                 \
        }                                                                                     \
    } while (0)
    for (int bc = 0; bc < n_bc; ++bc) {
        const int c0 = bc * 128;
        if ((int)tid < BM)
            sm_xsc[tid] = ((int)tid < rows) ? xs[(long)(m0 + tid) * n_bc + bc] : 0.0f;
        {
            const int rw = (int)tid >> 1, par = (int)tid & 1;
            const int u0 = 2 * par;
            threadgroup signed char* brow = sm_b + rw * 128;
            if (rw < nv) {
                const long b = (long)(c0 / 256);
                const int bu = (c0 % 256) / 32 + u0;
                const device uchar* blk = wb + (long)(n0 + rw) * a->w_ld + b * ((T == 4) ? 66 : 98);
                gg_w_tile_s7_2u<T>(blk, bu, brow + 32 * u0, sm_wsc + u0 * 128 + rw);
            } else {
                for (int k = 0; k < 8; ++k) {
                    ((threadgroup uint*)(brow + 32 * u0))[k] = 0u;
                    ((threadgroup uint*)(brow + 32 * (u0 + 1)))[k] = 0u;
                }
                sm_wsc[u0 * 128 + rw] = 0.0f;
                sm_wsc[(u0 + 1) * 128 + rw] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int u = 0; u < 4; ++u) {
            const int wu = u * 128;
            const float4 wv0 = *(threadgroup const float4*)(sm_wsc + wu + nb0);
            float4 wv1 = wv0;
            if constexpr (NG > 2) wv1 = *(threadgroup const float4*)(sm_wsc + wu + nb0 + 64);
            auto tB = tensor(sm_b + u * 32, dextents<int32_t, 2>(32, 128), array<int, 2>{1, 128});
            auto tA = tensor(xq + (long)m0 * K + c0 + u * 32, dextents<int32_t, 2>(32, BM),
                             array<int, 2>{1, K});
            auto cg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
            op.run(tA, tB, cg);
            GG_M2_SUM(cg, acc[0], 0);
            if constexpr (NG > 1) GG_M2_SUM(cg, acc[1], 1);
            if constexpr (NG > 2) { GG_M2_SUM(cg, acc[2], 2); GG_M2_SUM(cg, acc[3], 3); }
            if constexpr (NG > 4) {
                GG_M2_SUM(cg, acc[4], 4); GG_M2_SUM(cg, acc[5], 5);
                GG_M2_SUM(cg, acc[6], 6); GG_M2_SUM(cg, acc[7], 7);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device bfloat* yb = (device bfloat*)y;
    GG_M2_ST(acc[0], 0);
    if constexpr (NG > 1) GG_M2_ST(acc[1], 1);
    if constexpr (NG > 2) { GG_M2_ST(acc[2], 2); GG_M2_ST(acc[3], 3); }
    if constexpr (NG > 4) {
        GG_M2_ST(acc[4], 4); GG_M2_ST(acc[5], 5);
        GG_M2_ST(acc[6], 6); GG_M2_ST(acc[7], 7);
    }
#undef GG_M2_SUM
#undef GG_M2_ST
}

template <int T, int BM1>
static inline void gg_nax_moe_dev_m2_pair(device signed char* xq, const device float* xs,
                                          const device uchar* w, const device ulong* wtab,
                                          device ushort* y, constant GgMoeArgs* a,
                                          threadgroup signed char* sm_b,
                                          threadgroup float* sm_xsc, threadgroup float* sm_wsc,
                                          uint tid, uint sg, uint lane, uint gn, uint e,
                                          long m0, int rows0, int rows1) {
    constexpr int NG1 = BM1 / 8;
    const int N = (int)a->N, K = (int)a->K;
    const int n0 = (int)gn * 128, nv = gg_tile_min(128, N - n0);
    const device uchar* wb = a->table ? (const device uchar*)(ulong)wtab[e]
                                      : w + (long)e * a->w_es;
    const int n_bc = K / 128;
    using namespace mpp::tensor_ops;
    constexpr auto D0 = matmul2d_descriptor(64, 128, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto D1 = matmul2d_descriptor(BM1, 128, 32, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    matmul2d<D0, execution_simdgroups<8>> op0;
    matmul2d<D1, execution_simdgroups<8>> op1;
    auto tAd0 = tensor(xq, dextents<int32_t, 2>(32, 64), array<int, 2>{1, K});
    auto tAd1 = tensor(xq, dextents<int32_t, 2>(32, BM1), array<int, 2>{1, K});
    auto tBd = tensor(sm_b, dextents<int32_t, 2>(32, 128), array<int, 2>{1, 128});
    auto cgd0 = op0.template get_destination_cooperative_tensor<decltype(tAd0), decltype(tBd), int32_t>();
    auto cgd1 = op1.template get_destination_cooperative_tensor<decltype(tAd1), decltype(tBd), int32_t>();
    const short z0 = 0;
    const auto co0 = cgd0.get_multidimensional_index(z0);
    const auto co1 = cgd1.get_multidimensional_index(z0);
    const int nb0 = (int)co0[0], mb0 = (int)co0[1];
    const int nb1 = (int)co1[0], mb1 = (int)co1[1];
    const long tail0 = m0 + rows0;
    float4 acc0[8], acc1[NG1];
#pragma unroll
    for (int G = 0; G < 8; ++G) acc0[G] = float4(0.0f);
#pragma unroll
    for (int G = 0; G < NG1; ++G) acc1[G] = float4(0.0f);
#define GG_M2_APPLY(CG, ACC, G, MB, WV0, WV1, ROWS, XOFF)                                     \
    do {                                                                                      \
        const int _m = ((G) >> 2) * 32 + (MB) + 8 * ((G) & 1);                                \
        if (_m < (ROWS)) {                                                                    \
            const float4 _wv = ((G) >> 1) & 1 ? (WV1) : (WV0);                                \
            (ACC) = fma(float4((float)(CG)[4*(G)], (float)(CG)[4*(G)+1], (float)(CG)[4*(G)+2],\
                               (float)(CG)[4*(G)+3]),                                         \
                        _wv * sm_xsc[(XOFF) + _m], (ACC));                                    \
        }                                                                                     \
    } while (0)
#define GG_M2_STORE(ACC, G, MB, NB, ROW0, ROWS)                                               \
    do {                                                                                      \
        const int _m = ((G) >> 2) * 32 + (MB) + 8 * ((G) & 1);                                \
        if (_m < (ROWS)) {                                                                    \
            const int _nb = (NB) + 64 * (((G) >> 1) & 1);                                     \
            const long _row = (long)((ROW0) + _m) * a->y_ld + n0;                             \
            const float4 _av = (ACC);                                                         \
            if (nv == 128 && (a->y_ld & 3) == 0) {                                            \
                uint2 wv2 = { (uint)gg_bf16(_av.x) | ((uint)gg_bf16(_av.y) << 16),            \
                              (uint)gg_bf16(_av.z) | ((uint)gg_bf16(_av.w) << 16) };          \
                *(device uint2*)(yb + _row + _nb) = wv2;                                      \
            } else {                                                                          \
                if (_nb + 0 < nv) yb[_row + _nb + 0] = bfloat(_av.x);                         \
                if (_nb + 1 < nv) yb[_row + _nb + 1] = bfloat(_av.y);                         \
                if (_nb + 2 < nv) yb[_row + _nb + 2] = bfloat(_av.z);                         \
                if (_nb + 3 < nv) yb[_row + _nb + 3] = bfloat(_av.w);                         \
            }                                                                                 \
        }                                                                                     \
    } while (0)
    for (int bc = 0; bc < n_bc; ++bc) {
        const int c0 = bc * 128;
        if ((int)tid < 64)
            sm_xsc[tid] = ((int)tid < rows0) ? xs[(long)(m0 + tid) * n_bc + bc] : 0.0f;
        else if ((int)tid < 64 + BM1) {
            const int j = (int)tid - 64;
            sm_xsc[tid] = (j < rows1) ? xs[(long)(tail0 + j) * n_bc + bc] : 0.0f;
        }
        {
            const int rw = (int)tid >> 1, par = (int)tid & 1;
            const int u0 = 2 * par;
            threadgroup signed char* brow = sm_b + rw * 128;
            if (rw < nv) {
                const long b = (long)(c0 / 256);
                const int bu = (c0 % 256) / 32 + u0;
                const device uchar* blk = wb + (long)(n0 + rw) * a->w_ld + b * ((T == 4) ? 66 : 98);
                gg_w_tile_s7_2u<T>(blk, bu, brow + 32 * u0, sm_wsc + u0 * 128 + rw);
            } else {
                for (int k = 0; k < 8; ++k) {
                    ((threadgroup uint*)(brow + 32 * u0))[k] = 0u;
                    ((threadgroup uint*)(brow + 32 * (u0 + 1)))[k] = 0u;
                }
                sm_wsc[u0 * 128 + rw] = 0.0f;
                sm_wsc[(u0 + 1) * 128 + rw] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int u = 0; u < 4; ++u) {
            const int wu = u * 128;
            const float4 wv00 = *(threadgroup const float4*)(sm_wsc + wu + nb0);
            const float4 wv01 = *(threadgroup const float4*)(sm_wsc + wu + nb0 + 64);
            const float4 wv10 = *(threadgroup const float4*)(sm_wsc + wu + nb1);
            float4 wv11 = wv10;
            if constexpr (BM1 > 16)
                wv11 = *(threadgroup const float4*)(sm_wsc + wu + nb1 + 64);
            auto tB = tensor(sm_b + u * 32, dextents<int32_t, 2>(32, 128), array<int, 2>{1, 128});
            auto tA0 = tensor(xq + (long)m0 * K + c0 + u * 32, dextents<int32_t, 2>(32, 64),
                              array<int, 2>{1, K});
            auto cg0 = op0.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), int32_t>();
            op0.run(tA0, tB, cg0);
            GG_M2_APPLY(cg0, acc0[0], 0, mb0, wv00, wv01, rows0, 0);
            GG_M2_APPLY(cg0, acc0[1], 1, mb0, wv00, wv01, rows0, 0);
            GG_M2_APPLY(cg0, acc0[2], 2, mb0, wv00, wv01, rows0, 0);
            GG_M2_APPLY(cg0, acc0[3], 3, mb0, wv00, wv01, rows0, 0);
            GG_M2_APPLY(cg0, acc0[4], 4, mb0, wv00, wv01, rows0, 0);
            GG_M2_APPLY(cg0, acc0[5], 5, mb0, wv00, wv01, rows0, 0);
            GG_M2_APPLY(cg0, acc0[6], 6, mb0, wv00, wv01, rows0, 0);
            GG_M2_APPLY(cg0, acc0[7], 7, mb0, wv00, wv01, rows0, 0);
            auto tA1 = tensor(xq + tail0 * K + c0 + u * 32, dextents<int32_t, 2>(32, BM1),
                              array<int, 2>{1, K});
            auto cg1 = op1.template get_destination_cooperative_tensor<decltype(tA1), decltype(tB), int32_t>();
            op1.run(tA1, tB, cg1);
            GG_M2_APPLY(cg1, acc1[0], 0, mb1, wv10, wv11, rows1, 64);
            GG_M2_APPLY(cg1, acc1[1], 1, mb1, wv10, wv11, rows1, 64);
            if constexpr (NG1 > 2) {
                GG_M2_APPLY(cg1, acc1[2], 2, mb1, wv10, wv11, rows1, 64);
                GG_M2_APPLY(cg1, acc1[3], 3, mb1, wv10, wv11, rows1, 64);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device bfloat* yb = (device bfloat*)y;
    GG_M2_STORE(acc0[0], 0, mb0, nb0, m0, rows0);
    GG_M2_STORE(acc0[1], 1, mb0, nb0, m0, rows0);
    GG_M2_STORE(acc0[2], 2, mb0, nb0, m0, rows0);
    GG_M2_STORE(acc0[3], 3, mb0, nb0, m0, rows0);
    GG_M2_STORE(acc0[4], 4, mb0, nb0, m0, rows0);
    GG_M2_STORE(acc0[5], 5, mb0, nb0, m0, rows0);
    GG_M2_STORE(acc0[6], 6, mb0, nb0, m0, rows0);
    GG_M2_STORE(acc0[7], 7, mb0, nb0, m0, rows0);
    GG_M2_STORE(acc1[0], 0, mb1, nb1, tail0, rows1);
    GG_M2_STORE(acc1[1], 1, mb1, nb1, tail0, rows1);
    if constexpr (NG1 > 2) {
        GG_M2_STORE(acc1[2], 2, mb1, nb1, tail0, rows1);
        GG_M2_STORE(acc1[3], 3, mb1, nb1, tail0, rows1);
    }
#undef GG_M2_APPLY
#undef GG_M2_STORE
}

#define GG_NAX_MOE_DEV_M2_KERNEL(NAME, T)                                                   \
[[kernel]] void NAME(device signed char* xq [[buffer(0)]],                                 \
                     device const float* xs [[buffer(1)]],                                  \
                     device const uchar* w [[buffer(2)]],                                   \
                     device const ulong* wtab [[buffer(3)]],                                \
                     device const int* off [[buffer(4)]], device ushort* y [[buffer(5)]],   \
                     constant GgMoeArgs* a [[buffer(6)]],                                   \
                     uint2 tg [[threadgroup_position_in_grid]],                             \
                     uint tid [[thread_index_in_threadgroup]],                              \
                     uint sg [[simdgroup_index_in_threadgroup]],                            \
                     uint lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup signed char sm_b[128 * 128];                                                \
    threadgroup float sm_xsc[128];                                                          \
    threadgroup float sm_wsc[4 * 128];                                                      \
    const long hrows = ((int)tg.y < (int)a->ne) ? (off[tg.y + 1] - off[tg.y]) : 0;          \
    long m0 = off[tg.y < (int)a->ne ? (int)tg.y : 0];                                       \
    long rem = hrows;                                                                       \
    while (rem > 0) {                                                                       \
        if (rem > 96) {                                                                     \
            gg_nax_moe_dev_m2_pair<T, 32>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,      \
                                          tid, sg, lane, tg.x, tg.y, m0, 64, 32);           \
            m0 += 96; rem -= 96;                                                            \
        } else if (rem > 80) {                                                              \
            gg_nax_moe_dev_m2_pair<T, 32>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,      \
                                          tid, sg, lane, tg.x, tg.y, m0, 64, (int)rem - 64);\
            rem = 0;                                                                        \
        } else if (rem > 64) {                                                              \
            gg_nax_moe_dev_m2_pair<T, 16>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,      \
                                          tid, sg, lane, tg.x, tg.y, m0, 64, (int)rem - 64);\
            rem = 0;                                                                        \
        } else if (rem > 32) {                                                              \
            gg_nax_moe_dev_m2_tile<T, 64>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,      \
                                          tid, sg, lane, tg.x, tg.y, m0, (int)rem);         \
            rem = 0;                                                                        \
        } else if (rem > 16) {                                                              \
            gg_nax_moe_dev_m2_tile<T, 32>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,      \
                                          tid, sg, lane, tg.x, tg.y, m0, (int)rem);         \
            rem = 0;                                                                        \
        } else if (rem > 8) {                                                               \
            gg_nax_moe_dev_m2_tile<T, 16>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,      \
                                          tid, sg, lane, tg.x, tg.y, m0, (int)rem);         \
            rem = 0;                                                                        \
        } else {                                                                            \
            gg_nax_moe_dev_m2_tile<T, 8>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,       \
                                         tid, sg, lane, tg.x, tg.y, m0, (int)rem);          \
            rem = 0;                                                                        \
        }                                                                                   \
    }                                                                                       \
}
GG_NAX_MOE_DEV_M2_KERNEL(gg_nax_moe_dev_iq2_m2, 4)
GG_NAX_MOE_DEV_M2_KERNEL(gg_nax_moe_dev_iq3_m2, 6)

/* Slice 134: hot-expert tile. The m2 pair stages 96 rows per 128-K weight pass, so hot experts
 * (on the 22k chunk ~67% of routed rows sit in 134 experts) re-decode their 128-row weight
 * block once per 96 rows. Here 8 warps (256 threads, same staging as m2 via gg_w_tile_s7_2u)
 * each run two execution_simdgroup 32x32x32 tiles -- rows 0..63 on tile 0, 64..127 on tile 1 --
 * so one staging pass covers 128 rows. The 32x32 warp layout was probed against the cooperative
 * cgd index (bn = nstrip*32 + 4*(lane&1) + 8*((lane>>3)&1), bm = mstrip*32 + ((lane>>1)&3) +
 * 4*((lane>>4)&1)). Same per-slice FMA as m2 -> bit-identical outputs. The >96-row branch is the
 * only difference from gg_nax_moe_dev_*_m2; <=96 rows fall through to the m2 palette. */
template <int T>
static inline void gg_nax_moe_dev_hot_tile(device signed char* xq, const device float* xs,
                                           const device uchar* w, const device ulong* wtab,
                                           device ushort* y, constant GgMoeArgs* a,
                                           threadgroup signed char* sm_b,
                                           threadgroup float* sm_xsc, threadgroup float* sm_wsc,
                                           uint tid, uint warp, uint lane, uint gn, uint e,
                                           long m0, int rows) {
    const int N = (int)a->N, K = (int)a->K;
    const int n0 = (int)gn * 128, nv = gg_tile_min(128, N - n0);
    const device uchar* wb = a->table ? (const device uchar*)(ulong)wtab[e]
                                      : w + (long)e * a->w_es;
    const int n_bc = K / 128;
    using namespace mpp::tensor_ops;
    constexpr auto D = matmul2d_descriptor(32, 32, 32, false, true, false,
                                           matmul2d_descriptor::mode::multiply);
    matmul2d<D, execution_simdgroup> op;
    const int nstrip = (int)(warp & 3), mstrip0 = (int)(warp >> 2);
    const bool act0 = (mstrip0 * 32) < rows;
    const bool act1 = ((mstrip0 + 2) * 32) < rows;
    const int bn = nstrip * 32 + 4 * (int)(lane & 1) + 8 * (int)((lane >> 3) & 1);
    const int bm0 = mstrip0 * 32 + ((int)(lane >> 1) & 3) + 4 * (int)((lane >> 4) & 1);
    const int bm1 = bm0 + 64;
    auto tA = tensor(xq, dextents<int32_t, 2>(32, 32), array<int, 2>{1, K});
    auto tB = tensor(sm_b, dextents<int32_t, 2>(32, 32), array<int, 2>{1, 128});
    auto cgd = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
    float4 acc0[8], acc1[8];
#pragma unroll
    for (int G = 0; G < 8; ++G) { acc0[G] = float4(0.0f); acc1[G] = float4(0.0f); }
#define GG_HOT_APPLY(CG, ACC, G, WV, XS)                                                    \
    do {                                                                                    \
        (ACC) = fma(float4((float)(CG)[4*(G)], (float)(CG)[4*(G)+1], (float)(CG)[4*(G)+2],  \
                           (float)(CG)[4*(G)+3]), (WV) * (XS), (ACC));                      \
    } while (0)
    for (int bc = 0; bc < n_bc; ++bc) {
        const int c0 = bc * 128;
        if ((int)tid < 128)
            sm_xsc[tid] = ((int)tid < rows) ? xs[(long)(m0 + tid) * n_bc + bc] : 0.0f;
        {
            const int rw = (int)tid >> 1, par = (int)tid & 1;
            const int u0 = 2 * par;
            threadgroup signed char* brow = sm_b + rw * 128;
            if (rw < nv) {
                const long b = (long)(c0 / 256);
                const int bu = (c0 % 256) / 32 + u0;
                const device uchar* blk = wb + (long)(n0 + rw) * a->w_ld + b * ((T == 4) ? 66 : 98);
                gg_w_tile_s7_2u<T>(blk, bu, brow + 32 * u0, sm_wsc + u0 * 128 + rw);
            } else {
                for (int k = 0; k < 8; ++k) {
                    ((threadgroup uint*)(brow + 32 * u0))[k] = 0u;
                    ((threadgroup uint*)(brow + 32 * (u0 + 1)))[k] = 0u;
                }
                sm_wsc[u0 * 128 + rw] = 0.0f;
                sm_wsc[(u0 + 1) * 128 + rw] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int u = 0; u < 4; ++u) {
            const int wu = u * 128;
            const float4 w0 = *(threadgroup const float4*)(sm_wsc + wu + bn);
            const float4 w1 = *(threadgroup const float4*)(sm_wsc + wu + bn + 16);
            auto tBu = tensor(sm_b + nstrip * 32 * 128 + u * 32, dextents<int32_t, 2>(32, 32),
                              array<int, 2>{1, 128});
            if (act0) {
                auto tAu = tensor(xq + (m0 + mstrip0 * 32) * K + c0 + u * 32,
                                  dextents<int32_t, 2>(32, 32), array<int, 2>{1, K});
                auto cg = op.template get_destination_cooperative_tensor<decltype(tAu), decltype(tBu), int32_t>();
                op.run(tAu, tBu, cg);
                const float xs0 = sm_xsc[bm0 + 0], xs1 = sm_xsc[bm0 + 8];
                const float xs2 = sm_xsc[bm0 + 16], xs3 = sm_xsc[bm0 + 24];
                GG_HOT_APPLY(cg, acc0[0], 0, w0, xs0);
                GG_HOT_APPLY(cg, acc0[1], 1, w0, xs1);
                GG_HOT_APPLY(cg, acc0[2], 2, w1, xs0);
                GG_HOT_APPLY(cg, acc0[3], 3, w1, xs1);
                GG_HOT_APPLY(cg, acc0[4], 4, w0, xs2);
                GG_HOT_APPLY(cg, acc0[5], 5, w0, xs3);
                GG_HOT_APPLY(cg, acc0[6], 6, w1, xs2);
                GG_HOT_APPLY(cg, acc0[7], 7, w1, xs3);
            }
            if (act1) {
                auto tAu = tensor(xq + (m0 + mstrip0 * 32 + 64) * K + c0 + u * 32,
                                  dextents<int32_t, 2>(32, 32), array<int, 2>{1, K});
                auto cg = op.template get_destination_cooperative_tensor<decltype(tAu), decltype(tBu), int32_t>();
                op.run(tAu, tBu, cg);
                const float xs0 = sm_xsc[bm1 + 0], xs1 = sm_xsc[bm1 + 8];
                const float xs2 = sm_xsc[bm1 + 16], xs3 = sm_xsc[bm1 + 24];
                GG_HOT_APPLY(cg, acc1[0], 0, w0, xs0);
                GG_HOT_APPLY(cg, acc1[1], 1, w0, xs1);
                GG_HOT_APPLY(cg, acc1[2], 2, w1, xs0);
                GG_HOT_APPLY(cg, acc1[3], 3, w1, xs1);
                GG_HOT_APPLY(cg, acc1[4], 4, w0, xs2);
                GG_HOT_APPLY(cg, acc1[5], 5, w0, xs3);
                GG_HOT_APPLY(cg, acc1[6], 6, w1, xs2);
                GG_HOT_APPLY(cg, acc1[7], 7, w1, xs3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#undef GG_HOT_APPLY
    device bfloat* yb = (device bfloat*)y;
    const int bbase = mstrip0 * 32 + ((int)(lane >> 1) & 3) + 4 * (int)((lane >> 4) & 1);
    const int nbase = nstrip * 32 + 4 * (int)(lane & 1) + 8 * (int)((lane >> 3) & 1);
    const int rt0[4] = { bbase, bbase + 8, bbase + 16, bbase + 24 };
    const int nnat[2] = { nbase, nbase + 16 };
    for (int t = 0; t < 2; ++t) {
        if (t == 0 ? !act0 : !act1) continue;
        const long rb = m0 + 64 * t;
#pragma unroll
        for (int G = 0; G < 8; ++G) {
            const int rt = rt0[(G & 1) + 2 * ((G >> 2) & 1)];
            if (64 * t + rt < rows) {
                const int nb = nnat[(G >> 1) & 1];
                const long yrow = (rb + rt) * a->y_ld + n0;
                const float4 av = t ? acc1[G] : acc0[G];
                if (nv == 128 && (a->y_ld & 3) == 0) {
                    uint2 v = { (uint)gg_bf16(av.x) | ((uint)gg_bf16(av.y) << 16),
                                (uint)gg_bf16(av.z) | ((uint)gg_bf16(av.w) << 16) };
                    *(device uint2*)(yb + yrow + nb) = v;
                } else {
                    if (nb + 0 < nv) yb[yrow + nb + 0] = bfloat(av.x);
                    if (nb + 1 < nv) yb[yrow + nb + 1] = bfloat(av.y);
                    if (nb + 2 < nv) yb[yrow + nb + 2] = bfloat(av.z);
                    if (nb + 3 < nv) yb[yrow + nb + 3] = bfloat(av.w);
                }
            }
        }
    }
}
/* hot walk: >96 rows -> 128-row hot tile, remainder -> the m2 palette (identical to m2's walk). */
#define GG_NAX_MOE_DEV_HOT_KERNEL(NAME, T)                                                  \
[[kernel]] void NAME(device signed char* xq [[buffer(0)]],                                 \
                     device const float* xs [[buffer(1)]],                                  \
                     const device uchar* w [[buffer(2)]],                                   \
                     const device ulong* wtab [[buffer(3)]],                                \
                     const device int* off [[buffer(4)]], device ushort* y [[buffer(5)]],   \
                     constant GgMoeArgs* a [[buffer(6)]],                                   \
                     uint2 tg [[threadgroup_position_in_grid]],                             \
                     uint tid [[thread_index_in_threadgroup]],                              \
                     uint sg [[simdgroup_index_in_threadgroup]],                            \
                     uint lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup signed char sm_b[128 * 128];                                                \
    threadgroup float sm_xsc[128];                                                          \
    threadgroup float sm_wsc[4 * 128];                                                      \
    const long hrows = ((int)tg.y < (int)a->ne) ? (off[tg.y + 1] - off[tg.y]) : 0;          \
    long m0 = off[tg.y < (int)a->ne ? (int)tg.y : 0];                                       \
    long rem = hrows;                                                                       \
    while (rem > 0) {                                                                       \
        if (rem > 96) {                                                                     \
            const int nr = rem > 128 ? 128 : (int)rem;                                      \
            gg_nax_moe_dev_hot_tile<T>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,         \
                                       tid, sg, lane, tg.x, tg.y, m0, nr);                  \
            m0 += nr; rem -= nr;                                                            \
        } else if (rem > 80) {                                                              \
            gg_nax_moe_dev_m2_pair<T, 32>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,      \
                                          tid, sg, lane, tg.x, tg.y, m0, 64, (int)rem - 64);\
            rem = 0;                                                                        \
        } else if (rem > 64) {                                                              \
            gg_nax_moe_dev_m2_pair<T, 16>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,      \
                                          tid, sg, lane, tg.x, tg.y, m0, 64, (int)rem - 64);\
            rem = 0;                                                                        \
        } else if (rem > 32) {                                                              \
            gg_nax_moe_dev_m2_tile<T, 64>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,      \
                                          tid, sg, lane, tg.x, tg.y, m0, (int)rem);         \
            rem = 0;                                                                        \
        } else if (rem > 16) {                                                              \
            gg_nax_moe_dev_m2_tile<T, 32>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,      \
                                          tid, sg, lane, tg.x, tg.y, m0, (int)rem);         \
            rem = 0;                                                                        \
        } else if (rem > 8) {                                                               \
            gg_nax_moe_dev_m2_tile<T, 16>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,      \
                                          tid, sg, lane, tg.x, tg.y, m0, (int)rem);         \
            rem = 0;                                                                        \
        } else {                                                                            \
            gg_nax_moe_dev_m2_tile<T, 8>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,       \
                                         tid, sg, lane, tg.x, tg.y, m0, (int)rem);          \
            rem = 0;                                                                        \
        }                                                                                   \
    }                                                                                       \
}
GG_NAX_MOE_DEV_HOT_KERNEL(gg_nax_moe_dev_iq2_hot, 4)
GG_NAX_MOE_DEV_HOT_KERNEL(gg_nax_moe_dev_iq3_hot, 6)

/* ================================ slice 126: dense W4A8 prefill ================================
 * x is quantized per 32-K block to int8 (gg_quant_x_i8); the weights are unpacked once per call
 * (gg_unpack_i8_*) into an int8 [N,K] buffer with per-32-K scales [K/32][N]. The GEMM is one plain
 * int8 x int8 matmul2d per 32-K slice reading both operands from device memory, scales applied in
 * registers (same probed layout as gg_nax_moe_i8<64>), bf16 store once. */
struct GgMatArgs { long x_ld; long w_ld; long y_ld; long M; long N; long K; long type; };
struct GgQxArgs { long x_ld; long K; long M; long Mp; long ns; };

[[kernel]] void gg_quant_x_i8(device const ushort* x [[buffer(0)]],
                              device signed char* xq [[buffer(1)]],
                              device float* xs [[buffer(2)]],
                              constant GgQxArgs* a [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const int M = (int)a->M, K = (int)a->K, ns = (int)a->ns;
    const int row = (int)tg.y * 32 + (int)(tid >> 2);
    const int sub = (int)(tid & 3);
    const int S = (int)tg.x;
    const int col = S * 32 + sub * 8;
    float vv[8];
    if (row < M) {
        const device ushort* xr = x + (long)row * a->x_ld + col;
        if (((a->x_ld & 7) == 0) && ((((ulong)x) & 15ul) == 0)) {
            const uint4 u = *(const device uint4*)xr;
            vv[0] = gg_bf2f((ushort)u.x);       vv[1] = gg_bf2f((ushort)(u.x >> 16));
            vv[2] = gg_bf2f((ushort)u.y);       vv[3] = gg_bf2f((ushort)(u.y >> 16));
            vv[4] = gg_bf2f((ushort)u.z);       vv[5] = gg_bf2f((ushort)(u.z >> 16));
            vv[6] = gg_bf2f((ushort)u.w);       vv[7] = gg_bf2f((ushort)(u.w >> 16));
        } else {
            for (int t = 0; t < 8; ++t) vv[t] = gg_bf2f(xr[t]);
        }
    } else {
        for (int t = 0; t < 8; ++t) vv[t] = 0.0f;
    }
    float amax = 0.0f;
    for (int t = 0; t < 8; ++t) amax = max(amax, fabs(vv[t]));
    amax = max(amax, simd_shuffle_xor(amax, (ushort)1));
    amax = max(amax, simd_shuffle_xor(amax, (ushort)2));
    const float sc = amax > 0.0f ? precise::divide(amax, 127.0f) : 0.0f;
    const float inv = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
    const float4 q0 = clamp(rint(float4(vv[0], vv[1], vv[2], vv[3]) * inv), -127.0f, 127.0f);
    const float4 q1 = clamp(rint(float4(vv[4], vv[5], vv[6], vv[7]) * inv), -127.0f, 127.0f);
    *(device uint2*)(xq + (long)row * K + col) =
        uint2(as_type<uint>(char4(q0)), as_type<uint>(char4(q1)));
    if (sub == 0) xs[(long)row * ns + S] = sc;
}

[[kernel]] void gg_nax_dense_i8(device signed char* xq [[buffer(0)]],
                                device const float* xs [[buffer(1)]],
                                device signed char* wq [[buffer(2)]],
                                device const float* ws [[buffer(3)]],
                                device ushort* y [[buffer(4)]],
                                constant GgMatArgs* a [[buffer(5)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const int M = (int)a->M, N = (int)a->N, K = (int)a->K;
    const int ns = K / 32;
    const int m0 = (int)tg.x * 64, n0 = (int)tg.y * 128;
    const int mv = gg_tile_min(64, M - m0);
    if (mv <= 0) return;
    using namespace mpp::tensor_ops;
    constexpr auto D = matmul2d_descriptor(64, 128, 32, false, true, false,
                                           matmul2d_descriptor::mode::multiply);
    matmul2d<D, execution_simdgroups<8>> op;
    auto tA0 = tensor(xq + (long)m0 * K, dextents<int32_t, 2>(32, 64), array<int, 2>{1, K});
    auto tB0 = tensor(wq + (long)n0 * K, dextents<int32_t, 2>(32, 128), array<int, 2>{1, K});
    auto cg0 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), int32_t>();
    const short z0 = 0;
    const auto co0 = cg0.get_multidimensional_index(z0);
    const int nbase0 = (int)co0[0], mbase0 = (int)co0[1];
    float4 acc[8];
#pragma unroll
    for (int G = 0; G < 8; ++G) acc[G] = float4(0.0f);
    for (int S = 0; S < ns; ++S) {
        const int k0 = S * 32;
        auto tA = tensor(xq + (long)m0 * K + k0, dextents<int32_t, 2>(32, 64), array<int, 2>{1, K});
        auto tB = tensor(wq + (long)n0 * K + k0, dextents<int32_t, 2>(32, 128), array<int, 2>{1, K});
        auto cg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, cg);
        const device float* wsr = ws + (long)S * N + n0;
        const float4 wv0 = *(const device float4*)(wsr + nbase0);
        const float4 wv1 = *(const device float4*)(wsr + nbase0 + 64);
#define GG_D8_APPLY(G)                                                                        \
        {                                                                                     \
            const int _m = ((G) >> 2) * 32 + mbase0 + 8 * ((G) & 1);                          \
            const float _xs = xs[(long)(m0 + _m) * ns + S];                                   \
            const float4 _wv = (((G) >> 1) & 1) ? wv1 : wv0;                                  \
            acc[G] = fma(float4((float)cg[4 * (G)], (float)cg[4 * (G) + 1],                   \
                                (float)cg[4 * (G) + 2], (float)cg[4 * (G) + 3]),              \
                         _wv * _xs, acc[G]);                                                  \
        }
        GG_D8_APPLY(0) GG_D8_APPLY(1) GG_D8_APPLY(2) GG_D8_APPLY(3)
        GG_D8_APPLY(4) GG_D8_APPLY(5) GG_D8_APPLY(6) GG_D8_APPLY(7)
#undef GG_D8_APPLY
    }
    device bfloat* yb = (device bfloat*)y;
#define GG_D8_STORE(G)                                                                        \
    {                                                                                         \
        const int _m = ((G) >> 2) * 32 + mbase0 + 8 * ((G) & 1);                              \
        const int _nb = nbase0 + 64 * (((G) >> 1) & 1);                                       \
        if (_m < mv) {                                                                        \
            const long _row = (long)(m0 + _m) * a->y_ld + n0 + _nb;                           \
            yb[_row + 0] = bfloat(acc[G].x);                                                  \
            yb[_row + 1] = bfloat(acc[G].y);                                                  \
            yb[_row + 2] = bfloat(acc[G].z);                                                  \
            yb[_row + 3] = bfloat(acc[G].w);                                                  \
        }                                                                                     \
    }
    GG_D8_STORE(0) GG_D8_STORE(1) GG_D8_STORE(2) GG_D8_STORE(3)
    GG_D8_STORE(4) GG_D8_STORE(5) GG_D8_STORE(6) GG_D8_STORE(7)
#undef GG_D8_STORE
}

/* ================================ slice 135: dense W4A8 128-K block ================================
 * Per-128-K scales for x (gg_quant_x_i8_128) and w (gg_unpack_i8_128_*), and one K=128 int8
 * matmul2d per block: the destination is the full four-slice sum, so the scale apply runs once
 * per 128-K block instead of four times. Same 64x128 tile, 8 simdgroups, layout and output. */
[[kernel]] void gg_quant_x_i8_128(device const ushort* x [[buffer(0)]],
                                  device signed char* xq [[buffer(1)]],
                                  device float* xs [[buffer(2)]],
                                  constant GgQxArgs* a [[buffer(3)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const int M = (int)a->M, K = (int)a->K, ns4 = (int)a->ns;
    const int row = (int)tg.y * 16 + (int)(tid >> 4);
    const int l16 = (int)(tid & 15);
    const int col = (int)tg.x * 128 + l16 * 8;
    if (row >= (int)a->Mp) return;
    float vv[8];
    if (row < M) {
        const device ushort* xr = x + (long)row * a->x_ld + col;
        if (((a->x_ld & 7) == 0) && ((((ulong)xr) & 15ul) == 0)) {
            const uint4 u = *(const device uint4*)xr;
            vv[0] = gg_bf2f((ushort)u.x);       vv[1] = gg_bf2f((ushort)(u.x >> 16));
            vv[2] = gg_bf2f((ushort)u.y);       vv[3] = gg_bf2f((ushort)(u.y >> 16));
            vv[4] = gg_bf2f((ushort)u.z);       vv[5] = gg_bf2f((ushort)(u.z >> 16));
            vv[6] = gg_bf2f((ushort)u.w);       vv[7] = gg_bf2f((ushort)(u.w >> 16));
        } else {
            for (int t = 0; t < 8; ++t) vv[t] = gg_bf2f(xr[t]);
        }
    } else {
        for (int t = 0; t < 8; ++t) vv[t] = 0.0f;
    }
    float amax = 0.0f;
    for (int t = 0; t < 8; ++t) amax = max(amax, fabs(vv[t]));
    amax = max(amax, simd_shuffle_xor(amax, (ushort)1));
    amax = max(amax, simd_shuffle_xor(amax, (ushort)2));
    amax = max(amax, simd_shuffle_xor(amax, (ushort)4));
    amax = max(amax, simd_shuffle_xor(amax, (ushort)8));
    const float sc = amax > 0.0f ? precise::divide(amax, 127.0f) : 0.0f;
    const float inv = amax > 0.0f ? precise::divide(127.0f, amax) : 0.0f;
    const float4 q0 = clamp(rint(float4(vv[0], vv[1], vv[2], vv[3]) * inv), -127.0f, 127.0f);
    const float4 q1 = clamp(rint(float4(vv[4], vv[5], vv[6], vv[7]) * inv), -127.0f, 127.0f);
    *(device uint2*)(xq + (long)row * K + col) =
        uint2(as_type<uint>(char4(q0)), as_type<uint>(char4(q1)));
    if (l16 == 0) xs[(long)row * ns4 + (int)tg.x] = sc;
}

[[kernel]] void gg_nax_dense_i8_q128(device signed char* xq [[buffer(0)]],
                                     device const float* xs [[buffer(1)]],
                                     device signed char* wq [[buffer(2)]],
                                     device const float* ws [[buffer(3)]],
                                     device ushort* y [[buffer(4)]],
                                     constant GgMatArgs* a [[buffer(5)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]],
                                     uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const int M = (int)a->M, N = (int)a->N, K = (int)a->K;
    const int ns4 = K / 128;
    const int m0 = (int)tg.x * 64, n0 = (int)tg.y * 128;
    const int mv = gg_tile_min(64, M - m0);
    if (mv <= 0) return;
    using namespace mpp::tensor_ops;
    constexpr auto D = matmul2d_descriptor(64, 128, 128, false, true, false,
                                           matmul2d_descriptor::mode::multiply);
    matmul2d<D, execution_simdgroups<8>> op;
    auto tA0 = tensor(xq + (long)m0 * K, dextents<int32_t, 2>(128, 64), array<int, 2>{1, K});
    auto tB0 = tensor(wq + (long)n0 * K, dextents<int32_t, 2>(128, 128), array<int, 2>{1, K});
    auto cg0 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), int32_t>();
    const short z0 = 0;
    const auto co0 = cg0.get_multidimensional_index(z0);
    const int nbase0 = (int)co0[0], mbase0 = (int)co0[1];
    float4 acc[8];
#pragma unroll
    for (int G = 0; G < 8; ++G) acc[G] = float4(0.0f);
    for (int B = 0; B < ns4; ++B) {
        const int k0 = B * 128;
        auto tA = tensor(xq + (long)m0 * K + k0, dextents<int32_t, 2>(128, 64), array<int, 2>{1, K});
        auto tB = tensor(wq + (long)n0 * K + k0, dextents<int32_t, 2>(128, 128), array<int, 2>{1, K});
        auto cg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, cg);
        const device float* wsr = ws + (long)B * N + n0;
        const float4 wv0 = *(const device float4*)(wsr + nbase0);
        const float4 wv1 = *(const device float4*)(wsr + nbase0 + 64);
        const float x0 = xs[(long)(m0 + mbase0) * ns4 + B];
        const float x1 = xs[(long)(m0 + mbase0 + 8) * ns4 + B];
        const float x2 = xs[(long)(m0 + mbase0 + 32) * ns4 + B];
        const float x3 = xs[(long)(m0 + mbase0 + 40) * ns4 + B];
        acc[0] = fma(float4((float)cg[0], (float)cg[1], (float)cg[2], (float)cg[3]), wv0 * x0, acc[0]);
        acc[1] = fma(float4((float)cg[4], (float)cg[5], (float)cg[6], (float)cg[7]), wv0 * x1, acc[1]);
        acc[2] = fma(float4((float)cg[8], (float)cg[9], (float)cg[10], (float)cg[11]), wv1 * x0, acc[2]);
        acc[3] = fma(float4((float)cg[12], (float)cg[13], (float)cg[14], (float)cg[15]), wv1 * x1, acc[3]);
        acc[4] = fma(float4((float)cg[16], (float)cg[17], (float)cg[18], (float)cg[19]), wv0 * x2, acc[4]);
        acc[5] = fma(float4((float)cg[20], (float)cg[21], (float)cg[22], (float)cg[23]), wv0 * x3, acc[5]);
        acc[6] = fma(float4((float)cg[24], (float)cg[25], (float)cg[26], (float)cg[27]), wv1 * x2, acc[6]);
        acc[7] = fma(float4((float)cg[28], (float)cg[29], (float)cg[30], (float)cg[31]), wv1 * x3, acc[7]);
    }
    device bfloat* yb = (device bfloat*)y;
#define GG_D8Q_STORE(G)                                                                       \
    {                                                                                         \
        const int _m = ((G) >> 2) * 32 + mbase0 + 8 * ((G) & 1);                              \
        const int _nb = nbase0 + 64 * (((G) >> 1) & 1);                                       \
        if (_m < mv) {                                                                        \
            const long _row = (long)(m0 + _m) * a->y_ld + n0 + _nb;                           \
            yb[_row + 0] = bfloat(acc[G].x);                                                  \
            yb[_row + 1] = bfloat(acc[G].y);                                                  \
            yb[_row + 2] = bfloat(acc[G].z);                                                  \
            yb[_row + 3] = bfloat(acc[G].w);                                                  \
        }                                                                                     \
    }
    GG_D8Q_STORE(0) GG_D8Q_STORE(1) GG_D8Q_STORE(2) GG_D8Q_STORE(3)
    GG_D8Q_STORE(4) GG_D8Q_STORE(5) GG_D8Q_STORE(6) GG_D8Q_STORE(7)
#undef GG_D8Q_STORE
}

/* Slice 137: 128-K W4A8 MoE apply lever. Each 32-K unit's weight scale is folded into the
 * decoded int8 codes per 128-K block (requant to S = max db over the block's four 32-K units,
 * SWAR fixed point Q8), so the block runs ONE K=128 int8 matmul2d and ONE scale apply per
 * output instead of four (slice 135's dense q128, applied to MoE). Lossy vs per-32: rel_l2
 * ~1.9e-2 vs m2 (< 3e-2 moe kbench tolerance). RADIANCE_MOE_Q128=0 restores hot/m2. */
constant ushort kRqR8[256] = {
    256, 85, 51, 37, 28, 23, 20, 17, 15, 13, 12, 11, 10, 9, 9, 8,
    85, 256, 154, 110, 85, 70, 59, 51, 45, 40, 37, 33, 31, 28, 26, 25,
    51, 154, 256, 183, 142, 116, 98, 85, 75, 67, 61, 56, 51, 47, 44, 41,
    37, 110, 183, 256, 199, 163, 138, 119, 105, 94, 85, 78, 72, 66, 62, 58,
    28, 85, 142, 199, 256, 209, 177, 154, 136, 121, 110, 100, 92, 85, 79, 74,
    23, 70, 116, 163, 209, 256, 217, 188, 166, 148, 134, 122, 113, 104, 97, 91,
    20, 59, 98, 138, 177, 217, 256, 222, 196, 175, 158, 145, 133, 123, 115, 107,
    17, 51, 85, 119, 154, 188, 222, 256, 226, 202, 183, 167, 154, 142, 132, 124,
    15, 45, 75, 105, 136, 166, 196, 226, 256, 229, 207, 189, 174, 161, 150, 140,
    13, 40, 67, 94, 121, 148, 175, 202, 229, 256, 232, 211, 195, 180, 168, 157,
    12, 37, 61, 85, 110, 134, 158, 183, 207, 232, 256, 234, 215, 199, 185, 173,
    11, 33, 56, 78, 100, 122, 145, 167, 189, 211, 234, 256, 236, 218, 203, 190,
    10, 31, 51, 72, 92, 113, 133, 154, 174, 195, 215, 236, 256, 237, 221, 206,
    9, 28, 47, 66, 85, 104, 123, 142, 161, 180, 199, 218, 237, 256, 238, 223,
    9, 26, 44, 62, 79, 97, 115, 132, 150, 168, 185, 203, 221, 238, 256, 239,
    8, 25, 41, 58, 74, 91, 107, 124, 140, 157, 173, 190, 206, 223, 239, 256,
};

static inline uint gg_q128_swar(uint w, int R) {
    const uint rnd = 0x00800080u;
    const uint x = w & 0x00ff00ffu;
    const uint y = (w >> 8) & 0x00ff00ffu;
    const uint xe = ((x * (uint)R + rnd) >> 8) & 0x00ff00ffu;
    const uint ye = ((y * (uint)R + rnd) >> 8) & 0x00ff00ffu;
    return xe | (ye << 8);
}
template <int T>
static inline uint2 gg_q128_grp(const thread uint* raw, int G, int R) {
    if constexpr (T == 4) {
        const uint gi = gg_byte(raw[1], G);
        const uint sx = (raw[2] >> (7 * G)) & 127u;
        const uint2 gb0 = *(const constant uint2*)(kIq2xxsGrid + 2 * gi);
        const uint2 gb = { gg_q128_swar(gb0.x, R), gg_q128_swar(gb0.y, R) };
        const uint2 m = kSign7P[sx];
        return { (gb.x ^ m.x) + (m.x & 0x01010101u), (gb.y ^ m.y) + (m.y & 0x01010101u) };
    } else {
        const uint cw = raw[1 + (G >> 1)];
        const uint gi0 = gg_byte(cw, 2 * (G & 1)), gi1 = gg_byte(cw, 2 * (G & 1) + 1);
        const uint sx = (raw[3] >> (7 * G)) & 127u;
        const uint2 gb = { gg_q128_swar(kIq3xxsGrid[gi0], R), gg_q128_swar(kIq3xxsGrid[gi1], R) };
        const uint2 m = kSign7P[sx];
        return { (gb.x ^ m.x) + (m.x & 0x01010101u), (gb.y ^ m.y) + (m.y & 0x01010101u) };
    }
}
/* stage 2 units of a 128-K weight row, requantized to S = max(db over the 4 units) */
template <int T, int BMcap>
static inline void gg_q128_stage(const device uchar* wb, const device uchar* w,
                                      constant GgMoeArgs* a, threadgroup signed char* sm_b,
                                      threadgroup float* sm_wsc, int n0, int nv, int rw, int par,
                                      int c0, int rows_cap) {
    threadgroup signed char* brow = sm_b + rw * 128;
    const int u0 = 2 * par;
    threadgroup signed char* dst = brow + 32 * u0;
    if (rw < nv) {
        const long b = (long)(c0 / 256);
        const int bu = (c0 % 256) / 32 + u0;
        const device uchar* blk = wb + (long)(n0 + rw) * a->w_ld + b * ((T == 4) ? 66 : 98);
        const uint d = gg_ld16(blk);
        uint raw[2][4];
        int du_d[2];
#pragma unroll
        for (int du = 0; du < 2; ++du) {
            const int u = bu + du;
            raw[du][0] = d;
            raw[du][1] = gg_ld32(blk + 2 + 8 * u);
            raw[du][2] = gg_ld32(blk + 6 + 8 * u);
            if constexpr (T != 4) raw[du][3] = gg_ld32(blk + 66 + 4 * u);
            if constexpr (T == 4) du_d[du] = (int)(raw[du][2] >> 28);
            else du_d[du] = (int)(raw[du][3] >> 28);
        }
        int mx = du_d[0] > du_d[1] ? du_d[0] : du_d[1];
        const int om = (int)simd_shuffle_xor((uint)mx, 1u);
        if (om > mx) mx = om;
        if (par == 0)
            sm_wsc[rw] = gg_h2f(d) * (0.5f + (float)mx) * ((T == 4) ? 0.25f : 0.5f);
#pragma unroll
        for (int du = 0; du < 2; ++du) {
            const int rid = (int)kRqR8[(du_d[du] << 4) | mx];
            threadgroup signed char* d2 = dst + 32 * du;
#pragma unroll
            for (int G = 0; G < 4; ++G)
                *(threadgroup uint2*)(d2 + 8 * G) = gg_q128_grp<T>(raw[du], G, rid);
        }
    } else {
        for (int k = 0; k < 8; ++k) {
            ((threadgroup uint*)(dst + 0))[k] = 0u;
            ((threadgroup uint*)(dst + 32))[k] = 0u;
        }
        if (par == 0) sm_wsc[rw] = 0.0f;
    }
}

template <int T, int BM>
static inline void gg_q128_tile(device signed char* xq, const device float* xs,
                                     const device uchar* w, const device ulong* wtab,
                                     device ushort* y, constant GgMoeArgs* a,
                                     threadgroup signed char* sm_b, threadgroup float* sm_xsc,
                                     threadgroup float* sm_wsc, uint tid, uint sg, uint lane,
                                     uint gn, uint e, long m0, int rows) {
    constexpr int NG = BM / 8;
    const int N = (int)a->N, K = (int)a->K;
    const int n0 = (int)gn * 128, nv = gg_tile_min(128, N - n0);
    const device uchar* wb = a->table ? (const device uchar*)(ulong)wtab[e]
                                      : w + (long)e * a->w_es;
    const int n_bc = K / 128;
    using namespace mpp::tensor_ops;
    constexpr auto D = matmul2d_descriptor(BM, 128, 128, false, true, false,
                                           matmul2d_descriptor::mode::multiply);
    matmul2d<D, execution_simdgroups<8>> op;
    auto tAd = tensor(xq, dextents<int32_t, 2>(128, BM), array<int, 2>{1, K});
    auto tBd = tensor(sm_b, dextents<int32_t, 2>(128, 128), array<int, 2>{1, 128});
    auto cgd = op.template get_destination_cooperative_tensor<decltype(tAd), decltype(tBd), int32_t>();
    const short z0 = 0;
    const auto co0 = cgd.get_multidimensional_index(z0);
    const int nb0 = (int)co0[0], mb0 = (int)co0[1];
    float4 acc[NG];
#pragma unroll
    for (int G = 0; G < NG; ++G) acc[G] = float4(0.0f);
#define GG_Q128_SUM(CG, ACC, G)                                                               \
    do {                                                                                      \
        const float4 _wv = NG > 2 && (((G) >> 1) & 1) ? wv1 : wv0;                            \
        (ACC) = fma(float4((float)(CG)[4*(G)], (float)(CG)[4*(G)+1], (float)(CG)[4*(G)+2],   \
                           (float)(CG)[4*(G)+3]),                                             \
                    _wv * sm_xsc[((G) >> 2) * 32 + mb0 + 8 * ((G) & 1)],   \
                    (ACC));                                                               \
    } while (0)
    for (int bc = 0; bc < n_bc; ++bc) {
        const int c0 = bc * 128;
        if ((int)tid < BM)
            sm_xsc[tid] = ((int)tid < rows) ? xs[(long)(m0 + tid) * n_bc + bc] : 0.0f;
        gg_q128_stage<T, BM>(wb, w, a, sm_b, sm_wsc, n0, nv, (int)tid >> 1, (int)tid & 1, c0, BM);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 wv0 = *(threadgroup const float4*)(sm_wsc + nb0);
        float4 wv1 = wv0;
        if constexpr (NG > 2) wv1 = *(threadgroup const float4*)(sm_wsc + nb0 + 64);
        auto tB = tensor(sm_b, dextents<int32_t, 2>(128, 128), array<int, 2>{1, 128});
        auto tA = tensor(xq + (long)m0 * K + c0, dextents<int32_t, 2>(128, BM),
                         array<int, 2>{1, K});
        auto cg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, cg);
        GG_Q128_SUM(cg, acc[0], 0);
        if constexpr (NG > 1) GG_Q128_SUM(cg, acc[1], 1);
        if constexpr (NG > 2) { GG_Q128_SUM(cg, acc[2], 2); GG_Q128_SUM(cg, acc[3], 3); }
        if constexpr (NG > 4) {
            GG_Q128_SUM(cg, acc[4], 4); GG_Q128_SUM(cg, acc[5], 5);
            GG_Q128_SUM(cg, acc[6], 6); GG_Q128_SUM(cg, acc[7], 7);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device bfloat* yb = (device bfloat*)y;
#define GG_Q128_ST(ACC, G)                                                                    \
    do {                                                                                      \
        const int _m = ((G) >> 2) * 32 + mb0 + 8 * ((G) & 1);                                 \
        if (_m < rows) {                                                                      \
            const int _nb = nb0 + 64 * (((G) >> 1) & 1);                                      \
            const long _row = (long)(m0 + _m) * a->y_ld + n0;                                 \
            const float4 _av = (ACC);                                                         \
            if (nv == 128 && (a->y_ld & 3) == 0) {                                            \
                uint2 wv2 = { (uint)gg_bf16(_av.x) | ((uint)gg_bf16(_av.y) << 16),            \
                              (uint)gg_bf16(_av.z) | ((uint)gg_bf16(_av.w) << 16) };          \
                *(device uint2*)(yb + _row + _nb) = wv2;                                      \
            } else {                                                                          \
                if (_nb + 0 < nv) yb[_row + _nb + 0] = bfloat(_av.x);                         \
                if (_nb + 1 < nv) yb[_row + _nb + 1] = bfloat(_av.y);                         \
                if (_nb + 2 < nv) yb[_row + _nb + 2] = bfloat(_av.z);                         \
                if (_nb + 3 < nv) yb[_row + _nb + 3] = bfloat(_av.w);                         \
            }                                                                                 \
        }                                                                                     \
    } while (0)
    GG_Q128_ST(acc[0], 0);
    if constexpr (NG > 1) GG_Q128_ST(acc[1], 1);
    if constexpr (NG > 2) { GG_Q128_ST(acc[2], 2); GG_Q128_ST(acc[3], 3); }
    if constexpr (NG > 4) {
        GG_Q128_ST(acc[4], 4); GG_Q128_ST(acc[5], 5);
        GG_Q128_ST(acc[6], 6); GG_Q128_ST(acc[7], 7);
    }
#undef GG_Q128_SUM
#undef GG_Q128_ST
}

template <int T, int BM1>
static inline void gg_q128_pair(device signed char* xq, const device float* xs,
                                     const device uchar* w, const device ulong* wtab,
                                     device ushort* y, constant GgMoeArgs* a,
                                     threadgroup signed char* sm_b, threadgroup float* sm_xsc,
                                     threadgroup float* sm_wsc, uint tid, uint sg, uint lane,
                                     uint gn, uint e, long m0, int rows0, int rows1) {
    constexpr int NG1 = BM1 / 8;
    const int N = (int)a->N, K = (int)a->K;
    const int n0 = (int)gn * 128, nv = gg_tile_min(128, N - n0);
    const device uchar* wb = a->table ? (const device uchar*)(ulong)wtab[e]
                                      : w + (long)e * a->w_es;
    const int n_bc = K / 128;
    using namespace mpp::tensor_ops;
    constexpr auto D0 = matmul2d_descriptor(64, 128, 128, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    constexpr auto D1 = matmul2d_descriptor(BM1, 128, 128, false, true, false,
                                            matmul2d_descriptor::mode::multiply);
    matmul2d<D0, execution_simdgroups<8>> op0;
    matmul2d<D1, execution_simdgroups<8>> op1;
    auto tAd0 = tensor(xq, dextents<int32_t, 2>(128, 64), array<int, 2>{1, K});
    auto tAd1 = tensor(xq, dextents<int32_t, 2>(128, BM1), array<int, 2>{1, K});
    auto tBd = tensor(sm_b, dextents<int32_t, 2>(128, 128), array<int, 2>{1, 128});
    auto cgd0 = op0.template get_destination_cooperative_tensor<decltype(tAd0), decltype(tBd), int32_t>();
    auto cgd1 = op1.template get_destination_cooperative_tensor<decltype(tAd1), decltype(tBd), int32_t>();
    const short z0 = 0;
    const auto co0 = cgd0.get_multidimensional_index(z0);
    const auto co1 = cgd1.get_multidimensional_index(z0);
    const int nb0 = (int)co0[0], mb0 = (int)co0[1];
    const int nb1 = (int)co1[0], mb1 = (int)co1[1];
    const long tail0 = m0 + rows0;
    float4 acc0[8], acc1[NG1];
#pragma unroll
    for (int G = 0; G < 8; ++G) acc0[G] = float4(0.0f);
#pragma unroll
    for (int G = 0; G < NG1; ++G) acc1[G] = float4(0.0f);
#define GG_Q128P_SUM(CG, ACC, G, MB, WV0, WV1, ROWS, XOFF)                                    \
    do {                                                                                      \
        const int _m = ((G) >> 2) * 32 + (MB) + 8 * ((G) & 1);                                \
        if (_m < (ROWS)) {                                                                    \
            const float4 _wv = ((G) >> 1) & 1 ? (WV1) : (WV0);                                \
            (ACC) = fma(float4((float)(CG)[4*(G)], (float)(CG)[4*(G)+1], (float)(CG)[4*(G)+2],\
                               (float)(CG)[4*(G)+3]),                                         \
                        _wv * sm_xsc[(XOFF) + _m], (ACC));                                    \
        }                                                                                     \
    } while (0)
#define GG_Q128P_ST(ACC, G, MB, NB, ROW0, ROWS)                                               \
    do {                                                                                      \
        const int _m = ((G) >> 2) * 32 + (MB) + 8 * ((G) & 1);                                \
        if (_m < (ROWS)) {                                                                    \
            const int _nb = (NB) + 64 * (((G) >> 1) & 1);                                     \
            const long _row = (long)((ROW0) + _m) * a->y_ld + n0;                             \
            const float4 _av = (ACC);                                                         \
            if (nv == 128 && (a->y_ld & 3) == 0) {                                            \
                uint2 wv2 = { (uint)gg_bf16(_av.x) | ((uint)gg_bf16(_av.y) << 16),            \
                              (uint)gg_bf16(_av.z) | ((uint)gg_bf16(_av.w) << 16) };          \
                *(device uint2*)(yb + _row + _nb) = wv2;                                      \
            } else {                                                                          \
                if (_nb + 0 < nv) yb[_row + _nb + 0] = bfloat(_av.x);                         \
                if (_nb + 1 < nv) yb[_row + _nb + 1] = bfloat(_av.y);                         \
                if (_nb + 2 < nv) yb[_row + _nb + 2] = bfloat(_av.z);                         \
                if (_nb + 3 < nv) yb[_row + _nb + 3] = bfloat(_av.w);                         \
            }                                                                                 \
        }                                                                                     \
    } while (0)
    for (int bc = 0; bc < n_bc; ++bc) {
        const int c0 = bc * 128;
        if ((int)tid < 64)
            sm_xsc[tid] = ((int)tid < rows0) ? xs[(long)(m0 + tid) * n_bc + bc] : 0.0f;
        else if ((int)tid < 64 + BM1) {
            const int j = (int)tid - 64;
            sm_xsc[tid] = (j < rows1) ? xs[(long)(tail0 + j) * n_bc + bc] : 0.0f;
        }
        gg_q128_stage<T, 64>(wb, w, a, sm_b, sm_wsc, n0, nv, (int)tid >> 1, (int)tid & 1, c0, 64);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float4 wv00 = *(threadgroup const float4*)(sm_wsc + nb0);
        const float4 wv01 = *(threadgroup const float4*)(sm_wsc + nb0 + 64);
        const float4 wv10 = *(threadgroup const float4*)(sm_wsc + nb1);
        float4 wv11 = wv10;
        if constexpr (BM1 > 16) wv11 = *(threadgroup const float4*)(sm_wsc + nb1 + 64);
        auto tB = tensor(sm_b, dextents<int32_t, 2>(128, 128), array<int, 2>{1, 128});
        auto tA0 = tensor(xq + (long)m0 * K + c0, dextents<int32_t, 2>(128, 64), array<int, 2>{1, K});
        auto cg0 = op0.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB), int32_t>();
        op0.run(tA0, tB, cg0);
        GG_Q128P_SUM(cg0, acc0[0], 0, mb0, wv00, wv01, rows0, 0);
        GG_Q128P_SUM(cg0, acc0[1], 1, mb0, wv00, wv01, rows0, 0);
        GG_Q128P_SUM(cg0, acc0[2], 2, mb0, wv00, wv01, rows0, 0);
        GG_Q128P_SUM(cg0, acc0[3], 3, mb0, wv00, wv01, rows0, 0);
        GG_Q128P_SUM(cg0, acc0[4], 4, mb0, wv00, wv01, rows0, 0);
        GG_Q128P_SUM(cg0, acc0[5], 5, mb0, wv00, wv01, rows0, 0);
        GG_Q128P_SUM(cg0, acc0[6], 6, mb0, wv00, wv01, rows0, 0);
        GG_Q128P_SUM(cg0, acc0[7], 7, mb0, wv00, wv01, rows0, 0);
        auto tA1 = tensor(xq + tail0 * K + c0, dextents<int32_t, 2>(128, BM1), array<int, 2>{1, K});
        auto cg1 = op1.template get_destination_cooperative_tensor<decltype(tA1), decltype(tB), int32_t>();
        op1.run(tA1, tB, cg1);
        GG_Q128P_SUM(cg1, acc1[0], 0, mb1, wv10, wv11, rows1, 64);
        GG_Q128P_SUM(cg1, acc1[1], 1, mb1, wv10, wv11, rows1, 64);
        if constexpr (NG1 > 2) {
            GG_Q128P_SUM(cg1, acc1[2], 2, mb1, wv10, wv11, rows1, 64);
            GG_Q128P_SUM(cg1, acc1[3], 3, mb1, wv10, wv11, rows1, 64);
        }
        if constexpr (NG1 > 4) {
            GG_Q128P_SUM(cg1, acc1[4], 4, mb1, wv10, wv11, rows1, 64);
            GG_Q128P_SUM(cg1, acc1[5], 5, mb1, wv10, wv11, rows1, 64);
            GG_Q128P_SUM(cg1, acc1[6], 6, mb1, wv10, wv11, rows1, 64);
            GG_Q128P_SUM(cg1, acc1[7], 7, mb1, wv10, wv11, rows1, 64);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device bfloat* yb = (device bfloat*)y;
    GG_Q128P_ST(acc0[0], 0, mb0, nb0, m0, rows0);
    GG_Q128P_ST(acc0[1], 1, mb0, nb0, m0, rows0);
    GG_Q128P_ST(acc0[2], 2, mb0, nb0, m0, rows0);
    GG_Q128P_ST(acc0[3], 3, mb0, nb0, m0, rows0);
    GG_Q128P_ST(acc0[4], 4, mb0, nb0, m0, rows0);
    GG_Q128P_ST(acc0[5], 5, mb0, nb0, m0, rows0);
    GG_Q128P_ST(acc0[6], 6, mb0, nb0, m0, rows0);
    GG_Q128P_ST(acc0[7], 7, mb0, nb0, m0, rows0);
    GG_Q128P_ST(acc1[0], 0, mb1, nb1, tail0, rows1);
    GG_Q128P_ST(acc1[1], 1, mb1, nb1, tail0, rows1);
    if constexpr (NG1 > 2) {
        GG_Q128P_ST(acc1[2], 2, mb1, nb1, tail0, rows1);
        GG_Q128P_ST(acc1[3], 3, mb1, nb1, tail0, rows1);
    }
    if constexpr (NG1 > 4) {
        GG_Q128P_ST(acc1[4], 4, mb1, nb1, tail0, rows1);
        GG_Q128P_ST(acc1[5], 5, mb1, nb1, tail0, rows1);
        GG_Q128P_ST(acc1[6], 6, mb1, nb1, tail0, rows1);
        GG_Q128P_ST(acc1[7], 7, mb1, nb1, tail0, rows1);
    }
#undef GG_Q128P_SUM
#undef GG_Q128P_ST
}

/* Slice 146: 64-col warp-active Q128 tile ("wide" NAX MoE, mlx-serve gather_qmm_int8_nax
 * layout: SM=16, BN=64, GS=128, execution_simdgroup). A 256-thread threadgroup owns one
 * 64-col weight panel and walks an expert's rows in 128-row chunks; each of the 8 warps
 * runs its OWN 16x64x128 int8 matmul2d (warp-uniform `m < rows` guard) on the shared
 * decoded panel, so idle warps skip the MMA while still staging the panel. That cuts the
 * padded-MMA waste of the 8-warp cooperative tile from ceil(rows/64) ops down to
 * ceil(rows/16) warp tiles (row granularity 16, no tail padding past 128 except 16-row),
 * with the same staged bytes: panels are 64 cols x 128 K (8 KB) and are double-buffered,
 * one barrier per 128-K block (staging of block bc+1 overlaps MMA of block bc in the
 * inactive warps). Destination layout (verified from the mlx-serve M5 NAX kernel):
 *   fm = ((lane>>1)&3) + (lane>>4)*4;  fn = (lane&1) + 2*((lane>>3)&1);
 *   C[i] with i = c*8 + r*4 is a float4 over cols d=4*fn+16*c + j (j=0..3) at row fm+8*r.
 * Same q128 requant/multiply order as slice 137 -> bit-identical to gg_q128_* (int32 MMA
 * is exact integer; float fma chain per 128-K block is bc=0..n_bc-1). RADIANCE_MOE_Q128W=0
 * rolls back to the slice-137 q128 kernel. Requires N % 64 == 0 and K % 128 == 0. */
#define Q128W_PITCH 144  /* 128 K bytes + 16 pad (mlx-serve bank-conflict pitch) */

template <int T>
static inline void gg_q128_stage64(const device uchar* wb, const device uchar* w,
                                   constant GgMoeArgs* a, threadgroup signed char* sm_b,
                                   threadgroup float* sm_wsc, int n0, int c0, int tid) {
    const int rw = tid >> 2, par = (tid >> 1) & 1, hf = tid & 1;
    threadgroup signed char* brow = sm_b + rw * Q128W_PITCH;
    const int u0 = 2 * par;
    threadgroup signed char* dst = brow + 32 * u0;
    const long b = (long)(c0 / 256);
    const int bu = (c0 % 256) / 32 + u0;
    const device uchar* blk = wb + (long)(n0 + rw) * a->w_ld + b * ((T == 4) ? 66 : 98);
    const uint d = gg_ld16(blk);
    uint raw[2][4];
    int du_d[2];
#pragma unroll
    for (int du = 0; du < 2; ++du) {
        const int u = bu + du;
        raw[du][0] = d;
        raw[du][1] = gg_ld32(blk + 2 + 8 * u);
        raw[du][2] = gg_ld32(blk + 6 + 8 * u);
        if constexpr (T != 4) raw[du][3] = gg_ld32(blk + 66 + 4 * u);
        if constexpr (T == 4) du_d[du] = (int)(raw[du][2] >> 28);
        else du_d[du] = (int)(raw[du][3] >> 28);
    }
    int mx = du_d[0] > du_d[1] ? du_d[0] : du_d[1];
    const int om = (int)simd_shuffle_xor((uint)mx, 2u);  /* other parity pair (lanes tid^2) */
    if (om > mx) mx = om;
    if ((tid & 3) == 0)
        sm_wsc[rw] = gg_h2f(d) * (0.5f + (float)mx) * ((T == 4) ? 0.25f : 0.5f);
#pragma unroll
    for (int du = 0; du < 2; ++du) {
        const int rid = (int)kRqR8[(du_d[du] << 4) | mx];
        threadgroup signed char* d2 = dst + 32 * du;
        for (int G = 2 * hf; G < 2 * hf + 2; ++G)
            *(threadgroup uint2*)(d2 + 8 * G) = gg_q128_grp<T>(raw[du], G, rid);
    }
}

template <int T>
static inline void gg_q128_w_chunk(device signed char* xq, const device float* xs,
                                   const device uchar* w, const device ulong* wtab,
                                   device ushort* y, constant GgMoeArgs* a,
                                   threadgroup signed char* sm_b, threadgroup float* sm_xsc,
                                   threadgroup float* sm_wsc, uint tid, uint sg, uint lane,
                                   uint gn, uint e, long m0, int rows) {
    const int K = (int)a->K;
    const int n0 = (int)gn * 64;
    const int n_bc = K / 128;
    const device uchar* wb = a->table ? (const device uchar*)(ulong)wtab[e]
                                      : w + (long)e * a->w_es;
    using namespace mpp::tensor_ops;
    const int m = (int)sg * 16;
    const bool active = m < rows;  /* warp-uniform: idle warps skip MMA only */
    const uint fm = ((lane >> 1) & 3) + (lane >> 4) * 4;
    const uint fn = (lane & 1) + 2 * ((lane >> 3) & 1);
    constexpr auto D = matmul2d_descriptor(16, 64, 128, false, true, false,
                                           matmul2d_descriptor::mode::multiply);
    matmul2d<D, execution_simdgroup> op;
    float4 acc[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = float4(0.0f);
    if ((int)tid < 128)
        sm_xsc[tid] = ((int)tid < rows) ? xs[(long)(m0 + tid) * n_bc] : 0.0f;
    gg_q128_stage64<T>(wb, w, a, sm_b, sm_wsc, n0, 0, (int)tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int bc = 0; bc < n_bc; ++bc) {
        const int cur = bc & 1, nxt = cur ^ 1;
        if (active) {
            threadgroup signed char* bbuf = sm_b + cur * 64 * Q128W_PITCH;
            auto tA = tensor(xq + (long)(m0 + m) * K + bc * 128, dextents<int32_t, 2>(128, 16),
                             array<int, 2>{1, K});
            auto tB = tensor(bbuf, dextents<int32_t, 2>(128, 64), array<int, 2>{1, Q128W_PITCH});
            auto cg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
            op.run(tA, tB, cg);
            const threadgroup float* wsc = sm_wsc + cur * 64;
            const threadgroup float* xsc = sm_xsc + cur * 128;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float4 wv = *(threadgroup const float4*)(wsc + 4 * (int)fn + 16 * c);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float xsr = xsc[m + (int)fm + 8 * r];
                    const int i = c * 8 + r * 4;
                    const float4 dot = float4((float)cg[i], (float)cg[i + 1],
                                              (float)cg[i + 2], (float)cg[i + 3]);
                    acc[r][c] = fma(dot, wv * xsr, acc[r][c]);
                }
            }
        }
        if (bc + 1 < n_bc) {
            if ((int)tid < 128)
                sm_xsc[nxt * 128 + tid] = ((int)tid < rows)
                    ? xs[(long)(m0 + tid) * n_bc + bc + 1] : 0.0f;
            gg_q128_stage64<T>(wb, w, a, sm_b + nxt * 64 * Q128W_PITCH,
                               sm_wsc + nxt * 64, n0, (bc + 1) * 128, (int)tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        device bfloat* yb = (device bfloat*)y;
        const int y_ld = (int)a->y_ld;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int rowlocal = m + (int)fm + 8 * r;
            if (rowlocal < rows) {
                const long row = (long)(m0 + rowlocal) * y_ld + n0;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int d = 4 * (int)fn + 16 * c;
                    const float4 v = acc[r][c];
                    if ((y_ld & 3) == 0) {
                        uint2 w2 = { (uint)gg_bf16(v.x) | ((uint)gg_bf16(v.y) << 16),
                                     (uint)gg_bf16(v.z) | ((uint)gg_bf16(v.w) << 16) };
                        *(device uint2*)(yb + row + d) = w2;
                    } else {
                        yb[row + d + 0] = bfloat(v.x);
                        yb[row + d + 1] = bfloat(v.y);
                        yb[row + d + 2] = bfloat(v.z);
                        yb[row + d + 3] = bfloat(v.w);
                    }
                }
            }
        }
    }
}

#define GG_NAX_MOE_DEV_Q128W_KERNEL(NAME, T)                                                  \
[[kernel]] void NAME(device signed char* xq [[buffer(0)]],                                  \
                     device const float* xs [[buffer(1)]],                                   \
                     const device uchar* w [[buffer(2)]],                                    \
                     const device ulong* wtab [[buffer(3)]],                                 \
                     const device int* off [[buffer(4)]], device ushort* y [[buffer(5)]],    \
                     constant GgMoeArgs* a [[buffer(6)]],                                    \
                     uint2 tg [[threadgroup_position_in_grid]],                              \
                     uint tid [[thread_index_in_threadgroup]],                               \
                     uint sg [[simdgroup_index_in_threadgroup]],                             \
                     uint lane [[thread_index_in_simdgroup]]) {                              \
    threadgroup signed char sm_b[2 * 64 * Q128W_PITCH];                                     \
    threadgroup float sm_xsc[2 * 128];                                                       \
    threadgroup float sm_wsc[2 * 64];                                                        \
    const long hrows = ((int)tg.y < (int)a->ne) ? (off[tg.y + 1] - off[tg.y]) : 0;           \
    long m0 = off[tg.y < (int)a->ne ? (int)tg.y : 0];                                        \
    long rem = hrows;                                                                        \
    while (rem > 0) {                                                                        \
        const int rows = rem > 128 ? 128 : (int)rem;                                         \
        gg_q128_w_chunk<T>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,                       \
                           tid, sg, lane, tg.x, tg.y, m0, rows);                             \
        m0 += rows; rem -= rows;                                                             \
    }                                                                                        \
}
GG_NAX_MOE_DEV_Q128W_KERNEL(gg_nax_moe_dev_iq2_q128w, 4)
GG_NAX_MOE_DEV_Q128W_KERNEL(gg_nax_moe_dev_iq3_q128w, 6)

#define GG_NAX_MOE_DEV_Q128_KERNEL(NAME, T)                                                 \
[[kernel]] void NAME(device signed char* xq [[buffer(0)]],                                 \
                     device const float* xs [[buffer(1)]],                                  \
                     const device uchar* w [[buffer(2)]],                                   \
                     const device ulong* wtab [[buffer(3)]],                                \
                     const device int* off [[buffer(4)]], device ushort* y [[buffer(5)]],   \
                     constant GgMoeArgs* a [[buffer(6)]],                                   \
                     uint2 tg [[threadgroup_position_in_grid]],                             \
                     uint tid [[thread_index_in_threadgroup]],                              \
                     uint sg [[simdgroup_index_in_threadgroup]],                            \
                     uint lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup signed char sm_b[128 * 128];                                                \
    threadgroup float sm_xsc[128];                                                          \
    threadgroup float sm_wsc[128];                                                          \
    const long hrows = ((int)tg.y < (int)a->ne) ? (off[tg.y + 1] - off[tg.y]) : 0;          \
    long m0 = off[tg.y < (int)a->ne ? (int)tg.y : 0];                                       \
    long rem = hrows;                                                                       \
    while (rem > 0) {                                                                       \
        if (rem > 96) {                                                                     \
            const int nr = rem > 128 ? 128 : (int)rem;                                      \
            gg_q128_pair<T, 64>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,           \
                                     tid, sg, lane, tg.x, tg.y, m0, 64, nr - 64);           \
            m0 += nr; rem -= nr;                                                            \
        } else if (rem > 80) {                                                              \
            gg_q128_pair<T, 32>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,           \
                                     tid, sg, lane, tg.x, tg.y, m0, 64, (int)rem - 64);     \
            rem = 0;                                                                        \
        } else if (rem > 64) {                                                              \
            gg_q128_pair<T, 16>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,           \
                                     tid, sg, lane, tg.x, tg.y, m0, 64, (int)rem - 64);     \
            rem = 0;                                                                        \
        } else if (rem > 32) {                                                              \
            gg_q128_tile<T, 64>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,           \
                                     tid, sg, lane, tg.x, tg.y, m0, (int)rem);              \
            rem = 0;                                                                        \
        } else if (rem > 16) {                                                              \
            gg_q128_tile<T, 32>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,           \
                                     tid, sg, lane, tg.x, tg.y, m0, (int)rem);              \
            rem = 0;                                                                        \
        } else if (rem > 8) {                                                               \
            gg_q128_tile<T, 16>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,           \
                                     tid, sg, lane, tg.x, tg.y, m0, (int)rem);              \
            rem = 0;                                                                        \
        } else {                                                                            \
            gg_q128_tile<T, 8>(xq, xs, w, wtab, y, a, sm_b, sm_xsc, sm_wsc,            \
                                    tid, sg, lane, tg.x, tg.y, m0, (int)rem);               \
            rem = 0;                                                                        \
        }                                                                                   \
    }                                                                                       \
}
GG_NAX_MOE_DEV_Q128_KERNEL(gg_nax_moe_dev_iq2_q128, 4)
GG_NAX_MOE_DEV_Q128_KERNEL(gg_nax_moe_dev_iq3_q128, 6)

/* ============================ slice 120: Mistral i8a8h rows (Metal) ============================
 * gemm_nt_q i8a8h: int8 rotated-128 codes with a bf16 scale per (row, 128 K); the activation is
 * had_quant_act_i8g's int8 code + f32 scale pair. Both blocks accumulate int32 (exact), fold at
 * the 128-group end in libref's ((sub * xs) * ws) order with FMA contraction off (bit-exact).
 * logits_gemm: int8 (or bf16) head, N=262144 K=3072, one warp a vocab row, MT tokens a warp. */
#pragma clang fp contract(off)

struct GgI8A8Args {
    long x_ld, w_ld, y_ld, xs_ld, ws_ld, M, N, K;
    long xoff, woff, xsoff, wsoff, yoff;
};
struct GgLogitsArgs {
    long x_ld, w_ld, ws_ld, y_ld, M, N, K;
    long xoff, woff, wsoff, yoff;
    int wmode;                 /* 0 bf16 weight, 1 int8 codes + scale */
    int smode;                 /* 0 bf16, 1 f16, 2 f32 scale */
};

[[kernel]] void gg_nax_gemm_i8a8h(device signed char* xq [[buffer(0)]],
                                  device const float* xs [[buffer(1)]],
                                  device signed char* wq [[buffer(2)]],
                                  device const ushort* ws [[buffer(3)]],
                                  device ushort* y [[buffer(4)]],
                                  constant GgI8A8Args* a [[buffer(5)]],
                                  uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint sg [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    xq = (device signed char*)((device uchar*)xq + a->xoff);
    xs = (device const float*)((const device uchar*)xs + a->xsoff);
    wq = (device signed char*)((device uchar*)wq + a->woff);
    ws = (device const ushort*)((const device uchar*)ws + a->wsoff);
    y  = (device ushort*)((device uchar*)y + a->yoff);
    const int M = (int)a->M, N = (int)a->N, K = (int)a->K;
    const int ns4 = K / 128, xld = (int)a->x_ld, wld = (int)a->w_ld;
    const int m0 = (int)tg.x * 64, n0 = (int)tg.y * 128;
    const int mv = gg_tile_min(64, M - m0);
    if (mv <= 0) return;
    using namespace mpp::tensor_ops;
    constexpr auto D = matmul2d_descriptor(64, 128, 128, false, true, false,
                                           matmul2d_descriptor::mode::multiply);
    matmul2d<D, execution_simdgroups<8>> op;
    auto tA0 = tensor(xq + (long)m0 * xld, dextents<int32_t, 2>(128, 64), array<int, 2>{1, xld});
    auto tB0 = tensor(wq + (long)n0 * wld, dextents<int32_t, 2>(128, 128), array<int, 2>{1, wld});
    auto cg0 = op.template get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), int32_t>();
    const short z0 = 0;
    const auto co0 = cg0.get_multidimensional_index(z0);
    const int nbase0 = (int)co0[0], mbase0 = (int)co0[1];
    float4 acc[8];
#pragma unroll
    for (int G = 0; G < 8; ++G) acc[G] = float4(0.0f);
    for (int B = 0; B < ns4; ++B) {
        const int k0 = B * 128;
        auto tA = tensor(xq + (long)m0 * xld + k0, dextents<int32_t, 2>(128, 64), array<int, 2>{1, xld});
        auto tB = tensor(wq + (long)n0 * wld + k0, dextents<int32_t, 2>(128, 128), array<int, 2>{1, wld});
        auto cg = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
        op.run(tA, tB, cg);
        const int wn = n0 + nbase0;
        const float4 wv0 = float4(gg_bf2f(ws[(long)(wn + 0) * a->ws_ld + B]),
                                  gg_bf2f(ws[(long)(wn + 1) * a->ws_ld + B]),
                                  gg_bf2f(ws[(long)(wn + 2) * a->ws_ld + B]),
                                  gg_bf2f(ws[(long)(wn + 3) * a->ws_ld + B]));
        const float4 wv1 = float4(gg_bf2f(ws[(long)(wn + 64) * a->ws_ld + B]),
                                  gg_bf2f(ws[(long)(wn + 65) * a->ws_ld + B]),
                                  gg_bf2f(ws[(long)(wn + 66) * a->ws_ld + B]),
                                  gg_bf2f(ws[(long)(wn + 67) * a->ws_ld + B]));
        const float x0 = xs[(long)(m0 + mbase0) * a->xs_ld + B];
        const float x1 = xs[(long)(m0 + mbase0 + 8) * a->xs_ld + B];
        const float x2 = xs[(long)(m0 + mbase0 + 32) * a->xs_ld + B];
        const float x3 = xs[(long)(m0 + mbase0 + 40) * a->xs_ld + B];
        const float4 p0 = float4((float)cg[0], (float)cg[1], (float)cg[2], (float)cg[3]) * x0;
        const float4 p1 = float4((float)cg[4], (float)cg[5], (float)cg[6], (float)cg[7]) * x1;
        const float4 p2 = float4((float)cg[8], (float)cg[9], (float)cg[10], (float)cg[11]) * x0;
        const float4 p3 = float4((float)cg[12], (float)cg[13], (float)cg[14], (float)cg[15]) * x1;
        const float4 p4 = float4((float)cg[16], (float)cg[17], (float)cg[18], (float)cg[19]) * x2;
        const float4 p5 = float4((float)cg[20], (float)cg[21], (float)cg[22], (float)cg[23]) * x3;
        const float4 p6 = float4((float)cg[24], (float)cg[25], (float)cg[26], (float)cg[27]) * x2;
        const float4 p7 = float4((float)cg[28], (float)cg[29], (float)cg[30], (float)cg[31]) * x3;
        acc[0] = acc[0] + p0 * wv0;
        acc[1] = acc[1] + p1 * wv0;
        acc[2] = acc[2] + p2 * wv1;
        acc[3] = acc[3] + p3 * wv1;
        acc[4] = acc[4] + p4 * wv0;
        acc[5] = acc[5] + p5 * wv0;
        acc[6] = acc[6] + p6 * wv1;
        acc[7] = acc[7] + p7 * wv1;
    }
    device bfloat* yb = (device bfloat*)y;
#define GG_I8AH_STORE(G)                                                                      \
    {                                                                                         \
        const int _m = ((G) >> 2) * 32 + mbase0 + 8 * ((G) & 1);                              \
        const int _nb = nbase0 + 64 * (((G) >> 1) & 1);                                       \
        if (_m < mv) {                                                                        \
            const long _row = (long)(m0 + _m) * a->y_ld + n0 + _nb;                           \
            yb[_row + 0] = bfloat(acc[G].x);                                                  \
            yb[_row + 1] = bfloat(acc[G].y);                                                  \
            yb[_row + 2] = bfloat(acc[G].z);                                                  \
            yb[_row + 3] = bfloat(acc[G].w);                                                  \
        }                                                                                     \
    }
    GG_I8AH_STORE(0) GG_I8AH_STORE(1) GG_I8AH_STORE(2) GG_I8AH_STORE(3)
    GG_I8AH_STORE(4) GG_I8AH_STORE(5) GG_I8AH_STORE(6) GG_I8AH_STORE(7)
#undef GG_I8AH_STORE
}

static inline int gg_wsum(int v) {
    v += simd_shuffle_xor(v, (ushort)16);
    v += simd_shuffle_xor(v, (ushort)8);
    v += simd_shuffle_xor(v, (ushort)4);
    v += simd_shuffle_xor(v, (ushort)2);
    v += simd_shuffle_xor(v, (ushort)1);
    return v;
}

/* Small-M (decode/verify) i8a8h GEMM: one simdgroup a weight column (coalesced 128-group row
 * reads), 8 rows tiled per threadgroup. Lane l owns 4 K; the int32 partial is reduced across
 * the warp and folded in libref order, so bit-exact with the reference. */
[[kernel]] void gg_i8a8h_row(device signed char* xq [[buffer(0)]],
                             device const float* xs [[buffer(1)]],
                             device signed char* wq [[buffer(2)]],
                             device const ushort* ws [[buffer(3)]],
                             device ushort* y [[buffer(4)]],
                             constant GgI8A8Args* a [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    xq = (device signed char*)((device uchar*)xq + a->xoff);
    xs = (device const float*)((const device uchar*)xs + a->xsoff);
    wq = (device signed char*)((device uchar*)wq + a->woff);
    ws = (device const ushort*)((const device uchar*)ws + a->wsoff);
    y  = (device ushort*)((device uchar*)y + a->yoff);
    const int M = (int)a->M, N = (int)a->N, K = (int)a->K;
    const uint lane = tid & 31u, warp = tid >> 5;
    const int n = (int)tg.x * 4 + (int)warp;
    if (n >= N) return;
    const int m0 = (int)tg.y * 8;
    const int cnt = gg_tile_min(8, M - m0);
    if (cnt <= 0) return;
    const int ns4 = K / 128;
    const device signed char* wr = wq + (long)n * a->w_ld;
    const device ushort* wsr = ws + (long)n * a->ws_ld;
    float acc[8];
#pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int g = 0; g < ns4; ++g) {
        int dot[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) dot[t] = 0;
        const int k0 = g * 128 + (int)lane * 4;
        const int wc0 = wr[k0 + 0], wc1 = wr[k0 + 1], wc2 = wr[k0 + 2], wc3 = wr[k0 + 3];
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < cnt) {
                const device signed char* xr = xq + (long)(m0 + t) * a->x_ld + k0;
                dot[t] = wc0 * (int)xr[0] + wc1 * (int)xr[1] + wc2 * (int)xr[2] + wc3 * (int)xr[3];
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < cnt) dot[t] = gg_wsum(dot[t]);
        const float wsv = gg_bf2f(wsr[g]);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < cnt) {
                const float xsv = xs[(long)(m0 + t) * a->xs_ld + g];
                const float sub = (float)dot[t];
                acc[t] = acc[t] + ((sub * xsv) * wsv);
            }
        }
    }
    if (lane == 0) {
        device bfloat* yb = (device bfloat*)(y + (long)m0 * a->y_ld + n);
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t < cnt) yb[(long)t * a->y_ld] = bfloat(acc[t]);
    }
}

/* ---- w2a8 (Mistral's 2-bit MTP draft head): the weight is libr4d's r4d.w2a8.frag.g128
 * tile-major layout and the (scale, zero) operand r4d.w2a8.sz.g128. One thread owns one
 * vocabulary column, its tile row r = n % 16; the group's 16-row tile block is 512 bytes =
 * 32 lanes of 16 bytes (lane lh*16+r, dwords d=0..3, sixteen 2-bit fields each). Field
 * 4q+hi+2h of dword d at lane lh*16+r is column 32d+16h+8hi+4lh+q; the activation holds
 * quant_act_i8's step order (bits 2,3 swapped), which lands four consecutive bytes per
 * (d,h,hi,lh) at 32d+16h+8lh+4hi+q, so a dword's 16 codes are 8 coalesced 4-byte reads.
 * The dot is exact int32 per 128-group and folded in libref's order, so bit-exact. */
struct GgW2A8Args {
    long x_ld, y_ld, xs_ld, M, N, K;
    long xoff, woff, xsoff, wsoff, yoff, asumoff;
};

template <int MT>
static inline void gg_w2a8_body(device const signed char* xq, device const float* xs,
                                device const uchar* wq, device const uint* ws,
                                device ushort* y, device const float* asum,
                                constant GgW2A8Args* a, uint2 tg, uint tid) {
    xq = (device const signed char*)((const device uchar*)xq + a->xoff);
    xs = (device const float*)((const device uchar*)xs + a->xsoff);
    wq = wq + a->woff;
    ws = (device const uint*)((const device uchar*)ws + a->wsoff);
    y  = (device ushort*)((device uchar*)y + a->yoff);
    asum = (device const float*)((const device uchar*)asum + a->asumoff);
    const int M = (int)a->M, N = (int)a->N;
    const long K = a->K, kpb = K / 128;
    const int n = (int)tg.x * 128 + (int)tid;
    if (n >= N) return;
    const int m0 = (int)tg.y * MT;
    const int cnt = gg_tile_min(MT, M - m0);
    if (cnt <= 0) return;
    const long t = n / 16, r = n % 16;
    const long mpad = ((long)M + 15) / 16 * 16;
    const device uchar* wbase = wq + t * kpb * 512;
    float acc[MT];
#pragma unroll
    for (int j = 0; j < MT; ++j) acc[j] = 0.0f;
    for (long kb = 0; kb < kpb; ++kb) {
        const device uchar* blk = wbase + kb * 512;
        int is[MT];
#pragma unroll
        for (int j = 0; j < MT; ++j) is[j] = 0;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
#pragma unroll
            for (int lh = 0; lh < 2; ++lh) {
                const uint w = *(const device uint*)(blk + (lh ? 256 : 0) + r * 16 + d * 4);
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint c4 = (w >> (2 * s)) & 0x03030303u;
                    const long xb = kb * 128 + 32 * d + 16 * (s >> 1) + 8 * lh + 4 * (s & 1);
#pragma unroll
                    for (int j = 0; j < MT; ++j) {
                        if (j < cnt) {
                            const device signed char* xr = xq + (long)(m0 + j) * a->x_ld + xb;
                            is[j] += (int)(c4 & 3u) * (int)xr[0] + (int)((c4 >> 8) & 3u) * (int)xr[1] +
                                     (int)((c4 >> 16) & 3u) * (int)xr[2] + (int)(c4 >> 24) * (int)xr[3];
                        }
                    }
                }
            }
        }
        const uint dw = ws[(t * kpb + kb) * 16 + r];
        const float wsc = gg_h2f(dw & 0xffffu);
        const float zp = -gg_h2f(dw >> 16) - 1024.0f;
#pragma unroll
        for (int j = 0; j < MT; ++j) {
            if (j < cnt) {
                const float xsv = xs[(long)(m0 + j) * a->xs_ld];
                const float sub = (float)is[j] - zp * asum[kb * mpad + m0 + j];
                acc[j] = acc[j] + ((sub * xsv) * wsc);
            }
        }
    }
    device bfloat* yb = (device bfloat*)y;
#pragma unroll
    for (int j = 0; j < MT; ++j)
        if (j < cnt) yb[(long)(m0 + j) * a->y_ld + n] = bfloat(acc[j]);
}

#define GG_W2A8_KERNEL(NAME, MT)                                                              \
[[kernel]] void NAME(device const signed char* xq [[buffer(0)]],                             \
                     device const float* xs [[buffer(1)]],                                   \
                     device const uchar* wq [[buffer(2)]],                                   \
                     device const uint* ws [[buffer(3)]],                                    \
                     device ushort* y [[buffer(4)]],                                         \
                     device const float* asum [[buffer(5)]],                                 \
                     constant GgW2A8Args* a [[buffer(6)]],                                   \
                     uint2 tg [[threadgroup_position_in_grid]],                              \
                     uint tid [[thread_index_in_threadgroup]]) {                             \
    gg_w2a8_body<MT>(xq, xs, wq, ws, y, asum, a, tg, tid);                                   \
}
GG_W2A8_KERNEL(gg_w2a8_gemv1, 1)
GG_W2A8_KERNEL(gg_w2a8_gemv2, 2)
GG_W2A8_KERNEL(gg_w2a8_gemv4, 4)
#undef GG_W2A8_KERNEL

/* logits_gemm: an int8 vocab row per warp; one lane a token row; k ascending with one f32 chain
 * per output (the reference's plain core over per-element codes*scale decode), so bit-exact. */
[[kernel]] void gg_logits_i8(device const ushort* x [[buffer(0)]],
                             device const uchar* w [[buffer(1)]],
                             device const uchar* ws [[buffer(2)]],
                             device float* y [[buffer(3)]],
                             constant GgLogitsArgs* a [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    x = (const device ushort*)((const device uchar*)x + a->xoff);
    w = w + a->woff;
    ws = ws + a->wsoff;
    y = (device float*)((device uchar*)y + a->yoff);
    const uint lane = tid & 31u, warp = tid >> 5;
    const long n = (long)tg.x * 4 + (long)warp;
    const long m = (long)tg.y * 32 + (long)lane;
    if (n >= a->N || m >= a->M) return;
    const int K = (int)a->K;
    const device uchar* wrc = w + n * a->w_ld;
    const device ushort* sr16 = (const device ushort*)(ws + n * a->ws_ld);
    const device half* sr16h = (const device half*)sr16;
    const device float* sr32 = (const device float*)sr16;
    const device ushort* xr = x + m * a->x_ld;
    float acc = 0.0f;
    for (int g = 0; g < K / 128; ++g) {
        const float sc = a->smode == 0 ? gg_bf2f(sr16[g]) : a->smode == 1 ? (float)sr16h[g] : sr32[g];
        for (int q = 0; q < 128; ++q) {
            const int k = g * 128 + q;
            const float wd = (float)((const device signed char*)wrc)[k] * sc;
            const float xv = gg_bf2f(xr[k]);
            const float term = xv * wd;
            acc = acc + term;
        }
    }
    y[m * a->y_ld + n] = acc;
}
