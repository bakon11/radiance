# pin-nax-k128 — TensorFold `tfq6_pf_nax` int8 NAX prefill, pinned

Read-only reference, 2026-12-22. `R/` = `/home/don/llms/research/radiance-mac/`;
`TF/` = `hlabs@192.168.1.165:~/ai/tools/TensorFold-src/zig/`; `M94/` = same host `~/m94/`.

## 1. What TF's int8 prefill path actually does

**Dispatch / shape gate**
- Gate: `TF/src/families/deepseek_v41/metal/moe_tfq6.zig:470-477` requires `m.all_a8`, `rows > 64`,
  and the three `pf_*` pipelines compiled. `all_a8` means every routed expert has the gate/up/down
  A8 flags (`weights_tfq6.zig:29,53-66,156-160`). `prompt_layer.zig:444-465` then runs
  `ex.plan` → `pf_tiles` → `pf_gu_nax` → `pf_down_nax` → `ex.combine`; otherwise the `step=512`
  decode path (`:466-472`). No other shape threshold.
- Tiles: `tfq6_pf_nax.metal:18-37` (`MT=64` `:5`) — one active thread walks route slots
  `(e,start,cnt)` and emits `uint4(e,start+r,min(64,cnt-r),0)` per 64-row chunk, `tiles[0].x=n`.
  Host bound `max_tiles = n_pairs/64 + min(experts,n_pairs)` (`moe_tfq6.zig:504-505,540-541`);
  GU grid `(N/128,max_tiles)` ×256 threads (`:527`); down `(K/128,max_tiles)` ×256 (`:561`).
  GU returns unless all A8 flag bits set (`tfq6_pf_nax.metal:137`), down unless bit3 (`:364`);
  `has_hi = nb > 32` (`:135,362`) skips the second 32-row half for ≤32-row tiles.
- Only `tfq6_pf_nax.metal` uses `matmul2d`; `tfq6_dec_merged.metal`, `tfq6_dec_split.metal`,
  `fused.metal` have zero `matmul2d`/prefill hits. `sources.zig:72-77` concatenates
  `common+dec_1sg+dec_merged+dec_split+pf_nax` into one library.

**Weight packing and int8 conversion**
- 128×128 `(rb=N/128, bc=K/128)` tiles are 64 micro-blocks of `TW=4*R2` words
  (`tfq6_pf_nax.metal:39-57`), addressed `((rb*n_bc+bc)*64+sg)*TW + tc8*8*TW`; each `(sg,tc8)`
  is 16 rows ×16 K = 256 int8. Decode: 32 lanes, 2 lanes/row (`row=sg*16+(lane>>1)`,
  `col8=(lane&1)*8`); each lane decodes 8 weights to `uint2` and writes
  `sm_b[row*128+col8+tc8*16]` for `tc8=0..7` (`:50-56`).
- Decoder `tfq6_common.metal:84-183` (R2 7..12 ≈3.5–6.0 bpw `:76`; dynamic low-rate fallback
  `:186-220`): pure bit-SWAR, two 18-bit IH-4 codes through fixed multipliers/byte adds,
  `TFQ6_SEED 0x9E375A5A` for the first word (`:9,120-167`), final `^0x80808080` maps biased
  bytes to two's-complement signed int8 (`:182`). **No float conversion and no per-32 scale in
  the weight decode**; the decoded byte is the signed int8 weight code. Template `r2` per expert
  from `g_r2/u_r2/d_r2` (`tfq6_pf_nax.metal:67-86`, descriptors `tfq6_common.metal:20-37`).
- Scales: one `half` per 128×128 block at `scales+sc_off+rb*n_bc+bc`
  (`tfq6_pf_nax.metal:168-171,214,375-376,412`); `g_wsc=float(scale)*TFQ6_UNIT_TBL[r2]`
  (`:170-171,214`; table `tfq6_common.metal:14-18`). `su` (per-input-column) and `sv`
  (per-output-row) are `half` vectors in `su_sv` (`tfq6_pf_nax.metal:111,166-167,293-304,441-444`);
  `su` multiplies activations *before* quant (`:187-191,240-245`), `sv` applies *after* the K loop
  (`:310-315,448-450`).

**Activation quantisation**
- `tfq6_pf_quant128_i8_su` (`tfq6_pf_nax.metal:89-105`): 128 bf16 values/row-block, 4 per lane
  (`rp[lane+{0,32,64,96}]`), to float ×`su4` (`:98`), orthonormal FWHT-128 across the simdgroup
  (`tfq6_common.metal:51-60`, `1/sqrt(128)` `:11`), then `tfq6_quant_a8_simd4`
  (`tfq6_common.metal:62-67`): `amax=simd_max(max(|v|))` over the 128;
  `x_sc = amax>0 ? precise::divide(amax,127) : 0`; `inv_sc = amax>0 ? precise::divide(1,x_sc) : 0`;
  `char4(clamp(rint(v*inv_sc), -127, 127))`. Block size **128 K columns**, scale f32 `amax/127`,
  nearest-even `rint`, clamp ±127, both divisions `precise::`.
- Row scale stored in shared `sm_xsc[m]` (lane 0, `tfq6_pf_nax.metal:199`), zero for padded rows
  (`:200-203`); `act_sc` f32 per (pair,rb) for the down pass (`:332`).
  `tfq6_arithmetic_test.zig:186-215` is the normative quantizer; `:175-182` asserts pf uses it.
  Decode's `tfq6_prep_a8_simd4` (`tfq6_common.metal:69-74`) shares the quantizer but folds
  `x_sc*0.25` (`:73`) and is a different decode path.

**MMA tile, rescaling, epilogue**
- Descriptor `matmul2d_descriptor(32,128,128,false,true,false,mode::multiply)` +
  `execution_simdgroups<8>` (`tfq6_pf_nax.metal:173-175` GU, `:378-380` down), 256 threads
  (`:108,337`). A `sm_a[64*128]` int8 (8 KiB) as two 128×32 K×M views `tA0/tA1`
  (`:140,176-177,367,381-382`); B `sm.b[128*128]` int8; C `sm.c[32*128]` int32; B/C share a
  16 KiB union (`:144-148,369-373`). One B decode serves A0 and (if `has_hi`) A1
  (`:205-211,255-261,403-409`).
- Rescale is **per 128-K tile in registers** (`tfq6_pf_nax.metal:214-237`):
  `g_wsc=float(g_sc_row[bc])*g_unit` (`:214`); `cg0.store(tC)` → `sm.c` (`:215-216`); each thread
  for row `m=sg+8k` (`k<4`) reads four int32 `cp[lane+{0,32,64,96}]` (`:220-221`) and does
  `acc_g[k]=fma(cv,float4(g_wsc*sm_xsc[m]),acc_g[k])` (`:222`). Padded rows have `sm_xsc=0`
  (`:199-203`); second half uses `m=32+...` → `acc_g[4+k]` (`:229-235`); down identical
  (`:412-435`). Accumulators `float4 acc_g[8],acc_u[8]` (`:181-183`) or `acc[8]` (`:386-387`).
- GU fuses gate+up+SwiGLU+down-prep: per `bc` quantise gate A (`:193-204`) and up A (re-quantise
  with `u_su` unless `shared_su`, `:165,240-253`), decode gate/up B (`:205,255`), MMA both
  (`:208-211,258-261`), then epilogue (`:291-333`): `sv` (`:314-315`), clamp `swiglu_lim`
  (`:316-319`), SwiGLU `(vg/(1+exp(-vg)))*vu*sm_rw[m]` (`:320`), **explicit bf16 round then float**
  (`:321`), `*=d_su4`, FWHT, quant, store `act_q`/`act_sc` (`:322-332`). Down reads `act_q` as
  `uint4` and `act_sc` directly (`:395-397`) — GU→down hand-off is int8, never bf16 on global.
  Down epilogue FWHT→`d_sv4`→bf16 store (`:439-456`).

## 2. Exactness: why int8×int8→int32 can be bit-exact, and what must hold

- Inner dot over K=128 is integer: q∈[-127,127], w∈[-128,127] ⇒ `|Σq*w| ≤ 2,082,048 < 2^24 < 2^31`.
  int32 sum is exact and converts exactly to f32; no FMA rounding inside the 128 block. All
  rounding is in quantisation and the final scale FMA.
- TF quant is deterministic: `amax/127` and `1/x_sc` use `precise::divide`; `rint` nearest-even;
  `clamp ±127` before `char4`; scale is f32 `amax/127`; `tfq6_arithmetic_test.zig:186-215` encodes
  the same ops. Scale is constant over the summed K: one `half` per 128×128 block + `unit`;
  one f32 `su` before quant; one `sv` after. Applied once per `bc` in ascending order
  (`tfq6_pf_nax.metal:222,288`); one final bf16 cast (`:321,452-455`).
- Conditions for identical bf16 vs a reference: (1) exact integer codes + exact common scale
  equal the reference values before the integer stage; (2) uniform scale over each MMA's K
  (varying scales must be separate scale-constant sums — cannot rescale a mixed int32 sum);
  (3) identical f32 scale factors and accumulation order (`fma` ascending K), no fast-math
  reassociation; (4) padded rows contribute 0 with scale 0 (`:199-203,397-401`); (5) one final
  bf16 cast.
- **Not automatic for Radiance**: current weights are `half(wv[t])` where float `wv=db*grid`
  (`R/libr4d/r4d_ds41_ggml.metal:1252-1263,1298-1310,2077`); the reference is half-rounded.
  int8+post-scale computes `db*Σ(grid*x)`; half path computes `Σhalf(db*grid)*x` — differ in
  f32 unless `db*grid` is half-representable (real GGUF d needs >11 significand bits with odd
  sub-scale and grid 25/43/62). GGUF scale is per-32: iq2
  `db=half(d)*(0.5+s4)*0.25` (`Gg<4>::dec` `:1252`), iq3 `*0.5` (`Gg<6>::dec` `:1298`),
  `s4` per 32-unit top nibble; grids `{8,25,43}` (`kIq2xxsF` `:57`), `{4,...,62}` (`kIq3xxsF`
  `:571`) fit int8, but `(2s+1)` (1..31) × grid reaches 1922 — no common per-128 int8 scale
  (`R/docs/reports/94-prefill-nax-profile.md:83-88`).
- Per-128 activation quant replaces exact bf16 X with `int8*x_sc`; current bf16→half staging is
  lossless (`R/libr4d/r4d_ds41_ggml.metal:2095-2101`, bf16 8-bit significand < half 11-bit), but
  int8 is lossy. Full int8×int8 + per-128 activation is exact only to a reference defined the
  same way, not assumed byte-identical to Radiance's current path.
- Fixture caveat: 94 `cmp` bitdiff 0/49152 used d forced to half(0.5) (`M94/mb.mm:71`,
  `M94/cmp.mm:16`). With d=0.5, iq2 `db*grid=(2s+1)*{0.5,1.5625,2.6875}` and iq3
  `(2s+1)*{0.5,1.5,2.5,3.5,4.5,5.5,6.5,7.75}` (max 1333/16 and 961/4) are all exact in half's
  11-bit significand, so half rounding was a no-op. Real d will round.

## 3. What slice 94's prototype got wrong, and how TF avoids scale spills

- Numbers (`R/docs/reports/94-prefill-nax-profile.md:63-88`): half tile `matmul2d(64,128,32)`
  4 sg/128 t gate_up T=14022,N=4608,K=5120,ne=384: 17.25 ms; landed o1 12.82 iq2/13.97 iq3;
  down iq2 8.79→6.60. int8 k=32 no-scale 17.59; per-32-K scale 78.92 iq2/98.66 iq3; staging
  ablations w 5.19/x 6.90/both 10.45; int8 MMA no-stage 9.37. k=128 unfinished (`:83-88`).
- Prototype (`M94/naks.metal`): `gg_w_tile_i8` (`:2806-2840`) loads GGUF grid bytes into a
  128×32 `signed char` tile (`kIq2I8W`/`kIq3I8W` + sign mask) and returns per-32 `db`.
  `gg_nax_moe_bi32` (`:2843-2923`) uses descriptor `(64,128,32,false,true,false,mode::multiply)`
  with **`signed char` W and `bfloat` X**, dest `float` (`:2859-2863`): mixed int8×bf16→f32,
  **not int8×int8→int32**, and no activation quant. (94's "int8×int8→int32" label is the target
  recipe, not this binary.)
- Spill: it precomputes `float acc[64]` and `short cn[64]` from the cooperative tensor's
  valid-index map (`:2866-2876`), then per K=32 MMA does `for(i<64) acc[i]+=cT[i]*wsc[cn[i]]`
  (`:2904-2908`). 64×128/128 threads = 64 outputs/thread; `acc[64]+cn[64]+cT`(capacity 64)
  exceed registers, and dynamic `wsc[cn[i]]` forces local-memory traffic; 160 scale combines
  per K=5120. The no-scale variants (`bi32a` `:2925-2988`, `bi32_nm` `:2991-3054`, `bi32_ns`
  `:3056-3095`) skip `wsc`, so 17.59 ms measures only unscaled MMA/staging.
- TF's fixes (`tfq6_pf_nax.metal`): (1) **no per-32 scales exist** — one half scale per 128×128
  tile (`:168-171,214`), `unit` folded into `g_wsc`, `su` before quant, `sv` after K loop;
  (2) scale combine in registers once per 128 K: `cg.store(tC)`→`sm.c` (`:215-216`), fixed
  `lane+32j` row reads (`:220-221`), one `float4` fma with scalar `g_wsc*sm_xsc[m]` (`:222`),
  no `cT[i]`/`cn[]` loop; (3) two 32-row halves with 8 sg/256 t → 16 f32 per half (four
  float4), `acc_g` only `float4[8]` (32 f32) (`:173-183`); (4) B and int32 C union one 16 KiB
  `sm` (`:144-148`), total ~24.5 KiB (sm_a 8 KiB + union 16 KiB + vectors); (5) one scale apply
  per 128 K vs prototype's 4 per 128 and 4× wider per thread. The landed o1 half kernel
  (`R/libr4d/r4d_ds41_ggml.metal:2162-2230`) has no scale loop, so it never exercised this.
- Direct answers: TF does **not** pre-scale weights per 32 to a common per-128 scale and does
  **not** fold a sub-scale into the int8 code before the MMA — its format has no per-32 scale.
  The code is already the final int8 weight; the one per-128 scale multiplies per tile in
  registers after `cT→sm.c` (`float4` fma), not per element.

## 4. Minimal adaptation plan for Radiance's GGUF blocks

- Constraints: GGUF d is fp16 (`R/libr4d/r4d_ds41_ggml.metal:1244-1248,1288-1293`), grids ≤62
  fit int8; keep dispatch gate `T >= 24*ne` (`R/libr4d/r4d_ds41_ggml_metal.mm:467-473`).
  Budget on 94 shapes: gate_up T=14022,N=4608,K=5120,ne=384 (12.82/13.97 ms), down
  N=5120,K=2304 (6.60 ms); real main chunk gate_up T=13824 (`94 report:44-50`).
- Kernel: new `gg_nax_moe_i8<T>` (T=4/6), same `GgMoeArgs`, same grid `(ceil(N/128),ne)` and
  per-expert `m0+=64` loop/`tok_s` logic (`R/libr4d/r4d_ds41_ggml.metal:2186-2194`). Adopt TF's tile:
  **256 threads/8 sg, M=64 as two matmul2d(32,128,32) halves**; keep 128 t/4 sg/M=32 as
  alternate (occupancy). Keep MMA K=32 per slice: GGUF scales are per-32 and cannot be factored
  out of a 128-wide int32 sum. Optionally decode all four 32-K units of a 128×128 B tile
  together (amortise GGUF reads), but MMA/scale still per K=32.
- Per `bc=0..K/128-1`: (1) stage A 64×128 int8 (`sm_a`) once per bc with per-128 quant:
  `amax` over 128, `x_sc=amax/127` (`precise::divide`), `q=clamp(rint(v/x_sc),-127,127)`,
  store `sm_xsc[64]` f32; no su/FWHT for plain GGUF. (2) For `u=0..3`: decode `sm_b` 128×32
  signed int8 from the GGUF unit (grid byte/sign lookup tables like `M94/tables.inc`), row
  scale `wsc[rw]=db_u=half(d)*(0.5+s4)*0.25` (iq2) or `*0.5` (iq3); zero rw>=nv. (3) barrier;
  MMA A0 (and A1 if nb>32), K=32; store int32 cT to `sm.c[32×128]` (16 KiB; union with 4 KiB
  per-slice B or separate if decoding 128×128 at once); barrier. (4) TF register apply: for
  `k<4`, `m=sg+8k`, read `cp[lane+32j]` four int32; `acc_g[k]=fma(cv,float4(wsc[m]*sm_xsc[m]),
  acc_g[k])`, second half `acc_g[4+k]` with `m=32+...`; 4 scale fmas per 128 K (4× TF) but
  `float4`, indexed only by `m`. (5) barrier before next u/bc.
- Epilogue: store `acc_g` to bf16 once (no FWHT/su/sv). Down uses same kernel; quantise its
  bf16 A in-kernel per 128 (or fuse after swiglu later). Do not re-quant weights to one per-128
  int8 scale: `(2s+1)*grid` max 1922 exceeds int8; lossy common scale rejected in 94 (`:83-88`).
- Budget (256 t/64-row): outputs 64×128/256=32 f32 = `float4 acc[8]`; per 32-row MMA cT
  capacity 16 f32 (4 float4) transient. Shared: `sm_a` 8 KiB + `sm_b/sm_c` union 16 KiB +
  `sm_xsc` 256 B + `wsc` 512 B + `tok_s`/small ~0.5 KiB ≈25 KiB (TF ~24.5 KiB). 128 t/M=32:
  `sm_a` 4 KiB + union 16 KiB + scales ≈20.5 KiB, 32 f32 acc/thread (8 float4), cT cap 32 f32.
  Never allocate `acc[64]`/`cn[64]`.
- Expected ms per weight call (94 shapes): MMA no-stage floor 9.37 ms (`report:80`), staging
  after o1 ~3.7 ms (`report:81`); activation staging halves (40 vs 160 blocks, int8 vs half),
  smem write bytes halve, scale combine is 4× TF. Expect **8–10 ms gate_up iq2**, **~4–5 ms
  down iq2** (1.3–1.6× o1); optimistic ~6–7 ms gate_up (~2×) if int8 MMA rate ≥2× and K=32 slice
  overhead is low. MoE was 1129.3 of 3725.3 ms profile dump (`report:30-36`): a 1.5× MoE cut
  saves ~375 ms and moves 589 tok/s (`R/docs/reports/95-decode-profile.md:97-98`) to ~640–660;
  MoE is ~30% of prefill, so 981 also needs dense/attn.
- Risks: exactness is the gate — real-d half weight rounding, int8 activation quant, and f32
  block-sum order differ from the current half kernel; battery text drifted on smaller changes
  (`94 report:105-106`), and d=0.5 fixture masks it. No FWHT makes per-128 amax outlier-sensitive;
  if drift, gate the path or add orthonormal FWHT on X and W at load (not minimal). Per-32 scale
  combine is 4× TF and will spill again if register layout is not followed. 256 t/25 KiB may be
  1 TG/core — 94 measured 8 sg+20 KiB losing to 2 TG/core (`report:72`); bench 128 t/M=32 too.
  GGUF 8-byte unit rows ≠ TFQ 16×16 micro-blocks (TF 2-lane decode not copyable); 128 rows with
  256 threads idles half during W decode. Only iq2/iq3 wired; tails `T<24*ne` stay half.
- Bench first (small harness, no serve): (1) **correctness before speed** — extend `M94/cmp.mm`
  to random real-d weights (not forced d=0.5, `mb.mm:71`/`cmp.mm:16` currently overwrite d),
  compare `gg_nax_moe_i8` vs `gg_nax_moe_iq2_bf16`/`iq3_bf16` at T=192,N=256,K=1024,ne=4,
  print bitdiff/max-ulp; expect nonzero and decide gate first. (2) `mb.mm` T=14022,N=4608,
  K=5120,ne=384 and down 5120/2304 for both thread variants and iq2/iq3 vs 12.82/13.97/6.60.
  (3) staging-only ablations (w/x/scale/MMA) as in 94; then `rec93b_prefill` 16/16, small cmp,
  then quiet battery six-contents row.
