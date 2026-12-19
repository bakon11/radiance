# 73 — Prefill MoE IQ2_XXS on iu8 WMMA: pipelined int8 prototype (`RADIANCE_MOE_IQ2_I8`)

**Status:** complete — implemented, device test green, quality gate ran before speed,
cold-prefill A/B **PARK** (−0.40%).
**Branch:** `night/73-moe-iq2-iu8`; **Base:** `night/71-iq2-decode-valu`
(`d33e4e5e`). **Date:** 2026-12-19.

## Kickoff brief

Task: add `gg_wm_i8_kernel` beside `gg_wm_kernel<GG_IQ2_XXS, MT=3, true, uint16_t>` for
the IQ2_XXS MoE prefill path: same slot-mapped pipelined loop, MT=3 / BM=48, 256 threads,
same expert-tile mapping, N block, slab double buffer, barriers and row/scale mapping;
MoE-only and IQ2_XXS-only. Pre-quantise the call's activation rows once per MoE call to
symmetric int8 with one f32 scale per 32 values (a small device kernel in the same file),
never inside the N-tile loop. Two `v_wmma_i32_16x16x16_iu8` accumulations per native IQ2
32-value sub-block accumulate exactly in int32, then fold the combined activation × weight
scale once (one scale FMA per output per 32 values). `RADIANCE_MOE_IQ2_I8=1` routes the
IQ2_XXS MoE prefill call to it; unset is the stock path byte-for-byte. Add a device-test arm
with the new operation set and a named tolerance, run the quality gate before any speed
number, then the cold 22,022-token TP4 A/B on `:8011` (3 off / 3 on, fresh HOME), restore
`:8010`, write this report, append `MEMORY.md`, push the branch.

Plan: (1) kernel + quantiser + host flag hook; (2) device-test arm; (3) device test; (4)
KLD/top-1 on a fixed corpus, HE@164 and GSM8K@200 on both arms; (5) cold A/B, decode probe,
flag-unset identity run; (6) report, memory, gate.

Acceptance: report names the kernel, quant kernel, 32-value sub-block accumulation, exact
tolerance and off-by-default byte identity; `DEVICE_TEST_RC=0`; gate passes; quality gate
before speed with KLD/top-1 and HE/GSM counts; A/B has 3 off + 3 on medians, prompt hash,
binary hashes, decode tok/s, KEEP only at ≥5% else PARK; `:8010` healthy and watchdog
active at exit.

## Source change (`libr4d/r4d_ds41_ggml.hip`, `tests/r4d_ggml_wmma_device_test.cpp`)

### `gg_wm_i8_kernel<MT, OT>` (MoE-only, IQ2_XXS-only, MT=3)

A second kernel beside `gg_wm_kernel`, not a change to it. It copies the stock MoE loop:
`blockIdx.x` slot → (expert, its 48-row tile) via the same wave-32 prefix scan; `s_tok`
via `gg_moe_tok`; `nmt` live 16-row tiles; `n0 = blockIdx.y * 256`; two weight rows a lane
half (`n0 + wave*32 + nt*16 + c16`); the same `s_prefetch_data` L2 prefetch; the same
double-buffered 128-value slabs and the same `lds_barrier()` cadence; same final `gg_put`
row/column map. What changed is the inner step:

- **Weight table `Wqi8`** (4,096 B LDS vs the bf16 path's 6,144): 256 grid entries of 8 raw
  magnitude bytes (8 / 25 / 43), then 128 sign entries of 16 bytes `{8 B 0xFF/0x00 mask,
  8 B 0x01/0x00 flag}`. A B fragment is two dwords: `(grid ^ mask) + flag` byte-wise (each
  byte's sum ≤ 255, so the packed 32-bit add carries nothing). Two LDS loads and 4 VALU a
  fragment, the same instruction pattern as `Wq<GG_IQ2_XXS>::bfrag`'s sign XOR; the weight
  `load()` and `scale()` are `Wq<GG_IQ2_XXS>`'s (same `d*0.25`, same `fma(d, s, 0.5 d)`).
- **Activation slabs** are staged as int8: two buffers of `BM x 128` bytes (row pitch
  136 B, 2 banks at rest) plus one f32 scale per 32 values laid out `[4 sub-blocks][BM]`
  (1,536 B for both buffers). `xload` reads the 8-byte activation chunk and its sub-block
  scale from the quantised operands (`GgTiledArgs::xq/xs`, new fields) a slab ahead; a dead
  row stages a live row as the stock kernel does. Total LDS 18,688 B (table 4,096 +
  int8 slabs 13,056 + scales 1,536); VGPR 217, SGPR 44, spill 0 (`res.sh`).
- **32-value sub-block**: the two K-16 steps of one IQ2_XXS sub-block issue two signed-int8
  WMMAs (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false)`).
  J even starts an int32 `gg_v8i` fragment from zero, J odd accumulates into it; the int32
  sum over the 32 K values is exact. At J odd the scale fold is one FMA a value:
  `acc = fma((float)P, act_scale[row, sb] * weight_scale[nt, sb], acc)`, with the eight
  row scales read as two `float4`s from the staged scale block (broadcast across a wave's
  `h` half). The stock bf16 path already folded its weight scale once per 32 values; the old
  WIP folded per 16. `gg_pin8(acc)` sits at the same sub-block boundary as the stock kernel.
- **No change to any other dtype or to the stock `gg_wm_kernel` instantiation.**

### `gg_iq2_i8_quant_kernel`

One thread per 32-value sub-block of one activation row. Reads 4 × 16 B (`r4d_u32x4`) =
32 bf16 values, takes `mx = max |v|` in f32, `scale = mx / 127` (1 when the sub-block is
zero), `inv = 127 / mx`, writes 32 rounded (`__builtin_rintf`) and clamped `[-127, 127]`
int8 codes to row-major `[AR, K]` and the scale to `[AR, K/32]`. Launched once per MoE call
on the same stream before the int8 kernel, over `AR * (K/32)` sub-blocks (`AR` is the
activation row count: tokens for gate_up, sorted rows for down). The scratch is one
device buffer per rank, kept across calls; a larger call keeps the previous allocation and
adds a new one (no `hipDeviceSynchronize`/`hipFree` in the rank launch path — see Gotchas).

### Gating and operands

`GgTiledArgs` gains `const int8_t* xq; const float* xs; long long xq_ld, xs_ld` (unused by
the stock kernels). In `gg_moe`'s WMMA branch only, `ty == GG_IQ2_XXS && getenv(...) == "1"`
allocates the scratch, launches `gg_iq2_i8_quant_kernel`, fills those fields and launches
`gg_wm_i8_kernel<3, uint16_t>`; all guards (alignment, `K % 256 == 0`, grid limits) are the
stock branch's. Unset skips the block entirely.

### Exact tolerance

For a 32-value sub-block the activation code error is at most `scale / 2`
(`scale = max|v| / 127`), so the dot-product error against the unquantised double dequant
reference is bounded by `0.5 * 1.001 * Σ_k |w_k| * scale_k` (the 0.001 is slack for the
f32 `v * inv` rounding), plus `4 * eps32 * K * l1` (f32 accumulation) and
`0.008 * max(|g|, |r|)` (bf16 output rounding, the same 2-ulp term the bf16 arm uses), with
`eps32 = 1.1982616e-7`. This is `kI8QuantTol` in the device test.

## Tests and gate

- **Device test** (`tests/r4d_ggml_wmma_device_test.cpp`, new
  `ggml_wmma_device_i8_moe_matches_the_dequant_within_quant_tolerance`): launches
  `moe_gemm_ggml_qk256_gemv` with `RADIANCE_MOE_IQ2_I8=1` at T = 360 (`40` tokens × top 9
  over 64 experts, `T > kMdMaxT = 288` so the prefill WMMA branch runs; one dropped slot;
  NE/table covered by the same path the serve uses) for `N=1024,K=2560` and
  `N=2560,K=1024`. It checks every live row against the unquantised double reference with
  `kI8QuantTol` and against the double sum of the quantised operands with the accumulation
  and output terms alone. Result: **`DEVICE_TEST_RC=0`**, 28,720 + 71,800 checks, worst
  error 0.064 / 0.129 of the `kI8QuantTol` bound and 0.187 / 0.346 of the quantised bound;
  the existing bf16/arm cases also pass (534,296 checks over 2 cases, 5.10 s).
- **Harbor gate** (`radiance-1214-hip`, configure + build, `bun workflow/src/verify.ts`):
  **passed**, record digest `11c3461411f77eb1`
  (`2026-12-19T11-22-51-125Z-radiance-1214-hip-11c3461411f77eb1.json`), configure 671 ms,
  build 570 ms, both exit 0.
- **Quality gate (before any speed number):**
  - **KLD / top-1**: fixed 24-document corpus (first 24 lines of
    `llm_benchmarks/results/kld/corpus.jsonl`, sha256
    `a132b7447bb5f1821367ead5ba70014bca2bbe59ec9d1f174339484446aca1d9`,
    63,094 positions / 63,118 tokens), reference recorded on the stock base binary
    (`03970297…`, flag unset) and scored on the candidate (`cbf87154…`,
    `RADIANCE_MOE_IQ2_I8=1`): **KLD mean 0.012722, median 0.000985, p99 0.13914,
    p99.9 0.9596, max 4.0253; top-1 agreement 96.342%; PPL 2.9600 vs 2.9664 (×0.9979)**.
    assistant mean 0.01609 / top-1 94.28%; code 0.00848 / 98.27%; prose 0.01869 / 94.31%.
  - **HumanEval@164** (sequential, benchmarks venv, `env -u PYTHONPATH`, unique out-dir
    `he-on` / `he-off`): on **159/164 (0.970, 169.4 s)**, stock control **156/164 (0.951,
    168.3 s)**.
  - **GSM8K@200** (sequential, `--max-tokens 512`, unique out-dir `gsm-on` / `gsm-off`):
    on **196/200 (0.980, 322.9 s)**, stock control **198/200 (0.990, 315.4 s)**. The
    −2 task difference (1 pp) is within the ±2 task spread seen on this model; HE is +3.
    Both benchmark arms were run on the same TP4 config and model as the A/B.

## Cold-prefill A/B (`:8011`, TP4, slice 66/67/71 config and 22,022-token prompt)

- **Prompt:** slice 71 `request.json`, sha256
  `20f0f159a0d228a9617cbb785bc290407869551ee2033d8a99ead304db0b782e`; server reported
  `prompt_tokens=22022`, `cached_tokens=0` on all six runs; content `"The"` (off) / `"I"`
  (on), `finish_reason="length"`.
- **Config:** `arm-unprofiled.yaml` (same as slices 66/67/71), sha256
  `f72daed6275b38be366c9b9321a3fc605163ced559b678eff50b923ca8a784a9`.
- **Off arm (stock base `night/71`, HEAD `d33e4e5e`):** `build/bin/radiance` sha256
  `03970297d45e988ab17d3bdfd3317e0625b11289c527ab6efcd72bdde7bcce7b`, `libr4d.so` sha256
  `457e759d5f47903c6df07aa90827fd43c99947d5d3b1379740889007e1bf4d68`.
- **On arm (candidate `night/73`, code HEAD `0817a7f0`):** `build/bin/radiance` sha256
  `cbf87154b98c855e564bca56fa93f896fae9e7341266fc65574351dfbb2cbf63`, `libr4d.so` sha256
  `5f16872013e2520a83b5819c90ae0e3d7ccd670347ce4d6df2dc0f8bf7af1162`.
- **Method:** `window-down.sh` stopped `serve-watchdog.timer` and the daily; fresh
  `HOME`/arm (`boot73.sh`), cold prefill per boot, `stop-arm.sh` between boots, 3 repeats
  each arm alternating off/on, decode probe on both arms at rep 1, daily restored by
  `restore-daily.sh`.

| arm | repeats `prompt_ms` | median `prompt_ms` | `ttft_ms` median |
|---|---|---:|---:|
| off (stock base) | 5,726.238 / 5,779.559 / 5,712.632 | **5,726.238** | 5,739.153 |
| on (candidate, I8=1) | 5,929.801 / 5,726.039 / 5,748.985 | **5,748.985** | 5,761.116 |

**Gain = (5726.238 − 5748.985) / 5726.238 = −0.40%** (0.40% slower, within run spread:
off spread 67 ms, on spread 204 ms with one first-rep outlier). KEEP required ≥5%, so
**PARK**.

- **Decode probe (16 prompt / 48 completion tokens, both arms):** off `290.260 ms` =
  **161.92 tok/s**, on `290.447 ms` = **161.82 tok/s**; same content (`1 2 3 ... 24`),
  draft 40/40; flat.
- **Flag-unset byte identity:** candidate with `RADIANCE_MOE_IQ2_I8` unset on the same
  22k prompt (plus a `max_tokens=8` run) produced byte-identical results to the base:
  content `'The probe \`662026121800000'`, sha256 over
  `[content, finish_reason, usage]` = `6174808de5b7f34aa821c1040486bbb5bf81180d16e6123f6407ceaf1b2b0965`
  for both base and candidate-off; the 1-token A/B content hashes also match
  (`1fbbfa84e632a253`).

## Verdict

The int8 kernel is correct (device test and KLD/HE/GSM quality gate pass) and keeps the
25-value/bpw container unchanged, but the cold 22k prefill is flat to **−0.40%** (on-arm
median 5,748.985 ms vs 5,726.238 ms off). PARK; the remaining prefill time is not in this
tile's arithmetic with this expert-tiered/disk-tiered config (the same conclusion as slice
71's VALU cut, −0.21%).

## Daily restore

Final restore after the identity run (05:20:06 CST): `RESTORE_RC=0`; `:8010` LISTEN;
health `{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`;
`serve-watchdog.timer` `active`/`enabled`; `CURRENT=/home/don/llms/research/radiance/ds41-daily/ds41-1214-marker-literal-20261218`
unchanged; `:8011` closed; daily answer check PASS (`OK` / `391`).

## Files changed

- `libr4d/r4d_ds41_ggml.hip` — `Wqi8` int8 IQ2_XXS table/decoder, `gg_wm_i8_kernel`,
  `gg_iq2_i8_quant_kernel`, `GgTiledArgs` xq/xs fields, per-device scratch, `gg_moe` flag
  hook.
- `tests/r4d_ggml_wmma_device_test.cpp` — `moe_i8` helper and the new int8 TEST.
- `docs/reports/73-moe-iq2-iu8.md` — this report.
- `MEMORY.md` — appended lines.
