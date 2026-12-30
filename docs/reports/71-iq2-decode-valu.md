# 71 — Prefill MoE IQ2_XXS: cut B-fragment decode VALU in the stock WMMA tile

**Status:** complete — implemented, gate green, focused device test green; A/B **PARK**.
**Branch:** `night/71-iq2-decode-valu`; **Base:** `night/68-image-marker-literal-text`
(`3f01ea29`). **Date:** 2026-12-19.

## Verdict

Two source-level reductions in `Wq<GG_IQ2_XXS>` cut the full-tile K-loop VALU count
with the same table layout, LDS size, barriers, tile geometry and WMMA count:

- The grid and sign-mask index extraction + 16-byte-table address now compiles to
  `v_bfe_u32` + `v_lshl_add_u32` instead of `v_lshrrev` + `v_lshlrev` + `v_and` +
  `v_add_nc` (two VALU per index saved, four indices per K step = 8 VALU/step).
- The block scale is converted once per slab in `load()` (`d * 0.25` in f32) and
  `scale()` uses one exact `fma(d, s, 0.5 d)` instead of recomputing `gg_h2f` and the
  two constant multiplies per sub-block.

On the live base (v2.9-lineage `night/68`) the default IQ2_XXS MoE tile is **MT=3**:
**832 VALU / 96 WMMA = 8.67** → **644 VALU / 96 WMMA = 6.71** (16-step loop body).
Compiling the same Wq with **MT=4** gives **1001 VALU / 128 WMMA = 7.82** →
**822 VALU / 128 WMMA = 6.42**. The slice-65 upstream v2.10.1 MT4 reference was
**958 VALU / 128 WMMA = 7.48**; this base's older sign-table Wq was slightly higher
(7.82) before the change. Both after-counts are strictly below 7.48 (the ≤6.0 aim was
not reached: 6.42 MT4 / 6.71 live MT3). No tile geometry, LDS size/layout, barrier
count or WMMA count changed.

The cold 22k TP4 A/B measured **median 5,751.103 ms off vs 5,762.934 ms on = −0.21%
(0.21% slower; within noise)**, decode flat (**161.71 vs 161.73 tok/s**), so the change
is **PARKED** (KEEP required ≥5% cold-prefill median improvement).

## Source change (`libr4d/r4d_ds41_ggml.hip`, `Wq<GG_IQ2_XXS>`)

Before:
```cpp
r[0] = gg_u16(row + (long long)(s >> 1) * 66);
...
return gg_wm_fin(gg_h2f(r[0])) * (0.5f + (float)(r[2 + 2 * q] >> 28)) * 0.25f;
...
const uint32_t gi = (r[1 + 2 * SB] >> (8 * G)) & 0xffu;
const uint32_t sx = (r[2 + 2 * SB] >> (7 * G)) & 127u;
f.sel = *(const r4d_u32x4*)(const void*)(tab + 16 * gi);
f.sm = *(const r4d_u32x4*)(const void*)(tab + 4096 + 16 * sx);
```
After:
```cpp
const float d = gg_wm_fin(gg_h2f(gg_u16(row + (long long)(s >> 1) * 66)));
r[0] = __float_as_uint(d * 0.25f);
...
const float d = __uint_as_float(r[0]);
return __builtin_fmaf(d, (float)(r[2 + 2 * q] >> 28), 0.5f * d);
...
const uint32_t gi = __builtin_amdgcn_ubfe(r[1 + 2 * SB], 8 * G, 8);
const uint32_t sx = __builtin_amdgcn_ubfe(r[2 + 2 * SB], 7 * G, 7);
f.sel = *(const r4d_u32x4*)(const void*)(tab + (size_t)(16 * gi));
f.sm = *(const r4d_u32x4*)(const void*)(tab + 4096 + (size_t)(16 * sx));
```

Bit-identity: `ubfe` extracts exactly the same 8-bit / 7-bit fields; the address
expression is the same `tab + 16*index` (and `+4096` for the sign table). The scale is
algebraically `0.25 d0 (0.5 + s)`: `d0` is an f16 value (11-bit mantissa) and `s` a
4-bit integer, so the product and the `0.5 d` term are exact in f32; the fma has the
same single rounding as the old product chain (inf `d` still becomes the same NaN via
`gg_wm_fin`). `BF16` grid/sign bits are untouched.

### Instruction counts (same method as slice 65: 16-step = two-slab K-loop body)

| loop body | WMMA | VALU before | VALU:WMMA before | VALU after | VALU:WMMA after |
|---|---:|---:|---:|---:|---:|
| `gg_wm_kernel<IQ2_XXS, MT=4, MOE>` forced same-Wq measurement | 128 | 1001 | 7.82 | **822** | **6.42** |
| slice 65 upstream v2.10.1 MT=4 reference | 128 | 958 | 7.48 | — | — |
| live base `gg_wm_kernel<IQ2_XXS, MT=3, MOE>` | 96 | 832 | 8.67 | **644** | **6.71** |

Method: extract gfx1201 device ELF with `libr4d/isa/co.sh` / `dis.sh`, isolate the
smallest backward branch containing the full-tile WMMAs, count `v_*` instruction words
(`v_dual_*` one word) vs `v_wmma` with the slice 65 classification. The MT4 rows were
measured by temporarily instantiating `GG_IQ2_XXS` with `MT=4` (the base launcher only
instantiates MT3 for IQ2); the committed code keeps the base MT3 tile geometry.
LDS table stays 6,144 B (grid 4,096 + sign masks 2,048), no kernel/barrier/geometry
lines changed.

## Tests and gate

- **`radiance-1214-hip` gate:** **pass**; initial code digest `99e10283366bdade`
  (configure 599 ms, build 32 ms, configure/build exit 0); final tree digest
  `20a0e92458ee5073` (configure 646 ms, build 78 ms, both exit 0).
- **`ctest --test-dir build -R 'deepseek41|arch|ref' --output-on-failure`:** **15/15
  passed** (real 121.21 s; includes `deepseek41_test`, `arch_test`, `ref_test`).
- **Focused device test** (`build/tests/r4d_ggml_wmma_device_test`, base 68 has no
  wm128 kernel/test — that is on the slice 67/70 branch): **`DEVICE_TEST_RC=0`**, all
  IQ2_XXS cases including `ggml_wmma_device_rows_match_the_dequant_and_keep_their_bits`
  (232,728 checks, 3.64 s), `moe iq2_xxs` row-equality cases and the Inf/NaN-scale
  `moe iq2_xxs N=64 K=512, 1000 experts` case (`287 rows equal the gemm's`). Rows
  byte-identical to the stock path. No test assertion added (existing IQ2 cases cover
  the decode bits).

## Cold-prefill A/B (`:8011`, TP4, slice 66/67 config and 22,022-token prompt)

- **Prompt:** slice 66/67 `request.json`, sha256
  `20f0f159a0d228a9617cbb785bc290407869551ee2033d8a99ead304db0b782e`; server reported
  `prompt_tokens=22022`, `cached_tokens=0` on all 6 runs; content `"The"` on all.
- **Config:** `arm-unprofiled.yaml` (same as slices 66/67/70), sha256
  `f72daed6275b38be366c9b9321a3fc605163ced559b678eff50b923ca8a784a9`.
- **Off arm (stock base `night/68`, HEAD `3f01ea29`):** `build/bin/radiance` sha256
  `680f56fce5b3e4d861267b2377567cded384f3cd20210dc11c250517028163ed`, `libr4d.so` sha256
  `bbefb022530e700e0c19930dee6d06a3dc70b8c68e585ae223a94a521a99c20d`.
- **On arm (candidate `night/71`, code HEAD `f7b44742`):** `build/bin/radiance` sha256
  `03970297d45e988ab17d3bdfd3317e0625b11289c527ab6efcd72bdde7bcce7b`, `libr4d.so` sha256
  `457e759d5f47903c6df07aa90827fd43c99947d5d3b1379740889007e1bf4d68`.
- **Method:** fresh HOME per arm/repeat, `window-down.sh` stopped `serve-watchdog.timer`
  and the daily, cold prefill per boot, `stop-arm.sh` between boots, 3 repeats each arm;
  daily restored by `restore-daily.sh`.

| arm | repeats `prompt_ms` | median `prompt_ms` | `ttft_ms` median |
|---|---|---:|---:|
| off (stock base) | 5,737.172 / 5,788.339 / 5,751.103 | **5,751.103** | 5,763.966 |
| on (candidate) | 5,772.895 / 5,762.934 / 5,720.955 | **5,762.934** | 5,775.098 |

**Gain = (5751.103 − 5762.934) / 5751.103 = −0.21%** (0.21% slower, within run
noise). KEEP required ≥5%, so **PARK**.

- **Decode probe (16 prompt / 48 completion tokens, both arms):** off predicted
  `290.650 ms` = **161.71 tok/s**, on `290.609 ms` = **161.73 tok/s**; same content
  (`1 2 3 ... 24`), draft 40/40; flat.

## Daily restore

Window 01:30:45–01:34:31 CST: `window-down.sh` stopped `serve-watchdog.timer` and the
daily; `restore-daily.sh` returned `RESTORE_RC=0`; `:8010` LISTEN, health
`{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`,
`serve-watchdog.timer` `active`/`enabled`, daily
`CURRENT=/home/don/llms/research/radiance/ds41-daily/ds41-1214-marker-literal-20261218`
unchanged, `:8011` closed; daily answer check PASS (`OK` / `391`).

## Files changed

- `libr4d/r4d_ds41_ggml.hip` — `Wq<GG_IQ2_XXS>::load/scale/pre` reductions only.
- `tests/r4d_ggml_wmma_device_test.cpp` — unchanged (no new assertion needed).
- `docs/reports/71-iq2-decode-valu.md` — this report.
- `MEMORY.md` — appended line.

Note: base `night/68` is v2.9-lineage, where `gg_wm_kernel` has no IQ2 MT4
instantiation and `Wq<IQ2>` is the sign-table/XOR variant; slice 65's MT4 7.48 figure
was measured on the separate v2.10.1 branch (`night/62`). The same Wq change applies to
either Wq variant's address/scale code; on this base it was verified by temporarily
compiling MT=4 for the before/after count.
