# 147 — long-context prefill: sparse attention (DSA) single-pass PV + bank-conflict-free partial layout

**Branch:** `night/147-prefill-attn` · **Base:** `mac/metal` @ `081e5d61` (145+146 merged; branch
rebased clean from `b81f20be`/`21e556af`) · **Rollback:** `RADIANCE_ATTN_WS=0` runs the slice-136
exact base kernel `ds_attn_sparse_sink_nax_lf8_wb` (old partial layout + p1+p2 PV);
`RADIANCE_ATTN_KW=0` still disables the wide path entirely. **Code commit:** `2578f5a1`.

**Result.** Landed one chunk-shape lever on the wide DSA sparse-sink prefill kernel plus two
bit-exact shared wins:

- `ds_attn_sparse_sink_nax_lf8_ws` (default): **single-pass bf16 PV** — drops the residual
  `p2 = bfloat(pv - float(p1))` MMA, halving PV MMAs 16 → 8 per key block. Reaches only the wide
  path (`ds_attn_widen_lf8` + single-seq `cbs==ratio`, lf8).
- shared partial layout `[i][sgroup][lane]` (was `[s][lane][i]`, a 16-float lane stride = 2 banks):
  32 lanes hit 32 distinct banks on both stores and reduction reads. Bit-exact (`w`-vs-`wb`
  bitdiff 0 on 201 326 592 outputs).
- key-validity mask: each lane reads its 8 `kmode` bits once per block; the 16 `sc` entries test
  bits (was up to 16 threadgroup `kmode` loads per lane). Bit-exact.
- `ds_attn_sparse_sink_nax_lf8_wb` = A/B + rollback arm: slice-136 exact numerics (old layout +
  p1+p2), selected by `RADIANCE_ATTN_WS=0`; the old `_w` kernel stays as the fallback pipeline.

Files: `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`, `tools/bench147.mm`,
`docs/reports/147-prefill-attn.md`, `tasks/147-prefill-attn.md`, `MEMORY.md`.

## 1. Profile first (quiet `:8020`, 130k, base arm `RADIANCE_ATTN_WS=0`)

Profiled 130 099-token prompt (`profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, `max_tokens 4`,
spec ON), same binary paired arms (`~/m142/prof_ws0.log` off vs `prof_ws1.log` on). Daily `:8000`
was **down** for the whole window (stopped before this, `lsof` empty; restored once after).

Wide path fired at 130k — trace lines (21 × 6 144-token chunks):
```
[libr4d metal] attn_sparse_sink: ds_attn_sparse_sink_nax_lf8_wb grid=4 x 6144 tg=128 (widen 3584)
[libr4d metal] attn_sparse_sink: ds_attn_sparse_sink_nax_lf8_ws grid=4 x 6144 tg=128 (widen 3584)
```
Band: single-seq `cbs==ratio`, lf8, wide-key path (`ds_attn_widen_lf8` + `ds_attn_sparse_sink_nax_lf8_*`),
grid 4 × 6144, tg 128, widen 3584. Decode / non-wide / short bands are not retargeted (only the
bit-exact layout+mask changes apply to the shared impl).

`attn_sparse_sink` family, positive-row device sum over the 21-chunk prompt (800 calls):

| arm | total | ratio0 (40c) | ratio1 (400c) | ratio2 (360c) | profiled `prompt_ms` |
|---|---|---|---|---|---|
| `RADIANCE_ATTN_WS=0` (base) | 8 627.8 ms | 131.3 | 2 593.7 | 5 902.8 | 64 664.9 |
| default (on) | **6 367.6 ms (−26.2 %)** | 128.5 | 1 939.6 (−25.2 %) | 4 299.5 (−27.2 %) | 62 117.0 (−3.94 %) |

All other families flat: `moe_gemm_ggml` 13 643.4 → 13 631.3, `index_score` 10 857.5 → 10 855.9,
`gemm_nt_ggml` 7 439.9 → 7 429.4, `gemm_nt_f32` 3 825.5 → 3 825.7, `mhc_post_collapse_rmsnorm_fold`
3 192.8 → 3 203.7; positive-row sum all 56 545.5 → 54 306.2 (−3.96 %). The family is the whole
delta. Goal ≥20 % met; stretch ≥30 % missed.

## 2. Row bench (real chunk shape, M=6144)

```
clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation tools/bench147.mm -o ~/m147/bench147
~/m147/bench147 ~/ai/src/radiance-mac/libr4d/r4d_ds41_attn.metal 6144 0 128
```
Output (`~/m147/bench147_cur.log`; `_wb` = slice-136 base, `_w` = layout+mask with p1+p2, `_ws` =
layout+mask + single-pass PV):
```
M=6144 ratio=1 selmode=0: wb 13.04 ms | w(layout) 11.17 ms (1.168x) | ws(p1) 9.35 ms (1.395x vs wb)
  w-vs-wb bitdiff 0/201326592 rel_l2 0.0000e+00 nonfin 0
  ws-vs-wb bitdiff 0/201326592 rel_l2 0.0000e+00 nonfin 0
M=6144 ratio=2 selmode=0: wb 13.59 ms | w(layout) 11.96 ms (1.137x) | ws(p1) 10.12 ms (1.344x vs wb)
  w-vs-wb bitdiff 0/201326592 rel_l2 0.0000e+00 nonfin 0
  ws-vs-wb bitdiff 0/201326592 rel_l2 0.0000e+00 nonfin 0
```
`_ws` −28.3 % ratio1 / −25.6 % ratio2 standalone (layout+mask alone −14.3 % / −12.0 %). `w`-vs-`wb`
bitdiff 0 is the exactness oracle for layout+mask; `ws`-vs-`wb` synthetic bf16 output also bitdiff 0
(rounding masks the small residual), while fp32 accumulation differs (see §4 md5).

## 3. Quiet `:8020` A/B (spec ON, `max_tokens 4`; `ab147.sh`, `~/m147/ab0.out` + paired log)

| arm | 22k `prompt_ms` (22 081 pt) | 130k `prompt_ms` (130 064 pt) |
|---|---|---|
| `RADIANCE_ATTN_WS=0` (base) | 10 425.4 | 62 785.1 |
| default (on) | **10 001.8 (−4.06 %)** | **60 298.5 (−3.96 %)** |

22k no regression (improved 4.06 %; fence −2 %). Whole 130k `prompt_ms` improved −3.96 % (matches
profiled −3.94 % / positive sum −3.96 %).

## 4. Exactness / determinism (numerics drift recorded)

- Spec-OFF deterministic 22k row (`~/m142/ab142off.sh`, `max_tokens 16`, temp 0):
  - off arm `RADIANCE_ATTN_WS=0`: `prompt_ms` 11 501.9, content md5 `7e6de7fe85a11d871afa0b21c2deb7a4` (len 90) — equals slice-145 baseline.
  - on arm default: `prompt_ms` 11 063.9 (repeat 11 076.3), content md5 `48cb7eee80b874f9177f957e6d7e29ad` (len 91); two fresh boots gave the same md5 (deterministic within arm).
  - Arms differ in the completion tail (~1 token): single-pass PV's bf16 PV rounding drifts the
    fp32 accumulation. Recorded per contract; the off arm reproduces the pre-147 md5.
- Determinism: off arm matches slice-145 baseline md5; on arm repeatable 2/2 boots. `w`-vs-`wb`
  row bench bitdiff 0 confirms the shared layout+mask changes are exact.

## 5. Kbench floors (Mac build of branch; `~/m147/kb147.log`, `kb142.sh`)

`rows_ggml` **22/22** (1.824e-06), `rec78` **40/40** (4.418e-05), `rec91c_attn_m3` **56/56**
(1.404e-04, 4 vacuous), `rec91c_attn` **144/144** (4.236e-04, 4 vacuous), `rec74` **29/30**
(pre-existing `mhc_mix hc=8` fail unchanged) + `rec74 --op index` **10/10 exact 0.000e+00** (default
and `RADIANCE_INDEX_SCORE_Q4=0`), `rec93b_prefill` **16/16** (1.886e-02), `rec97_nax_i8` **4/4**
(1.886e-02), `rec113_dec256` **8/8** (1.652e-05), `rec116_slots` **8/8** (7.785e-05),
`rec121_attn_dec` **8/8** (5.307e-05), `rec140_attn_dec` **12/12** (5.307e-05, 2 vacuous),
`rec141_fuse` **14/14** (1.952e-04). Every floor equals the slice-142/146 recorded value — the
single-pass PV drift stays under all fixture tolerances.

Fixture for the new kernel: `rec93b_prefill`'s wide prefill case runs
`ds_attn_sparse_sink_nax_lf8_ws` (trace: `grid=4 x 65 tg=128 (widen 66)`) → **16/16 passed, worst
rel_l2 1.886e-02**; with `RADIANCE_ATTN_WS=0` the same case runs `ds_attn_sparse_sink_nax_lf8_wb`
→ 16/16, 1.886e-02. No new `.rkb` needed (existing prefill fixture runs and compares the new
kernel). A `rad-kbench --record-rows --op attn_sparse_sink` attempt recorded 0 cases (empty 81-byte
rkb; it maps `ds41_attn_sparse_sink_*` rows without a case of that op), so the existing fixture is
the value oracle, same as slice 146.

## 6. Gate and state

- Gate **`5f78ca61750f13cb` PASS** on code commit `2578f5a1` (build-host 673 145 ms, build-mac 4 957 ms,
  smoke-mac `radiance-on-mac-ok` 142 ms, 3 steps PASS; evidence
  `/home/don/llms/research/harbor/.harbor/evidence/2026-12-27T07-42-38-981Z-radiance-mac-5f78ca61750f13cb.json`).
  Docs+Result+MEMORY commit follows on top of the gated code commit (no code change after gate).
- Mac state left: `:8020` dead, `:8000` daily restored (PID 51925 from
  `~/ai/src/radiance-mac-daily/build/bin/radiance`, `/v1/models` 200, smoke "back online."),
  shared tree `~/ai/src/radiance-mac` built from branch, lease `mac_free_147` touched; no merge;
  fork pushed without `-f`.
