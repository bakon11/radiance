# 138 — decode launches: the launch-count cut (decode-parity plan lever #2)

**Result:** landed three bit-exact single-launch folds under `RADIANCE_DEC_FUSE` (default on; `=0` restores
the old arms): `mhc_mix` part_q+fin → `ds_mhc_mix_qf`, `mhc_collapse_rmsnorm` collapse+norm →
`ds_mhc_collapse_norm`, and the following `mhc_mix` folded into `mhc_post_collapse_rmsnorm`
(15-operand trailing form → `ds_pcn_mix_qf` for the decode band, old pcn + mix part/fin for wide
rows). The existing host launch probe (`RADIANCE_LAUNCH_PROBE=1`, `rad_metal_launches` in
`core/device/metal.cpp`, already present at base) reads the 22k spec-ON step as **1265 launches**
off (pass 0 1116, pass −1 11, pass 1 138) → **1094 launches** on (955 / 11 / 128), **−171 launches**
(pass 0 −161 = −14.4 %, pass 1 −10). Profile dump 0→1 audit: 1265 launches / 1130 calls;
`mhc_mix` 172, `gemm_nt_ggml` 162, `attn_sparse_sink` 86, `mhc_post_collapse_rmsnorm` 81,
`gemm_nt` 67, `rope_rows_roundtrip` 55, `rmsnorm` 48, `gemm_nt_f32` 46, `swiglu_clamped` 46,
`router_scored_topk` 43, `ds41_rope_rows` 43, `moe_gemm_ggml_gated` 40, `moe_gemm_ggml` 40,
`gemm_nt_ggml8` 40, `moe_scatter_inv` 40, `rmsnorm_rope_roundtrip_store` 40,
`moe_gather_inv` 40, `gemm_nt_ggml2` 40. The `gemm_nt_ggml` 162 are four different shapes per layer
(q_b, o_b, shared-expert up, shared-expert down) — the same-input/same-shape groups are already
served by `gemm_nt_ggml2` / `gemm_nt_ggml8` (122), so no same-shape `gemm_nt_ggml` batch was
left to add. Row benches: `mhc_mix` qf **M=4 0.0458 → 0.0385 ms**, bit-exact (M=1/4/6/16, 40
poisoned rounds, worst_bitdiff 0); `ds_pcn_mix_qf` vs old pcn+part_q+fin **M=4 0.0620 → 0.0596 ms**
(M=6 0.0607 → 0.0620 ms, i.e. 1.3 µs slower than the 3-launch arm but 2 launches fewer),
worst_diff 0 over 10 poisoned-scratch rounds across all outputs; `pcn+qf` 2-launch is 0.0541/0.0555.
Spec-OFF 22k deterministic content is byte-identical off/on (`7e6de7fe`, real step 40.6 → 38.73 ms).
Spec-ON content is not seed-pinned per boot, so exactness is pinned by the kernel bitdiffs, the
spec-OFF content match and kbench, not spec-ON md5. Quiet `:8020` 22k spec-ON (max_tokens 32,
final build): off real step mean **56.67 / median 56.19 ms**, on mean **52.20 / median 52.37 ms**
(mean −4.47 ms, median −3.82 ms), but the arms drew different content trajectories; matched-content
pairs are `0d7a9aa8` 53.58 → 50.83 (−2.75 ms) and `3c2f3f0b` 54.44 → 53.24 (−1.20 ms). The launch
floor saved (171 × 8.2 µs) is ≈1.4 ms, so the causal step gain is ≈1.5–2 ms; the ≥4 ms target is
met only on the uncorrected run mean, not on matched content. kbench task-listed fixtures all pass
(rows_ggml 22/22, rec78 40/40, rec91c_attn 144/144, rec91c_attn_m3 56/56, rec93b 16/16, rec97 4/4,
rec113 8/8, rec116 8/8). Code gate **`6b9ba6146f945506` PASS** on `78d98ed0`; no merge.

## What landed

- `libr4d/r4d_ds41_attn.metal` + `r4d_ds41_attn_metal.mm`:
  - `ds_mhc_mix_qf` (P_MIX_QF): the decode/`rows≤16` `mhc_mix` in one launch; the rightmost TG
    resets its row counter; scratch partials are atomic-stored/loaded to bypass the per-core L1.
  - `ds_mhc_collapse_norm` (P_CNORM): `mhc_collapse_rmsnorm` as one threadgroup a row — same
    per-column collapse order, same norm partition and wave sums, same output roundings.
  - `ds_pcn_mix_qf` (P_PCN_MIX_QF): pcn TG per row + Q=hc(hc+2)+1 mix TGs per row (256 threads;
    the 8 warps are the 8 part_q partials of a q, summed 0..7 as fin; the last q TG runs fin).
    The pcn TG writes out/x/y and signals; q TGs read out with 32-bit atomic loads (bypass L1)
    so the arithmetic is old part_q's; scratch is `rows*(Q+2)` uints zeroed by fin (shares the
    `mix_cnt_buf` per-stream buffer with `mhc_mix_qf`). Decode band `rows≤8, hc≤4`; **wide rows
    fall back inside the op launcher to old P_POSTN + P_MIX_PART + P_MIX_FIN** with a per-stream
    `mix_scr_buf` (keeps CED/prefill at the old 0.37+1.32 ms class; the atomic fold at 2337 rows
    cost 7.8 ms/call profile, 20× — see risks).
- `abi/rad_op_schemas.h`, `libr4d/r4d_ds41_elem_shapes.inc`, `arch/deepseek41/deepseek41.cpp`:
  `mhc_post_collapse_rmsnorm` gains the optional trailing mix operands (pre_mix/post_mix/comb_mix
  OUTO, fn/scale/base WGTO; params `M` range 1..rows, `iterations`, `hc_eps`) and `post_collapse_norm`
  declares the folded op when `world==1` and `RADIANCE_DEC_FUSE != 0`. The arch skips the following
  `mhc_mix` when the op is folded (`L.pcn_a_mix` / `L.pcn_f_mix`). Steered (control-vector) steps
  re-issue `mix_a` after `cv_fold`; the test counts those extra ops.
- `tests/deepseek41_test.cpp`: the GLP fold-count expectation includes the re-issued `mix_a` on
  `pcn_a_mix` layers; 23,999 checks over 33 cases pass.
- Slice 138 adds no new kernel symbol (the new symbols are internal to existing op rows); 138-fix3
  adds the capability op `mhc_post_collapse_rmsnorm_fold` served by the Metal-only row
  `mhc_post_collapse_rmsnorm_fold_bf16` (same launcher), so the 15-operand fold is issued only
  where a device row implements its trailing mix operands and HIP/host keep the 9-operand
  `mhc_post_collapse_rmsnorm`. 138-fix adds the committed kbench fixtures that run and value-check
  the kernels: `rec138_fuse` (7 cases; 138-fix2 adds the wide-row case) and `rec138_pcn_hc3`
  (2 cases), backed by new `libref`/`libavx` host rows for `mhc_collapse_rmsnorm` /
  `mhc_post_collapse_rmsnorm` (plus `ref_test`/`avx_cases` entries) and coverage ratchets under
  `data/kbench_rows/`.
- Rollback: **`RADIANCE_DEC_FUSE=0`** restores every old path — arch pcn fold off, host qf/CNORM/pcn
  qf off, old `mhc_mix` split and old pcn+mix declarations (launch probe reads 1265 again).

## Launch probe (22k, spec ON, `RADIANCE_LAUNCH_PROBE=1`, final tree)

| arm | pass 0 | pass −1 | pass 1 | total | pass-0 enqueue |
|---|---:|---:|---:|---:|---:|
| `RADIANCE_DEC_FUSE=0` | 1116 | 11 | 138 | **1265** | 7.563 ms |
| default (on) | 955 | 11 | 128 | **1094** | 4.468 ms |

Cut **171 launches (13.5 %)**: `mhc_mix` 172 → 9 (77 folds × 2 + 9 qf × 1) and
`mhc_collapse_rmsnorm` 16 → 8. `mhc_post_collapse_rmsnorm` stays 81 launches (one kernel either
way) but its 77 fused calls now carry the mix too.

## Row benches / exactness

- `mhc_mix` qf (`~/m138/qfbench2`, 40 poisoned rounds): M=1 0.0550→0.0411 ms, M=4 0.0458→0.0385,
  M=6 0.0448→0.0386, M=16 0.0430→0.0380; `rounds_bad=0 worst_bitdiff=0` for all four.
- pcn+mix (`~/m138/pmqbench`, 10 poisoned rounds, M=4/6, all six outputs compared):
  `o/x/y/po/cb/pre` bitdiff 0 vs old `ds_mhc_post_collapse_norm` + `ds_mhc_mix_part_q` +
  `ds_mhc_mix_fin`. Timings (REPS in one command buffer, ms/call):

  | M | old 3-launch | pcn + qf 2-launch | new `ds_pcn_mix_qf` 1-launch |
  |---:|---:|---:|---:|
  | 4 | 0.0620 | 0.0541 | **0.0596** |
  | 6 | 0.0607 | 0.0555 | 0.0620 |

  (The 1-launch fold beats the 3-launch baseline only at M=4; at M=6 its atomic-load/spin cost
  is 1.3 µs above the 3-launch arm, still 2 launches fewer.)
- Engine exactness: spec-OFF 22k content md5 `7e6de7fe` identical off/on (rows=1 path exercises
  `ds_pcn_mix_qf`, `ds_mhc_mix_qf`, `ds_mhc_collapse_norm` over the full 40-layer model);
  spec-ON md5 varies per boot (observed `658b9a00`, `a2c1b289`, `f7f23dce`, `0d7a9aa8`, `3c2f3f0b`,
  `74b7f53e`, `c1ec459a`, … even with `seed: 7`).
- `ds_mhc_collapse_norm` copies the old collapse per-column order and `ds_rmsnorm_row` partition
  (code-identical ops; spec-OFF content match confirms end-to-end).

## Quiet `:8020` 22k engine A/B (max_tokens 32, seed 7, qwatch daily `:8000` kept live)

`:8000` stayed live throughout (`pid 65301` untouched); `:8020` killed after every arm.
`already held`/`elastic` swung widely between arms; `qwatch` saw one daily request running
(`max_requests_running=1` every sample), so these are **not** TF-quiet rows.

| arm | real_step_ms samples (final build) | mean | median |
|---|---|---:|---:|
| off | 53.60, 52.25, 52.29, 62.44, 60.67, 58.78 | 56.67 | 56.19 |
| on | 52.39, 56.56, 47.83, 50.83, 53.24, 52.35 | 52.20 | 52.37 |

`real_step_ms = engine_step_seconds_decode_total / engine_steps_decode_total`. `predicted_ms/token`
ranged 19.7–36.2 ms/step-token only because acceptance/tok-per-step varied with content. Matched
content (identical md5, same draft rows): `0d7a9aa8` 53.58 → 50.83 ms/step (−2.75 ms);
`3c2f3f0b` 54.44 → 53.24 ms/step (−1.20 ms). Spec-OFF (deterministic): `7e6de7fe` 40.60 → 38.73
ms/step (−1.87 ms), predicted 40.53 → 38.65 ms/tok. The 171-launch floor predicts −1.4 ms, matching
the matched-content class; the −4.47 ms all-run mean is content/order confounded (the off arm drew
three `f7f23dce` slow-acceptance runs, the on arm none). **Goal verdict: ≥4 ms/step is met only on
the uncorrected mean (−4.47) / median (−3.82); causal/ matched-content gain is ≈1.2–2.8 ms.**

## kbench (`build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --all-rows`, final build)

- `~/m93b/rows_ggml.rkb` **22/22** (worst rel_l2 1.824e-06)
- `~/m93b/rec78.rkb` **40/40** (4.418e-05)
- `~/m93b/rec91c_attn.rkb` **144/144** (4.236e-04)
- `~/m93b/rec91c_attn_m3.rkb` **56/56** (1.635e-04)
- `data/kbench_rows/rec93b_prefill.rkb` **16/16** (1.886e-02)
- `data/kbench_rows/rec97_nax_i8.rkb` **4/4** (1.886e-02)
- `data/kbench_rows/rec113_dec256.rkb` **8/8** (1.652e-05)
- `data/kbench_rows/rec116_slots.rkb` **8/8** (7.785e-05)

138-fix fixtures (Mac build, `--kernels libr4d,libref --all-rows --coverage data/kbench_rows`):

- `data/kbench_rows/rec138_fuse.rkb` **14/14** (7 cases × libr4d/libref, 138-fix2; worst
  rel_l2 6.758e-05; 7/7 in guarded allocations, 0 overruns). `RAD_R4D_TRACE=1`: `ds_mhc_mix_qf`
  ×2, `ds_mhc_collapse_norm` ×2, `ds_pcn_mix_qf` ×1, `ds_mhc_post_collapse_norm` ×1 (9-op
  case), and the wide-row chain `ds_mhc_post_collapse_norm` grid=96 → `ds_mhc_mix_part`
  grid=768 (96 rows × 8) → `ds_mhc_mix_fin` grid=96.
- `data/kbench_rows/rec138_pcn_hc3.rkb` **4/4** (2 cases; worst rel_l2 7.796e-08; 0 overruns):
  `ds_pcn_mix_qf` at hc=3/n=512 and the even-width guard fallback `ds_pcn_mix` at hc=3/n=513.

## Gate

- `harbor gate radiance-mac --repo <worktree> --json`: first run failed `build-host` on the known
  ccache `__FILE__` trap (`text_test`, `quant_test`, `recipe_test`); removed those three `.o`,
  `CCACHE_DISABLE=1 ./build.sh --no-hip -b build-host`, `gbnf_test_shard3` flaked once then passed
  on rerun, re-gate **`6b9ba6146f945506` PASS** on code commit **`78d98ed0`** (build-host,
  build-mac, smoke-mac `radiance-on-mac-ok`). After gate `libr4d.so` mtime moved (20:19 local) and
  `strings` carries `ds_pcn_mix_qf`; `build/bin/radiance` is unchanged (plugin-only change; the
  binary was already 18:55 and the engine A/B ran on the same libr4d).
- Report/task/MEMORY commit gate runs after this file (see session summary).
- 138-fix: gate **`412f70af0a088a0f` PASS** on the working tree (build-host 202/202 with 2 known
  skips, build-mac passed, smoke-mac `radiance-on-mac-ok`); post-gate
  `build/radiance_home/kernels/libr4d.so` mtime 01:20 local and `strings` carries
  `ds_mhc_mix_qf`, `ds_mhc_collapse_norm`, `ds_pcn_mix_qf`; `:8000` daily untouched, no `:8020`
  server started.
- 138-fix2: gate **`bc9ec56aa1ab340b` PASS** on the working tree (first run hit the known ccache
  `__FILE__` trap: `text_test`, `quant_test`, `recipe_test`; removed the 3 `.o`,
  `CCACHE_DISABLE=1 ./build.sh --no-hip -b build-host` → build-host 202/202 with 2 known skips,
  build-mac passed, smoke-mac `radiance-on-mac-ok`); `:8000` daily pid 70995 from the separate
  `radiance-mac-daily` copy untouched, no `:8020` server started.

## Files

- `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm` — `ds_mhc_mix_qf`,
  `ds_mhc_collapse_norm`, `ds_pcn_mix_qf`, wide-row fallback, `mix_scr_buf`
- `abi/rad_op_schemas.h`, `libr4d/r4d_ds41_elem_shapes.inc`, `arch/deepseek41/deepseek41.cpp`,
  `tests/deepseek41_test.cpp`
- `docs/reports/138-decode-launches.md`, `tasks/138-decode-launches.md`, `MEMORY.md`
- 138-fix: `data/kbench_rows/rec138_fuse.{rkb,md}`, `data/kbench_rows/rec138_pcn_hc3.{rkb,md}`,
  `data/kbench_rows/kbench_rows_rec138_{fuse,pcn_hc3}_{libr4d,libref}.txt`,
  `libref/ref_{mhc.cpp,ops.h,registry.cpp,shapes.cpp}`, `libavx/avx_{glm,cases,registry}.cpp`,
  `libavx/avx_isa.h`, `tests/ref_test.cpp`, `abi/rad_op_schemas.h` (post/comb inout;
  138-fix2: inputs, post_mix/comb_mix outputs), `docs/OPS.md`, `arch/deepseek41/deepseek41.cpp`
- 138-fix2: `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`,
  `libr4d/r4d_ds41_elem.inc`, `libref/ref_mhc.cpp`, `libavx/avx_glm.cpp`, `abi/rad_op_schemas.h`,
  `docs/OPS.md`, `arch/deepseek41/deepseek41.cpp`, `data/kbench_rows/rec138_{fuse,pcn_hc3}.{rkb,md}`

## 138-fix — review fixes

- **Fixtures/ratchets (finding 1):** committed `rec138_fuse.rkb` + `rec138_pcn_hc3.rkb` with
  manifests and coverage ratchets; they actually dispatch and value-check `ds_mhc_mix_qf`
  (hc=4/3), `ds_mhc_collapse_norm` (hc=4/3), `ds_pcn_mix_qf` (hc=4, hc=3), the odd-width
  `ds_pcn_mix` fallback and the 9-op `mhc_post_collapse_rmsnorm` via libref oracle rows
  (replay 12/12 and 4/4, worst rel_l2 6.758e-05 / 8.093e-08, 0 guarded-alloc overruns).
  `mhc_post_collapse_rmsnorm`'s `post`/`comb` operands are now `inout` in the schema (they are
  written in place, and the fixture compares them too); `docs/OPS.md` and the arch comment updated.
- **Narrow-width scratch bug found by the fixture:** `ds_mhc_mix_qf` and the old
  `ds_mhc_mix_part[_q]`/`ds_mhc_mix_fin` addressed scratch as `row * chunks * Q` while writing
  8 warp partials per row (`sg in 0..7`), so when `chunks < 8` (e.g. n=512 hc=4, width 2048,
  chunks 2) rows overlapped and the kernel wrote past `r4d_rad_mhc_mix_scratch` (guarded replay:
  wrote 256 B past scratch, values 3.0e-2 off). Fixed the Metal stride to `row * 8 * Q` and the
  scratch need to `M * 8 * Q * 4`; fixture now 12/12 with 0 overruns. (Production-width shapes
  with chunks ≥ 8 were unaffected.)
- **Odd-width guard (finding 2):** `mhc_post_collapse_norm_m` now requires `(width & 1) == 0 &&
  (o->stride[0] & 1) == 0 && (qo[4] & 3) == 0` for `ds_pcn_mix_qf`, falling back to the old
  single-TG `ds_pcn_mix` otherwise; `rec138_pcn_hc3` case 1 (n=513, odd) proves the fallback
  path and passes 4/4.
- **Comment (finding 3):** the `ds_pcn_mix_qf` header now describes the pcn TG writing out/xc/y
  and a device-scope flag, the q TGs spinning on it and loading `out` with 32-bit atomic loads
  over bf16 pairs (even width/stride + aligned base required), and states the pcn-before-q
  scheduling assumption (no formal Metal cross-threadgroup ordering guarantee).
- **Scope honesty (finding 4):** the Result keeps −171 launches, matched-content 1.2–2.75 ms,
  ≥4 ms only on the uncorrected mean, and the non-quiet `:8020` A/B.

## 138-fix2 — second-round review fixes

- **Wide-row scratch overrun (finding 1):** the `rows > 8` fallback in
  `mhc_post_collapse_norm_m` (`libr4d/r4d_ds41_attn_metal.mm`) still sized scratch with
  `rows * chunks * (mix+1) * 4` (the old `chunks < 8` layout) while `P_MIX_PART` launched
  `rows * 8` threadgroups writing `row * 8 * Q` floats — OOB for narrow widths. The need is now
  `rows * 8 * (mix+1) * 4`; the fallback uses `a->scratch` when it is large enough (through
  `mspan`, keeping the offset) and otherwise a per-stream `mix_scr_buf`. The stale `chunks`
  comment is gone. `mhc_post_collapse_rmsnorm_bf16` now declares `r4d_rad_mhc_mix_scratch`
  (`M * 8 * Q * 4`), so kbench allocates that scratch with red zones and the wide-row replay
  checks the bound. Greedy grep found no other chunks-based scratch mismatch (the HIP copies
  keep the consistent `row * chunks * Q` stride with their `chunks`-sized need; unchanged). The
  HIP `r4d_ds41_elem.hip` launcher reads only operands 0..8 of `mhc_post_collapse_rmsnorm` and
  ignores the trailing mix operands 9..14, which 138-fix3 gates.
- **post_mix/comb_mix outputs ignored (finding 2):** libref, libavx and libr4d (both
  `ds_pcn_mix` and `ds_pcn_mix_qf`/`ds_pcn_mix_qf_fin` plus the mix part/fin fallback) ignored
  operands 10/11, so the declared outputs had zero references. They now write/compare
  `pre_mix`/`post_mix`/`comb_mix`; `kRadSo_pcn_mix` declares `post`/`comb` as inputs and
  `post_mix`/`comb_mix` as outputs (the engine passes post/comb again as the outputs, so the
  mix overwrites them in place; fixture binds distinct buffers and compares all three
  outputs). New recorded references are non-zero (hc=4 M=4: post_mix sumsq 15.986, comb_mix
  sumsq 4.004); `docs/OPS.md` and the arch comments updated.
- **Wide-row fixture row (finding 3):** `rec138_fuse.rkb` gains case 6 (`M=96, hc=4, n=512`),
  hitting the `rows > 8` fallback (`P_POSTN + P_MIX_PART + P_MIX_FIN`): need
  `96 * 8 * 25 * 4 = 76,800` bytes (old wrong-layout request was 19,200 B against 76,800 B
  written). `RAD_R4D_TRACE=1` shows `ds_mhc_post_collapse_norm` grid=96, `ds_mhc_mix_part`
  grid=768 (96 rows × 8), `ds_mhc_mix_fin` grid=96. Final Mac replay: **14/14** and **4/4**,
  worst rel_l2 6.758e-05 / 7.796e-08, **0** guarded-allocation overruns.

## 138-fix3 — third-round review fixes

- **Backend-safe pcn fold (finding 1):** the 15-operand fold is its own capability op,
  `mhc_post_collapse_rmsnorm_fold` (same `kRadSp_pcn_mix`/`kRadSo_pcn_mix` schema), served by one
  Metal-only row `mhc_post_collapse_rmsnorm_fold_bf16` (`ROW_DEV_NOTUNE` in
  `libr4d/r4d_ds41_ggml_metal_rows.cpp`, same launcher `r4d_rad_mhc_post_collapse_rmsnorm`,
  `r4d_rad_mhc_mix_scratch` and `r4d_shape_mhc_post_collapse_rmsnorm`). `post_collapse_norm`
  gates the 15-operand path on `rad_op_declared(b, "mhc_post_collapse_rmsnorm_fold")` and declares
  it through `rad_decl_op_optional`; a HIP build (shared `r4d_ds41_elem.inc` declares only
  `mhc_post_collapse_rmsnorm`) and the host (libref) take the old 9-operand
  `mhc_post_collapse_rmsnorm` path. Unit test `ds41_pcn_fold_needs_the_fold_op` (fake builder)
  asserts the Metal side declares the optional `_fold` op (4 weights, 5 reads, 6 writes), an
  undeclared `_fold` falls back to the 9-operand `mhc_post_collapse_rmsnorm` (5 reads, 3 writes)
  with no `asked_undeclared`, and `world > 1` stays plain.
- **Doc fixes (finding 2):** arch comment, `docs/OPS.md` and `abi/rad_op_schemas.h` now say
  `post`/`comb` are mhc_post's inputs and mhc_mix's outputs (not "the mix's inputs");
  `docs/OPS.md` gains the `mhc_post_collapse_rmsnorm_fold` row; the risk list below states the
  HIP copies do NOT implement the trailing fold operands; `tasks/138-fix2.md`'s Result reads
  **15 changed** files instead of "12 modified".
- **kbench:** existing `rec138_fuse` (14/14) and `rec138_pcn_hc3` (4/4) replays still pass; the
  15-operand cases dispatch the same launcher via the shared row `mhc_post_collapse_rmsnorm_bf16`.
- **Gate:** first run `7277c2dd0c626125` failed build-host on the known ccache `__FILE__` trap (`text_test`, `quant_test`, `recipe_test`) plus one timing `gbnf_test_shard3` fail; removed those 3 `.o`, `CCACHE_DISABLE=1 ./build.sh --no-hip -b build-host` (202/202, 2 known skips), re-gate **`324f7f37d268b86f` PASS** on code commit `d202f9bd` (build-host, build-mac, smoke-mac `radiance-on-mac-ok`); `:8000` daily pid 79196 (`radiance-mac-daily` copy) untouched, no `:8020` server. Mac kbench replay on the same `libr4d.so`: `rec138_fuse` **14/14** (6.758e-05; 7 cases guarded, 0 overruns), `rec138_pcn_hc3` **4/4** (7.796e-08; 2 guarded, 0).

## Risks / notes

- **HIP does NOT implement the fold operands:** `libr4d/r4d_ds41_elem.hip`'s
  `post_collapse_norm_body` reads only operands 0..8 (`t[0..8]`) and ignores the trailing
  `pre_mix`/`post_mix`/`comb_mix`/`fn`/`scale`/`base` (9..14); the shared
  `r4d_ds41_elem.inc` row declares the 15-operand schema on HIP too. 138-fix3 makes the fold its
  own Metal-only op `mhc_post_collapse_rmsnorm_fold` (row `mhc_post_collapse_rmsnorm_fold_bf16`)
  gated by `rad_op_declared`, so HIP/host issue only the 9-operand `mhc_post_collapse_rmsnorm`;
  without that gate a single-device HIP run would silently leave the mix outputs stale.
- **Wide-row regression is handled in the launcher, not the kernel**: `ds_pcn_mix_qf` at
  `rows=2337` (doc prefill) cost 7.8 ms/call profile (atomic out reads ~25×), so `rows>8` uses
  old P_POSTN + P_MIX_PART + P_MIX_FIN inside the same op; profile prefill pcn+mix reads
  1.485 ms/call vs off 1.699 ms/call, 2 launches/call vs 3 off.
- **M=6 kernel regression**: `ds_pcn_mix_qf` is 1.3 µs slower than the old 3-launch arm at M=6
  (0.0620 vs 0.0607), 5.5 µs slower than pcn+qf 2-launch; the lawless-3 verify path is M=4
  (0.0596 vs 0.0620). If depth-5 verify rows dominate later, switching `rows>4` to pcn+qf (2
  launches) would win back the kernel but lose 1 launch/call (~77 launches).
- **Spec-ON content is not seed-pinned**; single-pair step differences swing ±5 ms with content
  trajectory, so the matched-content pairs are the defensible step claim. Daily `:8000` was live
  (`max_requests_running=1`) during all A/B arms; no TF-quiet battery was possible.
- **No same-shape `gemm_nt_ggml` batch added** (audit above); remaining launch families still
  stand: `gemm_nt_ggml` 162, `attn_sparse_sink` 86 (2/call), `pcn` 81, `gemm_nt` 67,
  `rope_rows_roundtrip` 55, `rmsnorm` 48, `gemm_nt_f32` 46, `swiglu_clamped` 46,
  `router_scored_topk` 43, `ds41_rope_rows` 43, per-layer MoE/glue 40s.
- `RADIANCE_DEC_FUSE=0` rollback checked by launch probe (1265) and spec-OFF content (`7e6de7fe`).
- **Narrow-width `mhc_mix` scratch bug existed only on Metal's copy** (fixed here); the HIP
  `r4d_rad_mhc_mix_scratch`/kernels still use the old `row * chunks * Q` layout, so the same
  narrow-n (`chunks < 8`) overlap/OOB remains there. Wide production shapes (chunks ≥ 8) are
  unaffected.
- **Fixture weights are plain `f32` tensors** (`has_enc = 0`), so these fixtures check values
  but not quantized weight layouts; hc=3 pcn cases are split into `rec138_pcn_hc3` due to the
  kbench sampled-weight key collision noted in its manifest.
