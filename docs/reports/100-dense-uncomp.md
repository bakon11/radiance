# 100 — Prefill ≥ 1000: dense `gemm_nt_ggml` matmul2d uncompensated (dense weights half-rounded; doc text re-baselined)

**Result:** dropped the dense hi+lo weight-residual compensation in the Metal 4 `matmul2d`
`gemm_nt_ggml` path (`libr4d/r4d_ds41_ggml.metal`, `kCompDense = false`), so dense rounds
weights to half once like MoE (`kCompMoe = false`). Row bench first at the 93 dense shapes
(`~/m100/bench100`, compensated vs uncompensated source) gives **1.37–1.96×** per shape
(e.g. doc-shaped q6 `2337×25600×6144` 20.00 → 14.43 ms = 1.39×; q8 `2337×4608×5120`
2.76 → 1.73 ms = 1.60×), matching 93's uncompensated `35.56 ms` at `6144×25600×6144`
(ours 36.48 ms). Paired quiet battery in the held-180 window (TF `requests_running` 0
pre/mid/end, sampled max 0, `:8020` killed): base 99-tip `b3` doc prefill
`2337/3620.5 ms = 645.48 tok/s`; slice `s3` **3380.8 ms = 691.25**, `s3b` **3377.6 ms =
691.92** (+7.1 %); second pair `b2` 645.74 vs `s2` 691.28 / `s2b` 689.88 (+7.1 % / +6.8 %).
Doc text changed: **394 / `45578d2c89643b3b4b1839d6aac4690a`**, deterministic across six
slice rows; the other five contents stay m90. Profile table 0: `gemm_nt_ggml` **894.3 →
655.6 ms (−238.7 ms, −26.7 %)**, table 0 total 5062.4 → 4890.1 ms (−3.4 %), prompt_ms
5569.4 → 5402.6 ms (−3.0 %); all other families unchanged. Branch `night/100-dense-uncomp`
(base `night/99-prefill-attn-nax` @ `cbd82295`); no merge. Code commit `ba987b03` gate
**`3e5617f17c4b892b` PASS**; report/task/MEMORY commit `20f41352` final gate
**`ac80d9e829c04faa` PASS** (26.0 s, cited in Result by the following citation commit, as in 98/99).
Stretch 750 / 1000 missed (measured max 692.33).

## Code diff (the whole change)

`libr4d/r4d_ds41_ggml.metal` only:

- `constant bool kCompDense = true;` → `false` (comment updated: slice 100 drops dense
  compensation; dense runs uncompensated like MoE; text drift accepted). With
  `kCompDense=false` the `gg_nax_dense64<T,F32>` call passes `sw2 = nullptr`
  (`kCompDense ? sw + 128*32 : nullptr`), the `if (sw2)` residual store is skipped, the
  shared array is one `128*32` half tile, and the second `mm.run(tX, tW2, cT)` is not
  emitted. Same shape as the existing `kCompMoe=false` path; no host/kernel change, no new
  kernel name or kbench fixture.

## Bench first (row bench `~/m100/bench100`, Mac, before the build)

`bench100.mm` is the `~/m93/test_nax.mm` dense perf harness (same fill, same
`gg_nax_dense_*` kernels, `min` of 8 interleaved-rounds × 4 reps). `comp.metal` = base tree
`r4d_ds41_ggml.metal` (`kCompDense=true`); `uncomp.metal` = this slice's file
(`kCompDense=false`). Logs `~/m100/bench100_comp.log` / `bench100_uncomp.log` (host
`~/.hermes/cache/scratch/m100/artifacts/`). Shapes are 93's `out_perf.txt` dense shapes
plus the doc-shaped top dense rows (M=2337):

| tile, M×N×K (type) | compensated ms | uncompensated ms | speedup | uncomp GFLOP/s |
|---|---:|---:|---:|---:|
| q6, 6144×25600×6144 | 52.05 | **36.48** | 1.43× | 52980 |
| q6, 6144×5120×8192 | 14.13 | **10.08** | 1.40× | 51112 |
| q6, 6144×1024×4096 | 1.62 | **1.18** | 1.37× | 43647 |
| q8, 6144×4608×5120 | 7.21 | **3.67** | 1.96× | 79082 |
| q5, 6144×5120×2304 | 4.16 | **2.77** | 1.50× | 52384 |
| q6, 3072×4096×2304 | 1.79 | **1.24** | 1.44× | 46642 |
| q6, 2337×25600×6144 (doc) | 20.00 | **14.43** | 1.39× | 50951 |
| q6, 2337×5120×8192 (doc) | 5.92 | **4.13** | 1.43× | 47490 |
| q8, 2337×4608×5120 (doc) | 2.76 | **1.73** | 1.60× | 63817 |

The uncompensated `36.48 ms` at `6144×25600×6144` reproduces 93's `out_perf.txt` `35.56 ms`
(93's pre-compensation row bench); `52.05 ms` is the compensated path's cost in the same
harness (93 profile measured dense 893 ms compensated vs 671 uncompensated, consistent
with the measured 1.4×). The bench was taken while TF `:8000` served other clients
(`requests_running 0`; the harness is not quiet-dependent).

## kbench (Mac `~/m100f/snap`, `--kernels libr4d,libref`)

`~/m100f/kb100.sh` (same fixtures/commands as `~/m99f/kb99.sh`, log
`~/m100f/kbench_final.log`, host copy `.../m100/artifacts/kbench_final.log`):

- `rows_ggml.rkb` **22/22**, worst `1.824e-06`
- `rec78.rkb` **40/40**, worst `4.418e-05` (40 capped)
- `rec91c_attn_m3.rkb` **56/56**, worst `3.261e-09` (180 capped, 4 vacuous)
- `rec91c_attn.rkb` **144/144**, worst `1.161e-04` (4 vacuous)
- `rec74.rkb` **29/30**, worst `2.520e-03` (pre-existing `mhc_mix` hc=8), `--op index`
  **10/10** exact
- `rec93b_prefill.rkb` **16/16**, worst `7.390e-03`
- `rec97_nax_i8.rkb` **4/4**, worst `7.390e-03`

## Quiet battery (paired 99-tip base + slice, warm held-180 window)

Both rows run `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>` on `:8020` only
via `~/m100/run_pair100.sh` (reuses `~/m98/bat98b.sh`; `BASE=~/m99f/snap`,
`SLICE=~/m100f/snap`); the serve is killed after each row (no `:8020` listener afterwards).
TF `:8000` was never stopped/restarted. State prepared as 99: two 220 GiB anonymous touches
plus `dd if=<model>.rad of=/dev/null bs=1m count=180000` (97 report warm; inactive ~10.5M
pages = warm page cache). TF's pinned residency initially held 307 GiB (`b1` at held 307.00
/ elastic 177.81, not used); it unwound to held ~180.6 / elastic ~304.2 GiB before the
quoted pairs. `tensorfold:requests_running` is **0** at qpre/qmid/qpost and every 0.3 s
sample throughout (all rows 38–44 samples, all zero, max 0).

| row (snapshot) | UTC start→end | held / elastic | doc prefill 2337 (column A) | doc decode 128 (A/D) | code 128 |
|---|---|---|---|---|---|
| base `b2` (`m99f`) | 10:08:31→10:08:44Z | 180.63 / 304.19 GiB | 2337/3619.1 ms = **645.74** | 128/3198.7 = 0.04002 (draft 200/87) | 128/2441.1 = 0.05244 |
| **slice `s2`** (`m100f`) | 10:09:05→10:09:19Z | 180.61 / 304.21 GiB | 2337/3380.7 ms = **691.28** | 128/3285.4 = 0.03896 (205/89) | 128/2446.6 = 0.05232 |
| **slice `s2b`** (`m100f`) | 10:09:39→10:09:53Z | 180.61 / 304.21 GiB | 2337/3387.5 ms = **689.88** | 128/3281.8 = 0.03900 (205/89) | 128/2444.0 = 0.05237 |
| base `b3` (`m99f`) | 10:15:02→10:15:16Z | 180.63 / 304.19 GiB | 2337/3620.5 ms = **645.48** | 128/3203.1 = 0.03996 (200/87) | 128/2444.5 = 0.05236 |
| **slice `s3`** (`m100f`) | 10:15:36→10:15:50Z | 180.63 / 304.19 GiB | 2337/3380.8 ms = **691.25** | 128/3283.4 = 0.03898 (205/89) | 128/2444.9 = 0.05235 |
| **slice `s3b`** (`m100f`) | 10:16:10→10:16:24Z | 180.64 / 304.18 GiB | 2337/3377.6 ms = **691.92** | 128/3285.1 = 0.03896 (205/89) | 128/2446.5 = 0.05232 |

Earlier slice rows `s1`/`s1b` (10:06:56→10:07:08Z, held 180.88 / 304.19; 10:07:28→10:07:42Z,
held 180.60 / 304.22) read **692.31 / 691.49** doc prefill with the same contents. No
regression: slice doc prefill ≥ paired base in both pairs (`+7.1 %` / `+7.1 %`; s2b +6.8 %);
code 0.05232–0.05237 vs base 0.05244 (−0.2 % / −0.1 %, noise). Doc decode is lower in
absolute n/ms (0.03896–0.03900 vs 0.04002) because the doc text re-baseline shifts the
draft schedule (draft 205/89 vs 200/87) — the decode path is unchanged (the change is only
the M≥64 prefill dense kernel).

### Six contents (deterministic across `s1`, `s1b`, `s2`, `s2b`, `s3`, `s3b`)

| tag | len | md5 |
|---|---:|---|
| 29x37 | 4 | `390e982518a50e280d8e2b535462ec1f` (m90) |
| haiku | 87 | `b9744b105e723358c8b28c2b4e0405ca` (m90) |
| 17x23 | 28 | `78fde286d6e432c45c766b7b08d46512` (m90) |
| hello | 26 | `a771e39869e1d51f4502a605d202385f` (m90) |
| code | 480 | `c2f6cbc45129cc5d1c841fc71514343d` (m90) |
| doc | 394 | `45578d2c89643b3b4b1839d6aac4690a` (base 99-tip 443/`940076c3`) |

All six non-doc contents stay byte-identical to m90; only doc changes (half-rounded dense
weights vs the compensated second MMA). `s1`/`s1b`/`s2`/`s2b`/`s3`/`s3b` are byte-identical
for all six.

## Profile before/after (`prof97.sh`, doc 2337, max_tokens 4, qpost=0, `:8020` only)

Before = `~/m99f/snap` (99 final build), after = `~/m100f/snap` (this slice). Commands and
outputs: `~/m100/prof_before100.log`/`prof_before100.summary`, `~/m100/prof_after100.log`/
`prof_after100.summary` (host copy `.../m100/artifacts/`). Both serves `up=1 qpre=0` and the
same memory state: before held 180.63 / elastic 304.19 GiB, prompt_ms 5569.35; after held
180.63 / elastic 304.18 GiB, prompt_ms 5402.60. Table 0 (first prefill dump; 5 dumps total):

| family (table 0) | before | after | delta |
|---|---:|---:|---:|
| `gemm_nt_ggml` | 894.3 ms (1124 calls) | 655.6 ms (1124 calls) | **−238.7 ms (−26.7 %)** |
| `moe_gemm_ggml` | 1033.9 ms (160 calls) | 1032.0 ms (160 calls) | −1.9 (no code change) |
| `attn_sparse_sink` | 423.0 ms (80 calls) | 423.1 ms (80 calls) | +0.1 (no code change) |
| `token_map` | 1617.0 ms | 1631.3 ms | +14.3 (no code change; event-pair artifact) |
| `gemm_nt` | 180.7 ms (50 calls) | 180.2 ms (50 calls) | −0.5 (no code change) |
| table 0 total (dump `total`) | 5062.4 ms | 4890.1 ms | **−172.3 ms (−3.4 %)** |
| prompt_ms (doc 2337) | 5569.4 ms | 5402.6 ms | **−166.8 ms (−3.0 %)** |

Only `gemm_nt_ggml` has a code change; its −238.7 ms is the whole lever (profile event-pair
noise and `token_map` difference absorb the rest). Absolute totals are from this session
(page cache warm from the 180 GiB dd; 99's table 0 was 5409/5139 under a different memory
state), so the dense delta and matched-state prompt_ms pair are the evidence.

## Gate

- Code commit `ba987b03`: first gate failed only build-host tests 69 `text_test`, 84
  `quant_test`, 86 `recipe_test`, 103 `front_test` — the ccache `CCACHE_BASEDIR` relative
  `__FILE__` issue; those four objects (`tests/CMakeFiles/rad_suite_{text,format,server}.dir/
  {text,quant,recipe,front}_test.cpp.o`) were rebuilt with `CCACHE_DISABLE=1` (no repo
  change), all 177 tests pass; gate then PASS **`3e5617f17c4b892b`** (27.0 s, 3 steps).
- Report/task/MEMORY commit `20f41352` is the final gate commit: final gate
  **`ac80d9e829c04faa` PASS** (26.0 s, 3 steps); its digest is cited in Result by the
  following citation commit (as in 98/99).

## Risks / limits

- Removing dense compensation changes the model text: doc 443/`940076c3` → 394/
  `45578d2c89643b3b4b1839d6aac4690a`; the other five contents stay m90 and the new doc is
  deterministic across six slice rows. Doc decode timing is lower by 2.5 % from the shifted
  draft schedule (205/89 vs 200/87), not from a decode-path change. Text drift accepted
  since 98.
- `kCompDense=false` leaves the `sw2` branch/arg compile-time dead like the existing
  `kCompMoe=false` precedent; no new kernel name, pipeline, or kbench fixture. A later
  cleanup could drop `sw2` entirely (not done here).
- Bench first was taken with TF `:8000` live (requests_running 0); the paired quiet battery
  is the authoritative prefill number. The Mac's TF pinned residency was high (307 GiB) at
  first and unwound to held 180.6 before the quoted pairs; `b1` at 307 is not used.
- Stretch doc prefill ≥750 / ≥1000 missed (measured max 692.33 / 691.92).

## Files changed

- `libr4d/r4d_ds41_ggml.metal`
- `docs/reports/100-dense-uncomp.md`, `tasks/100-dense-uncomp.md`, `MEMORY.md` (one line)
