# 140 — decode attention small-M tensor path (split policy for M <= 8)

**Slice:** 140 · **Branch:** `night/140-decode-attn-smallm` · **Base:** `mac/metal` @ `79be7c1b` (139) · **Date:** 2026-12-26

**Result:** the small-M tensor attention already exists at this tip — slice 121's
`ds_attn_dec_sgmm` + merge (simdgroup 8x8 bf16 MMA) serves `M < 64` — but its split-K count was
fixed at **4** (2 past 192 groups) and is latency-bound: each threadgroup sweeps `nk/4` keys
(160 of 640 at 22k). Raising the split count **only for `rows <= 8`** to
`min(16, 512 / (rows * H/8))` (M=1..4 **16**, M=5 12, M=6 10, M=7 9, M=8 8; rows 9..63 keep the
121 policy, prefill M >= 64 keeps NAX/mh8/mh4 and 136's wide lf8 gate untouched) is the whole code
change: `libr4d/r4d_ds41_attn_metal.mm` `attn_dec_splits` (+18 lines, rollback
**`RADIANCE_ATTN_DEC_SPLIT=0`** restores the old 4/2 policy). Row bench at 22k lf8 H=64
(M=1/2/4/6, ratio 1/2, paired kernel+merge): old 4-split **0.090–0.110 ms** → new **0.042–0.064 ms**
(1.8–2.4x; M=4 0.091/0.110 → 0.049/0.053). Paired `:8020` engine A/B at 22k (`:8000` daily live
with 1 streaming request throughout; paired not TF-quiet): **spec ON 53.30 → 50.82 ms/step mean
(median 53.34 → 50.69, −2.48 mean / −2.65 median ms, −4.7 %)**; **spec OFF deterministic content `2bc6b2de` byte-identical, 41.00 → 37.84 ms/step
(−3.16 ms, −7.7 %)**. Goal **>= 1.5 ms/step met**. New 7-case fixture
`data/kbench_rows/rec140_attn_dec.rkb` (+ manifest + coverage ratchets): **12 checked, 12 passed,
0 failed, 2 vacuous, worst rel_l2 5.307e-05**; all prefill/row floors unchanged (rec121 8/8
5.307e-05, rec91c_attn 144/144, rec91c_attn_m3 56/56, rec93b 16/16, rec97 4/4, rows_ggml 22/22,
rec78 40/40, rec74 29/30 pre-existing + index 10/10). Gate **`aa32320d74ea1be5` PASS** on
`1c0b1d0c` (build-host 202/202, build-mac, smoke-mac `radiance-on-mac-ok`). No merge.

## What the tip actually runs at M <= 8

The task text (decode-parity §3-4, written at slice 105) assumed decode M=1..6 still ran the FMA
`mh4` row at ~5.7 ms/step. At this base (139) slice 121 is merged: `attn_sparse_m` dispatches
`ds_attn_dec_sgmm` for `M < 64, H%8==0`, with split-K parts + `ds_attn_dec_sgmm_merge`. Same-serve
profile at 22k spec ON reads `attn_sparse_sink` **2.79 ms/step** (40 calls, ~0.069 ms/call) before
this change — not 5.7. Row bench at the real 22k shapes (NE=22528, H=64, D=512, win=128,
topk=512, lf8, random `sel` per row, 20-rep medians; host baseline is `mh4` for M>=2 and single
kernel at M=1):

| M | ratio | `mh4` ms | `single` ms | `nax_lf8` ms | old sgmm s4 ms | new (policy) ms | split |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.1728 | 0.1462 | 0.2771 | 0.0933 | **0.0419** | 16 |
| 2 | 1 | 0.1590 | 0.1685 | 0.2674 | 0.0914 | **0.0430** | 16 |
| 4 | 1 | 0.1818 | 0.3038 | 0.2588 | 0.0905 | **0.0492** | 16 |
| 6 | 1 | 0.1836 | 0.3393 | 0.2583 | 0.0930 | **0.0569** | 10 |
| 1 | 2 | 0.1588 | 0.1462 | 0.2913 | 0.1094 | **0.0451** | 16 |
| 2 | 2 | 0.1596 | 0.1701 | 0.2832 | 0.1075 | **0.0470** | 16 |
| 4 | 2 | 0.1794 | 0.3070 | 0.2744 | 0.1071 | **0.0532** | 16 |
| 6 | 2 | 0.1828 | 0.3291 | 0.2735 | 0.1103 | **0.0635** | 10 |

- **Reusing `ds_nax` at M <= 8 would lose**: `ds_attn_sparse_sink_nax_lf8` is 0.258–0.294 ms at
  M=1..6 (0.44–0.52x mh4), because its grid is only `(H/16, M)` with no split-K. The small-M
  tensor row is 121's `ds_attn_dec_sgmm`; the lever is its split count, so NAX stays M >= 64
  unchanged.
- Splits bin the sweep (`M*(H/8)*splits` target 512, cap 16): M=1..4 s16, M=5 s12, M=6 s10,
  M=7 s9, M=8 s8. Row bench sweeps at M=4: s4 0.091/0.110, s8 0.059/0.067, s12 0.051/0.056,
  s16 **0.049/0.053**; at M=6: s8 0.064/0.072, s10 **0.057/0.064**, s12 0.061/0.065, s16
  0.078/0.082 (beyond ~512 TGs the extra per-TG Q load/table init/tail loses). M>=9 keeps
  121's `g>=192?2:4`.
- Scratch unchanged: `attn_dec_parts_max` loops the same `attn_dec_splits`, and the new band's
  max `r*s` (64 at H=64) is below the old band's 126 (r=63, s2), so `r4d_rad_ds41_attn_sparse_sink_scratch`
  returns the same or a smaller bound.
- Probed and rejected: `e4a` arithmetic instead of the threadgroup e4 table in
  `ds_sgmm_key8` (table lookup wins: s16 M=4 0.050 → 0.056/0.060 ms, r1/r2); a 128-thread
  `ds_attn_dec_sgmm_merge128` (bit-identical, 0/131072 diffs, merge 17.8 → 15.4 µs at s16, only
  ~0.1 ms/step — not worth a new kernel name); 136's pre-widened bf16 key cache not extended to
  decode (doubles key bytes; the 544-B tg read is already contiguous).

## Profile (same binary, `--profile-ops`, `:8020`, doc then 22k p22147 max_tokens 4 + 64)

Positive-row deltas over 48 steady decode tables (40 attention calls a step):

| family | old `RADIANCE_ATTN_DEC_SPLIT=0` ms/step | new ms/step |
|---|---:|---:|
| `attn_sparse_sink` | 2.791 | **0.468** |
| `moe_gemm_ggml_gated` | 2.897 | 2.710 |
| `gemm_nt_ggml` | 4.876 | 4.870 |
| `mhc_post_collapse_rmsnorm` | 4.954 | 5.024 |

Real profiled step 51.49 → 48.53 ms (−2.96 ms/step); only attention moves. The profile family
delta (−2.3 ms/step) matches the unprofiled A/B. (Real verify rows share the same selected keys
across M rows, so the engine's attention call is cheaper than the independent-row row bench;
the bench is the isolated path comparison.)

## Engine A/B (`:8020` only, daily config, 22k `p22147`, max_tokens 32, spec ON/OFF)

**Not TF-quiet**: the live `:8000` daily served a 174 020-token streaming request throughout
(`vllm:num_requests_running` = 1 at every 0.2 s sample in all arms; `qwatch` max 1,
nonzero_samples == samples). Arms alternate old (`RADIANCE_ATTN_DEC_SPLIT=0`) / new in the same
window; `:8020` killed after each arm; `:8000` pid 10899 untouched.

| arm | step ms | tok/step | steps | content md5 |
|---|---:|---:|---:|---|
| spec ON old p0 | 51.92 | 2.67 | 12 | `0d7a9aa8` |
| spec ON old p2 | 53.20 | 2.07 | 15 | `38621de0` |
| spec ON old p5 | 54.59 | 1.94 | 17 | `3c2f3f0b` |
| spec ON old p7 | 53.47 | 2.00 | 17 | `c1ec459a` |
| **spec ON old mean / median** | **53.30 / 53.34** | | | |
| spec ON new p1 | 51.47 | 2.40 | 15 | `2cd4c76a` |
| spec ON new p3 | 50.41 | 1.88 | 17 | `dd17e931` |
| spec ON new p4 | 50.71 | 1.82 | 17 | `95b3de6b` |
| spec ON new p6 | 50.67 | 2.13 | 15 | `c1d76ed6` |
| **spec ON new mean / median** | **50.82 / 50.69** | | | |
| spec OFF old o0 | 41.00 | 1.00 | 31 | `2bc6b2de` |
| spec OFF new o1 | **37.84** | 1.00 | 31 | `2bc6b2de` (identical) |

- **Spec ON delta: −2.48 ms/step mean, −2.65 median** (−4.7 %; per-step is the stable comparator,
  content varies per boot as recorded in 132/135/138). Goal >= 1.5 ms/step met.
- **Spec OFF deterministic: −3.16 ms/step (−7.7 %), 31 steps both, content byte-identical**
  (`2bc6b2de`, len 160) — exactness held end-to-end across 40 layers.
- `prompt_ms` is page-cache noise (old 11.27–13.24 s, new 11.52–14.08 s); prefill attention
  path (M >= 64) is untouched.

## kbench (`build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --all-rows`)

- **`data/kbench_rows/rec140_attn_dec.rkb`** (new 7-case fixture: ratio2 lf8 M=1/2/4/6, ratio0
  M=1/4, bf16 ratio2 M=4): **12 checked, 12 passed, 0 failed, 0 skipped, 2 vacuous, worst
  rel_l2 = 5.307e-05**; coverage ratchets `kbench_rows_rec140_attn_dec_{libr4d,libref}.txt`,
  manifest `rec140_attn_dec.md`; rerecorded on the Mac build (0 dropped).
- `rec121_attn_dec.rkb` 8/8 (5.307e-05; rollback arm 8/8 5.311e-05), `rec91c_attn.rkb` 144/144
  (4.236e-04), `rec91c_attn_m3.rkb` 56/56 (1.404e-04), `rec93b_prefill.rkb` 16/16 (1.886e-02),
  `rec97_nax_i8.rkb` 4/4 (1.886e-02), `rec113_dec256` 8/8 (1.652e-05), `rec116_slots` 8/8
  (7.785e-05), `rows_ggml` 22/22 (1.824e-06), `rec78` 40/40 (4.418e-05), `rec74` 29/30
  (pre-existing `mhc_mix hc=8` exact fail, 2.520e-03) + `--op index` 10/10 exact.
- `RADIANCE_ATTN_DEC_SPLIT=0` restores the 121 split policy (`rec121`/`rec140` pass at 5.311e-05);
  the env is the rollback and A/B arm. No new kernel name was added; the fixture covers the
  existing `ds_attn_dec_sgmm`/merge path at the new split counts.

## Gate

`harbor gate radiance-mac --repo <worktree> --json`: first run failed the known ccache `__FILE__`
trap (`text_test`, `quant_test`, `recipe_test`); those 3 `.o` rebuilt with `CCACHE_DISABLE=1
./build.sh --no-hip -b build-host` (202/202 pass), re-gate **`aa32320d74ea1be5` PASS** on code
commit **`1c0b1d0c`** (build-host 23.1 s / 202 tests, build-mac, smoke-mac
`radiance-on-mac-ok`). After gate `libr4d.so` mtime moved (21:31 local) and strings carry
`ds_attn_dec_sgmm`; `build/bin/radiance` unchanged (plugin-only change). Report/task/MEMORY
commit **`cb624af0`** final gate **`6e49e3374269a7ae` PASS** (build-host 22.6 s/202 tests,
build-mac 5.2 s, smoke-mac 0.1 s; digest cited in the following citation commit).
`deploy/mac/mac-daily.yaml` untouched; `:8000`
daily pid 10899 untouched; `:8020` dead after every arm; no TF restart; no broad pkill.

## Skipped / risks

- Not TF-quiet: live daily had 1 streaming request throughout (same situation as 121/138/139);
  paired same-window A/B with consistent per-step deltas (−2.5 spec ON, −3.2 spec OFF exact) is
  the evidence.
- Split-K reduction order changes the partial-sum grouping, so outputs are **not bit-identical to
  slice 121's 4-split path** (rel_l2 vs libref unchanged at 5.307e-05; spec-OFF 32-token model
  output is byte-identical `2bc6b2de`). Spec-ON content varies per boot as before; exactness is
  pinned by spec-OFF content, rec140/rec121 kbench, and the same kernel arithmetic.
- Band M=9..63 and all prefill M >= 64 (including 136's widened lf8 path: `S==1`, `cbs==ratio`,
  `M>=64`, `H%16==0`, `nk<=768`) are untouched; only `rows <= 8` changes splits.
- Scratch bound (`attn_dec_parts_max`) did not grow; M=8 uses an 8-split/64-row band, parts
  buffer at H=64 = 8.4 MiB (<= prior 15.8 MiB).
- Scored/adaptive draft depth 4 moves the verify M to 5 (s12) — row bench covers M=2..8; the
  policy follows the same `512/g` rule rather than a hard-coded M=4.

## Files changed

- `libr4d/r4d_ds41_attn_metal.mm` — `attn_dec_split_old()` / `attn_dec_splits` M<=8 policy (+18)
- `data/kbench_rows/rec140_attn_dec.rkb`, `rec140_attn_dec.md`,
  `kbench_rows_rec140_attn_dec_{libr4d,libref}.txt`
- `docs/reports/140-decode-attn-smallm.md`, `tasks/140-decode-attn-smallm.md`
- `MEMORY.md` (one line)
- Evidence Mac `~/m140/` (`bench140*.mm`, `attn_e4a.metal`, `attn_merge.metal`,
  `bench_merge*.mm`, `prof140.sh`, `run140.py`, `ab140.sh`, `ab140off.sh`, `prof_old.log`,
  `prof_new.log`, `kb140.sh`, `kb140_default.log`), host
  `~/.hermes/cache/scratch/m140/`.
