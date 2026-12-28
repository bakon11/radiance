# 170 — decode kernel: row-shared `mhc_post_collapse_rmsnorm_fold` (4 rows share one `fn` read)

**Status:** merged · **Size:** M/L · **Base:** `main` @ `6f9355bd` (rc4 + 167 + 168 + 168b + 169) · **Branch:** `night/170-fold-rowshare` (NO-CHANGE map, tip `64d1ea33`, review merge, merged `5588d82f`, gate `43431258838cd613`)

## What

RC5 decode kernel work. RC4 daily 67.2 tok/s (BB). 167 map: the per-layer chain is 17 launches ×
40 layers; launch overhead is not the drain — **kernel time is**. `mhc_post_collapse_rmsnorm_fold`
is 77 calls/pass, **2.13 ms/step** (~27.6 µs each, ~300 GB/s): the fold's **4× `fn` re-read**
(608 → 152 MB/step if the 4 rows share one `fn` read) and the 4-TG pc phase are its bottleneck
(167 trials: atomics not the limit; a row-shared split-K fold is the next attempt, expect
~0.9–1.2 ms/step).

**Do:** read `ds_pcn_mix` (r4d_ds41_attn.metal:1856 `ds_pcn_mix_body`, :2012 `ds_pcn_mix`,
fold in `libr4d/r4d_ds41_ggml_metal_rows.cpp`) and the 4-row/split-K structure. Make the
`fn` (fold weight) read shared across the 4 rows (or whatever the real re-read pattern is —
verify from the kernel + profile first, 20 min). Land it as a new/tuned kernel path behind a
rollback env flag if risky; bit-exact or measured-drift-honest vs the old kernel (compare the
fold output for a probe matrix; report exact md5/Δ).

## Bar

- Quiet `:8020` same-build paired A/B (doc probe 120 tok greedy × 3 fresh reps): fold family
  **≥ 35 % faster**, step **−0.8 ms or more** (expect 0.9–1.2), decode tok/s **+1.5 % or more**
  (honest if less); tok/step equal; md5 identical across reps; +5 % full slice is the stretch.
- Re-run the 167 base probe numbers as the control (base ~45.0–45.7 ms, 58.5–59.7 tok/s there;
  main has moved: use today's build as control).
- Quality: 4 doc prompts + 1 image smoke; if MSL math changed: rec170 kbench fixtures + floors
  equal base.
- Report `docs/reports/170-fold-rowshare.md` with the kernel structure found, the change, the
  A/B table; Result in task; append ONE MEMORY line (never rewrite MEMORY.md); gate PASS on
  final tip; push fork `night/170-fold-rowshare` (own call, askpass, no -f). **No merge.**
  Hard stop 100 min. NO-CHANGE with the measured map is valid.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP (main `6f9355bd`,
  4 slots) — stop before serving `:8020`, leave DOWN at the end (parent restores). Never touch
  `:8010`. One engine at a time. Build `scripts/mac/mac-build.sh` from the worktree. `:8020`
  from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to
  `build/radiance_home`), poll `/v1/models`, kill by PID. Artifacts `~/m170/`. 167 artifacts
  `~/m167/` (its probe scripts and base numbers).
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild with `CCACHE_DISABLE=1 cmake --build build-host -j8`.
- Harbor hook: never put `git push ... main` or `-f` on a command line (even in a chain); push
  the branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/170-fold-rowshare`
  == `rev-parse HEAD`.

## Result

Done — **NO-CHANGE with the measured map** (bar missed; no code landed, branch tip = base + docs).

- The task's 4× `fn` re-read premise is falsified on the M5 Ultra: `fn`-loads-only q microbench ==
  empty kernel (12.2–13.3 µs vs 8.1–13.2 µs), i.e. the 1.97 MB f32 `fn` fits L2 and its 4× re-read
  costs ≈ 0. `bench170` rows sweep is flat (M=1 34.1 µs vs M=4 36.1 µs bench/call).
- Fold kernel (`ds_pcn_mix_qfw`, 56 TGs × 512 thr: 4 pcn TGs + 52 q TGs × 2 q) decomposes in bench
  (M=4 n=5120 hc=4 iters=20, ~12 µs dispatch floor incl.) into: old 0.0373 ms/call; pcn TGs alone
  0.0174–0.0181 ms (~5 µs real); q phase ~5–7 µs over floor (fn free, out atomic word loads
  ~2–7 µs); fin iters loop ~1 µs.
- Row-share candidates (fn shared across R=4 rows): KS=1 bit-exact 0.0540 (+45 % — 4-row fin was
  serial on one thread; per-row fin threads recovers KS=4 0.0425→0.0402), R=4 KS=2 0.0436,
  R=4 KS=4 0.0402 (+8 %), R=4 KS=4 explicit scalars 0.0395, QPT3 0.0376 (+1 %), QPT4 0.0397
  (+6 %), QPT3 KS2 76 TG 0.0346 (−7 %), QPT4 KS2 60 TG 0.0353 (−5 %), out-word pairing 0.0378
  (+1 %), split-pcn 2/4/8 slices per row **0.0330 / 0.0326 / 0.0352 (−12 / −13 / −6 %)**. All
  bit-exact candidates are neutral/slower; KS>1/pairing drift `pre/post/comb` a few ulp
  (out/x/y identical); split-pcn probe diff 0 but changes ss association.
- Best kernel gain −13 % (needs ≥35 %: 0.0373→≤0.0242 ms, ~8 µs; only ~5 µs pcn + ~5–7 µs q work
  are addressable, the ~12 µs 56-TG dispatch ramp and L2-resident fn dominate). Not landed:
  bar missed and the only sizeable candidate is not a guaranteed bit-exact change.
- Engine control (today's base build `6f9355bd`, quiet `:8020`, doc 2346 tok greedy 120 × 3 fresh,
  cache 0): step **45.0 / 45.7 / 45.5 ms**, tok/s **59.20 / 59.71 / 58.57**, tok/step
  2.67 / 2.73 / 2.67, draft 139/74, 136/75, 137/74, md5 `92257d74` / `53010bc8` / `93ae9b85` —
  identical to 167 base. No paired arm A/B (no code change); bench A/B table in report.
- Quality: kbench `rec161_mhc_fold.rkb` 6/6 worst rel_l2 1.051e-07 (base kernel `grid=56`);
  smoke caps chat/tools/reasoning/grammar/image/logprobs, 4 docs coherent + image "Red".
- No MSL/math change → no rec170 fixture, floors untouched. Artifacts `~/m170/`. Report
  `docs/reports/170-fold-rowshare.md`. `:8020` killed, daily `:8000` left down, `:8010` untouched.
- Gate: **c1026e2701c1b7ee** `radiance-mac` PASS on the final tree (docs-only follow-up re-gated on
  the final tip); fork `night/170-fold-rowshare` pushed, no merge.
