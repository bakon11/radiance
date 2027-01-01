# 187 — Mac prefill MoE: 8-row tail tier for q128w2 (`gg_nax_moe_dev_iq2/iq3_q128w2`)

**Status:** NO-CHANGE — bench-only, no `libr4d/*` change. Two tail-only 8-row designs on `tools/bench187.mm`: gate_up_iq2 real **0.994×** (per-warp tile tail8) / **0.997×** (chunk-level tail8) vs base q128w2, below the ≥1.02× bar; every other shape **0.986–0.995×** vs ≥0.995×; bit-identical `diff 0` / `nonfin 0`; stretch ≥1.04× missed; no merge.
**Size:** L
**Base:** `mac/metal` @ `9ea94749` (184 merged)
**Branch:** `night/187-mac-moe-tail8`
**Date:** 2027-01-01

## Objective

184's default q128w2 prefill MoE kernel (`GG_NAX_MOE_DEV_Q128WC_KERNEL` in
`libr4d/r4d_ds41_ggml_i8.metal`) walks an expert's rows in 128-row chunks with 16-row
simdgroup tiles, so any partial tail rounds up to 16 rows. 184's row audit of the real
skew generator (T=36,871 active rows) measured pad16 waste **2,873 rows = 7.79 % of T**
vs pad8 **1,265 rows = 3.43 %**; an 8-row tail tier can recover at most **1,608 rows =
4.36 % of T** (the 16→8 gap). Earlier dual-tile 8-row prototypes cost ~2.5 % on uniform
rows and regressed iq3/down, so only the tail may use an 8-row tile; never call it inside
the 128-row chunk body or on uniform experts.

Try the narrow tail-only lever: inside q128w2, keep the 184 128-row chunk body
(`gg_q128_w_c_chunk`/`gg_q128_stage64c`) and hot-first expert dispatch exactly as-is;
when the remaining rows for an expert are 1..8, dispatch the existing slice-146
`gg_q128_tile<T, 8>` tail (same staging/route, bit-identical output); retain the 9..16
tile-16 path and all other shapes/layout. Add a host env rollback (e.g.
`RADIANCE_MOE_TAIL8=0`) that restores current q128w2 behavior. Bench first (at most two
tail designs on `tools/bench187.mm`); if no design clears the row bar, take the honest
bench-only NO-CHANGE path (no `libr4d/*` kernel change, report the numbers).

Do not touch decode slots, attention/indexer, 146 q128w, 184 stage64c body, or non-MoE
kernels.

## How

1. Read `docs/reports/184-mac-moe-rows.md` §3–4, §5 rows + `127`/`137` q128 tail palette;
   use `tools/bench184.mm` as the template for `tools/bench187.mm` (copy the bench shape
   harness + real skew generator, arms current tree q128w2 vs tail8 candidate(s) and the
   slice-146 `q128w` as reference). Compile against the repo `.metal` on Mac `~/m187/`.
2. Implement tail-only in `libr4d/r4d_ds41_ggml_i8.metal` (+ dispatch in
   `libr4d/r4d_ds41_ggml_metal.mm` if a new pipeline/env is needed): when rem ≤ 8 call
   `gg_q128_tile<T,8>` (or an equivalent minimal 8-row tile); leave rem>8 to the 184
   128-row chunk path. Prove no call-site change in the body: same `stage64c`, same
   reverse `ey`, same shapes/layouts. Keep output bit-identical to current q128w2
   (`bitdiff 0` over all rows); no non-finite.
3. Row bench M=36871 T (or replay real-skew generator shape from bench184/137), 9 reps
   quiet: gate_up_iq2 real ≥ **1.02×** vs current q128w2; every other shape (iq2/i3,
   gate_up/down, uniform/band rows) ≥ **0.995×**; exactness recorded. Stretch: ≥1.04×.
4. If landed: paired quiet engine A/B on `:8021` (same slice binary, env off vs default
   on, spec ON, greedy 4, fresh cache_n=0 prompts; quiet window = daily `:8000` stopped
   for the window + restored, lease): 130k `prompt_ms` on-arm ≤ base + 0.5 %, 64k ≤ base
   + 0.5 %, prompt_tokens/prompt_ms/tok/s/md5 both arms recorded (16-row body must be
   bit-identical; text_sha256 equal).
5. `tools/bench187.mm` committed; `docs/reports/187-mac-moe-tail8.md`; Result below; one
   `MEMORY.md` line; gate PASS final tip (build-host + build-mac + smoke-mac); push `fork
   night/187-mac-moe-tail8`; **no merge**.

## Acceptance

- `tools/bench187.mm` committed, runs repo `.metal` (sha256 quoted): quiet 9 reps at real
  skew M: gate_up_iq2 real ≥ 1.02× faster than current q128w2; all other shapes ≥ 0.995×
  (no slower); bitdiff 0 / bit-identical; no non-finite; kbench floors pass.
- If landed: paired quiet engine A/B same slice binary env off vs default on (`:8021`,
  fresh cache_n=0, spec ON, daily `:8000` stopped + restored): 130k + 64k prompt_ms ≤
  base + 0.5 %, prompt_tokens/prompt_ms/tok/s/md5 recorded, text_sha256 equal.
- kbench floors on final build: rec93b_prefill 16/16, rec97_nax_i8 4/4, worst rel_l2 =
  base 1.886e-2 (≤3e-2), rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56,
  rec91c_attn 144/144, rec74 all-rows 29/30 (pre-existing mhc_mix hc=8 exact miss, same
  with env off) + `--op index` 10/10, rec113_dec256 8/8, rec116_slots 8/8,
  rec121_attn_dec 8/8, rec140_attn_dec 12/12, rec141_fuse 14/14.
- Final gate PASS on the final tree (build-host + build-mac + smoke-mac); daily `:8000`
  restored answering (`back online.`); Mistral `:8020` untouched; shared
  `~/ai/src/radiance-mac` untouched (snapshot `~/ai/src/radiance-mac-187`); fork branch
  pushed; no merge until review verdict.
- NO-CHANGE path: if no design clears the ≤1.02× row bar after both designs, commit the
  bench + report only (no `libr4d/*` kernel change; rollback none); Status quotes
  NO-CHANGE + measured ratios.

## Stretch (not acceptance)

- Row ≥ 1.04× real gate_up_iq2; family −4.36 % rows realized; whole 130k prompt ≥ −0.5 %.

## Files

- `libr4d/r4d_ds41_ggml_i8.metal`
- `libr4d/r4d_ds41_ggml_metal.mm`
- `tools/bench187.mm`
- `docs/reports/187-mac-moe-tail8.md`
- `tasks/187-mac-moe-tail8.md`
- `MEMORY.md`

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Worktree `night/187-mac-moe-tail8`;
  Mac snapshot dir `~/ai/src/radiance-mac-187` (`MAC_SRC=ai/src/radiance-mac-187` for
  `scripts/mac/mac-build.sh` and `mac-smoke.sh`). Do not touch shared
  `~/ai/src/radiance-mac` (the live daily's landed 184 build), `~/ai/src/radiance-mac-185`,
  or the daily yaml `~/ai/src/radiance-mac/deploy/mac/mac-daily.yaml`.
- Daily `:8000` = landed 184, 4 slots, 12288; launcher shared
  `~/ai/src/radiance-mac/scripts/mac/serve-mac-daily.sh 8000`; launchd proxy
  `~/ai/bin/tf-dash-proxy.py` and wrapper `~/ai/src/radiance-mac-135/scripts/mac/serve-mac-daily.sh`
  both point at shared build + shared yaml. Leave UP during build/edit work. For the paired
  quiet A/B window stop it: kill `lsof -nP -iTCP:8000 -sTCP:LISTEN -t` listener + parent
  script; clamp loopback `:8000` with a dummy listener (`python3 -c ... bind 127.0.0.1:8000
  listen sleep 3600`) detached; at end kill dummy and restart `nohup bash
  ~/ai/src/radiance-mac-135/scripts/mac/serve-mac-daily.sh 8000 >> ~/ai/logs/radiance-mac.log
  2>&1 < /dev/null &` via ssh `bash -s` < file; wait ~50 s, `/v1/models` 200 + smoke
  `Reply with exactly: back online.`. Never touch `:8010`; Mistral `:8020` left as is.
- Daily-window lease: an AMD slice may be running on the AMD box. Before any window when
  the Mac daily is down, acquire the global lease `mkdir
  /home/don/.hermes/cache/scratch/daily_window.lease` (retry sleep 20 until it succeeds;
  `trap 'rmdir ...' EXIT` by the time the window ends). Never hold both dailies down.
- `:8021` arm serve: copy `deploy/mac/mac-daily.yaml` to a temp yaml, `sed -i '' -E
  's/^([[:space:]]*)port: [0-9]+/\\1port: 8021/'`, replace `radiance-mac/build/radiance_home`
  with `radiance-mac-187/build/radiance_home`; launch `~/ai/src/radiance-mac-187/build/bin/radiance
  --config <tmp>` in background (script file), poll `http://127.0.0.1:8021/v1/models` 200
  (load ~50 s), kill by PID.
- Build: `MAC_SRC=ai/src/radiance-mac-187 scripts/mac/mac-build.sh` from worktree root;
  after a revert/merge `rm -rf ~/ai/src/radiance-mac-187/build` (rsync mtime trap). Prove
  the plugin carries the new kernel (`strings .../libr4d.so | grep -c <new symbol>`).
- Gate (from worktree root): `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache"
  bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac-187 --repo "$PWD"`
  (recipe `workflow/recipes/radiance-mac-187.json`). Baseline tip `9ea94749` already carries
  184's PASS — no pre-gate before the first edit. If build-host fails only `text_test` /
  `quant_test` / `recipe_test` after a fresh ccache fill → delete stale `.o` + rebuild
  `CCACHE_DISABLE=1 cmake --build build-host -j8`, then re-gate (ccache `__FILE__` trap,
  never edit tests). Never put `-f` or `main` on a `git push` command line; push branch by
  name: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git -C
  <worktree> push -u fork night/187-mac-moe-tail8`, verify `git ls-remote fork
  refs/heads/night/187-mac-moe-tail8` == `git rev-parse HEAD`.
- kbench: `build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture
  <rkb> --all-rows`; fixtures on Mac under `~/m93b/` (`rows_ggml.rkb`, `rec78.rkb`,
  `rec91c_attn_m3.rkb`, `rec91c_attn.rkb`, `rec74.rkb`, `rec93b_prefill.rkb`,
  `rec97_nax_i8.rkb`) and repo `data/kbench_rows/` (`rec113_dec256.rkb`,
  `rec116_slots.rkb`, `rec121_attn_dec.rkb`, `rec140_attn_dec.rkb`,
  `rec141_fuse.rkb`, plus `rec93b_prefill.rkb`/`rec97_nax_i8.rkb`).
- Bench artifacts on Mac `~/m187/`; copy key logs into `docs/reports/187-mac-moe-tail8.md`
  as short tables.
- Commit early and push your branch before calling done; Result into this file + one
  MEMORY.md line; no merge.

## Result

**NO-CHANGE** — bench-only; no `libr4d/*` kernel/host change (repo `r4d_ds41_ggml_i8.metal` sha256 `b1ad79ba99432cee4a1482727fa8076ed6796d8e3731e11a2f013d4e30707512` unchanged, no `RADIANCE_MOE_TAIL8` rollback needed). Two tail-only designs were benched first on Mac `~/m187/` with `tools/bench187.mm` (sha256 `ffe9d55e8128b5306266d78df965e7f1b748a1cb7c2496be4eedb943c9a4b1a5`), compiled against repo metal + scratch candidates (`tmp187.metal` sha256 `dc357669f981ebbbfdb4b8041079350c008f42ccfd577e1c682c63e581709d31`). Quiet 9-rep run (`~/m187/bench_quiet3b.out` sha256 `abd93efb2658110235b55e3b5ade90aef82e3574a46f1e8d5dae70fd49b1094c`; run A `dcac34a8…` reproduced within 0.001×) on `Apple M5 Ultra`, `real dist T=36871 active=347 zero=37 hot(>160)=59 tail8_tiles=201`:

| shape | dist | base q128w2 ms | cand design2 (per-warp/tile tail8) ms → base/arm | cand design1 (chunk-level tail8) ms → base/arm | ref q128w ms → base/ref |
|---|---:|---:|---:|---:|---:|
| gate_up_iq2 | real | 14.603 | 14.691 → **0.994×** | 14.645 → **0.997×** | 15.552 → 0.939× |
| gate_up_iq2 | uniform96 | 11.524 | 11.593 → 0.994× | 11.579 → 0.995× | 12.156 → 0.948× |
| gate_up_iq3 | real | 15.291 | 15.372 → 0.995× | 15.362 → 0.995× | 15.958 → 0.958× |
| gate_up_iq3 | uniform96 | 12.132 | 12.200 → 0.994× | 12.217 → 0.993× | 12.403 → 0.978× |
| down_iq2 | real | 7.222 | 7.319 → 0.987× | 7.282 → 0.992× | 7.709 → 0.937× |
| down_iq2 | uniform96 | 5.748 | 5.796 → 0.992× | 5.805 → 0.990× | 6.123 → 0.939× |
| down_iq3 | real | 7.461 | 7.567 → 0.986× | 7.537 → 0.990× | 7.739 → 0.964× |
| down_iq3 | uniform96 | 6.021 | 6.058 → 0.994× | 6.088 → 0.989× | 6.199 → 0.971× |

Gate ≥1.02× on gate_up_iq2 real: **MISS** (best 0.994×); every other shape ≥0.995×: all rows 0.986–0.995× (missed by 0.5–1.4 % on most). Bit-exactness: both candidates vs base `diff 0` / `nonfin 0` / `max|d| 0.0` / `rel_l2 0.0` on every shape (`~/m187/bench_quiet3b.out`). Unmodified repo `.metal` smoke: `./bench187 187_metal_repo.metal 3` (`b1ad79…`) skips the missing candidate names and reports base/ref `diff 0` on all shapes (`~/m187/bench_repo_metal.out`, sha `05410a10…`). Designs: (1) chunk-level tail8 `...q128w2t8b` calls minimal 8×64×128 warp tile only when a whole expert chunk rem≤8 (75 experts); (2) per-16-row-tile tail8 `...q128w2t8` keeps `gg_q128_w_c_chunk`/`gg_q128_stage64c` unchanged for non-tail chunks and switches only the 1..8-row tail warp of a `rows%16∈1..8` chunk to 8×64×128 (201 partial tiles = 1,608 rows = 4.36 % of T). 8×64 descriptor probe `~/m187/probe8`: cap32, numeric match, m16x64_w1 1.935 ms vs m8x64_w1 1.087 ms. Failure: shared 256-thread staging/barrier dominates tail block critical path so halving one warp's MMA/apply buys ≈0 on real shapes (uniform-normalized gain ~0), while carrying `op16`+`op8` costs ~0.5–0.6 %; stretch ≥1.04× not met. A/B `:8021` and new env rollback skipped (nothing landed); kbench floors run on final build `~/m187/kbfloors187.out` (sha `25c74d0f8070984be63197e24994791629e2f7d4bee756d301eb642d7526cd9d`) equal 184 base: rec93b 16/16 1.886e-2, rec97 4/4, rows_ggml 22/22, rec78 40/40, rec91c 56/56 & 144/144, rec113 8/8, rec116 8/8, rec121 8/8, rec140 12/12, rec141 14/14, rec74 index 10/10 exact 0.0 and all-rows 29/30 pre-existing `mhc_mix hc=8`. Report `docs/reports/187-mac-moe-tail8.md`; artifacts `~/m187/`; daily `:8000` restored `models=200` after every quiet window, shared `~/ai/src/radiance-mac` untouched, `:8020` untouched; gate PASS **a7870cf6c187f440** on `9861fdf1` (build-host 198 tests / build-mac `radiance-on-mac-ok` / smoke-mac `radiance-on-mac-ok`, evidence `/home/don/llms/research/harbor/.harbor/evidence/2027-01-01T12-31-53-913Z-radiance-mac-187-a7870cf6c187f440.json`; first gate hit the known ccache `__FILE__` `text_test`/`quant_test`/`recipe_test` trio, fixed by deleting those 3 `.o` and rebuilding with `CCACHE_DISABLE=1`); final tree re-gate digest recorded in final answer; fork `night/187-mac-moe-tail8` pushed; no merge.

