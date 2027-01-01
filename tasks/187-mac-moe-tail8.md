# 187 — Mac prefill MoE: 8-row tail tier for q128w2 (`gg_nax_moe_dev_iq2/iq3_q128w2`)

**Status:** pending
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

Pending.
