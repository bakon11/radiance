# 189 — Mac prefill mhc family fast paths (`ds_mhc_mix` / `mhc_post_collapse_rmsnorm_fold`)

**Status:** pending
**Size:** L
**Base:** `mac/metal` @ `9ea94749` (184 merged)
**Branch:** `night/189-mac-mhc-prefill`
**Date:** 2027-01-01

## Objective

AMD slice 188 just landed guarded prefill mhc fast paths (`libr4d/r4d_ds41_elem.hip` on R9700):
mhc_mix **WV4 split + `__fmaf_rn`** (HC<=4 rows>=128; 2.5825 → 1.8207 ms/call at rows=12288 =
**1.4184×**; mix family 1.4101×) and mhc_post_collapse_rmsnorm **128-thread 8-col vector**
(1.0175×; family 1.0183×; bitdiff 0); pair family **1.198×**; engine 130k **−2.177 %**, 64k
**−1.807 %**, HE/GSM hold. On Mac the prefill mhc family is still ~**10 % of the 130k wall**
(`mhc_mix` ~4.4 % in the 135 22k profile; `mhc_post_collapse_rmsnorm_fold` 6.52 % per the
roadmap; 175b split-pcn only covers the decode rows≤8 `ds_pcn_mix_qfw` path). Mac prefill uses
`ds_mhc_mix` / `ds_mhc_mix_r2` (large rows) and the wide-row `ds_pcn_mix_qf` fallback / fold.

Read `docs/reports/188-amd-mhc-prefill.md` (+ task/bench188) from the AMD repo and try up to two
candidate Mac designs on `tools/bench189.mm`: port/adapt the WV4 split + explicit FMA into the
Mac prefill mhc_mix kernel(s) for large rows/HC<=4 (scalar fallback intact), and/or vectorize
the wide-row pcn/fold kernel (8-col lane loads like 188's pcn or 175b split-pcn slice idea,
guarded by alignment/rows/size predicates; keep generic HC 2..8, odd/unaligned widths). Keep
the decode small-row kernels untouched; keep bit-exact where the old math allows; if FMA
changes sum order record maxabs/rel_l2 and require quality hold. Bench-first: at least one form
**≥1.20×** faster, other measured forms **≥0.995×**, pair family total **≥1.10×**; if landed,
add env rollback `RADIANCE_MHC_PREFILL=0`. If no design clears, honest bench-only **NO-CHANGE**
path (no `libr4d/*` change, report numbers).

## How

1. Read `docs/reports/188-amd-mhc-prefill.md` (AMD tree), `175b-fold-oob.md`, `170-fold-rowshare.md`,
   `135-prefill-dense.md`; profile/existing rows for Mac prefill `mhc_mix` and pcn fold (use
   `~/m189/`; actual 130k production rows from `tools/bench*`/profile logs if available).
2. Write `tools/bench189.mm` using the Mac `clang++` harness style (header command); arms =
   current tree Metal + candidate design(s); production shape `n=5120 hc=4 iters=20` with real
   prefill rows (large M; include rows seen at 130k); print ms, bitdiff/rel_l2/maxabs/nonfin.
   Compile against repo `.metal` (quote sha256); run bench quiet (daily `:8000` may stay up
   during bench or hold under lease; only paired engine A/B needs daily down).
3. Land winning path in `libr4d/r4d_ds41_attn.metal` + dispatch `libr4d/r4d_ds41_attn_metal.mm`;
   env rollback `RADIANCE_MHC_PREFILL=0`; keep generic dispatch + decode `ds_mhc_mix_qf` /
   `ds_pcn_mix_qfw` unchanged. Prove plugin carries new symbol/string.
4. If landed: paired quiet engine A/B on `:8021` (same slice binary env off vs default on,
   spec ON, greedy 4, fresh cache_n=0 prompts; Mac daily `:8000` held/restored + global lease):
   130k `prompt_ms` on-arm ≤ base −0.8 %; 64k ≤ base −0.5 %; prompt_tokens/ms/tok/s and text
   hashes both arms; quality HE/GSM spec-ON quick check (bit-identical expected for pcn; FMA
   mix may change hash — record, require quality held).
5. kbench floors; `docs/reports/189-mac-mhc-prefill.md`; Result + one MEMORY line; gate PASS
   final tip (`radiance-mac-189`, build-host+build-mac+smoke-mac); push `fork night/189-mac-mhc-prefill`;
   **no merge**.

## Acceptance

- `tools/bench189.mm` committed (sha256 quoted): quiet reps on production rows: at least one
  form ≥ **1.20×** vs current Mac; other forms ≥ **0.995×**; pair family total ≥ **1.10×**;
  exactness recorded (bitdiff 0 preferred; FMA record maxabs/rel_l2 + no nonfinite); kbench
  floors pass.
- If landed: paired quiet engine A/B :8021 env off vs on: 130k ≤ base −0.8 %, 64k ≤ base
  −0.5 %, hashes recorded, HE/GSM quick check holds (4/4, 8/8 both consistent with base).
- Final gate PASS on final tree; daily `:8000` restored answering (`back online.`); shared
  `~/ai/src/radiance-mac` untouched; Mistral `:8020` untouched; fork branch pushed; no merge
  until review.
- NO-CHANGE path: if no design clears after both designs, bench+report only (no libr4d change;
  rollback none); Status quotes NO-CHANGE + measured ratios.

## Stretch (not acceptance)

- Pair family **≥1.25×**; whole 130k prompt ≥ −1.5 %; both mix + pcn improve ≥1.20×.

## Files

- `libr4d/r4d_ds41_attn.metal`
- `libr4d/r4d_ds41_attn_metal.mm`
- `tools/bench189.mm`
- `docs/reports/189-mac-mhc-prefill.md`
- `tasks/189-mac-mhc-prefill.md`
- `MEMORY.md`

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Worktree `night/189-mac-mhc-prefill`;
  Mac snapshot dir `~/ai/src/radiance-mac-189` (`MAC_SRC=ai/src/radiance-mac-189` for
  `scripts/mac/mac-build.sh` and `mac-smoke.sh`). Do not touch shared `~/ai/src/radiance-mac`
  (live daily's 184 build), `~/ai/src/radiance-mac-187`, or the daily yaml
  `~/ai/src/radiance-mac/deploy/mac/mac-daily.yaml`.
- Daily `:8000` = landed 184, 4 slots, 12288; launcher shared
  `~/ai/src/radiance-mac/scripts/mac/serve-mac-daily.sh 8000`; launchd proxy
  `~/ai/bin/tf-dash-proxy.py` and wrapper `~/ai/src/radiance-mac-135/scripts/mac/serve-mac-daily.sh`
  point at shared build+yaml. Leave UP during edits/builds/row bench. For paired quiet A/B hold
  `:8000` with dummy listener after killing `lsof -nP -iTCP:8000 -sTCP:LISTEN -t` listener +
  parent; restart via `nohup bash ~/ai/src/radiance-mac-135/scripts/mac/serve-mac-daily.sh 8000
  >> ~/ai/logs/radiance-mac.log 2>&1 < /dev/null &` (ssh `bash -s` < file); wait ~50 s, `/v1/models`
  200 + smoke `Reply with exactly: back online.`; never touch `:8010`; Mistral `:8020` untouched.
- Lease: Mac 187 done; AMD daily `:8010` live main188; one-daily-down lease
  `mkdir /home/don/.hermes/cache/scratch/daily_window.lease` retry 20 s; `rmdir` at end; never
  both dailies down (check `scripts/night-one-up-guard.sh mac-slot|amd-slot`).
- `:8021` arm serve: copy `deploy/mac/mac-daily.yaml` to temp yaml, `sed -i '' -E
  's/^([[:space:]]*)port: [0-9]+/\\1port: 8021/'`; replace `radiance-mac/build/radiance_home`
  with `radiance-mac-189/build/radiance_home`; launch `~/ai/src/radiance-mac-189/build/bin/radiance
  --config <tmp>` in background (script file); poll :8021 `/v1/models` 200 (~50 s), kill by PID.
- Build: `MAC_SRC=ai/src/radiance-mac-189 scripts/mac/mac-build.sh`; after revert/merge
  `rm -rf ~/ai/src/radiance-mac-189/build` if needed.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac-189 --repo "$PWD"` (recipe `radiance-mac-189`). Baseline `9ea94749` carries
  184's PASS. If build-host fails only text/quant/recipe tests after ccache fill delete stale
  `.o` + rebuild with `CCACHE_DISABLE=1 cmake --build build-host -j8`; re-gate. Never put `-f`
  or `main` on `git push`; use `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh
  GIT_TERMINAL_PROMPT=0 git -C "$PWD" push -u fork night/189-mac-mhc-prefill`; verify `git ls-remote
  fork refs/heads/night/189-mac-mhc-prefill` == HEAD.
- kbench: `build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture
  <rkb> --all-rows`; fixtures on Mac `~/m93b/` (`rows_ggml.rkb`, `rec78.rkb`, `rec91c_attn_m3.rkb`,
  `rec91c_attn.rkb`, `rec74.rkb`, `rec93b_prefill.rkb`, `rec97_nax_i8.rkb`) and repo
  `data/kbench_rows/` (`rec113_dec256.rkb`, `rec116_slots.rkb`, `rec121_attn_dec.rkb`,
  `rec140_attn_dec.rkb`, `rec141_fuse.rkb`, etc.). Bench artifacts `~/m189/`; commit early,
  push branch before done, Result + MEMORY line; no merge.

## Result

Pending.
