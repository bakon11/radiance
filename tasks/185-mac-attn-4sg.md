# 185 — Mac prefill attention: 4-simdgroup shared-tensor tile (`attn_sparse_sink`)

**Status:** done — bench-only NO-CHANGE (no `libr4d/*` change)
**Size:** L
**Base:** `mac/metal` @ `9ea94749` (184 merged)
**Branch:** `night/185-mac-attn-4sg`
**Date:** 2027-01-01

## Objective

`attn_sparse_sink` is ~13.9 % of the 130k prompt wall at 183/184 (m183 wide profile family sum). The wide-KC K=32 kernel `ds_attn_sparse_sink_nax_lf8_w` (136 widen + 164 K=32) runs 7.63 / 8.11 ms a call at the M=6144 chunk shape (515.4 GFLOP; 67.5 / 63.5 TFLOPS) on the corrected `~/m165c/bench165`; single-simdgroup `matmul2d<16x32x32>` peak is 124.1 TFLOPS and an isolated `matmul2d<16x32x512, execution_simdgroups<4>>` shared-tensor probe hit 129.2 TOPS. 165b/c ablations showed barriers + partial-sum loads explain only 4–15 %, `persistent` was slower (0.96×, bit-exact), so the remaining gap is the tile mapping itself. Try the next lever: a 4-simdgroup shared-tensor attention tile (cooperative inputs, a head's 32 keys split 16/16 across sgroup 0/1 → 2-way cross-sgroup reduce + 4-lane shuffles; 16×512 PV cooperative destination), keeping the current head mapping and output; old kernel stays the default fallback (`RADIANCE_ATTN_4SG=0` restores the 164 wide kernel). Bench first (bench-first: at most two candidate designs on `tools/bench185.mm`); if no candidate clears the row bar take the honest bench-only NO-CHANGE path (no `libr4d/*` kernel change, report the numbers).

Do not touch decode slots, 136 wide read, 164 K=32 fallback kernel, 182/183 indexer or 184 MoE code. Default on only for the `_w` prefill kernel path.

## How

1. Read `docs/reports/136-prefill-attn-cache.md`, `164-prefill-3k.md`, `165-prefill-attn2.md` §4 and the m183 wide profile. Use `~/m165c/bench165` (`tools/bench165.mm` template; header carries the clang++ command) on Mac: compile the repo `.metal` and add source-substitution arms; baseline = current tree's `ds_attn_sparse_sink_nax_lf8_w` (K=32 wide), M=6144 H=64 D=512 win=128 topk=512 lf8 ratio1/ratio2, 4 TGs a row.
2. Prototype up to two shared-tensor tile designs (`matmul2d<16×32×512, execution_simdgroups<4>>` class for QK; matching PV destination; per-head mapping implemented as required); each is an arm of `tools/bench185.mm`: ms/TFLOPS/ratio and real bit-compare over all 201,326,592 outputs. If bit-exact is impossible, record max abs/rel_l2 and the changed summation order; require kbench `rec91c_attn` + `rec91c_attn_m3` floors and no non-finite.
3. Land the winning path in `libr4d/r4d_ds41_attn.metal` + dispatch in `libr4d/r4d_ds41_attn_metal.mm` (pipeline + env rollback `RADIANCE_ATTN_4SG=0` restoring the 164 wide kernel; keep `RADIANCE_ATTN_K32=0` / `RADIANCE_ATTN_WS=0` rollbacks working) inside the existing prefill `_w` dispatch gate (same shapes).
4. kbench floors; paired quiet engine A/B on `:8021` (same slice binary, env off vs default on, spec ON, greedy 4, fresh cache_n=0 prompts, quiet: daily `:8000` stopped for the window + restored): 130k `prompt_ms` on-arm ≤ base −2.0 %, 64k ≤ base (no regression); prompt_tokens / prompt_ms / tok/s / md5 both arms recorded.
5. `tools/bench185.mm` committed; `docs/reports/185-mac-attn-4sg.md`; Result below; one `MEMORY.md` line; gate PASS final tip (build-host + build-mac + smoke-mac); push `fork night/185-mac-attn-4sg`; **no merge**.

## Acceptance

- `tools/bench185.mm` committed, runs the repo `.metal` (sha256 quoted): at M=6144 ratio1 and ratio2 the best `4-sg` arm is ≥ 1.20× faster than the current `ds_attn_sparse_sink_nax_lf8_w` (median ≥5 reps); both ratios; exactness recorded (bit-diff 0 expected; else rel_l2/max diff + changed order; kbench floors pass).
- If landed: paired quiet engine A/B same slice binary env off vs default on (`:8021`, fresh cache_n=0, spec ON, daily `:8000` stopped + restored): 130k `prompt_ms` ≤ base −2.0 %, 64k ≤ base; prompt_tokens / prompt_ms / tok/s / md5 both arms recorded.
- kbench floors on the final build: rec93b_prefill 16/16, rec97_nax_i8 4/4, worst rel_l2 = base 1.886e-2 (≤3e-2), rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144, rec74 all-rows 29/30 (pre-existing `mhc_mix hc=8` exact miss, same with env off) + `--op index` 10/10, rec113_dec256 8/8, rec116_slots 8/8, rec121_attn_dec 8/8, rec140_attn_dec 12/12, rec141_fuse 14/14.
- Final gate PASS on the final tree (build-host + build-mac + smoke-mac); daily `:8000` restored answering (`back online.`); Mistral `:8020` untouched; shared `~/ai/src/radiance-mac` untouched (snapshot `~/ai/src/radiance-mac-185`); fork branch pushed; no merge until review verdict.
- NO-CHANGE path: if no arm clears the ≤1.20× row bar after both designs, commit the bench + report only (no `libr4d/*` kernel change; rollback none); Status quotes NO-CHANGE + the measured ratios.

## Stretch (not acceptance)

- Row ≥ 1.35× both ratios (family −25–30 %) ⇒ whole 130k prompt ≥ −3 % and 22k ≥ −5 %.

## Files

- `libr4d/r4d_ds41_attn.metal`
- `libr4d/r4d_ds41_attn_metal.mm`
- `tools/bench185.mm`
- `docs/reports/185-mac-attn-4sg.md`
- `tasks/185-mac-attn-4sg.md`
- `MEMORY.md`

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Worktree `night/185-mac-attn-4sg`; Mac snapshot dir `~/ai/src/radiance-mac-185` (`MAC_SRC=ai/src/radiance-mac-185` for `scripts/mac/mac-build.sh` and `mac-smoke.sh`). Do not touch shared `~/ai/src/radiance-mac` (the live daily's landed 184 build) or the daily yaml `~/ai/src/radiance-mac/deploy/mac/mac-daily.yaml`.
- Daily `:8000` = landed 184, 4 slots, 12288; launcher shared `~/ai/src/radiance-mac/scripts/mac/serve-mac-daily.sh 8000`; launchd proxy `~/ai/bin/tf-dash-proxy.py` and wrapper `~/ai/src/radiance-mac-135/scripts/mac/serve-mac-daily.sh` both point at shared build + shared yaml. Leave UP during build/edit work. For the paired quiet A/B window stop it: kill the `lsof -nP -iTCP:8000 -sTCP:LISTEN -t` listener + its parent script; launchd re-execs when `127.0.0.1:8000` is free → hold `:8000` with a tiny dummy loopback listener (`python3 -c 'import socket,time; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(("127.0.0.1",8000)); s.listen(8); time.sleep(3600)'` detached script file); at end kill dummy and restart `nohup bash ~/ai/src/radiance-mac-135/scripts/mac/serve-mac-daily.sh 8000 >> ~/ai/logs/radiance-mac.log 2>&1 < /dev/null &` (write local script file and run via `ssh 'bash -s' < file`; foreground `&` is refused), wait ~50 s, `/v1/models` 200 + smoke `Reply with exactly: back online.`. Never touch `:8010`. Mistral `:8020` left as is.
- Daily-window lease: an AMD slice may be running on the AMD box. Before any window when the Mac daily is down, acquire the global lease `mkdir /home/don/.hermes/cache/scratch/daily_window.lease` (retry sleep 20 until it succeeds; `trap 'rmdir ...' EXIT` by the time the window ends). Never hold both dailies down.
- `:8021` arm serve: copy `deploy/mac/mac-daily.yaml` to a temp yaml, `sed -i '' -E 's/^([[:space:]]*)port: [0-9]+/\1port: 8021/'`, and replace `radiance-mac/build/radiance_home` with `radiance-mac-185/build/radiance_home`; launch `~/ai/src/radiance-mac-185/build/bin/radiance --config <tmp>` in the background (script file), poll `http://127.0.0.1:8021/v1/models` 200 (load ~50 s), kill by PID.
- Build: `MAC_SRC=ai/src/radiance-mac-185 scripts/mac/mac-build.sh` from the worktree root; after a revert/merge `rm -rf ~/ai/src/radiance-mac-185/build` (rsync mtime trap). Prove the plugin carries the new kernel (`strings .../libr4d.so | grep -c <new symbol>`).
- Gate (from worktree root): `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac-185 --repo "$PWD"` (recipe file `workflow/recipes/radiance-mac-185.json`). Baseline tip `9ea94749` already carries 184's PASS `c1c744905adcb477` — no pre-gate before the first edit. If build-host fails only `text_test` / `quant_test` / `recipe_test` after a fresh ccache fill → `rm -f build-host/tests/CMakeFiles/rad_suite_text.dir/text_test.cpp.o build-host/tests/CMakeFiles/rad_suite_format.dir/recipe_test.cpp.o build-host/tests/CMakeFiles/rad_suite_format.dir/quant_test.cpp.o && CCACHE_DISABLE=1 cmake --build build-host -j8`, then re-gate (ccache `__FILE__` trap, never edit tests). Never put `-f` or `main` on a `git push` command line; push branch by name: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git -C <worktree> push -u fork night/185-mac-attn-4sg`, verify `git ls-remote fork refs/heads/night/185-mac-attn-4sg` == `git rev-parse HEAD`.
- kbench: `build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture <rkb> --all-rows`; fixtures on Mac under `~/m93b/` (`rows_ggml.rkb`, `rec78.rkb`, `rec91c_attn_m3.rkb`, `rec91c_attn.rkb`, `rec74.rkb`, `rec93b_prefill.rkb`, `rec97_nax_i8.rkb`) and repo `data/kbench_rows/` (`rec113_dec256.rkb`, `rec116_slots.rkb`, `rec121_attn_dec.rkb`, `rec140_attn_dec.rkb`, `rec141_fuse.rkb`, plus `rec93b_prefill.rkb`/`rec97_nax_i8.rkb`).
- Bench artifacts on Mac `~/m185/`; copy key logs into `docs/reports/185-mac-attn-4sg.md` as short tables.
- Commit early and push your branch before calling done; Result into this file + one MEMORY.md line; no merge.

## Result

**Result (2027-01-01): DONE — bench-only NO-CHANGE.**

- Two 4-simdgroup shared-tensor attention tile designs built and benched on
  `tools/bench185.mm` (repo metal sha256 `5d1982a9…`) against the current
  `ds_attn_sparse_sink_nax_lf8_ws`: A (split 32 keys 16/16, cross-sgroup reduce)
  and B (16 KiB chunked keys; `tools/arm185_b.metal`); C = B+16-key tile.
- Row M=6144: quiet B 18.73 / 17.69 ms vs base 7.55 / 8.10 ms (2.48×/2.18× slower);
  busy B 21.77 / 20.54 ms vs base 9.11 / 9.81 ms (2.39×/2.09×); A 17.51 ms vs 7.51
  (2.33×); C 29.32 / 26.83 ms vs 9.33 / 9.93 (3.14×/2.70×). Best is ~0.48× of base,
  nowhere near the 1.20× row bar. B/C exactness `bitdiff 106187` / `rel_l2 3.055e-38`
  / `maxabs 1.280e+02`, zero non-finite; A same.
- No `libr4d/*` or host code changed; tree stays at `9ea94749`; no kbench re-run
  needed (tree unchanged); bench+report committed; fork branch pushed, no merge.
- Gate PASS `89fbda8a4269ee2d` on tip `99f3764e` (build-host + build-mac + smoke-mac;
  after host rebuild of stale ccache text/quant/recipe objects; 172.6 s).
- Report: `docs/reports/185-mac-attn-4sg.md`. Next Metal lever: 8-row MoE tail (184
  audit pad8 recover 4.36%) or dense/indexer follow-up, not another attention retry.