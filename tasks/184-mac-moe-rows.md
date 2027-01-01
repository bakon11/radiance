# 184 — Mac prefill MoE: staging-overlap tile + row/padding audit (`moe_gemm_ggml`)

**Status:** ready
**Size:** L
**Base:** `night/183-mac-indexer-nax-gather` @ `315ca342`
**Branch:** `night/184-mac-moe-rows`
**Date:** 2026-12-31

## Objective

`moe_gemm_ggml` is the largest remaining prefill family on `mac/metal` at 183: 34.6 % of the m183 wide-profile family sum (3 211.9 ms; gate_up iq2 2 156.5 / down iq2 1 055.4 / iq3 ~8 %), flat per 6 144-token chunk at 130k. Slice 146's warp-active 64-col `q128w` kernel holds it at ~190 TOPS. Slice 160's standalone bench (`~/m160/bench160.mm`, unchanged by 183) at the real prefill shape (gate_up N=4608 K=5120 ne=384 top_k=6): full kernel **12.15 ms** (96-row uniform) / 13.57 ms (skew 64/128/320); staging only (MMA removed) **3.70 / 4.11 ms**; MMA only (re-stage removed) **9.13 / 10.08 ms** — MMA ~75 % at ~190 TOPS (vs 250–253 TOPS full-rate micro), staging 30 % serialised after `op.run` in the same warps (double buffering overlaps only the 2 idle warps at 96 rows); a perfect staging↔MMA overlap caps at ~25 % of `moe_gemm_ggml` (~8 % of chunk, 160 §1).

Land the next lever from that ceiling. Bench at most two candidates before the full rebuild + battery:
1. **Warp-specialised staging overlap** in `gg_q128_w_chunk`: e.g. a wider threadgroup (384 threads — 8 MMA warps each owning its 16×64×128 warp tile + 4 dedicated stage warps filling the next 128-K 64-col panel into the double buffer) so staging runs concurrently with int8 MMA; only the i8 prefill band, same arithmetic (int32 MMA + same per-128-K fma chain order → bit-identical expected).
2. **Row-tail tile** — if the audit below finds the 16-row warp granularity wastes rows: an 8-row remainder tile (`matmul2d` M=8) or equivalent tail pair, only if the standalone bench beats base on the skew dist.

Row/padding audit on the real skew (T=36 871 expert rows for a 6 144-token chunk × top_k 6; 347 active experts, 55 with >160 rows, 43 zero, 67 % of rows in hot experts): Σ_e ceil(rows_e/16)·16 vs Σ rows (the 16-row granularity of 146) and what 8-row granularity would recover. The 137 figure 43 104 padded vs 36 871 real is the old 64-row palette, not the current 146 granularity — measure the current one.

Do not touch decode slots (T<16·ne / slots bands), the m2/hot fallback kernels, the M=128 path, or the 182/183 indexer work. Default on with env rollback restoring the 146 kernel.

## How

1. Read `docs/reports/146-prefill-moe.md` (q128w design + arithmetic), `docs/reports/160-prefill-3k.md` §1 (bench + ceiling) and the m183 wide profile above. Take one fresh profile row at your base if needed (`profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, fresh 130k prompt, :8021) to confirm the family values before editing.
2. `tools/bench184.mm` (template `tools/bench141.mm`, header carries the clang++ command; on Mac copy `~/m160/bench160.mm`): compile the repo `.metal`; measure base `gg_nax_moe_dev_iq2_q128w` on gate_up iq2/iq3 and down iq2/iq3 at the real skew dist (T=36 871, 347 experts, 55 hot, 43 zero — reuse the distribution from `~/m137/bench137.mm` / `~/m160/bench160.mm`) plus a 96-row uniform control; ≥5 reps median. Prototype candidates in a scratch `.metal` first; when a candidate wins port it into the repo `.metal`, rebuild the bench against the repo file and quote its sha256.
3. Wire the winning path into `r4d_ds41_ggml_metal.mm` (pipeline + env rollback, e.g. `RADIANCE_MOE_Q128W2=0` restores the 146 kernel; keep `RADIANCE_MOE_Q128W=0` / `Q128=0` working) inside the existing i8 prefill gate (`mt>=0`, `T>=16*ne`, `K%256==0`, iq2/iq3, `N%64==0`, `K%128==0`). Confirm the launcher path actually reached (`use_w` selects `g_pipe_moe_dev_q128w[mt]`).
4. kbench floors; exactness (bit-diff vs the 146 kernel on the bench; if arithmetic changed record rel_l2 + max diff and say so); paired quiet engine A/B on :8021 (same binary env off vs on, daily `:8000` stopped for the window then restored): 130k + 64k fresh `cache_n=0` prompts (`~/m183/prompts/`, `~/m183/run183.py` clone), spec ON, greedy 4, thinking off — record prompt_tokens, prompt_ms, tok/s = tokens/(ms/1000), content md5 both arms.
5. `docs/reports/184-mac-moe-rows.md`, Result below, one MEMORY.md line, gate PASS on the final tip (build-host + build-mac + smoke-mac), push `fork night/184-mac-moe-rows` (GitHub; own call, askpass, no `-f`), **no merge**.

## Acceptance

- `tools/bench184.mm` committed and runs the repo `.metal` (sha256 quoted): at the real skew dist gate_up iq2 new path ≥ 1.05× faster than the 146 `gg_nax_moe_dev_iq2_q128w` (median ≥5 reps), and not slower than base (≥1.00×) on gate_up iq3, down iq2, down iq3 and the 96-row uniform control; all 4 shapes' ms + ratios quoted; exactness recorded (bit-diff max 0 expected; state any difference and its cause).
- Profile/audit in the report: Σ_e ceil(rows_e/16)·16 vs real rows on the real skew and the waste %; hot/zero counts; 8-row-granularity recovery estimate; the post-183 family ms per chunk on base.
- Paired quiet engine A/B (same slice binary, env off vs default on, port 8021, fresh cache_n=0 prompts, spec ON, daily `:8000` stopped for the window + restored at end): 130k `prompt_ms` on-arm ≤ base −2.0 %, 64k ≤ base (no regression); prompt_tokens / prompt_ms / tok/s / md5 both arms recorded.
- kbench floors on the final build: rec93b_prefill 16/16, rec97_nax_i8 4/4, worst rel_l2 = base 1.886e-2 (≤ 3e-2), rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144, rec74 all-rows 29/30 (pre-existing `mhc_mix hc=8` exact miss, same with env off) + `--op index` 10/10, rec113_dec256 8/8, rec116_slots 8/8, rec121_attn_dec 8/8, rec140_attn_dec 12/12, rec141_fuse 14/14.
- Final gate PASS on the final tree (build-host + build-mac + smoke-mac); daily `:8000` restored answering (`back online.`); Mistral `:8020` untouched; shared `~/ai/src/radiance-mac` untouched (snapshot `~/ai/src/radiance-mac-184`); fork branch pushed; no merge until review verdict.

## Stretch (not acceptance)

- 130k `moe_gemm_ggml` family ≥ −10 % (roadmap P1 target −10–15 %); whole 130k prompt ≥ −3 % or 64k ≥ −5 % (146's family −16 % bought 130k prompt −4.7 %).

## Files

- `libr4d/r4d_ds41_ggml_i8.metal`
- `libr4d/r4d_ds41_ggml_metal.mm`
- `tools/bench184.mm`
- `docs/reports/184-mac-moe-rows.md`
- `tasks/184-mac-moe-rows.md`
- `MEMORY.md`

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Worktree `night/184-mac-moe-rows`; Mac snapshot dir `~/ai/src/radiance-mac-184` (`MAC_SRC=ai/src/radiance-mac-184` for `scripts/mac/mac-build.sh` and `mac-smoke.sh`). Do not touch shared `~/ai/src/radiance-mac` (other builds rsync there) or the daily's 183 snapshot `~/ai/src/radiance-mac-183`. Only one slice owns the Mac; no other slice is running now.
- Daily `:8000` (183 4-slot, pid 9405, launcher `~/ai/src/radiance-mac-135/scripts/mac/serve-mac-daily.sh 8000`): leave UP during build/edit work. For the paired quiet A/B window stop it: kill the `lsof -nP -iTCP:8000 -sTCP:LISTEN -t` listener + its parent script; the launchd `local.tfdash` proxy (`~/ai/bin/tf-dash-proxy.py`) re-execs the daily when `127.0.0.1:8000` is free → hold the port with a tiny dummy loopback listener (`python3 -c 'import socket,time; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(("127.0.0.1",8000)); s.listen(8); time.sleep(3600)'` in a detached file script) so no daily respawn; at the end kill the dummy and restart: `nohup bash ~/ai/src/radiance-mac-135/scripts/mac/serve-mac-daily.sh 8000 >> ~/ai/logs/radiance-mac.log 2>&1 < /dev/null &` (write a local script file and run it via `ssh 'bash -s' < file`; a foreground `&` is refused), wait ~50 s, `/v1/models` 200 + smoke `Reply with exactly: back online.`. Never touch :8010. Mistral `:8020` left as is.
- :8021 arm serve: copy `deploy/mac/mac-daily.yaml` to a temp yaml, `sed -i '' -E 's/^([[:space:]]*)port: [0-9]+/\1port: 8021/'`, and `sed -i '' 's|radiance-mac/build/radiance_home|radiance-mac-184/build/radiance_home|'`; launch `~/ai/src/radiance-mac-184/build/bin/radiance --config <tmp>` in the background (script file), poll `http://127.0.0.1:8021/v1/models` 200 (load takes a while), kill by PID. Same yaml: `max-num-seqs: 4`, `max-num-batched-tokens: 12288`, `prefill-span: 2`.
- Build: `MAC_SRC=ai/src/radiance-mac-184 scripts/mac/mac-build.sh` from the worktree root; after a revert/merge `rm -rf ~/ai/src/radiance-mac-184/build` (rsync mtime trap). Prove the plugin carries the new kernel: `strings ~/ai/src/radiance-mac-184/build/radiance_home/kernels/libr4d.so | grep -c <new symbol>` (and the exe if exe sources changed).
- Gate (from worktree root): `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac-184 --repo "$PWD"` (recipe file `workflow/recipes/radiance-mac-184.json` names this worktree, `name: radiance-mac-184`, `MAC_SRC=ai/src/radiance-mac-184`). The baseline tip already carries 183's PASS `cdf3600c1515ee97` on `315ca342` — no pre-gate before the first edit. If build-host fails only `text_test` / `quant_test` / `recipe_test` after a fresh ccache fill → `rm -f build-host/tests/CMakeFiles/rad_suite_text.dir/text_test.cpp.o build-host/tests/CMakeFiles/rad_suite_format.dir/recipe_test.cpp.o build-host/tests/CMakeFiles/rad_suite_format.dir/quant_test.cpp.o && CCACHE_DISABLE=1 cmake --build build-host -j8`, then re-gate (ccache `__FILE__` trap, never edit tests). Never put `-f` or `main` on a `git push` command line; push branch by name: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git -C <worktree> push -u fork night/184-mac-moe-rows`, verify `git ls-remote fork refs/heads/night/184-mac-moe-rows` == `git rev-parse HEAD`.
- kbench: `build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture <rkb> --all-rows`; fixtures already on Mac under `~/m93b/`: `rows_ggml.rkb`, `rec78.rkb`, `rec91c_attn_m3.rkb`, `rec91c_attn.rkb`, `rec74.rkb`, `rec93b_prefill.rkb`, `rec97_nax_i8.rkb`; repo `data/kbench_rows/` carries the newer ones: `rec113_dec256.rkb`, `rec116_slots.rkb`, `rec121_attn_dec.rkb`, `rec140_attn_dec.rkb`, `rec141_fuse.rkb` (plus `rec93b_prefill.rkb`/`rec97_nax_i8.rkb`).
- Bench artifacts on Mac `~/m184/`; copy key logs into `docs/reports/184-mac-moe-rows.md` as short tables.
- Commit early and push your branch before calling done; Result into this file + one MEMORY.md line; no merge.

## Result

(pending — fill at completion)
