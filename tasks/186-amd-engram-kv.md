# 186 — AMD prefill: engram_kv q6_K dense rows call cost (`gemm_nt_ggml`)

**Status:** done
**Size:** M
**Base:** `night/136-prefix-kv-layer3` @ `dd0fab47` (live daily source)
**Branch:** `night/186-amd-engram-kv`
**Date:** 2027-01-01

## Objective

A fresh 130k spec-OFF profile on the live `main136` freeze (`a-b-136prof`, 00:34 window) puts `gemm_nt_ggml` at 34.6 % of the prompt wall (10.38 s/rank); the two `engram_kv.weight` rows (N=25 600 K=6 144 q6_K, blk.1 / blk.14) are 5.71 s/rank = 18.9 % of the 30.24 s wall at **237.8 ms/call × 12 calls/rank**. On the 112 freeze (pre-115) the same rows were **49.6 ms/call** (594.7 / 581.2 ms per shape/rank → 4.4 % of its wall): today **4.8× slower per call**. Root-cause and fix: find what changed between 112 and main136 in the path (dispatch row/tile selection, host-tier placement, disk-tier read, prefetch) and restore the call cost without changing arithmetic. Bench-first: same-freeze micro bench; compare the main136 binary with the old 112 freeze if available; an unprofiled 130k spec-OFF arm separates profiling overhead from real cost. Land the minimal generic fix (kernel or dispatch/host path) with env rollback, bit-exact. If the 4.8× is only a measurement artifact (profile-ops per-op sync), prove it with unprofiled numbers and take the honest NO-CHANGE report-only path (no kernel change).

Do not touch anything else in the model path; keep generic any-world / TP4 rules; no regression on the rest of `gemm_nt_ggml`.

## How

1. Read the fresh profile logs `/home/don/llms/models/research/radiance/a-b-136prof/arm-p136-1.log` (+ `window.log`), 112's `a-b-112/ops-p1.txt`, and the 136 daily freeze `ds41-1214-v2140-main136-20261231`.
2. Quantify: a `tools/bench186.*` same-freeze bench for N=25600 K=6144 q6_K at the profile M; compare the main136 build vs the old 112 freeze if present; engine A/B on `:8011` (daily `:8010` down window, lease) with the same main136 binary, `profile-ops: false`, same 130k prompt (`probe130k.py`), to check whether the unprofiled wall is ~25–27 s (profile artifact) or ~30 s (real regression).
3. Root-cause in the dense path: inspect the 112→136 commits that touch `gemm_nt_ggml` / dense GEMM dispatch / host tier, and the runtime placement (`weights-disk-tier`, expert tier); make sure it is not disk/PCIe-bound; design the fix.
4. Implement in the worktree with an env rollback; bit-exact on the bench; build with the 1214 recipe; gate PASS; push fork; report results; **no merge**.

## Acceptance

- Root cause named with instrumentation numbers (kernel-only ms vs call ms; old 112 vs main136; same M); if a code fix lands: engram_kv call cost ≤ 50 ms or ≥2× faster than main136 on the bench; 130k prompt A/B (same binary env off/on, 130 013-token fresh prompt, spec OFF, `:8011`) ≤ base −3.0 %; `text_sha256` equal (bit-exact) if arithmetic unchanged; all other gemm shapes not slower; gate PASS (build 1214-hip + host tests); docs report; one `MEMORY.md` line; push `fork night/186-amd-engram-kv`; no merge.
- NO-CHANGE path: if the 4.8× is a profiling artifact (unprofiled 130k matches expected and the bench current ≈ old), report-only: no code change; Status says NO-CHANGE with the numbers.

## Stretch

- ≥5× per-call cut (back to 112's 49.5 ms or ≤10 ms) ⇒ ≥8 % 130k prompt.

## Files

- `arch/deepseek41/deepseek41.cpp` (if host placement)
- `libr4d/...` dense gemm kernel/dispatch files (as needed)
- `tools/bench186.cpp`
- `tests/arch_fakes.h` (rad_dev_props fake for NO_CORE arch tests)
- `tests/config_test.cpp` (pre-existing red inventory for 136 prefix-cache flags)
- `docs/reports/186-amd-engram-kv.md`
- `tasks/186-amd-engram-kv.md`
- `MEMORY.md`

## Harness

- Worktree `/home/don/llms/models/research/radiance-r25m/.worktrees/night/186-amd-engram-kv`; build: recipe `radiance-1214-hip-p186` (cmake host + gfx1201, no card opened).
- AMD daily `:8010` = `ds41-1214-v2140-main136-20261231`. A daily-down `:8011` window is allowed: stop `serve-watchdog.timer`, kill the daily listener with ONE `kill -TERM <pid>` (never `systemctl --user stop` — the second SIGTERM loses the ~Engine tables), wait MemAvailable ≥ 70 GiB, drop caches (`echo 3 | sudo -n tee /proc/sys/vm/drop_caches`), arm boots on `:8011` via the harness in `/home/don/llms/research/radiance/deepseek-audit-20261215/a5-exp/` (`window-down.sh`, `boot-arm.sh`, `stop-arm.sh`, `restore-daily.sh`; `arm-payload.sh` now sets `RADIANCE_DEC_FUSE=0` by default — it was the missing env that killed the first 136 arm; do not pass a CED arg); restore `restore-daily.sh`, verify health `{"status":"ok",...}` + answer `OK`/`391`, timer active.
- One-daily-down lease: a Mac slice 185 is active. Any time the AMD daily is down, acquire `mkdir /home/don/.hermes/cache/scratch/daily_window.lease` first; if it exists, retry every 20 s; `rmdir` when the daily is restored. Never both dailies down.
- Fresh profile artifacts: `/home/don/llms/models/research/radiance/a-b-136prof/` (window log, P1/P2 logs, arm yamls; `probe130k.py`, `decode.py`). 112's profile artifacts `.../a-b-112/`.
- Frozen current binary `ds41-daily/ds41-1214-v2140-main136-20261231/radiance`; old freezes are also in `ds41-daily/` (check `PROVENANCE.json`).
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-1214-hip-p186 --repo "$PWD"` (recipe `radiance-1214-hip-p186`, name `radiance-1214-hip`). Baseline `dd0fab47` carries 136's gate `44f886f480464b35` — no pre-gate before the first edit. Never put `-f` or `main` on a `git push` command line; push branch by name `night/186-amd-engram-kv` via `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git -C "$PWD" push -u fork night/186-amd-engram-kv`, verify `git ls-remote fork refs/heads/night/186-amd-engram-kv` == `git rev-parse HEAD`.
- Commit early and push your branch before calling done; Result into this file + one `MEMORY.md` line; no merge.

## Result

**Result (2027-01-01): DONE — fix landed, not merged.**

- Root cause: slice 171's PLE in-place default (`ple_overlap_on()` true for every device)
  made the Engram `gemm_nt_ggml N=25600 K=6144 q6_K` read x from the mapped host arena on
  discrete AMD. bench186 at M=12288: x device 56.5 ms/call (min 53.6) vs x mapped host
  273.5 ms/call (min 271.6) = 4.84×, on both main136 (`81a2d6…` libr4d) and old112
  (`…`) libs, bits equal (hash `6354865b9e4fdd6f`); GG_LOG pointer: 136 x host arena far from
  y, 112 x next to device y. Profile-ops is NOT the cause: profiled−unprofiled wall is
  +330 ms (+1.10 %) on main136 and +58 ms (+0.22 %) on 112; unprofiled main136 29,905.6 ms
  vs old112 26,701.1 ms (still a real ~3.2 s regression).
- Profile rows: main136 engram_kv 2,853.491 / 2,853.569 ms per shape (12 calls, 237.8 ms/call,
  18.9 % wall) vs old112 581.235 / 594.669 ms (48.4 / 49.6 ms/call, 4.4 % wall).
- Fix: `arch/deepseek41/deepseek41.cpp` `ple_overlap_on()` defaults to
  `p.unified || p.is_host_backend` from `rad_dev_props(0,&p)`; discrete card → cast path
  (`engram_rows_dev`), unified/host unchanged. Rollback `RADIANCE_PLE_OVERLAP=1` forces the
  old in-place path; `=0` disables overlap. No libr4d / kernel change; bit-exact.
- Engine A/B `:8011`, 130,013 tok spec OFF, `probe130k.py` (same fixed binary): env=1
  (in-place) **29,904.9 ms** = base main136 29,905.6 ms; env unset (fix) **25,481.5 ms**
  (repeat 25,487.9) → **−14.79 %** vs base (bar −3 %); old112 26,701.1 ms. All arms
  `text_sha256 ff4bad565851cbeb9a22394e664180984d53a9d59f0e23b7e62fb015d55907e6`
  (bit-exact), `req_sha256 0abe58c8…`, tokens 130013, completion 16, cached 0.
- Fixed profile-ops (`fprof`, 25,817.5 ms): engram rows 589.029 / 601.869 ms
  (49.1 / 50.2 ms/call, 4.79× less than base 5,707.1 ms); `gemm_nt_ggml` 10,645.7 → 6,138.3 ms
  (−42.3 %); other 15 gemm shapes 4,938.7 → 4,947.4 ms (+0.18 % noise, worst +0.80 %, calls
  same); `engram_kv_rows` decode not slower.
- Tests: `ctest --test-dir build -R '^(ref_test|arch_test|deepseek41_test|config_test)$'`
  4/4 PASS; fake `rad_dev_props` in `tests/arch_fakes.h`; `config_test` legal values for 136
  `--prefix-cache-dir/--prefix-cache-disk-mib/--prefix-cache-peers` (pre-existing red on
  `dd0fab47`). Gate `radiance-1214-hip-p186`: **PASS digest `53a7a2280fb55952`** on code commit
  `1e2e20da` (incremental configure 545 ms / build 490 ms; evidence
  `…/2027-01-01T08-24-00-779Z-radiance-1214-hip-53a7a2280fb55952.json`); final docs-tip
  re-gate **PASS `65f12e68bf95b5c5` on `9be022ff`** (evidence
  `…/2027-01-01T08-42-41-947Z-radiance-1214-hip-65f12e68bf95b5c5.json`).
- Report `docs/reports/186-amd-engram-kv.md`; branch pushed to fork `night/186-amd-engram-kv`
  (ls-remote == HEAD); AMD daily `:8010` restored after every window (health ok
  DeepSeek-V4.1-Flash resident, answers OK/391 PASS, `serve-watchdog.timer` active); no merge.
