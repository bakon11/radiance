# 176 — fix the `adv_row` segfault (daily crashes during BB quick; the "rare adv_row crash")

**Status:** ready · **Size:** M/L · **Base:** `main` @ `64176cfb` (rc4 + 167..175b + 165b/c) · **Branch:** `night/176-adv-crash`

## Why (daily is crashing in real use)

The Mac daily (`:8000`) **segfaulted twice today during BetterBench quick runs** (13:05:10 and
12:33:44 CST at BB start; also 04:23:25 during the 168 test runs). Crash reports:
`/Library/Logs/DiagnosticReports/radiance-2026-12-28-{130510,123344,042325}.ips` — all three:

```
EXC_BAD_ACCESS / SIGSEGV  KERN_INVALID_ADDRESS at 0xfffffe95d0730f6c / 0xffffffdfb7f9b700
  rad::adv_row(rad::AdvanceArgs const&, int)          core/sched/advance_impl.h:130
  rad::step_advance(rad::AdvanceArgs const&, void*)   core/sched/advance.cpp
  rad::Engine::advance_all(int, int, bool, int)       core/runtime/engine*.cpp
  rad::Engine::issue_block_drafter(...)   (13:05)  /  issue_ahead(...)  (04:23)
  rad::Engine::step_loop()
```

This is the roadmap's open "adv_row rare crash (2 sightings, no repro)" (rc5-roadmap item 4) — now
3 sightings and it **reproduces**: BB quick (single-stream chat: 200-tok greedy reply completes,
the next chat request starts streaming → crash). Daily is back up at 13:07 on `64176cfb`
(restarted flag-free).

## What

1. Read the `.ips` (frames + `imageOffset`s, and symbolize to line numbers — build has symbols;
   `atos`/`nm` on `build/bin/radiance` or rebuild with the same flags), `core/sched/advance_impl.h`
   `adv_row` (:130) + `adv_groups` + `adv_slot`, `core/sched/advance.h` `AdvanceArgs` (slab +
   offsets — `adv_i32` is `a.slab + off`, so a bad `off` or a short slab gives a wild address),
   `advance.cpp`, `Engine::advance_all` / `issue_block_drafter` / `issue_ahead`, and the slot /
   StepSlot state (`a.st[slot]`, `S.cvec_*`, `S.path[]`).
2. **Reproduce on `:8020`**: two sequential chat requests like BB's (`max_tokens 200`,
   greedy) or literally `python3 -m betterbench.cli run --quick` against `:8020`. Confirm the
   crash and which request/state triggers it (slot reuse? a finished slot polled in drafter
   verify? `slot` out of range? `a.st[slot]` after free? stale `AdvanceArgs` offsets between
   steps, `n_seq` > staged slab?).
3. Root-cause + fix (bounds/guard + the real cause), host test if any (advance has host tests?
   `tests/*adv*`), and state honestly whether the fix is proven against the repro.

## Bar

- Repro crashes N/N before → 0/N after (≥10 repeated BB-quick-style 2-request sequences or a full
  `betterbench --quick` run on `:8020`), no new drift (md5 same as base on a doc probe × 3 fresh
  reps), 4-doc + image smoke, fixtures/floors equal base if MSL touched (host-only is expected).
- Also check `advance.hip` (kernel twin) for the same defect.
- Report `docs/reports/176-adv-crash.md` (the stack, the cause, the fix, the repro counts),
  Result in task, append ONE MEMORY line (never rewrite), gate PASS on final tip, push fork
  `night/176-adv-crash` (own call, askpass, no -f). **No merge.** Hard stop 100 min.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` UP (`64176cfb`) — stop
  before serving `:8020`, leave DOWN at the end (parent restores). Never touch `:8010`. One
  engine at a time. Build `scripts/mac/mac-build.sh` from the worktree. `:8020` from
  `deploy/mac/mac-daily.yaml` copy (sed port 8020, max-num-seqs 4, radiance-home to
  `build/radiance_home`). Artifacts `~/m176/`; crash reports in
  `/Library/Logs/DiagnosticReports/radiance-2026-12-28-*.ips` (copy them first — they get
  pruned); `~/ai/daily.log` has the server log around each crash.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild `CCACHE_DISABLE=1 cmake --build build-host -j8`.
- Harbor hook: never put `git push ... main` or `-f` on a command line; push branch by name.
  `fork` = GitHub; verify `ls-remote fork refs/heads/night/176-adv-crash` == `rev-parse HEAD`.
