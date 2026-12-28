# 159 — L8 TTFT p99 tail: attribute it (queue wait vs prefill) and fix the starvation

**Status:** ready · **Size:** M · **Base:** `mac/metal` @ `eba007ce` (after 158 merge + 156 revert) · **Branch:** `night/159-ttft-tail-fairness`

## What

RC2/RC3 concurrency item: **TTFT p99 tail at 8 concurrent streams**. BetterBench `--quick` on the
158 build (`~/betterbench/runs/20261227-173420-ds41-1214-macmetal-158/results.json`):

- L8 (48 requests): ttft **median 2.73 s but p99 125.9 s, max 125.9 s** — of the 48, most are
  ~0.5–1 s, a few sit at 5–15 s, and 5+ requests wait **50–126 s**; rc2 release tarball had the
  same shape (median 3.5 s, p99/max 143.4 s). L4 p99 1.02 s (fine); L2 p99 0.72 s (fine).
- L1/L2/L4 p99s are sub-second → the tail is not prefill cost or queueing in the ordinary sense;
  it is **starvation of a few of the 48 requests at level 8** (most complete instantly).
- 158 just made L8 aggregate 59.3 tok/s / per-req 19.9 (was 46.9 / 15.3) so the contention that
  exposes the starvation is bigger, not smaller.

**Goal: find where the 100 s waits come from and fix the root cause in the scheduler / admission /
server loop so L8 TTFT p99 lands under ~5 s (bar: ≥10× cut, max < 10 s on the same 48-request
probe) without regressing L1/L2/L4 TTFT, aggregate, or per-req decode, and without hurting
single-stream decode.**

## Leads

- The engine has a **diagnose** path that already records per request `start_ns`, `admitted_ns`
  (the scheduler first gave it a step), `first_ns` → `queue_ms`, `ttft_ms` (`core/diag/diagnose.h`
  ~96, `core/diag/diagnose.cpp` ~239–245, `core/engine_diagnose.cpp` ~600+). Use that report
  (`--diagnose`/engine flag — read the code) on the L8 probe to split: **queue wait (start→admitted)
  vs prefill (admitted→first token)** per request. Do this FIRST; the fix follows the split.
- Scheduler/batch: `core/sched/{batch,advance,draft,derive}.{cpp,h}`, engine admission in
  `core/engine*.cpp`, server loop `core/server/`; `max-num-seqs` in `core/fleet/config.*` and the
  daily's `deploy/mac/mac-daily.yaml` (max-num-seqs: 8). Suspects to check against evidence:
  FCFS slot recycling that lets a later short request jump ahead of a queued long one, a request
  held waiting on a free slot while other slots churn repeatedly (no admission cap / no fairness
  order), a prefill blocking decode for its full length, or the HTTP side serialising a request.
- Reproduce with a 48-request / concurrency-8 probe (like BB: threads issuing requests, next
  starts when one finishes; mixed ~1.5–2 k prompts, 128–256 max_tokens; record per-request
  ttft + timestamps). The bb run dir above holds the exact shape of the traffic.

## Acceptance

- An attribution table from the diag report on the L8 probe: per request → queue_ms, prefill_ms
  (admitted→first), ttft; plus which requests are the 100 s ones and what they were doing.
- A code fix in the scheduler/admission (harbor slice; keep it general — no Mac/daily-specific
  hack; `RADIANCE_*` env rollback if the change is a policy switch) that cuts **L8 TTFT p99 ≥10×
  (max < 10 s)** on a paired quiet `:8020` A/B, same build, same 48-request probe; **L1/L2/L4
  TTFT, L4/L8 aggregate and per-req decode, and N=1 single-stream decode within ±2 %**; coherent
  outputs; no crash/retry.
- If the evidence says the 100 s waits are **client-side/BB artefact or inherent queue depth**
  (e.g. the server is fine and the queue is the right behaviour), that is a valid result: deliver
  the attribution, state why no code change is justified, mark NO-CHANGE (then no bar to meet).
  Do not invent a change to make a number move.
- Report `docs/reports/159-ttft-tail-fairness.md`, Result in this file, one `MEMORY.md` line,
  gate PASS on the final tip, push `fork night/159-ttft-tail-fairness` (own terminal call,
  askpass, no -f token). **No merge.** Stretch: BB `--quick` rerun numbers (not required).
- If a kernel-level change is not needed, keep kbench untouched (say so); if a kernel changes,
  a rec159 fixture like prior slices.

## Files (bounded)

- `core/sched/*`, `core/server/*`, `core/engine*.cpp` as the fix requires; `docs/reports/159-*`;
  `tasks/159-*`; `MEMORY.md`; optional probe script under `tools/`.

## Harness (same as 155–158)

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. **Daily `:8000` is UP when you start —
  stop it (`lsof -tiTCP:8000 -sTCP:LISTEN | xargs kill`) before ANY `:8020` serve/build; keep it
  down the whole window; leave it down at the end (parent restarts).** Never touch `:8010`. One
  engine at a time; `ps -axo pid,etime,%cpu,command | grep -E 'bench|bin/radiance'` before arms.
- Build: `scripts/mac/mac-build.sh` from the worktree (rsyncs --delete to `~/ai/src/radiance-mac`,
  ~2 min incremental). `:8020` serve from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020 and
  the `radiance-home:` path), started from a script file with nohup (the terminal tool rejects
  `&` in a foreground command); poll `/v1/models`; kill by PID between arms. Artifacts `~/m159/`.
- Base tip `eba007ce` carries gate PASS on `2a5a1dab` (`d95df100991bd006`); gate your final tip:
  `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun
  /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD"`.
  ccache `__FILE__` trap: if ONLY text_test/quant_test/recipe_test fail, rebuild those three `.o`
  with `CCACHE_DISABLE=1 cmake --build build-host -j8` and re-gate (never edit tests). The gate
  creates `build-host` in a fresh worktree.
- `fork` = GitHub (main); askpass handles github.com. Commit early; push with
  `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0`, verify ls-remote ==
  rev-parse HEAD. `:8010` (AMD) untouched.
