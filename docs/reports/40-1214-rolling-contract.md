# 40 — uncensored 1214 `rolling-contract` agentic miss

**Branch:** `night/40-1214-rolling-contract` (base `night/39-1214-broader-accuracy`)
**Status:** in progress

## Scope

Reproduce slice 39's only agentic miss — uncensored 1214 failing `rolling-contract`
(hidden `test_accepts_iterator`, `assert [5, 5, 6] == [5, 6]`) — on the spare
`:8011` window with the same `aagent.py` harness (rolling-contract only, max turns
12, thinking off) and same serve flags (freeze binary `417de3ea`, toolfix daily
home), 3 attempts with full transcript and final solution, plus one stock 1214
control. Decide noise vs real uncensored cost and name the smallest next experiment
if real. `CURRENT` is not changed; `ds41-1214-uncensored-toolfix-20261215` is
restored on `:8010` with the watchdog active at slice end.

## Plan

1. Capture pre-window state (`CURRENT`, daily root/pid, watchdog timer, container stats).
2. Stop `serve-watchdog.timer` and the daily; boot uncensored 1214 on `:8011`
   using the freeze binary/home and the slice-39 arm YAML.
3. Run `rolling-contract` 3 times through a traced wrapper around `aagent.episode`
   (identical request payloads) capturing full request/response messages and final
   `stats.py`; stop the arm.
4. Boot stock 1214 on `:8011` with the same binary/home/flags and run one control.
5. Stop the arm, restore the toolfix daily on `:8010`, start the watchdog, verify
   health/answers and that `CURRENT` is unchanged.
6. Record per-attempt pass/fail, transcripts/diffs, stock control, and a clear
   verdict in this report.

## Results

_pending_
