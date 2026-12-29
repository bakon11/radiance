# 180 — daily 8 slots: `max-num-seqs: 4 → 8`

**Status:** merged (review merge; merged `b6a8250c`, gate `5ab770f4fd54ecbb`; probe bar MET: TTFT p50 0.84–0.89 / p99 6.7–6.9 s cold first wave, agg 72.7–72.9, per-req 13.7; daily live on 8 slots) · **Size:** XS · **Base:** `main` @ `88c40acd` (rc7 + roadmap) · **Branch:** `night/180-daily-8slots`

## Why

TTFT p99 tail is the last open goal item. At 4 slots BB L8: per-req 23.9, agg 66.4, TTFT p50 13.3 /
**p99 35.2 s** (queue wait). 168b + 179 probe: at 8 slots TTFT p50 0.86 / p99 1.2–3.3 s, agg
72.7–75.6, per-req ~13. With 179's `gg_mrow` the dense band is 45 ms/step now; single-stream is
unaffected by slots. Decision: enable 8 slots on the Mac daily (Bakon's standing "better
daily-candidate config = GO").

## What

- `deploy/mac/mac-daily.yaml`: `max-num-seqs: 4 → 8` (comment: 8 slots with 179 — TTFT p50 <1 s /
  p99 ~2 s; per-req ~13 under full burst vs ~24 at 4). No engine change.
- Re-measure on quiet `:8020` (current main build): 8-slot serve — 48-request L8 run ×2 (probe as
  168b/179 `probe_l8_ttft.py`): TTFT p50 ≤ 5 s, p99 ≤ 10 s, agg ≥ 58, per-req reported; no `cu`
  refusal; single-stream 3/3 md5 same (`6cb97536`/`55451685`/`b2e5c399`); 4-doc + image smoke.
  Record 4-slot reference from 179 (`per 12.92 → on 13.05–13.34`) and BB rc7-cand (L8 66.4/23.9/
  13.3/35.2 s) in the table — note the daily will be 8 slots, so the honest trade is in the report.

## Deliverable

- Report `docs/reports/180-daily-8slots.md` (one table), Result in task, ONE appended MEMORY line
  (never rewrite), gate PASS final tip, push fork `night/180-daily-8slots` (own call, askpass, no -f).
  **No merge.** Hard stop 45 min.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP (rc7, 4 slots) —
  stop it for the `:8020` serve, **leave it DOWN** (parent restores on the new config). Never touch
  `:8010`. One engine at a time. `:8020` from the new `deploy/mac/mac-daily.yaml` (sed port 8020);
  radiance-home `build/radiance_home`; `RADIANCE_BIN`/`serve-mac-daily.sh`. 179 artifacts `~/m179/`
  (probe scripts there). Artifacts `~/m180/`.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild `CCACHE_DISABLE=1`.
- Harbor hook: never put `git push ... main` or `-f` on a command line (also: no `-f` flag anywhere
  on the same command line); push branch by name. `fork` = GitHub; verify ls-remote == rev-parse HEAD.

## Result (bar MET)

`deploy/mac/mac-daily.yaml`: `max-num-seqs: 4 → 8` (config only; no engine/MSL/test change, no rebuild —
the measured serve was the existing Mac main build `build/bin/radiance` reading a port-8020 copy of the
new yaml). Quiet `:8020`, `probe_l8_ttft.py --levels 8 --requests 48` ×2: **48/48 and 48/48**, wall
195.5 / 201.5 s, agg **72.9 / 72.7** tok/s, TTFT p50 **0.844 / 0.888 s**, p99 **6.907 / 6.702 s**,
decode p50 **13.80 / 13.65** (p90 18.76 / 18.56). Bar: TTFT p50 ≤ 5 s MET, p99 ≤ 10 s MET, agg ≥ 58
MET, per-req reported, no `cu` refusal (0 `cu` lines in the serve + smoke logs), single-stream 3/3 md5
same (`6cb97536`/`55451685`/`b2e5c399`, decode 43.21 / 46.43 / 47.40 tok/s), 4-doc + image smoke (4 docs
coherent, image `Red`, caps image/logprobs true).

The p99 is the cold first wave: requests 9–48 TTFT p99 is 1.24 / 1.07 s (p50 0.82 s), the tail is the
first 8 requests of the boot (5.99–6.25 s prefill+queue; 179's boots paid 1.2–3.3 s for the same 8).
Under the bar but not 1.2 s every boot. Honest trade: 8 slots buys admission (4-slot reference: BB
`rc7-cand` L8 agg 66.4, per-req 23.9, TTFT p50 13.3 s / p99 35.2 s) — under a full burst each request
decodes at 13.7 instead of 23.9 tok/s (~43 % slower), aggregate +10 %; single stream unchanged.
Report `docs/reports/180-daily-8slots.md`, artifacts `~/m180/` (host copy `~/.hermes/cache/scratch/m180/`).
Mac: daily `:8000` stopped for the window and left **down**; `:8020` killed; `:8010` untouched.
Gate PASS `dd28f30b5c6618d8` on `fbcef60e` (build-host after the known ccache `__FILE__` trap
`text_test`/`quant_test`/`recipe_test` objects rebuilt `CCACHE_DISABLE=1`; build-mac, smoke-mac ok);
docs follow-up re-gated on the final tip. Fork `night/180-daily-8slots` pushed, verified ls-remote ==
rev-parse HEAD; **no merge**.
