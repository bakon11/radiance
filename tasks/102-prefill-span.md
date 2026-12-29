# 102 — prefill chunk 12288/24576 via config (Metal 177/178 transfer to the AMD daily)

**Status:** done — config-only prefill chunk A/B: B (12288 + span 2) = 130k 30 649 → 26 862 ms (−12.4 %), 22k −7.9 %, exact, but decode 57.7 → 46.0 (−20.3 %): promoted to freeze `ds41-1214-v2130-prefill-chunk-20261228`, then **reverted to `ds41-1214-v2130-indexer-block-20261228` by the session (decode loss > prefill gain; no gauntlet run)** — the prefill-chunk freeze stays on disk as a candidate · **Size:** S · **Base:** `night/100-indexer-block-skip` (`7cf46f12`) · **Branch:** `night/102-prefill-span`

## Why

Metal 177 map: prefill cost is a per-chunk fixed cost (~0.6–0.8 s) plus a superlinear `index_score`
term. Metal 178 (config only): `max-num-batched-tokens: 6144 → 12288` + `prefill-span: 2` with
`checkpoint-interval: 6144` kept → 32k 2 799 → 3 654 tok/s, 64k 2 827 → 3 525 (+15–20 %).

AMD daily `ds41-1214-v2130-indexer-block-20261228` (`daily-host.yaml`): `max-num-batched-tokens: 6144`,
`checkpoint-interval: 12288`, `prefill-staging: off`, `max-num-seqs: 4`. 101 window: 22k cold prompt
3 820.8 ms; 130k cold prompt 30 611.6 ms (130 013 prompt tokens); post-100 130k aggregate: `index_score`
24.4 s (20 %), `gemm_nt_ggml` 25.5 s (21 %). `prefill_shared_tok()` (core/sched/geometry.cpp:37) — a
prefill alone in its step takes the whole `max_tok` budget, and `prefill-span` lets it carry the
checkpoint interval boundary. The AMD daily still runs chunk 6144 with an interval of 12288 — two
chunks per interval.

## What (config-only window, no engine change)

Conductor GPU window on this box (`:8011`, daily `:8010` down inside the wrapper), CURRENT freeze
binary, three configs (same `daily-host.yaml` otherwise, only the keys below changed):

| arm | max-num-batched-tokens | prefill-span | checkpoint-interval |
|---|---:|---:|---:|
| A base | 6144 | (off) | 12288 |
| B | 12288 | 2 | 12288 |
| C (only if B OOMs or is flat) | 24576 | 2 | 12288 |

- Measure per arm: 22k and 130k cold prompt ms (paired, same fixed spec-OFF prompts as 101:
  22k text_sha256 `ff4bad565851cbeb…`, 19 213 prompt tokens; 130k `ff4bad565851cbeb…`,
  130 013 tokens), 48-token decode, arena/VRAM lines (OOM check), `:8011` health.
- Exactness: spec-OFF text_sha256 identical to the 101 window on both prompts; request hashes identical.
- **Promotion rule (standing: better daily-candidate config = GO):** if the best arm is exact, smokes
  clean and gives **≥ 5 % e2e on the 130k cold prompt** (≥ ~1.5 s) with 22k no regression → promote:
  copy the CURRENT freeze dir to a new freeze name (`ds41-1214-v2130-prefill-chunk-20261228`), edit
  its `daily-host.yaml`, note it in PROVENANCE, point `CURRENT`, restart the daily via
  `serve-ds41.sh`, verify `:8010` healthy/resident, keep the old freeze as rollback. If < 5 % →
  leave the daily untouched and say so (report only).

## Deliverable

- `docs/reports/102-prefill-span.md` (per-arm table: prompt ms, decode, exactness hash, arena; verdict
  + promotion or not), Result in task, one appended `MEMORY.md` line (never rewrite), gate PASS on
  the final tip (`radiance-1214-hip` recipe), push `fork night/102-prefill-span` (askpass, no -f).
  **No merge.** Hard stop 60 min.

## Harness

- This box (AMD 4×R9700). Daily `:8010` is UP — stop `serve-watchdog.timer` + `serve-watchdog.service`,
  take the daily down, wait until no `radiance` process is left, run the arms on `:8011`, then restore
  the daily, restart the timer, verify `:8010` + watchdog. The Mac daily `:8000` stays up (never both
  boxes' dailies down at once). 101's window scripts: `/home/don/llms/models/research/radiance/a-b-101/`
  (`run_all101.sh`, `arm.yaml`, `cold.py`, `exact_probe.py`) and the shared helpers in
  `/home/don/llms/research/radiance/deepseek-audit-20261215/a5-exp/` (`window-down.sh`,
  `restore-daily.sh`, `boot-arm.sh`, `stop-arm.sh`). Artifacts: `/home/don/llms/models/research/radiance/a-b-102/`.
  No candidate build is needed (config only, same binary as CURRENT).
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-1214-hip --repo "$PWD"`
  (recipe `radiance-1214-hip`); never run GPU probes/builds beside live `:8010` — the gate's build is
  CPU-only, run it before the window or after the restore.
- Harbor hook: never put `git push ... main` or `-f` (any `-f` flag) on the same command line; push
  branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/102-prefill-span` == `rev-parse HEAD`.

## Result

Config-only prefill chunk A/B on `:8011` with the CURRENT freeze binary (a-b-102; fixed spec-OFF
prompts 19 213 / 130 013 tok, `cached_tokens: 0`, 16 completion tokens): **A** (max_tok 6144) 22k
4099.1 ms / 130k 30649.0 ms / 48-token decode 57.727 tok/s; **B** (max_tok 12288 + `prefill-span: 2`,
interval 12288 kept) 22k **3775.6 ms (−7.89 %)**, 130k **26861.5 ms (−12.36 %, −3787.5 ms)**,
decode 46.012 tok/s (−20.29 %); **C** (max_tok 24576 + span 2) 22k 7739.4 ms / 130k 45419.6 ms /
decode 34.843 tok/s (arena 11.0 GiB/card, 8.1 GiB/rank weights-from-disk) — rejected. B's spec-OFF
`text_sha256` `ff4bad565851cbeb9a22394e664180984d53a9d59f0e23b7e62fb015d55907e6` and `req_sha256`
`df50bee406…`/`0abe58c8d9…` are identical to A/C and the 99/100/101 windows; B boots clean
(arena 5.80 GiB/card vs A 4.18, weights pool 21533 vs 25034 MiB/rank, 690 MiB–1.31 GiB
weights-from-disk/rank; `:8011` health ok resident, no OOM; engine logs `--prefill-span 2 does
nothing` at max_tok == interval, so the win is the chunk doubling). B meets the promotion rule
and is promoted: freeze `ds41-1214-v2130-prefill-chunk-20261228` (`cp -a` of the 100 freeze, same
binary sha256 `b06288a274bdc2d3…`; only `daily-host.yaml` max-num-batched-tokens 12288 +
prefill-span 2; PROVENANCE/MANIFEST updated), `CURRENT` repointed, daily restarted via
`serve-ds41.sh` — READY 25 s, `:8010` health ok resident, answers OK/391 PASS, pid exe new freeze,
`oom_score_adj -900`, `serve-watchdog.timer` active/enabled; rollback
`ds41-1214-v2130-indexer-block-20261228`. Report `docs/reports/102-prefill-span.md`; gate
`radiance-1214-hip` PASS on final tip `e044b656d1c6143c`; branch pushed to fork (no merge).
