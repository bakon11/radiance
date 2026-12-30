# 111 — recover the 12288-chunk decode loss via host-pool sizing (config-only)

**Status:** promoted · **Size:** S · **Branch:** `night/111-chunk-pool` · **Base:** `night/110-chunk-2140` (`1a9b1419`) · **Date:** 2026-12-29

## Why

110 on v2.14.0: chunk 12288 + `prefill-span: 2` = 22k −7.3 % / 130k −5.5 % exact, CED on the
checkpoint chunk — but decode 60.36 → 47.95 tok/s (−20.6 %): arena 3.20 → 5.80 GiB/card, VRAM expert
pool 25 034 → 21 533 MiB/rank, **1.31 GiB/rank weights pushed to the disk tier**. Hypothesis: the
disk spill is the decode cost; the pinned host pool (`host-pool-mib: 72000`) can take the overflow.

## Arms (`:8011`, v2.14.0 freeze binary `eebb369678e1eae9…`, 01:46–01:55, fixed 22k/130k prompts)

| arm | config | 22k cold | 130k cold | 48-tok decode median | exact |
|---|---|---:|---:|---:|---|
| A daily | 6144, pool 72 000 | 4 003.4 ms | 28 121.4 ms | **60.929** tok/s | `ff4bad565851cbeb…` |
| **B1** | 12288 + span 2, **pool 80 000** | **3 569.9 (−10.8 %)** | **26 312.7 (−6.4 %)** | **60.537 (−0.65 %)** | identical |
| B2 | 12288 + span 2, pool 86 000 | 3 564.9 (−11.0 %) | 26 319.5 (−6.4 %) | 60.79 (−0.23 %) | identical |

- Boot-log tiers: A VRAM weights 23.78 GiB / host pool 13.96 GiB / disk **0 B**; B1 VRAM weights 20.37 GiB /
  host pool 17.37 GiB (decode arm 19.65 GiB, flag shows as 86 888 MiB because the drafter's 6 288 MiB
  host experts are added) / disk **0 B**; B2 host pool 19.65 GiB / disk **0 B**. The 1.31 GiB/rank
  disk spill is gone → decode back.
- Smokes OK/391 on A/B1/B2; `:8011` health resident throughout; boot at max-model-len 409 600 fine
  (B1 free-available 29 GiB; B2 tighter).
- Chose **B1 (80 000)**: equal to B2 within noise (22k 5 ms, decode 0.4 %) with 6 GiB more free RAM.

## Promotion

`CURRENT` → `ds41-1214-v2140-ced-chunk12k-pool-20261229` (same binary sha256
`eebb369678e1eae9f6a6544c022b9ef5123e057aa19060e50850f66fbd881571` as parent; only `daily-host.yaml`
differs: max-num-batched-tokens 6144→12288, `prefill-span: 2`, host-pool-mib 72 000→80 000).
Restart 02:01:51 READY 25 s; `/health` ok resident; OK → `OK`, `17 * 23` → `391`; memory 96/125 GiB
used (28 free); old freeze `ds41-1214-v2140-ced-20261229` = rollback (also
`ds41-1214-v2130-indexer-block-20261228`).

## Slice incident

The delegated child died on a provider billing HTTP 402 (Balance too low, `deepseek-v4.1-flash-abliterated-fast`)
mid-restore at 01:55:47. The window had already completed all arms, smokes and exactness; the session
restored `:8010` (READY 25 s at 01:58:24), restarted `serve-watchdog.timer`, promoted and wrote this
report.

## Artifacts

`/home/don/llms/models/research/radiance/a-b-111/` (`run_all111.sh`, `window.log`, `arm-*.yaml`,
`B2-arena.txt`, `B2-free-after.txt`, `B2-health-decode-after.txt`).
