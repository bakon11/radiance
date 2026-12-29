# 111 — recover the 12288-chunk decode loss via host-pool sizing (config-only)

**Status:** done — B1 (12288 + span 2 + host-pool-mib 80000) = 22k 3 569.9 ms (−10.8 %), 130k 26 312.7 ms (−6.4 %), decode 60.537 (−0.65 %), exact, disk spill gone; PROMOTED to `ds41-1214-v2140-ced-chunk12k-pool-20261229` (rollback v2140-ced; report `docs/reports/111-chunk-pool.md`) · **Size:** S · **Base:** `night/110-chunk-2140` (`1a9b1419`) · **Branch:** `night/111-chunk-pool`

## Why

110 (on v2.14.0) re-tested chunk 12288 + `prefill-span: 2`: 22k **−7.28 %** (3 740.6 ms), 130k **−5.51 %**
(26 732.6 ms) exact, CED runs on the checkpoint chunk — but decode **60.355 → 47.952 tok/s (−20.55 %)**
(the same squeeze as 102: arena 3.20→5.80 GiB/card, VRAM weights pool 25 034→21 533 MiB/rank,
**1.31 GiB/rank weights on disk**). Not promoted on the decode bar; daily stays 6144.

The decode cost is probably the spill to the disk tier: with chunk 12288 the VRAM pool shrinks by
~3.5 GiB/rank and the overflow lands on disk (`weights-disk-tier: true`) instead of in the host pool
(`host-pool-mib: 72000`, 70 GiB; box has 125 GiB total, ~37 GiB free with the daily up). Try to buy
the decode back by sizing the host pool up.

## What (config-only window, `:8011`, daily `:8010` down inside the wrapper, CURRENT freeze binary)

| arm | config | note |
|---|---|---|
| A base | as `daily-host.yaml` (6144, pool 72000) | 1 rep sanity vs 110's numbers |
| B1 | chunk 12288 + span 2 + **`host-pool-mib: 80000`** | |
| B2 | chunk 12288 + span 2 + **`host-pool-mib: 86000`** | only if B1 boots clean and RAM allows (watch `free -g`: leave ≥8 GiB free) |

Measure per arm: 48-token decode ×3 (main bar), 22k / 130k spec-OFF cold prompt ms (1 rep),
arena / weights-pool / host-pool / disk-tier lines from the boot log (does the disk tier drop to
0 B/rank?), `:8011` health, exactness hashes `ff4bad565851cbeb…`, OK/391 smoke. Boot must not OOM
(`409600` max-model-len); if B1 fails to boot, say why and stop.

**Promotion rule:** promote the 12288 + pool arm only if 130k still improves ≥5 % AND decode
regression ≤5 % vs A (≥ 57.3 tok/s) → copy freeze to `ds41-1214-v2140-ced-chunk12k-pool-20261229`,
edit `daily-host.yaml`, PROVENANCE note, `CURRENT`, restart via `serve-ds41.sh`, verify `:8010` +
watchdog; old freeze = rollback. Else leave daily as is and report. Say clearly whether promoted.

## Deliverable

- `docs/reports/111-chunk-pool.md` (A/B1/B2 table, boot-log pool lines, verdict/promotion), Result in
  task, one appended `MEMORY.md` line (never rewrite), push fork `night/111-chunk-pool` (own call,
  askpass, no -f). **No merge.** Hard stop 45 min.

## Harness

- This box (AMD 4×R9700). Daily `:8010` UP on `ds41-1214-v2140-ced-20261229`; Mac `:8000` stays UP.
- Reuse `a-b-110/` (config-only harness, `run_all110.sh`, arm yamls), `a-b-102/` scripts
  (`cold.py`, `decode.py`, `exact_probe.py`), shared helpers `a5-exp/`. Artifacts `a-b-111/`.
- Harbor hook: never `git push ... main` or `-f` on the same command line; push by branch name;
  `fork` = GitHub; `ls-remote` == `rev-parse HEAD`. No gate (no code).
