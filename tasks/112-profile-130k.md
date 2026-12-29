# 112 — Fresh profile-ops on the promoted chunk-12k daily (130k prefill + decode)

**Status:** ready · **Size:** S · **Base:** `night/111-chunk-pool` (`eea76233`) · **Branch:** `night/112-profile-130k` · **Date:** 2026-12-29

## Why

The daily `:8010` is now `ds41-1214-v2140-ced-chunk12k-pool-20261229` (v2.14.0 binary
`eebb369678e1eae9…`, chunk 12288 + `prefill-span: 2` + `host-pool-mib: 80000`): 22k 3 569.9 ms
(−10.8 %), 130k 26 312.7 ms (−6.4 %), decode 60.54 tok/s (−0.65 %). The last op-share map (105) is
22k at chunk 6144; at 130k the attention/indexer share moves. Need a fresh per-op map at the new
geometry to name the next untouched ≥10 %-share kernel or gate/fusion target (Hyperloom default:
no blanket campaign without a fresh profile naming the target).

## What (one daily-down window at `:8011`, CURRENT freeze binary; profile-ops: true)

105's recipe — arm config = `daily-host.yaml` (of the CURRENT freeze `ds41-1214-v2140-ced-chunk12k-pool-20261229`,
`port: 8011`, `profile-ops: true` under `models.DeepSeek-V4.1-Flash`). **Profile-ops gotcha (105): end the
arm with ONE `kill -TERM <radiance pid>`** (not `systemctl --user stop`: the double SIGTERM skips
`~Engine` and the 4 rank tables). Tables land in the arm log.

| arm | config | probes |
|---|---|---|
| P1 130k exact | daily YAML port 8011 + profile-ops, `num-speculative-tokens: 0` | 110's fixed 130k prompt (130 013 tok, req `req_sha256` from `a-b-110/`) 1 rep, max_tokens 16 → dump |
| P2 decode | daily YAML port 8011 + profile-ops, spec ON (as daily) | 110's 48-token decode ×3 → dump |

Per arm: sum per-op ms over the 4 rank tables; normalise to the arm total; quote the top-10 ops with
share %, and classify: already campaign-covered (gemm_nt_ggml 87, moe_gemm_ggml 89/89b, sparse sink
79, mhc_pcn 90, ar_oneshot 91/93) vs untouched ≥10 %-share candidates; note any diffuse
collective/sync share (all_reduce family) that needs engine fusion rather than a kernel campaign.
Sanity: `text_sha256 ff4bad565851cbeb…` on P1; per-op call counts sane; wall in the same ballpark
as 110 (3.6 s / 26.3 s not essential).

## Deliverable

- `docs/reports/112-profile-130k.md` (both tables top-10, classification, named target recommendation
  for 113), Result in task, ONE appended `MEMORY.md` line (never rewrite), push fork `night/112-profile-130k`
  (own call, askpass, no -f). **No merge.** Hard stop 60 min.

## Harness

- This box (AMD 4×R9700). Daily `:8010` UP (Bakon live traffic on it — wrapper must stop the daily +
  watchdog, wait no radiance pid, run, restore via trap, verify `:8010` + watchdog). Mac `:8000` stays UP.
- Reuse `a-b-105/` (profile-ops harness, arm-prof.yaml, diff_ops.py, __pycache__), `a-b-110/`
  130k + decode probes & request hashes. Artifacts `a-b-112/`. No gate (no code).
- Harbor hook: never `git push ... main` or `-f` on the same command line; push branch by name;
  `fork` = GitHub; `ls-remote` == `rev-parse HEAD`.
