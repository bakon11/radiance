# 112 — Fresh profile-ops on the promoted chunk-12k daily (130k prefill + decode)

**Status:** complete — one daily-down `:8011` profile-ops window on the CURRENT chunk12k-pool freeze (`eebb3696…`): P1 130k (spec OFF, exact `ff4bad56…`/`0abe58c8…`, 26 759.6 ms) 4-rank total 106 451.6 ms → gemm_nt_ggml 21.83 % (87), index_score 19.77 % (99/100; the only ≥10 % op outside the five covered campaigns), moe_gemm_ggml 18.31 % (89/89b), all_reduce 12.92 % (91/93 kernel; collective → engine fusion), mhc_mix 5.31 %, attn_sparse_sink 4.94 % (79), mhc_post_collapse_rmsnorm 4.57 %; P2 decode (48 tok ×3, spec ON, profiled 43.165 tok/s median) 4-rank 12 291.6 ms → gemm_nt_ggml 22.10 %, moe_gemm_ggml 21.51 %, ar_mhc_pcn 11.14 % (90), all_reduce 8.56 %, attn_sparse_sink 7.22 %, moe_gemm_q 5.04 % — no untouched ≥10 % op on decode. **113: `index_score` at 130k prefill** (17.16 pp outside 99/100's block-8 skip), else all_reduce fusion. · **Size:** S · **Base:** `night/111-chunk-pool` (`eea76233`) · **Branch:** `night/112-profile-130k` · **Date:** 2026-12-29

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

## Result

Fresh profile-ops on the CURRENT `ds41-1214-v2140-ced-chunk12k-pool-20261229` freeze binary (`eebb369678e1eae9…`,
one `:8011` daily-down window, `a-b-112`, 02:56–03:05, `profile-ops: true`, both arms `kill -TERM` graceful
dump → 4 rank tables; daily restored 03:05:33 READY 25 s, `:8010` health ok resident, watchdog timer
active/enabled). **P1 130k (spec OFF**, `num-speculative-tokens: 0`, `draft-expert-placement: host`
dropped — daily YAML + spec-OFF fails boot `E --draft-expert-placement host: this model declares
no draft head`), 110's fixed 130k prompt (`130013` tok, 1 rep, max_tokens 16, `cached: 0`): profiled
wall **26 759.6 ms**, bit-exact `req_sha256 0abe58c8…` / `text_sha256 ff4bad565851cbeb…`; 4-rank
table total **106 451.6 ms** (26 612.9 ms/rank). Top-10 shares: `gemm_nt_ggml` **21.83 %** (covered
87; two M=1 engram_kv q6_K rows are 4.40 % of total), `index_score` **19.77 %** (not in the five
campaign ports; 99/100 block-8 skip = 2.60 pp, no-block ratio-1 6.83 % @3.47 ms/call + ratio-2
10.33 % @1.75 ms/call = 17.16 pp), `moe_gemm_ggml` **18.31 %** (89/89b), `all_reduce` **12.92 %**
(ar_oneshot 91/93 kernel; collective prefix 13.23 % → engine fusion), `mhc_mix` 5.31 %,
`attn_sparse_sink` 4.94 % (79), `mhc_post_collapse_rmsnorm` 4.57 %, `index_topk` 2.56 %,
`swiglu_clamped` 1.84 %, `gemm_nt_f32` 1.51 % (top-10 = 93.56 %). **P2 decode (spec ON**, 48 tok
×3, `decode.py`): profiled 37.34/43.165/44.535 tok/s median **43.165** (sync overhead, not comparable
with unprofiled 60.54), 4-rank total **12 291.6 ms** (3 072.9 ms/rank) over 75 passes = 3 prefill
+ 72 spec-decode steps (2.0 accepted tok/step; `moe_gemm_ggml` 6 000 calls/rank); top-10:
`gemm_nt_ggml` 22.10 %, `moe_gemm_ggml` 21.51 %, `ar_mhc_post_collapse_rmsnorm` 11.14 % (90),
`all_reduce` 8.56 %, `attn_sparse_sink` 7.22 % (79), `moe_gemm_q` 5.04 % (drafter MXFP4 MoE), `gemm_nt`
3.21 %, `embed_lookup_planes` 2.95 %, `mhc_mix` 2.71 %, `gemm_nt_f32` 2.32 % — **no untouched ≥10 %
op on decode**; collective prefix 19.76 % (all_reduce 8.56 % + ar_mhc_pcn 11.14 % + all_gather 0.06 %).
**113 recommendation:** `index_score` at 130k prefill (the only ≥10 % op outside the five covered
campaign ports; 17.16 pp on no-block paths) or engine fusion of `all_reduce`; if 99/100 counts as
coverage, no untouched ≥10 % remains → mhc family 10.36 % prefill / drafter `moe_gemm_q` 5.04 %
decode. All arms exact and healthy; no gate (no code), no merge. Report:
`docs/reports/112-profile-130k.md`; artifacts `a-b-112/` (`ops-p1/p2`, `summarize_ops.py`).
