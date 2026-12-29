# 108 — CED on checkpoint-ending chunks: drop the `!batch->n_checkpoints` gate term

**Status:** complete — CED split restored on the 12 288 checkpoint chunk (snapshot is taken after the whole step); C 22k **4 035.7 ms** (A 4 126.9), 130k **28 304.0 ms** (A 30 752.8), hashes exact `ff4bad565851cbeb…`, decode median **60.94 tok/s**; 12 288 checkpoint byte-identical to A (`5cdd9230e34034bf`), resume matches cold full prefill. Gate `222c5db471f69660` PASS, requested ctest 24/24; candidate for promote (109); no merge. **Size:** M · **Base:** `night/107-gg-wm-args` (`1e07f7d9`) · **Branch:** `night/108-ced-checkpoint-gate`

**Result:** `docs/reports/108-ced-checkpoint-gate.md`. `ced_split_gate` drops `!batch->n_checkpoints` (arch/deepseek41/deepseek41.cpp:3357; `!control_vector` kept) + host test `pass_key == 0` with `n_checkpoints=1`. Reading: deepseek41 never sets `ckpt_snap_ok`/`ckpt_cut`, so checkpoints are always at a chunk's end; `save_checkpoints()` copies the live slots on the ctx stream after both CED passes (not mid-split). Gate `222c5db471f69660` PASS (configure 2 928 ms, build 808 297 ms, tip `8c43b4fc`), requested ctest 24/24 (29.24 s), `ckpt_store_test`+`kv_prefix_state_test` 2/2 (`checkpoint_test` pre-existing SEGFAULT in `Checkpoint::add_lora`, reproduced on 106/107 builds). Window `:8011` A = CURRENT freeze (`b06288aa…`) vs C = 108 (`eebb3696…`): 22k spec-OFF 4 126.9→**4 035.7** ms, 130k 30 752.8→**28 304.0** ms, decode median 57.72→**60.94** tok/s, all text `ff4bad565851cbeb…` / req hashes identical. Checkpoint: 22k twice → second `cached: 19200` + same hash; P2 (20 023 tok, prefix crosses 12 288) resumed `cached: 12288` 1 865.1 ms matches cold full prefill C (4 219.0)/A (4 305.2); `ckpt-hash` pos=12288 identical across arms `5cdd9230e34034bf` (4 ranks, 5 922 840 B, inside=0), likewise 19 200 `aafcd8e9…` and 20 016 `4bcd0e76…`; metric counter 3 both. Candidate for promote (109 gauntlet). Daily `:8010` restored, watchdog active. No merge. Final-tip gate re-run on `413376a3` (source unchanged from gated `8c43b4fc`): PASS digest `5d012332d1a1152d` (configure 714 ms, build 544 ms).

## Why (107's finding)

107 (`docs/reports/107-gg-wm-args.md`) proved the 2.14 prefill loss is **not** the kernel, the launch
args or the layout: every shared `gg_wm` key is identical (MT/MOE/ODD/N/K/x_ld/w_ld/grid/lds) and
call counts match. The **first differing parameter is `M`**: 2.14's `ced_split_gate`
(`arch/deepseek41/deepseek41.cpp:3357`) has `&& !batch->n_checkpoints`, so the CED split is skipped
whenever a batch carries a checkpoint — and on the daily config (`checkpoint-interval: 12288`,
`max-num-batched-tokens: 6144`) the second 6 144-token chunk ends exactly on the 12 288 checkpoint
boundary. A′ (2.13) splits it 21×6 144 + 20×2 560 CED band; C runs 40 layers over 6 144 rows → q5_K
dense **M = 6 144** (grid 128×5) and iq3_xxs MoE **M = 36 864** (grid 864×18) instead of A′'s
M = 2 560 / 15 360 (row-work +11.47 % overall, band layers +42.4 % rows/call → the +30–33 %
q5_K/iq3 ratios and the ~+11 % floor). CED itself is a 2.14 win (`RADIANCE_DS41_CED=0` +18 % worse).

## What

1. In this worktree read how `batch->n_checkpoints` is set and what the checkpoint path does with it
   (grep `n_checkpoints` in `core/`, `arch/`): does the snapshot happen after the whole step (safe
   with the two-pass CED) or per pass? Then relax the gate — drop `!batch->n_checkpoints` (or the
   minimal safe variant: allow it when the snapshot is taken after pass 1, or when `ced_force`
   is set — pick what the code supports and say why). Keep `!batch->control_vector` as is (not
   measured; GLP-steered stays full-path).
2. Gate `radiance-1214-hip` + host ctest (`ref_test|arch_test|deepseek41_test|engine_e2e_test`, plus
   any checkpoint-specific test you find).
3. **Checkpoint correctness:** with CED now on for the checkpoint chunk, prove the checkpoint is
   still the same thing: (a) spec-OFF 22k prompt twice → second request must hit the cache
   (`cached_tokens` > 0, same `text_sha256 ff4bad565851cbeb…`); (b) a prompt crossing 12 288
   tokens that is resumed/continued after the checkpoint must give the same output as a fresh full
   prefill (or as arm A's output); (c) grep the log that the 12 288 checkpoint is written on both
   arms. State exactly what you checked and its result.
4. **GPU A/B window (`:8011`):** A = CURRENT freeze `ds41-1214-v2130-indexer-block-20261228`, C =
   108 build — 22k and 130k spec-OFF cold prompt, 48-token decode, exactness hashes, smoke.
   **Acceptance:** C 22k ≤ ~4 250 ms, 130k ≤ ~31.5 s, hashes `ff4bad565851cbeb…` identical to A,
   decode ≥ 59 tok/s, checkpoint checks pass → "candidate for promote" (next slice = daily
   gauntlet: long4096 + soak + mempress + quality, then `CURRENT` swap).

## Deliverable

- `docs/reports/108-ced-checkpoint-gate.md` (gate diff, `n_checkpoints` reading, gate digest, ctest,
  checkpoint checks, A/C table, verdict), Result in task, one appended `MEMORY.md` line (never
  rewrite), gate PASS final tip, push fork `night/108-ced-checkpoint-gate` (own call, askpass, no -f).
  **No merge.** Hard stop 90 min.

## Harness

- This box (AMD 4×R9700). Daily `:8010` UP — windows take it down inside the wrapper. Mac `:8000`
  stays UP. Reuse `a-b-107/`, `a-b-106/`, `a-b-105/probe22k.py`, shared helpers
  `/home/don/llms/research/radiance/deepseek-audit-20261215/a5-exp/`. Artifacts `a-b-108/`.
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-1214-hip --repo "$PWD"`.
  `-j8` max beside live `:8010`. Harbor hook: never `git push ... main` or `-f` on the same command
  line; push by branch name; `fork` = GitHub; `ls-remote` == `rev-parse HEAD`.
