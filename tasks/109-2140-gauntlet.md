# 109 — v2.14.0 candidate: full 1214 daily gauntlet + promote to `:8010`

**Status:** ready · **Size:** L · **Base:** `night/108-ced-checkpoint-gate` (`6e2c0f15`) · **Branch:** `night/109-2140-gauntlet`

## Why

108 made the v2.14.0 merged engine a **candidate**: 22k 4 035.7 ms (A 4 126.9), 130k 28 304.0 ms
(A 30 752.8), decode 60.94 tok/s (A 57.72), hashes `ff4bad565851cbeb…` identical, checkpoint/prefix
checks pass (cached 19 200; resume at 12 288 = cold output; ckpt-hash equal), gate
`222c5db471f69660` / final-tip `5d012332d1a1152d` PASS, ctest 24/24 + ckpt_store/kv_prefix 2/2.
Standing rule: a daily `:8010` swap happens only after the 1214 daily gates — HE/GSM, long4096,
soak, mempress, quality checklist — never silently.

## What

1. **Freeze** `ds41-daily/ds41-1214-v2140-ced-20261229/`: binary + `home/` from the 108 gate build
   (`night/108-ced-checkpoint-gate` worktree `build/bin/radiance` + `build/radiance_home/`),
   `daily-host.yaml` = copy of CURRENT's (config unchanged: 6144 chunk, checkpoint-interval 12288,
   max-num-seqs 4, fp8 KV, …), `MANIFEST` + `PROVENANCE.json` in the same shape as the CURRENT freeze
   (freeze name, sourceHead = 108 tip `6e2c0f15…`, sourceBase, parentFreeze
   `ds41-1214-v2130-indexer-block-20261228`, slices: 103 merge v2.14.0 `9de96b5f`, 106 gg_wm restore,
   108 CED checkpoint gate, tips + gate digests), binary sha256. Quote the sha256 in the report.
2. **Boot the freeze on `:8011`** (daily `:8010` down inside the wrapper) and run the full daily gate
   set exactly as `docs/reports/36-1214-daily-promote.md` records them (paths/scripts from there and
   `/home/don/llms/scripts/vllm/`, `/home/don/llms/research/llm_benchmarks`, radiance-daily-ops):
   - **HE@164** and **GSM@200** (bars: HE ≥ ~156 (1214 baseline 153..157), GSM ~196; no regression).
   - **refusal smoke** (advbench 8 + maliciousinstruct 8 → refusal ≈ 0.06, refuse+caveat ≈ 0.19).
   - **long4096**: `multi-stream-probe.py --conc 4 --gen 4096 --pad 8000 --json` (4/4 ok, no hang).
   - **soak**: `host-soak.py --rounds 3 --workers 4 --max-tokens 1024` (SOAK PASS).
   - **mempress**: `sudo -n env PORT=8011 MODEL=DeepSeek-V4.1-Flash HOG_GB=52 bash gate-mempress.sh 109-2140`
     (rc=0, 4 gens done, evictions seen, 8011 alive after).
   - **smokes**: `/tokenize` count, `scripts/mctools.sh` 4 shapes, vision smoke (non-empty caption),
     answer checks (`Reply with exactly: OK` → OK, `17 * 23` → 391).
   - cold/warm decode number for the report.
3. **Promote only if every gate passes:** point `ds41-daily/CURRENT` → the new freeze, restart the
   daily via `serve-ds41.sh` (PORT=8010), verify READY, `:8010` health ok/resident, answers
   OK/391, `serve-watchdog.timer` active. Old freeze (`ds41-1214-v2130-indexer-block-20261228`) is
   the rollback — say so in the report and in PROVENANCE. Update PROVENANCE/MANIFEST with
   "PROMOTED 2026-12-29".
4. If any gate fails: do NOT promote; restore `:8010` as is; report which gate failed and the numbers.

## Deliverable

- `docs/reports/109-2140-gauntlet.md` (freeze sha256, gate table = checklist rows, promotion lines,
  final `:8010` state, rollback), Result in task, one appended `MEMORY.md` line (never rewrite),
  gate unchanged (no new code; use 108's digest), push fork `night/109-2140-gauntlet` (own call,
  askpass, no -f). **No merge.** Hard stop 150 min.

## Harness

- This box (AMD 4×R9700). Daily `:8010` UP on `ds41-1214-v2130-indexer-block-20261228` — the window
  takes it down inside the wrapper; restore at the end (promoted or not). Mac `:8000` stays UP.
- Reuse `a-b-108/` (run_all108.sh, ckpt_probe.py); shared helpers
  `/home/don/llms/research/radiance/deepseek-audit-20261215/a5-exp/`. Artifacts `a-b-109/`.
- Known pre-existing red: `checkpoint_test` SEGFAULTs in `Checkpoint::add_lora` on all recent builds
  (not a gate). `ref/tool_fire.py` 02 returns 400 (known 1214 template gap — expected).
- Harbor hook: never `git push ... main` or `-f` on the same command line; push by branch name;
  `fork` = GitHub; verify `ls-remote fork refs/heads/night/109-2140-gauntlet` == `rev-parse HEAD`.
