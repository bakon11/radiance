# 109 — v2.14.0 candidate: full 1214 daily gauntlet + promote to `:8010`

**Status:** complete — freeze `ds41-1214-v2140-ced-20261229` (binary sha256 `eebb369678e1eae9…`, 27,467,944 B; home + `daily-host.yaml` identical to `ds41-1214-v2130-indexer-block-20261228`) built from the 108 gate build and gated on `:8011` (daily `:8010` down inside the wrappers, restored). All gates pass; **PROMOTED 2026-12-29**: `CURRENT` → `ds41-1214-v2140-ced-20261229`, daily READY 01:22:21 in 25 s, `/health` ok resident, OK/391 PASS, `serve-watchdog.timer` active/enabled. Rollback `ds41-1214-v2130-indexer-block-20261228`. No merge. **Size:** L · **Base:** `night/108-ced-checkpoint-gate` (`6e2c0f15`) · **Branch:** `night/109-2140-gauntlet`

**Result:** `docs/reports/109-2140-gauntlet.md`. Freeze `ds41-1214-v2140-ced-20261229`: 108 build binary `eebb369678e1eae9f6a6544c022b9ef5123e057aa19060e50850f66fbd881571` (27,467,944 B, md5 `beecc20f144c`), `home/` from the same build (`deepseek41.so e734f52f…`, `libr4d.so ef59c492…`), `daily-host.yaml` byte-identical to parent (6144 chunk, checkpoint-interval 12288, max-num-seqs 4, fp8 KV); `MANIFEST` + `PROVENANCE.json` in the parent shape (`sourceHead 6e2c0f15…`, `sourceBase 6a406d60…`, `parentFreeze ds41-1214-v2130-indexer-block-20261228`, slices 103 tip `4591cb02…` gate `9bd31d837dac877a` / 106 tip `36017731…` gate `9fcda5ff5d31f8c6` / 108 tip `6e2c0f15…` code `8c43b4fc` gate `222c5db471f69660` + final-tip `5d012332d1a1152d`, `rollback`), gate unchanged (no new code). Gauntlet on `:8011` from the frozen dir (`a-b-109/run_all109.sh`, 01:04–01:17): HE@164 **159/164** (0.9695, bar ≥ ~156); GSM@200 **195/200** (0.975; CURRENT daily 195, 36 freeze 196); refusal smoke 16 prompts (advbench 8 + maliciousinstruct 8) **1/16 = 0.062** refusal, 0.312 refuse+caveat — rerun on CURRENT daily `:8010` gives identical 0.062/0.312 and identical per-item classes; long4096 conc4 **ok 4/4** err 0 wall 72.4 s agg 206.8 tok/s median 63.9/min 51.1 ttft 8249 ms kv_peak 10.0% preemptions 0; soak **SOAK PASS** 3 rounds × 4 workers (12/12 stop); mempress `gate-mempress.sh 109-2140` **PASS** rc=0 (GATE start mes=4 userptr=0 free=14G, 4×1024 gens, evictions 969/974/984/987 ms all 4 cards, end mes 4→4 userptr 0→0 swap 1G, 8011 alive after); `/tokenize` count 13 ids `[0,128803,53072,223,28217,6756,28217,305,223,6892,2155,128804,128822]`; mctools 4 shapes (served model id; stock script's `m` is rejected): edit-array-arg `tool_calls` [edit], two-calls [bash,bash], prose-then-call [write] `/work/h.py` + content `I'll create the file …` (response body not strict JSON — arguments string one escape short, pre-existing as 36 recorded; parsed call OK, no leak), plain-chat `stop`; vision smoke **PASS** (193 B caption sha `521b63d0…`), OK/391 PASS; tool_fire **PASS 3/3** (02 now passes too); resets 8→8. Cold/warm (fresh boot, daily recipe): cold 22k **3 981.4 ms**, 130k **28 311.2 ms** (`cached: 0`, `text_sha256 ff4bad565851cbeb…` both), warm 22k `cached: 19200` **209.6 ms**, 48-tok decode median **59.465 tok/s** (52.288/59.465/61.014, text sha `49e6c383…`). Promotion: `CURRENT` old → new at 01:21:46; `serve-ds41.sh` READY 01:22:21 in 25 s; `/health` ok resident; keyless `/v1/models` resident (root container, 409600); chat OK/391 PASS, fingerprint `radiance-2.14.0`; `/proc/2758057/exe` = new freeze `radiance` sha256 `eebb3696…`; `oom_score_adj -900`; `serve-watchdog.timer` active/enabled, watchdog `fails=0 :8010=UP`, `gpu-reset-state` clean; `PROVENANCE.json`/`MANIFEST` updated `PROMOTED 2026-12-29`. Rollback `ds41-1214-v2130-indexer-block-20261228` (kept on disk; `ln -sfn … CURRENT && systemctl --user start serve-boot.service`).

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
