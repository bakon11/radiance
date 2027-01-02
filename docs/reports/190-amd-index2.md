# Slice 190 — AMD `index_score` no-block round 2 (Hyperloom/KernelForge campaign + slice)

**Status:** parked — kernel KEEP **1.163835×** SNR **87.20 dB** allclose True, ported + gated;
e2e spec-OFF 130k **−1.945 %** PASS, 64k **−0.702 %** MISS (bar −0.8 %) → **PARK** (kernel KEEP
stands, daily untouched, no merge). Gate **PASS `064c92e42dac5f25`** (`radiance-1214-hip-p190`,
code commit `c94241cf`) then docs-tip re-gate **PASS `DOCS_GATE_DIGEST` on `DOCS_COMMIT`**;
pushed to fork, left unmerged.
**Branch:** `night/190-amd-index2` · **Base:** `night/188-amd-mhc-prefill` @ `0fe6d1d7`
(live daily main188 line; 114's branchless bf16 helpers already an ancestor) · **Date:**
2027-01-01 · **Size:** XL.

## Result

- Campaign (Hyperloom/KernelForge round 2, clean 188-base study checkout at `0fe6d1d7`,
  branch `forge-index-score`: pack `9f45e242` + program round-2 note `581bdf2e`; stale
  `forge_experiments` archived to `forge_experiments-index-score-114-r1-20261229`; old study
  moved to `radiance-clean-115-r1`): one GPU run inside `with-daily-down.sh` + tmux `hl190`
  under lease `daily_window.lease` with Mac `:8000` up (`night-one-up-guard.sh amd-slot`);
  ~79 min wall (daily restored 20:59 CST). Agent backend: router `192.168.1.215:4000`
  `deepseek-v4.1-flash` (`agent-env-router4000.sh`; Refuseless 402 balance, Claude
  `no_credential`, Codex unknown model `gpt-6-astra`). Result JSON
  `/home/don/llms/research/hyperloom-study/pilot-index-score-190-result.json`: baseline
  **2.2521 ms** (`r1_noblock` 3.001875 / `r2_noblock` 1.500456), best **1.9372 ms**
  (`r1_noblock` 2.586536 / `r2_noblock` 1.287888), **`mean_case_speedup`
  1.1638354377680145×** (3 independent measurements 1.16861 / 1.16281 / 1.16008),
  SNR **87.20 dB**, allclose True, `KEEP`, experiment `afdb7761`, iteration 1, case coverage
  complete, no unscored cases. Candidate commit **`8d099f722889ed5293ba4c31fa39f0eccf7aa15b`**
  on `forge-index-score` (parent `581bdf2e...`; one-file diff +95/−9; `driver_sha256`
  `be9743e2...` protected).
- Port: candidate diff applied verbatim to `libr4d/r4d_ds41_sparse.hip` (`git apply` clean;
  base blob `3827209e32327ea87c8c3332592a93b5764eb8d9` == parent blob; applied blob
  `7af3dc9b67072b8df839a49d28ba184bb491d230`; commit `c94241cf29fb8483027d45f1c4f57c08cbbd3c55`).
- E2E A/B on `:8011` inside daily-down windows (spec-OFF `arm-unprof136.yaml`, 3 paired
  fresh boots per arm, `cache_n=0`): **130k PASS −1.945 %** (bar ≤ −1.5 %), **64k MISS
  −0.702 %** (bar ≤ −0.8 %); `text_sha256` exact across all arms/reps
  (`ff4bad56...` 130k, `04f55498...` 64k); HE **4/4** + GSM **8/8** hold both arms (identical
  details sha256). **Verdict: PARK** — kernel KEEP stands, e2e 64k misses bar by 0.10 pp;
  daily `:8010` main188 restored after every window, not promoted; no merge.
- Host ctests **4/4 PASS** (`ref_test`, `arch_test`, `deepseek41_test`, `config_test`).
  `kbench rec145_index_gather` **80/80 exact** both base and candidate
  (worst `rel_l2 = 0.000e+00`, coverage ratchet pass). Gate `radiance-1214-hip-p190`:
  code commit `c94241cf` **PASS `064c92e42dac5f25`** (configure 560 ms / build 524 ms,
  evidence `/home/don/llms/research/harbor/.harbor/evidence/2027-01-02T03-36-17-929Z-radiance-1214-hip-064c92e42dac5f25.json`);
  docs-tip re-gate **PASS `DOCS_GATE_DIGEST` on `DOCS_COMMIT`**.
- Report `docs/reports/190-amd-index2.md`; branch pushed to fork `night/190-amd-index2` with
  `ls-remote == HEAD`; no merge. Daily `:8010` health resident `DeepSeek-V4.1-Flash`,
  answers `OK`/`391` PASS, `serve-watchdog.timer` active, CURRENT still
  `ds41-1214-v2140-main188-20270101`; Mac `:8000` untouched 200; lease free.

## Campaign run

- Study worktree `/home/don/llms/research/hyperloom-study/radiance-clean` clean at `0fe6d1d7`
  (no build copied; new worktree branch `forge-index-score`); existing pack
  `tools/hyperloom/forge_index_score` (driver cases `r1_noblock` C=73729,
  `r2_noblock` C=36865, M=256, production no-block geometry); CPU-only compile first;
  `venv-1.3.0`; `env -u PYTHONPATH -u PYTHONHOME`; no torch installed in forge venv.
- Campaign window: `with-daily-down.sh bash run-pilot-190.sh` in tmux `hl190`; log
  `/home/don/llms/research/hyperloom-study/pilot-index-score-190.log`; frozen daily while
  down: `ds41-1214-v2140-main188-20270101`; Mac peer checked up; lease released after run.
- Agent lane: implementer session `forge-aaa1cbc8-d640-45ac-be35-bdb1cb7dc70b` on
  `deepseek-v4.1-flash`; analysis attempts hit 120 s harness timeout twice (large context
  180k), loop proceeded from static/last-published evidence; iteration 1 ended
  `candidate_submitted` with KEEP. Intermediate epilogue dedup was tried and reverted in the
  final candidate (fast path + full-head prologue kept).

## Applied kernel change

`libr4d/r4d_ds41_sparse.hip`, one file +95/−9 (`ds41_index_score_wm_kernel`, `index_score_body`):

- **Full-head prologue specialization** (`H == HT*16`, true for production H=32 with HT=2 and
  H=16 with HT=1): q rows loaded without per-load `h < H` masks, `wh` precomputed via scalar
  `ds_bf` * `wscale`; when `wc == 1 && wr % 8 == 0 && w pointer 16-byte aligned` it loads 8
  bf16 words at once (`uint4`) per head-half. Other H shapes keep the masked generic helper.
- **No-keep `cbs == ratio` fast path**: production index cache block size equals `ratio`
  (`rad_kv_block_size` check in arch/deepseek41), so in the no-block path `col = j` and key
  byte/element offset is `blk * (cbs * slot)`; the tile drops per-thread division/modulo and
  `ds_kept` checks and uses direct block-indexed key addressing with the same WMMA loop and
  epilogue. Block-8 `KEEP` gather path and generic fallback `else` are unchanged.
- No launch/ABI/table change; no rounding helper change (114's branchless `ds_bf16_bits` /
  `ds_round_bf16` already in base), so exactness holds (driver SNR/allclose; kbench
  `rec145` 80/80 exact; e2e `text_sha` exact).

## Gate and tests

Build: `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201`
then `cmake --build build -j8` (full gfx1201 Release to completion; products
`build/bin/radiance`, `build/radiance_home/architectures/deepseek41.so`,
`build/radiance_home/kernels/libr4d.so` present).

- Host ctests: `ctest --test-dir build -R '^(ref_test|arch_test|deepseek41_test|config_test)$'
  --output-on-failure` → **4/4 PASS**, 4.18 s (`ref_test` 0.87 s, `arch_test` 3.07 s,
  `config_test` 0.04 s, `deepseek41_test` 0.11 s).
- Gate (`bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-1214-hip-p190
  --repo "$PWD"`): **PASS `064c92e42dac5f25`** on code commit `c94241cf` (configure 560 ms /
  build 524 ms); docs-tip re-gate **PASS `DOCS_GATE_DIGEST` on `DOCS_COMMIT`**.
- `kbench`: `rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture
  data/kbench_rows/rec145_index_gather.rkb --all-rows --coverage data/kbench_rows` on base
  188 build and candidate 190 build both **80 checked, 80 passed, 0 failed, 0 skipped,
  0 diverged, 0 capped, worst `rel_l2 = 0.000e+00`**; coverage ratchet for libr4d/libref
  passed; logs `/home/don/.hermes/cache/scratch/ab190-kbench/{base,cand}-rec145.txt`.

## E2E A/B (`:8011`, spec-OFF, daily-down windows)

Every arm booted fresh (`boot-arm.sh`, tag `p190off1..3` base 188 build, `p190on1..3`
candidate 190 build) from its worktree build with config `arm-unprof136.yaml` (spec OFF,
`profile-ops: false`); `RADIANCE_MHC_PREFILL`/`RADIANCE_PLE_OVERLAP` unset for both arms.
Daily `:8010` was stopped under lease and restored after each arm (`RESTORE_RC=0`; health
`{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`; answers `OK`/`391` PASS;
`serve-watchdog.timer` active/enabled); Mac `:8000` checked up before each arm.
Base build `build/bin/radiance` sha256 `7caaaab0...` / `kernels/libr4d.so`
`f54be0b8...`; candidate `build/bin/radiance` sha256 `3f63086f...` / `kernels/libr4d.so`
`13846fe6...`; both load the same model, same config.

### 64k prompt (`prompt_tokens 64083`, completion 16, `cached 0`, `finish length`)

| arm | rep | prompt_ms (wall) | tok/s eff (`prompt_tokens/prompt_ms`) | server `timings.prompt_per_second` |
|---|---:|---:|---:|---:|
| base | p190off1 | 12480.4 | 5134.7 | 5250.25 |
| base | p190off2 | 12498.7 | 5127.2 | 5243.84 |
| base | p190off3 | 12462.5 | 5142.1 | 5256.77 |
| **base mean** | | **12480.53** | **5134.6** | **5250.28** |
| cand | p190on1 | 12385.9 | 5173.9 | 5290.58 |
| cand | p190on2 | 12402.5 | 5166.9 | 5285.46 |
| cand | p190on3 | 12390.4 | 5172.0 | 5288.85 |
| **cand mean** | | **12392.93** | **5170.9** | **5288.30** |

- Δ wall mean **−0.702 %** (bar ≤ **−0.8 %**) → **MISS by 0.10 pp**.
- `req_sha256 ea65d05cbda41d0c8fdd4942f44f8e46fb4ec104c9ef294e22fddcbc0bb64194`;
  `text_sha256 04f55498c1bfaafd8fceb8137cd1e92cc2fe176052b498a7553770b550c2ccd1`
  identical in all 6 arms/3 reps; `cached 0` everywhere.

### 130k prompt (`prompt_tokens 130013`, completion 16, `cached 0`, `finish length`)

| arm | rep | prompt_ms (wall) | tok/s eff (`prompt_tokens/prompt_ms`) |
|---|---:|---:|---:|
| base | p190off1 | 24998.1 | 5200.9 |
| base | p190off2 | 24991.5 | 5202.3 |
| base | p190off3 | 24944.1 | 5212.2 |
| **base mean** | | **24977.90** | **5205.1** |
| cand | p190on1 | 24484.8 | 5309.9 |
| cand | p190on2 | 24513.5 | 5303.7 |
| cand | p190on3 | 24478.3 | 5311.4 |
| **cand mean** | | **24492.20** | **5308.3** |

- Δ wall mean **−1.945 %** (bar ≤ **−1.5 %**) → **PASS**.
- `req_sha256 0abe58c8d915ea252ce0692594d0488fe42e1c9eb2f358f89bab20a43e656cda`;
  `text_sha256 ff4bad565851cbeb9a22394e664180984d53a9d59f0e23b7e62fb015d55907e6`
  identical in all 6 arms/3 reps; `cached 0` everywhere. `probe130k.py` does not capture a
  `timings` block; tok/s above is the effective `prompt_tokens/prompt_ms` rate. For 64k the
  table also records the server's `timings.prompt_per_second` (excludes wall overhead).

### Quality quick check (spec-ON `arm-188-spec.yaml`: num-speculative-tokens 5)

- Base `p190qoff`: GSM **8/8** (`acc 1.0`, 14.48 s), HumanEval **4/4** (`pass@1 1.0`, 5.45 s).
- Candidate `p190qon`: GSM **8/8** (`acc 1.0`, 14.50 s), HumanEval **4/4** (`pass@1 1.0`, 5.46 s).
- `details.jsonl` sha256 identical for both arms: GSM `e2964ea0048571ab...`, HE
  `d8ae113cb623d71c...` (scores hold; no drift observed in this quick set).
- Logs/JSONs: `/home/don/.hermes/cache/scratch/ab190-out/` and
  `/home/don/.hermes/cache/scratch/ab190-quality/`.

## Files / provenance

- Applied kernel: `libr4d/r4d_ds41_sparse.hip` blob `7af3dc9b67072b8df839a49d28ba184bb491d230`
  (commit `c94241cf`; candidate commit `8d099f722889ed5293ba4c31fa39f0eccf7aa15b`; parent
  blob `3827209e32327ea87c8c3332592a93b5764eb8d9` == base blob; study parent `581bdf2e`).
- Deliverables: `docs/reports/190-amd-index2.md`, `tasks/190-amd-index2.md` Result/Status,
  one appended `MEMORY.md` line.
- Campaign artifacts outside repo: `/home/don/llms/research/hyperloom-study/pilot-index-score-190-result.json`,
  `pilot-index-score-190.log`, `run-pilot-190.sh`, `agent-env-router4000.sh`;
  study worktree `radiance-clean` @ `forge-index-score`; experiment `afdb7761`.
- Harbor evidence (code gate): `/home/don/llms/research/harbor/.harbor/evidence/2027-01-02T03-36-17-929Z-radiance-1214-hip-064c92e42dac5f25.json`.

## Verdict / skipped / risks

- **PARK (kernel KEEP stands, no merge).** 130k e2e passes the −1.5 % bar (−1.945 %), kernel
  KEEP 1.1638× clears ≥1.15× with SNR 87.20/allclose True, but 64k e2e is −0.702 %, missing
  the −0.8 % bar by 0.10 pp (all 3 paired reps tight: sd 18 ms base / 9 ms cand). Honest
  result: candidate not landed; daily unchanged on main188.
- 64k e2e gain is small because index_score no-block share at 64k is smaller than at 130k;
  if a future campaign finds ≥1.20× on this family it may clear −0.8 %; current KEEP 1.1638×
  does not. No strength is rounded; exactness intact.
- Campaign analysis agent timed out twice at 120 s in 180k context; no impact on final
  candidate correctness (driver and e2e verified independently). Host ctest and kbench rec145
  (index kernel path) exact; standard kbench floors not rerun beyond rec145 (no fixture
  change; host arch tests pass).
- Skipped: 114 helpers not redone (already in base); no new bench tool added; no merge.
