# 157 — verify depth A/B: draft-depth-lawless 4 / 5 with the 156 h16 tile

**Branch:** `night/157-verify-depth` (base `mac/metal` @ `77d81cd5`, after 156 merge)
**Verdict: NO-CHANGE** — `deploy/mac/mac-daily.yaml` stays `draft-depth-lawless: 3` (M=4 verify rows).
No deeper band reaches the ≥ 3 % paired decode tok/s bar: lawless 4 (M=5) is flat on the doc probe
(+0.6 % block median, paired median −0.0 %) and −6.1 % on the coding probe; lawless 5 (M=6) loses
both (−9.1 % / −13.0 %). The 156 h16 tile cuts the M=5/6 attention kernel 1.31–1.55×, but the extra
verify rows still cost ~+5 ms/step (M=5) and ~+9.5 ms/step (M=6), more than the acceptance gain pays.

## Method

- **Build:** `77d81cd5` (includes 156 `ds_attn_dec_sgmm_h16`), rebuilt with `scripts/mac/mac-build.sh`
  (`RAD_WITH_FFMPEG=AUTO`, version `2.13.0`).
- **Arms:** `draft-depth-lawless` = 3 (current daily → M=4 verify rows), 4 (M=5), 5 (M=6). Config only:
  each arm is `deploy/mac/mac-daily.yaml` with `port` → 8020, `radiance-home` → the build tree's
  `radiance_home`, and `draft-depth-lawless` set to the arm; nothing else changed. Arm 6 not run
  (task: only if 5 is still winning — 5 lost both probes). Configs: `~/m157/out/cfg_law{3,4,5}.yaml`.
- **Probes** (greedy, `temperature: 0`, `chat_template_kwargs: {"enable_thinking": false}`, 120
  max_tokens, one fresh `:8020` boot per arm, one engine at a time):
  - **a** — `~/doc_prompt.txt` (the rc2b/151 doc prompt, "Summarize the following documentation
    section…"), **2346 prompt tokens**, 3 reps.
  - **b** — coding prompt: 9 kB `core/sched/scheduler.cpp` excerpt + "explain + write a Python
    ordering function", **2660 prompt tokens**, 3 reps.
- **Fresh prefix cache per rep:** a unique `[probe 157 <probe> rep<N>]` salt is prepended to the user
  content, and each arm is a fresh boot (`--prefix-cache-save` is off, so the cache is in-memory per
  boot). Every one of the 18 reps reports **`cache_n = 0`** (prompt_n = full 2346 / 2660 tokens).
  The prompt is identical for rep N across the three arms, so arm-vs-arm deltas are paired.
- **Warmup:** one discarded 4-token request per boot absorbs kernel warmup; the first rep of each
  probe still shows a ~+150–300 ms prompt_ms bump in every arm (same prompt, same boot phase).
- **Metrics:** `predicted_n`, `predicted_ms`, `prompt_ms`, `draft_n`/`draft_n_accepted` from the
  response `timings`; decode steps from the `/metrics` delta of
  `radiance:engine_steps_decode_total` (`engine_steps_prefill_total` = 1 per request).
  `tok/s = predicted_n / predicted_ms × 1000` (123/139 convention);
  `tok/step = predicted_n / decode_steps`; `step_ms = predicted_ms / decode_steps`.
- **Quiet window:** daily `:8000` stopped before any build/serve and kept down the whole window;
  `:8010` untouched. Server logs `~/m157/out/arm*.log`, raw responses `~/m157/out/arm{3,4,5}_{a,b}_r{1,2,3}.json`.

## Results (medians over 3 reps, [min–max])

### Probe a — doc summary, 2346-token prompt

| arm | lawless | M rows | tok/s | ± spread | tok/step | step ms | prompt_ms | draft/accepted |
|---|---:|---:|---:|---|---:|---:|---:|---|
| base | 3 | 4 | 52.25 | 52.13–54.27 | 2.67 (2.67–2.73) | 51.0 | 1294.5 (1238.5–1430.7) | 136/77, 139/75, 137/76 |
| law4 | 4 | 5 | 52.57 | 52.24–52.82 | 2.93 (2.93–2.93) | 55.7 | 1330.2 (1294.3–1433.9) | 165/82, 165/82, 164/80 |
| law5 | 5 | 6 | 47.50 | 47.43–50.43 | 2.86 (2.86–3.00) | 60.2 | 1337.7 (1296.8–1478.6) | 200/84, 210/82, 210/79 |

### Probe b — coding prompt, 2660-token prompt

| arm | lawless | M rows | tok/s | ± spread | tok/step | step ms | prompt_ms | draft/accepted |
|---|---:|---:|---:|---|---:|---:|---:|---|
| base | 3 | 4 | 43.95 | 43.14–44.78 | 2.22 (2.18–2.26) | 50.6 | 1444.0 (1443.7–1640.8) | 162/67, 159/68, 165/64 |
| law4 | 4 | 5 | 41.27 | 38.69–41.98 | 2.31 (2.18–2.35) | 56.1 | 1443.9 (1441.0–1518.5) | 220/65, 204/72, 208/67 |
| law5 | 5 | 6 | 38.22 | 36.55–40.38 | 2.31 (2.22–2.45) | 60.6 | 1467.4 (1447.0–1516.8) | 245/71, 270/66, 260/67 |

### Paired deltas vs lawless 3 (same prompt per rep)

| probe | arm | paired decode tok/s per rep | paired median | block-median | step ms Δ | tok/step Δ | prompt_ms Δ |
|---|---|---|---:|---:|---:|---:|---:|
| a | law4 (M=5) | −2.68 %, +0.84 %, −0.02 % | **−0.02 %** | +0.60 % | +9.78 % | +9.76 % | +0.23 % |
| a | law5 (M=6) | −7.08 %, −9.01 %, −9.10 % | **−9.01 %** | −9.10 % | +17.87 % | +7.14 % | +3.35 % |
| b | law4 (M=5) | −11.97 %, −6.25 %, −4.33 % | **−6.25 %** | −6.09 % | +10.85 % | +3.92 % | −0.18 % |
| b | law5 (M=6) | −8.12 %, −18.37 %, −11.41 % | **−11.41 %** | −13.03 % | +19.94 % | +5.77 % | +0.23 % |

- **Bar (≥ 3 % paired decode tok/s better) missed by every arm on both probes.** law4 is at best
  +0.6 % block-median on probe a and −6.1 % on probe b; law5 loses ~9–13 %.
- **Why:** step time is stable per arm (50.6–51.0 base → 55.7–56.1 M=5 → 60.2–60.7 M=6, +9.8/10.9 %
  and +17.9/19.9 %), while tok/step only rises +9.8/+3.9 % at M=5 and +7.1/+5.8 % at M=6. The 156
  h16 tile makes the M=5/6 attention kernel 1.31–1.44× cheaper, but the extra verify rows still cost
  ~4.7–5.0 ms/step (M=5) and ~9.5–10 ms/step (M=6) across the other row-scaled decode bands, and
  the acceptance gain is too small to repay them. This matches 139 (lawless 4 doc-only winner, lost
  haiku/17x23/hello; lawless 5 lost doc).
- **prompt_ms:** flat within noise (paired medians −0.18 … +3.35 %; first-rep +150–300 ms in every
  arm). No prompt_ms regression.
- **Output quality:** all 18 responses are coherent English, finish=length at 120 tokens. Outputs
  sometimes differ across depths (expected — verify order differs): doc md5 `95fb4e77` (law3 a r1,
  law4 a r1/r2, law5 a r1/r2), `53010bc8` (law3 a r2), `1ecb36e1` (law3 a r3), `cd022497` (law4 a r3),
  `a2562ce4` (law5 a r3); code md5 `e30ad6a2` common to law3/4/5 b r3, others vary. Samples:
  - law3 a r1: "- **KV cache & memory tuning:** Use `kv-cache-dtype: i8` (or `i6r`/`i4r` for long
    contexts) to cut KV VRAM; on hybrid models, lower `max-num-seqs` to free VRAM held by
    per-sequence recurrent state. - **MoE & long-context caching:** For large MoE models,
    `placement: expert_tiered` spills experts to pinned host RAM…"
  - law4 b r2: "**1) What the code does** This is the scheduler's queue-maintenance routine: it
    rescoring stale waiting requests (oldest first, capped at `kRescoreStale`), marks overdue
    preempted prefills and aged requests so they jump ahead in priority, then stable-sorts the
    waiting queue by the `waits_ahead_of` comparator…"
  - law5 b r1: "**1) What the code does** This is the scheduler's queue-maintenance routine: it
    rescoring stale waiting requests (oldest first, capped at `kRescoreStale`), marks overdue
    preempted prefills and aged requests so they jump ahead in their priority tier, and then
    stable-sorts the waiting queue by the `waits_ahead_of` comparator…"

## Observation (pre-existing, not a config regression)

One exploratory arm-3 boot segfaulted in `rad::adv_row` ← `step_advance` ← `advance_all` ←
`issue_ahead` on the 6th request (`/Library/Logs/DiagnosticReports/radiance-2026-12-27-164144.ips`;
the earlier `radiance-2026-12-27-083728.ips` has the same `adv_row` frame via `issue_block_drafter`).
It did not reproduce in the 18-rep paired run (3 boots, 3 warmups each) or a full arm-3 rerun; it is
in the base `77d81cd5` binary, and this slice changes no code. Flagged as a risk for the daily.

## Gate

`radiance-mac` **PASS digest `596845161887598d`** on `9b2524b8` (build-host 197 tests / 2 skipped,
22.5 s after rebuilding the ccache `__FILE__` trap objects `text_test`/`quant_test`/`recipe_test`
with `CCACHE_DISABLE=1`; build-mac 5.1 s; smoke-mac `radiance-on-mac-ok`). The commit after the
gate edits only this report, the task Result and the MEMORY line (re-gated on the final tip).
No kernel change; yaml untouched (NO-CHANGE); no merge; `:8020` killed, `:8000` daily left down
(parent restarts), `:8010` untouched.

## Artifacts (Mac `~/m157/`)

`run157.py` (serve-per-arm + probes + retry), `setup157.sh` (configs), `code_prompt.txt`,
`out/cfg_law{3,4,5,6}.yaml`, `out/arm{3,4,5}_*.log`, `out/arm{3,4,5}_{a,b}_r{1,2,3}.json`
(full responses + timings + metrics deltas). Host copy `~/.hermes/cache/scratch/m157/`.
