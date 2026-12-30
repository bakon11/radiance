# 114 — index_score KernelForge campaign on the 192.168.1.215:4000 router

**Status:** complete — one full daily-down window (`hl114b` 05:51:43–06:23:18) ran the
`forge_index_score` campaign on the `192.168.1.215:4000` router (`deepseek-v4.1-flash`).
**Kernel KEEP**: `mean_case_speedup` **1.277166×** (raw mean 2.8077 → **2.2032 ms**), SNR
**87.20 dB**, allclose **True**, candidate commit **`4ab950b6`** on study branch `forge-index-score`
(1 iteration, 1 edit kept, 0 reverted). Daily `:8010` restored (`RESTORE_RC=0`, READY 06:23:03,
health `resident`, watchdog timer active/enabled). **KEEP → 115 = port + gate + 130k A/B.**

## Endpoint preparation

- `agent-env-router4000.sh` (study root) sources the key from `/home/don/.hermes/.env`
  (`OPENAI_BASE_URL=http://192.168.1.215:4000/v1`, `DSH_MODEL=deepseek-v4.1-flash`,
  `HYPERLOOM_DSH_MAX_TOKENS=8192`).
- The router serves `/v1/models`, `/v1/chat/completions`, `/v1/responses` but **not
  `/v1/messages`** (404 — the DSH `llm-pi-ai` default route is `api: anthropic-messages`).
  Smoke: `/v1/models` → `deepseek-v4.1-flash`; one tiny tool-call chat → `get_time` call in 0.7 s.
- Fix (study source, no repo code): `gateway_route_patch` in
  `Hyperloom-1.3.0/src/hyperloom_common/llm/deepseek_session.py` now reads
  `HYPERLOOM_DSH_GATEWAY_API` (default `anthropic-messages`; an `openai*` value keeps the `/v1`
  base URL instead of the Anthropic root), and `agent-env-router4000.sh` exports
  `HYPERLOOM_DSH_GATEWAY_API=openai-responses`. Verified end-to-end with a direct DSH SDK probe
  (start 0.6 s, tool-call turn 8.2 s) and the forge preflight (`Agent profile: deepseek /
  deepseek-v4.1-flash: available`).
- Long-context smoke: 72k-token chat completion on the router took 23 s; the campaign lane showed
  `cacheReadTokens` 85k–165k against `inputTokens` ~0.5–2.3k per step, with steps of ~10–20 s.
- Baseline re-verified inside the window (pack unchanged): SNR **87.20 dB**, allclose True,
  `r1_noblock` **3.808 ms** / `r2_noblock` **1.895 ms** / median **2.851 ms**; forge baseline
  anchor **2.8077 ms**.

## Window 1 (failed, reverted) and the fix

First launch (`hl114`, 05:13:23–05:41:43, deadline ~06:11): the lane edited
`libr4d/r4d_ds41_sparse.hip` and measured 2.723 / 1.363 ms (2.043 ms median), but the end-of-lane
guard reverted it (`REVERT_INTEGRITY`, `Kept 0, Reverted 1`, `mean_case_speedup 1.0`,
empty diff): the lane's own `hipcc ... -c ...harness.hip` run in the workspace root left nine
untracked hipcc side files (`harness-hip-amdgcn-amd-amdhsa-gfx1201.{hipi,out,out.resolution.txt,s,tmp.bc}`,
`harness-host-x86_64-unknown-linux-gnu.{bc,hipi,s}`, `harness.hip-hip-amdgcn-amd-amdhsa.hipfb`)
that the workspace guard rejected as new non-ignored files. Result preserved as
`pilot-index-score-114-router-reverted.json`; campaign state archived at
`radiance-clean/forge_experiments-index-score-20261229-reverted`.
Fix: add `harness*`, `*-hip-amdgcn-amd-amdhsa-gfx1201.*`, `harness-host-*`, `*.hipfb` to
`radiance-clean/.git/info/exclude` (local ignore, no tracked diff); re-ran as `hl114b`.

## Window 2 (`hl114b` — delivered)

tmux `hl114b` 05:51:43 → 06:23:18; wrapper `with-daily-down.sh`, command `run-pilot-114b.sh`
(deadline `start+36 min`, `--max-hours 1.0`). Baseline 05:51:49/05:52:02; campaign start 05:52:02,
end 06:22:27 (loop **28.4 min**), restore 06:22:27 → READY 06:23:03. No C-c; the lane finished
naturally.

- Analysis: `INITIAL_ANALYSIS` timed out at 120 s; `RETRY_FAILED_ANALYSIS` timed out at 104 s
  (deadline-truncated) → static fallback bundle (expected, non-fatal).
- Iteration 1 started 05:56:03, `round_dispatch` admitted at `remaining_sec=1798.6` (>= required
  1338.0; the `budget_reserve_sec=1800` gate was satisfied by the +36 min deadline). One lane,
  DSH `deepseek-v4.1-flash` via the router; it walked the WMMA epilogue ISA (52 DSH steps),
  edited once, verified, and converged.
- Edit: one file, `libr4d/r4d_ds41_sparse.hip`, **+9/−3** (blob `0ca6df57`→`3037f196`): branchless
  RNE + NaN-quieting `ds_bf16_bits`, and `ds_round_bf16` computes the high half directly
  (`(u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000`, NaN path `(u & 0xffff0000) | 0x00400000`) instead
  of `ds_bf16_bits(f) << 16`. Semantics unchanged (all shapes benefit; generic fallback intact).
- In-session gate: scores `[1.283293, 1.275536, 1.272668]`, sigma 0.005497, required 1.009267 →
  **mean_case_speedup 1.277166×**; candidate case times `r1_noblock` **2.931 ms** (baseline
  3.736 ms → 1.2746×) / `r2_noblock` **1.469 ms** (baseline 1.879 ms → 1.2794×); raw mean
  **2.2032 ms** (baseline 2.8077); `case_aggregate` arithmetic.
- Validation: full suite **PASS SNR=87.2 dB**, allclose True.
- Commit: `4ab950b6dfd83bf24f932e29057f7e8e4c5312b6` on study branch `forge-index-score`
  (parent `bf6ed212`, one-file diff; `best/iter_001/{benchmark.json,validation.txt,forge.patch}`).
  `[KEEP] mean case speedup=1.277166x — NEW BEST`, `Kept: 1, Reverted: 0`.
- Result JSON: `pilot-index-score-result.json` (`experiment_id 078da327`,
  `best_iteration 1`, `iteration_count 0`, `baseline_ms 2.8077`, `best_ms 2.2032`,
  `mean_case_speedup 1.277165908325729`, `remote_publication.state published`;
  llm_usage implementer 2 calls, 162,140 in / 55,346 out / 5,764,016 cache-read). `BUDGET
  EXHAUSTED after 1 iterations` at 06:20:37 (next round could not pay the 30 min reserve).
- Daily restore verified: `RESTORE_RC=0`, `timer=active enabled=enabled`,
  health `{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`, answers PASS, pid
  2921825 on `:8010`, tmux session gone.
- Result JSON field quirk: `iteration_count` reads 0 while `best_iteration` is 1 and the loop log
  says `Iterations: 1`; the candidate fields are filled.

## e2e estimate and verdict

`index_score` is 19.77 % of the 130k prefill profile; the no-block forms are **17.16 pp**
(r1 6.83 pp + r2 10.33 pp; the block-8 keep-skip path is 2.60 pp). The candidate cuts no-block
time by `1 − 1/1.277166 = 21.68 %`. Predicted e2e:
`6.83 pp × 21.53 % + 10.33 pp × 21.83 % = 1.47 + 2.26 = 3.72 pp ≈ 3.7 %` of 130k wall — below
the ≥5 % daily KEEP bar (break-even is **≥27.7 %** no-block reduction ≈ **1.38×**; if the
2.60 pp block-8 path gains equally, ~4.3 pp, still short). **Kernel KEEP** (27.7 % kernel speedup
> 5 % kernel bar); daily verdict waits for the real 130k A/B in 115 = port + gate + 130k A/B.
