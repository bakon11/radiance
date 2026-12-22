# 93c — Prefill close-out fixes: re-measure the floors quietly, make the rec93b fixture re-derivable

**Status:** in progress
**Size:** S · **Base:** `night/93b-prefill-closeout` @ `278f119b` (gate `998485c38d084acb` on `d2c95997`) · **Branch:** `night/93c-prefill-closeout-fixes` · **Do NOT merge into `mac/metal`**.

## Why

Merge review of 93b returned **reject** (`/home/don/llms/research/harbor/.harbor/reviews/2026-12-22T15-35-09-313Z-night-93b-prefill-closeout-1797952857373.json`):

- **Floors missed in the branch's own battery:** doc decode 35.76 (floor 36.4) and code 128 48.34 (floor 49.4) in `bat93b14`; the earlier `bat93b` run was 36.05 / 49.29. Prefill cleared 529.4 only after two same-serve doc-row warmups (530.01); the first run was 528.74. 93 itself measured 36.50 / 49.48 / 529.49.
- **Wording:** Result said "no regression" while its table shows two floors missed; the task files carry no mention of the miss.
- **Fixture not re-derivable:** `data/kbench_rows/rec93b_prefill.rkb` is a 44 KB binary with no generator or checked-in description of its 8 cases in the diff — the coverage claim cannot be re-derived from the repo.

Facts on the miss (no perf chase here):
- **No decode-path code changed between 93 and 93b:** `git diff night/93-prefill-compute-2 night/93b-prefill-closeout --stat` touches `r4d_ds41_attn.metal` (−276 lines NAX attention that was never dispatched) and `r4d_ds41_attn_metal.mm` (−27 lines pipeline init), `r4d_ds41_ggml_metal_rows.cpp` (host embed edge), docs and the fixture only. `ggml.metal` is unchanged.
- The Mac **rebooted unexpectedly at 14:22:55Z** during 93b; TF `:8000` came back via its LaunchAgent (PID 320, ctx 307200) and post-reboot cold prefill was 300–330 tok/s.
- During both 93b runs **TF `:8000` had sustained long-prompt traffic from 192.168.1.173** — the AMD daily `:8010` was down for another study (`hyperloom-study` tmux, `with-daily-down.sh`), so Hermes fell back to TF. `:8010` is back up now (200), TF quiet (`requests_running 0`).

## What

1. **Re-measure the six-content battery quietly on this tree** (same `~/mac_battery.py`, same six contents, same convention: column A `predicted_n / predicted_ms × 1000` primary, field second):
   - Quiet rule: `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 **at start and end**; put both UTC timestamps in the Result row. `:8020` up only for the bench and killed right after; TF `:8000` never stopped/restarted.
   - Prefer a run with **no warmups**; if a warmup is used, say it in the row.
   - Acceptance: doc prefill **≥ 529.4**, doc decode **≥ 36.4**, code 128 **≥ 49.4**, six contents **byte-identical** to `m90_battery.json`.
   - If a floor is still missed in a genuinely quiet window, report the measurement honestly (do not claim the floor met; state the miss and the evidence), and keep the rest of the slice.
2. **Make the fixture re-derivable:** add a checked-in generator or a manifest beside the `.rkb` under `data/kbench_rows/` (e.g. `rec93b_prefill_gen.py` that rebuilds the 8 cases, or `rec93b_prefill.md` listing each case's name, op, M/N/K, types, T/n_expert/top_k, attn shape with window/ratio/topk and `latent_format`). The reviewer must be able to re-derive what the 8 cases cover from the repo alone. If a generator reproduces the bytes, say so and show the check.
3. **Fix the wording:** `## Result` and the task files must not say "no regression" unless the cited row meets all three floors; point at the new battery row JSONs (host `~/.hermes/cache/scratch/m93b/…`, Mac `~/m93b/…`).

No perf chase (≥ 1000 prefill stays with slice 94); no change to prefill/decode kernels; no new features.

## Verify

- `rad-kbench` on `rec93b_prefill.rkb` still `16 checked / 16 passed` on the rebuilt Mac binary; quiet battery row + six byte-identical contents; `## Result` quotes the commands and JSON paths.
- Committed, pushed to `fork`; final Harbor gate PASS on the final commit; no merge.

## Files

- `tasks/93c-prefill-closeout-fixes.md`
- `tasks/93b-prefill-closeout.md` (status: reject → superseded by 93c)
- `docs/reports/93-prefill-profile.md` (new quiet battery row + wording)
- `data/kbench_rows/rec93b_prefill.*` (generator or manifest)
