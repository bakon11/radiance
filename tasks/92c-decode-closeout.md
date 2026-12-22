# 92c — Decode verify close-out: guard the gg_xf_convert edge, prove the qsplit kernel ran, move ≥40 on

**Status:** ready
**Size:** M · **Base:** `night/92b-decode-verify-step-fixes` @ `0a02abd1` · **Branch:** `night/92c-decode-closeout` · **Do NOT merge into `mac/metal`**.

## Why

92b passed its gate (`a891689f229a700d`, tip `0a02abd1`: doc decode **36.40** n/ms, prefill 257.46, code 51.86, 29×37 same 2 steps + ~30.5 ms/step table, rec78 kbench 80/80, dead `rad_step_advance_metal` deleted) and was **rejected** by the merge reviewer:
`/home/don/llms/research/harbor/.harbor/reviews/2026-12-22T10-23-57-564Z-night-92b-decode-verify-step-fixes-1797934211491.json`

The reviewer's points, quoted:

1. **Scope / deliverable.** "it misses the primary acceptance gate: doc 2337 spec-ON quiet decode is **36.40 n/ms** (`128/3516.2935 ms`) against required **≥40 n/ms**."
2. **Would a maintainer merge — no.** "The retained `gg_xf_convert` + `gg_moe_f_bf16` path only moves 35.99→36.40, still 3.6 n/ms short; exact paired `gg_warr2` was slower (35.69) and reverted, while the non-exact 40.36/41.76 leads drift content. The 29×37 table does answer the step-count question (same 2 steps, ~30.5 ms/step extra), but its median is 40.89 n/ms vs ≥190."
3. **Edge risk.** "`gg_xf_convert` uses `(int)(AR * K)` for dispatch and sizes `need` from unchecked shape/stride arithmetic while `AR`/`K` may reach `0x7fffffff`, so very large batches can overflow the grid/size calculation and are untested."
4. **Dishonesty (minor).** "Objective 3's 'MET' is inferred from `rec78` geometry plus the `rows<=16 && width>1024` gate; the coverage ratchet names only `mhc_mix_bf16`/`ref_mhc_mix`, so the command output does not directly show `ds_mhc_mix_part_q` ran."

**This is a close-out slice: no perf target.** The ≥40 n/ms target is moved on to slice 94 — do not chase it here; do not regress.

## Objective

1. **Guard the `gg_xf_convert` edge** (`libr4d/r4d_ds41_ggml_metal.mm` ~L451–467, `libr4d/r4d_ds41_ggml.metal` L2127): 64-bit `need` / `AR * K` with an explicit overflow check before the buffer sizing and before the `(int)` cast of the dispatch grid; behave as before for real shapes. A test (selftest arm or a small host check) that the guard catches the boundary.
2. **Make the qsplit-run evidence direct**: the kbench/coverage output names `ds_mhc_mix_part_q` (e.g. a coverage entry/ratchet naming it, or a probe that fails without that kernel); quote the command and its output in the Result.
3. **Result restated cleanly**: convention table (column A `predicted_n/predicted_ms` primary, field second), ≥40 marked "NOT met — moved to slice 94", every "met" claim tied to its command/row.

## Acceptance

- `gg_xf_convert` edge fixed in code + a test/check that fails without the guard (command + output in Result).
- A command whose output names `ds_mhc_mix_part_q` and shows it ran on the decode path (paste it).
- No regression: doc decode ≥ 36.40 n/ms, prefill ≥ 257.2, code ≥ 51.8; battery six contents byte-identical to `m90_battery.json`.
- kbench: rec78 80/80, rec74 (hc=8 pre-existing failure noted), `--op index_topk --op index_candidates` 6/6, `rows_ggml.rkb --all-rows --max-cases 1`, `attn_sparse_sink` M=1..7.
- Every number quiet (`tensorfold:requests_running` 0 at start/end, timestamps); no new unused symbols; no new dead code.
- Harbor gate PASS; branch pushed (`GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh`); `## Result`; one `MEMORY.md` line; **no merge**.

## Files (bounded)

- `libr4d/r4d_ds41_*.metal`, `libr4d/r4d_ds41_*_metal.mm`, `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_plugin.h`, `libr4d/r4d_selftest.cpp`
- `core/sched/*.cpp`, `core/sched/*.h` (only if the guard needs it)
- `data/kbench_rows/*`, `docs/reports/92c-decode-closeout.md`, `tasks/92c-decode-closeout.md`, `MEMORY.md`

## Ops notes

- **Slice 93 (prefill) owns the Mac until the parent writes `/home/don/.hermes/cache/scratch/mac_free_93b` and `/home/don/.hermes/cache/scratch/gate92c-pre.json`** — do not start a Mac build or `:8020` serve before BOTH exist; the shared Mac build dir (`~/ai/src/radiance-mac`, rsync --delete) and `:8020` are 93's.
- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree.
- **TF :8000 live at `--context 307200` (~316 GiB wired) — never stop or restart it.** Serve only on `:8020`, and **up only for each bench, killed right after** (a resident serve makes TF refuse requests with 503 under memory pressure).
- Quiet rule: `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 at start and end; timestamps in Result.
- Scratch: `/home/don/.hermes/cache/scratch/` (`m90/`, `m91/`, `m92/`), Mac `~/m91/`, `~/mac_battery.py`. Commit early, push early.
