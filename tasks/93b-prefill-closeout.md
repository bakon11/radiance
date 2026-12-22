# 93b — Prefill close-out: probe the M≥64 kernels, fix the host-embed edge, reconcile the profile table

**Status:** ready
**Size:** M · **Base:** `night/93-prefill-compute-2` @ `95706003` · **Branch:** `night/93b-prefill-closeout` · **Do NOT merge into `mac/metal`**.

## Why

93 passed its gate (`9743df79bd8ed930`, code `d5198ed9`, tip `95706003`: doc 2337 prefill **529.49** tok/s from 254.86, decode 36.50, code 49.48, battery byte-identical) and was **rejected** by the merge reviewer:
`/home/don/llms/research/harbor/.harbor/reviews/2026-12-22T12-11-26-493Z-night-93-prefill-compute-2-1797939485446.json`

The reviewer's points, quoted:

1. **Scope.** "misses every stated acceptance target by roughly 2x: doc 2337 529.49 tok/s vs ≥1,000, long4k 490.81 vs ≥1,100, 11k turn-1 539.63 vs ≥1,000. It also adds `docs/reports/tf-metal-kernel-notes.md` outside the bounded file list and keeps the full Metal-4 NAX attention implementation compiled with dispatch gated by `&& false` despite being listed as tried/reverted."
2. **Would a maintainer merge.** "the new M≥64 paths are not directly kbench-covered. `rows_ggml` is all M=1, `rec91c_attn` is M=1..7, `rec85` is M≤8, and `rec74` rows are M≤16; no fixture exercises the new dense/MoE matmul2d kernels or `mh8`. Only the doc battery outputs and timing runs exercise them, leaving partial N/M tiles and other shapes unchecked. No new selftest kbench fixture was added."
3. **Correctness / edges.** "in `r4d_host_embed_planes`, the pre-scan returns `RAD_E_INVAL` for token ids `>= V` when `voff==0 && world_size<=1`, while the generic path and HIP/libref zero-fill out-of-range ids; it also accepts malformed `x` shapes where `numel(x) % E != 0` and silently truncates `M`. `mh8` uses half-stored q/e4 based only on sample-range evidence from six battery contents, so values outside half's exact range round differently on other models/inputs."
4. **Dishonesty.** "`docs/reports/93-prefill-profile.md` lists `other (<25 ms each) = 130.0` while the raw `prof_final_fams.txt` leaves only 4.2 ms; the table sums to ~4283.7 ms against the claimed 4157.8 ms total, so the 'every claim reproducible' acceptance fails. The same diff's `tf-metal-kernel-notes.md` claims the file has 'zero ... matmul2d hits' after adding them, and 'reverted' NAX attention remains compiled."

**This is a close-out slice: no perf target.** The ≥1,000 bar is moved on to slice 94 — do not chase it here; do not regress the 93 numbers.

## Objective

1. **kbench coverage for the new paths**: fixtures that actually enter the M≥64 dense `matmul2d` (`gemm_nt_ggml` q8/q5/q6) and MoE `matmul2d` (iq2/iq3, expert grid) kernels and `mh8` attention, with partial N/M tiles; commands + results in the Result.
2. **Edge fixes in `r4d_host_embed_planes`**: out-of-range token ids behave like the generic path / HIP / libref (zero-fill, not `RAD_E_INVAL`) — or the difference is proven intended; malformed `x` (numel % E != 0) is rejected, not silently truncated. `mh8` half-stored q/e4: either store f32 or state the condition it holds under in the code comment and the report's risk section.
3. **Profile table reconciles**: `docs/reports/93-prefill-profile.md` numbers must sum to the stated total and match the raw dump (`prof_final_fams.txt`); fix the `other` row and the total (or the raw sum) so the table is reproducible.
4. **Diff hygiene**: no compiled-but-`&& false` code — delete the NAX attention or enable it; `docs/reports/tf-metal-kernel-notes.md` is now in `## Files` (add it there) and its "zero matmul2d hits" statement must be true of the tree it describes (scope it to the pre-93 baseline or update it); no "reverted" item left compiled.
5. Result restated: ≥1000 marked "NOT met — moved to slice 94"; one convention table (column A primary, field second).

## Acceptance

- kbench fixture(s) exercising the new M≥64 dense/MoE matmul2d kernels and `mh8` pass; command + output in Result.
- `r4d_host_embed_planes` edge: out-of-range token id behaviour matches the generic path; malformed x shape rejected; tested.
- `mh8` half-q condition stated (or f32) in code comment + report risk section.
- Profile table sums to its total and to the raw dump; `tf-metal-kernel-notes.md` claim true; no `&& false` dead code.
- No regression: doc 2337 prefill ≥ 529.4, decode ≥ 36.4, code ≥ 49.4; battery six contents byte-identical to `m90_battery.json`.
- kbench exact: rec78 (from 92b — may not be on this branch: then rec74, index 6/6, rows_ggml, attn M=1..7), quoted.
- Every number quiet (`tensorfold:requests_running` 0 at start/end, timestamps); no new unused symbols.
- Harbor gate PASS; branch pushed (`GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh`); `## Result`; one `MEMORY.md` line; **no merge**.

## Files (bounded)

- `libr4d/r4d_ds41_*.metal`, `libr4d/r4d_ds41_*_metal.mm`, `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `libr4d/r4d_plugin.h`, `libr4d/r4d_selftest.cpp`
- `core/**` only if a host-side prefill path needs it (name it in Result)
- `data/kbench_rows/*`, `docs/reports/93-prefill-profile.md`, `docs/reports/tf-metal-kernel-notes.md`, `tasks/93b-prefill-closeout.md`, `tasks/93-prefill-compute-2.md`, `MEMORY.md`

## Ops notes

- **Parent runs the baseline gate** (`/home/don/.hermes/cache/scratch/gate93b-pre.json`) and writes `/home/don/.hermes/cache/scratch/mac_free_93c` after slice 92c frees the Mac — wait for BOTH before your first edit/Mac build; read the gate's `verdict`/`digest` and report the digest.
- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree (shared Mac dir `~/ai/src/radiance-mac`, rsync `--delete`).
- **TF :8000 live at `--context 307200` (~316 GiB wired) — never stop or restart it.** Serve only on `:8020`, up for each bench and killed right after (a resident serve makes TF answer 503 under memory pressure).
- Quiet rule: `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 at start and end; timestamps in Result.
- Scratch: `/home/don/.hermes/cache/scratch/` (`m90/`, `m91/`, `m92/`, `m93/`), Mac `~/m91/`, `~/m93/`, `~/mac_battery.py`. Commit early, push early.
