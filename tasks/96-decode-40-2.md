# 96 — Decode ≥ 40, II: glue fusion, MoE decode GEMV, host embed

**Status:** merged — review **merge** (`2026-12-22T22-55-49-692Z-night-96-decode-40-2-1797978905385.json`); `mac/metal` fast-forward to `3ed0e4ad`; tip gate `5dd4561352faa697` PASS (on `3ed0e4ad`); quiet `bat96u`: prefill 589.62 / decode 38.98 / code 52.33 (floors met; stretch 40/54 missed).
**Size:** M–L · **Base:** `mac/metal` @ `86361ca0` (95 merged: `b5b3e673`, tip gate `45255581a15d530e` PASS; base tree gated — no new pre-gate) · **Branch:** `night/96-decode-40-2` · **Do NOT merge into `mac/metal`**.

## Where we stand (merged, quiet)

- `bat95`: doc 2337 prefill **589.18**, doc decode (spec ON) **38.96** (128 tokens), code 128 **52.34**; six contents byte-identical to `m90_battery.json`; `already held` 179.56 GiB.
- **Decode ≥ 40 is 1.04 tok/s (2.7%, ~0.66 ms/token) away.** This is a **Stretch** target now, not an acceptance demand — floors met → merge.
- Verify-step profile after 95 (`docs/reports/95-decode-profile.md` §Profile before/after, q=6 spec-ON, ctx 2337; **positive-row total 53.22 ms / 1048 calls**, quiet-state 54.61 ms): `moe_gemm_ggml` **20.02 ms** (80 calls), `gemm_nt_ggml` **8.05** (562), `attn_sparse_sink` 5.75 (40), `embed_lookup_planes` host **3.81** (2), `logits_gemm_ggml` 2.88 (2), `moe_gemm_q` 1.90 (6), `row_topk` 0.31, `gemm_nt` 0.40 (63), `mhc_post_collapse_rmsnorm` 0.50 (78), `moe_scatter` 0.50 (40), `index_candidates` 0.47, `index_topk` 0.42 (8), `gemm_nt_f32` 0.28 (43), `stream_gate_add` 0.29 (2), … ≈1,000 tiny calls in the tail.
- **Do not repeat 95's reverted attempts** (all lost exactness or were slower): MoE iq2 hoisted-scale `gg_dot_iq2_fast`, MoE iq3 typed `gg_dot<6>`, attention `mh2`, paired-row dense GEMV `gg_warr_pair`, `num-speculative-tokens: 7` (drafter block_size 5 refuses).
- TF decode reference: `~/ai/tools/TensorFold-src/zig/kernels/metal/deepseek_v41/tfq6_dec_merged.metal`, `tfq6_dec_1sg.metal` (ultra-lean `cnt==1` gate/up path, per-expert-count specialisation instead of one uniform verify kernel), `tfq6_dec_split.metal`, `fused.metal` («split or fuse the phase-1 glue launches, each keeping the glue's bits exactly»), `glue_tmp.metal`. Notes: `docs/reports/tf-metal-kernel-notes.md`.

## What

1. **Fresh profile** of this tree (91c/95 method: `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, doc 2337, `max_tokens 4`, spec ON, `:8020` only) — table before/after in the report (update `docs/reports/95-decode-profile.md` or add `96-…`).
2. **Attack, exact-only — pick by measured share, time-box each candidate to a small `.metal`/`.mm` row bench before any full rebuild+battery (max 2 candidates per family):**
   - **Glue fusion / launch-count (TF `fused.metal`)**: the verify step is ~1048 calls for 53 ms — fuse or merge the phase-1 glue launches keeping bits (e.g. `gemm_nt_ggml`'s 562 small calls, `mhc_post_collapse_rmsnorm` 78×, `moe_scatter` 40×, `index_*` 9×). A host-side launch-count / dispatch cost measurement first.
   - **MoE decode GEMV** (`moe_gemm_ggml` 20 ms, 80 calls): per-expert-count specialisation (TF `cnt==1`) or split-K for the verify step's tiny per-expert row counts — exactness is the bar (95's ulp drifts came from fast-math reassociation; keep f32 accumulation order).
   - **`embed_lookup_planes` host 3.81 ms for 2 calls** in the verify step (93 threaded the prefill host embed 962→75 ms): thread/vectorize the decode-side host embed or avoid the copy.
   - `attn_sparse_sink` 5.75, `logits_gemm_ggml` 2.88 only if a cheap exact win shows up.
3. **Harbor**: commit early, push `fork HEAD`; **final gate PASS on the final commit and cite that digest in `## Result`** (if a doc-only pointer commit follows, gate it too and name both); one `MEMORY.md` line; diff inside `## Files`; no merge.

## Acceptance (floors — all met → merge)

- Six battery contents **byte-identical** to `m90_battery.json` (quiet row: TF `requests_running` 0 at start/end, UTC timestamps, `:8020` killed after).
- kbench unchanged: `rows_ggml` 22/22, `rec78` 40/40, `rec91c_attn_m3` 56/56, `rec91c_attn` 144/144, `rec74` 29/30 (pre-existing hc=8) + `--op index` 10/10, `rec93b_prefill` 16/16; a new kernel path needs a kbench row + fixture entry (manifest pattern `data/kbench_rows/rec93b_prefill.md`).
- No regression: quiet doc prefill ≥ 589.0, doc decode ≥ 38.9, code ≥ 52.3 (same serve state; quote `already held`/`elastic` from the serve log; if `already held` is high because TF's pinned residency has not unwound, say so — 95 found it is TF's pin, not file cache).
- Profile before/after table committed; every claim tied to a command / JSON.

## Stretch (not acceptance)

- doc decode **≥ 40.0**, code **≥ 54.0**.

## Constraints

- Mac: TF `:8000` live at `--context 307200` — never stop/restart; `:8020` per bench/battery only, killed right after; quiet check `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 before/after. AMD daily `:8010` may be up/down — leave it alone.
- Mac build: `scripts/mac/mac-build.sh` (shared `~/ai/src/radiance-mac`, rsync `--delete`, preserves mtimes — a reverted file keeps its old mtime → stale object → if a link error names an unexpected symbol, `rm -rf ~/ai/src/radiance-mac/build` and rebuild).
- Battery: Mac `~/mac_battery.py`; previous JSONs host `~/.hermes/cache/scratch/m95/`, Mac `~/m95/`; new artifacts → host `m96/` and Mac `~/m96/`. Column A `predicted_n/predicted_ms` primary.
- Engine changes stay general (any model / TP world); no special-casing to this lab.
- Host `runtime_test` flake (`a_long_host_gather... CHECK(g_cold_rows_in)`): rerun the gate once before investigating.

## Files

- `libr4d/r4d_ds41_ggml_metal_rows.cpp`, `core/runtime/rowprefetch.cpp`
- `libr4d/r4d_ds41_moe.metal`, `libr4d/r4d_ds41_moe_metal.mm`, `libr4d/r4d_ds41_attn.metal` (only if touched)
- `libr4d/r4d_plugin.h` (if new helper signatures)
- `data/kbench_rows/` (fixture + manifest if a new kernel path is entered)
- `docs/reports/95-decode-profile.md` or `docs/reports/96-decode-profile-2.md`, `tasks/96-decode-40-2.md`, `MEMORY.md`

## Result

Kept, exact (six battery contents byte-identical to `m90_battery.json`):

- `libr4d/r4d_ds41_ggml_metal_rows.cpp` — decode-side host embed (`M < 512`) runs
  `min(M, 8)` threads instead of 1, overlapping the per-row mapped page faults (93 did the
  same for `M ≥ 512`).
- `core/runtime/rowprefetch.cpp` — inline `row_prefetch()` (≤ 1024 hints) collects its
  merged page runs and issues `MADV_WILLNEED` from 4 threads when there are ≥ 64 runs;
  Darwin madvise ~3 µs a run, 240-run verify gather 0.69 → 0.29–0.34 ms (standalone
  `madvtest3`, 285 GB container).

Profile (q=6 verify step, 1593 calls, `prof_before`/`prof_after`/`prof_final`): host
`embed_lookup_planes` 3.03 → 2.63 → 1.92 ms; other op rows and the op-sum
(28.98 / 28.14 / 28.53 ms) within profile sync noise ±0.3–0.5 ms. Table and method:
`docs/reports/96-decode-profile-2.md`.

Tried, not shipped: MoE iq2/iq3 decode GEMV with the grid table staged in threadgroup
memory (`tpt 256`; `diff=0` everywhere; iq2 gate_up 0.310 vs 0.318 ms, iq3 0.316 vs
0.330 ms, slower on down K=2304) — a new Metal kernel name would need a kbench fixture for
~0.2 ms/step. 95's reverted attempts not repeated. Host launch cost measured
(`lbench.mm`): 8.2 µs a launch in one command buffer (CPU encode 0.16 µs), so glue/launch
count (~1,300 launches/step) is the remaining lever and needs real op fusion.

Quiet acceptance row `bat96u` (Mac `~/m96/bat96u.json`, host `m96/`; TF `requests_running`
0 pre/mid/post and sampled max 0; UTC 2026-12-22T22:19:09Z→22:19:22Z; `:8020` killed after;
no warmup): serve log `already held 338.29 GiB` / `elastic 146.53 GiB` (TF's own pinned
residency, `pinned_memory_bytes 322631465800`; `inactive_pages=10619003` ≈ 170 GiB page
cache warm). Column A (`predicted_n/predicted_ms`): doc prefill
`2337 / 3963.5381 ms = 589.62 tok/s` (≥ 589.0 ✅), doc decode
`128 / 3284.0419 ms = 38.98 n/ms` (≥ 38.9 ✅; 40.0 ✗), code
`128 / 2445.8031 ms = 52.33 n/ms` (≥ 52.3 ✅; 54.0 ✗); draft doc 205/88 = 94 baseline;
six contents byte-identical to `m90_battery.json`. Low-held rows in the same session
(held 179.1–179.4 GiB, elastic 305.4–305.7) read prefill 587.1–588.5 / decode
38.94–39.05 / code 52.27–52.42; a base-tree A/B at the same state (`base96a`, held 179.36)
read 589.30 / 38.96 / 52.32, so prefill is ±0.3 % run noise and its path is untouched.

kbench unchanged: `rows_ggml` 22/22 (1.824e-6), `rec78` 40/40 (4.418e-5),
`rec91c_attn_m3` 56/56 (3.261e-9), `rec91c_attn` 144/144 (4.507e-5), `rec74` 29/30
(2.520e-3, pre-existing `mhc_mix` hc=8), `rec74 --op index` 10/10, `rec93b_prefill` 16/16
(1.008e-3); no new kernel name.

Harbor: code/report commit `2ce96f10` gate **`70d9cc3bb5d43abf` PASS** (build-host,
build-mac, smoke-mac all passed, `m96/gateA.json`); doc commit `68c6b505` gate
**`4723c3f69958731f` PASS** (`m96/gateB.json`; build-host, build-mac, smoke-mac all
passed). No merge into `mac/metal`.
