# 95 — Decode ≥ 40 (spec-ON verify step: MoE GEMV, dense GEMV, host embed, glue)

**Status:** merged — review **merge** (`2026-12-22T21-12-19-282Z-night-95-decode-40-1797973626916.json`), `mac/metal` fast-forward to `b5b3e673`; tip gate `45255581a15d530e` PASS (on `b5b3e673`); quiet row doc prefill 589.2 / decode 38.96 / code 52.34 (floors met; targets 40/54 missed).
**Size:** M–L · **Base:** `mac/metal` @ `1f585310` (94 merged: `1a6b79bc`, gates `cf93a06ef39dec2c` / `e34ea3a42d8ee3be`) · **Branch:** `night/95-decode-40` · **Do NOT merge into `mac/metal`**.

## Where we stand (merged, quiet)

- `bat94final`: doc 2337 prefill **563.5**, doc decode (spec ON) **38.27** (128 / 3344.4762 ms), code 128 **52.07** (`already held` 160.28 GiB, TF quiet 0/0/0, six contents byte-identical).
- **Target: doc 2337 decode ≥ 40.0 tok/s** (needs ≈ +4.5% / ~1.2 ms per token), code ≥ 54.
- Decode profile (91c, `docs/reports/91c-decode-profile.md` §(b), q=6 verify step at ctx 2337, 54.70 ms positive-sum — re-profile the current tree first, the numbers moved in 92/94): `moe_gemm_ggml` **19.92 ms** (80 calls), `gemm_nt_ggml` **9.20 ms** (562 calls), `attn_sparse_sink` 6.97, **`embed_lookup_planes` 6.84 ms (2 calls, host)**, `logits_gemm_ggml` 2.88, `mhc_mix` 2.57, `moe_gemm_q` 1.97, `row_topk` 1.28, `moe_scatter` 0.51, `index_*` 0.86, `mhc_post_collapse_rmsnorm` 0.46, the rest ≤0.5 ms each (many small glue ops; 1593 calls).
- TF's decode kernels (read-only reference, `~/ai/tools/TensorFold-src/zig/kernels/metal/deepseek_v41/`): `tfq6_dec_merged.metal` / `tfq6_dec_1sg.metal` / `tfq6_dec_split.metal` — merged split-K decode GEMV **specialised per expert count (`cnt==1` ultra-lean gate/up path)** instead of one uniform verify kernel; `fused.metal` fuses the phase-1 glue launches keeping exact bits; `mv_mma.metal` claims bit-equality with the scalar matvec. Notes: `docs/reports/tf-metal-kernel-notes.md`.

## What

1. **Fresh decode profile** of this tree (doc 2337, q=6 spec-ON verify step, `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, apples-to-apples delta as in 91c §(b)) → `docs/reports/95-decode-profile.md` table before/after.
2. **Attack the top families by measured share, exact-only:**
   - `moe_gemm_ggml` decode GEMV (iq2_xxs/iq3_xxs, ~20 ms): expert-count specialisation (TF `cnt==1` pattern) and/or better tile/split-K; the verify step's per-expert row counts are tiny (q=6) — a specialised path for 1-row experts is the TF lever.
   - `gemm_nt_ggml` 562 small dense GEMV calls (~9 ms): cheaper per-call setup / merged launches (TF `fused.metal` idea), or a batched small-M dense GEMV.
   - `embed_lookup_planes` host 6.84 ms for 2 calls in the verify step: host-side embed row copies — check whether the decode/verify-step host path copies tables per step (93's threaded host embed helped prefill 962→75 ms); make it threaded/avoid copies.
   - `attn_sparse_sink` 6.97 (decode q=6), `logits_gemm_ggml` 2.88, `mhc_mix` 2.57: only if a cheap exact win is visible.
3. **Acceptance:**
   - Exactness: battery six contents **byte-identical** to `m90_battery.json`; kbench unchanged (`rows_ggml` 22/22, `rec78` 40/40, `rec91c_attn` 144/144 + `m3` 56/56, `rec74` 29/30 + index 10/10, `rec93b_prefill` 16/16); new kernels get a kbench row + fixture entry (manifest pattern: `data/kbench_rows/rec93b_prefill.md`).
   - No regression: doc prefill ≥ 563.5, decode ≥ 38.2, code ≥ 52.0 — quiet row, TF `requests_running` 0 at start/end, UTC timestamps, serve `already held` ≤ ~200 GiB (do the 220 GiB anonymous-touch demote if needed — 92c/93c/94 precedent; pass count varies, quote the serve-log `already held`/`elastic` lines).
   - **Target: doc 2337 decode ≥ 40.0 tok/s, code 128 ≥ 54.0.** Restate honestly what is met.
4. Report: profile before/after + kernel-row bench for any new kernel (fake row with real shapes like 94's `~/m94/mb.mm` style).

## Constraints

- Mac: TF `:8000` live at `--context 307200` — never stop/restart; `:8020` per bench/battery only, killed right after; quiet check `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 before/after. AMD daily `:8010` may be up or down — leave it alone.
- Mac build: `scripts/mac/mac-build.sh`; trap: a file reverted to an older revision keeps its old mtime → stale object → if a link error names an unexpected symbol, `rm -rf ~/ai/src/radiance-mac/build` and rebuild.
- Engine changes stay general (any model / TP world); no special-casing to this lab.
- Harbor flow: commit early and push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push fork HEAD`; final Harbor gate PASS on the final commit (cite its digest in `## Result`); one `MEMORY.md` line; diff within `## Files`; no merge. If the host `runtime_test` flake hits a gate (`a_long_host_gather... CHECK(g_cold_rows_in)`), rerun the gate once first.

## Files

- `libr4d/r4d_ds41_ggml.metal`, `libr4d/r4d_ds41_ggml_metal.mm` (+ `libr4d/r4d_ds41_moe.metal` / `_metal.mm` if MoE decode lives there), `libr4d/r4d_ds41_attn*.metal` only if attention is touched
- `libr4d/r4d_plugin.h` (if new helper signatures)
- `data/kbench_rows/` (fixture + manifest if a new kernel path is entered)
- `docs/reports/95-decode-profile.md`, `tasks/95-decode-40.md`, `MEMORY.md`

## Result

Kept exact changes (six battery contents byte-identical to `m90_battery.json`):
`libr4d/r4d_ds41_ggml.metal` + `_metal.mm` drop the 92b f32 scratch pass and run the existing
`gg_moe_bf16` on the bf16 activation directly (−90 lines; no new kernel name/row);
`libr4d/r4d_ds41_moe.metal` + `_metal.mm` `row_topk` 1024-thread warp/threadgroup reduce
(profile 1.28→0.31 ms); `libr4d/r4d_ds41_attn.metal` mh4 output-pass fold + aligned `float4`
`sp` reads (profile 6.85→5.72 ms); `libr4d/r4d_ds41_ggml_metal_rows.cpp` host embed fast loop.
Tried/reverted (exact-only): MoE iq2 hoisted-scale kernel (33/165888 outputs differed → doc
text drift), MoE iq3 typed kernel (same), attention mh2 (slower), paired-row dense GEMV
(inexact), `num-speculative-tokens: 7` (drafter block_size 5 refuses). Profile table and
details: `docs/reports/95-decode-profile.md`.

Quiet row `bat95` (Mac `~/m95/b9.json`, host `m95/b9.json`; TF `requests_running` 0 at
start/mid/end and sampled max 0; UTC 2026-12-22T20:49:38Z→20:49:50Z; `:8020` killed after;
no warmup): serve log `already held 179.56 GiB` / `elastic 305.26 GiB`; six contents
byte-identical to `m90_battery.json`. Column A (`predicted_n/predicted_ms`): doc prefill
`2337 / 3966.5676 ms = 589.18 tok/s` (≥563.5 ✅), doc decode `128 / 3285.3603 ms = 38.96 n/ms`
(≥38.2 ✅; target 40.0 ❌), code `128 / 2445.6329 ms = 52.34 n/ms` (≥52.0 ✅; target 54.0 ❌).
Draft counts equal the 94 baseline (doc 205/88, code 160/96). Floors met; targets missed.

kbench on the final Mac build (`~/m95/kbench_fast.log`, `kbench_full.log`, `kbench_attn.log`):
`rows_ggml` 22/22 (1.824e-6), `rec78` 40/40 (4.418e-5), `rec91c_attn_m3` 56/56 (3.261e-9),
`rec91c_attn` 144/144 (4.507e-5), `rec74` 29/30 (2.520e-3, pre-existing `mhc_mix` hc=8),
`rec74 --op index` 10/10, `rec93b_prefill` 16/16 (1.008e-3). No new kernel name → no fixture
change; standalone old-vs-new `row_topk` kernel check on 5 rows × 129280 columns (ties, ±inf,
NaN) = 0 differing (value,id) pairs.

Harbor: pre-gate `gate95-pre` PASS `fb32831cc010ba40`; code/report commit `437cbe4e` gate
**`6a2dd1bbcec5298f` PASS** (build-host, build-mac, smoke-mac all passed, `m95/gateA.json`);
doc commit `505a1f6f` gate **`a87b864f454c45fa` PASS** (`m95/gateB.json`; build-host,
build-mac, smoke-mac all passed). No merge into `mac/metal`.
