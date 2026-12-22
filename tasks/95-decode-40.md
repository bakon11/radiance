# 95 — Decode ≥ 40 (spec-ON verify step: MoE GEMV, dense GEMV, host embed, glue)

**Status:** in progress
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
