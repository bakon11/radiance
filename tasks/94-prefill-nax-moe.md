# 94 — Prefill compute III: NAX int8/bf16 matmul2d MoE (target ≥ 1000 tok/s doc prefill)

**Status:** in progress
**Size:** L · **Base:** `mac/metal` @ `c026183d` (93→93c merged; merge commit `fdc32e59`, gate `a16de376b0c71280`) · **Branch:** `night/94-prefill-nax-moe` · **Do NOT merge into `mac/metal`**.

## Where we stand (merged, quiet)

- `mac/metal` `fdc32e59` / `c026183d`: doc 2337 **prefill 530.38 tok/s**, doc decode **36.73**, code 128 **49.88** (`bat93d4`, quiet 0/0/0, six contents byte-identical to `m90_battery.json`).
- TensorFold `:8000` on the same Mac: **981 prefill / 81.6 decode** → Radiance is still ~1.85× behind on prefill, ~2.2× on decode.
- 93 profile (`docs/reports/93-prefill-profile.md`, doc 2337, 4157.8 ms profiled): `moe_gemm_ggml` **1414 ms (34%)** (iq2/iq3, half matmul2d 64×128×32 expert-grid), `gemm_nt_ggml` 893 ms (21%) (dense q8_0/q5_K/q6_K half matmul2d **with dense hi+lo compensation**), `attn_sparse_sink` 875 ms (21%) (scalar mh8), `gemm_nt` 180, `moe_scatter` 138, `gemm_nt_f32` 127, `index_score` 119, `index_topk` 116, host embed 75+72, `mhc_mix` 70.
- The TF recipe (read-only reference, cite files): `~/ai/tools/TensorFold-src/zig/kernels/metal/deepseek_v41/tfq6_pf_nax.metal` — decode weights on the fly into an int8 threadgroup tile, quantize activations per **128-column** block to int8 + a per-row float scale (`tfq6_pf_quant128_i8_su`), `matmul2d(32,128,128)` int8×int8→int32 with `execution_simdgroups<8>`, 256 threads, threadgroup A 64×128 (+ 2×32-row views) and B 128×128 union'd with an int32 32×128 accumulator, then apply the block scale + `su` + routing weight after the int32 sum. Notes: `docs/reports/tf-metal-kernel-notes.md` §"Why this matters for Radiance" (the scale-granularity trap, Path A vs Path B).

## What

1. **NAX MoE prefill kernel** for `moe_gemm_ggml` (iq2_xxs / iq3_xxs expert gate_up + down): the dominant family (1414 ms). Try the TF int8×int8→int32 recipe on our GGUF blocks: GGUF's iq2/iq3 blocks carry 256-value superblock scales and their own 8-bit grids — one int32 MMA sum allows one float scale per 128-wide K block, so either re-quantise per 128 into the threadgroup tile (measure what that does to exactness) or fold the block scale into the tile. Keep the current half matmul2d kernel as fallback for shapes the new path doesn't serve.
2. **If int8 cannot be bit-exact:** prototype **Path A bf16×bf16→fp32 `matmul2d`** for MoE (and for dense — the dense path currently costs 2 half MMAs for hi+lo, 893 ms; a bf16 path could replace that) and measure both speed and exactness. Report numbers either way; land only what keeps the battery byte-identical.
3. **Attention (optional, only if cheap and exact):** 93 tried a Metal 4 tensor attention (2.4× faster in the row bench) and removed it because its reduction order changed the doc-2337 battery text. If an exact reduction order exists, retry; if not, leave the scalar mh8 and say so.
4. **Acceptance:**
   - Exactness: battery six contents **byte-identical** to `m90_battery.json`; kbench rows unchanged (`rows_ggml` 22/22, `rec78` 40/40, `rec91c_attn` 144/144 + `m3` 56/56, `rec74` 29/30 + index 10/10 pre-existing hc=8, `rec93b_prefill` 16/16); new kernels covered by kbench rows (add a fixture/manifest if new kernels are entered — see `data/kbench_rows/rec93b_prefill.md` for the manifest pattern).
   - No regression: doc prefill ≥ 530.4, decode ≥ 36.4, code ≥ 49.4 — quiet row (TF `requests_running` 0 at start/end, UTC timestamps). **Memory state: the serve must start `already held` ≤ ~200 GiB** (do the 92c/93c 220 GiB anonymous-touch demote if it starts at 300+; it may take 2–3 passes; quote the serve-log `already held`/`elastic` lines).
   - **Target: doc 2337 prefill ≥ 1000 tok/s, long4k ≥ 1100, 11k ≥ 1000.** Restate honestly what is met.
   - **Decode ≥ 40 is NOT in this slice** (opened as slice 95 next, so this slice spends the Mac budget on the NAX path); do not regress decode here.
5. Report the profile before/after (same method as 93's `prof_final.log`: config with `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, doc prompt `max_tokens=1`), and the per-kernel bench (e.g. a row bench like `m93/test_attn_nax` style if useful).

## Constraints

- Mac: TF `:8000` live at `--context 307200` — never stop/restart; `:8020` only for each bench/battery and killed right after; quiet check `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 at start and end; the AMD daily `:8010` may be up or down (someone else's study) — leave it alone.
- Mac build: `scripts/mac/mac-build.sh` (shared `~/ai/src/radiance-mac`, rsync `--delete`, preserves mtimes). **Trap:** when a file's content reverts to an older revision its mtime goes back and `make` keeps the stale object — if a link error names a symbol you didn't expect, `rm -rf ~/ai/src/radiance-mac/build` and rebuild.
- Engine changes stay general (any model / TP world); no special-casing to this lab.
- Harbor flow: commit early and push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push fork HEAD` (never a `-f` token); final Harbor gate PASS on the final commit; `## Result` tied to commands/JSON; one `MEMORY.md` line; diff within `## Files`; no merge. If the host `runtime_test` flake fails a gate (`a_long_host_gather... CHECK(g_cold_rows_in)`), rerun the gate once before investigating.

## Files

- `libr4d/r4d_ds41_ggml.metal`, `libr4d/r4d_ds41_ggml_metal.mm` (new kernel + dispatch), `libr4d/r4d_plugin.h` (if new helper signatures)
- `data/kbench_rows/` (fixture + manifest if a new kernel path is entered)
- `docs/reports/94-prefill-nax-profile.md` (new report: profile before/after, kernel bench, exactness numbers)
- `tasks/94-prefill-nax-moe.md`
