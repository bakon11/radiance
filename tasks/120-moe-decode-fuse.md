# 120 — MoE decode fusions: `gu_reduce` + `down_reduce_combpost`

**Status:** ready
**Size:** M · **Base:** `mac/metal` @ `52049b15` (116 merged) · **Branch:** `night/120-moe-decode-fuse`
**Deadline: report + push by 18:00 CST.**

## What

After 116 the decode MoE runs the TF-style slot GEMV (`gg_dec_moe_slots_iq2/iq3` in `libr4d/r4d_ds41_ggml_dec.metal`). The 112 step profile still shows the unfused glue around it: 86 `swiglu_clamped`, 43 `moe_scatter` + 43 `moe_gather`, 78 `mhc_post_collapse_rmsnorm` and the eout round trip.
`docs/plans/decode-halving.md` §4 #1 "its two fusions" · §5 draft 2: TF's
- **`gu_reduce`** — split-K reduce + FWHT-128 × sv + clamped SwiGLU × route weight + bf16 round + down prep;
- **`down_reduce_combpost`** — reduce + 8-group top-k tree + shared-expert add + hc post.
Estimate **−3 to −5 ms/step**.

## How

1. Read `docs/plans/decode-halving.md` (§1 TF structuring, §4 #1/#4, §5 draft 2), `docs/reports/116-moe-decode-slots.md`, `docs/reports/112-decode-stepbench.md`. Read the current glue: `swiglu_clamped`, `moe_scatter/gather`, `mhc_post_collapse_rmsnorm`, the slot GEMV's partial buffer + `gg_dec_moe_slots_*` in `libr4d/r4d_ds41_ggml_dec.metal` / `r4d_ds41_ggml_metal.mm` / `r4d_ds41_ggml.inc`, plus wherever the decode path calls them (`arch/deepseek41/`…).
2. Implement the two fusions on the decode slot path, gated to the same sparse decode band as 116 (`T<=6*top_k && T<4*n_expert`); leave other paths (prefill, dense band) working as they are. TF's `fused.metal` claims the glue's bits — try bit-exact; if the order forces drift, state a deterministic re-baseline with max ulp diff.
3. Row bench first on the 116 harness (real T=36 / ne=384 shapes) then integrate; paired battery on `:8020`; kbench; gate PASS; report `docs/reports/120-moe-decode-fuse.md` + Result + `MEMORY.md`; push fork `night/120-moe-decode-fuse`; **no merge**.

## Acceptance

- Row bench: the fusions win (or record + drop); paired battery (doc, code) on `:8020` vs base: no regression + the measured gain; hashes/determinism recorded;
- kbench fixtures pass (quote counts); no prefill regression; gate PASS on the final tip; report + Result present.

## Constraints

- **Mac is yours** (`mac_free_119` exists; no other slice runs). ssh `-i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`. `:8020` only, kill after; **`:8000` daily is LIVE** (Radiance Metal on `52049b15`, pid 42059) — leave it alone; TF parked; AMD `:8010` untouched.
- `deploy/mac/mac-daily.yaml`: keep `api-key-env` commented (no key atm).
- Repo root `/home/don/llms/models/research/radiance-mac` (your worktree `.worktrees/night/120-moe-decode-fuse`). Note 119-dense-decode-chains is pending review on `night/119-dense-decode-chains` (`gg_warr_row` / logits changes) — if mac/metal advances under you, rebase at the end.
- Commit as you go (cuts happen). Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/120-moe-decode-fuse`; Harbor denies `-f` — if non-ff, delete remote branch then push `-u`.
- Gate: `cd <worktree> && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json` (ccache `__FILE__` quirk: rebuild text/quant/recipe test objs with `CCACHE_DISABLE=1`).
- Harness: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.

**Result:** landed TF's `gu_reduce` half as the gated gate_up slot GEMV (`gg_dec_moe_gated_iq2/iq3`
in `libr4d/r4d_ds41_ggml_dec.metal`; op `moe_gemm_ggml_gated`, `M 1..6`, issued in `MoeQ::pass`
when `rows <= 6 && rows*k < 4*ne`, i.e. the 116 sparse decode band, in place of `moe_gemm_ggml`
(gate_up) + `swiglu_clamped`; the grid halves to `ceil(N/2/16)` and each threadgroup dots 16 gate
and the 16 up rows of its slot, rounds both to bf16 and applies the clamped SwiGLU): **bit-exact**
(row bench 0/82944 outputs differ for iq2 and iq3; six battery contents byte-identical to base,
`draft_n`/`draft_n_accepted` 200/88 both sides, no re-pin). Row bench at T=36/ne=384 (6 cnt1 + 15
cnt2): iq2 0.3180 → 0.2889 ms (**1.10×**), iq3 0.3443 → 0.3154 ms (**1.09×**) = **−1.16 ms/step**
predicted (40 trunk calls); paired quiet battery (`~/m120/warm` b1/s1 b2/s2, `:8020` killed, daily
`:8000` idle vq=0, TF q 0/0/0/0): doc 43.25 → 43.39 tok/s (predicted_ms −0.32 %, −9.4 ms over 44
steps = −0.21 ms/step), code −0.24 %, haiku/17x23/hello flat, prefill parity — only the kernel
delta lands because the removed launch was already overlapped. `down_reduce_combpost`
(`gg_dec_down_combpost` + `moe_gather_combpost` row/schema) is landed and bit-exact (0/122880 out,
0/30720 y) but **0.66×** at T=6 (one threadgroup a row = 6 TGs cannot hide the gather's memory
latency) → recorded + dropped, not wired. kbench rows_ggml 22/22, rec78 40/40, rec91c_attn_m3
56/56, rec91c_attn 144/144, rec113_dec256 8/8, rec116_slots 8/8 (worst 7.785e-05). Gate
**`a347ed5a8b3ec42d` PASS** on the rebased tip (first: `bc64cb96af46bae4` on `8c1f86e0`, pre-rebase
onto mac/metal `cafdb79e`); report `docs/reports/120-moe-decode-fuse.md`; no merge.
