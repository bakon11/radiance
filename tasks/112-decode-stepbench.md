# 112 — decode step-time bench + the next decode lever

**Status:** ready
**Size:** M · **Base:** `mac/metal` @ `5c87c81b` · **Branch:** `night/112-decode-stepbench` · **Mac is FREE now.**
**Deadline: report + push by 11:30 CST.**

## What

110 falsified the additive-launch-floor theory (−266 launches → 0 tok/s). Decode is ~39 tok/s
doc vs TF 94.8 (`docs/plans/decode-parity.md`, `docs/reports/110-decode-launches.md`). The open
question is now **where the decode step's real wall goes, per family**:
`mhc_mix` (86 calls), `gemm_nt_ggml` (282), `moe_gemm_ggml` (80), the logits path, the
draft/verify split.

## How

1. **Measure, don't guess:** `--profile-ops` (now has a `launch` column) on the decode pass at
   T=6 (verify band) and T=36 via `:8020`, plus a direct row bench of the real per-family
   shapes (decode geometry, not prefill): kernel ms vs call count → the true per-family wall.
   (`RADIANCE_LAUNCH_PROBE=1` gives per-pass launches + host wall.)
2. Pick the **single biggest wall** and land **one** lever for it — bench-first, bit-exact or a
   stated deterministic re-baseline. Candidates to check against the numbers: `mhc_mix`
   single-launch/strided batch (86 calls), same-shape `gemm_nt_ggml` grouping (282), the
   `moe_gemm_ggml` decode row (80), draft pass (147 launches).
3. kbench as 110 (rows_ggml 22/22, rec78, rec91c_attn*); fixture for any new kernel name;
   paired quiet battery (same window; TF may be stopped — restore after; `:8020` killed).
4. Report `docs/reports/112-decode-stepbench.md` (the table is the main deliverable even if no
   lever lands) + Result + `MEMORY.md` line; gate; push fork `night/112-decode-stepbench`;
   **no merge**.

## Acceptance

- A per-family decode wall table (ms, calls, ms/call, share) at T=6 for base `5c87c81b`.
- Best-effort lever: at least a benched answer to "what would X buy"; if a lever clears the
  noise, commit it with kbench + paired battery + gate PASS.
- No prefill regression, no drift.

## Constraints

- `:8020` only, killed after; AMD `:8010` untouched; TF stop/restore handle in
  `docs/reports/104-doc-drift.md`; ccache gate env as 103; codeberg 504 → retry push.

**Result:** per-family decode wall at T=6 on 5c87c81b (profile counts × decode-geometry row
bench, same-window step 78.2 ms): `moe_gemm_ggml` 24.03 ms / 80 calls (0.300 ms/call, 30.7 %) and
`gemm_nt_ggml` 23.02 ms / 562 calls / 282 launches (0.041 ms/call, 29.4 %) are the co-biggest
walls; `attn_sparse_sink` 5.62 / 43, `mhc_mix` 4.58 / 86 / 172 launches (0.053 ms/call, split
part_q+fin beats single-launch 0.081), host `embed_lookup_planes` 3.82 / 2, `logits_gemm_ggml`
3.09 / 2 (1.547 ms/call), `moe_gemm_q` 1.53 / 6, indexer 1.56 / 17; 798 calls = 67.2 ms (85.9 %),
remaining 731 glue/tail+sync ≈ 11 ms. Draft/verify split (launch probe): verify 1,188 launches
74.1–86.2 ms, context 11 / 0.5–0.8, drafter 135 / 7.0, advance 0 launches 0.13–0.38 ms. MoE
bench candidates all lost: K-split warp 0.25×, 32-col block 0.70×, per-expert owner 0.46×
(bitdiff 0), 109 tensor 0.51×, m96 count-split/tg ~1.0×; mhc fused slower; gg_mvb slower.
Landed lever: `gg_col_m{2..6}_{bf16,f32}` in `r4d_ds41_ggml_dec.metal` (one thread an output
column, all M rows in registers, gg_dot order), gated in `gg_gemm_m` to `N>=16384 && K<=2560`
(32768×1280 engram_kv) and logits `N>=65536 && K<=5120`: row bench 32768×1280 q6 0.1313→0.0832
(1.58×), q5 0.1430→0.0921 (1.55×), 129280×5120 logits 1.5468→1.2003 (1.29×), −2.65 ms/step
predicted. Paired quiet battery b1/s1 (`:8020` killed, TF parked by 111, daily `:8000` resident,
held 177.73/168.77 GiB, `vllm:num_requests_running` 0 endpoints; pairs 2/3 discarded — LAN
requests): doc 3442.2→3304.3 ms (37.19→38.74 tok/s, −4.01 %), code 2481.8→2398.8 (−3.35 %),
haiku 1140.8→1119.1, 17x23 144.1→142.9, hello 219.1→217.1, 29x37 68.6→68.7; six contents
byte-identical (`390e9825`/`b9744b10`/`78fde286`/`9d9d58b4`/`c2f6cbc4`/`6aa2c7bc`), doc step
78.23→75.10 ms. kbench `~/m112f/snap_slice`: rows_ggml 22/22 (1.824e-6), rec78 40/40 (4.418e-5),
rec91c_attn_m3 56/56 (3.261e-9), rec91c_attn 144/144 (1.161e-4); no new row name/fixture.
Report `docs/reports/112-decode-stepbench.md`; code gate **b9f42d24a8976c8a PASS** on 1a6f0743, report gate **ce96ab96b5a85b35 PASS** on 90002ade;
no merge.
