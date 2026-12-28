# 167 — decode 70 tok/s: map the serial per-layer chain, one lever (NO-CHANGE)

**Branch:** `night/167-decode-fuse` · **Base:** `main` @ `bc18ec33` (v2.13.0-rc4) · no code change
landed (branch tip = base + docs). Quiet `:8020` base build: doc probe 120 tok greedy × 3 fresh
reps, cache 0: step **45.03 / 45.71 / 45.55 ms** (45.6 med), **59.22 / 59.67 / 58.54 tok/s**
(59.22 med), tok/step 2.667 / 2.727 / 2.667, draft 139/74, 136/75, 137/74, md5
`92257d74` / `53010bc8` / `93ae9b85`.

**Verdict: NO-CHANGE with the map.** Bar ≥ +5 % (~70.5 tok/s projection; +2.2 ms step) missed.
The step is **not** a 19 ms pure launch-drain on top of 25 ms kernels: removing 80 launches + 67
barriers, or cutting dense-GEMV threadgroups 4–8×, changes the step by **≤ 0.3 ms** (below noise).
A fused pair can remove at most one boundary ≈ 4–15 µs × 40 layers = 0.2–0.6 ms (0.5–1.3 %); the
remaining time is kernel work (routed MoE at the memory wall; dense q6_K GEMVs dequant-bound; mhc
fold latency-bound at ~300 GB/s; attn ~8 TFLOPS; drafter 5.4 ms). A 4th trial (fold out-word
pairing, one atomic load per two bf16 columns) measured **−0.34 ms step median (−0.75 %)**, ulp
math change, md5 confounded by adaptive draft-depth — reverted.

## Map (quiet `:8020`, `RADIANCE_LAUNCH_PROBE=1` / `RADIANCE_METAL_CBTIME=1` / `RADIANCE_STEP_TIMING=1`)

Steady decode step (doc 120, step 42–44, `~/m167/out/map.log`):

| phase | launches | enqueue (host) | GPU span (cb-time) | barriers |
|---|---|---|---|---|
| verify pass 0 | **808** | 2.33 ms | **11.77 ms / 259** + **24.38 ms / 520** = 36.15 ms | **665** |
| pass −1 (context/rollback) | 11 | 0.016 ms | ~0.4 ms (`advance mode 6`) | 8 |
| drafter pass 1 | 122 | 5.89 ms | 5.375 ms / 115 | 98 |

pass 0 = **4 cb commits / 44 compute encoders / 41 blits / 3 evrec / 2 waitUntilCompleted**
(the 2 drains are the PLE `embed_lookup_planes` host_join ops; 1 route-count blit per layer ends
the encoder and resets the hazard state). Host encode 2.3 ms = 2.9 µs/launch; `ranks` 2.4 ms
(verify enqueue), `ahead` 2.5 ms (next pass enqueue), `draft` 42.4 ms under probe (verify wait
36.8 + drafter 5.4); quiet step 45.6 = ~41.5 ms GPU busy (verify 36.2 + drafter 5.4, 92 %) + ~4 ms
host/edges. Probe flags add ~2 ms (45.6 quiet vs 47.4–48.4 with probe).

### Longest chain (one standard layer, 17 launches, 14 barriers + hidden slot-list barriers)

From `RADIANCE_HAZ_DUMP=1` (`~/m167/haz.log`; 5 verify blocks × 808 ops + 6 drafter blocks):

```
mhc_post_collapse_rmsnorm_fold  [opaque]  (prev layer's post-MoE fold; resets encoder via route blit)
 → gemm_nt_ggml2_qk256          (q_a + kv_g)              B
 → rmsnorm_bf16                 (q_an)                    B
 → gemm_nt_ggml_rope_qk256      (q_b + rope)              B
 → rmsnorm_rope_roundtrip_store (kv_fs)                   ·  branch, unbarred
 → ds41_attn_sparse_sink_fold   [opaque]                  B  (B before, resets state)
 → gemm_nt_ggml8_qk256          (wo_a, 8 groups)          B
 → gemm_nt_ggml_qk256_gemv      (o_b)                     B
 → mhc_post_collapse_rmsnorm_fold [opaque]                B  (post_a+collapse+norm+mix, DS_FUSE)
 → gemm_nt_f32_bf16             (router)                  B
 → router_scored_topk_f32                                 B
 → moe_scatter_inv_i32                                    B
 → moe_gemm_ggml_gated_dec256   (routed gate_up; slot-list + indirect disps inside)
   ∥ gemm_nt_ggml_gated_qk256   (shared gate_up+swiglu)   ·  branch, unbarred
 → moe_gemm_ggml_dec256         (routed down; slot-list + indirect)  B
   ∥ gemm_nt_ggml_qk256_gemv    (shared down)             ·  branch, unbarred
 → moe_gather_inv_bf16                                    B
 → mhc_post_collapse_rmsnorm_fold [opaque]                B
 [route_report blit → next layer]
```

Every barrier in the skeleton is a true operand clash (rmsnorm←gemm2, rope←rmsnorm,
attn_fold→opaque, ggml8←opaque, gemv←ggml8, fold←opaque, f32←opaque, topk←f32, scatter←topk,
gated←scatter, down←gated, gather←down, fold←opaque). Only the 3 branch ops are unbarred;
`mhc_mix` (opaque, 3 early layers) and the opaque rows add no false pair to free (the only false
clash is o_b←mhc_mix in those 3 layers = 3 barriers). The 122 opaque ops/pass are
`mhc_post_collapse_rmsnorm_fold` 77, `ds41_attn_sparse_sink_fold` 40, `mhc_mix` 3,
`dflash_couple_propose` 1, `mhc_post_collapse_rmsnorm` 1.

Per-pass launches (808; family counts from the probe dump, overlap by layer type — not a closed sum): 77 fold, **69 `gemm_nt_ggml_qk256_gemv`** (o_b 40 + shared down 27 +
engram 2), 44 rmsnorm, 43 `gemm_nt_f32` (router 40 + 3), 40 each of gemm_nt_ggml2,
gemm_nt_ggml_rope, rmsnorm_rope_roundtrip_store, attn_sparse_sink_fold, gemm_nt_ggml8,
router_scored_topk, moe_scatter_inv, moe_gemm_ggml_gated_dec256, moe_gemm_ggml_dec256,
moe_gather_inv; plus 148 non-skeleton ops: 26 `gemm_nt_ggml_qk32_gemv` + 13 `swiglu_clamped`
(13 layers with unfused q8_0 shared expert), 8 index layers (`ds41_index_score` ×8,
`ds41_index_topk` ×8 + candidates 1), 2 PLE layers (rope_rows, entry_store, qsa, softmax_pool,
mhc_contract, cast ≈ 11 each), 3 early `mhc_mix` layers, tail (logits, rowtopk, gather_rows,
token_map, dflash couple) and 13 `gemm_bf16_nt`.

Family times (profile positive sums, whole step; 164 band consistent): `moe_gemm_ggml_gated`
**6.88 ms** (40 calls, ~170 µs, iq2/iq3 experts at ~800 GB/s ≈ memory wall), `moe_gemm_ggml`
**3.28** (40, ~82 µs), `mhc_post_collapse_rmsnorm_fold` **2.13** (77, ~27.6 µs, ~300 GB/s
effective: 4 rows re-read the same 1.97 MB f32 `fn` weight), `gemm_nt_ggml_rope` **1.98** (40,
~700 GB/s q6_K dequant-bound), `attn_sparse_sink_fold` **1.79** (43, ~8 TFLOPS), `logits_gemm_ggml`
**1.68** (2, 543 MB each @ 645 GB/s), `moe_gemm_q` (drafter) **1.57** (6, ~340 GB/s), dense
`gemm_nt_ggml` positive ~1.6 + `gemm_nt_ggml8` ~1.1, `gemm_nt_ggml_gated` 0.60 (27),
`index_topk` 0.51 (8). Profile event pairs give ≥ 26 ms of positive device time; negative event
artifacts (~−13 ms) hide the small kernels, so the real kernel sum is ~30 ms of the 41.5 ms GPU
span; the rest is big-grid dispatch/tail latency (the 162 microbench 19.5 µs/dispatch is per
**dispatch**, not removed by fusing small ops in the same grid).

## Lever trials (paired quiet `:8020`, same build per row, doc 120 tok greedy × 3 fresh reps, cache 0)

Each trial was compiled, A/B'd with its rollback env flag and then reverted; the three
bit-identical trials kept the same md5 pair every rep (`92257d74` / `53010bc8` / `93ae9b85`).

| # | lever (rollback flag) | step ms off → on (reps) | verdict |
|---|---|---|---|
| 1 | drop slot-list + indirect GEMV: `RADIANCE_MOE_SLOTS=0` (grid.y slot kernel; probe 808 → 808 launches, barriers 665 → **598**) | 45.10/45.86/45.74 → 45.43/46.12/45.89 | **+0.26 ms slower** (med); md5 identical |
| 2 | fold slot-list launch into the MoE GEMV grid.z = slots with in-kernel `off[]` binary search (`gg_dec_moe_slgk_*`, probe **808 → 728 launches**, 665 → 598 barriers) | 45.18/45.86/45.69 → 45.51/46.18/46.02 | **+0.33 ms slower**; removing 80 launches + 67 barriers worth ≈ the scan's ~4 µs/call; md5 identical |
| 3 | dense GEMV warp batching: W=4/8 columns per TG (`gg_warrw_m*`, `gg_g8w_m*`; logits grid 129280 → 16160, gemm_nt_ggml 5120 → 1280, ggml8 8192 → 1024, ggml2 1792 → 224) | 45.09/45.76/45.57 → 45.21/45.90/45.70 | **+0.13 ms slower**; threadgroup count is not the cost; md5 identical |
| 4 | `ds_pcn_mix_qfwp` fold: one 32-bit atomic out load per two bf16 columns (out atomics 1.06M → 266k/call; `RADIANCE_MHC_FOLD_P2=0`) | 44.99/45.74/45.53 → 44.79/45.19/45.46 (−0.44/−1.20/−0.15 % per rep) | **−0.34 ms med (−0.75 %)**, but a few-ulp math change; md5 differ per arm and even the same off build shifts rep1 md5 (`79b4d28e` 131 drafts vs `92257d74` 139 drafts) — adaptive draft-depth race |

Trials 1–3 falsify "small launches/barriers are the drain": cost per removed small launch+barrier
is ≈ its 4 µs kernel + boundary, so fusing one adjacent pair saves ~0.2–0.6 ms/step (0.5–1.3 %),
not 2.2 ms. Trial 4 confirms the fold's 1.06M atomic loads are not its bottleneck either (the
4× `fn` re-read and the 4-TG pc phase are); a row-shared split-K fold is the next attempt
(expect ~1 ms, still short of +5 % alone).

**Next +5 % candidates (all kernel work, not launches):** (a) row-shared `mhc_post_collapse_rmsnorm_fold`
(4 rows share one `fn` read: 608 → 152 MB/step) ~0.9–1.2 ms; (b) attention decode tile
(1.79 ms @ ~8 TFLOPS for 0.34 GFLOP/call) ~0.8 ms; (c) drafter `moe_gemm_q` (1.57 ms @
~340 GB/s) ~0.7 ms; (d) overlap the 2 PLE host gather drains (`embed_lookup_planes` 2×0.9 ms
host, forces 2 syncs/pass) — engine pipeline change.

## Verification

- Quiet `:8020` final base build (doc 120 tok greedy, 3 fresh reps, cache 0, `~/m167/out_base`):
  step 45.03/45.71/45.55 ms, tok/s 59.22/59.67/58.54, tok/step 2.667/2.727/2.667, md5
  `92257d74`/`53010bc8`/`93ae9b85`, draft 139/74, 136/75, 137/74; prompt 1190.8/1161.8/1059.1 ms.
- Quality smoke (`~/m167/smoke167.py`, final base build): 4 doc prompts coherent (KV cache,
  quantization bullets, prefix caching, MoE router one-liner) + image "Red"; caps chat/tools/
  reasoning/grammar/image/logprobs.
- No kernel / MSL / math / engine / config change → kbench floors untouched, no rec167 fixture.
- Rollback: none needed (code reverted to base). Trial-only knobs from the reverted patches
  (`RADIANCE_MHC_FOLD_P2`, `gg_dec_moe_slgk_*`, `gg_warrw`) do **not** exist in the tree at base
  `bc18ec33`; the flags above are only mentioned as what the trials toggled.
- Artifacts `~/m167/` (`out/map.log`, `haz.log`, `out_msab`, `out_scan2`, `out_w`, `out_p2`,
  `out_base`, `smoke167.log`); `:8020` killed, daily `:8000` left down, `:8010` untouched.
- Gate: **2def1f0ab6bbc63e PASS** on `cf26d067` (build-host 198 tests / 2 skipped after the ccache
  `__FILE__` trap rebuilt text/quant/recipe/trigger `.o` with `CCACHE_DISABLE=1`, build-mac 5.2 s,
  smoke-mac ok; docs-only follow-up `dc06f4dc` re-gated **c33450495aa8320b PASS**; final code tip `979552cf` gated
  **259c4d00761bd260 PASS**. Review repair `17e95a91` + `85489565` (MEMORY.md restore + wording, docs only): merged
  `f85491f3` gated **f6d2ea8b1b7435d1 PASS**, and merged main `4a58cfb7` (with 168) gated
  **426b459eaf01686f PASS** — identical 167 code in both.
