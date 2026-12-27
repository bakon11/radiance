# Slice 91c decode-step profile (Radiance→Mac Metal)

Recorded 2026-12-21 on the Mac quiet box, doc prompt 2337 tokens, max_tokens 4,
`deploy/mac/mac-daily.yaml` plus `profile-ops: true` and `RADIANCE_PROFILE_EVERY=1`
(Mac `~` = `/Users/hlabs1`). Positional keys: `calls`, `total ms`, `us/call`,
`site`, `join us`, `wait us`, `op / geometry`. Rows are aggregated by op name
(the dump itself prints one row per geometry / weight name).

## Raw dumps on disk

- Mac: `~/m91/c91c_specoff_prof_r2.log`, `~/m91/c91c_specon_prof_r2.log` (91b reference: `~/m91/b91e_prof.log`).
- Host: `/home/don/.hermes/cache/scratch/m91c/c91c_specoff_prof_r2.log`, `/home/don/.hermes/cache/scratch/m91c/c91c_specon_prof_r2.log` (91b reference: `/home/don/.hermes/cache/scratch/m91c/b91e_prof.log`).

Dumps are **cumulative** since process start. Each table below is an adjacent-dump
delta after prefill (`dumps 3→4`): spec OFF one verified row at ctx 2337 and spec ON
one q=6 verify step (6 draft tokens + target) at ctx 2337. Spec OFF uses
`num-speculative-tokens: 0`; spec ON uses `num-speculative-tokens: 5`.
Positive-ms rows are summed; signed sums include the negative-duration rows too.

## (a) Spec OFF, 1-row decode step at ctx 2337

1430 calls; positive-row sum **18.72 ms**, signed sum **6.83 ms**.

| op | calls | signed ms | site |
| --- | ---: | ---: | --- |
| mhc_mix | 80 | +5.58 | dev |
| moe_gemm_ggml | 80 | +4.54 | dev |
| attn_sparse_sink | 40 | +4.43 | dev |
| logits_gemm_ggml | 1 | +0.71 | dev |
| mhc_post_collapse_rmsnorm | 78 | +0.66 | dev |
| gemm_nt | 21 | +0.48 | dev |
| index_candidates | 1 | +0.46 | dev |
| index_topk | 8 | +0.45 | dev |
| gemm_nt_ggml | 562 | +0.45 | dev |
| stream_gate_add | 2 | +0.33 | dev |
| moe_scatter | 40 | +0.26 | dev |
| mhc_collapse_rmsnorm | 4 | +0.17 | dev |
| embed_lookup_planes | 2 | +0.15 | host |
| mhc_post | 2 | +0.02 | dev |
| rope_table | 6 | +0.01 | dev |
| embed_lookup_ggml | 1 | +0.01 | dev |
| ngram_ids | 2 | +0.00 | host |
| qsa_work | 3 | -0.01 | dev |
| gather_rows | 1 | -0.02 | dev |
| index_score | 8 | -0.07 | dev |
| softmax_pool | 3 | -0.07 | dev |
| qsa_tail_store | 3 | -0.09 | dev |
| token_map | 1 | -0.12 | dev |
| gemm_nt_f32 | 43 | -0.12 | dev |
| router_scored_topk | 40 | -0.20 | dev |
| cast | 8 | -0.44 | dev |
| entry_store | 8 | -0.55 | dev |
| moe_gather | 40 | -0.67 | dev |
| rmsnorm_rope_roundtrip | 44 | -0.76 | dev |
| rmsnorm | 44 | -0.84 | dev |
| ds41_rope_rows | 40 | -1.14 | dev |
| fill | 42 | -1.38 | dev |
| kv_store | 40 | -1.47 | dev |
| rope_rows_roundtrip | 52 | -1.73 | dev |
| swiglu_clamped | 80 | -2.22 | dev |

## (b) Spec ON, q=6 verify step at ctx 2337

1593 calls; positive-row sum **54.70 ms**, signed sum **41.69 ms**.

| op | calls | signed ms | site |
| --- | ---: | ---: | --- |
| moe_gemm_ggml | 80 | +19.92 | dev |
| gemm_nt_ggml | 562 | +9.20 | dev |
| attn_sparse_sink | 43 | +6.97 | dev |
| embed_lookup_planes | 2 | +6.84 | host |
| logits_gemm_ggml | 2 | +2.88 | dev |
| mhc_mix | 86 | +2.57 | dev |
| moe_gemm_q | 6 | +1.97 | dev |
| row_topk | 1 | +1.28 | dev |
| moe_scatter | 43 | +0.51 | dev |
| index_candidates | 1 | +0.48 | dev |
| mhc_post_collapse_rmsnorm | 78 | +0.46 | dev |
| gemm_nt_f32 | 46 | +0.45 | dev |
| index_topk | 8 | +0.38 | dev |
| stream_gate_add | 2 | +0.29 | dev |
| gemm_nt | 67 | +0.25 | dev |
| cast | 12 | +0.10 | dev |
| dflash_select | 1 | +0.08 | host |
| mhc_collapse_rmsnorm | 4 | +0.05 | dev |
| rope_table | 8 | +0.02 | dev |
| ngram_ids | 2 | +0.01 | host |
| iota | 1 | +0.00 | host |
| add | 1 | +0.00 | host |
| embed_lookup_ggml | 2 | -0.01 | dev |
| index_score | 8 | -0.01 | dev |
| qsa_work | 3 | -0.02 | dev |
| token_map | 1 | -0.04 | dev |
| mhc_post | 8 | -0.04 | dev |
| quant_act_fp8 | 6 | -0.05 | dev |
| qsa_tail_store | 3 | -0.05 | dev |
| mhc_contract | 3 | -0.06 | dev |
| gather_rows | 2 | -0.07 | dev |
| softmax_pool | 3 | -0.07 | dev |
| mhc_collapse | 7 | -0.21 | dev |
| quant_roundtrip | 9 | -0.37 | dev |
| entry_store | 8 | -0.54 | dev |
| router_scored_topk | 43 | -0.63 | dev |
| rope_rows_roundtrip | 52 | -0.77 | dev |
| rmsnorm_rope_roundtrip | 44 | -0.86 | dev |
| moe_gather | 43 | -0.95 | dev |
| fill | 47 | -1.25 | dev |
| ds41_rope_rows | 52 | -1.51 | dev |
| rmsnorm | 61 | -1.52 | dev |
| kv_store | 46 | -1.68 | dev |
| swiglu_clamped | 86 | -2.32 | dev |

## (c) Kept WIP rows — per-step profile counts (point 1 probe)

All rows below execute on the Metal device (`site dev`); the per-step deltas show
they are called every decode/verify step, so they are kept rather than deleted.
Deleting them from the libr4d table in the earlier build13 trial moved them to
`libref` host fallbacks with multi-ms lane joins and cost ~4 tok/s
(`c91_batt7`: doc 30.9 tok/s vs restored `c91_batt9`: **34.86 tok/s**, same quiet
protocol, byte-identical battery contents).

| op / variant | spec ON q=6 calls | ON ms | spec OFF 1-row calls | OFF ms |
| --- | ---: | ---: | ---: | ---: |
| fill n=1 dtype=bf16 | 43 | -1.39 | 40 | -1.17 |
| fill n=1 dtype=f32 | 2 | +0.06 | 1 | -0.12 |
| fill n=4 dtype=f32 | 2 | +0.08 | 1 | -0.10 |
| gather_rows n=5120 dtype=bf16 | 2 | -0.07 | 1 | -0.02 |
| kv_store head_dim=256 n_head_kv=1 | 46 | -1.68 | 40 | -1.47 |
| mhc_contract n=5120 hc=4 | 3 | -0.06 | 0 | +0.00 |
| qsa_tail_store n=1024 ratio=2 | 3 | -0.05 | 3 | -0.09 |
| qsa_work n=1024 ratio=2 | 3 | -0.02 | 3 | -0.01 |
| rope_table rot=64 theta=10000 | 3 | +0.01 | 1 | +0.00 |
| rope_table rot=64 theta=160000 | 5 | +0.01 | 5 | +0.01 |

`fill_bf16`, `gather_rows_bf16`, `mhc_contract_bf16`, `qsa_tail_store_f32` and
`kv_store_bf16` are therefore live Metal rows, not table-only candidates;
`fill_f32`, `rope_table_f32` and `qsa_work_f32` are likewise called every step.

## (d) Reconciliation with slice 91's numbers

`gemm_nt_ggml`: 91 quoted **20.23 ms / 562 calls**; 91b quoted **5.50 ms / 562
calls**; this 91c rerun gives **9.20 ms / 562 calls**. `attn_sparse_sink`: 91
quoted **10.71 ms / 43 calls**; 91b **6.37 ms / 40 calls**; this 91c rerun
**6.97 ms / 43 calls**. Call counts are the same order (562 and 40–43), so the
difference is not a call-count arithmetic change. It is: (i) profiled runs
restore synchronisations (`per-op timing` header: "Not comparable with an
unprofiled run"), so per-row `total ms` varies with lane syncs and clock state;
(ii) the 91b tree added `gg_warr`/`gg_g8` batching for M2–6 `gemm_nt_ggml` and
bitonic `index_topk`, so 91's 20.23 ms is the pre-91b per-row gemm path; (iii)
91's 43-call `attn_sparse_sink` value was taken in a TF-loaded profile window
(its `index_topk` 9.45 ms also fell to 0.36 ms after the bitonic kernel), while
91b/91c values are steady-step adjacent-dump deltas on the quiet box. The
authoritative comparison is adjacent-dump delta of positive rows in the final
tree (this table: 9.20 ms gemm, 6.97 ms attn; 91b's b91e: 5.50 / 6.37), not a
single un-differenced dump's cumulative total. Neither 20.23 nor 5.50 is a
cumulative total; both are step deltas, differing by kernel generation and
profile-run noise.

## (e) Negative-duration rows

Rows printed with negative `total ms` (`fill -1.25`, `kv_store -1.68`,
`swiglu_clamped -2.32`, `ds41_rope_rows -1.51`, etc. in the ON verify table) are
Metal `GPUEndTime` re-reads of cumulative event pairs on already-completed
command buffers; they are timestamp artifacts, not negative time, and are
excluded from the positive-row sums. Their call counts remain valid.
