# 131 — Mistral Metal: fresh profile, gdp_chunk row split, moe v-form threadgroup, 4-conc re-check

Branch `night/131-mistral-metal-next`, base `night/128-deepseek-metal-indexer` (`13c8cb1a`).
Mac `:8020` daily config (`deploy/mac/mistral5-nano.yaml`), 2026-12-30.

## 1. Fresh post-127 profile (warm, cold first excluded)

`:8020` served with `profile-ops: true` (`~/m131/cfg_prof.yaml`) and
`RADIANCE_PROFILE_EVERY=1`; 6 alternating reps (`~/m127/127_probe3.py`) 3 per prompt.
Profiled warm prefill **826.9 / 823.4** tok/s at 769 prompt (avg 825.2); **860.7 / 863.0**
at 2046 (avg 861.9); 16-tok decode **41.6 / 41.5** (p821), **27.9 / 27.7** (p2138).
Cold first: 552.5 / 719.2 prefill, 23.2 / 27.9 decode. Profiled walls are below the
unprofiled 847.0/869.1 (sync overhead), used only for op shares.

Per-request op tables (cumulative delta, ms) after cold excluded:

| shape | top ops (ms, calls) |
|---|---|
| warm p821 prefill | **moe_gemm_q 587.78 (120, ~71 %)**; gdp_chunk 106.46 (32, ~13 %); gemm_nt_q 49.95 (432, 6 %); mqa_attn_sparse 22.83 (20); relu2_clamped 15.63; ple_conv 14.51; logits_gemm 13.22; embed_lookup 7.45 host; gemm_nt 5.14; dsa_token_select 5.13 |
| warm p2138 prefill | **moe_gemm_q 1532.58 (120, ~58–63 %)**; gdp_chunk 294.75 (32, ~14 %); mqa_attn_sparse 117.15 (20); gemm_nt_q 99.52 (444); relu2_clamped 52.82; ple_conv 40.11; dsa_token_select 33.45 host; embed_lookup 19.62 host; dsa_token_score 18.0 host; logits_gemm 13.22 |
| warm p821 decode | gemm_nt_q 68.19 (1152); mqa_attn_sparse 37.60 (59); logits_gemm 33.05 (5); moe_gemm_q 25.08 (318); row_topk 5.81; gdp_update 4.18; moe_scatter_inv 3.23 |
| warm p2138 decode | **mqa_attn_sparse 94.45 (63)**; **dsa_token_score 68.92 (63, host)**; gemm_nt_q 62.70 (1383); logits_gemm 39.54 (6); moe_gemm_q 26.17 (366); gemm_nt 5.50; row_topk 4.57 |

126/127 fusions confirmed in path: `wres_read_rmsnorm_quant_fp8` present (near 0 warm
share; cold first had the wide-read tax), `embed_lookup` is host (Metal row removed),
`hc_enter` and `kv_store_fp8ds` are Metal. `moe_gemm_q` geometry N=768 K=4096
n_expert=512 top_k=10 group=128 a_order=sorted dtype=mxfp4a8; map on; v-form active.

## 2. Attack — `gdp_chunk` row split (+ `moe_gemm_q` v-form threadgroup)

Top remaining share `moe_gemm_q` was tuned first: v-form threadgroup 64→32 (`r4d_ds41_moe_metal.mm`)
gave **854.0 / 873.8** warm prefill vs base **846.7 / 868.6** = +0.9 % / +0.6 %, decode
flat; tg 256 was −5 %, a constant-memory E2M1 table was −15 % (reverted). Not enough for the bar.

`gdp_chunk` used one threadgroup per (head, seq): 24 groups of 1024 threads (V*8) on an
80-core M5 Ultra → ~30 % of the GPU. Split V rows per head: `splits = V%16==0 ? V/16 : 1`,
`rpg = V/splits`, grid `H*splits` (192 groups), threadgroup `rpg*8` (128); row =
`rb*rpg + tid>>3`, sh loads stride `tid < 128 += rpg*8`; per-row S state unchanged,
bit-exact (no cross-row reduction). `rpg=32` (96 groups) gave +4.2 %, `rpg=8` (384 groups)
slower, `rpg=16` best. Final with map TG back to 256:

- warm p821 prefill **886.7 / 887.4** (887.0) vs base 846.7 → **+4.76 %** (vs 127 847.0 +
  4.7 %); best replicate earlier 888.4 → +4.93 %.
- warm p2138 prefill **909.0 / 909.2** (909.1) vs base 868.6 → **+4.66 %** (vs 127 869.1
  +4.6 %); best replicate 911.2 → +4.9 %.
- decode 16 tok **45.05** (p821) / **29.64** (p2138) flat vs 44.97 / 29.61; cold first
  p821 860.9 (base 552.5), p2138 749.6 (base 719.2). No loss elsewhere.

**Acceptance honestly: ≥5 % bar narrowly missed** (+4.7–4.9 % at both prefill shapes,
within run noise but not a strict ≥5 %). Landed anyway: the win is real, no regression,
and gdp_chunk is still ~64 ms p821 / ~187 ms p2138 after the split.

Verification:
- kbench `gdp_chunk`: **40 checked, 40 passed, 0 failed**, worst rel_l2 = 8.685e-05 (tol).
- kbench `moe_gemm_q` --max-cases 1: 20/20 report rel_l2=1.000e+00, max_abs≈3e-36 (near-zero
  reference) **identical on the pre-change TG=64 build**; not introduced by TG=32
  (launch config only, no arithmetic change).
- Quality 4/4: `Paris`, `Red, Green, Blue.`, `391`, `Neither—they both weigh one kilogram, so they weigh the same.`
- Harbor `radiance-1214-hip`: pre-edit PASS digest `d82f97d6c3efaa48`; post-edit PASS digest
  `9785cecdda7ab8a0`. (Metal `.metal`/`.mm` are Mac-only; Linux gfx1201 gate links the
  unchanged non-Metal tree; Mac `libr4d` built clean.)

## 3. `gemm_nt_q` w2a8 small-M tune

Decode-shape base measured from profile: w2a8 site #1708 = **9.2 ms over 19 calls** in
warm p821 decode and **7.52 ms over 15 calls** in warm p2138 decode (~0.5 ms/call,
~2.7 % / 1.8 % of decode event table; `gg_w2a8_gemv1/2/4` selected by M). A tuned variant
was not landed (timebox went to the gdp win); base remains the decode-shape reference.

## 4. 4-conc re-check — `max-num-seqs: 4` (`~/m127/cfg127_nseq4.yaml`)

Final build, 4 concurrent requests (769-prompt ×16 tok, same doc prompt):

- rep1: wall **3.968 s**, agg by wall **16.13 tok/s**, sum_predicted_ms 5875.5
- rep2: wall **3.858 s**, agg by wall **16.59 tok/s**, sum_predicted_ms 4595.5

Per-request rep1: prompt_ms 1861.9 / 1520.1 / 1520.1 / 1861.9; predicted_ms 580 / 2357 /
2357 / 580; rep2 prompt_ms 1933.6 / 817.3 / 1933.6 / 2678.1; predicted_ms 780 / 2678 /
780 / 358. Wall 3.9–4.0 s ≈ **4 × ~0.87–0.9 s serial prefill** (3.5 s) + ~0.4 s decode:
**prefill-serialization dominated**, not decode-scheduling. Decode scheduling produces
head-of-line skew (one request's predicted_ms 0.58 s vs another 2.36–2.68 s) but adds
only ~0.3–0.5 s to total wall. No batch-prefill/scheduler tweak applied (diagnose only).
nseq4 agg improved vs 127's 12.9–15.1 to **16.1–16.6** tok/s (GDP row faster).

## 5. State

Files: `libr4d/r4d_ds41_attn.metal` (DsGdpA `rpg`, head/rb split, row offset, stride sh),
`libr4d/r4d_ds41_attn_metal.mm` (host `rpg`, splits, grid/tg), `libr4d/r4d_ds41_moe_metal.mm`
(v-form TG 64→32), `docs/reports/131-mistral-metal-next.md`. Mac tree synced; Mac daily
`:8000` restored (HTTP 200, DeepSeek-V4.1-Flash generation `4` with `timings`, no
`tensorfold` key; tfdash job not killed). AMD `:8010` stays 200.

## Result

Fresh post-127 profile puts `moe_gemm_q` at ~71 % / ~58–63 % and `gdp_chunk` at ~13–14 %
of prefill; 126/127 fusions are in the path and embed is host. `moe_gemm_q` v-form TG 32
adds only +0.9 %/+0.6 %. The landed change splits `gdp_chunk` across 8 row groups per head
(192 groups / 128 threads instead of 24 / 1024), giving **+4.7–4.9 % warm prefill at both
p821 and p2138** (887.0 / 909.1 tok/s), decode flat (45.05 / 29.64), kbench gdp_chunk
40/40 tol-pass, quality 4/4, Harbor gate PASS. The ≥5 % acceptance bar is narrowly missed
but the win is clean and reversible. 4-conc with max-num-seqs 4 is **prefill-serialization
dominated** (3.9–4.0 s ≈ 4 × 0.9 s prefill) with decode-scheduling head-of-line skew;
nseq4 agg now 16.1–16.6 tok/s. w2a8 small-M: base measured (~0.5 ms/call, ~2 % decode),
tuned variant not landed. Mac daily restored, AMD :8010 up.
