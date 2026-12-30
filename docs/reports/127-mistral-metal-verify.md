# 127 — Mistral on Metal: clean verify + p2138 fix

**Status:** done — 126's p2138 −8 % reproduced and is fixed by disabling the
`embed_lookup_bf16_metal` row; final warm p821 **847.0 tok/s**, p2138 **869.1 tok/s**
(+2.7 % / +2.5 % vs the 125 tree re-measured today); quality 4/4; Harbor gate
`radiance-1214-hip` **PASS** digest `5d7d5c59b5664937` (final tree); kbench rows clean except the
disabled embed row; 4-conc is still far from the AMD 627.7 target.

## 1. Fix (`libr4d/r4d_ds41_ggml_metal_rows.cpp`)

Removed the `ROW_DEV_NOTUNE("embed_lookup_bf16_metal", "embed_lookup", ...)` row (slice 126).
The Metal kernel itself was bit-exact (kbench 10/10, rel_l2 0) but reads the 1.50 GiB
`token_embd.weight` from the **pinned host pool** through Metal (`embedding-placement: ram`);
at prefill M=2046 that costs ~260 ms more than the host/libref kernel. The isolated A/B below
shows only this row makes p2138 drop from ~849–869 to ~769–783; the `hc_enter` and
`kv_store_fp8ds` Metal rows are wins. With the row absent, `embed_lookup` falls back to its
125 host kernel (`libref`). A `C_LE("M", 1024)` band gate was tried first and rejected: the
engine treats a declared device row as owning every M and dies with
`rad_issue: op 'embed_lookup' ... at M=2046 has no device kernel for this band`; only removing
the row gives a host fallback.

Rebuild: `cmake --build build --target libr4d -j6` (and `mistrallarge5`, no arch change:
incremental 6.5 s). Warnings: new unused `cMetalEmbedBf16` (existing style, `cMetalGgGated`
also unused), no errors.

## 2. Clean re-measure on `:8020` (fresh serve, `deploy/mac/mistral5-nano.yaml`)

Every rep, 3 alternating p821/p2138 (cold first + 10 s settle after rep 1). `prompt_n` 769
and 2046; 16-token decode greedy:

| rep | prompt | prompt_ms | prefill tok/s | predicted_ms | decode tok/s | draft |
|---:|---|---:|---:|---:|---:|---|
| 1 | p821 | 1383.40 | **555.88** | 625.31 | **23.99** | 19/10 |
| 2 | p2138 | 2878.44 | **710.80** | 504.64 | **29.72** | 17/9 |
| 3 | p821 | 907.97 | **846.94** | 333.17 | **45.02** | 19/10 |
| 4 | p2138 | 2354.10 | **869.12** | 505.19 | **29.69** | 17/9 |
| 5 | p821 | 907.75 | **847.15** | 332.90 | **45.06** | 19/10 |
| 6 | p2138 | 2354.22 | **869.08** | 504.62 | **29.73** | 17/9 |

Reps 1–2 are the first use of each prompt in the fresh process (cold); 3–6 repeat to
within ±0.15 tok/s. Final: p821 warm 847.0, p2138 warm 869.1; decode 45.0 / 29.7.
(`~/m127/127_probe3_fixed.log`.)

## 3. The 468/858 alternation and p2138 −8 % isolation

Same build, fresh server per row, alternating reps (prefill tok/s: first-use → warm):

| condition | p821 first → warm reps | p2138 first → warm reps |
|---|---|---|
| 126 full (`b8fbff73`) | 451.3 → 858.5, 858.6 | 600.3 → 781.0, 781.9 |
| map off (`RADIANCE_MOE_MAP=0`) | 455.6 → 853.8, 853.7 | 596.5 → 774.8, 774.1 |
| fused op off (arch condition false) | 830.2 → 852.0 | 599.7 → 780.5 |
| fused op restored | 833.0 → 858.6 | 602.5 → 783.2 |
| all 3 host rows off (fused+map only) | 805.8 → 828.2 | 704.8 → 852.9 |
| `hc_enter`+`kv_store` only (**final fix**) | 824.0 → 845.5, 847.2 | 709.2 → 869.7, 868.8 |
| `embed_lookup` only | 814.5 → — | 592.2 → 769.3 |
| `hc_enter` only | 773.0 → — | 703.1 → 861.0 |
| `kv_store_fp8ds` only | 744.6 → — | 712.2 → 862.8 |
| 125 tree (`5263770e`, re-run today) | 801.5 → 826.3, 823.3 | 701.0 → 849.6, 846.4 |

- **468/858 is first-request cold, not a run-to-run alternation.** Within a process every
  later rep is stable to 0.1 tok/s; the first use of a prompt after a fresh serve adds
  ~0.5–0.8 s to p821 (warm 847–858, first 451→556→833 across process starts) and ~0.5–0.8 s
  to p2138 (warm 781–869, first 595–711). It is not the map path (both map on/off reproduce it)
  and not the fused op (fused off still has it). Its magnitude varies per process
  (pipeline/JIT/clock state); the steady-state numbers are the comparable ones.
- **p2138 −8 % is the `embed_lookup` Metal row.** Disabling only that row lifts p2138 from
  781 → 869 (125 re-run 846–849); map-off 774.8 and fused-off 780.5 do not. `embed_lookup`
  only reproduces the drop (769.3). `hc`+`kv` alone are wins on both prompts.

## 4. kbench vs libref (`--home build/radiance_home -m mistral-…rad --max-cases 1`)

| op | checked | passed | worst rel_l2 | note |
|---|---:|---:|---:|---|
| `wres_read_rmsnorm_quant_fp8` | 10 | 10 | 8.749e-04 | tol-pass (new fused row) |
| `hc_enter` | 10 | 10 | **0.000e+00** | bit-exact |
| `kv_store_fp8ds` (`--kv-cache-dtype fp8`) | 10 | 10 | **0.000e+00** | bit-exact; the default bf16 cache shows 0 cases, `--kv-cache-dtype fp8` is needed |
| `embed_lookup` before disable (`~/m127/home_orig`) | 10 | 10 | **0.000e+00** | bit-exact; disabled for the 2046 performance regression |
| `embed_lookup` final (row removed) | 0 | 0 | — | row gone, only libref; 0 of 509 rows ran |

Logs `~/m127/127_kb_wres_q.log`, `127_kb_hc_enter.log`, `127_kb_kv_store_fp8ds.log`,
`127_kb_embed_orig.log`, `127_kb_embed_lookup.log`.

## 5. Quality (`:8020`, greedy, `max_tokens` 200)

**4/4 correct** — Paris → `Paris`; RGB → `Red, Green, Blue.`; 17×23 → `391`;
steel-vs-feathers → `Neither—they both weigh one kilogram, so they weigh the same.`
(`~/m127/127_quality.log`.)

## 6. 4-conc probe (16 tok ×4 concurrent)

`~/m127/127_conc4.py` fires 4 concurrent p821 requests of 16 tokens:

| config | wall s | sum predicted | agg tok/s by wall | per-stream decode sum |
|---|---:|---:|---:|---:|
| deploy `max-num-seqs: 1` (serialized; TTFT 1.36/2.60/3.84/5.12 s) | 5.46 | 64 | **11.7** | 165.4 |
| temp `max-num-seqs: 4` run a | 4.24 | 64 | **15.1** | 58.1 |
| temp `max-num-seqs: 4` run b | 4.95 | 64 | **12.9** | 80.6 |

AMD 121 target 627.7 aggregate — the Mac is still far below (about 8–42× depending on which
aggregate is compared) and the shipped `max-num-seqs: 1` config serializes concurrent requests.
Logs `~/m127/127_conc4_nseq1.log`, `127_conc4_nseq4_a.log`, `127_conc4_nseq4_b.log`,
config `~/m127/cfg127_nseq4.yaml`.

## 7. Gate / daily / state

- Harbor gate `radiance-1214-hip` **PASS**, digest `5d7d5c59b5664937` on the final 127 tree
  (configure exit 0 2.7 s + build exit 0 812.4 s, 815.2 s total; HIP gfx1201).
- Mac build `cmake --build build --target libr4d -j6` exit 0; `mistrallarge5` rebuilt.
- Mac daily restored via `scripts/mac/serve-mac-daily.sh`: `:8000` HTTP 200, model
  `DeepSeek-V4.1-Flash`, loaded 9.7 s / 164.80 GiB; tiny generation returned `OK`
  (2 tok, 121.5 tok/s).
- `:8020` stopped (000); AMD `:8010` stayed HTTP 200 throughout.
- Artifacts `~/m127/127_*` (probe logs, build logs, kbench logs, quality log, conc4 logs).

## 8. Honest table vs 124 / 125 / AMD 121 targets

Prefill tok/s (steady reps; first-request cold noted), 16-token decode tok/s; draft pairs in
parentheses (they change with adaptive state, so decode differs 45 vs 61 on p821 at 19/10 vs
13/10):

| prompt | metric | 124 | 125 recorded | 125 re-run today | 126 clean re-run | **127 final** | AMD 121 target |
|---|---|---|---|---|---|---|---|
| p821 (769 tok) | prefill | 304.35 | 542.90 first / 807.75 warm | 801.5 first / 824.9 warm | 451.3 first / 858.6 warm | 555.9 first / **847.0** | 11,413 |
| p2138 (2046 tok) | prefill | 407.14 | 847.47 recorded | 701.0 first / 848.0 warm | 600.3 first / 781.4 warm | 710.8 first / **869.1** | 15,330 |
| p821 | decode 16 | 15.86 | 23.80 first (19/10) / 61.12 warm (13/10) | 51.3 first / 61.0 warm (13/10) | 52.0 first / 45.6 warm (19/10) | 24.0 first / **45.0** (19/10) | 190.9 |
| p2138 | decode 16 | 18.37 | 29.98 | 30.1 | 29.7 | **29.7** | 190.9 |
| 4-conc agg | 16 tok ×4 | — | — | — | — | 11.7 (nseq1) / 12.9–15.1 (nseq4) | 627.7 |

So vs the recorded 125 fresh numbers, 127 p821 = 1.56× (warm 847.0 vs 542.90) but the
like-for-like first request is 555.9 vs 542.90 (+2.4 %); vs the same-day 125 re-run, 127 is
+2.7 %/+2.5 % on the two prompts. Decode is flat against 125's recorded first reps (p821
first 24.0 vs 23.8, p2138 29.7 vs 30.1); the re-run's 51.3 first and 61.0 warm used draft
17/12 and 13/10 while 126/127 use 19/10. Against AMD 121 targets Mac
is at 7.4 %/5.7 % of prefill, 23.6 %/15.6 % of decode, 2.4 % of 4-conc.

## Result

Slice 126's mixed result is explained and fixed. The 468/858 p821 “alternation” is a
first-request-after-fresh-serve cold cost (~0.5–0.8 s) plus stable warm reps (858.5/858.6 on
126, 847.0 on 127); it is not the moe map path or the fused `wres_read_rmsnorm_quant_fp8` op.
The p2138 −8 % is real and comes from the `embed_lookup_bf16_metal` row reading the 1.50 GiB
host-pool embedding table through Metal at M=2046 (~260 ms); removing that row restores p2138
to **869.1 tok/s** (125 tree re-run 846–849) while keeping the `hc_enter`/`kv_store_fp8ds`
wins and the fused op (kbench 10/10 tol-pass). Final Mac: warm prefill **847.0 / 869.1 tok/s**,
decode **45.0 / 29.7 tok/s**, quality 4/4, gate PASS; 4-conc still poor (11.7–15.1 tok/s wall
aggregate vs AMD 627.7). Against the same-day 125 re-run (826 / 848) the final is +2.7 %/+2.5 %;
against 125's recorded fresh 542.90 / 847.47 +2.4 % / +2.6 % like-for-like first.

Not landed: `gemm_nt_q` w2a8 small-M tune (not attempted); 4-conc scheduler/batching work;
the unused `embed_lookup_bf16_metal` kernel and `cMetalEmbedBf16` constraint remain in
`libr4d/` (row unregistered; warning `unused variable`).
