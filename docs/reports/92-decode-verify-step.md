# 92 — Decode verify step: mhc_mix qsplit + host advance

**Base:** `mac/metal` @ `9312eea9` (task start `e90daa26`) · branch `night/92-decode-verify-step` · baseline gate `gate92-pre.json` PASS digest `ad76843fda477bf4`.

## Outcome

- doc 2337 spec ON decode: **35.99 n/ms** (128/3557.042 ×1000; field 35.70), up from 34.47 — **target ≥40 not met**.
- prefill **257.23 tok/s** (2337/9085.4195; field 257.23; ≥242), code 128 **51.29 n/ms** (128/2495.551; field 50.89; ≥33).
- 29×37 median **74.067 ms = 40.50 n/ms** (5 quiet runs; m90 15.248 = 196.75). Bimodal still: 12.505 ms fast run vs 73.74–74.14 ms slow runs; draft 5/1 identical in all.
- Six battery contents byte-identical to `m90_battery.json`; kbench rec74 29/30 (pre-existing hc=8), rec74 index 6/6, rows_ggml 22/22, attn_sparse_sink M=1..7 1238/1238.

## What landed

1. **`ds_mhc_mix_part_q`** (`libr4d/r4d_ds41_attn.metal`, host `r4d_ds41_attn_metal.mm`): decode rows (`rows <= 16 && width > 1024`, DS41 verify width 5120) split the `(sg, q)` partial grid to `rows*8*(MIX+1)` warps so a decode `mhc_mix` gets 1200 warps instead of 48. Same per-lane chains, wave sums and scratch layout as `ds_mhc_mix_part`. Width>1024 keeps the short-width kbench cases on the original kernel where its aliased scratch layout is observable.
2. **Host advance path** (`core/sched/advance.cpp`): Metal `rad_step_advance_metal` no longer called; host rows after one stream sync.
   - A/B same tree (mhc_q in both, quiet): Metal advance `mhc_battery.json` doc 3617.078 ms (35.39), prefill 9311.5; host advance `noadv_battery.json` doc 3551.285 ms (36.04), prefill 9090.5. Both six contents byte-identical m90, draft 215/84.
   - Final battery with host advance: doc 3557.042 ms, prompt 9085.4195 ms (same class).

## Tried and reverted: paired-row dense verify (`gg_warr2` / `gg_g82`)

Intent: M=2..6 dense verify `gg_warr` pair two output rows per threadgroup and convert `x` once for both rows (halve x loads/conversions in `gemm_nt_ggml`/logits). Kbench gemm 180/180 passed; standalone harness matched old for small shapes, but full serve exposed exactness sensitivity to fast-math reassociation of the 8-term sum:

| variant | doc predicted_ms | A n/ms | prefill_ms | draft n/acc | six contents = m90 |
|---|---|---|---|---|---|
| fast per-G pair + function-scope `contract(off) reassociate(off)` (`fpg_battery.json`) | 3171.155 | 40.36 | 9093.8 | 195/91 | **NO** (code, doc differ) |
| fast per-G pair + file-scope `reassociate(off)` (`rao_battery.json`) | 3263.261 | 39.22 | 9081.4 | 195/90 | NO (doc differs) |
| file-scope `contract(off) reassociate(off)` (`strict_battery.json`) | 3775.086 | 33.91 | 10959.1 (213.2) | 220/83 | NO |
| old-style exact, one `wv[32]` per row both live (`os_battery.json`) | 3645.952 | 35.11 | 9095.0 | 215/84 | YES |
| H exact, float `xv[M][8]`, combined per-m row loops (`h_battery.json`) | 6343.827 | 20.18 | 9105.0 | 215/84 | YES (too slow) |

The only bit-identical variant slowed the dense kernel by ~2× (register/occupancy); exactness was lost when loop order/addressing changed, so the whole `ggml.metal`/`ggml_metal.mm` change was reverted. `advance.cpp` + `mhc_mix` qsplit are the retained tree.

## 29×37 root cause (stated, not fixed)

Five quiet runs `2026-12-22T06:53:50Z`→`06:54:03Z` (TF `requests_running` 0 before/after, :8020 0 listeners after): predicted_ms 73.742, 12.505, 74.103, 74.067, 74.138 → median **74.067 ms**, A 40.50 n/ms, field 27.00; m90 15.248 ms, A 196.75. Content `1073`, `predicted_n=3`, draft 5 / accepted 1 in every run. Bimodal: a ~12.5 ms path exists (same tree, same draft) but most runs take ~74 ms (~5× m90). Not M=1 kernel speed (unchanged path, fast run exists); not step count/draft yield (identical draft/accepted/content); it is step/spec scheduling on tiny context (hybrid lookup/advance path), unfixed.

## Exactness and quiet windows

- Final battery 3: `2026-12-22T06:52:53Z`→`06:53:25Z`, TF `requests_running` 0 at start/end, `:8020` killed. `final3_battery.json`: all six contents byte-identical to `m90_battery.json`; doc 128/3557.042 ms, prompt 2337/9085.4195 ms, code 128/2495.551 ms, 29×37 3/74.048 ms; `draft` doc 215/84, code 160/96.
- Final 29×37 five-run window above (`2026-12-22T06:53:50Z`→`06:54:03Z`); per-run `tf_pre/post.running=0`.
- kbench Mac: rec74 30 checked/29 passed/1 failed pre-existing `mhc_mix hc=8` host; rec74 `--op index_topk --op index_candidates` 6/6; `rows_ggml.rkb --all-rows --max-cases 1` 22/22 worst 1.824e-06; attn fixtures m3,m5,m6,m7 `--op attn_sparse_sink` 1238 checked/1238 passed/34 vacuous worst 4.184e-05.
