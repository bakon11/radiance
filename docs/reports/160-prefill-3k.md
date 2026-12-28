# 160 — prefill at 8k–16k: profile, gemm_nt bf16 prefill on tensor ops, wide-row mhc mix r2

**Branch:** `night/160-prefill-3k` · **Base:** `mac/metal` @ `34928ace` (merge 159).
**Rollbacks:** `RADIANCE_DENSE_BF16_NAX=0` (gemm_nt bf16, default on), `RADIANCE_MHC_WIDE_R2=0`
(wide-row mhc mix r2, default on).
**160b follow-up:** the review reject's scratch-buffer leak is fixed, the claims below are
corrected to what was actually measured, and `rec138_fuse`'s manifest trace is updated — see
`docs/reports/160b-prefill-bf16-fix.md`.

**Result (bar partly missed — honest):** the 8k–16k band is dominated by two int8 tensor GEMM
families already at the hardware bound (`moe_gemm_ggml` 714 ms/chunk at ~190 TOPS, `gemm_nt_ggml`
385 ms/chunk at ~150–225 TOPS). Landed two small verified levers:
1. **`gemm_nt` bf16 prefill** (attention `q_b`/`wo_b`, indexer `q_b`) was still on the scalar
   one-warp-four-column body at M ≥ 64. It now reuses the slice-148 `ds_nax_gemm_nt_f32` tensor
   kernel (bf16 W/A, half-staged MMA) into a per-stream f32 scratch and casts to bf16
   (`ds_cast_f32_bf16`). **Family `gemm_nt`: 101.8 → 7.4 ms per 6 144-token chunk (−92.8 %)**;
   `N=4096 K=1280 M=6144` 91.1 → 4.9 ms (8 calls, 18×).
2. **Wide-row `mhc_post_collapse_rmsnorm_fold`** (rows > 8) ran the 8-warp-per-row
   `ds_mhc_mix_part/fin` split re-reading the 24×20480 f32 `fn` per row. It now calls the existing
   two-rows-per-threadgroup `ds_mhc_mix_r2`. **Family `mhc_post_collapse_rmsnorm_fold`:
   164.8 → 125.9 ms/chunk (−23.6 %)**. Bit-equal at the one tested prompt: isolated `rN`
   (`RADIANCE_MHC_WIDE_R2=0`) vs default p8k greedy-16 content md5 identical
   (`9930007f90518ebc411c113b3db545e7`, 93 chars; 160b); the 4-token paired arms had
   identical p1k/p8k md5s, while p16k/decode md5s differ on a near-tie (those arms vary both
   levers, so the difference is not isolated to either; §4–5).
- **Quiet `:8020` paired unprofiled A/B, same final binary** (rB = both flags `=0` vs rR2 =
  default on, fresh ~1k/8k/16k prompts, cache 0, `max_tokens 4`, greedy, `:8000` left down):

  | prompt | rollback arm | default | Δ prompt_ms | tok/s |
  |---|---:|---:|---:|---:|
  | 1 052 (p1k) | 805.2 ms *(fx3 warm; rB cold boot 2246)* | 768.4 ms | −4.6 % | 1306 → 1369 |
  | 8 174 (p8k) | 3532.1 ms / 2314 tok/s | **3267.5 ms / 2502 tok/s** | **−7.5 %** | **+8.1 %** |
  | 16 059 (p16k) | 6359.6 ms / 2525 tok/s | **5895.7 ms / 2724 tok/s** | **−7.3 %** | **+7.9 %** |
  | decode 128 (1 187 tok prompt) | 3356.1 ms / 37.84 tok/s | 3113.1 ms / 40.80 tok/s | −7.2 % | +7.8 % |

  Attribute (rN = gemm_nt on, r2 off): p8k −5.9 %, p16k −5.5 %; r2 adds −1.5…−1.6 %. **+12 %
  bar and ≥ 3000 tok/s stretch missed** (−7.5 % / 2502 tok/s at 8k, −7.3 % / 2724 at 16k).
  p1k/p8k greedy md5 identical across arms (these runs used `max_tokens 4`); p16k coherent but
  on a different near-tie (`8d0166e1…` vs `d5e4a472…`); decode path (M ≤ 6) unchanged and
  coherent (md5 differs only via the prompt's prefill rounding).
- Kbench floors all equal base: rows_ggml 22/22 1.824e-6, rec78 40/40 4.418e-5, rec91c_attn_m3
  56/56 1.404e-4, rec91c_attn 144/144 4.236e-4, rec74 29/30 9.284e-8 (pre-existing mhc_mix hc=8
  exact) + rec74 `--op index` 10/10 0.0, rec93b_prefill 16/16 1.886e-2, rec97 4/4 1.886e-2,
  rec113 8/8 1.652e-5, rec116 8/8 7.785e-5, rec121 8/8 5.307e-5, rec140 12/12 5.307e-5,
  rec141 14/14 1.952e-4, rec138_fuse 14/14 6.758e-5, rec138_pcn_hc3 4/4 7.796e-8,
  rec145 80/80 0.0, rec158 14/14 3.491e-5, kernels.rkb 901/904 (3 known: rope_table_f32 +
  sample_penalties ×2). New fixture `rec160_gemm_nt_bf16.rkb`: `gemm_bf16_nt` 190 cases 0 failed,
  worst rel_l2 3.607e-5 (whole 574-case replay has 39 pre-existing other-row failures, identical
  on rollback; see manifest).
- **Gate:** `radiance-mac` **PASS `0c9539f76a849d66`** on `65ee9b1a` (build-host 197 tests / 2
  skipped after the known ccache `__FILE__` trap objects `text_test`/`quant_test`/`recipe_test`
  were rebuilt with `CCACHE_DISABLE=1`, build-mac 5.3 s, smoke-mac `radiance-on-mac-ok`); this
  Result/header line commit is re-gated on the final tip.

## 1. Profile first — 8k/16k band (`~/m160/logs/prof8k16_base.log`)

Quiet `:8020`, copy of `deploy/mac/mac-daily.yaml` (port 8020, daily `:8000` down), `profile-ops:
true` + `RADIANCE_PROFILE_EVERY=1`, fresh cold prompts: `p8100_3000` = **8 174 tokens** and
`p16100_6000` = **16 059 tokens** (nonce prefix, `cache_n 0`), `max_tokens 4`, greedy, spec ON.
A 6 144-token full chunk is 3 profile steps at the 16k request (steps 5, 6, 7 = 6 144 / 6 144 /
3 771 tokens); the 8k request's first dump (step 0) also carries the 6 144-token warm-up chunk.
Per 6 144-token chunk (base build, step 5 = 1 925.8 ms pos sum; step 6 1 916…2 047 ms):

| family (per 6 144-token chunk, base build) | ms/chunk (step 5) | share | calls |
|---|---:|---:|---:|
| **`moe_gemm_ggml`** | **714.0** | **37.1 %** | 80 (36 iq2 + 4 iq3 gate_up + 36 + 4 down) |
| **`gemm_nt_ggml`** | **384.9** | **20.0 %** | 564 (dense W4A8 q128) |
| `attn_sparse_sink` | 310.4 | 16.1 % | 40 (ratio2 210.0, ratio1 94.5, ratio0 6.0) |
| `mhc_post_collapse_rmsnorm_fold` | 164.8 | 8.6 % | 77 |
| **`gemm_nt`** | **101.8** | **5.3 %** | 21 (N=4096 K=1280 91.1; N=512 K=5120 7.3; N=32 2.9; N=128 0.5) |
| `rope_rows_roundtrip` | 58.9 | 3.1 % | 52 |
| `moe_gather_inv` | 48.4 | 2.5 % | 40 |
| `index_score` | 43.3 | 2.2 % | 140 |
| `gemm_nt_f32` (148 NAX) | 16.3 | 0.8 % | 43 |
| `swiglu_clamped` / `stream_gate_add` / `mhc_post` / `mhc_mix` | 13.7 / 9.2 / 8.2 / 6.5 | 2 % | |

Step 6 (second full chunk) is the same to ±4 ms except `index_score` 110.9 ms (grows with live
reach). The 3 771-token tail (step 7, 1 963.0 ms) costs 96 % of a full chunk for 61 % of the rows:
`moe_gemm_ggml` 629.2, `gemm_nt_ggml` 318.0, `attn_sparse_sink` 267.7, `gemm_nt` 229.0 (the 25-call
tail includes `N=5120 K=15360` at 129.9 ms + 17.9 ms `N=512 K=5120`), `index_score` 151.5,
`mhc_fold` 142.6. Every chunk streams all 384 experts' weights (140 GB packed per 6 144 rows), so
short prompts pay near-full-chunk cost per chunk. That is why p8k is 2 chunks and p16k 3+ chunks
and why token throughput rises 2 317 → 2 527 tok/s from 8k to 16k.

### Why the top two families are at the bound (row bench `~/m160/bench160`, committed nowhere)

A standalone bench compiles `libr4d/r4d_ds41_ggml_i8.metal` directly and times the 146
`gg_nax_moe_dev_iq2_q128w` kernel at the real prefill shape (N=4608 K=5120 ne=384 top_k=6,
T=36 864 → 96 rows/expert; medians, 7 reps):

| variant | uniform 96 rows | skew 64/128/320 |
|---|---:|---:|
| full kernel | **12.15 ms** | 13.57 ms |
| staging only (MMA removed) | 3.70 ms | 4.11 ms |
| MMA only (loop's re-stage removed) | 9.13 ms | 10.08 ms |

The engine's own profile row is 12.2 ms/call for gate_up iq2 (`440/36`), so the bench matches.
**MMA is ~75 % of the kernel and runs at ~190 TOPS** (`36864×4608×5120 = 870 G MAC` in 9.13 ms);
the dense `gemm_nt_ggml` rows hit 150–226 TOPS on the same descriptor. Staging is 30 % and is
serialised after `op.run` in the same warps (double buffering only overlaps the 2 idle warps at
96 rows), so even a perfect overlap can save at most ~25 % of `moe_gemm_ggml` = ~8 % of the chunk
— under the +12 % prompt bar. `gemm_nt_ggml` is likewise already int8-MMA bound (its unpack/quant
is ~10 %). That is why the levers landed are the two genuinely scalar/wasteful non-GEMM pieces
(`gemm_nt` bf16 prefill and the wide-row mhc mix), not a MoE tile change.

## 2. Before/after profile (`~/m160/logs/prof8k16_after.log`, same prompts)

| family per full 6 144 chunk (step 5) | base ms | after ms | Δ |
|---|---:|---:|---:|
| `moe_gemm_ggml` | 714.0 | 714.9 | +0.1 % |
| `gemm_nt_ggml` | 384.9 | 383.5 | −0.4 % |
| `attn_sparse_sink` | 310.4 | 310.9 | +0.2 % |
| **`mhc_post_collapse_rmsnorm_fold`** | **164.8** | **125.9** | **−23.6 %** |
| **`gemm_nt`** | **101.8** | **7.4** | **−92.8 %** |
| `rope_rows_roundtrip` | 58.9 | 58.4 | −0.8 % |
| `moe_gather_inv` | 48.4 | 48.7 | +0.6 % |
| `index_score` | 43.3 | 43.6 | +0.7 % |
| **chunk pos sum** | **1 925.8** | **1 790.6** | **−7.0 %** |

After step 7 `gemm_nt` is 14.5 ms (25 calls; base 229.0) and fold 109.7 (base 142.6).

## 3. Landed change

- `libr4d/r4d_ds41_dense_metal.mm` — `P_CAST_F32` (`ds_cast_f32_bf16`); per-stream f32 scratch
  `dense_scr_buf` (one retained buffer per stream, 100 MB at M=6144 N=4096, re-allocated on
  growth; 160b fixes the leak by CFReleasing the replaced buffer and the stream-destroy hook
  `dense_scr_release`, see `docs/reports/160b-prefill-bf16-fix.md`). In `dense_gemm_m`, for
  `!f32_op && M >= 64 && K % 32 == 0 && y->dtype == RAD_BF16` (env `RADIANCE_DENSE_BF16_NAX`,
  default on) launch the 148 tensor kernel into scratch (`ga.y_ld = N`, `yoff = 0`) then
  `ds_cast_f32_bf16` into y with the operand's real byte offset (`args.yoff`) and `y_ld`. The old
  bucket path is the rollback.
- `libr4d/r4d_ds41_dense.metal` — `ds_cast_f32_bf16` (one thread an element, `ds77_bf16` round).
- `libr4d/r4d_ds41_attn_metal.mm` — in `mhc_post_collapse_norm_m`'s `rows > 8` fold branch, after
  `P_POSTN` call the existing `P_MIX2` (`ds_mhc_mix_r2`, grid `(rows+1)/2`, 256 threads) instead
  of `P_MIX_PART` + `P_MIX_FIN` when `RADIANCE_MHC_WIDE_R2` is on (default); same `DsMixA`,
  same buffers `{o, fn, scale, base, pre_mix, post_mix, comb_mix}`. No new kernel; bit-equal to
  the split path at the tested p8k greedy-16 prompt (isolated `rN`-vs-default md5 identical,
  `9930007f90518ebc411c113b3db545e7`; 160b). `rec138_fuse` 14/14 (rel_l2 6.758e-5; tolerance
  vs libref, not bit-identity) and `rec138_pcn_hc3` 4/4 still pass; the fixture's wide-row
  manifest trace is updated for the 160 `ds_mhc_mix_r2` dispatch.
- `data/kbench_rows/rec160_gemm_nt_bf16.rkb` (+ `.md`, coverage `libr4d`/`libref`): 574 cases
  (`--op gemm_nt` is a prefix match, so it also carries `gemm_nt_bias` / `gemm_nt*_ggml` /
  `gemm_nt_f32`), `--max-tok 65` covers M=64/65. `gemm_bf16_nt` 190 cases, 0 failed, worst
  rel_l2 **3.607e-5**.

## 4. Paired quiet A/B (same final binary, `rB` vs `rR2`; see Result table)

Also `rN` (gemm_nt on, r2 off): p8k 3 323.1 ms (2459.7 tok/s), p16k 6 007.3 ms (2673.2), p1k
751.4 ms, decode 3114.5 ms. p1k cold-boot outlier: the first request after a build/fixture run
measured 2 114–2 259 ms on every arm including rollbacks (`rB` 2246.3) because the mapped weight
tier is cold; warm it is 751–805 ms, so p1k is −4.6…−6.7 % (no regression). Outputs (max_tokens
4): p1k md5 `c35d2b67…` and p8k `2f8a4e4c…` identical on all arms; p16k rollback `d5e4a472…` vs default
`8d0166e1…` both coherent ("The remaining endpoint categories" / "The endpoint table continues");
decode rollback `a4b9a4a7…` vs default `9e843617…` (both "The container header…", 583/596
chars), draft 60/201 vs 65/186.

## 5. Risks / skipped

- **Bar missed:** prompt_ms −7.5 % (8k) / −7.3 % (16k) vs the +12 % bar; stretch ≥ 3000 tok/s
  missed (2502 / 2724). Family + exactness bars met for both levers (`gemm_nt` −92.8 %,
  `mhc_fold` −23.6 %).
- `gemm_nt` on tensor ops rounds activations/weights to half (bf16→half is exact only inside
  half's normal range; measured rel_l2 3.6e-5 on `gemm_bf16_nt` cases) and changes greedy ties on
  p16k/decode. Rollback `RADIANCE_DENSE_BF16_NAX=0`.
- `ds_cast_f32_bf16` is a scalar element copy (one thread per element) — the cast row costs
  ~0.1–0.4 ms per big call (included in the 7.4 ms family); could be vectorised later.
- Scratch per stream holds one buffer (100 MB max per stream); it is CFReleased on growth and at
  stream destroy (160b fix; `docs/reports/160b-prefill-bf16-fix.md`), and the
  `RADIANCE_DENSE_BF16_NAX=0` rollback path never allocates it.
- No `tools/bench160.mm` committed (the staging/MMA split bench lived in `~/m160/bench160.mm`);
  no MoE/attn kernel touched. Kbench rec74's `mhc_mix hc=8` exact miss and kernels.rkb's 3
  pre-existing fails are unchanged.
- Artifacts: `~/m160/` on the Mac (`prof8k16_{base,after}.log`, `bench160.mm`, prompts, logs,
  `rec160_gemm_nt_bf16.rkb`, coverage), copied host-side under
  `~/.hermes/cache/scratch/m160/`.
