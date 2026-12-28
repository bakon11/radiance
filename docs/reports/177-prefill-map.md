# 177 — prefill 32k–64k map: per-chunk fixed cost is the wall, `index_score` is the depth term (NO-CHANGE)

**Branch:** `night/177-prefill-moe-map` · **Base:** `main` @ `073affbe` (rc5) · **NO-CHANGE** (map only,
no engine/MSL edit; the only build is the worktree's unmodified engine).

**Result (map done, NO-CHANGE):** profiled current `main` on fresh ~8k / 32k / 64k prompts with the
164 §2 method. Request wall is **U-shaped per token**: 8 175 tok **3 188 ms / 2 564 tok/s**, 32 109 tok
**10 834 ms / 2 964 tok/s**, 64 188 tok **22 910 ms / 2 802 tok/s** (unprofiled base, chunk 6144).
`moe_gemm_ggml` (32.7 % of the 64k wall), `gemm_nt_ggml` (17.8 %) and `attn_sparse_sink` (12.5 %) are
flat per token; **`index_score` is the only strongly superlinear family** (83.5 → 1 022 → 3 141 ms;
2.6 % → 9.4 % → 13.6 % of wall; per token ×4.8 for ×7.85 tokens, O(N^1.79)) and drives the 32k→64k
per-token rise; the 8k→32k improvement is the amortisation of a **~0.6–0.8 s fixed cost per prefill
chunk**. Measured config-only ceilings (same build, unprofiled, fresh prompts): chunk
**6 144 → 8 192: 3 295 / 3 136 tok/s @32k/@64k (PASS both)**, **→ 12 288: 3 553 / 3 398 (PASS both,
+20 %/+21 %)**, **→ 16 384: 3 850 / 3 659**, and `max-num-batched-tokens: 12288` + **`prefill-span: 2`**
keeping `checkpoint-interval: 6144`: **3 424 / 3 364 (PASS both, +15 %/+20 %, keeps the 6144 prefix
grid)**. Recommended next slice: **chunk 12288 via `max-num-batched-tokens: 12288` + `prefill-span: 2`**
(bar: ≥3 000 tok/s at 32k AND 64k, prompt_ms ≤ 10.703 s / ≤ 21.396 s). Ceilings of the non-chunk
levers are all short at 64k: attention 2× **2 990** (needs 2.10×), `index_score` 2× 3 008,
`mhc_*` zero 3 002, MoE sort zero 2 873, dense f32 NAX zero 2 823.

## 1. Method (same as 164 §2)

- Worktree built on the Mac (`scripts/mac/mac-build.sh`; source identical to `main` `073affbe`),
  served on quiet `:8020` from a copy of `deploy/mac/mac-daily.yaml` (`port 8020`, `max-num-seqs 4`,
  `radiance-home: build/radiance_home`, `profile-ops: true`) with `RADIANCE_PROFILE_EVERY=1`;
  daily `:8000` stopped for the whole run and left **down**; `:8010` never touched; one engine at a time.
- One warmed serve (`~/m177/logs/prof_all.log`): a fresh 1 053-token warm-up request (pays the
  one-time weight page-in), then fresh **8 175 / 32 109 / 64 188-token** prompts (unique nonce prefix,
  `cache_n 0`), greedy `max_tokens 4`, spec ON. Wall comes from `timings.prompt_ms`.
- Family sums are deltas of the cumulative `--profile-ops` dumps at request boundaries, restricted to
  the prefill-chunk steps (lead steps each > 300 ms; trailing decode/draft steps excluded). The
  profile table covers 87.8 / 96.1 / 95.6 % of the prompt wall (the rest is host/launch/tokenize
  work outside op rows, 4.4 % at 64k); %. of wall below uses `prompt_ms`. Profiled wall
  (3 196 / 10 914 / 23 043 ms) and unprofiled base wall (3 188 / 10 834 / 22 910 ms) agree to
  ≤ 0.7 %, so profiling did not move the request wall here.
- Raw logs / cfgs / prompts / scripts: `~/m177/` on the Mac (copy in `~/m177/` on the host).

## 2. Per-depth family sums (`prof_all.log`, prompt wall = 3 195.9 / 10 913.9 / 23 043.2 ms)

| family (ms, % of request wall) | 8k (8 175) | 32k (32 109) | 64k (64 188) | calls 8/32/64 |
|---|---:|---:|---:|---:|
| `moe_gemm_ggml` | 1 149.9 · 36.0 % | 3 887.6 · 35.6 % | 7 544.5 · 32.7 % | 160/520/880 |
| `gemm_nt_ggml` | 562.6 · 17.6 % | 2 048.4 · 18.8 % | 4 092.3 · 17.8 % | 1 126/3 624/6 202 |
| `attn_sparse_sink` ratio2 | 232.4 · 7.3 % | 951.0 · 8.7 % | 1 936.8 · 8.4 % | 36/108/198 |
| `attn_sparse_sink` ratio1 | 139.3 · 4.4 % | 441.6 · 4.0 % | 888.5 · 3.9 % | 40/120/220 |
| `attn_sparse_sink` ratio0 | 7.8 · 0.2 % | 30.0 · 0.3 % | 59.7 · 0.3 % | 4/12/22 |
| **`attn_sparse_sink` total** | **379.4 · 11.9 %** | **1 422.6 · 13.0 %** | **2 885.0 · 12.5 %** | 80/240/440 |
| `mhc_*` (fold 1 344 of 1 527 at 64k) | 210.2 · 6.6 % | 766.8 · 7.0 % | 1 526.7 · 6.6 % | 180/650/999 |
| `gemm_nt` | 16.8 · 0.5 % | 44.0 · 0.4 % | 84.8 · 0.4 % | 46/193/235 |
| `rope` (rows + rmsnorm_rope) | 95.6 · 3.0 % | 348.3 · 3.2 % | 704.5 · 3.1 % | 289/930/1 576 |
| `sampling` | 0.0 · 0.0 % | 2.4 · 0.0 % | 0.0 · 0.0 % | 0/3/0 |
| `other` (all remaining) | 389.8 · 12.2 % | 1 973.0 · 18.1 % | 5 183.0 · 22.5 % | 1 171/4 225/7 252 |
| **profiled prefill sum** | **2 804.4** | **10 493.0** | **22 020.9** | |

Sampling is host-side (not in the `--profile-ops` table, 0–2 ms in the prompt phase; it belongs to
decode, outside the prefill wall).

### `other` top 10 per depth (ms, % of wall, calls)

| 8k | ms | % | 32k | ms | % | 64k | ms | % |
|---|---:|---:|---|---:|---:|---|---:|---:|
| `embed_lookup_planes` | 95.3 | 3.0 % | `index_score` | 1 021.9 | 9.4 % | **`index_score`** | **3 141.1** | **13.6 %** |
| `index_score` | 83.5 | 2.6 % | `embed_lookup_ggml` | 277.8 | 2.5 % | `embed_lookup_ggml` | 561.1 | 2.4 % |
| `moe_gather_inv` | 68.6 | 2.1 % | `moe_gather_inv` | 254.2 | 2.3 % | `moe_gather_inv` | 512.4 | 2.2 % |
| `embed_lookup_ggml` | 56.8 | 1.8 % | `gemm_nt_f32` | 94.8 | 0.9 % | `index_topk` | 286.0 | 1.2 % |
| `gemm_nt_f32` | 29.7 | 0.9 % | `index_topk` | 74.3 | 0.7 % | `gemm_nt_f32` | 175.8 | 0.8 % |
| `swiglu_clamped` | 18.2 | 0.6 % | `swiglu_clamped` | 69.9 | 0.6 % | `swiglu_clamped` | 144.2 | 0.6 % |
| `index_topk` | 14.4 | 0.5 % | `embed_lookup_planes` | 66.5 | 0.6 % | `embed_lookup_planes` | 130.1 | 0.6 % |
| `stream_gate_add` | 12.2 | 0.4 % | `stream_gate_add` | 48.4 | 0.4 % | `stream_gate_add` | 96.1 | 0.4 % |
| `moe_scatter_inv` | 11.5 | 0.4 % | `moe_scatter_inv` | 30.0 | 0.3 % | `index_candidates` | 64.2 | 0.3 % |
| `cast` | 2.4 | 0.1 % | `index_candidates` | 19.4 | 0.2 % | `moe_scatter_inv` | 54.3 | 0.2 % |

### Per-token cost by family (µs per prompt token; profiled ms / prompt tokens)

| family | 8k | 32k | 64k | ×32k/8k | ×64k/32k |
|---|---:|---:|---:|---:|---:|
| wall (unprofiled base) | 390.0 | 337.4 | 356.9 | 0.87 | 1.06 |
| `moe_gemm_ggml` | 140.7 | 121.1 | 117.5 | 0.86 | 0.97 |
| `gemm_nt_ggml` | 68.8 | 63.8 | 63.8 | 0.93 | 1.00 |
| `attn_sparse_sink` r2 | 28.4 | 29.6 | 30.2 | 1.04 | 1.02 |
| `attn_sparse_sink` r1 | 17.0 | 13.8 | 13.8 | 0.81 | 1.01 |
| `mhc_*` | 25.7 | 23.9 | 23.8 | 0.93 | 1.00 |
| `rope` | 11.7 | 10.8 | 11.0 | 0.93 | 1.01 |
| `gemm_nt` | 2.05 | 1.37 | 1.32 | 0.67 | 0.96 |
| `other` | 47.7 | 61.4 | 80.7 | 1.29 | 1.31 |
| — `index_score` | 10.2 | 31.8 | 48.9 | **3.11** | **1.54** |
| — `index_topk` | 1.8 | 2.3 | 4.46 | 1.31 | 1.93 |
| — `index_candidates` | 0.09 | 0.60 | 1.00 | 6.9 | 1.66 |

**How per-token cost grows 8k → 32k → 64k:** it falls −15.5 % (0.390 → 0.337 ms/tok) because 8k is
two chunks (6 144 + 2 031: the 33 %-row tail is charged near-full per-chunk overhead), then rises
+5.8 % (0.337 → 0.357 ms/tok) because **`index_score` +17.1 µs/tok** (and the rest of the indexer,
`index_topk` +2.2, `index_candidates` +0.4) overruns the `moe_gemm_ggml` amortisation (−3.5 µs/tok).
Every other family is flat or sublinear per token.

## 3. Per-chunk map: what grows with depth (full 6 144-token prefill chunks)

Step deltas of the cumulative profile table (`prof_all.log`), ms per full chunk:

| chunk (depth at start) | chunk ms | moe_gemm | gemm_nt_ggml | attn | `index_score` | mhc_* | rope |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8k #1 (0) | 1 816 | 721 | 384 | 257 | 43 | 143 | 60 |
| 32k #1 (0) | 1 734 | 718 | 383 | 257 | 43 | 143 | 60 |
| 32k #2 (6 144) | 1 849 | 709 | 383 | 265 | 111 | 143 | 58 |
| 32k #3 (12 288) | 1 931 | 705 | 384 | 268 | 179 | 143 | 58 |
| 32k #4 (18 432) | 2 009 | 704 | 385 | 270 | 248 | 143 | 58 |
| 32k #5 (24 576) | 2 086 | 704 | 385 | 272 | 317 | 143 | 58 |
| 32k tail (1 389 rows, 30 720) | 885 | 349 | 129 | 90 | 125 | 50 | 15 |
| 64k #6 (30 720) | 2 084 | 703 | 384 | 273 | 309 | 144 | 58 |
| 64k #7 (36 864) | 2 134 | 703 | 385 | 275 | 351 | 144 | 58 |
| 64k #8 (43 008) | 2 181 | 702 | 385 | 276 | 392 | 144 | 58 |
| 64k #9 (49 152) | 2 234 | 703 | 385 | 277 | 434 | 144 | 58 |
| 64k #10 (55 296) | 2 279 | 702 | 385 | 278 | 476 | 144 | 58 |
| 64k tail (2 748 rows, 61 488) | 1 508 | 503 | 244 | 173 | 280 | 89 | 36 |

- **Only `index_score` (and the indexer tail `index_topk`/`index_candidates`) grows with depth.** From
  chunk 1 to chunk 10 it goes 43 → 476 ms/chunk (11.1×; +68 ms per 6 144 depth up to ~30k, then
  +42 ms per 6 144 depth); its calls stay ~140/chunk, so per-call cost grows 0.31 → 3.40 ms.
  Memory slice 142 saw the same term at 130k (19.7 s, 26.7 % of prefill) — it keeps growing.
- `attn_sparse_sink` creeps 257 → 278 ms/chunk (+8 %) as the top-k 512 selection fills at depth
  (r2 per token +6 % from 8k→64k); that is the "partial-valid block" side, worth ≤1 % wall.
- `moe_gemm_ggml` (~702), `gemm_nt_ggml` (~385), `mhc_*` (~144), `rope` (~58) are flat per full chunk.

## 4. The per-chunk fixed cost (why chunk size is the lever)

Same-request full chunk vs tail (64k #10 2 279 ms / 6 144 rows vs tail 1 508 ms / 2 748 rows = 0.447
of the rows): the tail costs **0.66× a full chunk's time for 0.45× its rows**. Solving
`cost = S + b·rows` per family gives a per-chunk fixed part **S ≈ 0.6–0.8 s**:
`moe_gemm_ggml` ≈ 296 ms (staging only, 3.7 ms × 80 calls — matches slice 134/137's 3.76 ms
stage-only probe), `gemm_nt_ggml` ≈ 80 ms (weight unpack), `embed_lookup_ggml` ≈ 58 ms/chunk,
`attn_sparse_sink` ≈ 56 ms, `mhc_*` ≈ 30 ms, `rope` ≈ 10 ms, `gemm_nt_f32` ≈ 15 ms, `moe_gather_inv`
≈ 7 ms, small ops ≈ 20 ms; plus a small-M tail penalty (~90 ms) on partial chunks. At 64k the 11
chunks therefore carry **~6.4 s of chunk-fixed time inside the 22.0 s prefill profile (29 %)** — the
same effect that makes 8k (2 chunks, one 33 % tail) slower per token than 32k. It is a pure
chunking cost: `moe_gemm_ggml`'s MMA scales with rows while staging (all 384 experts' weights read
and repacked per chunk) does not.

**Measured config-only chunk ceilings** (same build, unprofiled, warmed serve, fresh prompts,
`cache_n 0`, greedy max_tokens 4; geometry line confirms chunks; all completed, no OOM):

| config (`max-num-batched-tokens`, `checkpoint-interval`, span) | p8k ms / tok/s | p32k ms / tok/s | p64k ms / tok/s | Δ vs base @32k / @64k |
|---|---:|---:|---:|---:|
| 6144 / 6144 / 1 (base) | 3 188.2 / 2 564 | 10 834.3 / 2 964 | 22 910.5 / 2 802 | — |
| 8192 / 8192 / 1 | 2 392.8 / 3 416 | **9 745.2 / 3 295** | **20 467.8 / 3 136** | +11.2 % / +11.9 % |
| 12288 / 12288 / 1 | 2 390.3 / 3 420 | **9 038.1 / 3 553** | **18 891.6 / 3 398** | +19.9 % / +21.3 % |
| 16384 / 16384 / 1 | 2 390.2 / 3 420 | **8 340.3 / 3 850** | **17 544.0 / 3 659** | +29.9 % / +30.6 % |
| **12288 / 6144 / span 2** | 2 604.4 / 3 139 | **9 378.1 / 3 424** | **19 080.7 / 3 364** | +15.5 % / +20.0 % |

8k is one chunk for every chunk ≥ 8192 (`max_tok` alone does nothing at interval 6144: `plan_chunk`
splits at the checkpoint interval first, geometry log says so; the span-2 row keeps interval 6 144
for the prefix grid and skips in-span checkpoints). Activation arena grows modestly:
3.77 / 4.82 / 6.93 / 9.04 GiB at 6144 / 8192 / 12288 / 16384 tokens (512 GiB card, 158.65 GiB held).
Greedy-4 content md5s (spec ON, tie-sensitive as in 164/135): p64k `78e17829…` for base and
8192/12288/16384, p32k `317c6ff6…` for base/12288/span2, p8k `757acf6a…` base vs `a4a09a32…` for
8192/12288/16384; drift is on near-ties (span2 p8k/p64k differ) — the next slice must pass a
spec-OFF exactness md5 (or re-baseline) rather than rely on these 4-token strings.

## 5. Honest ceiling of the top-3 candidate levers (prompt wall targets: 32k ≤ 10.703 s, 64k ≤ 21.396 s)

Required saving vs base (unprofiled wall 10 834.3 / 22 910.5 ms): **131 ms (1.21 %) at 32k,
1 514.5 ms (6.61 %) at 64k.** Family ms from the profile above; savings scale 1:1 into the wall
(164's K32 lever validated this: profile-share prediction 2.48 % vs measured 2.46 %).

| single lever (ceiling) | ms @32k / @64k | saved @64k | new 32k tok/s | new 64k tok/s | 3k both? |
|---|---:|---:|---:|---:|---|
| **chunk 8192** (measured) | — | 2 443 | 3 295 | 3 136 | **PASS** |
| **chunk 12288** (measured) | — | 4 019 | 3 553 | 3 398 | **PASS** |
| **chunk 16384** (measured) | — | 5 366 | 3 850 | 3 659 | **PASS** |
| **chunk 12288 + span 2** (measured) | — | 3 830 | 3 424 | 3 364 | **PASS** |
| attention 2× | 1 422.6 / 2 885.0 | 1 442.5 | 3 172 | **2 990** | miss (−0.3 %) |
| attention 2× + mhc 2× | 1 806.0 / 3 648.3 | 2 205.8 | 3 297 | 3 100 | PASS |
| `index_score` 2× | 1 021.9 / 3 141.1 | 1 570.5 | 3 110 | **3 008** | PASS (knife-edge) |
| indexer family 2× (`score`+`topk`+`cand`) | 1 115.7 / 3 491.3 | 1 745.7 | 3 124 | 3 033 | PASS (knife-edge) |
| `mhc_*` 2× | 766.8 / 1 526.7 | 763.3 | 3 072 | 2 898 | miss |
| `mhc_*` zero (ceiling) | 766.8 / 1 526.7 | 1 526.7 | 3 189 | **3 002** | PASS (knife-edge) |
| MoE sort zero (`gather`+`scatter`) | 284.2 / 566.7 | 566.7 | 3 044 | 2 873 | miss |
| dense f32 NAX zero (`gemm_nt_f32`) | 94.8 / 175.8 | 175.8 | 2 990 | 2 823 | miss |

- Attention needs **2.10×** at 64k to pass alone (2× misses by 10 tok/s); a 2× cut is worth only
  +6.3 % of wall at 64k and +6.6 % at 32k.
- `index_score` is the depth-shaped lever (the superlinear term): 2× on score alone is worth +6.9 %
  at 64k (+5.9 % at 32k) — just enough; 2× on the whole indexer is +8.7 %/+8.1 % — safest.
- `mhc_*` zero alone barely passes 64k and is unattainable; MoE sort and dense f32 NAX cannot reach
  3k at 64k even zeroed (they are depth-flat, 2.5 % / 0.8 % of wall).
- Chunk size is the only lever with a **large** margin at both depths; and it is measured, not modelled.

## 6. Recommended next slice

**Slice 178 — prefill chunk 12288 via config: `max-num-batched-tokens: 12288` + `prefill-span: 2`
(keep `checkpoint-interval: 6144`).**
- Measured ceiling: **3 424 tok/s @32k, 3 364 tok/s @64k** (+15.5 % / +20.0 % vs base 2 964 / 2 802),
  fresh prompts, `cache_n 0`, unprofiled, same build. Keeps the 6144 prefix-cache grid (slice 118's
  reason for 6144) and skips in-span checkpoints; the alternative `checkpoint-interval: 12288` +
  `max-num-batched-tokens: 12288` measured **3 553 / 3 398** but coarsens prefix resume to 12 288.
- **Bar:** ≥3 000 tok/s at BOTH 32k and 64k (prompt_ms ≤ 10.703 s @32k, ≤ 21.396 s @64k) on the
  same quiet `:8020` method, config-only (no engine/MSL diff), no OOM/arena spill, decode path
  unchanged, and a spec-OFF exactness check (e.g. doc/prompt md5) or documented re-baseline for
  near-tie drift; conservative fallback if span-2 has a scheduler hitch: chunk 8192 (3 295 / 3 136).
- If the team prefers a kernel lever instead: the target is **`index_score` ≥2.1×** (needs 1 570 ms
  saved at 64k, 511 ms at 32k; the whole indexer 2× is the safer bar) — but its 64k margin is only
  +1–3 %, whereas chunk 12288 gives +13–20 %.

## 7. Artifacts, state

- `~/m177/` (Mac and host copy): `logs/prof_all.log` + `.jsonl` (the per-depth profile/requests),
  `logs/prof_{p8k,p32k,p64k}.*` (first cold probes, superseded by `prof_all`), `logs/chunk_{6144,
  8192,12288,16384}.*` and `logs/span2_6144.*` (config-only chunk ceilings), `cfgs/`, `prompts/`,
  `run177*.py`, `arm177*.sh`, `parse177.py`, `parsed_all.json` (family sums).
- Build: `scripts/mac/mac-build.sh` from this worktree (no source change vs `main` `073affbe`).
  Mac state: no engine on `:8020`, daily `:8000` **down**, `:8010` untouched.
- Gate: PASS `402947ef2e05720a` on `29d46c38` (first attempt FAIL `4afa705ebee51018` was the known
  ccache `__FILE__` trap only: `text_test`/`quant_test`/`recipe_test` objects rebuilt
  `CCACHE_DISABLE=1`, then build-host / build-mac 5.4 s / smoke-mac ok); this docs/gate-hash
  follow-up commit is re-gated on the final tip. Fork `night/177-prefill-moe-map` pushed, no merge.
