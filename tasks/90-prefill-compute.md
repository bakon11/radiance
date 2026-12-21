# 90 — Prefill compute on Metal (dense + MoE GEMMs, attention), Engram cold page-in, long-ctx spec diagnosis

**Size:** L · **Base:** `mac/metal` @ `5ed159f4` (slice 89 merged; code == `d57c9dfd`) · **Branch:** `night/90-prefill-compute` · **Do NOT merge into `mac/metal`** until the Result is reviewed.

## Where 89 left the Mac (gate `1aeada33cdc0ef4c` PASS)

- Slice 89 moved nothing: the Engram `embed_lookup_planes` host cost is **page-in of the 103 GiB disk-mapped tables**, not arithmetic (doc 2337 prefill cold 15.1 s vs warm 0.13 s). A zero-copy Metal wrap over the mapping was slower (GPU page faults, 45.9 s cold ttft) and reverted; `ngram-placement: ram` OOM-killed the Mac twice (expert pool dropped 151 → 91 GiB).
- Bench on the unchanged code (Mac held 285–308 GiB, TF resident): 29×37 **198.6** tok/s · code 128 tok 25.51 · doc 2337 prefill **64.36** / decode 18.62 (53.7 ms/tok) · long4k 5414→2048 25.22 (prefill 149.04) · 11,019 prompt turn 1 **79.31** tok/s (138.9 s), turn 2 cache_n 10992 in 0.75 s.
- Spec ON vs OFF: ctx 22 → 5.03 vs 50.54 ms/tok; ctx 2337 → **53.70 vs 78.41** ms/tok.
- TensorFold live `:8000`: doc 2337 prefill **981** / decode **81.6**; 29×37 46.5; code 106.5.

## Slice-89 profile of the 11,019-token prefill (profiled total 152.8 s, 9 chunk calls)

| op | site | calls | total ms | share |
|---|---|---:|---:|---:|
| `embed_lookup_planes` (#586 + #47) | host | 18 | 55,807 | **36.5 %** |
| `gemm_nt_ggml` | dev | 2170 | 34,144 | **22.4 %** |
| `moe_gemm_ggml` | dev | 720 | 29,562 | **19.4 %** |
| `attn_sparse_sink` | dev | 360 | 14,852 | **9.7 %** |
| `index_topk` | dev | 348 | 1,546 | 1.0 % |
| `cast` · `token_map` · `gemm_nt` | dev | | 1,398 · 1,283 · 1,242 | 0.9 · 0.8 · 0.8 % |
| `mhc_contract` | host | 27 | 780 | 0.5 % |

The three GPU compute families are **~52 %** of a profiled 11k prefill (≈ 78 s; TF's 11k prefill at 981 tok/s would be ≈ 11 s). `deploy/mac/mac-daily.yaml`: `busy-prefill-chunk: 3072`, `host-pool-mib: 8192`, `ngram-placement: disk`, `num-speculative-tokens: 5`, `draft-hybrid: on`.

## Items

**A. Quantify the prefill math (do this first, write it in the Result).** For each of the three families at prefill (M = tokens per call for the 11k run and for a 2337 doc run): which kernel runs, M per call, weight format, weight bytes, FLOPs, measured ms/call, achieved GFLOP/s and GB/s. Name the worst offenders (e.g. `gemm_nt_ggml` rows by shape: `engram_kv` N=25600 K=6144 2.1 s/call, token projections, `logits_gemm_ggml`; `moe_gemm_ggml` gate/up + down per expert set; `attn_sparse_sink`). Say whether each is compute-bound (scalar FMA vs simdgroup matmul?) or bandwidth-bound, and what TF's equivalent per-op time is if cheaply measurable.

**B. Make prefill compute faster on Metal.** Target: doc 2337 prefill **≥ 200 tok/s** (from 64), 11k **≥ 200 tok/s** (from 79); stretch 300. Prefer the general fix in the shared kernels/dispatch — tiled `simdgroup_matrix` (or half8) GEMM for K-quant dequant+matmul at M>1, bigger tiles per threadgroup, fewer dispatches — general for any model/TP, not tuned to one shape. Any change must keep the four greedy answers byte-identical and kbench rows matching libref; revert whatever is slower or inexact and record it. If the honest conclusion is that the kernels are already the right shape and only a rewrite (e.g. a real simdgroup matmul for q6_K) helps, say how big a job that is for slice 91 instead of half-doing it.

**C. Engram cold page-in — one cheap experiment only.** 36.5 % of the profile is `embed_lookup_planes` reading file-backed mapped pages on host. Try a cheap host-side prefetch (`madvise(MADV_WILLNEED)` / `MADV_RANDOM` on the touched row ranges, async prefetch thread, or prefault at load) — keep ONLY if it clearly cuts the cold 11k prefill with no OOM and no regressions; otherwise revert and record. No placement changes (89 closed that door) and no `ram` placement.

**D. Diagnose the long-context spec collapse (diagnosis only).** On the served path at ctx 2337 with spec ON (n-spec 5, draft-hybrid on), report per-drafter acceptance: steps, drafted, accepted, which drafter (DSpark head vs prompt-lookup ngram), and the same at ctx 22. Explain the 5.03 → 53.70 ms/tok story (acceptance × draft verify cost). No code change unless it is a one-liner; write the recommendation for slice 91.

**E. Close out.** Re-bench same prompts as 89 (29×37; code 128 tok; doc 2337 prefill + decode; long4k 5414→2048; 11,019 prompt turn 1 + turn 2), exactness (four answers byte-identical: `1073`; haiku `Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still.`; `17 multiplied by 23 is **391`; `Hello! How can\n can I help`), kbench all touched rows vs libref, rec74 index rows 6/6 + rec74 29/30 (one known host `mhc_mix` hc=8 row), Harbor gate PASS on this worktree, commit + push fork `night/90-prefill-compute`, append `## Result` to this file, one slice line to `MEMORY.md`. No merge.

## Ops notes

- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree (rsync to Mac `~/ai/src/radiance-mac`; cmake `-DRAD_WITH_HIP=OFF -DRAD_WITH_FFMPEG=OFF -DRAD_WITH_METAL=ON`; make -j8; ~12 min). Serve for tests only on `:8020` (`scripts/mac/serve-mac-daily.sh 8020`); stop when done. Never touch TensorFold `:8000` or AMD `:8010`; no GPU probes/installs on the host.
- A Harbor baseline gate is running in the parent's background; its JSON lands at `/home/don/.hermes/cache/scratch/gate90-pre.json` (~15 min; `verdict: pass` + `digest`). Poll it before editing or building on the Mac; do not start a second gate.
- Mac memory is tight: TF resident leaves `already held` 285–308 GiB, `claimable` ~190; 89 OOM-killed the Mac twice — keep tests to one server on `:8020`, no `ram` placement, no big copies. Mac disk ~76 GiB free; host `/home` ~84 GiB free (delete old `.worktrees/night/70..89-*/build-host` only if ENOSPC).
- Mac helpers from 87–89: `~/m87_pfx12k.py`, `~/m88_long4k2k.py`, `~/mac_battery.py`, `~/m89_spec.py`, `~/ft_probe.py` (copy to `m90_*` if adapted). Host scratch: `/home/don/.hermes/cache/scratch/` (`m89/` holds 89's raw profile logs; `gate89-pre.json`).
- Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git -C <wt> push -u fork night/90-prefill-compute` (retry Codeberg lock errors). Commit early. Pre-existing unrelated failures: 22 Metal `device_test`, 8 `rec85.rkb` `stream_gate_add`.

## Result

**Gate:** PASS **aad6a80334edf234** (`build-host`, `build-mac`, `smoke-mac`; 35.7 s, cached). Branch `night/90-prefill-compute`, code commit `3f439d0a`; **not merged** into `mac/metal`; `:8020` stopped, no radiance process left, TensorFold `:8000` / AMD `:8010` untouched.

**A. Prefill math (baseline, slice-89 code).** The 11,019-token prompt is 2 prefill chunks of 6,144 and 4,875 tokens (avg M = 5,509.5); one per-weight prefill call per chunk (2 per weight-layer), decode calls negligible. Baseline profiled total 152,750.7 ms; family aggregates below use `total / 2×nrow` for ms/call, `GFLOP/s = FLOPs/ms`, and **eff GB/s = weight-read bytes (M×N×row_bytes for dense; T×N×row_bytes for MoE; for attn the logical KV bytes read per query-head, 819 KB = 128×1024×2 + 512×544×2) / time** (L2 reuse makes DRAM lower):

| family | type / shape | n rows | prefill calls | ms total | ms/call | GFLOP/s | eff GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| gemm_nt_ggml | q6_K all shapes | 380 | 760 | 31,417 | 41.3 | 3,289 | 1,349 |
| gemm_nt_ggml | q6_K `engram_kv` N=25600 K=6144 (rb 5040 B) | 2 | 4 | 8,451 | **2,113** | **819** | **336** |
| gemm_nt_ggml | q6_K `attn_output_b` N=5120 K=8192 (rb 6720 B) | 27 | 54 | 6,539 | 120.9 | 3,822 | 1,568 |
| gemm_nt_ggml | q6_K `attn_q_b` N=32768 K=1280 (rb 1050 B) | 27 | 54 | 5,722 | 106.0 | 4,360 | 1,788 |
| gemm_nt_ggml | q6_K `ffn_gate_up_shexp` N=4608 K=5120 (rb 4200 B) | 27 | 54 | 3,053 | 56.5 | 4,598 | 1,886 |
| gemm_nt_ggml | q5_K all shapes | 156 | 312 | 7,541 | 24.2 | 4,810 | 1,653 |
| gemm_nt_ggml | q8_0 all shapes | 26 | 52 | 1,451 | 27.9 | 6,989 | 3,713 |
| moe_gemm_ggml | iq2_xxs gate_up N=4608 K=5120 T=33,057 (rb 1320 B) | 36 | 72 | 19,291 | 288.4 | 5,408 | 697 |
| moe_gemm_ggml | iq2_xxs down N=5120 K=2304 T=33,057 (rb 594 B) | 36 | 72 | 10,270 | 131.0 | 5,952 | 767 |
| moe_gemm_ggml | iq2_xxs both | 72 | 144 | 27,149 | 188.5 | **6,205** | 800 |
| moe_gemm_ggml | iq3_xxs gate_up/down | 8 | 16 | 2,413 | 150.8 | **7,758** | 1,485 |
| attn_sparse_sink | ratio 2, win 128 + topk 512 (nk 640) | 18 | 36 | 8,014 | 222.6 | 2,076 | 1,298 |
| attn_sparse_sink | ratio 1, win 128 + topk 512 | 20 | 40 | 6,452 | 161.3 | 2,865 | 1,791 |
| attn_sparse_sink | win-only ratio 0 w128 (big rows) | 2 | 4 | 385.6 | 96.4 | 959 | 959 |
| attn_sparse_sink | win-only ratio 0 w133 (tiny rows) | 3 | 6 | 2.1 | 0.35 | ~58,000 | ~58,000 |
| attn_sparse_sink | all rows | 43 | 86 | 14,854 | 172.7 | 2,428 | 1,518 |

Baseline doc (M=2,337 one chunk; profiled total 37,461 ms) shows the same ordering: q6_K 8,913 ms (2,459 GF/s aggregate; `engram_kv` 2 weights 3,517 ms = 418 GF/s, 171 eff GB/s), iq2_xxs MoE 6,784 ms (5,267 GF/s), attn w128+t512 3,355 ms (2,220 GF/s), q5_K 2,373 ms, iq3_xxs 762 ms, q8_0 384 ms.

**Worst offenders / bottleneck.** `engram_kv` q6_K (N=25600 K=6144) is the single worst row: 2.11 s/call, 819 GF/s, 336 eff GB/s at 0.71 flop/byte (two weights = 8.45 s = 22 % of all gemm time) and plainly DRAM-stream bound on the scalar one-thread-per-output kernel. The general dense scalar path is 0.82–4.9 TFLOP/s (weight-stream/L2 + scalar FMA bound); small-K rows (`attn_q_b` K=1280) reach 4.4 TFLOP/s / 1.8 TB/s eff because L2 reuses one weight row across M threads. MoE iq2_xxs is compute-bound at ~5.4–6.2 TFLOP/s (scalar FMA; sorted routing gives its 800 GB/s eff, below dense's 1.5 TB/s), not weight-stream bound. `attn_sparse_sink` is 2.4 TFLOP/s / 1.5 TB/s logical (KV latent is shared across all 64 heads but each (row,head) threadgroup re-reads it; hits L2 across heads). TF's per-op time is not exposed in a single cheap probe (its live doc 981 tok/s = 2.4 s total); no TensorFold changes made.

**B. Metal prefill compute (tiled GEMM + 4-head shared-KV attention), commits `3f439d0a`.** Two general kernels added in `libr4d/r4d_ds41_ggml.metal` / `.mm`: (1) `gg_tile_dense64<T,F32>` — BM=64×128-col threadgroup tile for q8_0 / q5_K / q6_K bf16 and q6_K f32 logits, dispatched for M≥64; one slab of 32 K-values in weight-layout group order staged to threadgroup, each thread chains its 4×4 outputs in `gg_dot`'s exact 8-term group order → byte-identical bf16; standalone harness: bitdiff **0** vs scalar on q8/q5/q6 large shapes and edge M=70/130 odd-N shapes, 14.5–14.7 TFLOP/s (q6 6144×25600×6144 133.1 ms = 14,518 GF/s; q8 19.7 ms = 14,688 GF/s). (2) `gg_moe_tile32<T>` — BM=32×128 tile per expert's sorted row block, global slot order over `ceil(cnt/32)` blocks (nslots = ceil(T/32)+ne bound; idle slots scan and exit), `iq2_xxs`/`iq3_xxs`, dispatched when T ≥ 24×ne; standalone bitdiff **0** vs scalar iq2/iq3 and 13.05–13.3 TFLOP/s (BM=32 chosen over BM=64 for MoE because real chunks are ~96/76 rows per expert so 32-row tiles pad less). Also `ds_attn_sparse_sink_mh4_768` in `libr4d/r4d_ds41_attn.metal` / `.mm`: 4 heads per 640-thread threadgroup share each KV key's load + dequant (window bf16 and e4m3 lf8 path) and softmax/output value read; per-head score/output summation order preserved; dispatched for nk ≤ 768 and M ≥ 8 (grid M×(H/4), H=64 → 16); standalone bitdiff **0/33,554,432** at M=1024 and 2.73× faster (32.05→11.72 ms), M=64 0/2,097,152 and 2.60× (2.52→0.97 ms). All other rows/dispatch untouched (M=1/M=2..6 decode paths unchanged).

Post-change profiled 11k (total 75,095 ms): `gemm_nt_ggml` 40,409→13,140 (3.08×), `moe_gemm_ggml` 29,562→14,022 (2.11×), `attn_sparse_sink` 14,854→5,933 (2.50×). Profiled doc8 (total 12,650 vs 37,461): gemm 11,670→2,793 (4.18×), moe 7,545→4,255 (1.77×), attn 3,426→1,908 (1.80×).

**C. Engram cold page-in: one experiment, KEPT.** `RadFile::open` mapped the `.rad` with `MAP_PRIVATE`; on Darwin `MADV_WILLNEED` (the existing Engram `rowprefetch` hint) faults private-map pages synchronously (~35 µs/page) whereas shared clean file pages hint asynchronously (~7 µs/page; ioprobe3c); switched `mmap` to `MAP_SHARED` (PROT_READ only; `MADV_DONTNEED` still drops it), one line + comment in `core/format/radfile.cpp`. No placement change, no new thread, no `ram`. Effect: profiled `embed_lookup_planes` 11k 55,807→31,994 ms (1.74×; still top family 42.6 % of a profiled 11k); profiled doc 11,695→1,067 ms (11×, warm-cache state caveat). Controlled A/B on the same code state (built B-only with `MAP_PRIVATE` vs B+C `MAP_SHARED`): 11k prefill **94.86 s** (MAP_PRIVATE) vs **45.05 s** (MAP_SHARED) → C saves ~50 s; doc8 profiled **27.49 s** vs **12.62 s**; no OOM (free pages dipped to ~0.8 M×16 KiB = 13 GiB, swap used 14.5 MB, no kill), decode battery all faster (doc decode 53.7→45.7 ms/tok; code 39.2→30.2; haiku 109.7→81.4), long4k decode 24.87 vs 25.22 (+1.4 % noise/minor; no other regression found) → keep. The microbench's 5× async advantage is partly diluted at scale (31,994 ms of 995k Engram page-in still page-cache/VM limited).

**D. Long-context spec collapse — diagnosis only.** Fresh serve requests with `/metrics` deltas on the new build (DSpark head window 5, `draft-hybrid on`, spec-ngram 0):
- **ctx 22** (19-token prompt, 3 generated): 1 decode step (issued ahead; total 2 steps incl prefill); **DSpark head drafted 5, accepted 1** (pos0 1/1; pos1 reached 1); prompt-lookup proposed **0** (`hybrid_lookup=0`, `hybrid_head=0` — the step was ahead); 3 tokens in 14.6 ms → **4.87 ms/tok** (205.5 tok/s by N/ms). 89 spec-OFF at this ctx 50.54 ms/tok → 10.4× benefit.
- **ctx 2337** (fresh 2,343-token variant of doc, 64 generated): **20 decode steps** (18 issued ahead, 2 planned after commit), all 20 proposals from DSpark head; **drafted 100 (5×20), accepted 44 (44.0 %)**; per position reached/accepted 20/17 (0.85), 17/11 (0.65), 11/7 (0.64), 7/5 (0.71), 5/4 (0.80); emitted 64 tokens in 2,630.9 ms → **131.5 ms/step, 41.1 ms/tok (24.33 tok/s)**. Prompt lookup proposed **0** (`lookup_proposals=0`, `hybrid_lookup=0`, `hybrid_head=2` on the 2 full steps, `hybrid_unahead=1`; no ≥8-token match in these prompts).
- Story: acceptance does **not** collapse (44 % long vs 20 % short). The verify **step cost** does: spec step 14.6 ms at ctx 22 → **131.5 ms** at ctx 2337 (×9.0), while a plain spec-OFF token is 50.54→78.41 ms/tok (×1.55; 89 baseline). Yield = 1+0.44×5 = 3.2 tok/step → 3.2/131.5 ms = 24.3 tok/s vs plain 1/78.4 = 12.75 tok/s (1.9×) — vs ~10× at ctx 22; 89's spec-ON 53.7 ms/tok gives only 1.46×. So it is the 6-row verify forward (attention/Engram host lookups per row) scaling with context/verify rows, not drafter rejection; the 5×5 acceptance makes a 5-deep verify only ~1.6× cheaper per token than plain. Recommendation for slice 91: attack the verify-step cost at long ctx (batch verify rows through cheaper attention/MoE decode rows; measure q=6 vs q=1 step cost and host lookup share; consider step-cost gating/adaptive draft window, e.g. depth 3-4 when measured step cost > yield; lower hybrid match threshold only if lookup matches exist, which they did not here — prompt lookup was 0/20 steps). Diagnosis only, no code change.

**E. Bench (Slice 89 → Slice 90, greedy, same prompt families):**

| prompt | 89 | 90 | notes |
|---|---|---|---|
| 29×37 (19 tok) | 198.6 tok/s (5.03 ms/tok) | 196.7 tok/s (5.08 ms/tok; API 131.2) | `1073`; prompt_ms 1,887 vs 1,445 (faster code affects cache state) |
| code 128 tok | 25.51 tok/s (39.2 ms/tok) | **33.06 tok/s** (30.24 ms/tok) | content identical; prompt_ms 295.9 |
| doc 2337 prefill / decode 128 | 64.36 / 18.62 tok/s (53.70 ms/tok) | **242.42 / 21.87** tok/s (45.73 ms/tok) | prompt_ms 9,640.4; pred_ms 5,853.8; content identical |
| long4k 5414→2048 | prefill 149.04 / decode 25.22 | **343.29** / 24.87 | wall 98.14 s; prompt_ms 15,770.8; pred_ms 82,357.3 |
| 11,019 prompt turn1 | 79.31 tok/s (138.9 s) | **244.58 tok/s** (45.05 s) | prompt_ms 45,052.9; turn2 cache_n 10992 wall 0.67 s (prompt_ms 450.8, pred 214.5 ms) |
| TensorFold live | 29×37 46.5 · code 106.5 · doc prefill 981 / decode 81.6 | unchanged (not touched) | 242 vs 981 prefill remains |

**Exactness.** All six battery contents byte-identical to `m89_battery_final.json` (not only the four named answers): `1073`; `Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still.`; `17 multiplied by 23 is **391`; `Hello! How can\n can I help`; plus code and doc texts identical. Prompt-lookup/hybrid content identical. kbench Mac `rad-kbench`: rec74 full 30 checked / 29 passed / 1 failed (known pre-existing libref host `mhc_mix` hc=8, rel 1.055e-08 tol 0); rec74 filtered `--op attn_sparse_sink` 6/6 exact rel 0; rec85 filtered `--op gemm_nt_ggml --op moe_gemm_ggml` **1368 checked, 1368 passed, 0 failed** (worst rel 4.054e-4; note rec85 rows are M=1,2,4,8 so they certify the scalar/mvb paths, while the new tile kernels' exactness is from the standalone harness bitdiff 0 above and the byte-identical serve outputs); `rows_ggml` 12/12 passed. Pre-existing unrelated 22 Metal `device_test`, 8 rec85 `stream_gate_add` not touched. Mac tree restored to the committed MAP_SHARED build (03:06); no server left.

**Commit:** `3f439d0a` (code: ggml.metal/mm tiled kernels, attn.metal/mm mh4 kernel, radfile.cpp MAP_SHARED). No merge into `mac/metal`.
