# 91 — Decode step cost at long context (verify-row batch), spec-ON step profiling

**Size:** L · **Base:** `mac/metal` @ `081cd3f6` (slice 90 merged) · **Branch:** `night/91-decode-step-cost` · **Do NOT merge into `mac/metal`** until the Result is reviewed.

## Where 90 left the Mac (gate `aad6a80334edf234` PASS, tip `081cd3f6` / code `3f439d0a`)

- Prefill fixed: tiled Metal GEMMs `gg_tile_dense64` (M≥64: q8_0/q5_K/q6_K bf16, q6_K f32 logits) + `gg_moe_tile32` (T≥24·ne: iq2_xxs/iq3_xxs, BM=32) + 4-head shared-KV `ds_attn_sparse_sink_mh4_768` (nk≤768, M≥8) + `RadFile::open` `MAP_SHARED` (async `MADV_WILLNEED` for the Engram tables). All bit-identical to scalar (bitdiff 0); rec85 gemm/moe 1368/1368; battery contents byte-identical.
- Benches (90): 29×37 **196.7** tok/s · code 128 tok 33.06 · doc 2337 prefill **242.42** / decode **21.87** (45.73 ms/tok) · long4k 5414→2048 prefill 343.29 / decode 24.87 · 11,019 prompt turn 1 **244.58** tok/s (45.05 s), turn 2 cache_n 10992 0.67 s · rec74 29/30 (known host `mhc_mix`), attn 6/6.
- TensorFold `:8000` reference: 29×37 46.5 · code 106.5 · doc 2337 prefill 981 / decode **81.6**.

## The problem slice 91 attacks: decode at long context

Slice-90 diagnosis (`/metrics` deltas, DSpark head window 5, `spec-ngram: 0`, `draft-hybrid: on`, prompt lookup proposed 0/20 — no ≥8-token match):

| ctx | steps | drafted / accepted | ms/step | ms/tok | notes |
|---|---:|---|---:|---:|---|
| 22 | 1 | 5 / 1 (20 %) | 14.6 | **4.87** | vs spec-OFF 50.54 ms/tok → 10.4× |
| 2337 | 20 | 100 / **44 (44 %)** | **131.5** | 41.1 | vs spec-OFF 78.41 (89 baseline) → only 1.9×; yield 3.2 tok/step |

Acceptance does not collapse — the **verify step cost does**: 6 rows (1 token + 5 drafts) in 131.5 ms at ctx 2337 (~21.9 ms/row) vs 14.6 ms for the same 6 rows at ctx 22. Per-token spec-OFF cost only grows ×1.55 (50.54 → 78.41). Two known facts from 89's profile at ctx 2337 spec OFF: named ops summed to only **28.8 ms/step** while the wall was **78.4 ms/tok** — a ~50 ms/step gap the profiler does not attribute; and `index_topk` was ~1.4–1.6 ms/call ×4 (5.4 % each). The tiled GEMM kernels dispatch only at M≥64 (dense) / T≥24·ne (MoE), so the 6-row verify and single-row decode still run the scalar paths.

## Items

**A. Profile the decode step at ctx 2337 on the post-90 tree (write the tables in the Result).**
1. Spec OFF, 1 row: per-op table (calls, ms, ms/step, share) and **wall ms/tok**; reconcile wall vs the sum of named ops and name what is in the gap (instrument the step if the profiler hides it: host sync, cache commit, state update, allocations, `logits`/sampling, memcpy). Do the same at ctx 22 for contrast.
2. Spec ON, q=6 verify step: per-op table, ms/step, and per-row marginal cost; compare q=1 vs q=2 vs q=6 on the same context (how does step cost scale with rows — weight re-read per row? attention per-row? Engram host lookups per row? MoE T growth?).
3. Name the single biggest reducible item for decode at ctx 2337.

**B. Make the long-context decode step cheaper on Metal (general for any model/TP).** Target: doc 2337 decode **≥ 40 tok/s** spec ON (from 21.9; 2×), without touching prefill (242+) and with 29×37 ≈ 197 kept. Likely levers (pick by evidence from A): a small-M tile for dense GEMM (BM=8/16) and MoE for verify rows so weights are read once per step, not per row; per-row attention/verify cost in `attn_sparse_sink` (grid shape for q=6, shared-KV across rows); the unattributed 50 ms/step gap; Engram host lookups per verify row; adaptive draft depth (e.g. drop to 3–4 when measured step cost > yield) is a fallback only if the kernel work is not enough — if used, it must be principled (cost/benefit from measured step time), not a constant. Keep the four greedy answers byte-identical (`1073`; haiku `Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still.`; `17 multiplied by 23 is **391`; `Hello! How can\n can I help`), kbench touched rows vs libref; revert anything slower or inexact and record it.

**C. Re-bench + exactness.** Same prompts/method as 90: 29×37; code 128 tok; doc 2337 prefill + decode; long4k 5414→2048; 11,019 prompt turn 1 + turn 2; spec ON vs OFF ms/tok at ctx 22 and 2337 (steps/drafted/accepted per drafter should be reported again so the before/after verify math is visible). Exactness: six battery contents byte-identical; kbench touched rows vs libref; rec74 index rows 6/6, rec74 29/30; rec85 gemm+moe 1368/1368; rows_ggml 12/12. Pre-existing unrelated: 22 Metal `device_test`, 8 rec85 `stream_gate_add`.

**D. Close out.** Harbor gate PASS on this worktree, commit + push fork `night/91-decode-step-cost`, append `## Result` to this file, one slice line to `MEMORY.md`. No merge.

## Ops notes

- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree (rsync to Mac `~/ai/src/radiance-mac`, `-DRAD_WITH_HIP=OFF -DRAD_WITH_FFMPEG=OFF -DRAD_WITH_METAL=ON`, make -j8). Serve for tests only on `:8020` (`scripts/mac/serve-mac-daily.sh 8020`); stop when done. Never touch TensorFold `:8000` or AMD `:8010`; no host GPU probes/installs.
- Baseline Harbor gate is running in the parent's background; its JSON lands at `/home/don/.hermes/cache/scratch/gate91-pre.json` (`verdict: pass`, `digest`). Poll it before the first edit/Mac build; do not start a second gate.
- Mac memory tight: TF resident leaves `already held` 285–308 GiB; one server on `:8020` at a time, no `ram` placement, no big copies. Mac disk ~76 GiB free; host `/home` ~84 GiB free (delete old `.worktrees/night/*/build-host` only if ENOSPC).
- Mac helpers: `~/m87_pfx12k.py`, `~/m88_long4k2k.py`, `~/mac_battery.py`, `~/m89_spec.py`, `~/ft_probe.py`; copy to `m91_*` if adapted. Host scratch `/home/don/.hermes/cache/scratch/` (`m89/`, `m90/` if present; `gate90-pre.json`).
- Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git -C <wt> push -u fork night/91-decode-step-cost` (retry Codeberg lock errors). Commit early. Task file commit added by the parent before dispatch.
