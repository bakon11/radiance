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
