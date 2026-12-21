# 89 — Engram embedding lookups on device (prefill + decode), post-88 step profile

**Size:** L · **Base:** `mac/metal` @ `d57c9dfd` (slice 88 merged) · **Branch:** `night/89-engram-on-device` · **Do NOT merge into `mac/metal`** until the Result is reviewed.

## Where slice 88 left the Mac

- Metal `ds41_index_topk` / `ds41_index_candidates` rewritten as parallel scans: 42.69 → 1.37 ms/call and 7.18 → 0.34 ms/call.
- Spec-OFF decode flat with context: 64.8 ms/tok at ctx 14 vs 55.9 ms/tok at ctx 2337.
- Prefix cache works (turn 2 cache_n 2368 in 0.53 s); `host-pool-mib: 4096 → 8192`, 11,019-tok prompt prefill 93.28 tok/s; turn 2 cache_n 10992.
- Bench after 88 (greedy): 29×37 197.5 tok/s · code 128 tok 26.81 · doc 2337 prefill 72.6 / decode 19.40 · long4k 5414→2048 25.18 (prefill 149.4) · 11k prompt prefill 93.28 / decode 19.17.
- TensorFold live on :8000 for comparison: 29×37 46.5 · code 106.5 · doc 2337 prefill 981 / decode 81.6.

## What the slice-88 profile says (and this slice's job)

From `~/.hermes/cache/scratch/m88prof3.log` (profiled 11k prefill, 5 calls per op, total 39.2 s):

| op | site | total ms (5 calls) | per call |
|---|---|---:|---:|
| `embed_lookup_planes` #47 per_layer_token_embd (n_embd 256, n_vocab 768022850, group 32, bf16) | **host** | 7101.3 | 1.42 s |
| `embed_lookup_planes` #586 per_layer_token_embd (same shape) | **host** | 7089.7 | 1.42 s |
| `gemm_nt_ggml` N=25600 K=6144 q6_K `blk.14.engram_kv` | dev | 883.3 | 177 ms |
| `gemm_nt_ggml` N=25600 K=6144 q6_K `blk.1.engram_kv` | dev | 852.6 | 171 ms |
| `token_map` n_vocab=129280 | dev | 662.6 | 133 ms |
| `embed_lookup_ggml` token_embd q6_K | dev | 213.5 | 43 ms |

The two host-side Engram plane lookups alone are **~36 %** of a profiled 11k prefill. In the older `m88prof.log` (pre-indexer-fix, 40 calls) they were 10.13 s + 8.99 s — the per-step share was never re-measured after 88, so item A is to confirm what dominates *now* on both prefill and decode.

Note: there is already a Metal kernel `embed_planes_m75` (`r4d_rad_embed_lookup_planes`, `libr4d/r4d_ds41_attn_metal.mm:1314`; `"ds_embed_lookup_planes"` in the function-name list ~line 101), plus `libr4d/r4d_rows.cpp` knows `embed_lookup_planes_bf16`. So the question is why the Mac run places the op `host` — weight tier (table in the mapped/host pool?), planner rule (`core/place/planner.h:471`), or dispatch registration.

## Items

**A. Profile the post-88 tree, honestly.** Per-op tables (call count, total ms, µs/call, site, share) for:
  1. an 11,019-token prefill (reuse `~/m87_pfx12k.py` / `m88_prof.py` on the Mac),
  2. 2337-token doc decode, 128 tok, **spec OFF** and **spec ON**,
  3. the short 29×37 prompt as the control.
Pass on the profiler's own caveat (`W per-op timing is on; it adds synchronisations … not comparable with an unprofiled one`): quote unprofiled numbers for the bench table in item C, profiled ones only for the share analysis.

**B. Make the Engram embedding path run on device where it pays.** Start from the two `embed_lookup_planes` host calls; explain exactly why site=host (tier/planner/dispatch), then fix on Metal, general for any model/TP — no special-casing this lab's shapes. Same look at `token_map` and `embed_lookup_ggml` (both already dev) and the two `engram_kv` q6_K GEMMs if they are cheap to include. If a fix that looks obvious is slower or breaks exactness, revert it and say so in the Result (88 did this twice).

**C. Re-bench, same prompts and method as 88:**

| prompt | 88 |
|---|---|
| 29×37 (19 tok) | 197.5 tok/s |
| short code (128 tok) | 26.81 tok/s |
| doc 2337 prefill / decode (128 tok) | 72.6 / 19.40 tok/s |
| long4k 5414 → 2048 | 25.18 tok/s |
| 11,019-token prompt | prefill 93.28 tok/s, decode 19.17 |

Also report spec-OFF vs spec-ON ms/tok at ctx 22 and 2337 (the gap between spec-OFF 55.9 ms/tok at 2.3k and TF's 12 ms/tok is the other open decoder question — if the Engram work leaves the spec-ON/OFF gap as the top item, write that in the Result for slice 90).

**D. Exactness stays.** The four serve answers byte-identical (`1073`; the winter haiku exactly as in 88's Result; `17 multiplied by 23 is **391`; `Hello! How can\n can I help`). kbench every touched row vs libref; rec74 index rows stay 6/6, full rec74 29/30 (the one known pre-existing host `mhc_mix` hc=8 row is fine). Unrelated pre-existing failures: 22 Metal `device_test`, 8 `rec85.rkb` `stream_gate_add`.

**E. Close out.** Harbor gate PASS on this worktree (`bun workflow/src/cli.ts gate radiance-mac --json --repo …` from `~/llms/research/harbor`), commit + push fork `night/89-engram-on-device`, append `## Result` to this file and one slice line to `MEMORY.md`. No merge.

## Ops notes

- Mac: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`. Build: `scripts/mac/mac-build.sh` from the worktree (rsyncs to Mac `~/ai/src/radiance-mac`, cmake `-DRAD_WITH_HIP=OFF -DRAD_WITH_FFMPEG=OFF -DRAD_WITH_METAL=ON`, make -j8). Serve for tests only: `scripts/mac/serve-mac-daily.sh 8020` (substitutes the port); stop it when done. Never touch TensorFold `:8000` (LaunchAgent `local.tensorfold.plist`) or the AMD daily `:8010`.
- Mac disk is tight (~63 GiB free, 97 % full, 476 GiB of stock model trees under `~/ai/models` — leave them alone). Keep scratch files small; delete Mac build scratch you created when done.
- A baseline gate on `d57c9dfd` = the merged 88 gate `2e125ac27341b8b9` already passed — no need to re-gate before the first edit.
- Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git -C <wt> push -u fork night/89-engram-on-device` (retry on Codeberg lock errors). Commit early; an uncommitted worktree is not saved work. Host scratch: `/home/don/.hermes/cache/scratch/`.
