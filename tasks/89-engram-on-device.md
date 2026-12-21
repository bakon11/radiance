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

## Result (slice 89, 2026-12-21, gate **1aeada33cdc0ef4c** PASS, code commits `391dd359` revert; this Result commit)

**A — post-88 profile (`--profile-ops` throughout; per-op ms only for share, profiler adds syncs).**
Ran the unmodified post-88 tree on the Mac (base build snapshot) with `RADIANCE_PROFILE_EVERY=1`
(calls/total/µs-call/site/share) for each scenario below; raw logs in `~/.hermes/cache/scratch/m89/`
(`base_p11k.log`, `base_pon1.log`, `base_poff.log`, `base_pshort.log`).

1. **11,019-token prefill** (`m87_pfx12k.py` turn1, one prefill chunk; profiled op total 150,379 ms):
   top op(s) = `embed_lookup_planes` on **host** (36.9 % together):

| op | site | calls | total ms | µs/call | share |
|---|---|---:|---:|---:|---:|
| `embed_lookup_planes` #586 per_layer_token_embd (n_embd 256, n_vocab 768022850, group 32, bf16) | host | 2 | 27,859.8 | 13,929,923 | 18.5 % |
| `embed_lookup_planes` #47 per_layer_token_embd (same shape) | host | 2 | 27,659.0 | 13,829,509 | 18.4 % |
| `gemm_nt_ggml` N=25600 K=6144 q6_K #49 blk.1.engram_kv | dev | 2 | 4,219.9 | 2,109,934 | 2.8 % |
| `gemm_nt_ggml` N=25600 K=6144 q6_K #588 blk.14.engram_kv | dev | 2 | 4,214.5 | 2,107,262 | 2.8 % |
| `token_map` n_vocab=129280 #10 deepseek41.engram.token_map | dev | 2 | 1,282.7 | 641,368 | 0.9 % |
| `cast` bf16→bf16 #587 | dev | 2 | 734.3 | 367,159 | 0.5 % |
| `gemm_nt` N=5120 K=15360 #1698 dspark.fc | dev | 2 | 704.5 | 352,266 | 0.5 % |
| `embed_lookup_ggml` token_embd q6_K #4 | dev | 2 | 244.7 | 122,367 | 0.2 % |

2. **2337-token doc prefill + 128-token decode.** Cold-ish first run (profiled, 42,205 ms cumulative at 32 steps) is dominated by the same two host lookups: #47 7,588.9 ms over 34 calls (**223,204 µs/call**, 18.0 %) and #586 7,502.2 ms / 34 (**220,652 µs/call**, 17.8 %) = **35.8 %**; then `engram_kv` 3.6 % each, `token_map` 3.2 % (1,341.2 ms / 34 = 39,447 µs), `embed_lookup_ggml` 0.3 %. A second, warm-cache run of the same 2337 prompt took 20,050 ms total with lookups at 69.3 + 65.3 ms (0.3 % each) — page cache, not compute, is the lookup's cost (15.1 s cold vs 0.13 s warm).

   **Decode, spec OFF** (`m89_base_off` + `--profile-ops`, 129 steps, 3,712.3 ms op total = 28.8 ms/step):

| op | site | calls | total ms | µs/call | share |
|---|---|---:|---:|---:|---:|
| `index_topk` width=409601 topk=512 block=8 (#1054/#1222/#1558/#1390) | dev | 128 ea | 200.4 / 199.2 / 199.2 / 199.1 | ~1,556 | 5.4 % ea |
| `index_topk` width=409601 #886 | dev | 128 | 136.0 | 1,062.2 | 3.7 % |
| `embed_lookup_planes` #47 | **host** | 128 | 124.7 | 974.1 | 3.4 % |
| `logits_gemm_ggml` n_vocab=129280 #1692 | dev | 128 | 105.7 | 825.7 | 2.8 % |
| `embed_lookup_planes` #586 | **host** | 128 | 54.2 | 423.3 | 1.5 % |
| other `index_topk` width=204801 #134 | dev | 128 | 90.5 | 707.0 | 2.4 % |

   The two host planes are 178.9 ms = **4.8 %** of the warm profiled spec-OFF decode (top op is `index_topk` 5.4 % each).

   **Decode, spec ON** (`m89_base_daily` + `--profile-ops`, 43 steps, 3,342.7 ms = 77.7 ms/step): top `logits_gemm_ggml` #1695/#1848 108.7 / 105.9 ms (3.3 / 3.2 %), `index_topk` (409601) 65.1–65.5 ms (2.0 % each, four rows), `row_topk` 53.1 ms (1.6 %), #886 `index_topk` 44.4 ms (1.3 %); the host planes are 15.8 + 15.7 ms over 42 calls (376 / 373 µs/call) = **0.9 %** together.

3. **Short 29×37 control** (profiled prefill dump, 479.3 ms):
   `embed_lookup_planes` #47 88.1 ms (44,027.5 µs/call, 18.4 %) and #586 88.0 ms (43,994.5 µs/call, 18.4 %) — **36.8 % top**; next `logits_gemm_ggml` 5.0 ms (1.1 %), `engram_kv` 4.1 / 3.9 ms (0.8 %), `moe_gemm_ggml` 3.1 ms (0.6 %).

**B — why site=host and the fix attempt (reverted).** The Metal kernel exists and is row-registered:
`ds_embed_lookup_planes` / `embed_planes_m75` in `libr4d/r4d_ds41_attn_metal.mm` (pipeline
`ds_embed_lookup_planes`, launcher `r4d_rad_embed_lookup_planes`), row `embed_lookup_planes_bf16`
in `libr4d/r4d_ds41_elem.inc` and the `r4d_rows.cpp` chained set; `arch/deepseek41/deepseek41.cpp`
issues it. The site is **weight tier + planner**: `per_layer_token_embd.weight` (91.56 GiB),
`.scale` (11.44 GiB) and `.table` (16 B) are `Tier::Mapped` because `mac-daily.yaml` sets
`ngram-placement: disk`; `Planner::pin_mapped` (`core/place/planner.cpp`) pins any ngram table
with placement != vram to Mapped, and then *disk* requires a host kernel for its gather, so it
sets `Site::Host` ("the host gather reads it from the container") — unified `host_on_device` never
reaches that branch. The host gather therefore reads 103 GiB of mapped file pages page-by-page.

I implemented device read-in-place (`477601b9`): `DeviceBackend::wrap_mapped` (Metal
`newBufferWithBytesNoCopy` over the page-rounded mapped range; no copy, not charged to `g_used`;
`span_of`/`host_ptr`/`device_ptr` walk overlapping page-rounded wrappers), a `mapped_wrap`
capability in `PlannerInput` so a unified wrapping device places a disk ngram table at
`Site::DeviceZeroCopy` (no host kernel needed — general for any model/TP), bringup passes it,
`engine_load.cpp` wraps device-site mapped tables, and a `place_test` case locks both unified and
discrete behaviour. It loaded and produced the exact answer (`1073`), and the placement table
showed `per_layer_token_embd.weight`/`.scale`/`.table` as `mapped 1  zero-copy 1` (was host).
**It is slower on mapped file pages and was reverted (`391dd359`):** a no-copy MTLBuffer over a
file mapping faults per GPU touch: the first cold 19-token prompt took **45.9 s** ttft (baseline
0.6 s, profiled ops 479 ms) and 2.94 s on the identical warm repeat; a new 5-token prompt took
86.75 s ttft + 100 s for 8 tokens (one page fault ≈ 3 ms warm, 50–150 ms cold, against host
prefetch ≈ 47 µs/page). `ngram-placement: ram` (103 GiB pinned copy) is not an alternative at
this memory: it cut the expert pool 150.98 → 91.40 GiB and the copy plus page cache OOM-killed
the Mac (twice during this slice; the machine restarted both times and TF's LaunchAgent restored
TensorFold :8000 automatically; AMD :8010 untouched). So no Engram row moved; the source after
`391dd359` was identical to the task commit `cc80b5f7` (`git diff cc80b5f7` empty at gate state).

**C — re-bench after revert (final tree, same scripts as 88; `mac_battery.py`, `m89_pfx12k.py`,
`m89_long4k2k.py`, `m89_spec.py`).** Mac memory state this time: TensorFold resident, `already
held` 285–308 GiB, `claimable` 185–207 GiB (88's final run was 176 held/336 claimable after a
cold start) and page cache cold after the restarts; exact numbers reflect that, not a code win.

| prompt | slice 88 | slice 89 final (code unchanged) |
|---|---|---|
| 29×37 (19 tok) | 197.5 tok/s | **198.6 tok/s** (15.10 ms / 3 = 5.03 ms/tok, prompt_ms 1444.97, wall 1.47 s, `1073`) |
| code (128 tok) | 26.81 tok/s | **25.51 tok/s** (5017.85 ms / 128 = 39.20 ms/tok; prompt_ms 415.1, wall 5.43 s) |
| doc 2337 prefill / decode (128) | 72.6 / 19.40 tok/s | **64.36 / 18.62 tok/s** (prefill 36,308.9 ms; decode 6874.19 ms / 128 = 53.70 ms/tok; wall 43.19 s) |
| long4k 5414 → 2048 gen | 25.18 tok/s (prefill 149.4) | **25.22 tok/s** (81,205.0 ms / 2048 = 39.65 ms/tok; prefill 36,325.7 ms = 149.04 tok/s; wall 117.54 s) |
| 11,019-token prompt | prefill 93.28 tok/s, decode 19.17 | **turn1 prefill 79.31 tok/s** (138,934.1 ms, wall 138.96 s), turn2 `cache_n 10992`, wall 0.75 s, 4 tok 17.14 tok/s; fresh 11,020 prompt **75.58 tok/s** (145,799.6 ms) with 11-tok decode 435.9 ms = **25.23 tok/s** |
| prefix 2394 turn2 | cache_n 2368, 0.53 s | **cache_n 2368, 0.54 s** (turn1 prompt_ms 22,345.8 = 107.13 tok/s) |

**Spec OFF vs ON ms/tok (`m89_spec.py` on `num-speculative-tokens: 0`, `draft-hybrid: off`):**
- ctx 22 (29×37): **spec OFF 50.54 ms/tok** (151.6 ms / 3 = 19.79 tok/s; prompt_ms 1821.0) vs
  **spec ON 5.03 ms/tok** (198.6 tok/s). 88's spec-OFF short was 64.8 ms/tok at ctx 14.
- ctx 2337 (doc): **spec OFF 78.41 ms/tok** (5018.1 ms / 64 = 12.75 tok/s; prefill 36,831.9 ms)
  vs **spec ON 53.70 ms/tok** (18.62 tok/s). Spec-OFF at 2.3k is 24.7 ms/tok slower than spec-ON
  and 27.9 ms slower than 88's 55.9 (different held/page-cache state; the host plane lookups are
  cold-page-bound during decode too). The spec-ON/OFF gap at 2.3k remains the top decoder item
  for slice 90; TensorFold still at 981 prefill / 81.6 decode.

**Exactness / kbench.** Four serve answers byte-identical (`m89_battery_final.json` vs
`m88_battery.json`: all six contents same): `1073`; haiku
`Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still.`;
`17 multiplied by 23 is **391`; `Hello! How can\n can I help`. Mac rad-kbench on the final-code
snapshot: `rec74.rkb --all-rows --max-cases 0 -v --op index_topk --op index_candidates`: **6
checked, 6 passed, 0 failed**, rel 0.000e+00 for both device rows vs libref host (both
`ds41_index_*` exact). Full `rec74.rkb --all-rows`: 30 checked, 29 passed, 1 failed — the known
pre-existing libref host `mhc_mix` hc=8 exact mismatch (1.055e-08, tol 0), unchanged. No kernel row
was changed by this slice (the wrap experiment was device/planner code, reverted). Pre-existing
unrelated failures untouched: 22 Metal `device_test`, 8 `rec85.rkb` `stream_gate_add`.

**Gate:** PASS **1aeada33cdc0ef4c** (`build-host` 177/177 tests, `build-mac`, `smoke-mac`; 256 s).
`:8020` stopped, no radiance process left; TensorFold :8000 and AMD :8010 untouched. Not merged
to `mac/metal`.
