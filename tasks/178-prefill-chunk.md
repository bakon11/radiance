# 178 — prefill chunk 12288 by config: `max-num-batched-tokens: 12288` + `prefill-span: 2` → 3k @32k + 64k

**Status:** merged (review merge, merged `33617a3e`, gate `0de56695a60a7f47`, BB `rc6-cand` confirms: prefill 3218/3654/3654/3525 @8k/16k/32k/64k) — bar MET: config-only prefill chunk 12288 (`max-num-batched-tokens: 12288` + `prefill-span: 2`, `checkpoint-interval: 6144` kept) → 3 419 / 3 366 tok/s @32k/@64k (+15.5 % / +20.0 %), 8k 3 233 (+22.6 %), spec-OFF exact, decode unchanged · **Size:** S · **Base:** `main` @ `9fe7dcda` (rc5 + 177 map) · **Branch:** `night/178-prefill-chunk`

## Why (177 map)

177 measured, same build, quiet `:8020`, fresh prompts `cache_n 0`, unprofiled, chunk 6144 base =
3 188 / 10 834 / 22 910 ms at 8k / 32k / 64k (2 564 / 2 964 / 2 802 tok/s). Chunk size is the only
lever with a large margin at both depths — the per-chunk fixed cost (~0.6–0.8 s: moe staging ~296
ms, gnt ~80, attn ~56, embed_lookup ~58, mhc ~30, rope ~10, f32 ~15; 11 chunks at 64k hold ~6.4 s
of 22.0 s) — and config-only:

- **`max-num-batched-tokens: 12288` + `prefill-span: 2`** (keep `checkpoint-interval: 6144`):
  **3 424 / 3 364 tok/s @32k / @64k** (+15.5 % / +20.0 % vs base).
- Alternative `checkpoint-interval: 12288` + chunk 12288: 3 553 / 3 398 but coarsens the prefix
  resume grid (118 chose 6144) — not the pick.
- Fallback if span-2 hitches the scheduler: chunk 8192 (3 295 / 3 136, +11 % / +12 %).

## What

- Change the shipping default config: `deploy/mac/mac-daily.yaml` `max-num-batched-tokens: 6144 →
  12288`, add `prefill-span: 2` (keep `checkpoint-interval: 6144`) — and check whether any other
  shipped default / doc states the old chunk (grep `6144`, `max-num-batched-tokens`; `docs/GUIDE.md`
  if it documents the daily config). If the engine default (`core/rad_core.h:1120` `max_tok = 2048`)
  is not the daily path, leave it — say so.
- If span-2 shows a scheduler hitch or fails a bar run, land **chunk 8192** alone instead and say
  so (honest fallback, no cherry-pick).

## Bar

- Same quiet `:8020` method as 177 (fresh ~32k and ~64k prompts, `cache_n 0`, greedy 4, unprofiled,
  ≥3 reps): **≥ 3 000 tok/s at BOTH 32k and 64k** (prompt_ms ≤ 10.703 s @32k, ≤ 21.396 s @64k).
  Also report 8k unchanged-or-better.
- **spec-OFF exactness md5** on one doc prompt + one ~8k prompt, old config vs new (greedy, spec
  off) — identical outputs expected (config only); if a near-tie drifts with spec ON, document it
  (177 saw greedy-4 drift across configs, so assert with spec OFF or re-baseline).
- Decode path unchanged: probe step within noise of base (md5/step as 175b did); 4-doc + image
  smoke; no OOM / arena spill in the logs at 64k; memory: no new allocation path expected.
- BB quick is NOT required here (long); report the probe numbers, parent reruns BB.

## Deliverable

- Report `docs/reports/178-prefill-chunk.md` (base vs new table, exactness, memory, smoke),
  Result in task, append ONE MEMORY line (never rewrite), gate PASS on final tip, push fork
  `night/178-prefill-chunk` (own call, askpass, no -f). **No merge.** Hard stop 60 min.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP — stop it for the
  `:8020` serve and **leave it DOWN** at the end (parent restores). Never touch `:8010`. One engine
  at a time. Build `scripts/mac/mac-build.sh` from the worktree; `:8020` via
  `deploy/mac/mac-daily.yaml` copy (sed port 8020 + the config change under test) with
  `radiance-home: build/radiance_home` and `RADIANCE_BIN` or `serve-mac-daily.sh 8020`. Artifacts
  `~/m178/`; 177's harness scripts are in `~/.hermes/cache/scratch/m177/` if reusable.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild `CCACHE_DISABLE=1`.
- Harbor hook: never put `git push ... main` or `-f` on a command line; push branch by name.
  `fork` = GitHub; verify `ls-remote fork refs/heads/night/178-prefill-chunk` == `rev-parse HEAD`.

## Result (MET — config only)

Shipped `deploy/mac/mac-daily.yaml`: `max-num-batched-tokens: 6144 → 12288`, `prefill-span: 2`,
`checkpoint-interval: 6144` kept (comments updated; only file changed, no engine/MSL diff).
`docs/GUIDE.md` `max-num-batched-tokens` 8192 default is the generic engine table and other
shipped `6144` mentions are other models/chunk shapes — all untouched; engine fallback
`core/rad_core.h:1120 max_tok = 2048` is not the daily path — untouched.

Quiet `:8020`, same build (`scripts/mac/mac-build.sh`), fresh nonce prompts, `cache_n 0`, greedy 4,
unprofiled, 3 reps/depth (warm 1 054-tok request first): **base 2 638 / 2 962 / 2 806 tok/s → new
3 233 / 3 419 / 3 366 tok/s at 8k/32k/64k** (mean; +22.6 % / +15.5 % / +20.0 %); prompt_ms medians
2 452 / 9 370 / 19 021 (bar ≤ 10 703 @32k, ≤ 21 396 @64k) — **bar PASS both, 8k better**, all 9
prefill reps ≥ 3 126 tok/s, no scheduler hitch. Spec-OFF exactness identical old vs new: doc
`60676ab8` (16 tok), ~8k `9953b2dc` (16 tok); spec-ON greedy-4 near-tie drift on some reps
(8k r1/r2, 32k r2, 64k r3) documented in the report. Decode probe identical (md5 `53010bc8` ×3,
step 43.6/44.4/44.4 → 43.6/44.3/44.3 ms, tok/step equal). Arena 3.77 → 6.93 GiB, no OOM/spill;
smoke 4 docs coherent + image `Red`. Report `docs/reports/178-prefill-chunk.md`, artifacts
`~/m178/` (Mac + host). Mac: `:8020` stopped, daily `:8000` left down, `:8010` untouched. Gate
PASS `f5989b1a5e65b009` on `d4bed2ba`; fork `night/178-prefill-chunk` pushed, no merge.
