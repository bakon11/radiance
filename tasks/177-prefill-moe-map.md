# 177 — prefill 32k–64k map: where the wall goes now (attribution, NO-CHANGE)

**Status:** merged · **Size:** S · **Base:** `main` @ `073affbe` (rc5) · **Branch:** `night/177-prefill-moe-map` (tip `119067e0`, review merge, merged `9fe7dcda`, gate `1e1ebe959eb1f09d`)

## Why

RC5 prefill: 2042 / 3073 / 2967 / 2799 / 2827 tok/s at 2k / 8k / 16k / 32k / 64k (BB `rc5-cand-c` /
`rc5-tarball-b`). 3k is met at 8k–16k but **32k and 64k sit at 2.8k** — the open prefill item
("3k @32–64k"). The 164/160 maps only cover 8k: `moe_gemm_ggml` 714 ms/chunk (~190 TOPS,
hardware bound), `gemm_nt_ggml` 385 ms/chunk, `attn_sparse_sink` 380 ms / 8.2k request (13 %),
`mhc_post_collapse_rmsnorm_fold` 126 ms/chunk; 165b/165c retired the 4-sg barrier story. What
*changes with depth* is unknown — that is what decides which lever can buy +7 % at 32k/64k.

## What (map only — no engine/MSL change, expect NO-CHANGE)

1. Profile the current `main` build (`:8020`, the `RADIANCE_LAUNCH_PROBE=1` / `RadMetalStats`
   family sums used in 164 §2, `~/m164/logs/prof8k16_k32.log` for the method) on fresh
   ~8k / 32k / 64k prompts (greedy `max_tokens 4`, cache_n 0), same build, quiet GPU.
2. Tabulate per-depth family sums (ms, % of request wall): `moe_gemm_ggml`, `gemm_nt_ggml`,
   `attn_sparse_sink` (ratio0/1/2), `mhc_*`, `gemm_nt`, rope, sampling, others (top 10).
   Report how the **per-token** cost grows 8k → 32k → 64k and which family drives it.
3. From that: the honest ceiling of the top-3 candidate levers to reach 3k at 32k AND 64k
   (e.g. attention −2× = +X %; chunk size / partial-valid blocks; mhc; dense f32 NAX; MoE sort).
   State the single recommended next slice with its bar.
4. Also note any family whose cost is superlinear in depth (that would be the real target).

## Deliverable

- `docs/reports/177-prefill-map.md` (tables per depth, the recommended lever, the ceiling math),
  `~/m177/` artifacts with the raw logs, Result in task (NO-CHANGE unless something is landed).
- One appended MEMORY line (never rewrite). Gate PASS on the final tip; push fork
  `night/177-prefill-moe-map` (own call, askpass, no -f). **No merge.** Hard stop 60 min.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP — stop it for the
  `:8020` serve and **leave it DOWN** at the end (parent restores). Never touch `:8010`. Never
  run two engines. `:8020` from `deploy/mac/mac-daily.yaml` (sed port 8020, max-num-seqs 4,
  radiance-home `build/radiance_home`), or the `scripts/mac/serve-mac-daily.sh 8020` wrapper
  with `RADIANCE_BIN`. Build `scripts/mac/mac-build.sh` from the worktree; the profile flags are
  the ones 164 used (see `docs/reports/164-prefill-3k.md` §2 and the commit that added
  `RADIANCE_LAUNCH_PROBE`).
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild `CCACHE_DISABLE=1`.
- Harbor hook: never put `git push ... main` or `-f` on a command line; push branch by name.
  `fork` = GitHub; verify `ls-remote fork refs/heads/night/177-prefill-moe-map` == `rev-parse HEAD`.

## Result (NO-CHANGE — map only)

Profiled current `main` (worktree build, unmodified engine) on quiet `:8020` with 164 §2 method
(`--profile-ops` + `RADIANCE_PROFILE_EVERY=1`, warmed serve, fresh 8 175 / 32 109 / 64 188-token
prompts, greedy 4, cache_n 0). Request wall is U-shaped per token: 8k 3 188 ms / 2 564 tok/s,
32k 10 834 ms / 2 964 tok/s, 64k 22 910 ms / 2 802 tok/s (unprofiled base, chunk 6 144). Families
per request wall (8k/32k/64k): `moe_gemm_ggml` 36.0/35.6/32.7 %, `gemm_nt_ggml` 17.6/18.8/17.8 %,
`attn_sparse_sink` 11.9/13.0/12.5 % (r2 7.3/8.7/8.4, r1 4.4/4.0/3.9, r0 0.2/0.3/0.3), `mhc_*`
6.6/7.0/6.6 %, `gemm_nt` 0.5/0.4/0.4 %, rope 3.0/3.2/3.1 %, sampling ~0, other 12.2/18.1/22.5 %.
**`index_score` is the only strongly superlinear family** (83.5 → 1 021.9 → 3 141.1 ms, 2.6 → 9.4 →
13.6 % of wall; per token ×4.8 over ×7.85 tokens, O(N^1.79)), driving the 32k→64k per-token rise
(+17.1 µs/tok); per-full-chunk it rises 43 → 476 ms while moe ~702, gemm_nt_ggml ~385, attn 257→278,
mhc ~144, rope ~58 are flat. 8k→32k gets faster per token because of a **~0.6–0.8 s fixed cost per
prefill chunk** (moe staging ≈296 ms/chunk from 3.7 ms × 80 calls, gnt unpack ≈80, attn ≈56,
embed_lookup_ggml ≈58, mhc ≈30, rope ≈10, f32 ≈15); 11 chunks at 64k carry ~6.4 s in the 22.0 s
profile. Measured config-only chunk ceilings (unprofiled, same build): 8192 → 3 295 / 3 136 tok/s
@32k/@64k, 12288 → 3 553 / 3 398, 16384 → 3 850 / 3 659, and `max-num-batched-tokens: 12288` +
`prefill-span: 2` (interval stays 6144) → **3 424 / 3 364 (PASS both, +15.5 %/+20.0 %)**. Single
kernel-lever ceilings are short at 64k: attention 2× 2 990 (needs 2.10×), `index_score` 2× 3 008,
`mhc_*` zero 3 002, MoE sort zero 2 873, dense f32 NAX zero 2 823. Recommended next slice: **178 —
`max-num-batched-tokens: 12288` + `prefill-span: 2`** (config only), bar ≥3 000 tok/s at BOTH 32k
and 64k (prompt_ms ≤ 10.703 s / ≤ 21.396 s), spec-OFF exactness check or re-baseline for near-tie
drift; fallback chunk 8192. Report `docs/reports/177-prefill-map.md`; artifacts `~/m177/` (raw logs
`prof_all.log`, `chunk_*.log`, `span2_6144.log`, `parsed_all.json`). Mac: `:8020` stopped, daily
`:8000` left down, `:8010` untouched. Gate PASS `402947ef2e05720a` on `29d46c38`; fork
`night/177-prefill-moe-map` pushed; no merge.
