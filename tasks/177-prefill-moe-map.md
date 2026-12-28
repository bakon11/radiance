# 177 — prefill 32k–64k map: where the wall goes now (attribution, NO-CHANGE)

**Status:** ready · **Size:** S · **Base:** `main` @ `073affbe` (rc5) · **Branch:** `night/177-prefill-moe-map`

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
