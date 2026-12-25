# 128 — prefill, next lever after 127: `attn_sparse_sink` (823 ms / ~26 % of the 22k chunk)

**Status:** open
**Size:** L · **Base:** `mac/metal` @ `54817c03` (127 + both review fixes) · **Branch:** `night/128-prefill-attn`

## What

After 127 the first 22k chunk (env off) is `moe_gemm_ggml` 996.7 ms, `attn_sparse_sink` **823.4 ms** (was 23.6 % of 3490.0, now the top non-MoE family), `gemm_nt_ggml` 584.4 (16.7 %), `gemm_nt_f32` 199.8 (5.7 %), `mhc_mix` 127.7 (3.7 %), `gemm_nt` 106.6 (3.1 %), `rope_rows_roundtrip` 60.8 (1.7 %), `index_score` 56.8 (1.6 %).
127 report (`docs/reports/127-prefill-moe-i8.md`): the whole 823 ms is the 99 `prefill-attn-nax` kernel — 22k has M=22 202, H=64, nk=win 128 + topk 512 = 640 ≤ 768, H%16==0 so NAX dispatches; no dispatch gap. The lever is therefore inside that kernel.

## How

1. **Re-profile** the 22k chunk on top of 127 (short read; do not redo the whole profile). Confirm the `attn_sparse_sink` shares and its kernel/shape.
2. **Pick ONE family and land the biggest lever (≥20 % on that family, ≥5 % on the 22k chunk):** first target `attn_sparse_sink` (99 NAX tile: check its MMA vs apply vs staging time with a probe, like 127 did for the MoE i8 tile). Any other family the fresh profile puts first is allowed, but keep it ONE.
3. Row bench first, then the 22k prefill row A/B (`RADIANCE_PROFILE_EVERY=1` family table), kbench exactness, `docs/reports/128-prefill-attn.md` + Result + MEMORY, gate PASS, push `night/128-prefill-attn`, no merge.

## Constraints

- **Mac is free now.** `ssh -i ~/.ssh/id_ed25519_mac hlabs@192.168.1.165`; `:8020` only, kill after; **`:8000` daily is LIVE** — do not kill it (do not use `pkill -f radiance`; match your own pid/port).
- Shared tree `~/ai/src/radiance-mac`: the main tree may be rsynced/rebuilt by us while you run; re-run your gate after, and `make -C build clean` if a `_r4d_*` dlopen symbol is missing. **After the gate, check `ls -l build/bin/radiance` mtime on the Mac — if it did not move, `rm -f build/bin/radiance && make -C build -j8 radiance`** (known stale-binary trap).
- Repo `/home/don/llms/models/research/radiance-mac`, worktree `.worktrees/night/128-prefill-attn`.
- Commit as baKon <mike.ski83@gmail.com>. Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/128-prefill-attn`.
- Gate: `cd "$PWD" && CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD" --json` — if the host tests fail on `text_test`/`quant_test`/`recipe_test` (ccache `__FILE__` trap) rebuild those 3 objects with `CCACHE_DISABLE=1 ./build.sh --no-hip -b build-host` and re-run.
- Harness: `~/.hermes/skills/software-development/harbor-gate-workflow/references/mac-harness.md`.
