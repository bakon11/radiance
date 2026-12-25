# 128 — prefill, next lever after 127: `attn_sparse_sink` (823 ms / ~26 % of the 22k chunk)

**Status:** done
**Size:** L · **Base:** `mac/metal` @ `54817c03` (127 + both review fixes) · **Branch:** `night/128-prefill-attn`

## Result

`ds_attn_sparse_sink_nax_impl<LF8,KC>` in `libr4d/r4d_ds41_attn.metal` (+90) /
`r4d_ds41_attn_metal.mm` (+20): the 99 prefill NAX tile spent 78 % of its 29.45 ms (M=6144 bench)
in the LF8 key read — the 32-key block's slice decoded once for QK and again for PV through the
256-entry threadgroup e4 table. Landed bit-identical: **KC** (decode once into
`bfloat4 tkey[8][4]`, PV reads `tkey[2c(+1)][2kb(+1)]`), **`e4a`** (E4M3 → float arithmetic, table
gone), all-invalid 32-key block skip (`index_topk` leaves a -1 tail). Row bench 29.46→18.61 ms
(1.58×), 20.83→10.02 (2.08×) at 256 valid keys, bitdiff 0 on 201 M outputs. Same-binary profile
A/B (`RADIANCE_ATTN_KC=0/1`, two pairs): `attn_sparse_sink` 3233/3225 → 2372/2376 ms
(**−26.5 %**, r1 13.1→9.5, r2 29.7→21.6 ms/call), chunk 13159/13126 → 12263/12273 (−6.8/−6.5 %),
`prompt_ms` 22k 13859/13798 → 12967/12966 (−6.4/−6.0 %); kbench floors same on both arms. Report
`docs/reports/128-prefill-attn.md`; code gate `cb41d7ec42eda999` PASS on `c065b27b`; final gate
`b2db64f34d053498` PASS on `93b6d300`; fork `night/128-prefill-attn`; no merge.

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
