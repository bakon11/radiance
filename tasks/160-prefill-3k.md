# 160 — prefill 2.5k → 3k tok/s at 8k–64k: profile the band, take one kernel lever

**Status:** ready · **Size:** M · **Base:** `mac/metal` @ `34928ace` (after 159 merge) · **Branch:** `night/160-prefill-3k`

## What

RC3 item 3. BetterBench `--quick` on the 158 build: prefill pp_tps **1707 @2k, ~2530 @8k, 2647 @16k, 2550 @32k, 2605 @64k** (rc2 = same ±noise). Target: **≥ 3000 tok/s at 8k–64k**
(a prompt_ms cut of ~15–17 % at those depths; 8k ≈ 2.33 s → ≤ 1.97 s, 64k kept proportional).

What is already known and landed for long prefill (do not redo):
- 148: dense f32 NAX (gemm_nt_f32 275.8 → 21.9 ms/chunk at 130k, dense sum −30.7 %; whole 130k
  prompt −6.4 %). Rollback `RADIANCE_DENSE_F32_NAX=0`.
- 145: index_score gather q4/uint2 (−26.6 % of the family; 130k prompt −6.4 %; flat at 22k — gate
  off below live 32768).
- 146: MoE wide 64-col warp-active Q128 NAX tile (`RADIANCE_MOE_Q128W=0` rollback).
- 147: sparse-sink DSA single-pass bf16 PV + partial layout (single-seq cbs==ratio lf8).
- Family shares at 130k after those (docs/reports/142, 148): `moe_gemm_ggml` ~830 ms/chunk,
  `gemm_nt_ggml` ~382 ms/chunk, `attn_sparse_sink` ~430 ms/chunk, `mhc_mix` ~124 ms/chunk.
- Concurrency slices 153/158 change the multi-seq band only (not single-stream prefill).

**Method (evidence first, ~20 min):** quiet `:8020` with `profile-ops: true` +
`RADIANCE_PROFILE_EVERY=1`, `max_tokens 4`, fresh prompts of ~8 000 and ~16 000 tokens (nonce
prefix so the prompt is cold), parse the per-op family sums per chunk (the 142/145/148 parse
scripts' approach). Name the top two families at 8k–16k and their ms/chunk; then take the single
biggest lever you can finish in this slice — likely one of:
- `moe_gemm_ggml` at the 8k–64k row counts (extend the 146 wide tile to the shapes that actually
  appear at 8–16k rows, or a Q128 tile for the non-hot experts / smaller M bands; rollback flag),
- `gemm_nt_ggml` q128 tiles at prefill chunk rows (the slice-94/97/148-touched path),
- `attn_sparse_sink` / `mhc_*` only if the profile says they lead.
If the profile shows the biggest family is already near its hardware bound and no lever reaches
the bar, deliver the profile + honest NO-CHANGE (valid result; do not fake a win).

## Acceptance

- Profile table (8k and 16k chunk: family ms/chunk, share) in the report; the measured lever's
  family at least −20 % (stretch −30 %).
- Quiet `:8020` paired **unprofiled** A/B, same build: rollback arm (`<FLAG>=0`) vs default at
  fresh 8k, 16k and (if cheap) 32k prompts — **prompt_ms/tok/s ≥ +12 % (8k and 16k), stretch
  ≥ 3000 tok/s**; decode and 1k prefill unchanged (same-binary numbers); bit-exact or bounded
  tolerance vs base on a committed rec160 kbench fixture (regen ratchets if kernel changed).
  Coherent greedy outputs (md5 vs base when exact).
- Report `docs/reports/160-prefill-3k.md`, Result in task file, one `MEMORY.md` line, gate PASS
  on final tip, push `fork night/160-prefill-3k` (own call, askpass, no -f token). **No merge.**

## Files (bounded)

- `libr4d/r4d_ds41_ggml.metal` / `r4d_ds41_ggml_metal.mm` (or `r4d_ds41_attn.*` if attn leads);
  `data/kbench_rows/rec160_*` + ratchets if the kernel changed; `tools/bench160.mm` only if a new
  row bench is needed; report, task, `MEMORY.md`.

## Harness (same as 155–159)

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. The daily `:8000` is UP when you start —
  stop it before ANY `:8020` serve/build; keep it down; leave it down at the end. Never touch
  `:8010`. Build: `scripts/mac/mac-build.sh` from the worktree (rsyncs --delete into
  `~/ai/src/radiance-mac`). `:8020` from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020,
  sed the `radiance-home:` path), started from a script file with nohup; poll `/v1/models`; kill
  by PID between arms. Gate on final tip: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1
  CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun
  /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD"`; ccache
  `__FILE__` trap: rebuild only the three failing `.o` with `CCACHE_DISABLE=1` and re-gate.
  `fork` = GitHub; askpass handles github.com. Artifacts `~/m160/`.
