# 167 — decode 70 tok/s: cut the serial per-layer chain (fuse small ops / fewer launches)

**Status:** ready · **Size:** M/L · **Base:** `main` @ `bc18ec33` (v2.13.0-rc4) · **Branch:** `night/167-decode-fuse`

## What

RC5 item 1. RC4 daily: **67.2 tok/s** (BB). 70 needs step 44.4 → ~42.6 ms (−4 %), comfortable
with ≥ +5 % = ~70.5. 162 map: verify step ~44 ms = ~25 ms kernels + ~19 ms serial dispatch drain
(808 launches × ~20 µs big-grid; the in-layer chain is serial — 163's concurrent encoder only
overlaps true branches and cut barriers 844 → 664 for +5 %). Family times (164 profile, verify
band): moe gated 6.6–7.1, moe down 3.1–3.3, mhc fold 1.9–2.0, logits 1.7, rope 1.7,
gemm_nt_ggml 1.6, drafter moe_q 1.6, attn 0.8–1.1 ms.

**Map the layer chain first (30 min):** with `RADIANCE_LAUNCH_PROBE=1` / `RADIANCE_METAL_CBTIME=1`
on quiet `:8020` (flag default), list the longest dependency chain in one decoder layer (ops that
must wait on each other) and the top launch counts. Then ONE lever that shortens it:

- fuse two adjacent small ops into one kernel (candidates: rope + attention; logits + sample;
  mhc fold + post — note 161 already folded `ds_pcn_mix_qfw`), or
- fold a launch pair the hazard table currently serialises (if the map shows a false chain).

Bar: paired quiet `:8020` same-build A/B (doc probe 120 tok greedy × 3 fresh reps, cache 0):
**≥ +5 % tok/s** (→ ~70.5, goal 70), tok/step equal, step ms down, md5 identical across reps,
quick quality smoke (4 doc prompts + 1 image). Rollback env flag. If a kernel changed: rec167
kbench + floors equal base.

## Acceptance

- Chain map in the report (top runs + why).
- One lever (or honest NO-CHANGE with the map at 80 min).
- Report `docs/reports/167-decode-fuse.md`, Result in task, one MEMORY line, gate PASS on final
  tip, push fork `night/167-decode-fuse` (own call, askpass, no -f). **No merge.**

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP (rc4, main
  `6a7ce632`/`bc18ec33`) — stop before serving `:8020`, leave it DOWN at the end (parent
  restores). Never touch `:8010`. One engine at a time. Build `scripts/mac/mac-build.sh` from
  the worktree. `:8020` from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home
  to `build/radiance_home`), script+nohup, poll `/v1/models`, kill by PID. Artifacts `~/m167/`.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: if trigger_test/text/quant/recipe
  fails, delete its `.o` under `build-host/tests/CMakeFiles/` and rebuild with
  `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate (`tokenizer_perf_test` load-flaky,
  re-run once).
- `fork` = GitHub; askpass answers github.com; verify `ls-remote fork
  refs/heads/night/167-decode-fuse` == `rev-parse HEAD`. **Hard stop 110 min.**
