# 174 — drafter `moe_gemm_q` at ~340 GB/s (1.57 ms, 6 calls) → bandwidth lever

**Status:** ready · **Size:** M/L · **Base:** `main` @ `6a482760` (rc4 + 167..173) · **Branch:** `night/174-drafter-moeq`

## What

RC5 decode kernel work. RC4 daily 67.2 tok/s; after 171 (+1.46 %, step 45.0 ms probe,
59.95 tok/s). 167 family table: **`moe_gemm_q` (drafter, DSpark MoE mxfp4) 1.57 ms over 6 calls,
~340 GB/s** — the only big family far off the ~645–800 GB/s the others reach
(`logits_gemm_ggml` 645, `moe_gemm_ggml_gated` ~800). 161: 6 calls, 1.55 ms, 258 (per-call
bytes/MB — verify). 168 8-slot: 5.6 calls → 11.1 ms at 8 slots (×2!) so it also matters for the
8-slot per-req decode. 167 candidate (c): "drafter `moe_gemm_q` ~0.7 ms".

**Do:** map it (≤25 min): find the Metal `moe_gemm_q` implementation (grep in
`libr4d/r4d_ds41_moe.metal`, `r4d_ds41_ggml*.metal`; the HIP twin is `libr4d/r4d_moe.hip:715+`
`moe_gemm_q_body` / `moe_gemm_q_kernel` — with mod4 expert classes), read the launcher
(libr4d/*.mm) and the drafter call site (3 layers, 6 calls per step — 2 per layer: gate/up and
down?). Why only 340 GB/s: expert scatter/gather (per-token expert rows), uncoalesced weight
reads, mxfp4 dequant cost, too few threadgroups per call (occupancy wave), the mod-4 class
table, or a per-call grid cap. Then ONE lever toward ≥ 550–650 GB/s (≈ 0.8–1.0 ms/step):
coalesce the expert row reads / widen the per-TG tile, raise occupancy (split-K/split-row grid),
or fix the class table if it serialises. Keep a rollback env flag if risky
(suggest `RADIANCE_DRAFTER_MOEQ=0`).

## Bar

- Quiet `:8020` same-build paired A/B (doc probe 120 tok greedy × 3 fresh reps): `moe_gemm_q`
  family **≥ 40 % faster** and step **−0.5 ms or more** (target −0.7), decode **+1.1 % or more**;
  tok/step equal; md5 identical across reps (or honest drift — acceptance counts will show if
  the drafter changed; state draft accepted/total per rep); 4-doc + image smoke; rec174 kbench
  fixtures + floors equal base if MSL math changed (aim bit-exact; dequant order may change
  last-ulp — measure).
- Report `docs/reports/174-drafter-moeq.md`, Result in task, append ONE MEMORY line (never
  rewrite MEMORY.md), gate PASS on final tip, push fork `night/174-drafter-moeq` (own call,
  askpass, no -f). **No merge.** Hard stop 110 min; NO-CHANGE with the measured map is valid.

## Harness

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` UP (main `6a482760`,
  4 slots) — stop before serving `:8020`, leave DOWN at the end (parent restores). Never touch
  `:8010`. One engine at a time. Build `scripts/mac/mac-build.sh` from the worktree. `:8020`
  from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to
  `build/radiance_home`), poll `/v1/models`, kill by PID. Artifacts `~/m174/`; 167/171 probe
  scripts and numbers in `~/m167/`, `~/m171/`. Check for stray spinning bench processes first
  (`ps aux | grep bench`) — 172/173 left deadlocked GPU benches around.
- Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: delete the failing `.o` under
  `build-host/tests/CMakeFiles/` and rebuild with `CCACHE_DISABLE=1 cmake --build build-host -j8`.
- Harbor hook: never put `git push ... main` or `-f` on a command line (even in a chain); push
  the branch by name. `fork` = GitHub; verify `ls-remote fork refs/heads/night/174-drafter-moeq`
  == `rev-parse HEAD`.
