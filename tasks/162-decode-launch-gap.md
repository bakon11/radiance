# 162 — decode launch gap: why 941 launches cost 35.5 ms, then cut it

**Status:** ready · **Size:** M/L · **Base:** `main` @ `b24294cc` · **Branch:** `night/162-decode-launch-gap`

## What

RC4 item 1 / goal decode 70+. 161's profile of the daily M=4 verify step (51.3 ms): kernels
**15.8 ms**, GPU inter-launch wait **35.5 ms** across **941 launches/step** (≈ 37.7 µs/launch). The
math is not the wall; the launch path is. Decode is 61.6 tok/s; 70 needs step 51 → ~45 ms.

**First question (cheap, do it first):** is the 37.7 µs a real Metal dispatch cost, or our own
serialisation? 37.7 µs is far above a same-encoder dispatch (~2–5 µs) — check in the Metal backend
(`libr4d/r4d_metal*.mm`, `r4d_ds41_*_metal.mm`): how many `MTLCommandBuffer`s per step, how many
`computeCommandEncoder`s, any `waitUntilCompleted` / `waitUntilScheduled` / `MTLSharedEvent` waits
per op, `commit` calls, `autoreleasepool`s, `setBuffer` re-binding per op, `dispatchType`
(`MTLDispatchTypeSerial`/`Concurrent`). 941 encoders + 941 commits + waits would explain it.

**Then one lever** (pick by what the map shows):

- If there is a command buffer / wait per op: batch the step's kernels into one (or a few)
  command buffers with `MTLDispatchTypeConcurrent` where the dependency graph allows, memory
  barriers otherwise; wait once at the end of the step. This is the big one — a step with 5–20
  launches instead of 941 should recover most of 35.5 ms.
- If launches are already batched and the 37.7 µs is per-encoder cost: fuse adjacent small
  kernels (mhc fold already; rope+attn; logits+sample) or drop encoders.

Rollback env flag (`RADIANCE_DEC_BATCH=0` or similar) restoring today's behaviour.

## Acceptance

- Short map in the report: command buffers / encoders / waits / commits per step, and where the
  37.7 µs goes.
- One lever, paired quiet `:8020` A/B same build (flag off vs default, doc probe 120 tokens × 3
  fresh reps): **≥ +5 % decode tok/s** (stretch +10 % ≈ 68), tok/step ±2 %, step ms down,
  greedy coherent; if kernels changed, rec162 kbench fixture + floors.
- Correctness is the risk here: barriers must cover true dependencies (attention → mhc → moe —
  check every op's buffers); run the quick quality smoke (HE-lite or 4 doc prompts + 1 image
  if cheap) and say what you ran. Bit-identical is NOT expected for a different schedule; say
  what you verified.
- Report `docs/reports/162-decode-launch-gap.md`, Result in task, one MEMORY line, gate PASS on
  final tip, push fork `night/162-decode-launch-gap` (own call, askpass, no -f). **No merge.**

## Harness (same as 155–161)

- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is UP now (rc3) — stop it
  before serving `:8020`, leave it DOWN at the end (parent restores). Never touch `:8010`.
  One engine at a time; `ps -axo pid,etime,%cpu,command | grep -E 'bench|bin/radiance'` first.
- Build `scripts/mac/mac-build.sh` from the worktree (rsyncs --delete to `~/ai/src/radiance-mac`
  — note: that tree is the DAILY's build; after you finish the parent rebuilds it; do NOT start
  the daily from your build).
- `:8020` from a copy of `deploy/mac/mac-daily.yaml` (sed port 8020, radiance-home to your
  `build/radiance_home`), script+nohup, poll `/v1/models`, kill by PID. Artifacts `~/m162/`.
- Gate on final tip: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts
  gate radiance-mac --repo "$PWD"`; ccache `__FILE__` trap: rebuild only the failing
  text/quant/recipe/trigger `.o` with `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate.
- `fork` = GitHub; askpass answers github.com; verify `ls-remote fork
  refs/heads/night/162-decode-launch-gap` == `rev-parse HEAD`. **Hard stop 110 min**: if the
  batching change is not converging (correctness failing) at 80 min, land the map + NO-CHANGE.
