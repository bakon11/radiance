# 162 — decode launch gap: why 941 launches cost 35.5 ms, then cut it

**Status:** merged · **Size:** M/L · **Base:** `main` @ `b24294cc` · **Branch:** `night/162-decode-launch-gap` (NO-CHANGE + instrumentation; tip `6d87898f`, review `2026-12-28T05-29-31-058Z-night-162-decode-launch-gap-1798434808999.json` merge, merged `70433cb2`, gate `27b93ee3c34a4591`)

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

## Result

**NO-CHANGE with the map (bar ≥+5 % not met by any batching-type lever; no code behavior change).**

- **Map (unprofiled steady `:8020` decode, final build, `RADIANCE_LAUNCH_PROBE=1`):** decode is
  **already batched** — one open `MTLCommandBuffer` + one `MTLComputeCommandEncoder` per stream;
  M=4 verify pass = **808 launches / 4 command buffers / 4 commits / 44 compute encoders /
  41 blits / 3 event records / 0 event waits / 2 `waitUntilCompleted` / ~2.15 ms host enqueue**
  (2.7 µs/launch). The 44 encoders are 41 per-layer route-count blits (`route_report`
  `rad_memcpy_async`) splitting the encoder in the same cb; the 2 waits are engram host-gather
  `host_join_wait` drains. pass −1 (11 launches) 1 cb/0 commits; pass 1 drafter (122) 3 cb/3
  commits/5 enc/4 blits, 6 ms enqueue incl. drains. No per-op commit or wait; default serial
  dispatch type; no gates.
- **37.7 µs/launch is `--profile-ops` itself:** each op gets two `rad_event_record` calls, and
  Metal's `record_event_locked` ends the encoder and **commits** the open command buffer at every
  record (~1,880 commits / 941 launches); a Metal commit costs ~20 µs host (microbench: 200
  commits of 1 dispatch = 20.5 µs each vs 4.1 µs/dispatch in one cb), the GPU runs behind the
  commit stream, and the measured GPU inter-event gap = ~2 host commits ≈ 37 µs (sums to 161's
  35.5 ms). Profiled wall step (53.7 ms) ≈ unprofiled because both are ~50 ms paced. Profile
  kernel times remain usable (~22–26 ms/step: MoE gated 6.6–7.1, mhc fold 1.9–2.0 after 161, MoE
  down 3.1–3.3, logits 1.7, rope 1.7, gemm_nt 1.6, drafter moe_q 1.6, attn 0.8–1.1).
- **Real unprofiled budget:** verify GPU span ≈ 44 ms for 808 launches (49 µs/launch) = ~25 ms
  kernels + **~20 µs/launch serial-encoder drain (~19 ms/step)**. Ruler: `RADIANCE_DEC_FUSE=0`
  (+~161 pass-0 launches, near-equal kernel work) moved step median 48.07 → 51.64 ms (+3.57 ms ≈
  21 µs/launch). Small-grid microbench: 4.1 µs/dispatch serial; big-grid (65536×8): 19.5 µs →
  drain scales with the previous kernel's grid.
- **Levers tried (final build, quiet `:8020`, doc probe 120 tok greedy, median 40+ decode steps):**
  route-copy blits dropped (41 blits/40 encoders → 1/4; test-only env) 48.07 → 47.71 ms
  (−0.36 ms, −0.7 %); `MTLDispatchTypeConcurrent` + barrier per dispatch (test-only env) 48.07 →
  46.70 ms (−1.37 ms, −2.8 %, coherent, below bar); barrierless concurrent **hangs** (Metal does
  not hazard-track shared buffers; attn SGMM split counters / per-stream `mix_cnt_buf` race).
  Both below ≥+5 %; NO-CHANGE.
- **Landed:** map instrumentation only — `RadMetalStats`/`rad_metal_stats` counters +
  extended launch-probe line + `RADIANCE_METAL_CBTIME=1` cb GPU-span print (off by default). No
  kernel/schedule/math change (bit-identical by construction). Verified: greedy doc probe
  coherent (3.3–3.5 s/120 tok); quick quality smoke 4 doc prompts + 1 image (`Red`) coherent;
  step median 46.6 ms over 132 decode steps; no crash. Kbench untouched (no kernel change).
- **Next ≥5 % lever:** kernel work or true dependency-aware concurrency — fuse rope+attn /
  logits+sample, or add per-operand read/write-range barriers for `MTLDispatchTypeConcurrent`
  (ranges exist in `haz_note` via `rad_kernel_concurrent` + schema roles; plugin per-stream
  scratch like `mix_cnt_buf` must be opaque); MoE gate_up/down already at ~875–910 GB/s.
- Report `docs/reports/162-decode-launch-gap.md`; artifacts `~/m162/`; fork
  `night/162-decode-launch-gap`; `:8020` killed, `:8000` left down, `:8010` untouched; gate
  **09c94f9d91b53f18 PASS** on `03b03b87` (docs-only follow-up re-gated final tip); no merge.
