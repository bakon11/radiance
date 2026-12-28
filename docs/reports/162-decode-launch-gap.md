# 162 — decode launch gap: map of the 941 Launches, NO-CHANGE

**Branch:** `night/162-decode-launch-gap` · **Base:** `main` @ `b24294cc` (rc3, includes 161).
**Rollback:** none — no kernel or schedule change landed (map instrumentation only; off by default).

**Result (NO-CHANGE):** the decode step is **already batched** — the Metal backend keeps **one**
open `MTLCommandBuffer` and **one** `MTLComputeCommandEncoder` per stream and commits only at
sync/event points. A steady `:8020` M=4 verify pass (808 launches) is **4 command buffers / 4
commits / 44 encoders (41 route-copy blits) / 3 event records / 2 `waitUntilCompleted`** — not 941
commits/waits. 161's **37.7 µs/launch** is an artifact of `--profile-ops` itself: its two event
records per op end the encoder and **commit a new command buffer per op** (~1,880 commits/step);
a Metal commit costs ~20 µs host, the GPU (kernel ~10–25 µs) runs behind the commit stream, so the
measured GPU inter-event gap is host commit starvation ≈ 2 commits ≈ 37 µs. In the unprofiled step
the real GPU span is 44 ms for 808 launches ≈ **25 ms kernels + ~19 ms serial-encoder dispatch
drain (~20 µs/launch**, measured by `RADIANCE_DEC_FUSE=0`: +161 launches → +3.57 ms = 21 µs/launch).
Two batching-type levers were measured and missed the ≥+5 % bar: dropping the 40 route-copy
blits/encoders (−0.36 ms, −0.7 %) and `MTLDispatchTypeConcurrent` + barrier per dispatch
(−1.37 ms, −2.8 %; barrierless concurrent deadlocks on per-stream counters). No code change beyond
the map instrumentation; final build smoke 4 doc prompts + 1 image coherent; step median 46.6 ms.

## 1. Map (unprofiled steady decode, final build, `RADIANCE_LAUNCH_PROBE=1`)

Backend `core/device/metal.cpp`: `MStream` keeps `cb` + `enc` open; `rad_metal_dispatch` appends
to the open encoder; `close_cb_locked` / `record_event_locked` are the only commit sites. Launch
probe counters (`RadMetalStats`, added by this slice):

| pass | launches | cb | commits | compute enc | blits | event rec | event waits | cb waits | gates | host enqueue |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pass 0 (verify, M=4) | 808 | 4 | 4 | 44 | 41 | 3 | 0 | 2 | 0 | 2.15 ms (2.7 µs/launch) |
| pass −1 (context) | 11 | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0.01 ms |
| pass 1 (drafter) | 122 | 3 | 3 | 5 | 4 | 1 | 0 | 2 | 0 | 6.0 ms (incl. drains) |
| **step** | **941** | 8 | 7 | 50 | 45 | 4 | 0 | 4 | 0 | ~10 ms host |

- No per-op commit, no per-op wait, no `MTLDispatchTypeSerial/Concurrent` choice (default serial),
  no gates. The 44 compute encoders come from **41 per-layer route-count blits** (`route_report`
  `rad_memcpy_async`, one blit per layer + `route_flush`); each blit ends the compute encoder and
  the next dispatch reopens one — same command buffer, no commit.
- Two `waitUntilCompleted` inside pass 0 are `sync_locked` from the engram host-gather
  `host_join_wait` drains; they split the pass into 3 command buffers (GPU spans 25.9 / 12.7 /
  5.5 ms, ~49 µs/launch uniformly). Occasional steps right after a prefill / mover activity show
  cb 30–74: some `rad_memcpy_async` fall back to the CPU path (`sb == db` / unregistered span) and
  call `sync_locked` per copy; that is transient, not the steady decode path.
- Unprofiled step timing: 47–48 ms = `draft` 44.7 ms (`ADV_ACCEPT` sync waiting for the verify
  pass 38–39 ms + drafter 6 ms) + `ahead` 2.3 ms (next verify encode). Host encode is ~5–10 ms/step.

### Where the 37.7 µs went (it is the profiler, not the launch path)

`--profile-ops` brackets every op with `rad_event_record(a)` / `rad_event_record(b)`
(`core/runtime/issue.cpp`); on Metal `m_event_record` → `record_event_locked` **ends the encoder
and commits** the open command buffer at every record, returning immediately. So the profiled
verify pass becomes ~2 command buffers per op (~1,880 commits / 941 launches) and each op's a-event
is its own signal-only command buffer. Microbench on this Mac (`tools`, standalone):

| bench | per dispatch |
|---|---:|
| 200 dispatches, 1 cb, 1024×128 TG (serial) | 4.1 µs GPU |
| 200 commits, one dispatch each (no event) | **20.5 µs host/commit** |
| 16 buffer bindings (incl. 3 GiB) 1024×128 | 4.1 µs (bindings free) |
| concurrent encoder, no barrier (200×read) | 9.1 µs vs 274.5 µs serial |
| concurrent + `memoryBarrierWithScope` | ≈ serial (4.5 vs 3.9 µs tiny) |

In the profiled run the host commits one command buffer per event record (~20 µs each) while the
kernels average ~10–25 µs; the GPU is starved, and the elapsed between the previous op's b-event
cb end and this op's a-event cb end ≈ 2 host commits ≈ **37 µs/launch**. That reproduces 161's
35.5 ms over 941 launches; the profiled wall step (53.7 ms) equals the unprofiled one only because
both are GPU/commit paced at ~50 ms. **Consequence:** profile-ops kernel event times are usable as
kernel-time estimates (moe_gemm_ggml_gated 6.6–7.1 ms/step, mhc fold now 1.9–2.0 ms after 161,
moe down 3.1–3.3, logits 1.7, rope 1.7, gemm_nt 1.6, drafter moe_q 1.6, attn 0.8–1.1 → ~22–26 ms),
but its `wait` column is the profiling schedule's own commit cost, not the launch path.

### The real unprofiled budget

- GPU span of the verify pass ≈ 44 ms for 808 launches (49 µs/launch), drafter pass 5.5 ms for 122.
- Kernel work ≈ 22–26 ms/step (bench-backed: 143/161 row benches, MoE at ~875–910 GB/s).
- Serial-encoder per-dispatch drain ≈ **20 µs/launch** → 941 × 20 µs ≈ 19 ms/step. Direct
  evidence: `RADIANCE_DEC_FUSE=0` adds ~161 pass-0 launches with near-equal kernel work (143 bench:
  old split pcn 0.0670 vs qf 0.0662 ms, old mix split 0.0523 vs qf 0.0449) and raised step median
  **48.07 → 51.64 ms (+3.57 ms ≈ 21 µs/launch)**. Small-grid kernel dispatch in one encoder is
  4.1 µs, but the real kernels launch large grids (65536×8 microbench: 19.5 µs/dispatch), so the
  drain scales with the previous kernel's grid.

## 2. Levers tried (same build, quiet `:8020`, doc probe 120 tokens greedy, steady-step medians)

| arm | step ms (median, 40+ decode steps) | Δstep | note |
|---|---:|---:|---|
| base (`RADIANCE_DEC_BATCH` absent / serial) | 48.07 | — | final build 46.59 (132 steps smoke); 161 base 50.8 was pre-161 build |
| route-copy blits dropped (`RADIANCE_ROUTE_COPY=0`, test-only) | 47.71 | −0.36 ms (−0.7 %) | 41 blits / 40 encoders → 1 blit / 4 encoders; step unchanged → encoder splits are not the cost |
| concurrent encoder + memoryBarrier per dispatch (test-only) | 46.70 | −1.37 ms (−2.8 %) | outputs coherent; below +5 % bar |
| concurrent encoder, no barriers (test-only) | hang | — | GPU deadlock in dsp_query: Metal does not hazard-track `storageModeShared` buffers (attn SGMM split counters / per-stream `mix_cnt_buf`); would need op-range barriers |
| `RADIANCE_DEC_FUSE=0` (launch-cost ruler) | 51.64 | +3.57 ms | +161 launches → ~21 µs/launch |

Neither scheduling knob reaches the ≥+5 % decode bar (needs ~−2.4 ms step), and both are below the
noise floor of a real win; **NO-CHANGE**. The remaining ≥5 % lever is kernel work or true
dependency-aware concurrency: fuse adjacent small launches (rope+attn, logits+sample), or add a
per-operand read/write-range barrier tracker for `MTLDispatchTypeConcurrent` (Metal's
`rad_kernel_concurrent` promise + schema roles already give the ranges in `haz_note`, but
plugin per-stream scratch such as `mix_cnt_buf` must be treated as opaque). MoE gate_up/down
(~875–910 GB/s) are at the memory wall; logits/rope (640–690 GB/s) and the 95 tiny `gemm_nt_ggml`
(16.6 µs kernel, 1.6 ms/step) are the next kernel targets.

## 3. What landed / verified

- **Code:** map instrumentation only — `RadMetalStats` + `rad_metal_stats()` (`abi/rad_metal.h`,
  `core/device/metal.cpp`, relaxed counters on cb open/commit/encoder/blit/event/wait/gate),
  launch-probe line extended (`core/engine.cpp`), `RADIANCE_METAL_CBTIME=1` prints completed
  command-buffer GPU spans + launch counts (`cb_time_note`, off by default). No kernel, no
  schedule, no math change → output bit-identical by construction; still verified:
  - Greedy doc probe (2346-token prompt, 120 tokens): coherent, 3.3–3.5 s end-to-end; response
    differs across boots only as spec-ON always does (non-seeded acceptance near-ties).
  - Quick quality smoke: 4 doc prompts (KV cache, quantization, prefix caching, MoE router) +
    1 image (1×1 red PNG → `Red`), all coherent on the final build.
  - Step median 46.6 ms, 132 decode steps, no crash.
- **Not done:** paired 3-rep A/B (no lever above the +5 % bar to promote); kbench untouched (no
  kernel changed); no rec162 fixture.
- Report `docs/reports/162-decode-launch-gap.md`; artifacts `~/m162/` (map/cbl/nocopy/barrier/
  fuse0/smoke logs, mbench*.mm, runprobe.py, smoke162.py); fork `night/162-decode-launch-gap`;
  `:8020` killed, `:8000` daily left down, `:8010` untouched; gate **09c94f9d91b53f18 PASS** on
  `03b03b87` (docs-only follow-up re-gated final tip); no merge.

## Harness notes / gotchas

- `--profile-ops` must go in YAML (`profile-ops: true`); the bare CLI flag with `--config` made
  this binary print the config and exit (it is a per-model key).
- Route dictation: Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`; build via
  `scripts/mac/mac-build.sh`; probe config `~/m162/cfg_base.yaml` (`port: 8020`,
  `radiance-home: .../build/radiance_home`); daily `:8000` (pid 43091) stopped before `:8020` and
  left down; one engine at a time.
