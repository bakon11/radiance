# 167 — decode 70 tok/s: cut the serial per-layer chain (fuse small ops / fewer launches)

**Status:** merged · **Size:** M/L · **Base:** `main` @ `bc18ec33` (v2.13.0-rc4) · **Branch:** `night/167-decode-fuse` (NO-CHANGE map, tip `d6daf0cf`, review merge 2026-12-28, merged `f85491f3`, gate `426b459eaf01686f` on main `4a58cfb7`)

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

**Result (bar missed — honest NO-CHANGE with the map; no code change):**

- **Map (quiet `:8020`, doc 120, `RADIANCE_LAUNCH_PROBE=1` / `RADIANCE_METAL_CBTIME=1` /
  `RADIANCE_STEP_TIMING=1`, `~/m167/out/map.log` + `haz.log`):** steady verify pass 0 =
  **808 launches / 665 barriers** in 4 cb commits, 44 encoders, 41 route blits, 2 waitUntilCompleted
  (PLE host_join drains); cb-time **11.77 ms / 259** + **24.38 ms / 520** = **36.15 ms GPU span**;
  enqueue 2.33 ms (2.9 µs/launch); pass −1 11 launches / 8 barriers; drafter pass 1 122 launches /
  98 barriers / 5.375 ms GPU (5.89 ms enqueue). Quiet step 45.6 ms = ~41.5 ms GPU busy (92 %) +
  ~4 ms host/edges. 808 ops/pass = a 40-layer skeleton plus 148 non-skeleton ops (13 layers q8_0
  shared gate_up `gemm_nt_ggml_qk32_gemv`+`swiglu_clamped`, 8 index layer pairs, 2 PLE layers, 3
  early `mhc_mix` layers, tail; per-op counts in the report are probe-dump families, not a closed
  sum). Standard layer chain (17 launches, 14 barriers + hidden slot-list details): pcn fold → gemm_nt_ggml2 → rmsnorm → gemm_nt_ggml_rope → (kv_fs branch) →
  attn_sparse_sink_fold [opaque] → gemm_nt_ggml8 → gemm_nt_ggml_gemv → pcn fold [opaque] →
  gemm_nt_f32 → router_scored_topk → moe_scatter_inv → moe_gemm_ggml_gated_dec256 ∥ shared gated →
  moe_gemm_ggml_dec256 ∥ shared gemv → moe_gather_inv → pcn fold [opaque]. Every scheduled barrier
  is a real clash except o_b←mhc_mix in 3 layers; opaque 122/pass (fold 77, attn_fold 40, mix 3,
  2 others). Family times: moe gated 6.88, moe down 3.28 (~800 GB/s = memory wall), pcn fold 2.13
  (77 calls, ~300 GB/s, 4× fn re-read), rope 1.98, attn 1.79 (~8 TFLOPS), logits 1.68, drafter
  moe_q 1.57, dense gemms ~2.7+0.6.
- **Four lever trials (paired quiet `:8020` same-build, doc 120 greedy × 3 fresh reps, cache 0,
  each compiled then reverted):** (1) `RADIANCE_MOE_SLOTS=0` (80 hidden dispatch + 67 barrier
  drop, 665→598) 45.10/45.86/45.74 → 45.43/46.12/45.89 (+0.26 ms slower, md5 identical);
  (2) slot-list folded into MoE GEMV grid.z with off[] binary search (probe 808→728, 665→598)
  45.18/45.86/45.69 → 45.51/46.18/46.02 (+0.33 ms slower, md5 identical); (3) dense GEMV
  warp-batched W=4/8 columns per TG (logits 129280→16160, gemm_nt_ggml 5120→1280, ggml8 8192→1024)
  45.09/45.76/45.57 → 45.21/45.90/45.70 (+0.13 ms slower, md5 identical) → launch/threadgroup
  overhead is not the drain; (4) fold out-word pairing `ds_pcn_mix_qfwp` (out atomics 4× fewer)
  44.99/45.74/45.53 → 44.79/45.19/45.46 (med −0.34 ms −0.75 %, ulp math + draft-depth md5 drift)
  — reverted.
- **Verdict:** +5 % needs ~2.2 ms of kernel work cut (next: row-shared fold ~1 ms, attn decode tile
  ~0.8, drafter moe_q ~0.7), not a fused small pair (max ~0.2–0.6 ms). Base quiet final build
  (`~/m167/out_base`): step 45.03/45.71/45.55 ms, 59.22/59.67/58.54 tok/s, tok/step
  2.667/2.727/2.667, md5 `92257d74`/`53010bc8`/`93ae9b85`; smoke 4 doc prompts + image "Red"
  coherent; no kernel/MSL/config change → kbench untouched; rollback none needed; `:8020` killed,
  `:8000` down, `:8010` untouched; report `docs/reports/167-decode-fuse.md`; artifacts `~/m167/`;
  gate PASS `2def1f0ab6bbc63e` on `cf26d067` (ccache `__FILE__` trap text/quant/recipe/trigger
  `.o` rebuilt with `CCACHE_DISABLE=1`; build-mac, smoke-mac ok); `dc06f4dc` re-gated
  **c33450495aa8320b PASS**; final code tip `979552cf` gated **259c4d00761bd260 PASS**. After the
  review repair (MEMORY.md restore + wording, docs-only) the branch tip is `85489565`; the merged
  main `4a58cfb7` (167 docs + 168 code, identical 167 code) gated **426b459eaf01686f PASS**;
  fork `night/167-decode-fuse`; no merge by the child (merged by parent `f85491f3`, `cb068ba3b4`).
