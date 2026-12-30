# 106 — v2.14.0 prefill regression: CED-knob check, gg_wm_kernel even-path restore, GPU A/B/C

**Status:** complete — the CED knob is **not** the floor (`RADIANCE_DS41_CED=0` on 2.14 is 18 % slower
still, 5 201.5 ms); the `gg_wm_kernel` even-path restore puts the GGUF-block WMMA kernels back to
2.13 **instruction-for-instruction** (device-code disassembly) but recovers **nothing**: C 22k
4 438.7 ms ≈ B 4 440.7, 130k 32 171.0 ≈ 32 180.9. Gate `radiance-1214-hip` PASS
(`9fcda5ff5d31f8c6`), host ctest 24/24, hashes bit-exact on both prompts, decode 60.58 tok/s
(+5.24 % vs A). C misses the acceptance (22k ≤ ~4 250 → 4 438.7; 130k ≤ ~31.5 s → 32.17 s):
**not a candidate for promote** — the prefill loss is outside the WMMA kernel body. Daily `:8010`
restored, watchdog active; no merge.

**Result:** `docs/reports/106-2140-prefill-fix.md`. CED check (`ced-window.log`, 22k spec-OFF fixed
prompt, hashes `df50bee4…`/`ff4bad56…` all arms): A freeze 4 092.6 ms · B 103 4 402.9 ms (+7.58 %) ·
B0 103 `RADIANCE_DS41_CED=0` 5 201.5 ms (+27.1 % vs A, **+18.1 % vs B**) → the 2.14 CED split is a
big win, the +7 % floor is not the CED fold; keep `attention.ced_replay: 1`. S1 fix
(`libr4d/r4d_ds41_ggml.hip`, 4+/3−): prefetch clamp is ODD-only again (`pr0` unmin'd, `if constexpr
(ODD) if (prmax < 0) return;`), slab loop unchanged; ODD template kept for q5_1/q8_0. Device-code
proof: `gg_wm_kernel<Q5_K,3,dense,u16>` 4 715 instr A = C (B 4 737), `<Q5_K,3,MOE,u16>` 4 966 = C
(B 4 968), `<IQ3_XXS,3,MOE,u16>` 9 865 = C (B 9 882; one constant-pool offset differs), `<Q8_0,…,u16>`
10 419 = C (B 10 444); all 21 existing-type instantiations match 2.13 symbol sizes. Gate
`9fcda5ff5d31f8c6` PASS (configure 3.1 s, build 809.5 s); ctest `ref_test|arch_test|deepseek41_test|engine_e2e_test`
24/24 passed (29.43 s). A/B/C on `:8011` (spec-OFF exact, 2 tested): A 22k 4 136.6 / 130k 30 789.9 ms,
B 4 440.7 / 32 180.9, C 4 438.7 / 32 171.0 — C/A +7.30 % / +4.49 %, C/B −0.05 % / −0.03 %; decode
(spec-ON) 57.568 / 60.438 / 60.583 tok/s median; `text_sha256 ff4bad56…` and `req_sha256`
`df50bee4…`/`0abe58c8…` identical every arm; smoke health ok all arms. Controls: reverse order
C first 4 406.8, A second 4 108.5; clocks during probe sclk 2.65–2.99 GHz / mclk 1 258 MHz both;
step log identical (6 144×3 + 768 + 13 prefill, then decode); C profile-ops table ≈ B (same per-op
deltas). So S1's body change is a no-op on this path and the regression sits in the 2.14 host/engine
context (see What is left). No merge; daily restored.

**Size:** L · **Base:** `night/105-2140-prefill-diag` (`0bffbf72`) · **Branch:** `night/106-2140-prefill-fix`

## 1. CED-knob check (`a-b-106/ced_check.sh`, `ced-window.log`)

22k fixed cold prompt, spec-OFF, same `arm-exact.yaml` (104's exact recipe, port 8011), 19 213 tokens,
`max_tokens` 16, one request per arm, `cached: 0`:

| arm | binary | CED (`ced=` log) | 22k `prompt_ms` | vs A | `req_sha256` | `text_sha256` |
|---|---|---|---:|---:|---|---|
| A freeze 2.13 | `ds41-1214-…/radiance` `b06288a2…` | `ced=1` | **4 092.6** | — | `df50bee4…` | `ff4bad56…` |
| B 103 2.14 | `103-upstream-2140/build/bin/radiance` `5a8f74aa…` | `ced=1` | **4 402.9** | +7.58 % | `df50bee4…` | `ff4bad56…` |
| B0 103 2.14 CED off | same B binary + `RADIANCE_DS41_CED=0` | `ced=0` | **5 201.5** | +27.10 % (+18.14 % vs B) | `df50bee4…` | `ff4bad56…` |

B0 ≈ B, not A: the ~+7 % floor is **not** the CED fold — CED off is another ~1.1 s worse on this
prompt (the split is a win on 2.14 too). `attention.ced_replay` stays 1.

## 2. S1 fix — `gg_wm_kernel` even-path restore

2.13's `gg_wm_kernel` (`git show 6a406d60:libr4d/r4d_ds41_ggml.hip`) vs the merged one differ in
exactly two runtime-branching spots for even K: `pr0 = min(n0 + …, A.N - 1)` plus `if (prmax < 0)
return;` in the prefetch lambda; the third difference is the compile-time `ODD` slab loop arm. The
new `q5_1`/`q8_0` odd-slab rows still need `ODD`, so it stays and the clamp is restricted to it:

```diff
--- a/libr4d/r4d_ds41_ggml.hip
+++ b/libr4d/r4d_ds41_ggml.hip
@@ -3543,8 +3543,9 @@ __global__ __launch_bounds__(256) void gg_wm_kernel(GgTiledArgs A) {
     /* Weight rows prefetched into L2 three slabs ahead ... */
-    const int pr0 = min(n0 + __builtin_amdgcn_readfirstlane(wave) * 32, A.N - 1);
-    const uint8_t* prow = gg_sptr(wb + (long long)pr0 * A.w_ld);
+    /* The ODD arm clamps its rows (K = 128, S = 1); the even path keeps 2.13's prefetch exactly. */
+    const int pr0 = n0 + __builtin_amdgcn_readfirstlane(wave) * 32;
+    const uint8_t* prow = gg_sptr(wb + (long long)(ODD && pr0 > A.N - 1 ? A.N - 1 : pr0) * A.w_ld);
     const int prmax = __builtin_amdgcn_readfirstlane(A.N - 1 - (n0 + wave * 32));
     const long long psb = A.w_ld / S;
     const int pfl = (int)min(31LL, (2 * psb + 127) / 128);
     auto prefetch = [&](int s) {
-        if (prmax < 0) return;
+        if constexpr (ODD) if (prmax < 0) return;
         const uint8_t* p = prow + (long long)min(s + 3, S - 1) * psb;
```

For `ODD = false` the generated kernel is now 2.13's again. Device-code check (code objects extracted
from each `libr4d.so` with `llvm-objdump --offloading`, disassembled with `llvm-objdump -d`):

| `gg_wm_kernel` instantiation | A (2.13) instr | B (103) instr | C (106) instr | A == C |
|---|---:|---:|---:|---|
| `<GG_Q5_K, MT=3, dense, u16>` | 4 715 | 4 737 | 4 715 | identical |
| `<GG_Q5_K, MT=3, MOE, u16>` | 4 966 | 4 968 | 4 966 | identical |
| `<GG_IQ3_XXS, MT=3, MOE, u16>` | 9 865 | 9 882 | 9 865 | identical (one constant-pool offset) |
| `<GG_Q8_0, MT=3, dense, u16>` | 10 419 | 10 444 | 10 419 | identical |

All 21 existing-type instantiations in C have 2.13's exact symbol sizes; IQ2_XXS was already
identical in B. So the restore is exact — and the timings below show it changes nothing.

## 3. Build, gate, host tests

Worktree build via the harbor recipe (`cmake --build build -j8`, gfx1201 release):

```json
{ "verdict": "pass", "status": "passed", "recipe": "radiance-1214-hip",
  "steps": [ { "id": "configure", "exit": 0, "ms": 3139, "status": "passed" },
             { "id": "build", "exit": 0, "ms": 809527, "status": "passed" } ],
  "digest": "9fcda5ff5d31f8c6" }
```

**Gate digest `9fcda5ff5d31f8c6` — passed** (configure 3 139 ms, build 809 527 ms; evidence
`2026-12-29T05-04-51-468Z-radiance-1214-hip-9fcda5ff5d31f8c6.json`).

Re-run on the final tip (`2811ae51`, source unchanged from the gated build; docs-only commit):
verdict pass, digest `9d2f4aa4b2f2bab8` (configure 673 ms exit 0, build 505 ms exit 0); the recipe
is build-only, so report/task/MEMORY commits do not change the result.

Host ctest on that build:

```bash
ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test|engine_e2e_test' --output-on-failure -j8
```

```text
100% tests passed, 0 tests failed out of 24
Total Test time (real) = 29.43 sec      # arch_test 3.88 s, 8 engine_e2e shards 23–29 s, ref/deepseek41 passed
```

## 4. GPU A/B/C window (`a-b-106/run_all106.sh`, `window.log`)

Arms: A = CURRENT freeze `ds41-1214-v2130-indexer-block-20261228` (`b06288a2…`, home `home/`);
B = 103 build `5a8f74aa…` + `build/radiance_home`; C = 106 build `a1a17e56…` +
`build/radiance_home`. `arm-exact.yaml` = 104's spec-OFF recipe (`prefill-staging: off`,
`num-speculative-tokens: 0`, 6 144 chunk, `RADIANCE_DS41_CED=1`); `arm-speed.yaml` = the daily
spec-ON recipe. Exact arm: `exact_probe.py` (22k + 130k, `max_tokens` 16, `cached: 0`); speed
arm: `decode.py` (3×48 greedy reps). Daily `:8010` down inside the wrapper and restored after.

### Spec-OFF exactness (fixed cold prompts)

| arm | 22k `prompt_ms` | vs A | 130k `prompt_ms` | vs A | `req_sha256` 22k / 130k | `text_sha256` both |
|---|---:|---:|---:|---:|---|---|
| A | **4 136.6** | — | **30 789.9** | — | `df50bee4…` / `0abe58c8…` | `ff4bad565851cbeb…` |
| B | **4 440.7** | +7.35 % | **32 180.9** | +4.52 % | identical | identical |
| C | **4 438.7** | **+7.30 %** | **32 171.0** | **+4.49 %** | identical | identical |

C vs B: −0.05 % (22k), −0.03 % (130k) — no recovery.

### Spec-ON decode (3×48 tokens, median tok/s)

| arm | reps (tok/s) | median | text hash |
|---|---|---:|---|
| A | 48.721 / 57.568 / 59.230 | **57.568** | `49e6c383312d…` |
| B | 51.613 / 60.438 / 61.720 | **60.438** | `49e6c383312d…` |
| C | 51.791 / 60.583 / 61.641 | **60.583** | `49e6c383312d…` |

Smoke: health `{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}` on all six boots
(eA/eB/eC/sA/sB/sC), no OOM, no errors.

### Controls (rule out harness/clock/schedule explanations)

| check | result |
|---|---|
| Arm order (`reverse_check.sh`) | C first **4 406.8 ms**, A second **4 108.5 ms** → no order effect; A is genuinely faster |
| GPU clocks during the probe (`clock_check.sh`) | both arms sclk 2 654–2 986 MHz, mclk 1 258 MHz (rocm-smi samples ~25/s); A 4 100.0 vs C 4 414.1 ms in that window |
| Step schedule (`RADIANCE_LOG_STEPS=1`, `steps_check.sh`) | A and C identical: `prefill q=6144` ×3, `q=768`, `q=13`, then 16 decode steps; A 4 123.5 vs C 4 434.4 ms |
| C profile-ops (`prof_c.sh`, `arm-pC.log`) | table ≈ 105's B: total 17 961.1 vs A 16 740.3 ms (+7.29 %); `moe_gemm_ggml` +356.6, `gemm_nt_ggml` +355.3, `all_reduce` +286.7, `mhc_post_collapse_rmsnorm` +121.3, `attn_sparse_sink` +118.2, `mhc_mix` +116.8, `swiglu_clamped` +43.3, `moe_gather` +42.7; wins kept: `index_score` −298.1, `index_topk` −38.8, `embed_lookup_ggml` −32.3. Per-geometry: q5_K dense +32.8 %/call, iq3_xxs MoE +30 %, iq2_xxs +7.5 %, attn_sparse_sink ratio=1 +33 % vs ratio=2 flat |
| Kernel-body swap (`mix_check.sh`) | cannot mix 2.13/2.14 plugins: `plugin ABI version mismatch` in both directions |
| `rocprofv3 --kernel-trace` attempt (`rocprofc.sh`) | engine deadlocks under the queue interposition (`device advanced nothing for 60 s`), probe RemoteDisconnected; no trace |
| `RADIANCE_AQL_STAMP=1` (`stamps_check.sh`) | only recorded (decode) passes are stamped in this engine (13 passes × 1 275 ops; `gg_wm_kernel`/prefill is live/unrecorded) — decode uses `gg_mr_kernel`/`gg_gemv`, not usable for prefill |

## Verdict

**C is NOT a candidate for promote.** Acceptance vs measured: 22k ≤ ~4 250 → **4 438.7** (miss,
+7.30 % vs A), 130k ≤ ~31.5 s → **32.17 s** (miss, +4.49 %), exact hashes **pass** (both prompts),
decode ≥ 59 tok/s **pass** (60.583). The slice's S1 action is complete and verified (the even-path
WMMA kernels are 2.13's code again), but it is a **measured no-op**: the device code that 105
flagged is now byte-identical to 2.13 and the per-call times are unchanged (q5_K +33 %, iq3_xxs
+30 % with 2.13's exact kernel). The CED knob is ruled out (CED off is worse).

### What is left (for 107)

The prefill regression is in the 2.14 host/engine context, not the kernel body. Facts a follow-up
should start from:

- Identical kernel SASS, identical grid/args *formulas* (`gg_wm_lds`, `gg_wm_mt`, `gg_k`, row
  selection all identical between 2.13 and 2.14), identical step/chunk schedule, identical clocks
  and host/device order — yet per-op device event times are +10–33 % with 100 % repeatability
  (C profile reproduces 105's B profile to ±1 %).
- The +33 % is quant/layout-selective (q5_K dense +32.8 %, iq3_xxs MoE +30 %, attn_sparse_sink
  ratio=1 +33 % (whose source *did* change upstream), q8_0 +10 %, iq2_xxs +7.5 %, q6_K +4.5 %,
  attn_sparse_sink ratio=2 flat) and sits on top of a ~+11 % floor on other heavy kernels
  (`all_reduce`, `mhc_*`, `swiglu`, `moe_gather`, `gemm_nt_f32`).
- Next experiments, cheapest first: (1) print the actual launch arguments for `gemm_nt_ggml q5_K`
  and `moe_gemm_ggml iq3_xxs` on A vs C (`A.x_ld`, `A.w`, `A.w_ld`, grid, lds) — since the SASS is
  identical, a differing activation-row stride / buffer alignment in the 2.14 arena (4.13 → 3.20
  GiB) or a weight-residency difference (VRAM weights 22.85 → 23.78 GiB/rank) is the only way the
  same binary kernel can be 30 % slower; (2) bisect upstream's own merged-file changes in the
  engine's buffer placement (`core/runtime/arena.cpp`, `core/engine_bringup.cpp` weight tiers)
  by pinning A's arena/weights layout under the 2.14 binary; (3) if a kernel swap is wanted for
  bisection, rebuild 2.13's `libr4d` with the 2.14 ABI version instead of swapping `.so`s.

## Artifacts — `/home/don/llms/models/research/radiance/a-b-106/`

`ced_check.sh` / `ced-window.log` / `A-22k.json` `B-22k.json` `B0-22k.json` `arm-c{A,B,B0}.log`;
`arm-exact.yaml` `arm-speed.yaml` `arm-C-prof.yaml`; `probe22k.py` `exact_probe.py` `decode.py`
`run_all106.sh` `window.log` `{A,B,C}-exact.json` `{A,B,C}-decode.json` `{e,s}{A,B,C}-health.txt`
`{e,s}{A,B,C}-arena.txt` `arm-{eA,eB,eC,sA,sB,sC}.log`;
`prof_c.sh` / `prof-c.log` / `C-22k-prof.json` / `arm-pC.log` / `c-vs-a.txt`;
`reverse_check.sh` / `reverse.log` / `{A,C}-rev-22k.json`;
`clock_check.sh` / `clocks.py` / `clock-window.log` / `{kA,kC}-clocks.txt` / `{A,C}-clk-22k.json`;
`steps_check.sh` / `steps-window.log` / `arm-{sA,sC}.log`;
`mix_check.sh` / `mix-window.log` / `mixAk/` `mixCk/` (ABI-mismatch proof);
`rocprofc.sh` / `rocprof.log` / `rpA/` `rpC/`; `stamps_check.sh` / `stamps-window.log` / `stA.csv`
`stC.csv`; `ctest.txt`; `gate.json` absent (digest in evidence dir).
