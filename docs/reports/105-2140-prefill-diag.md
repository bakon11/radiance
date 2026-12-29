# 105 — v2.14.0 prefill regression: profile-ops decomposition A/B (22k, spec-OFF)

**Status:** complete — profile-ops A/B on `:8011` decomposes the +6.5 % cold-prefill regression
into (a) the **GGUF-block WMMA family** `moe_gemm_ggml` + `gemm_nt_ggml` = **+701 ms = 61 % of
the +1 146 ms table delta** (q5_K +30–35 %/call, iq3_xxs MoE +30 %, q8_0 +10–12 %, iq2_xxs
+7–9 %, q6_K +4–5 %), plus (b) a broad **~+11 %/call** floor on every other per-layer libr4d
op (all_reduce +11.4 %, mhc_post_collapse_rmsnorm +14.2 %, attn_sparse_sink +11.6 %, mhc_mix
+11.3 %, swiglu +11.7 %, moe_gather +18.2 %), partly offset by 2.14's indexer win
(`index_score` −298 ms / −36 %, call count 2 240→1 464) and `embed_lookup_ggml` (7×/call).
Suspects named with file:line; fix proposal for 106 written (not applied). Daily `:8010`
restored, watchdog active; no merge.

**Branch:** `night/105-2140-prefill-diag` · **Base:** `night/104-2140-window` (`6112ff02`) ·
**Date:** 2026-12-28 · **Size:** M.

## Arms & harness

| arm | binary | sha256 | home | config |
|---|---|---|---|---|
| A base | `ds41-daily/ds41-1214-v2130-indexer-block-20261228/radiance` (2.13.0) | `b06288a274bdc2d3…` | freeze `home/` | `a-b-105/arm-A-prof.yaml` |
| B cand | `103-upstream-2140/build/bin/radiance` (2.14.0 gate build), copied to `a-b-105/cand/radiance` | `5a8f74aac00f81c6…` | whole `build/radiance_home/` copied to `a-b-105/cand/radiance_home` (415 MiB) | `a-b-105/arm-B-prof.yaml` |

Both configs are 104's exact-arm recipe (`arm-A-exact.yaml` / `arm-B-exact.yaml`: `daily-host.yaml`
with `port: 8011`, `prefill-staging: off`, `num-speculative-tokens: 0`, `max-num-batched-tokens:
6144`, `busy-prefill-chunk: 3072`, `RADIANCE_DS41_CED=1`) plus `profile-ops: true` under
`models.DeepSeek-V4.1-Flash`. Same 4 cards (`ROCR 0,1,3,2`), no rebuild of B, no gate (docs-only).

Probe: `a-b-105/probe22k.py` — 104's fixed 22k prompt (`"Exact99 22k fixed prompt.\n"` + 960 unit
lines), `max_tokens: 16`, temperature 0, `cached: 0`, **19 213 tokens**; `req_sha256
df50bee4064659e3…` and `text_sha256 ff4bad565851cbeb…` identical on both arms (bit-exact).

Harness gotcha (cost one window): `stop-arm.sh`'s `systemctl --user stop` ends the engine through
a second SIGTERM (`SA_RESETHAND` → default disposition), so `~Engine` never runs and the
`--profile-ops` final table is never printed (first run: 0 tables in both logs). Sending **one**
`kill -TERM` straight to the `radiance` pid gives the graceful exit and the four rank tables
(second run, 4 tables per arm).

Profiled wall (one request, includes 16 decode tokens): **A 4 333.6 ms → B 4 615.5 ms (+6.51 %)**,
same direction and size as 104's unprofiled +6.47 %.

## Per-op table A vs B (4-rank sum, normalised to each arm's total)

Totals: **A 16 740.3 ms** (4 185.1 ms/rank) → **B 17 886.0 ms** (4 471.5 ms/rank) =
**+1 145.7 ms (+6.84 %)** — the per-op table accounts for the whole regression.
Both arms: identical chunk geometry (`max_tok 6144`, 4 prefill steps) and identical call counts
for every prefill op (attn/mhc/moe 3 200/3 872/6 400 rows), i.e. the same 20 passes (4 prefill +
16 decode) on both sides.

Top regressions (sorted by Δms; Δ%tot = Δms as a share of A's total; Δ/call = per-call change):

| op | A calls | A ms (share) | B calls | B ms (share) | Δ ms | Δ %tot | Δ/call |
|---|---:|---:|---:|---:|---:|---:|---:|
| `moe_gemm_ggml` | 6 400 | 3 849.3 (22.99 %) | 6 400 | 4 202.6 (23.50 %) | **+353.3** | +2.11 pp | +9.2 % |
| `gemm_nt_ggml` | 25 784 | 4 223.8 (25.23 %) | 25 776 | 4 571.9 (25.56 %) | **+348.1** | +2.08 pp | +8.2 % |
| `all_reduce` | 4 112 | 2 575.8 (15.39 %) | 4 112 | 2 870.2 (16.05 %) | **+294.4** | +1.76 pp | +11.4 % |
| `mhc_post_collapse_rmsnorm` | 3 872 | 855.2 (5.11 %) | 3 872 | 976.5 (5.46 %) | **+121.3** | +0.72 pp | +14.2 % |
| `attn_sparse_sink` | 3 200 | 1 023.2 (6.11 %) | 3 200 | 1 142.0 (6.38 %) | **+118.8** | +0.71 pp | +11.6 % |
| `mhc_mix` | 6 400 | 1 036.9 (6.19 %) | 6 400 | 1 154.1 (6.45 %) | **+117.2** | +0.70 pp | +11.3 % |
| `all_gather` | 1 240 | 40.4 (0.24 %) | 1 408 | 83.7 (0.47 %) | **+43.2** | +0.26 pp | +106.9 % |
| `swiglu_clamped` | 6 400 | 367.1 (2.19 %) | 6 400 | 410.1 (2.29 %) | **+43.0** | +0.26 pp | +11.7 % |
| `moe_gather` | 3 200 | 233.8 (1.40 %) | 3 200 | 276.3 (1.54 %) | **+42.5** | +0.25 pp | +18.2 % |
| `gemm_nt_f32` | 3 440 | 328.6 (1.96 %) | 3 440 | 356.3 (1.99 %) | **+27.7** | +0.17 pp | +8.4 % |
| `rope_rows_roundtrip` | 4 160 | 183.6 (1.10 %) | 4 160 | 201.9 (1.13 %) | **+18.4** | +0.11 pp | +10.0 % |
| `ds41_rope_rows` | 3 200 | 57.1 (0.34 %) | 3 200 | 64.5 (0.36 %) | **+7.5** | +0.04 pp | +13.1 % |

Top improvements:

| op | A ms (share) | B ms (share) | Δ ms | Δ %tot | Δ/call |
|---|---:|---:|---:|---:|---:|
| `index_score` | 820.8 (4.90 %) | 522.9 (2.92 %) | **−298.0** | −1.78 pp | −36.3 % |
| `index_topk` | 129.3 (0.77 %) | 90.5 (0.51 %) | **−38.7** | −0.23 pp | −30.0 % |
| `embed_lookup_ggml` | 38.9 (0.23 %) | 5.8 (0.03 %) | **−33.1** | −0.20 pp | −85.2 % |
| `ar_mhc_post_collapse_rmsnorm` | 179.8 (1.07 %) | 165.9 (0.93 %) | **−13.9** | −0.08 pp | −7.7 % |
| `mhc_collapse_rmsnorm` | 41.0 (0.25 %) | 30.3 (0.17 %) | **−10.7** | −0.06 pp | −26.2 % |
| `embed_lookup_planes` | 240.2 (1.44 %) | 233.9 (1.31 %) | **−6.3** | −0.04 pp | −2.6 % |

### Which family carries the +6.5 %?

**The GGUF-block GEMM family** — `moe_gemm_ggml` (+353.3 ms, +2.11 pp) + `gemm_nt_ggml`
(+348.1 ms, +2.08 pp) = **+701.4 ms = 61.2 % of the delta**. Within it the loss is quant-specific
and consistent across shapes (calls and geometry identical A/B):

| quant / path | per-call A → B | Δ/call |
|---|---|---:|
| `gemm_nt_ggml` q5_K (N1024 K4096; N1280 K5120; N5120 K2048; N8192 K1280) | 63.2→84.1; 97.5→126.9; 143.2→193.4; 148.7→201.1 µs | **+30–35 %** |
| `moe_gemm_ggml` iq3_xxs (N4608 K5120; N5120 K2304) | 559.5→726.5; 333.8→430.9 µs | **+30 %** |
| `gemm_nt_ggml` q8_0 (four shapes) | +10.4 / +10.5 / +11.8 / +11.0 % | +10–12 % |
| `moe_gemm_ggml` iq2_xxs (gate_up, down) | +7.7 / +7.3 % | +7–9 % |
| `gemm_nt_ggml` q6_K (eight shapes) | +4.3 to +4.8 % | +4–5 % |
| engram `gemm_nt_ggml` q6_K N25600 K6144 (5 calls, host-weight PCIe-bound) | 17 022→16 876 µs | −0.9 % (flat) |

The rest of the delta (+~850 ms gross) is a **uniform ~+11 % per-call floor on every other
per-layer libr4d kernel** — including kernels whose source is unchanged (`all_reduce` +11.4 %,
`mhc_mix` +11.3 %, `swiglu_clamped` +11.7 %, `moe_gather` +18 %) — net of the indexer/embed gains
(−395 ms). Because the same calls/geometry run on both arms, that floor is not a shape or plan
change: it is either a global execution effect (pass ordering/overlap/AR skew, or a clock/power
difference in the profiled run) or a build/codegen effect on the whole `libr4d.so`. Note the
per-quant ratios argue against a pure clock effect (q6_K +4.4 % vs q5_K +33 %).

Call-count deltas worth knowing (real dispatch changes): `index_score` 2 240→1 464 calls (ratio-2
`row_part` 8..23: 36→9 calls each; ratio-1 `row_part` 6..9: 48→36) and `index_topk` follows —
2.14's `ds_kept`/`row_part` rewrite in `r4d_ds41_sparse.hip`; `all_gather` f32 960→1 128 calls
(+168 = 40 layers + 2 per rank); `mhc_collapse_rmsnorm` 332→248; `embed_lookup_ggml` now
~66–79 µs/call vs ~430–565 µs in A (dispatch changed to a faster form).

## Code reading — suspects (file:line)

**S1 — `libr4d/r4d_ds41_ggml.hip`: the WMMA prefill kernel was rewritten/re-split.**
`gg_wm_kernel` is now `template <int T, int MT, bool MOE, typename OT, bool ODD = false>` at
`libr4d/r4d_ds41_ggml.hip:3413`; the slab loop gained the `if constexpr (ODD)` branch
(`:3758-3775`), and the weight prefetch gained `pr0 = min(n0 + readfirstlane(wave)*32, A.N - 1)`
(`:3546`) plus `if (prmax < 0) return;` inside the `prefetch` lambda (`:3552`). In addition the
merge moved every prefill WMMA instantiation and its launcher out of the single TU into
`R4D_GG_PART` parts: `r4d_ds41_ggml_wm_q.hip` (part 6: q8_0/q6_K/q5_K) and
`r4d_ds41_ggml_wm_iq.hip` (part 5: iq1_s/iq2_xxs/iq3_xxs), launched through
`r4d_gg_launch_wm_q` (`:4420-4430`) / `r4d_gg_launch_wm_iq` (`:4393-4404`) with `gg_wm_lds` /
`gg_launch_wm_t` now living in the part's host block (`:4369-4389`). `gg_wm_mt` (`:4582`) and the
dispatch condition `gg_wm_k` (`:2766`, only adds odd-slab q8_0/q5_1) are unchanged for our types,
and `gg_wm_lds` is the same formula — so the difference for q5_K/iq3/q8_0 is in the kernel body
codegen (new template arm + prefetch guard) and/or per-TU compilation, not in the grid or LDS.
This is the direct suspect for the +701 ms GGUF-block GEMM delta.

**S2 — `arch/deepseek41/deepseek41.cpp:3488-3510`: unified `step()` with the CED split folded in.**
Upstream 2.14's `step()` replaced the daily's `step_ced()` / `ced_prefill_dispatch()`:
`ced_split_gate` (`:3340`), `ced_band_geom` (`:3293`), and `for (int pass = 0, np = ced ? 2 : 1;
pass < np; ++pass) { const bool band = ced && pass == 1; ... }` (`:3509-3510`). The pass issue
order/overlap of the daily's CED dispatch is the only thing that can change the measured time of
*unchanged* kernels (`all_reduce` +11.4 %, `mhc_*` +11–14 %, `attn_sparse_sink` +11.6 %) while
call counts and chunk geometry stay identical: `all_reduce` is a spin/collective kernel whose
device time grows with rank skew, and concurrent band/main-pass work would inflate every
event-bracketed kernel. This is the prime suspect for the ~+11 % floor (not for the quant-specific
q5_K/iq3 ratios).

**S3 — `libr4d/r4d_ds41_sparse.hip:2006` `index_score_body` / `:252` `ds_kept` / `:1895-1899`
(WMMA keep skip): this is 2.14's *win*, not a suspect.** It explains the −298 ms / −36 %
`index_score` and the call-count drop (2 240→1 464); keep it unchanged in 106.

**Ruled out (by the evidence):** `core/sched/scheduler.cpp` (`plan_chunk` :1838, `admit_one`
:2418-2457) and `core/sched/mem_iface.h` (KVGeom guards :378-435) act on admission/prefix/restore;
this is one cold prompt, the log shows the same `chunk geometry: quantum 16 … max_tok 6144`
line and the same op call counts on both arms, so no chunking/plan difference reaches the GPU.
`core/runtime/ctx.cpp`/`issue.cpp` (recorded-pass tapes, wtab batching, `stage_vision`) only
change host-side bookkeeping and decode tapes; prefill is unrecorded (`has_dyn_prefill_split_`),
and the unprofiled delta matches the profiled one, so the profiler's bracket is not it.

## Does B's `prefill-staging: off` ring skip plausibly interact?

No. The arena drop is exactly the 2.13 prefill ring: A charges `4.02 GiB device + 120 MiB scratch
= 4.13 GiB` (per-card `4.13–4.18`, its two ring buffers 2×~0.47 GiB are inside the activation
arena, taken out of the experts: weights pool `25054→24100 MiB`), while B logs `3.09 GiB +
120 MiB = 3.20 GiB` and `prefill ring: skipped`, keeping +0.93 GiB/rank of experts resident
(VRAM weights 22.85→23.78 GiB, host pool 14.89→13.96 GiB, roots in the same expert mover).
Both arms run `prefill-staging: off` and read pooled experts in place from the host pool during
prefill; B reads *fewer* pooled experts from host (+0.93 GiB resident), so if anything the ring
skip should help prefill. None of the regressed ops (ggml WMMA, mhc, attn, swiglu, all_reduce)
touches the ring; and 104's B `prefill-staging: on` arm (ring restored, A's VRAM layout) was
slower still (4 605 ms vs 4 398 ms). The ring skip is the decode +5 % mechanism and is not a
prefill suspect.

## Fix proposal for 106 (diff sketch, not applied)

Order of work (cheap → expensive, each with its own acceptance):

1. **Isolate the ggml WMMA body (targets S1, the 701 ms quant-consistent delta).** In a scratch
   build of B, restore 2.13's `gg_wm_kernel` body for the even-slab path and drop the new
   prefetch guard, keeping `gg_wm_k`/Q5_1/Q4_K callers intact:
   ```diff
   --- a/libr4d/r4d_ds41_ggml.hip
   +++ b/libr4d/r4d_ds41_ggml.hip
   -template <int T, int MT, bool MOE, typename OT, bool ODD = false>
   +template <int T, int MT, bool MOE, typename OT>
   @@ -3758
   -        if constexpr (ODD) { for (s+1<S) ...; slab<0>(S-1); }
   -        else { for (int s = 0; s < S; s += 2) { slab<0>(s); slab<1>(s+1); } }
   +        for (int s = 0; s < S; s += 2) { slab<0>(s); slab<1>(s+1); }
   @@ -3546
   -    const int pr0 = min(n0 + __builtin_amdgcn_readfirstlane(wave) * 32, A.N - 1);
   -    const uint8_t* prow = gg_sptr(wb + (long long)pr0 * A.w_ld);
   -    const int prmax = __builtin_amdgcn_readfirstlane(A.N - 1 - (n0 + wave * 32));
   -    auto prefetch = [&](int s) { if (prmax < 0) return; ... };
   +    const uint8_t* prow = gg_sptr(wb + (long long)(n0 + __builtin_amdgcn_readfirstlane(wave) * 32) * A.w_ld);
   +    const int prmax = __builtin_amdgcn_readfirstlane(A.N - 1 - (n0 + wave * 32));
   +    auto prefetch = [&](int s) { ... };
   ```
   (or, if ODD must stay for q5_1/q8_0, keep the template but move the `pr0`/`prmax` clamp out of
   the per-slab lambda: `const int pr0 = min(...)` once, guard the whole `prefetch` with
   `if (prmax >= 0)`). Bench the 4 q5_K `gemm_nt_ggml` shapes + the 2 iq3_xxs `moe_gemm_ggml`
   shapes in the kernel harness before any GPU window; if they recover, the fix is a real-model
   A/B. If they do not, test the TU split itself: compile parts 5/6/13 (wm_q, wm_iq, wm_q2) back
   into one TU (or one shared `-mllvm`/occupancy check via `rocprof` to compare VGPR/LDS), since
   the source is otherwise identical.

2. **Test the CED-fold thesis (S2) with the existing knob.** Run a profiled and an unprofiled pair
   with `attention.ced_replay: 0` (`RADIANCE_DS41_CED=0`) on both arms. If the ~+11 % floor on
   `all_reduce`/`mhc_*`/`attn_sparse_sink` disappears (or shrinks), the unified `step()` pass
   order is the cause: sketch — reintroduce the daily's `step_ced()` issue order from
   `git show 6a406d60:arch/deepseek41/deepseek41.cpp` inside the `pass` loop (issue the band pass
   the way 2.13 did) behind `m.ced_replay`, or revert only the `ced_prefill_dispatch` fold if the
   rest of 2.14's `step()` does not need it. If the floor persists with CED off, it is a global
   execution/codegen effect and 106 should check GPU clock/occupancy (sclk during both arms) and
   the `libr4d` rebuild (same compiler, same flags) before touching arch code.

3. **Keep the wins:** `ds41_index_score`/`ds_kept`/`row_part` (S3, −298 ms) and
   `embed_lookup_ggml` (−33 ms) must not be reverted; `prefill-staging: off` ring skip stays
   (decode +5 %, no prefill interaction).

4. **Acceptance for 106:** 22k spec-OFF ≤ ~4 250 ms (within ~3 % of A's 4 130.8 ms), 130k spec-OFF
   ≤ ~31.5 s, hashes unchanged (`text_sha256 ff4bad565851cbeb…`), decode stays ≥ 59 tok/s, gate +
   host tests pass; then promote candidate.

## Artifacts — `/home/don/llms/models/research/radiance/a-b-105/`

`arm-A-prof.yaml`, `arm-B-prof.yaml`, `cand/radiance` (sha `5a8f74aa…`), `cand/radiance_home/`
(415 MiB copy), `probe22k.py`, `run_all105.sh` (first run, systemd stop → no tables),
`run_all105b.sh` (graceful SIGTERM run → tables), `A-22k.json` / `B-22k.json` (probe results),
`arm-pA2.log` / `arm-pB2.log` (4 rank tables each), `arm-pA.log` / `arm-pB.log` (first run),
`diff_ops.py`, `ops-diff.json`, `ops-diff.txt`, `window.log`.

## Harness notes

- Window: `window-down.sh` (daily `:8010` down, watchdog timer stopped) → arm A → graceful
  SIGTERM → arm B → `restore-daily.sh`; `RESTORE_RC=0`, health `resident`, answers PASS,
  `serve-watchdog.timer` active+enabled, `CURRENT` unchanged. Mac `:8000` untouched.
- Both boots 18 s to resident; both 22k requests `cached: 0`; no errors/OOM.
- `profile-ops` adds per-op synchronisation (its own caveat: not comparable with an unprofiled
  run); both arms profiled identically, single request each, table = cumulative from init.
