# 171 — PLE host-gather overlap: flush before host ops + per-layer rows (MET, near-bar)

**Branch:** `night/171-ple-overlap` · **Base:** `main` @ `5588d82f` (rc4 + 167/168/168b/169/170) ·
**Rollback:** `RADIANCE_PLE_OVERLAP=0` (off = pre-change schedule/graph; on = default).

## Result

Quiet `:8020` same-build paired A/B (doc probe 2346 tok greedy 120 × 3 fresh reps, cache 0,
`~/m171/out_ab3`): step **45.7 → 45.0 ms** median (**−0.7 ms**, per-rep −0.6/−0.6/−0.7; −1.53 %),
decode **59.09 → 59.95 tok/s** median (**+1.46 %**, per-rep +0.86/+0.81/+0.86), tok/step equal
(2.67/2.73/2.67 both), md5 identical per rep (`92257d74`/`53010bc8`/`93ae9b85`). Pass 0 (probe,
`~/m171/out_probe_on`): 808 → **806 launches**, enqueue 2.25–2.37 → **1.36–1.51 ms**, cbwait
**2 → 1** (`evrec 3`, commits 5, barriers 665 → 663), GPU spans 12.0/258 + 24.5/519 unchanged
(total verify GPU ≈ 38.4 ms). Bar was step −0.8 ms / decode +1.5 %; measured is short by 0.1 ms /
0.04 pp — the remaining verify overhead is the ngram_ids drain latency (~0.15 ms, not a PLE
gather) plus drafter/edge phases.

**What was actually paying (measured map, quiet debug build, `~/m171/out_dbg*`, `out_flush`,
`out_hoist`):** with `main` the steady pass 0 issues in 2.25–2.35 ms, and its two waits are *not*
two big drains:

- `ngram_ids` (a host-only libref op, `m.ctok` is a device buffer) calls `host_join_drains` →
  `rad_stream_sync`, waits CB0 (9 launches, GPU span 0.024 ms, wall 0.17 ms = commit/signal
  latency) then runs.
- `embed_lookup_planes` PLE gather #1 (layer 1) has `pend=0,0` and joins free (0.000 ms), but
  its output `m.emb` is one shared host buffer; it runs on the host while the open CB (layer 0
  prefix) is **not committed** — GPU idle through gather #1 and encode.
- PLE gather #2 (the second PLE layer) waits `0.85 ms` on the event recorded by the `cast`
  (`e_copy`) that reads `m.emb` after gather #1 — the runtime's `host_touch_pending_` is
  per-lane, not per-buffer, and `m.emb` reuse makes the WAR real. That event record also commits
  the pass into CBs (20 / 259 / 520 launches; e_copy is a 1-launch CB once a flush splits it).
- The 2 `e_copy` casts (`cast_bf16_bf16`) copy the gathered rows host→device (48 KiB each) and
  are the only host-touch device ops in the pass (`evrec 3`).

**Lever (one change set: gather overlap):**

1. Per-PLE-layer persistent host row buffers `Layer::emb` (`blk.N.engram_rows`, host domain,
   `RAD_BUF_PERSIST`) instead of the single shared `m.emb`.
2. `step()` / `step_ced()` issue **all** PLE layers' `embed_lookup_planes` gathers at the first
   PLE layer (layer 1), right after their row ids were produced at the top of the pass
   (`ngram_ids` loop still at top). Both `host_join_wait(drain=false)` calls then see
   `host_touch_pending_ = false` (no host-touch device op has run yet) → **zero waits**, and the
   second gather no longer waits on the first cast.
3. Generic `rad_stream_flush(RadStream)` (`abi/rad_device.h`, `DeviceBackend::stream_flush`,
   `dispatch.cpp`; Metal `m_stream_flush` = `close_cb_locked`, no wait; null on other backends →
   ok). `Ctx::issue_body` calls it before every host-site op, so the GPU starts the already
   encoded prefix (layer 0's 19 launches, ~0.92 ms) while the host does the two gathers
   (~0.38 ms) — the gathers hide under the prefix's kernels.
4. The host arena is `RAD_MEM_HOST_MAPPED` (device-visible; on Metal a shared `MTLBuffer`), so
   PLE `e_gemm`/`e_gemm1` read `L.emb` in place: the PLE `cast` (2 launches) is dropped in the
   overlap path (806 vs 808 launches). Off path keeps `e_copy` + `m.embd`.

No MSL/kernel math/weights/placement change → kbench floors untouched, no `rec171` fixture
needed. Numerics: gathers are the same host kernel/table reads; output bit-identical per rep.

## Verification

- Quiet paired `:8020` (`~/m171/out_ab3`, run167.py, 3 reps/arm): arms in table above; off arm
  reproduces 170's base row (`45.1/45.8/45.7` ms, `59.09/59.54/58.40` tok/s, md5
  `92257d74`/`53010bc8`/`93ae9b85`).
- Probe on-arm (`~/m171/out_probe_on`, `RADIANCE_LAUNCH_PROBE=1`/`RADIANCE_METAL_CBTIME=1`/
  `RADIANCE_STEP_TIMING=1`): steady pass 0 `806 launches / 1.36–1.51 ms enqueue / cb 5 commits 5
  enc 45 blit 41 evrec 3 cbwait 1 / barriers 663`; step `44.71/45.13/43.76` (probe adaptive
  draft state); GPU spans `12.0/258 + 24.5/519` (base `11.8/259 + 24.4/520`).
- Smoke (`~/m167/smoke167.py`, final build): 4 doc prompts coherent (KV cache, quantization
  bullets, prefix caching, MoE router) + image `Red`; caps chat/tools/reasoning/grammar/image/
  logprobs.
- Gate: **0298743dcce22161 PASS** on `4b77200a` (build-host 22.5 s after the ccache `__FILE__` trap
  rebuilt `text_test.cpp.o`, `quant_test.cpp.o`, `recipe_test.cpp.o` with `CCACHE_DISABLE=1`;
  build-mac 5.4 s, smoke-mac ok); docs follow-up re-gated on final tip.
- `:8020` killed, daily `:8000` left down, `:8010` untouched.

## Files

- `abi/rad_device.h` (`rad_stream_flush`), `core/device/device.h` (`stream_flush`),
  `core/device/dispatch.cpp`, `core/device/metal.cpp` (`m_stream_flush`).
- `core/runtime/issue.cpp` (flush before host-site op, `RADIANCE_PLE_OVERLAP=0` rollback).
- `arch/deepseek41/deepseek41.cpp` (per-PLE-layer `L.emb`, gathers hoisted to first PLE layer,
  in-place GEMM read when overlap on).
- Artifacts `~/m171/` (`out_ab3`, `out_probe_on`, `out_dbg*`, `out_flush`, `out_hoist`).
