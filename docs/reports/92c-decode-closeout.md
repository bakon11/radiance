# 92c — Decode verify close-out: guard the gg_xf_convert edge, prove qsplit ran, move ≥40 to slice 94

**Branch:** `night/92c-decode-closeout` (base `night/92b-decode-verify-step-fixes` @ `a6c4e037`; not merged into `mac/metal`).
**Code commits:** `e1b03556` (extent + grid guard, Metal trace naming `ds_mhc_mix_part_q`, host boundary check); `aca6a3fe` (slim guard: `__int128` extent/grid math, grid check before buffer sizing).
**Baseline gate:** `gate92c-pre.json` PASS digest `88a557b248ced157` (`2026-12-22T11:55:04.186Z`, 176.8 s; `build-host`/`build-mac`/`smoke-mac` passed) — read before first edit/Mac build; waited for `mac_free_93b`.
**Final Harbor gate:** `gate92c-final.json` PASS digest `e12c95f1d919dc43` (`2026-12-22T12:53:22.308Z`, 31.5 s; `build-host`/`build-mac`/`smoke-mac` passed) on commit `5b8c0631` (code + report/Result/MEMORY). Re-run on docs-only commit `da2f9d9f`: PASS digest `3be47f380543fa1d` (`2026-12-22T12:54:41.073Z`, 26.3 s; `gate92c-final2.json`). Final tip `215cd791`: PASS digest `e2eb636ed730e20b` (`2026-12-22T12:55:35.812Z`, 34.5 s; `gate92c-final3.json`).

## Outcome

- **doc 2337 spec-ON quiet decode: 36.413 n/ms (column A `128 / 3515.229 ms`; field 36.1285) — returns to 92b's 36.40 floor; target ≥40 NOT met — moved to slice 94.**
- **Prefill 257.7695 n/ms** (`prompt_n 2337 / prompt_ms 9066.2397 ms`) — ≥257.2 met.
- **Code decode 51.8999 n/ms** (`predicted_n 128 / predicted_ms 2466.2858 ms`, field 51.4944) — ≥51.8 met.
- **Battery:** all six contents byte-identical to `m90_battery.json` (`~/m90_battery.json`, copied `m92b/m90_ref.json`; equality verified against both `m90_ref.json` and `m92c/s92b_final_battery.json`).
- **`gg_xf_convert` edge guarded** in code + host boundary check that fails without the guard (`data/kbench_rows/xf_guard_check.cpp`).
- **qsplit run shown directly:** `RAD_R4D_TRACE=1` on the rec78 kbench emits 40 `ds_mhc_mix_part_q` lines (0 plain `ds_mhc_mix_part`), not inferred from geometry.
- **No new dead/unused code:** the two guard helpers are called by `gg_moe_m` and `xf_guard_check.cpp`; `xf_guard_check.cpp` is a standalone host check under `data/kbench_rows/`.

## Convention

**Column A (primary): n/ms = predicted_n / predicted_ms × 1000**; prefill = `prompt_n / prompt_ms × 1000`.
**Second (field): `predicted_per_second`** (or `prompt_per_second`); never mixed with column A.

## Quiet final battery

Window `2026-12-22T12:45:17Z` → `2026-12-22T12:45:45Z`; `tensorfold:requests_running` 0 at start and end (TF `:8000` live, never restarted); `:8020` killed by the battery script at end (no listener after; `lsof` printed `8020 dead`). JSON: Mac `~/m92/s92c_final11_battery.json` (copied `/home/don/.hermes/cache/scratch/m92c/final_battery.json`).

| content | predicted_n / predicted_ms | A n/ms | field | content match |
|---|---|---|---|---|
| doc (prompt 2337 / 9066.2397 ms, A 257.7695) | 128 / 3515.2290 | 36.413 | 36.1285 | IDENTICAL |
| code (prompt 13 / 153.8460 ms, A 84.5001) | 128 / 2466.2858 | 51.8999 | 51.4944 | IDENTICAL |
| haiku | 23 / 1162.7053 | 19.78 | 18.9214 | IDENTICAL |
| 17x23 | 8 / 150.1650 | 53.27 | 46.6154 | IDENTICAL |
| hello | 8 / 302.3195 | 26.46 | 23.1543 | IDENTICAL |
| 29x37 | 3 / 73.4038 | 40.87 | 27.2466 | IDENTICAL |

`draft` final: doc 215/84, code 160/96 — same as 92b baseline (same 44-step doc schedule). Overlap `cache_n 0` for all six.

## Memory state (why the first clean-build runs were slow)

After slice 93's Mac sessions the OS had ~312 GiB of model reads as active file-backed pages; the first clean-build battery started with `already held` **326.96 GiB** / elastic **~155 GiB** and measured doc prefill **16.3 s** (142 tok/s) — same code as 92b, slower only from that budget. A transient 220 GiB anonymous touch (`python3` mmap; no serve, TF `requests_running` 0) demoted the cache to inactive; the final serve then started with `already held` **152.88 GiB** (92b: 169.42) / elastic **331.94 GiB** (92b: 315.40), restoring the 92b budget; the final battery above is that run. No TensorFold stop/restart.

## `gg_xf_convert` edge guard (code commits `e1b03556`, `aca6a3fe`)

- `libr4d/r4d_plugin.h`: `r4d_gg_xf_elems(AR, K, x_ld)` returns `((AR-1)*x_ld + K)` in `__int128`, 0 when it exceeds `LLONG_MAX/4` (f32 need `×4` overflows 64 bits); `r4d_gg_xf_grid(AR, K)` returns `AR*K` in `__int128`, 0 when it exceeds `INT_MAX` (the `(int)` dispatch-grid cast). Negative/zero inputs also 0.
- `libr4d/r4d_ds41_ggml_metal.mm` (`gg_moe_m`): computes `xf_elems` / `xf_grid` right after shape/stride checks, **before** the `xbytes` slice (`xf_elems*2`), the `need = xf_elems*4` buffer sizing, and the `(int)xf_grid` launch cast; both refusals return `RAD_E_SHAPE`. Prefill band's `(int)(ma.nslots*nb)` already guarded separately. Real shapes unchanged (all kbench + battery below).
- Host check `data/kbench_rows/xf_guard_check.cpp` (dlopens libr4d, dummy Metal symbols; expects `RAD_E_SHAPE` on overflow, falls through to `RAD_E_STRIDE` when unguarded). Command from `~/ai/src/radiance-mac` (Apple clang):
  `clang++ -std=c++17 -O2 -I abi data/kbench_rows/xf_guard_check.cpp -o ~/xf_guard_check && ~/xf_guard_check build/radiance_home/kernels/libr4d.so`
  Output (`m92c/xf_guard_final.out`):
  ```
  AR*K over int grid           AR=2147483647 K=256 x_ld=256 -> rc=-1 (shape this kernel does not serve) ok
  f32 need over 64 bits        AR=3 K=256 x_ld=1152921504606846976 -> rc=-1 (shape this kernel does not serve) ok
  AR*K at the int grid edge    AR=8388607 K=256 x_ld=256 -> rc=-4 (non-contiguous operand where contiguity is required) ok
  need at the 64-bit edge      AR=3 K=256 x_ld=1152921504606846847 -> rc=-4 (non-contiguous operand where contiguity is required) ok
  xf_guard_check: all boundary cases ok
  ```
  `guard_rc=0`. Without the guard the two overflow cases would reach `metal_slice` with a bogus extent and return `RAD_E_STRIDE` (`-4`), failing the check's `want_shape` expectation.

## Direct qsplit evidence (command + output)

`libr4d/r4d_ds41_attn_metal.mm`: `mrun` prints `[libr4d metal] <who>: <kPipeNames[which]> grid=…` when `r4d_trace_on()` (`RAD_R4D_TRACE`); `kPipeNames[P_MIX_PART_Q]` is `ds_mhc_mix_part_q`.

Command (Mac, `~/ai/src/radiance-mac`):
`RAD_R4D_TRACE=1 ./build/bin/rad-kbench --home build/radiance_home --fixture ~/rec78.rkb --no-ref --max-cases 0 --coverage data/kbench_rows > /tmp/rec78_final.out 2> /tmp/rec78_final.err`

Output:
```
80 checked, 80 passed, 0 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 4.418e-05
part_q_lines=40
part_plain_lines=0
   8 [libr4d metal] mhc_mix: ds_mhc_mix_part_q grid=1600 x 1 tg=32
   8 [libr4d metal] mhc_mix: ds_mhc_mix_part_q grid=200 x 1 tg=32
   8 [libr4d metal] mhc_mix: ds_mhc_mix_part_q grid=3200 x 1 tg=32
   8 [libr4d metal] mhc_mix: ds_mhc_mix_part_q grid=400 x 1 tg=32
   8 [libr4d metal] mhc_mix: ds_mhc_mix_part_q grid=800 x 1 tg=32
```
Copies: `m92c/rec78_trace.out`, `m92c/rec78_trace.err`.

## kbench final build (Mac, quiet, no `:8020` serve)

From `~/ai/src/radiance-mac` (all commands after the two code commits):

- rec78: `./build/bin/rad-kbench --home build/radiance_home --fixture ~/rec78.rkb --no-ref --max-cases 0 --coverage data/kbench_rows` → **80 checked, 80 passed, 0 failed**, worst `rel_l2=4.418e-05` (same as trace run above).
- rec74: `./build/bin/rad-kbench --home build/radiance_home --fixture ~/rec74.rkb --max-cases 0` → **30 checked, 29 passed, 1 failed**, 2 out-of-bounds warnings; pre-existing `mhc_mix M=2 n=4 hc=8 … host ref_mhc_mix rel=1.055e-08 FAIL (exact)` (same as 92b).
- index: `./build/bin/rad-kbench --home build/radiance_home --fixture ~/rec74.rkb --op index_topk --op index_candidates --max-cases 0` → **6 checked, 6 passed**, worst 0.
- rows_ggml: `./build/bin/rad-kbench --home build/radiance_home --fixture ~/rows_ggml.rkb --all-rows --max-cases 1` → **22 checked, 22 passed**, worst `1.824e-06`.
- attn M=1..7: `./build/bin/rad-kbench --home build/radiance_home --fixture ~/rec91c_attn_m3.rkb --fixture ~/rec91c_attn_m5.rkb --fixture ~/rec91c_attn_m6.rkb --fixture ~/rec91c_attn_m7.rkb --op attn_sparse_sink --max-cases 0` → **1238 checked, 1238 passed**, 34 vacuous, worst `4.184e-05`.

Copies: `m92c/kbench_final.out`.

## Mac / TF state

TF `:8000` PID 297 (started `Mon Dec 21 10:06:19 2026`, `--context 307200`) live throughout, never stopped/restarted; `tensorfold:requests_running` 0 at every bench start/end. `:8020` serve brought up only for each battery batch and killed right after; final kill at `12:45:45Z` (no listener).
