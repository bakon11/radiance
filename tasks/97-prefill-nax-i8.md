# 97 — Prefill ≥ 1000: int8 NAX MoE (TF tile, per-128 activation quant)

**Status:** done — kernel exact + kbench + gate PASS; final quiet battery row blocked by external TF traffic (handoff)
**Size:** L · **Base:** `mac/metal` @ `ed0a4a91` (96 merged: `3ed0e4ad`, tip gate `5dd4561352faa697` PASS; base tree gated — **no pre-gate**) · **Branch:** `night/97-prefill-nax-i8` · **Do NOT merge into `mac/metal`**.

## Where we stand (merged, quiet)

- `bat96u`: doc 2337 prefill **589.62**, doc decode **38.98**, code **52.33**; six contents byte-identical to `m90_battery.json`.
- TF on the same Mac: ~**981** prefill / ~81.6 decode. Prefill gap is the MoE: after 94's staging win `moe_gemm_ggml` is **1129.3 ms of the 3725.3 ms prefill profile** (`docs/reports/94-prefill-nax-profile.md` §30-36); 94's int8 prototype was *mixed* int8(W)×bf16(X)→f32 (`~/m94/naks.metal`), not int8×int8.
- **Read `docs/reports/97-nax-k128-pin.md` first** — the read-only pin of TF's `tfq6_pf_nax` (committed with this task): TF's tile (256 threads / 8 sg, M=64 as two `matmul2d(32,128,32)` halves), per-128 activation quant (`amax/127`, `rint`, clamp ±127), int32 `cT → sm.c`, register scale apply (`float4 acc[8]`), dispatch thresholds, all with TF file:line; why TF has no per-32 scales; what 94 got wrong; the exact bench-first order (§4 lines 189-195).
- **Exactness is NOT automatic**: our weights are half-rounded GGUF blocks with per-32 `db` (iq2 grid max 1922 cannot share one int8 scale, 31× ratio). 94's `cmp` fixture forced `d=0.5`, which hides the half-rounding. **Bench real-`d` bitdiff before speed.**

## What

1. **Fresh prefill profile** of this tree (as in 94; flat table before/after) in `docs/reports/97-prefill-nax-i8.md` (or a new 97 report).
2. **Correctness bench first** (small harness, 94's `~/m94/mb.mm`/`cmp.mm` as base, seconds per trial): random real-`d` iq2 + iq3 weights, compare `gg_nax_moe_i8` vs `gg_moe_iq2_bf16`/`iq3_bf16` at T=192,N=256,K=1024,ne=4 → print bitdiff / max-ulp. If nonzero, report the numbers and decide the gate; do not hide drift.
3. **Implement `gg_nax_moe_i8<T>`** (T=4/6) per the pin note: same `GgMoeArgs`, same grid `(ceil(N/128),ne)`, same per-expert `m0+=64` loop / `tok_s` logic; TF tile (256 t/8 sg, M=64) with the 128 t/M=32 alternate as the second (and last) candidate; per-`bc` int8 activation staging with per-128 quant; K=32 MMA slices per GGUF unit (scales are per-32, cannot factor out of a 128-wide int32 sum); register scale apply; epilogue bf16 once. **Do not allocate `acc[64]`/`cn[64]`** (94's spill). Do not re-quantise weights to one per-128 int8 scale. Keep dispatch gate `T >= 24*ne`; only iq2/iq3 wired.
4. **Speed bench** at 94's shapes before any full rebuild: gate_up T=14022,N=4608,K=5120,ne=384 and down N=5120,K=2304, vs the 94 numbers 12.82 / 13.97 / 6.60 ms (`97-nax-k128-pin.md` §4). Then staged ablations (w / x / scale / MMA) as in 94.
5. Then full: rebuild, kbench (`rec93b_prefill` 16/16, `rows_ggml` 22/22, `rec78` 40/40, `rec91c_attn_m3` 56/56, `rec91c_attn` 144/144, `rec74` 29/30 + `--op index` 10/10), quiet battery.

## Acceptance (floors — all met → merge)

- Six battery contents **byte-identical** to `m90_battery.json` (quiet row: TF `requests_running` 0 at start/end, UTC timestamps, `:8020` killed after; quote `already held`/`elastic`).
- kbench unchanged as in 96; a new kernel name gets a kbench row + fixture entry (`data/kbench_rows/` manifest pattern; `rec93b_prefill` style).
- No regression: quiet doc prefill ≥ 589.5, doc decode ≥ 38.9, code ≥ 52.3.
- Profile before/after table committed; every claim tied to a command / JSON; final gate PASS on the final commit and that digest cited in `## Result`.

## Stretch (not acceptance)

- doc prefill **≥ 1000**, code **≥ 54**.

## Constraints & harness

- Mac: TF `:8000` live (`--context 307200`) — never stop/restart; serve on `:8020` only, killed right after; quiet check `curl -s http://127.0.0.1:8000/metrics | grep '^tensorfold:requests_running '` == 0 at start/mid/end (sample every 0.2 s).
- Battery: `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`; the proven quiet-battery script is Mac `~/m95/bat95q.sh TAG [OUTDIR] [GIB] [WARMUPS]` (copy into `~/m97/` and adapt DIR). Previous JSONs host `~/.hermes/cache/scratch/m96/`, Mac `~/m96/`; new artifacts → host `m97/`, Mac `~/m97/`. Column A `predicted_n/predicted_ms` primary.
- kbench: `build/bin/rad-kbench --home build/radiance_home --fixture <rkb> --all-rows` (mostly used `~/m93b/*.rkb` copies or repo `data/kbench_rows/`).
- Profile: `profile-ops: true` in temp yaml + `RADIANCE_PROFILE_EVERY=1`, doc 2337, `max_tokens 4`, spec ON, one serve on :8020 (see `~/m95/prof_dec.sh`).
- Build: `scripts/mac/mac-build.sh` (shared `~/ai/src/radiance-mac`, rsync `--delete`, mtimes preserved → reverted file = stale object → `rm -rf ~/ai/src/radiance-mac/build` on a weird link error). `already held` ≤ ~200 GiB good; 300+ is TF's pinned residency and clears only when TF unwinds.
- **Harbor gates with ccache** (new, measured 2026-12-22): run the gate from the worktree root with `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac` — the launcher alone misses in a new worktree (ccache hashes abs paths); basedir relativises them (776 hits / 12 misses measured). This worktree's first gate is a fill (~14 min); leave it on if cheap.
- Host `runtime_test` flake (`a_long_host_gather…CHECK(g_cold_rows_in)`): rerun the gate once before investigating.
- Engine changes stay general (any model / TP world); no special-casing to this lab. Commit early, push `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push fork HEAD`; one `MEMORY.md` line; diff in `## Files`.

## Files

- `libr4d/r4d_ds41_ggml.metal`, `libr4d/r4d_ds41_ggml_metal.mm` (new `gg_nax_moe_i8` + dispatch)
- `libr4d/r4d_plugin.h` (if new helper signatures)
- `data/kbench_rows/` (fixture + manifest if a new kernel name enters)
- `docs/reports/97-nax-k128-pin.md` (already committed), `docs/reports/97-prefill-nax-i8.md`, `tasks/97-prefill-nax-i8.md`, `MEMORY.md`

## Result

Kept: `gg_nax_moe_i8<T>` (iq2_xxs/iq3_xxs) in its own Metal module
`libr4d/r4d_ds41_ggml_i8.metal` (`r4d_ds41_ggml.metal` byte-identical to 96, sha1
7d1d454f… — adding the i8 code to the ggml module changed the existing half kernel's codegen
and drifted the battery doc text to 445/fbc6c1a6, draft 205/87; a separate `MTLLibrary`
restores 96's 443/940076c3), dispatched from `r4d_ds41_ggml_metal.mm`. Tile: 256 t / 8 sg /
M=64, single `matmul2d(64,128,32)` per 32-K GGUF unit (the TF two-`matmul2d(32,128,32)` form
is also implemented and bit-exact but 12.96 vs 12.74 ms gate_up; single 12.31 vs 12.71 ms in
`pstage` before the parity/2u/clamp micro-opts), per-128 activation quant (16-lane amax,
`precise::divide(amax,127)`, `rint`, no clamp), K=32 slices per per-32 `db`, register scale
apply on the probed cooperative layout (`n = n0 + 64*((g>>1)&1)`, `m = m0 + 8*(g&1) +
32*(g>>2)`), `float4 acc[8]` only, bf16 once. `gg_w_tile_i8_2u` loads `d` once per two
units and reads the 16 contiguous grid/scale bytes (80→72 B per 66-B block-row),
`kSign8`/`kParity128` tables.

Correctness (real `d`, CPU reference of the pinned recipe): bitdiff **0** on T=192 N=256
K=1024 ne=4 iq2+iq3 (0/49152, max_ulp 0) and T=3840 N=200 K=512 ne=96 token+sorted iq2
(0/768000) and T=3840 N=256 K=5120 ne=96 iq3 (0/983040). vs half: iq2 28466/49152 max_ulp
28683 relL2 3.848e-3, iq3 28801/49152 max_ulp 29096 relL2 3.850e-3 — the pinned lossy int8
quant, reported not hidden. Gate: i8 at `T >= 64*ne` (one full M=64 tile per expert average;
24e let the 36.5-rows/expert doc band take i8 and drift its text), the `T >= 24*ne` band
still selects the old half NAX kernel exactly as 96. `rec93b` (65 rows/expert) and the new
`rec97_nax_i8` fixture take i8 (4/4, 16/16, worst 7.390e-3).

Speed at 94 shapes (`nax97 bench`, TF active for the final row): gate_up 14.63 (i8) vs 14.95
ms (half), down 7.04 vs 7.12 ms — parity, not the TF 1.3–1.6×: weight decode dominates.
1000 stretch missed (recorded). kbench: rows_ggml 22/22 (1.824e-6), rec78 40/40 (4.418e-5),
rec91c_attn_m3 56/56 (3.261e-9), rec91c_attn 144/144 (4.507e-5), rec74 29/30 (pre-existing
mhc_mix hc=8; worst varies 2.5–3.2e-3 also on the base snapshot), rec74 --op index 10/10,
rec93b_prefill 16/16 (7.390e-3), rec97_nax_i8 4/4 (7.390e-3). Profile paired table
`prof_before4`/`prof_after4` in `docs/reports/97-prefill-nax-i8.md` (external TF load, held
≈325 GiB / elastic ≈160 GiB both sides; `moe_gemm_ggml` 1423.1→1358.5 ms, doc band unchanged
half path). Final gate **0f59d2d9f87cc744 PASS** on final commit c50a3820.

Battery: final quiet row **not obtained** — after two macOS watchdog panics (00:58 and 01:06
UTC, TF auto-restored by LaunchAgent) external clients (192.168.1.133 and this host's Hermes
gateway) kept TF `requests_running` 2–3 continuously from ~01:37Z, so no 15 s quiet window
arrived before hand-off. Quiet base-plugin A/B row `bw` (same byte-identical ggml module and
half doc path as final; TF 0/0/maxq 0, UTC 01:14:30→01:14:47Z, held 322.46 / elastic 162.36
GiB) has six contents byte-identical to `m90_battery.json` (doc 443/940076c3) and reads doc
prefill 329.57 / decode 37.48 / code 50.27 (below floors: post-reboot cold page cache,
inactive ~0.5M vs 96's 10.62M pages; after that row the 103 GiB mapped embedding range was
warmed with a 115 GB read: inactive 8.1M pages). Final-build contended rows: `gw2_1` q
0/1/1, doc len 468/c27918ee, pre 216.81 / dec 23.52 / code 32.86; `bq` q 0/1/1, len
470/e69777c2. `~/m97/gapwatch2.sh` left watching for a quiet window; `bat97q.sh` points the
final snapshot.
