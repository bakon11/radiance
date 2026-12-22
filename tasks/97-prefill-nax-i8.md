# 97 — Prefill ≥ 1000: int8 NAX MoE (TF tile, per-128 activation quant)

**Status:** in progress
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
