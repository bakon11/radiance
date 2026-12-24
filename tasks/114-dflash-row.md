# 114 — Metal device row for `dflash_couple_propose` (adaptive draft depth)

**Status:** ready
**Size:** M–L · **Base:** `mac/metal` @ `3d3ccb1e` · **Branch:** `night/114-dflash-row`
**Mac flag:** host-only until `/home/don/.hermes/cache/scratch/mac_free_113` exists (112 → 113 → this).

## What

108 (`docs/reports/108-decode-spec.md`) found the spec knob **`--draft-depth adaptive` (with
`--draft-depth-load on`) is startup-refused on Metal**:
`dsp_declare refused (-18)` / `rad_arch_declare returned unsupported` — ds41's coupled walk
needs a **device row for `dflash_couple_propose`**; the Mac `spechub.so` is host-only (same
refusal with `kernels: libr4d,libref,spechub`).

`dflash_couple_propose` is the spechub coupled-walk op: one sequence a row (see
`plugin/spechub/spechub.{cpp,h}`, `plugin/spechub/exports.cpp:108` (`ref_row(2,
rad_ref_dflash_couple, "ref_dflash_couple_propose")`), `arch/deepseek41/deepseek41.cpp:2684–2690`,
`abi/rad_spechub.h`, `docs/OPS.md:478`, `arch/common/rad_block_dflash2.h:1258`).

## How

1. Read how the spechub rows are registered (`exports.cpp` — "the device rows are the production
   kernels", `ref_row`), what a Metal row needs (Metal `.metal` file + host registration; where
   the CUDA/device rows live), and what `rad_ref_dflash_couple` (the reference) computes — the
   Metal row must match it.
2. Implement the Metal device row for `dflash_couple_propose` (libr4d Metal library + host row
   registration; a row per spechub convention). Bit-exact against the host reference on ds41
   shapes (`tests/deepseek41_test.cpp:1006,1084` touch it).
3. Enable on the Mac: `--draft-depth adaptive` + `--draft-depth-load on` must start and run;
   A/B the battery (6 rows: tok/s, draft/accepted, hashes) vs the baseline config — adaptivedepth
   is supposed to win on acceptance (107: OptiQ −4–17 % wasted depth, haiku 6/80 rejection).
4. kbench/дevice tests; paired quiet battery only if a battery row is meaningful; gate; report
   `docs/reports/114-dflash-row.md` + Result + `MEMORY.md`; push fork `night/114-dflash-row`;
   **no merge**.

## Acceptance

- `--draft-depth adaptive` starts on Metal (no `dsp_declare` refusal); row bit-exact vs the host
  reference (bitdiff 0 on test vectors); battery A/B table (adaptive vs baseline: per row tok/s,
  draft/accepted, hashes) — adaptive may be no-win, report the numbers;
- if the row is too big for this slice: land the row + `--draft-depth` starts, note the rest.
- gate PASS final commit; report; push; no merge.

## Constraints

- Mac ssh: `ssh -i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`; snapshots
  `~/m108` exists (108's work). Build `scripts/mac/mac-build.sh`; battery `~/mac_battery.py
  http://127.0.0.1:8020 <out.json>`.
- The Mac `:8000` daily is now Radiance (111 switch, TF parked, **no API key** since 3d3ccb1e).
  Leave `:8000` alone; use `:8020` and kill it right after each batch (memory: daily holds
  ~170–180 GiB).
- Gate env: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo $PWD`
  (ccache `__FILE__` quirk → rebuild those objects with `CCACHE_DISABLE=1`).
- Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push -u fork night/114-dflash-row`
  (no -f/--force; codeberg 504s → retry). AMD `:8010` untouched.
