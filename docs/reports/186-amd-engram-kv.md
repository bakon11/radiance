# Slice 186 — AMD prefill `engram_kv` q6_K dense rows call cost (`gemm_nt_ggml`)

**Status:** done — fix landed on branch `night/186-amd-engram-kv` (base
`night/136-prefix-kv-layer3` @ `dd0fab47`), code commits `72307033` (fix + bench186) and
`1e2e20da` (host fake + config_test inventory); gate **PASS digest `53a7a2280fb55952`**
(`radiance-1214-hip`, incremental configure 545 ms / build 490 ms on top of the full
`-j8` build of tree + tests), docs-tip re-gate **PASS `65f12e68bf95b5c5` on `9be022ff`**
(configure 681 ms / build 75 ms); pushed to fork, left unmerged.
**Date:** 2027-01-01 · **Size:** M.

## Result

The 4.8× per-call regression is real (not a `--profile-ops` sync artifact) and is caused by
slice 171's **PLE overlap** default: on AMD the Engram GEMM read the gathered rows in place
from the **mapped host arena**, and a discrete card pays a host crossing for every column
block of the kernel. Measuring the same exported `gemm_nt_ggml` entry at the same shape and M
with x on the card vs x in mapped host memory reproduces the whole 4.8× (56.5 ms → 273.5 ms),
on both the main136 and the old 112 `libr4d.so` with identical output bits. The fix makes
`ple_overlap_on()` keep the in-place form only on unified or host memory (the pre-171/112
cast-to-device path is used on discrete cards); `RADIANCE_PLE_OVERLAP=1` forces the old
in-place path (rollback).

- Root cause named with numbers, fix landed bit-exact, 130k prompt **−14.79 %** vs main136
  base (bar −3.0 %), engram call cost **49.1 / 50.2 ms** vs 237.8 ms (**4.79×**), other
  gemm shapes unchanged within profile noise, host tests 4/4 green, pushed to fork.

## Root cause evidence

### 1. Profiles (rank 0, 130,013 tok, spec OFF, `:8011`)

| freeze | wall (profiled) | `blk.1.engram_kv.weight` | `blk.14.engram_kv.weight` | share |
|---|---|---|---|---|
| main136 `ds41-1214-v2140-main136-20261231` | 30,235.5 ms | 12 calls, 2,853.491 ms, **237,790.9 µs/call** | 12 calls, 2,853.569 ms, **237,797.4 µs/call** | 5,707.1 / 30,235.5 = **18.9 %** |
| old112 `ds41-1214-v2140-ced-chunk12k-pool-20261229` | 26,759.6 ms | 12 calls, 581.235 ms, **48,436.2 µs/call** | 12 calls, 594.669 ms, **49,555.7 µs/call** | 1,175.9 / 26,759.6 = **4.4 %** |

Same geometry on both: `gemm_nt_ggml N=25600 K=6144 type=q6_K dtype=bf16`, GG_LOG shows
`MT=3 grid=256x100 thr=256 lds=29184` for the M=12288 chunks and `MT=3 grid=148x100` (main136)
or `149x100` (112) for the checkpoint tail (M=7104 vs M=7120; the prefix-cache config changed
the tail split, not the full-chunk geometry). 12 calls/rank per shape = 10 × M=12288 chunks
+ 1 × M≈7.1k tail + 1 × M=29. GG_LOG call count for the `N=25600 K=6144` row is 80 calls at
M=12288 + 8 at M=7104 across 4 ranks in both arms.

### 2. `--profile-ops` is not the cause

| arm build (unprofiled vs profiled) | profiled wall | unprofiled wall | overhead |
|---|---|---|---|
| main136 freeze | 30,235.5 ms | 29,905.6 ms (`b136`) | +329.9 ms (+1.10 %) |
| old112 freeze | 26,759.6 ms | 26,701.1 ms (`b112`) | +58.5 ms (+0.22 %) |

The unprofiled main136 arm is still ~3.2 s slower than old112 and the profiled-minus-unprofiled
gap is ~0.33 s — one tenth of the 4.8× row delta. The profile warning "profile-ops restores
synchronisations" is not the explanation. Note `probe130k.py` `text_sha256` is identical in all
four runs (`ff4bad565851cbeb9a22394e664180984d53a9d59f0e23b7e62fb015d55907e6`,
`req_sha256` `0abe58c8d915ea252ce0692594d0488fe42e1c9eb2f358f89bab20a43e656cda`,
130,013 prompt tokens, cached 0).

### 3. `tools/bench186.cpp` — same entry, same shape, x on card vs x in mapped host memory

`bench186 <libr4d.so> <M> [iters] [N] [K]` dlopens `r4d_rad_gemm_nt_ggml_tiled` (the same
function the ggml module calls), builds a q6_K weight (N=25600, K=6144), random bf16 x, and
times a call + stream sync for x in device memory and x in `hipHostMalloc(..., Mapped)` memory.
FNV-1a hash over the output bits is compared between the two x placements.

| lib | M | dev min / avg | host-mapped min / avg | host/dev | bits_equal |
|---|---|---|---|---|---|
| main136 freeze | 12288 | 53,638.5 / 56,531.1 µs | 271,649.8 / 273,501.7 µs | **4.84×** | 1 (hash `6354865b9e4fdd6f`) |
| main136 freeze | 7104 | 30,813.8 / 32,020.1 µs | 156,693.8 / 157,915.4 µs | **4.93×** | 1 (hash `2c6f43a378b18ac4`) |
| old112 freeze | 12288 | 53,406.0 / 56,411.7 µs | 271,483.9 / 273,263.2 µs | **4.84×** | 1 (hash `6354865b9e4fdd6f`) |
| old112 freeze | 7104 | 30,752.5 / 31,988.2 µs | 156,952.4 / 157,798.1 µs | **4.93×** | 1 (hash `2c6f43a378b18ac4`) |
| worktree build | 12288 | 53,449.4 / 56,398.0 µs | 271,644.5 / 273,163.3 µs | **4.84×** | 1 (hash `6354865b9e4fdd6f`) |

The kernel is identical between main136 and old112 (same dev time within 0.3 %, same host time
within 0.1 %, bit-identical outputs); the whole regression is the x memory placement. The
device-x call (~53.6 ms min at M=12288) matches 112's full-chunk call cost and the profile's
2,853 ms / 12 calls (~238 ms avg) is exactly the host-x call (~273 ms) blended with the tail
(M=7104, ~158 ms) and the tiny M=29 call.

### 4. The pointer and the code path

`RADIANCE_GG_LOG=1` launches in the :8011 arms show the x pointer:

- main136 arm `b136`: `gg_wm#9 ... M=12288 N=25600 K=6144 x=0x79f31d800000 y=0x79ef88ff2600`; old112 arm `b112`: `x=0x6fa6a5ff2a00 y=0x6fa5ff3f2600` (`x` is next to the device `y` slab in 112, far away in main136).
- Fixed build default arm `ffix`: `gg_wm#9 ... x=0x7a54c57f2a00 y=0x7a541ebf2600` (device slab, like 112).
- Fixed build with `RADIANCE_PLE_OVERLAP=1` arm `fleg2`: `x=0x7b6358a00000 y=0x7b5d047f2600` (host arena, like main136).

Code: slice 171 added `ple_overlap_on()` to `arch/deepseek41/deepseek41.cpp` (declared
`L.emb` is `RAD_DOMAIN_HOST`). With overlap on, the Engram linear is bound directly to `L.emb`
and the GEMM reads the mapped host rows in place; with overlap off, `engram_rows_dev` (`m.embd`)
is cast from the host arena and the GEMM reads device memory. The old default was `on` for every
device (`!e || e != "0"`), so the Mac unified path and the discrete AMD path both used in-place.
The 112 freeze (`6e2c0f15…`, 2026-12-29) predates 171, so it had the copy path; main136
(`dd0fab47`, 2026-12-31) carries 171. The dirty/host paging tier is not the cause
(weights by tier: main136 20.31 GiB VRAM / 17.42 GiB host / 0 B disk, mapped 103.00 GiB; both
freezes load the same weights the same way; the cost appears with a constant kernel and only
when x is in host memory).

## Fix

`arch/deepseek41/deepseek41.cpp` `ple_overlap_on()` (`1445-1457`): env still wins
(`RADIANCE_PLE_OVERLAP=0` off, `RADIANCE_PLE_OVERLAP=1` forces the old in-place form for
rollback); with no env, default = `p.unified || p.is_host_backend` from `rad_dev_props(0, &p)`.
A discrete HIP card (`unified == 0`, `is_host_backend == 0`) therefore takes the copy path;
unified Mac and host backend keep the pre-existing in-place path. Arithmetic is unchanged
(cast bf16→bf16 is an identity copy into `engram_rows_dev` and the same q6_K GEMM consumes the
same bits), verified by bench bit equality and engine `text_sha256`.

## Engine A/B — 130k spec OFF on `:8011` (one daily-down window per arm)

Harness: `/home/don/llms/research/radiance/deepseek-audit-20261215/a5-exp/`, AMD daily
`:8010` down per window (one-daily-down lease held; Mac daily `:8000` verified 200 before each
window), `window-down.sh` → `boot-arm.sh` (fixed build, `build/radiance_home`) →
`probe130k.py 8011` → graceful `kill -TERM` → `stop-arm.sh` → `restore-daily.sh` (verified
`{"status":"ok",...} DeepSeek-V4.1-Flash resident`, answers `OK`/`391`, watchdog timer active
after each). Config `arm-unprof136.yaml` (136 config, `profile-ops: false`, spec 0); harness was
extended to forward `RADIANCE_PLE_OVERLAP` into the systemd service (`boot-arm.sh
--setenv=...` + `arm-payload.sh` EXTRA) because `env VAR=1 bash boot-arm.sh` does not cross
systemd-run; arm `fleg` (run before the forwarding fix) is the default-fix repeat, not env=1.

| arm | build | env | prompt wall | vs base |
|---|---|---|---|---|
| `b136` | main136 freeze `76ad3b14…` | none | **29,905.6 ms** | base |
| `b112` | old112 freeze `eebb3696…` | none | 26,701.1 ms | −10.7 % vs base |
| `fleg2` | worktree build | `RADIANCE_PLE_OVERLAP=1` (in-place) | **29,904.9 ms** | +0.0 % vs base (rollback matches) |
| `ffix` | worktree build | unset (fix) | **25,481.5 ms** | **−4,424.1 ms = −14.79 %** |
| `fleg` | worktree build | unset (fix, repeat) | 25,487.9 ms | −14.78 % |
| `fprof` | worktree build | unset (fix, `profile-ops: true`) | 25,817.5 ms | profiled |

Acceptance: fixed vs base `(29,905.6 − 25,481.5) / 29,905.6 = −14.79 %` ≤ −3.0 % PASS;
same-binary env=1 vs env unset `(29,904.9 − 25,481.5) / 29,904.9 = −14.79 %` PASS; fixed is
also 4.57 % faster than the old112 freeze (25,481.5 vs 26,701.1) because the build includes the
daily-line additions after 112. All arms: 130,013 tokens, completion 16, cached 0,
`req_sha256 0abe58c8d915ea252ce0692594d0488fe42e1c9eb2f358f89bab20a43e656cda`,
`text_sha256 ff4bad565851cbeb9a22394e664180984d53a9d59f0e23b7e62fb015d55907e6` (bit-exact).

## Fixed-build profile (`fprof`, rank 0)

| row | main136 base | fixed | change |
|---|---|---|---|
| `blk.1.engram_kv.weight` (12 calls) | 2,853.491 ms, 237,790.9 µs/call | 589.029 ms, **49,085.8 µs/call** | **4.84×** |
| `blk.14.engram_kv.weight` (12 calls) | 2,853.569 ms, 237,797.4 µs/call | 601.869 ms, **50,155.8 µs/call** | **4.74×** |
| engram_kv rows sum | 5,707.1 ms | 1,190.9 ms | **−4,516.2 ms (4.79×)** |
| `engram_kv_rows.weight` (15 decode calls, N=6400) | 1.041 / 1.018 ms | 1.021 / 0.985 ms | not slower |
| `gemm_nt_ggml` total (8,716 calls, 324 rows) | 10,645.7 ms | 6,138.3 ms | **−4,507.4 ms (−42.3 %)** |
| all other 15 gemm shapes (calls identical) | 4,938.7 ms | 4,947.4 ms | +0.18 % (noise; worst single shape +0.80 %, none >2 %) |

Call cost is back to 112's level (112: 48.4 / 49.6 ms/call; fixed: 49.1 / 50.2 ms/call).
Only the two Engram GEMM rows switch path; `libr4d` code is untouched (`git diff dd0fab47..HEAD
-- libr4d` empty), other gemm rows keep the same geometry/kernel/operands (row count
unchanged: 324).

## Tests / gate

- `tests/arch_fakes.h`: NO_CORE arch tests compile `deepseek41.cpp` against the fake ABI;
  added a fake `rad_dev_props` (host backend, `is_host_backend=1`) so `ple_overlap_on()` stays
  on in host-side arch tests.
- `tests/config_test.cpp`: the option inventory predates layer-3's `--prefix-cache-dir`,
  `--prefix-cache-disk-mib`, `--prefix-cache-peers` (12078cc7) and was a pre-existing red
  check on `dd0fab47` (not caused by this slice); added legal values so the inventory is
  complete again.
- `ctest --test-dir build -R '^(ref_test|arch_test|deepseek41_test|config_test)$'`: **4/4
  passed** (4.17 s) after rebuild. `ctest` config/reschedule note: `config_test` case 15 and
  `deepseek41_test` case 191 both pass.
- Gate: `bun workflow/src/cli.ts gate radiance-1214-hip-p186 --repo <worktree>` **PASS digest
  `53a7a2280fb55952`** (`radiance-1214-hip`; configure 545 ms / build 490 ms incremental after
  manual full `-j8` build of tree + tests, no card opened; evidence
  `/home/don/llms/research/harbor/.harbor/evidence/2027-01-01T08-24-00-779Z-radiance-1214-hip-53a7a2280fb55952.json`).

## Files

- `arch/deepseek41/deepseek41.cpp` — `ple_overlap_on()` default by device/backend, env force.
- `tools/bench186.cpp` — same-freeze `gemm_nt_ggml` call bench (dev vs mapped host x, bit hash).
- `tests/arch_fakes.h` — fake `rad_dev_props` for NO_CORE arch tests.
- `tests/config_test.cpp` — legal values for 136's prefix-cache flags (pre-existing red).
- `docs/reports/186-amd-engram-kv.md`, `tasks/186-amd-engram-kv.md`, `MEMORY.md`.
- Scratch-only harness hooks: `a5-exp/arm-payload.sh` forwards `RADIANCE_PLE_OVERLAP`;
  `a5-exp/boot-arm.sh` adds `--setenv=RADIANCE_PLE_OVERLAP=...` (no effect on repo code).

## Risks / not changed

- Only Engram PLE in-place path changed; Mac unified default remains in-place (documented
  unchanged). `RADIANCE_PLE_OVERLAP=0` still disables overlap on all devices;
  `RADIANCE_PLE_OVERLAP=1` restores main136's in-place path.
- No `libr4d` kernel, dispatch table or WMMA tile change; `libr4d.so` rebuilt content is
  functionally identical (bench hash `6354865b9e4fdd6f` matches freeze).
- Not measured: full Mac arm re-run after the fix (should be unchanged because unified keeps
  overlap on), non-AMD discrete backends, and `RADIANCE_PLE_OVERLAP=1` on Mac (irrelevant).
- The `fprof` arm was profile-ops on the fixed binary; profile-ops overhead is +336 ms
  (+1.32 %, 25,817.5 vs 25,481.5), close to base's +330 ms (+1.10 %).
