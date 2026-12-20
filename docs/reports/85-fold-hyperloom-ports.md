# 85 — Fold the Hyperloom ports (57 ngram, 58 MXFP4) onto the daily line

**Branch:** `night/85-fold-hyperloom-ports` (base `night/79-sparse-sink-port`, tip `c1e6680a`)
**Status:** complete — `radiance-1214-hip` build gate passed (digest `7484cde37750a50a`),
host `ref_test` / `arch_test` / `deepseek41_test` 10/10 passed, no GPU opened, daily unchanged
on `:8010` with `serve-watchdog.timer` active.

## Kickoff brief

Task as understood: on the daily line tip `c1e6680a` (`night/79-sparse-sink-port`), fold the two
Hyperloom/KernelForge ports that sit only on the parallel v2.10.1 audit line: 58's MXFP4 GEMV
candidate (`libr4d/r4d_gemm_mxfp4a8_gemv.hip`) and 57's ngram_ids fast path
(`libgeneric/gen_ngram_ids.hip`). 79's sparse-sink port is already present
(`libr4d/r4d_ds41_sparse.hip` blob `e254bb51265c908d70e5e190543b18397dfe5445`, nothing to do).
This is lineage integration / anti-bitrot, not a KEEP claim: neither 58 nor 57 met the >=5%
real-model bar (both PARK).

Plan: verify base and blobs; apply 58's exact candidate diff and verify the applied blob;
hand-port 57's fast path onto this line's pre-2.10.1 ngram kernel (no `compressed_pad` operand,
ABI unchanged); run the `radiance-1214-hip` build gate in this worktree; run the host ctest
targets; write this report; append one `MEMORY.md` line after the gate passes; commit and push
the slice branch to `fork`.

Acceptance: diff against base touches only `libgeneric/gen_ngram_ids.hip`,
`libr4d/r4d_gemm_mxfp4a8_gemv.hip`, `docs/reports/85-fold-hyperloom-ports.md`, and `MEMORY.md`;
MXFP4 kernel applied blob equals `1c946245fc54b03a5edbe558ce8b1642f41b10be`; ngram kernel has
57's 4-gram / 6-per / 18-head fast-path coverage with no new ABI operand; `ref_test` passes;
gate passes with digest quoted; report committed and branch pushed; daily healthy and watchdog
active.

## SHAs and provenance

- Base commit: `c1e6680a0fcff4ccf55e8ac3606b56650ae58f70` (`night/79-sparse-sink-port`).
- Kickoff brief commit (empty): `8e3b6a3fbbcca1239084960a68baaadbecde0019`.
- 58 kernel commit: `f75eb976049ac251fdfe8fdc1ac37c91c2fda229`.
- 57 kernel commit: `5e08ee384886a7806a1f21caa576a2cf070177b5`.
- Hyperloom source tree: `/home/don/llms/research/hyperloom-study/radiance-clean`.
  - 58 candidate: commit `868c4fa6877d4ed81a760af96132b48c99cac972` (`iter-1`), diff extracted with
    `git -C ... show --format= 868c4fa6 -- libr4d/r4d_gemm_mxfp4a8_gemv.hip`.
  - 57 candidate: commit `c8e64aa35ab0410b307d80e58748b79e764449e0` (`iter-3`), patch source
    `forge_experiments/best/iter_003/forge.patch`; already-ported v2.10.1 reference form is
    `night/57-ngram-ids-fastpath:libgeneric/gen_ngram_ids.hip` (commit `ef52de31`, blob
    `2ab1ab1ccbaec55dc06802284f32595475626dea`).

## Kernel blobs

| File | Base blob | Applied blob |
|---|---|---|
| `libgeneric/gen_ngram_ids.hip` | `757173380760a5c052a3031f0cc44fd7b24dc868` | `45359d0dd6479b3d794e34f83b92e5c30064b946` |
| `libr4d/r4d_gemm_mxfp4a8_gemv.hip` | `c0729e59d216a0588df20330fdb2ed4253c6cf7b` | `1c946245fc54b03a5edbe558ce8b1642f41b10be` |
| `libr4d/r4d_ds41_sparse.hip` | `e254bb51265c908d70e5e190543b18397dfe5445` | unchanged |

The MXFP4 applied blob matches the required target `1c946245fc54b03a5edbe558ce8b1642f41b10be`
exactly. The ngram applied blob differs from 57's v2.10.1 blob `2ab1ab1c` only because this line
has no `compressed_pad` / official-Engram operand (see adaptation notes below).

## Diffstat

`git diff --stat c1e6680a..5e08ee38`:

```text
 libgeneric/gen_ngram_ids.hip     | 122 ++++++++++++++++++++++++++++++++++++++++--
 libr4d/r4d_gemm_mxfp4a8_gemv.hip |  19 +++---
 2 files changed, 127 insertions(+), 14 deletions(-)
```

Per kernel commit:

```text
f75eb976 85: apply 58 MXFP4 GEMV fast-path candidate
 libr4d/r4d_gemm_mxfp4a8_gemv.hip | 19 +++++++++++--------
 1 file changed, 11 insertions(+), 8 deletions(-)

5e08ee38 85: port 57 ngram_ids fast path onto the daily kernel
 libgeneric/gen_ngram_ids.hip | 122 ++++++++++++++++++++++++++++++++++++++++--
 1 file changed, 116 insertions(+), 6 deletions(-)
```

## What changed

### 58 — MXFP4 GEMV fast path (exact candidate diff)

Applied cleanly with `git apply` against base blob `c0729e59` (the same base blob as 58 used),
so the candidate patch is byte-identical in effect and produces target blob `1c946245`.

- `r4d_gemm_mxfp4a8_gemv_kernel`: each wave owns a contiguous, evenly balanced span of k-groups
  (`gq = groups / KW`, `gr = groups % KW`, `gstart`/`gend`) instead of striding `gi += KW`, so its
  weight loads stream a contiguous span of the tile.
- `r4d_gemm_mxfp4a8_gemvw_kernel`: hoists the per-row A pointer `pa` out of the inner loop, clamps
  the row index for the tail (`rr = live ? row : M - 1`) and inserts a compiler memory barrier
  before the scale read; dead rows load a valid row instead of zeroing eight fragments.

### 57 — ngram_ids fast path (hand port, no cpad operand)

Ported from the 57 reference form onto the daily line's pre-2.10.1 `gen_ngram_ids.hip`. The daily
kernel has **no** `compressed_pad` operand and no official DEAD (-1) mode; ABI is unchanged
(no new operand, `NGRAM_IDS_PARAMS` untouched). Adaptations from the v2.10.1 port:

- Fast-path guard is `ngram == 4u && per == 6u && heads == 18u` (57's `!cpad` term dropped because
  this line has no `cpad` parameter). Per-head divisor validity is still checked in shared memory
  (`d > 0 && d <= 0xffffffff`, `s_fast_ok` set by block ballot) and a bad divisor falls back to the
  generic body.
- The fast branch's cold-window fallback uses this line's `eos` directly (57's `cold` variable is
  `-1` only in the official mode that does not exist here).
- Carried per 57: shared `NgFastHead` exact-reciprocal staging (`magic = ~0ULL / d`,
  `ng_fast_head`), unrolled 18-head modulo chains for the 4-gram shape, tail-window prefetch for
  `blockIdx.x == 0 && threadIdx.x == 0 && !nacc && slen >= 3`, and the direct 3-slot `win[0..2]`
  write-back returning immediately after the hashes.
- Preserved unchanged: the generic body for every other shape, the existing `nacc` shifted
  write-back, the cold-window = EOS semantics, and the operand list / ABI.

## Validation

### Equivalence of generic and fast paths (4-gram / 6-per-block / 18-head)

`ref_test` passes on this line (unchanged source; 57's `64f369e9` ref_test edit was not needed).
Its `op_ngram_ids` fixture on this line uses `kHeads = 16, kNgram = 3`, so it does not itself drive
the 18-head fast branch; a scratch host mirror of the two formulas (not committed) checked the
exact arithmetic for the fast shape:

- `ng_fast_head` exact floor-modulo vs Python floor-mod over 200,000 random int64 values across
  divisors including `1`, `2^32-1`, `2^31` and realistic vocab sizes: all matched.
- Generic body vs fast branch for 500 random configurations of the 4-gram / 6-per / 18-head shape
  (random multipliers including negative values, EOS tokens in the token stream, warm/cold
  windows, `nacc` offsets, vocab sizes up to `2^32-1`, slen 1..12): all 18 ids per row matched.
- Tail-window 3-slot write-back matches the generic `keep[]` result for `slen >= 3`.

### Build gate — `radiance-1214-hip`

From `/home/don/llms/research/harbor`:

```bash
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/85-fold-hyperloom-ports --json
```

Full result (`rc=0`, evidence
`/home/don/llms/research/harbor/.harbor/evidence/2026-12-20T13-55-17-592Z-radiance-1214-hip-7484cde37750a50a.json`):

```json
{
  "verdict": "pass",
  "status": "passed",
  "recipe": "radiance-1214-hip",
  "repo": "/home/don/llms/research/radiance-r25m/.worktrees/night/85-fold-hyperloom-ports",
  "startedAt": "2026-12-20T13:55:17.592Z",
  "ms": 1079,
  "steps": [
    {
      "id": "configure",
      "cmd": "cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 > /tmp/1214-hip-configure.log 2>&1",
      "exit": 0,
      "ms": 503,
      "status": "passed",
      "tail": []
    },
    {
      "id": "build",
      "cmd": "cmake --build build -j8 > /tmp/1214-hip-build.log 2>&1 && test -x build/bin/radiance",
      "exit": 0,
      "ms": 576,
      "status": "passed",
      "tail": []
    }
  ],
  "digest": "7484cde37750a50a"
}
```

The worktree build was pre-warmed in a 32 GiB `systemd-run --user --scope` with
`cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201` and
`cmake --build build -j8`; the gate then re-ran configure+build incrementally and passed.

### Host tests

Command (from the built worktree):

```bash
ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test' --output-on-failure
```

Exact output (`rc=0`):

```text
Test project /home/don/llms/research/radiance-r25m/.worktrees/night/85-fold-hyperloom-ports/build
      Start 147: arch_test
 1/10 Test #147: arch_test ........................   Passed    2.45 sec
      Start 181: ref_test
 2/10 Test #181: ref_test .........................   Passed    0.73 sec
      Start 149: bailing_hybrid_arch_test
 3/10 Test #149: bailing_hybrid_arch_test .........   Passed    4.42 sec
      Start 150: breeze_arch_test
 4/10 Test #150: breeze_arch_test .................   Passed    0.01 sec
      Start 151: deepseek41_test
 5/10 Test #151: deepseek41_test ..................   Passed    0.02 sec
      Start 159: fishomni_arch_test
 6/10 Test #159: fishomni_arch_test ...............   Passed    0.00 sec
      Start 161: flint_arch_test
 7/10 Test #161: flint_arch_test ..................   Passed    0.28 sec
      Start 176: qwen3vl_arch_test
 8/10 Test #176: qwen3vl_arch_test ................   Passed    0.01 sec
      Start 187: spark25_arch_test
 9/10 Test #187: spark25_arch_test ................   Passed    0.01 sec
      Start 191: wan_arch_test
10/10 Test #191: wan_arch_test ....................   Passed    0.00 sec

100% tests passed, 0 tests failed out of 10

Label Time Summary:
fast    =   7.93 sec*proc (10 tests)
unit    =   7.93 sec*proc (10 tests)

Total Test time (real) =   8.03 sec
```

## GPU / daily state

This slice opens no GPU: it ran only the HIP `gfx1201` compile gate (no card opened) and host
ctest. No daily config, freeze, or serve was changed. Read-back at the end of the slice:

```text
curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}

systemctl --user is-active serve-watchdog.timer   -> active
systemctl --user is-enabled serve-watchdog.timer  -> enabled
```

## Files touched

- `libgeneric/gen_ngram_ids.hip`
- `libr4d/r4d_gemm_mxfp4a8_gemv.hip`
- `docs/reports/85-fold-hyperloom-ports.md`
- `MEMORY.md`
