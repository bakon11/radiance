# 96 — PR prep: DeepSeek CED prefill split onto upstream v2.12.1

**Base:** `night/2121-base` = origin/main `60883f88` (tag `v2.12.1`)
**Branch:** `night/96-pr-ced-prefill-split`
**Fork push:** `fork` (`https://codeberg.org/bakon/radiance.git`)

## Why

The cold-22k prefill gap between stock v2.12.1 and our v2.12.1 daily is mostly the
DeepSeek-V4.1 CED prefill split (causal encoder/decoder split, enabled only for
`n_tok > 1024`). Measured on the same box, v2.12.1 daily line:

| arm | cold ~22k prefill |
|---|---:|
| CED off + staging on | 5206.8 ms |
| CED on + staging on | 4028.1 ms |
| stock v2.12.1 baseline | 5330 ms |

CED alone is **−22.6% latency**. The `--prefill-staging off` switch is already
PR #1680; this slice isolates CED alone on a clean v2.12.1 tree for a second
upstream PR.

## Patch provenance

A CED-only patch was prepared at `/tmp/ced-only.patch`: the 10 hunks of
`git diff origin/main night/92-upstream-2121-merge -- arch/deepseek41/deepseek41.cpp`
**excluding** the unrelated `kv_fmt` hunk (`@@ -1416,14 +1480,21 @@`, the
`rad_kv_group_replicated` change). It applied cleanly to stock v2.12.1 with
`git apply /tmp/ced-only.patch` (rc 0). Hunks applied:

```
@@ -71,6 +71,7 @@ struct Cfg {              # attention.ced_replay / ced_band_rows / ced_force
@@ -83,6 +84,24 @@ struct Cfg {             # ced_shape_gate()
@@ -206,6 +225,12 @@ static int read_cfg(...)   # metadata + RADIANCE_DS41_CED A/B instrument
@@ -519,6 +544,27 @@ struct Model {           # ced_cut / ced / staging ops / pinned bounds map
@@ -1379,6 +1425,24 @@ buffers(...)           # band staging ops + band cu_seqlens/used buffers
@@ -1762,7 +1826,12 @@ layer(...)            # unfused collapse+norm for cut layer under split
@@ -2718,6 +2787,20 @@ declare(...)          # shape gate + ced= line
@@ -3104,8 +3187,716 @@ mix_f_beside(...)   # CedBandGeom, ced_wskip, ced_taps_safe, ced_split_gate,
                                                         #   ced_bounds, step_ced, ced_prefill_dispatch
@@ -3567,6 +4358,27 @@ step(...)            # dispatch to step_ced + pass_key
@@ -3601,4 +4413,8 @@ RAD_ARCH_CHAT_FORMAT # rad_arch_pass_key export
```

No `kv_fmt` / `rad_kv_group_replicated` hunk, no other daily files (`chat.cpp`,
tokenizer, checkpoint, OAI), no docs.

## Diff against base `60883f88`

```
 arch/deepseek41/deepseek41.cpp | 818 ++++++++++++++++++++++++++++++++++++++++-
 1 file changed, 817 insertions(+), 1 deletion(-)
```

The CED code is self-contained in `arch/deepseek41/deepseek41.cpp`:
`attention.ced_replay` / `ced_band_rows` / `ced_force` model metadata, the shape
gate (`ced_shape_gate`), pinned band bounds (`ced_bounds`), `step_ced()` and the
`pass_key` / `rad_arch_pass_key` integration. The temporary `RADIANCE_DS41_CED`
env A/B instrument in `read_cfg` remains on this measurement branch (upstream does
not accept env switches, so it will be removed for the final PR branch).

## Gate

Command (from `/home/don/llms/research/harbor`):

```
bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/96-pr-ced-prefill-split --json
```

Result:

```
{
  "verdict": "pass",
  "status": "passed",
  "recipe": "radiance-1214-hip",
  "repo": "/home/don/llms/research/radiance-r25m/.worktrees/night/96-pr-ced-prefill-split",
  "startedAt": "2026-12-23T06:57:33.205Z",
  "ms": 962,
  "steps": [
    { "id": "configure", "exit": 0, "status": "passed", "ms": 527 },
    { "id": "build",     "exit": 0, "status": "passed", "ms": 434 }
  ],
  "digest": "0945d3ac7ac9cf8d"
}
```

Gate digest: **`0945d3ac7ac9cf8d`** (passed; configure + build on
`-DRAD_GPU_TARGETS=gfx1201`, no card opened).

## Host tests (no GPU, from the gated build)

```
ctest --test-dir build -R '^(ref_test|arch_test|deepseek41_test)$' --output-on-failure
```

```
Test project /home/don/llms/research/radiance-r25m/.worktrees/night/96-pr-ced-prefill-split/build
    Start 157: arch_test
1/3 Test #157: arch_test ........................   Passed    2.62 sec
    Start 201: ref_test
2/3 Test #201: ref_test .........................   Passed    0.81 sec
    Start 162: deepseek41_test
3/3 Test #162: deepseek41_test ..................   Passed    0.08 sec

100% tests passed, 0 tests failed out of 3
Total Test time (real) =   3.57 sec
```

## No-GPU note

The gate is a HIP gfx1201 build only (`-DRAD_GPU_TARGETS=gfx1201`) and opens no
card; the host tests are CPU-only. No GPU window was taken this slice: the daily
on `:8010` and `serve-watchdog.timer` were left running and verified healthy
(`/health` → `{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`,
`serve-watchdog.timer` active). The CED on/off numbers above are the recorded
v2.12.1 daily-line measurements that motivated the split, not re-measured here.

## PR scope

Upstream PR against `v2.12.1` (`60883f88`) carrying only the DeepSeek-V4.1 CED
prefill split in `arch/deepseek41/deepseek41.cpp`; no other daily files, no
`kv_fmt` hunk, and (for the final PR branch) the `RADIANCE_DS41_CED` env A/B
instrument removed.

## Review

`bun workflow/src/review.ts --repo <this worktree> --head night/96-pr-ced-prefill-split
--base 60883f88 --slice tasks/96-pr-ced-prefill-split.md --json`:
**verdict `merge`** (251.3 s, 61725-byte diff, reviewer marked truncated but still ruled
mergeable), saved record
`.harbor/reviews/2026-12-23T07-02-15-668Z-night-96-pr-ced-prefill-split-1798009084389.json`.

Reasons: scope is right — diff is exactly the three files and the 10 CED hunks, no
`kv_fmt`/`rad_kv_group_replicated` change and no other daily files; gate and the three
host tests reproduce; the shape gate, `ced_split_gate`, `ced_wskip` and `pass_key` fail
safe to the stock program, pinned bounds are per distinct row count and freed in the
destructor, and the `RADIANCE_DS41_CED` env read is guarded and documented as
measurement-branch only. The reviewer also ran its own cold-19218-token A/B against
`:8011` on a candidate binary (stock v2.12.1 5292.5 ms, CED=1 4120.9 ms −22.1%, CED=0
5328.5 ms, identical `text_sha256` and decode speed across arms). Non-blocking notes:
the branch push was still pending at review time, the report's diffstat shows only the
`.cpp` (the full diff also adds this report and `MEMORY.md`), no new unit test covers the
pure helpers, and `step_ced` duplicates the stock `step()` body.
