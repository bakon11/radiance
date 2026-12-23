# 95 — PR prep: `--prefill-staging off` switch onto upstream v2.12.1

**Base:** `night/2121-base` = origin/main `60883f88` (tag `v2.12.1`)
**Branch:** `night/95-pr-prefill-staging-switch`
**Fork push:** `fork` (`https://codeberg.org/bakon/radiance.git`)

## Why

Stock v2.12.1 cold ~22k prefill measured **5294 ms** against our v2.12.1 daily's
**3825 ms** on the same box. Decomposition of the gap: the daily line's CED prefill
split (~23%, a separate, larger feature) and the `--prefill-staging off` switch (~5%;
daily-line commits `30872f44` / `91101c3c`). This branch prepares the small, general
CLI switch as a clean upstream PR.

On a stock v2.12.1 tree, the condition in `Engine::start()` always arms the prefill
stager whenever the budget made room for a ring: a large prefill copies its pooled
experts onto the card before the GEMMs that read them. With staging off, a prefill
step reads its pooled experts in place over the link, which is faster where the link
has the room. Measured on the same binary, v2.12.1 daily line:

| arm | cold ~22k prefill |
|---|---|
| `--prefill-staging on` (default) | 4028.1 ms |
| `--prefill-staging off` | 3824.7 ms |
| stock v2.12.1 baseline | 5294 ms |

Decode is neutral to slightly better with staging off. No environment variable, no
model special-casing; default stays `on`, so behavior when the flag is omitted is
byte-identical to v2.12.1. The option is general to any model with the pooled expert
arena (the stager is only armed when `r->program.arena_stage_bytes > 0` and the plan
is dynamic).

## Diff against base `60883f88`

Three core files, plus the config-test option inventory:

```
 core/config.cpp         | 5 +++++
 core/engine_bringup.cpp | 3 ++-
 core/rad_core.h         | 5 +++++
 tests/config_test.cpp   | 3 ++-
 4 files changed, 14 insertions(+), 2 deletions(-)
```

```diff
diff --git a/core/config.cpp b/core/config.cpp
@@ -701,6 +701,11 @@ const std::vector<ConfigOpt>& config_opts() {
                 &Config::tp_attn_rows, "heads", "rows"),
+        opt_bool("--prefill-staging", "MODE",
+                "on (default) | off -- copy a prefill step's pooled experts onto the card into\n"
+                "the arena's ring before the GEMMs that read them; off reads them in place over\n"
+                "the link instead, which is faster where the link has the room",
+                &Config::prefill_staging, "on", "off"),
         opt_bool("--weight-prefetch", "MODE",

diff --git a/core/engine_bringup.cpp b/core/engine_bringup.cpp
@@ -3573,7 +3573,8 @@ int Engine::start() {
         /* The prefill stager, where the budget made room. Only a step larger than every smaller
          * arena level finds the region unlent, so that is the smallest pass it arms for. */
-        if (r->program.arena_stage_bytes > 0 && r->plan.dynamic && !r->arena_levels.empty()) {
+        if (cfg_.prefill_staging && r->program.arena_stage_bytes > 0 && r->plan.dynamic &&
+            !r->arena_levels.empty()) {
             /* The smallest pass is one past every level that lends the ring. The span's shared

diff --git a/core/rad_core.h b/core/rad_core.h
@@ -1074,6 +1074,11 @@ struct Config {
      * collectives (RadBuildCtx::weight_prefetch_off), for an engine that shares its cards with
      * another server, where the second lane's read costs a queue switch every decode step. */
     bool  weight_prefetch = true;
+    /* --prefill-staging on|off: on (default) copies a prefill step's pooled experts into the
+     * arena's ring before the GEMMs that read them; off reads them in place over the link
+     * instead, which is faster where the link has the room (4028 -> 3825 ms cold 22k prefills
+     * on the same binary). */
+    bool  prefill_staging = true;
     /* --row-prefetch: read a host gather's table rows on the mapped tier ahead of or beside its
      * kernel (runtime/rowprefetch.h); CtxDesc::row_prefetch. */
     bool  row_prefetch = true;

diff --git a/tests/config_test.cpp b/tests/config_test.cpp
@@ -692,2 +692,3 @@ const std::map<std::string, std::vector<std::string>>& legal_values() {
-        { "--tp-attn-split", { "rows" } }, { "--weight-prefetch", { "off" } },
+        { "--tp-attn-split", { "rows" } }, { "--prefill-staging", { "off" } },
+        { "--weight-prefetch", { "off" } },
```

Note on scope: the task's `Files` lists the three core files, the report and
`MEMORY.md`. `tests/config_test.cpp` also needed the one-line `--prefill-staging`
legal-value entry: `every_listed_option_parses_and_is_reported_as_given` requires a
legal value for every option that takes one, so without this line `config_test`
fails on any tree carrying the new switch (the daily line hit the same failure and
fixed it in `4ccf36c8`). No other file is touched; no env var; default `on`.

## `--help` option text

```
    prefill-staging: MODE              on (default) | off -- copy a prefill step's pooled experts onto the card into
                                       the arena's ring before the GEMMs that read them; off reads them in place over
                                       the link instead, which is faster where the link has the room
```

## Gate

Command (from `/home/don/llms/research/harbor`):

```
bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/95-pr-prefill-staging-switch --json
```

Result:

```
{
  "verdict": "pass",
  "status": "passed",
  "recipe": "radiance-1214-hip",
  "repo": "/home/don/llms/research/radiance-r25m/.worktrees/night/95-pr-prefill-staging-switch",
  "startedAt": "2026-12-23T06:31:22.558Z",
  "ms": 1133,
  "steps": [
    { "id": "configure", "exit": 0, "status": "passed", "ms": 676 },
    { "id": "build",     "exit": 0, "status": "passed", "ms": 457 }
  ],
  "digest": "3cf55fafab61b1a4"
}
```

Gate digest: **`3cf55fafab61b1a4`** (passed; configure + build on `-DRAD_GPU_TARGETS=gfx1201`, no card opened).

## Host tests (no GPU, from the gated build)

```
ctest --test-dir build -R '^(ref_test|arch_test|deepseek41_test|config_test)$' --output-on-failure
```

```
Test project /home/don/llms/research/radiance-r25m/.worktrees/night/95-pr-prefill-staging-switch/build
    Start 157: arch_test
1/4 Test #157: arch_test ........................   Passed    2.71 sec
    Start 201: ref_test
2/4 Test #201: ref_test .........................   Passed    0.73 sec
    Start  14: config_test
3/4 Test  #14: config_test ......................   Passed    0.04 sec
    Start 162: deepseek41_test
4/4 Test #162: deepseek41_test ..................   Passed    0.08 sec

100% tests passed, 0 tests failed out of 4
Total Test time (real) =   3.63 sec
```

`config_test` covers the option inventory, including the new `--prefill-staging`
option parsed and reported as given.

## No-GPU note

The gate is a HIP gfx1201 build only (`-DRAD_GPU_TARGETS=gfx1201`) and opens no card;
host tests are CPU-only. The daily on `:8010` and `serve-watchdog.timer` were
unchanged by the build.

## Review

`bun workflow/src/review.ts --repo <this worktree> --head night/95-pr-prefill-staging-switch
--base 60883f88 --slice tasks/95-pr-prefill-staging-switch.md --json`:
**verdict `merge`** (33.7 s, 12225-byte diff, not truncated), saved record
`.harbor/reviews/2026-12-23T06-33-31-310Z-night-95-pr-prefill-staging-switch-1798007577669.json`.
Reasons: scope is right — only `Config::prefill_staging`, the `opt_bool` beside
`--weight-prefetch`, and the `cfg_.prefill_staging &&` guard in `Engine::start()`; no
env var, no behavior change with default on; `tests/config_test.cpp` is required by the
existing option-inventory test and the report/MEMORY say why; all four host tests pass
and `--help` prints the option as quoted; with staging off the stager is never
initialised so `r->stager.enabled()` stays false and the arena-loan edge at
`engine_bringup.cpp:3768` falls back cleanly; comments and measurements are honest and
labelled as daily-line figures. The one minor blemish (a duplicated context line in the
pasted `config_test` hunk) was fixed in this report.

## PR scope

Upstream PR against `v2.12.1` (`60883f88`) carrying only the general
`--prefill-staging on|off` CLI switch:

- `core/rad_core.h`: `Config::prefill_staging = true` with comment.
- `core/config.cpp`: `opt_bool("--prefill-staging", "MODE", ..., "on", "off")` beside
  `--tp-attn-rows` / `--weight-prefetch`.
- `core/engine_bringup.cpp`: guard the prefill-stager arming in `Engine::start()`
  with `cfg_.prefill_staging && ...`.
- `tests/config_test.cpp`: one inventory line so `config_test` accepts the option.

No env var, no model special-casing, no daily-line CED code, no other files. Default
on preserves v2.12.1 behavior byte-for-byte when the flag is omitted.

## Stock v2.12.1 control A/B (a-b-95)

Same binary/config except the new switch; both on spare `:8011` inside the daily-down wrapper;
daily restored after each arm. Cold ~22k prefill x3 and 48-token decode x3, protocol unchanged.

| Arm | cold prefill median | 48-token decode median |
|---|---:|---:|
| stock v2.12.1 (no switch key) | 5330.0 ms | 56.798 tok/s |
| stock + switch, `prefill-staging: on` (default) | 5328.6 ms | 56.811 tok/s |
| stock + switch, `prefill-staging: off` | **5084.4 ms** | 56.906 tok/s |

Default-on is within noise of stock (parity); `off` gives **−4.6% cold-prefill latency**
(5330.0 → 5084.4 ms) and decode neutral (+0.19%). Candidate-off prefill/decode outputs were
identical across reps; this is a general pooled-expert stager gate, not a model change.
(Timing gate: `radiance-1214-hip` passed; host ctest 4/4 passed; review verdict merge.)
