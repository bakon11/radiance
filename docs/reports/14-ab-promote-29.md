# 14 — A/B the 2.7 heat policy and promote 2.9

2026-12-13 · branch `night/14-ab-promote-29` · base `night/13-heat-29` (`616d2f97`, v2.9.0
`acd90986` + replicated compressed/index KV + the 2.7 heat defaults) · worktree
`/home/don/llms/research/radiance-r25m/.worktrees/night/14-ab-promote-29`

The 2.9.0 + replicated-KV candidate (`night/10-rebase-29`) tied the 2.7.0 daily on 100k code
decode and lost 1.2–2.2 % on 100k prose decode (`docs/reports/12-29-ab.md`); the engines
differed in the heat policy 2.8 changed (`min-gain 2.50 layer-floor 0.50`). Slice 13 restored
the daily's `min_gain 1.50 / layer_floor_frac 0.80` in `core/place/heat.h`. This slice builds
that tree, A/Bs it against the 2.7 freeze on the same 100k prompts, and promotes only if warm
c1 code and prose are at least the daily's (prose not below by more than 0.5 %) and the quality
gate stays within ±2 of HE 157 / GSM 195.

## Arms

| | A (daily) | B (candidate) |
|---|---|---|
| engine | freeze `ds41-kvrep270-20261213` (2.7.0 `30872f44` + replicated KV) | `night/13-heat-29` `616d2f97` (v2.9.0 + KV port + 2.7 heat) |
| binary md5 | `5d65d6f9af4ef9306dc4e29593404bd0` (freeze) | `6fb99fe8d52cb3ec457374d3ace96fed` |
| `radiance_home` | `…/ds41-daily/ds41-kvrep270-20261213/home` | `…/.worktrees/night/14-ab-promote-29/build/radiance_home` |
| yaml | `spare-8011-27.yaml` = daily `daily-host.yaml`, `port: 8011` | `spare-8011-29.yaml` = same, one 2.7-only key dropped |

## Build gate

The default gfx1201 HIP Release configuration, `-j8`, no card opened and no boot; the build ran
while the daily kept serving on `:8010`:

```
$ cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201
-- radiance: HIP Release flags '-O3 -DNDEBUG'
-- libr3d: RDNA3 (gfx11xx) only, and this build targets gfx1201 -- not built
-- libhalo: RDNA 3.5 (gfx115x) only, and this build targets gfx1201 -- not built
-- libr2d: RDNA2 (gfx103x, gfx10-3-generic) only, and this build targets gfx1201 -- not built
-- libv20: Vega 20 (gfx906) only, and this build targets gfx1201 -- not built
-- libcdna: AMD CDNA1 (gfx908) only, and this build targets gfx1201 -- not built
-- Configuring done (1.4s)
$ cmake --build build -j8 > build-14.log 2>&1; echo rc=$?      # first pass capped at 600 s: 1168/1187
$ cmake --build build -j8 > build-14b.log 2>&1; echo rc=$?
rc=0
$ grep -nE 'error:|FAILED' build-14.log build-14b.log
build-14.log:4450:                 from /usr/include/c++/15/system_error:45,
```

The one hit is an include chain, not a diagnostic. Artifacts are newer than the heat header:

```
$ ls -l --time-style=+%F_%T build/bin/radiance build/radiance_home/architectures/deepseek41.so core/place/heat.h
-rwxrwxr-x 1 don don 24648280 2026-12-13_08:09:28 build/bin/radiance
-rwxrwxr-x 1 don don   620904 2026-12-13_08:18:00 build/radiance_home/architectures/deepseek41.so
-rw-rw-r-- 1 don don    22245 2026-12-13_08:06:56 core/place/heat.h
$ md5sum build/bin/radiance build/radiance_home/architectures/deepseek41.so
6fb99fe8d52cb3ec457374d3ace96fed  build/bin/radiance
9bbde7e96e0c09e7af634eb55f146c3b  build/radiance_home/architectures/deepseek41.so
```

## Arch suite

`arch_test` declares every shipped plugin's graph; no card opened, no engine booted, no daily
stopped:

```
$ ./build/tests/arch_test; echo rc=$?
304588 check(s) over 343 case(s) (2 skipped) in 2.20 s, 2.20 s of CPU
rc=0
```

The tree the daily will be measured against is built and green. Pending: the A/B window.
