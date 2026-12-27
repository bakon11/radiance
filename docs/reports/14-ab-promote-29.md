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
| binary md5 | `f81dd02565767c0d32d0e608d323080c` | `6fb99fe8d52cb3ec457374d3ace96fed` |
| `radiance_home` | `…/ds41-daily/ds41-kvrep270-20261213/home` | `…/.worktrees/night/14-ab-promote-29/build/radiance_home` |
| yaml | `spare-8011-27.yaml` = daily `daily-host.yaml`, `port: 8011` | `spare-8011-29.yaml` = same, one 2.7-only key dropped |

Both arms ran under the same `systemd-run --user` wrapper (`LimitMEMLOCK=infinity`,
`LimitNOFILE=1048576`), the same env (`ROCR_VISIBLE_DEVICES=0,1,3,2`,
`HSA_USERPTR_FOR_PAGED_MEM=0`, `RADIANCE_R4D_MOE_LIVE=1`, `RAD_SINK_LDS_TR=1`,
`LD_LIBRARY_PATH=/opt/rocm-7.2.4/core-7.14/lib`) and the same container,
`/home/don/llms/models/rad/deepseek/iq2/ds41-iq2xxs-iq3xxs36-39-abl075-vision.rad` (`root`
identical in `GET /v1/models` for both). The A/B YAML delta is exactly the one 2.7-only key:

```
$ diff -u spare-8011-27.yaml spare-8011-29.yaml
@@ -10,7 +10,6 @@
     max-num-seqs: 4
-    prefill-staging: off
     # 6144, not 8192: at 409600 the 8192-batch arena OOMs at startup (also at pool 48k/56k).
     max-num-batched-tokens: 6144
```

`prefill-staging` does not exist in 2.9.0 (slice 10: `grep -rn prefill-staging core` =
nothing); 2.9's `busy-prefill-chunk: 1024` and the mover's own staging stream are its
replacement. `prefix-cache-mib: 8192`, the vision `weight-sidecar`, `expert-profile` and
`expert-pin-top` are the daily's own lines in both spares.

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

## The window

```
$ bash down.sh
still alive after 270s; SIGKILL
daily_down vram_mib=236
mem_available_gib=92
kfd_open=0
8010=000
timer=inactive boot_unit=inactive
```

`gpu-reset-state check` rc=1 (clean) and `MES(0) failed to respond` 0 before both boots. Each
arm booted on `:8011` from its own binary/home and was stopped with `systemctl --user stop`,
leaving VRAM at 236 MiB and `/dev/kfd` closed:

```
$ bash boot-arm.sh s14-armA …/ds41-kvrep270-20261213/radiance …/ds41-kvrep270-20261213/home spare-8011-27.yaml armA.log
resident after 30s log=/home/don/.hermes/cache/scratch/s14/armA.log
$ bash boot-arm.sh s14-armB …/night/14-ab-promote-29/build/bin/radiance …/night/14-ab-promote-29/build/radiance_home spare-8011-29.yaml armB.log
resident after 35s log=/home/don/.hermes/cache/scratch/s14/armB.log
$ bash stop-arm.sh s14-armA armA.log
arm_down vram_mib=236 kfd_open=0 8011=000
$ bash stop-arm.sh s14-armB armB.log
arm_down vram_mib=236 kfd_open=0 8011=000
```

Both engines printed the same heat policy at boot — that is slice 13's change on the 2.9
engine, and the 2.7 daily's own line for comparison:

```
A  I[0] heat engine: 3072 movable units, 64 moves a step, decay 0.985 hysteresis 1.50 min-gain 1.50 layer-floor 0.80 credit cap 512 admit-heat 8.0
B  I[0] heat engine: 3072 movable units, 64 moves a step, decay 0.985 hysteresis 1.50 min-gain 1.50 layer-floor 0.80 credit cap 512 admit-heat 8.0
```

Both loaded the same two replicated KV families and the same vision sidecar, and the 2.9 boot
shows the mover's staging stream (4 lines) that the 2.7 freeze does not have:

```
B  I kv tiers: kv_index_r2, kv_compressed_r2, kv_index_r1, kv_compressed_r1 (3.36 KiB of each entry) is the same on every rank and held once a slot: 3.36 KiB a slot rather than 13.44 KiB, so --prefix-cache-mib 8192 holds 4994148 tokens rather than 1248536
A  I kv tiers: kv_index_r2, kv_compressed_r2, kv_index_r1, kv_compressed_r1 (3.36 KiB of each entry) is the same on every rank and held once a slot: 3.36 KiB a slot rather than 13.44 KiB, so --prefix-cache-mib 8192 holds 4994148 tokens rather than 1248536
A/B I weight sidecar: 266 entries, 925.58 MiB in place of the container's 925.58 MiB, read from …/ds41-vision-sidecar.rad (--weight-sidecar): 266 x bf16
```

## Warm c1

Prompts: the slice-08 pair, `code` 99,997 tokens and `prose` 99,620 tokens. Per arm: one
`max_tokens=1` calibration request per prompt (cold prefill, and it fills the host prefix cache),
then three greedy reps per prompt, `max_tokens 128`, `ignore_eos`, chat completions, top-5
logprobs. Every rep hit `cache 98304` (98,304 tokens restored from the host tier), so all six
reps a table are warm. Decode is the server's `timings.predicted_per_second`; TTFT is
`timings.ttft_ms`.

| prompt | arm | decode tok/s (r1 / r2 / r3) | median | TTFT ms (r1 / r2 / r3) | median |
|---|---|---|---:|---:|---|---:|
| code | A 2.7 | 45.97 / 46.43 / 47.03 | **46.43** | 1603 / 1241 / 1215 | 1241 |
| code | B 2.9+heat | 41.12 / 46.04 / 46.60 | **46.04** | 1044 / 965 / 938 | 965 |
| prose | A 2.7 | 50.27 / 51.29 / 52.57 | **51.29** | 1232 / 1101 / 1042 | 1101 |
| prose | B 2.9+heat | 48.65 / 50.52 / 51.16 | **50.52** | 1014 / 949 / 931 | 949 |

Calibration (cold 100k prefill): A code 57.3 s / prose 69.3 s; B code 39.6 s / prose 46.4 s —
the same 1.45–1.5× prefill win slice 12 measured. Warm TTFT is lower on the candidate on both
prompts (code 1241 → 965 ms, −22 %; prose 1101 → 949 ms, −14 %). Engine lines for the same
requests agree, e.g. arm B prose rep 2:

```
I req chatcmpl-53442c2c136dd6715e300717 done from 127.0.0.1:48104 finish=length prompt=99620 (cache 98304) gen=128 reason=0 ttft=0.93s 51.2 tok/s 3.42s
```

Rep 1 after the calibration is a low outlier on both engines (post-calibration host-copy and
demotion work still draining: 41.1 tok/s on B code, 46.0 on A code); it is in the table but not
the medians' story.

## The bar

The acceptance bar: code and prose medians at least the 2.7 arm's, and prose not below by more
than 0.5 %.

| prompt | A 2.7 median | B 2.9+heat median | delta |
|---|---:|---:|---:|
| code | 46.43 | 46.04 | **−0.84 %** |
| prose | 51.29 | 50.52 | **−1.50 %** |

Both fail: code is not at least the daily's, and prose is 1.50 % below (the bar allows 0.5 %).
The 2.7 heat policy did not close the 100k-warm prose gap: B's prose medians were 50.66 / 50.20
before this change (slice 12, two passes) and are 50.52 with it, inside its own pass-to-pass
spread, while A's are 51.26 / 51.32 / 51.29. The heat defaults are therefore not the lever; the
rest of the 2.9 decode path is where the difference lives.

## Text and top-5 identity

Within each arm, all three reps of each prompt are identical: `ALL IDENTICAL` from
`bench.py compare`. Across arms, all six pairs are identical too:

| prompt | arm | text sha256 | selection sha256 |
|---|---|---|---|
| code | A and B | `7e1957fb829ce79a47aca0e0e30aae167095ad7caf00ea0001f35dc71456666b` | `aa3fe64e6a74cfa9e9c03908cf10d40af4ef115b0451f3ff9aa3cf8ed10dcea7` |
| prose | A and B | `1c3ee00d5c5e3c32f4abbef005fcdabc00ea00f075bda6143d44d1af8126fe2d` | `24fad8b7319f3bde4d71ba5b08adda6bcad1948a065c210f25f61b61f80a3145` |

So no cross-version arithmetic difference appeared on these prompts; the hashes are the same as
slice 12's. No difference is being called a bug.

## Verdict

```
$ readlink …/ds41-daily/CURRENT
ds41-kvrep270-20261213
```

**VERDICT: closed**

The bar failed on both prompts (code −0.84 %, prose −1.50 %), so the quality gate was not run
and the candidate was not promoted; `CURRENT` still points at the unchanged 2.7 freeze. The
daily was restored through the boot unit and the watchdog restarted:

```
$ systemctl --user start serve-boot.service; echo boot_rc=$?
boot_rc=0
$ systemctl --user start serve-watchdog.timer; systemctl --user is-active serve-watchdog.timer
active
$ pgrep -x radiance   -> 2337808  …/ds41-kvrep270-20261213/radiance --config …/ds41-kvrep270-20261213/daily-host.yaml
$ curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
$ curl -s localhost:8010/v1/models | …  -> DeepSeek-V4.1-Flash resident 4 .../ds41-iq2xxs-iq3xxs36-39-abl075-vision.rad
$ "Reply with exactly: 14-AB-CLOSED" -> '14-AB-CLOSED'
$ gpu-reset-state check (rc=1, clean), MES(0) failed to respond = 0
```

## Next lever

The heat policy is excluded. 2.9 still tiers on every decode step (the goal's own description;
the mover counters show 786–938 dispatches / 2677–2734 promotions across a handful of 100k
requests in both arms); the next lever is that per-decode-step tier check and its host-copy
work on the decode path, measured the same way — prose ≥ 51.3 tok/s at 100k warm — before a
2.10/3.0 promotion is attempted.

## Scope and limits

Only this report and `MEMORY.md` are changed in the branch; arm A ran the freeze's binary and home, arm B this
worktree's build, and no engine, script or config was edited. The scratch window
(`~/.hermes/cache/scratch/s14`) holds the prompts, per-rep JSON, arm logs and YAMLs.

Limits: TP4 only, one container, 128-token greedy continuations, two 100k prompts, one
calibration + three reps per arm (slice 12 ran two passes; this run's prose medians sit inside
its spread); the code delta (−0.84 %) is within the harness's ~0.9 % pass-to-pass noise, the
prose delta (−1.50 %) is not; quality gate was not run because promotion requires the bar to
pass first. The restored daily is the same freeze that was serving before the window.
