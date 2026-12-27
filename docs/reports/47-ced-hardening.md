# 47 — CED hardening, tests, and daily promotion decision

**Branch:** `night/47-ced-hardening` (base `night/46-ced-ab`)
**Status:** complete — CED gates/tests pass; spare smoke parity holds; promoted
`ds41-1214-uncensored-ced-20261216`; daily healthy on `:8010`.

## Kickoff brief

Task: close the remaining CED audit hardening and tests, then decide/promote the daily. In
`arch/deepseek41/deepseek41.cpp`: validate `wskip` (`wb->seqused_h != nullptr`, `used >= T`,
non-negative block-aligned shift, and `wskip + ceil(ced_tail / bs_w) <= block_table_pitch`) before
rebasing the CED band window table, refusing the split cleanly on any failure; inspect the live
DSpark window/tap relationship and make the split safe/tested when tap layers sit above
`ced_cut` (live container taps are 37/38/39, cut is 20); and correct the false 4096-row comment to
the real split engagement threshold. Add focused `tests/arch_test.cpp` coverage for the CED
cut/shape gate and the `rad_arch_pass_key` CED-prefill unkeyed predicate (plus the new validation
helpers and DSpark safe condition). Build, run the tests and the `radiance-1214-hip` gate, run a
spare `:8011` DSpark-hybrid smoke (CED long prompt vs `RADIANCE_DS41_CED=0`, content/logprob
hashes, startup/answer checks), then, if it holds, cut a new freeze from this branch per
`radiance-daily-ops` (copy current DSpark `daily-host.yaml` with all five DSpark keys, update
PROVENANCE/MANIFEST, keep the current DSpark freeze as rollback, repoint `CURRENT`, restore via
`serve-boot.service`, verify new PID/cmdline, DSpark startup line, health, real answers and
restart `serve-watchdog.timer`); otherwise restore the old freeze and report the blocker.

Plan:
1. Commit this kickoff brief.
2. Add pure CED helpers (`ced_shape_gate`, `ced_band_geom`, `ced_wskip`, `ced_taps_safe`,
   `ced_prefill_dispatch`) in `arch/deepseek41/deepseek41.cpp`; use them in `declare()` /
   `step()` / `step_ced()` / `pass_key()`; gate the split on `wskip` validation and the DSpark
   band-window condition; fix the 4096-row comment to the measured ~5141-token threshold.
3. Include `deepseek41.cpp` in `tests/arch_test.cpp` and add pure predicate tests for the
   cut/shape gate, band geometry/threshold, `wskip` validation, DSpark tap-safety condition and
   the unkeyed CED-prefill `pass_key` predicate.
4. Configure/build in a 32 GiB scope, run `arch_test`, record counts/commands, run the
   `radiance-1214-hip` gate.
5. Stop watchdog and daily, boot the branch on spare `:8011` with the daily DSpark config (fresh
   HOME, unique salted long prompt), compare CED-on vs CED-off content/logprob hashes, verify
   DSpark startup line and real answers, then restore.
6. If smoke passes, cut the new freeze, update PROVENANCE/MANIFEST, repoint CURRENT, restore via
   `serve-boot.service`, verify the live PID/cmdline/startup line/health/answers and watchdog.
7. Finish the report with edits, before/after, commands/results, DSpark/4k decisions, promotion
   proof or hold reason; append durable memory; push the branch; run the final gate.

Acceptance: `docs/reports/47-ced-hardening.md` records edits, test commands/results, DSpark/4k
decisions, and promotion verdict (freeze/rollback/proof) or exact hold reason; gate/build passes;
daily healthy; no changes outside `Files` plus freeze artifacts if promoted.

## Changes

### 1. `wskip` validation in `step_ced`

Before (`arch/deepseek41/deepseek41.cpp`): the band dereferenced `wb->seqused_h[0]`
unconditionally, truncated a negative span with C++ integer division, and only checked
`R0c/bs_w + ceil(ced_tail/bs_w) <= block_table_pitch` (not the actual rebased `wskip`):

```cpp
const int64_t wskip = band ? ((int64_t)wb->seqused_h[0] - T) / bs_w : 0;
const RadOperand wbt = band ? praw2(wb->block_table + wskip, RAD_I32, S,
                                    wb->block_table_pitch - wskip)
                            : praw2(wb->block_table, RAD_I32, S, wb->block_table_pitch);
```

After: a pure `ced_wskip()` helper validates `wb->block_table && wb->seqused_h && bs_w > 0`,
`used >= n_tok`, `used >= ced_tail`, non-negative block-aligned span
`(used - ced_tail) % bs_w == 0`, non-negative `wskip = (used-ced_tail)/bs_w`, and
`wskip + ceil(ced_tail/bs_w) <= block_table_pitch`. The split gate calls it and the band reuses
the validated `wskip_ced`:

```cpp
int64_t wskip_ced = 0;
bool ced = ... && R0c >= ced_tail &&
           ced_wskip(wb, batch->n_tok, ced_tail, bs_w, &wskip_ced) &&
           ced_taps_safe(m.dsp, m.ced_cut, ced_tail,
                         c.window + m.dsp.block + (g.max_spec > 0 ? g.max_spec : 0));
...
const int64_t wskip = band ? wskip_ced : 0;
```

The shift condition now matches the band's actual rebased row (including later chunks whose
`seqused` starts at a recycled block base), refuses cleanly to the full path (`ced = false`)
instead of reading a negative/out-of-pitch row, and is evaluated from the same shared batch
geometry on every rank (rank-identical behavior). `ced_wskip()` zeroes `wskip_out` on every
refusal.

### 2. Pure CED gates shared by declare/step/pass_key

Extracted and reused the existing predicates (no schedule change for valid shapes):

- `ced_shape_gate(Cfg, &cut)`: last kv source as cut, `cut > 0 && cut*2 == n_layer`,
  `ratio[cut] <= 1`, every ratio `[cut, n_layer) <= 1`, every Engram `ple < cut`; `declare()`
  still prints `kv_max=cut` even on shapes that refuse the split and sets `ced_cut = ok ? cut : -1`.
- `ced_band_geom(n_tok, n_layers, cut, window, max_spec, override, bs_w)`: the band minimum
  `max(window+spec, (n_layers-cut)*window+spec)`, override only raises it, block-aligned `R0c`
  and `ced_tail = T - R0c`.
- `ced_taps_safe(Dsp, cut, Tail, window)` (section 3 below).
- `ced_prefill_dispatch(Model, batch)`: `m.ced && m.ced_cut > 0 && m.aw == m.g.world &&
  batch->n_tok > 1024 && batch->n_out <= 1`; used by both `step()`'s dispatch to `step_ced()`
  and `rad_arch_pass_key()` (0 for those live unkeyed prefills, 1 for every other pass).

### 3. DSpark stale-tap decision (above-cut taps)

Inspected the live container with `rad-info` and the source:

- `dspark_target_layer_ids = 37 38 39` — all above `ced_cut = 20`.
- `sliding_window = 128`, `dspark_block_size = 5`, daily `num-speculative-tokens = 5`.
- Drafter cache group window is `c.window + block + max_spec = 128 + 5 + 5 = 138`; the DSpark
  query attention reads `c.window + block = 133` positions (`drf.window = c.window + 1 = 129`).
- The encoder pass writes taps at layers `<= ced_cut` over all `T` rows; layers above the cut
  (`37..39`) are written only by the band pass, rows `[R0, R0 + ced_tail)`. Rows below `R0` in
  `m.dsp.src` are stale from an earlier step, and `dsp_context` mirrors all trunk rows in order
  (the drafter's fixed window cache retains only its trailing 138 rows).

Decision: gate the CED split on the band tail covering the entire drafter cache window, rather
than rewriting the drafter or disabling CED on the DSpark daily. `ced_taps_safe()` returns true
when `!d.on`, when no tap is above `ced_cut`, or when `ced_tail >= window` (138). At the live
band minimum (2,565 rows at 40 layers/cut 20/window 128/max_spec 5, and 2,576 at a 6,144-token
prompt) the tail is far above 138, so the DSpark+CED hybrid daily is unchanged; tests cover
boundary 138/137, taps at/below the cut, an above-cut tap, and drafter off.

### 4. 4k gate and comment

The old comment claimed a 4096-row chunk gets the split; in fact the disjoint-staging gate
(`R0c >= band_rows && R0c >= ced_tail`) refuses it: at 4096, `band_rows=2565`, `R0c=1520`,
`ced_tail=2576` (`R0c < band_rows` and `R0c < ced_tail`). With the live shape
(40 layers, cut 20, window 128, max_spec 5, window block 16), the split first engages at
**5,141 tokens** (`R0c=2576`, `tail=2565`); 5,140 gives `R0c=2560 < tail=2580` and still
refuses, 5,152 gives `R0c=2576`, `tail=2576` and splits. Comment corrected to 5,141 and the
threshold documented/tested; no untested staging rewrite was attempted (per slice).

### 5. Focused CED tests (`tests/arch_test.cpp`)

`arch_test.cpp` now includes `../arch/deepseek41/deepseek41.cpp` (with `RAD_ARCH_NO_EXPORTS=1`
already defined by the test) and adds five pure tests:

- `deepseek41_ced_shape_gate_requires_half_depth_cut_ratio_and_early_engram`
- `deepseek41_ced_band_gate_refuses_4k_and_engages_at_5141`
- `deepseek41_ced_wskip_validates_host_mirror_alignment_and_pitch`
- `deepseek41_ced_taps_safe_requires_band_to_cover_drafter_window`
- `deepseek41_ced_prefill_dispatch_is_the_unkeyed_pass_key_predicate` (calls
  `deepseek41::pass_key` directly on `models[0]` for n_tok 1024/1025, n_out 1/2, TP3
  attention-zero, non-CED/zero-cut, and null inputs)

No full model/boot is needed.

## Build and test results

Commands (32 GiB scope for the compile tree):

```bash
systemd-run --user --scope -p MemoryMax=32G -- bash -c '
  cd /home/don/llms/research/radiance-r25m/.worktrees/night/47-ced-hardening &&
  cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 &&
  cmake --build build --target arch_test -j16 &&
  cmake --build build -j24'
./build/tests/arch_test
```

Result: build exit 0; `arch_test` exit 0:

```text
ok   deepseek41_ced_shape_gate_requires_half_depth_cut_ratio_and_early_engram
ok   deepseek41_ced_band_gate_refuses_4k_and_engages_at_5141
ok   deepseek41_ced_wskip_validates_host_mirror_alignment_and_pitch
ok   deepseek41_ced_taps_safe_requires_band_to_cover_drafter_window
ok   deepseek41_ced_prefill_dispatch_is_the_unkeyed_pass_key_predicate
304650 check(s) over 348 case(s) (2 skipped) in 2.30 s, 2.31 s of CPU
```

Build gate (`radiance-1214-hip`, configure + `cmake --build build -j8` + executable check):

```bash
cd /home/don/llms/research/harbor
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/47-ced-hardening --json
```

Result: `verdict: pass`, `status: passed`, digest `a1419d6e56aad806` (configure exit 0, build
exit 0; earlier pass `cb1d0914fc331608` after the same code). The tree was built from source
HEAD `756ae926f4a42a76225c98957c4d0eff34284673`; `build/bin/radiance` sha256
`d07b88c0ad432b427561a5ec62e9619fdbd999b17b52b90d4164ce6930e7b4dc` (24,756,120 B),
`build/radiance_home/architectures/deepseek41.so` sha256
`3ba42d1c63becc312ec9b51d9bd3f8feaf639ee1f0e7ab2b5e105e181968e7fc`.

## Spare `:8011` smoke (DSpark hybrid, CED-on vs CED-off)

Window: stopped `serve-watchdog.timer`, stopped the daily (`pid 689333`) by listen PID with
`s47/window-down.sh`, verified no radiance/KFD process, VRAM 236 MiB, MemAvailable 113 GiB.
Arm config `scratch/s47/arm.yaml` is a copy of the current DSpark `daily-host.yaml` with only
`host: 127.0.0.1` and `port: 8011` changed; all five DSpark keys are intact (`spec-ngram: 0`,
`num-speculative-tokens: 5`, `draft-hybrid: on`, `draft-expert-placement: host`,
`host-pool-mib: 72000`). Each arm used its own fresh HOME; the smoke prompt was s44 prompt A
with unique salt `[s47-CED-d538736f] ` (6,153 tokens, `cached_tokens: 0`).

Commands:

```bash
S=/home/don/.hermes/profiles/harbor-abl/cache/scratch/s47
WT=/home/don/llms/research/radiance-r25m/.worktrees/night/47-ced-hardening
bash $S/window-down.sh
BIN=$WT/build/bin/radiance RH=$WT/build/radiance_home CED=1 \
  bash $S/boot-arm.sh on $S/arm.yaml 1
python3 $S/probe47.py $S/on.json
python3 ~/.hermes/profiles/harbor-abl/skills/mlops/radiance-daily-ops/scripts/prefill-probe.py \
  --port 8011 --log $S/arm-on.log
bash $S/stop-arm.sh on
BIN=$WT/build/bin/radiance RH=$WT/build/radiance_home CED=0 \
  bash $S/boot-arm.sh off $S/arm.yaml 0
python3 $S/probe47.py $S/off.json
bash $S/stop-arm.sh off
```

Both arms booted in 20 s, resident, `ced=1 cut=20` / `ced=0 cut=20`, and both printed:

```text
I speculation: 'dspark' proposes 5 token(s) in ONE block pass over 5 row(s) (mask id 128799, window 129); prompt lookup fills in for any sequence it declines
```

Parity (same prompt, greedy, `max_tokens=64`, `logprobs=true, top_logprobs=5`):

| check | CED-on | CED-off | match |
|---|---|---|---|
| long prompt tokens / cached | 6153 / 0 | 6153 / 0 | yes |
| long content / content sha256 | `7731` / `7f9a4b41bf305e9a5c50a7616324296bcd720e8d3c0dc6abbd70a7ccb91dbadb` | same | **identical** |
| long logprob sha256 | `414e66f9eb500035100cbdf4267c6a94766e9e5a628315bb3b5007ee0a380a25` | same | **identical** |
| long response time (log) | ttft 1.50 s, 1.54 s total | ttft 1.92 s, 1.96 s total | 1.25× faster with CED |
| `Reply with exactly: OK` | `OK` (sha `565339bc…`) | same | identical |
| `What is 17 * 23?` | `391` (sha `a934c244…`) | same | identical |

Zero error/step-failure/segfault lines in either arm log (`grep -a -c -E "^E |step failed|segfault|assert"`
= 0/0); arm stops took 2 s each and returned VRAM to 236 MiB, MemAvailable 113–114 GiB.

Cold prefill probe on the CED-on arm (unique nonce, max_tokens 1, cache 0):

```text
prompt_tokens=25693 ttft=7.28s wall=7.28s prefill=3529 tok/s
prompt_tokens=25694 ttft=6.80s wall=6.81s prefill=3779 tok/s
```

(`PROVENANCE.json` records the 25694-token, 6.80 s = 3779 tok/s run; both exceed the incumbent's
recorded 3426 tok/s.)

## Promotion verdict — promoted

- **Freeze:** `/home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-ced-20261216`
  (binary 24,756,120 B, sha256 `d07b88c0ad432b427561a5ec62e9619fdbd999b17b52b90d4164ce6930e7b4dc`;
  home 352 MiB, `deepseek41.so` sha256 `3ba42d1c63becc312ec9b51d9bd3f8feaf639ee1f0e7ab2b5e105e181968e7fc`).
- **Source:** `sourceHead 756ae926f4a42a76225c98957c4d0eff34284673` (branch
  `night/47-ced-hardening`), 2.9.0 build.
- **Config:** `daily-host.yaml` copied from `ds41-1214-uncensored-dspark-20261215` and
  `diff`-identical (all five DSpark keys preserved; model/container unchanged).
- **Rollback:** `ds41-1214-uncensored-dspark-20261215` kept intact; rollback is
  `ln -sfn ds41-1214-uncensored-dspark-20261215 .../ds41-daily/CURRENT` then
  `systemctl --user start serve-boot.service`.
- **Provenance gate:** `harbor promote --incumbent …/ds41-1214-uncensored-dspark-20261215
  --candidate …/ds41-1214-uncensored-ced-20261216 --json` returned `"ok": true, "problems": []`
  (candidate features superset of incumbent; recorded prefill 3779 >= 3426; new binary hash and
  new commits). `PROVENANCE.json` updated with sourceHead, 44 new branch commits, added CED
  features, binary hash, prefill and gate summary; `MANIFEST` appended with the promotion entry.
- **Repoint/restore:** `CURRENT` symlink repointed to `ds41-1214-uncensored-ced-20261216`,
  caches dropped, restored via `systemctl --user start serve-boot.service` (`rc=0`), listener
  PID `737643`.

Live proof:

```text
CURRENT -> /home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-ced-20261216
pid 737643 exe /home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-ced-20261216/radiance
cmdline: .../ds41-1214-uncensored-ced-20261216/radiance --config .../ds41-1214-uncensored-ced-20261216/daily-host.yaml
startup: radiance: deepseek41: ced=1 cut=20 n_layer=40 kv_max=20
startup: I speculation: 'dspark' proposes 5 token(s) in ONE block pass over 5 row(s) (mask id 128799, window 129); prompt lookup fills in for any sequence it declines
startup: I weights by tier VRAM 22.79 GiB, host pool 17.16 GiB, container on disk 0 B, mapped 103.00 GiB (rank 0)
health: {"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
answers: Reply with exactly: OK -> OK; What is 17 * 23? -> 391
watchdog: active/enabled; serve-watchdog status: fails=0 deep=0/0 :8010=UP reset=clean
:8011: no listener (spare arms stopped)
```

## Live state

Daily is live on `:8010` from `ds41-1214-uncensored-ced-20261216`; old DSpark freeze remains the
rollback; `serve-watchdog.timer` is active/enabled with `fails=0`. No repo changes outside the
three `Files` entries (plus append-only `MEMORY.md` and the freeze artifacts).

## Artifacts

- Scratch: `/home/don/.hermes/profiles/harbor-abl/cache/scratch/s47/`
  (`arm.yaml`, `prompt.json`, `probe47.py`, `on.json/out`, `off.json/out`, `arm-on.log`,
  `arm-off.log`, `prefill-on-{1,2}.out`, `boot-*.out`, `stop-*.out`, `window-down.out`)
- Gate JSONs: `/tmp/47-gate-2.json`, `/tmp/47-gate-3.json`
- Promotion check: `/tmp/47-promote-check.json`
- Freeze: `/home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-ced-20261216/`
