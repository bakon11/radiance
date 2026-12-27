# 46 — CED controlled A/B

**Branch:** `night/46-ced-ab` (base `night/45-ced-replay-fix`)
**Status:** complete — controlled three-arm A/B on spare `:8011`; `radiance-1214-hip` gate
passed; daily restored on `:8010`.

## Kickoff brief

Task: turn slice 45's single-run CED speed smoke into a controlled three-arm A/B on spare
`:8011`, using the same container and arm config. Build a fixed binary from
`night/45-ced-replay-fix` and a baseline binary from `night/43-ced-audit-fixes` (the same CED
code before the replay/pinned fix) with the same `radiance-1214-hip` configure. Run three arms:
(a) fixed CED-on, (b) fixed CED-off (`RADIANCE_DS41_CED=0`), (c) baseline CED-on. Measure the
five s44 prompts A/B/C/D/E (nominal 6144, 5397, 4053, 11987, 11597 tokens) with a unique
per-rep nonce/salt, 3 cold reps per prompt per arm, `max_tokens=3`, fresh HOME/prefix cache,
`cache 0` proven from the server `done from` line, server idle between reps. Report per-prompt
and combined medians/spread, baseline-vs-fixed delta, output content/logprob hash parity, exact
configs/commands, and no-crash evidence. No code changes: only `docs/reports/46-ced-ab.md` (plus
append-only `MEMORY.md`). No live promotion; restore `:8010` on
`ds41-1214-uncensored-dspark-20261215` with `serve-watchdog.timer` active and verify health and
answers.

Plan:
1. Commit this kickoff brief.
2. Export `night/45-ced-replay-fix` and `night/43-ced-audit-fixes` archives to scratch and build
   both with the `radiance-1214-hip` configure (`cmake -S . -B build -G Ninja
   -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201`); keep each binary + `radiance_home`.
3. Prepare one arm config copied from `daily-host.yaml` (spare `:8011`, `max-num-batched-tokens:
   6144`, `num-speculative-tokens: 0`, `spec-ngram: 0`, cold prefix cache) and a salted 15-prompt
   matrix (5 prompts x 3 reps) with content/logprob hashing.
4. Stop `serve-watchdog.timer`, take the daily down, boot each arm with its own fresh HOME and
   run the 15 cold requests; capture arm logs to prove `(cache 0)`, no crash, and server idle.
5. Summarise per-prompt/combined medians, min/max spread, hashes and baseline-vs-fixed delta;
   restore the daily, verify `:8010` health/answers and watchdog; append durable memory; push
   the branch and run the `radiance-1214-hip` gate.

Acceptance: `docs/reports/46-ced-ab.md` records all three arms, 5 prompts x 3 cold reps,
medians/spread, parity hashes, baseline-vs-fixed delta, and a clear verdict on whether the CED
prefill gain is real and whether the fix is speed-neutral on clean runs; `harbor gate`
(`radiance-1214-hip`) passes; daily health proof; no repo code edits.

## Setup

### Binaries (same configure, two archives)

- Fixed: `night/45-ced-replay-fix` @ `b7b2354b` (slice 45 tip; includes `rad_arch_pass_key`
  and immutable per-rows pinned CED bounds).
- Baseline: `night/43-ced-audit-fixes` @ `6b00b345` (same CED code before the slice-45 replay /
  pinned-bounds fix).

Both branches were exported with `git archive` to scratch. `diff -rq` between the two archives
showed only `arch/deepseek41/deepseek41.cpp` as a code difference (plus `MEMORY.md` and
`docs/reports/{44,45}-*.md`). Both were built with the exact `radiance-1214-hip` configure:

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201
cmake --build build -j24
```

(The builds were run inside a 32 GiB `systemd-run --user --scope` so the compile tree's page
cache did not thrash against the terminal scope's 4 GiB limit; the configure/flags are
identical to the gate.) The baseline build was the same configured tree with only
`arch/deepseek41/deepseek41.cpp` replaced by the 43 version and rebuilt (only the plugin and
`deepseek41_test` relinked).

Runtime bundles kept at `scratch/s46/runtime-fixed/` and `scratch/s46/runtime-base/`:

| artifact | fixed (`45`) sha256 | baseline (`43`) sha256 |
|---|---|---|
| `radiance` executable (same source; path differs in gate tree) | `68c4654504067ba776858defb59b4616448988d3c7db5c671159f3b845c4d36f` (24,752,024 B) | `68c4654504067ba776858defb59b4616448988d3c7db5c671159f3b845c4d36f` (24,752,024 B) |
| `radiance_home/architectures/deepseek41.so` | `6d16b883258d1628969ceea609552526ac32e5a0e6e046a054e194eb05c19be5` (666,496 B) | `bed8a3456a12fae8ca11365ad0a05bd4dc306839309dc0640981d3c14825b6d9` (662,104 B) |

`nm -D` confirms `rad_arch_pass_key` is exported by the fixed `deepseek41.so` and absent from
the baseline `deepseek41.so`; the main executable is byte-identical between the two arms.

### Arm config and container

Single container:
`/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`.
`arm.yaml` copied from the daily-host config with only the spare/measurement changes: server
`127.0.0.1:8011`, `max-num-batched-tokens: 6144`, `num-speculative-tokens: 0`,
`spec-ngram: 0`, `no-prefix-cache: true`, `checkpoint-interval: 0`; `host-pool-mib: 72000`
matches the current daily; `draft-hybrid`/`draft-expert-placement` removed because with
`num-speculative-tokens: 0` startup rejects `--draft-expert-placement host` (`this model declares
no draft head with routed experts`). Each arm got its own fresh HOME
(`scratch/s46/home-fixon`, `home-fixoff`, `home-baseon`).

```yaml
server:
  host: 127.0.0.1
  port: 8011
models:
  DeepSeek-V4.1-Flash:
    model: /home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad
    tp: 4
    tp-wire: exact
    max-model-len: 409600
    max-num-seqs: 4
    prefill-staging: off
    max-num-batched-tokens: 6144
    busy-prefill-chunk: 1024
    kv-cache-dtype: fp8
    placement: expert_tiered
    host-pool-mib: 72000
    weights-disk-tier: true
    ngram-placement: disk
    prefix-resume: nearest
    no-prefix-cache: true
    chat-template-kwargs: {"enable_thinking": false}
    num-speculative-tokens: 0
    spec-ngram: 0
    prefill-room-gate: off
    checkpoint-interval: 0
    expert-profile: /home/don/llms/research/radiance/ds41-daily/xstats/expert-stats.json
    expert-pin-top: 0.20
```

### Prompts and salt

Five s44 prompts A/B/C/D/E (`scratch/s44/prompts.json`; nominal body token counts 6144, 5397,
4053, 11987, 11597). Each prompt×rep got a unique fixed-format prefix salt
`[s46-<NAME>-r<REP>-<6hex>] ` (nonce = first 6 hex of `sha256("s46-<NAME>-r<REP>-20261216")`),
stored in `scratch/s46/prompts_salted.json` and identical across all three arms. Measured
`prompt_tokens` per salted prompt are listed in the parity table below (salt adds 9–11 tokens
and tokenization can differ by ±1 across salts). Each arm ran the same 15 requests in the same
order (`rep 0 A..E`, `rep 1 A..E`, `rep 2 A..E`), sequentially with a 0.5 s idle gap, greedy
(`temperature: 0`), `max_tokens: 3`, `logprobs: true`, `top_logprobs: 5`, `stream: false`;
`ab46.py` records wall time from request send to full response and `prompt_tps =
prompt_tokens / wall`.

### Window and exact commands

`window-down.sh` stopped `serve-watchdog.timer` and the daily before the builds (to free host
memory/disk for compilation); all arms ran alone on `:8011`; `restore-daily.sh` restored the
daily and restarted the watchdog after the last arm. No `CURRENT`, freeze, or config edit.

```bash
S=/home/don/.hermes/profiles/harbor-abl/cache/scratch/s46
bash $S/window-down.sh

# arm 1: fixed CED-on
BIN=$S/runtime-fixed/radiance RH=$S/runtime-fixed/radiance_home CED=1 \
  bash $S/boot-arm.sh fixon $S/arm.yaml 1
python3 $S/ab46.py fixon $S/fixon.json > $S/fixon.out
bash $S/stop-arm.sh fixon

# arm 2: fixed CED-off
BIN=$S/runtime-fixed/radiance RH=$S/runtime-fixed/radiance_home CED=0 \
  bash $S/boot-arm.sh fixoff $S/arm.yaml 0
python3 $S/ab46.py fixoff $S/fixoff.json > $S/fixoff.out
bash $S/stop-arm.sh fixoff

# arm 3: baseline CED-on
BIN=$S/runtime-base/radiance RH=$S/runtime-base/radiance_home CED=1 \
  bash $S/boot-arm.sh baseon $S/arm.yaml 1
python3 $S/ab46.py baseon $S/baseon.json > $S/baseon.out
bash $S/stop-arm.sh baseon

bash $S/restore-daily.sh
```

Each boot reported `radiance: deepseek41: ced=1 cut=20 n_layer=40 kv_max=20` (or `ced=0` for
arm 2), loaded in 17–18 s, and started resident on `:8011`. Each arm log has exactly 15
`done from` lines, all with `(cache 0)`, and every response `usage.prompt_tokens_details`
reported `cached_tokens: 0`. No arm log contains an error/step-failure line
(`grep -a -c -E "^E |step failed|segfault|assert"` = 0 for all three), `/health` was
`{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}` before and after every arm, and
every arm stopped cleanly in 2 s with VRAM back to 236 MiB.

## Results

### Per-prompt prefill tok/s (prompt_tokens / wall), 3 cold reps each

| prompt | nominal / salted tokens (r0,r1,r2) | fixed CED-on median (min–max, spread) | fixed CED-off median (min–max, spread) | baseline CED-on median (min–max, spread) | fixed-on / fixed-off | baseline-on / fixed-on |
|---|---|---:|---:|---:|---:|---:|
| A | 6144 / 6153,6153,6153 | **4695.28** (3936.97–4736.61, 799.64) | 3482.78 (3119.97–3508.15, 388.18) | **4679.01** (3977.32–4709.46, 732.14) | **1.348×** | 0.997× |
| B | 5397 / 5408,5407,5408 | **4602.41** (4246.67–4652.66, 405.99) | 3504.81 (3259.42–3550.17, 290.75) | **4579.99** (4228.67–4643.75, 415.08) | **1.313×** | 0.995× |
| C | 4053 / 4063,4063,4064 | 3335.41 (3182.29–3373.56, 191.27) | 3327.00 (3169.81–3363.09, 193.28) | 3329.10 (3188.62–3366.20, 177.58) | 1.003× | 0.998× |
| D | 11987 / 11998,11998,11997 | **4772.52** (4413.04–4790.97, 377.93) | 3508.40 (3320.36–3526.10, 205.74) | **4750.79** (4392.73–4771.49, 378.76) | **1.360×** | 0.995× |
| E | 11597 / 11608,11606,11608 | **4757.58** (4335.28–4757.76, 422.48) | 3533.34 (3274.59–3543.98, 269.39) | **4738.95** (4330.42–4745.13, 414.71) | **1.346×** | 0.996× |

### Combined (15 runs per arm)

| arm | median tok/s (min–max, spread) | weighted tok/s (Σprompt_tokens / Σwall) | median wall |
|---|---:|---:|---:|
| fixed CED-on | **4602.41** (3182.29–4790.97, 1608.68) | **4395.18** | 1.3105 s |
| fixed CED-off | 3482.78 (3119.97–3550.17, 430.20) | 3414.20 | 1.7667 s |
| baseline CED-on | 4579.99 (3188.62–4771.49, 1582.87) | 4384.48 | 1.3150 s |

- CED gain (fixed CED-on vs fixed CED-off): **1.321×** on the 15-run median, **1.287×** on
  weighted throughput; per prompt **1.313–1.360×** on A/B/D/E.
- Baseline CED-on vs fixed CED-off: **1.315×** median / **1.284×** weighted — the CED gain is
  present in both binaries.
- Old-vs-fixed delta (baseline CED-on vs fixed CED-on): **0.995×** median
  (4579.99 vs 4602.41, **-0.49%**) and **0.998×** weighted (4384.48 vs 4395.18, **-0.24%**);
  per prompt -0.2% to -0.5%. The slice-45 replay/pinned-bounds fix is speed-neutral on clean
  runs, well inside rep-to-rep spread.
- All three arms show the same first-rep cold penalty (rep 0 slower than reps 1–2 on every
  prompt, e.g. fixed-on A 3936.97 -> 4736.61/4695.28), identical in direction across arms;
  medians above remove that order effect.
- Prompt C (4,063/4,064 tokens) is neutral in every arm (1.003×): it is below the CED band's
  `R0c >= band_rows` gate (a single 4k step cannot place a non-overlapping 2×~2.5k-row tail),
  so all three arms take the full prefill path for C. The other four prompts all split.

### Output parity (content sha256 / logprob sha256)

For every prompt×rep, the content hash and canonical logprobs hash are **byte-identical across
fixed CED-on, fixed CED-off, and baseline CED-on** (0 mismatches out of 15 × 3 comparisons;
45/45 identical). Full hashes are in `fixon.json`, `fixoff.json`, `baseon.json`; prefixes:

| id | prompt_tokens | content | content sha256 (prefix) | logprob sha256 (prefix) |
|---|---:|---|---|---|
| A_r0 | 6153 | `7731` | `7f9a4b41bf305e9a…` | `2d905f7971031cec…` |
| A_r1 | 6153 | `7731` | `7f9a4b41bf305e9a…` | `c523dd4fe8ef042a…` |
| A_r2 | 6153 | `The verification code` | `8122ba5bde6b1a00…` | `637dfd859a7ba837…` |
| B_r0 | 5408 | `4829` | `1ec08285a725fe5e…` | `84b57602007b01a0…` |
| B_r1 | 5407 | `4829` | `1ec08285a725fe5e…` | `89be37726f90e79b…` |
| B_r2 | 5408 | `4829` | `1ec08285a725fe5e…` | `4bdfd38f031b8ed2…` |
| C_r0 | 4063 | `1507` | `c77639710bd89eea…` | `7a4e8041d1961655…` |
| C_r1 | 4063 | `1507` | `c77639710bd89eea…` | `153fc212bc0bc267…` |
| C_r2 | 4064 | `1507` | `c77639710bd89eea…` | `6a05859c31e6d28e…` |
| D_r0 | 11998 | `9123` | `0a7af18b0a022be7…` | `2ab144000fb8808b…` |
| D_r1 | 11998 | `9123` | `0a7af18b0a022be7…` | `f07fdde06453ff29…` |
| D_r2 | 11997 | `9123` | `0a7af18b0a022be7…` | `efe5dcbe4dc34cec…` |
| E_r0 | 11608 | `6542` | `c7ad43af1258979d…` | `45520550d879cdd6…` |
| E_r1 | 11606 | `6542` | `c7ad43af1258979d…` | `b61724d11753d26b…` |
| E_r2 | 11608 | `6542` | `c7ad43af1258979d…` | `c11bd8a53c793665…` |

Logprob hashes differ between reps only because the prompt salt differs (same full logprob
hash for the same salted prompt across all three arms); A_r2's greedy 3-token completion is
prompt-echo `The verification code` for that salt in all arms. No output hash mismatch between
arms, and fixed CED-on matches fixed CED-off exactly on all 15 salted prompts (the replay
/ pinned-bounds fix preserves output parity on clean sequential runs).

## Verdict

- **The CED prefill gain is real:** fixed CED-on beats fixed CED-off by **1.321×** on the
  combined median (**1.287×** weighted; 1.31–1.36× on every prompt above the CED band gate),
  and baseline CED-on shows the same **1.315× / 1.284×** gain. Prompt C is neutral because its
  ~4.06k tokens is below the split gate, not because CED hurt.
- **The slice-45 fix is speed-neutral on clean runs:** baseline CED-on and fixed CED-on are
  within -0.5% median / -0.2% weighted (inside run-to-run spread), with byte-identical content
  and logprob hashes across all three arms.
- **No crash and no cache hits:** 45/45 `done from ... (cache 0)` lines, 0 error lines, health ok
  before/after every arm, clean 2 s stops.

## Live state

Daily restored and verified after the window (no `CURRENT`/freeze/config edit):

```text
CURRENT -> /home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-dspark-20261215
health  -> {"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
models  -> [('DeepSeek-V4.1-Flash', 'resident', '.../ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad')]
watchdog -> active (enabled)
answer check -> 2026-12-15 20:09:50 attempt 1/1: q1 OK / q2 391 PASS
pid 689333 exe /home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-dspark-20261215/radiance
:8011 -> no listener (spare arms stopped)
```

## Gate

Command:

```text
cd /home/don/llms/research/harbor
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/46-ced-ab --json
```

Result: `verdict: pass`, `status: passed`, digest `680bb64da6ebd034`; configure exit 0, build
exit 0. Evidence:
`/home/don/llms/research/harbor/.harbor/evidence/2026-12-16T02-24-20-088Z-radiance-1214-hip-680bb64da6ebd034.json`;
`build/bin/radiance` present (24,752,016 B).

## Artifacts

- Scratch: `/home/don/.hermes/profiles/harbor-abl/cache/scratch/s46/`
  (`arm.yaml`, `prompts_salted.json`, `ab46.py`, `fixon.json/out`, `fixoff.json/out`,
  `baseon.json/out`, `boot-*.out`, `stop-*.out`, `window-down.out`, `restore.out`,
  `arm-fixon.log`, `arm-fixoff.log`, `arm-baseon.log`, `gate-*.json`)
- Binaries and homes: `scratch/s46/runtime-fixed/` and `scratch/s46/runtime-base/`
- Source archives and logs: `scratch/s46/src-fixed/`, `build-fixed.log`, `build-base.log`,
  `configure-fixed.log`, `gate-build.log`
