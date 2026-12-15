# 39 — 1214 broader accuracy check

**Branch:** `night/39-1214-broader-accuracy` (base `night/37-unsloth-dynamic-allocation`)
**Status:** complete — the three 1214 arms were measured on the agentic coding gate
and the standard quick suite in one spare window (`:8011`, identical serve flags,
one engine build). Agentic result: stock **10/10**, uncensored daily **9/10**,
UD-IQ2_XXS **10/10**. The existing KLD reference dirs are 1017-era with no
same-model higher-precision 1214 anchor, so no 1214 KLD score was produced. The
daily `ds41-1214-uncensored-20261215` was restored on `:8010`, `serve-watchdog.timer`
is active, and `CURRENT` is unchanged.

## Setup

Engine: this worktree's build (includes the slice-38 tool-result replay fix, which
multi-turn agentic episodes need):

```text
$ cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201
$ cmake --build build -j8        # first foreground pass hit the 590 s cap (1168/1187); resumed to rc=0
$ sha256sum build/bin/radiance
417de3eac9c98d31947c11d777384c6a69abf163789fa76f8f315e4019be8ca8  build/bin/radiance
$ md5sum build/bin/radiance build/radiance_home/architectures/deepseek41.so
5ed664ab5112c8a357bc6d370798d19d  build/bin/radiance
4b16d4b427b43468c54b31e01b9ff668  build/radiance_home/architectures/deepseek41.so
$ ctest --test-dir build -R 'deepseek41|chatparse|tokenizer' --output-on-failure
100% tests passed, 0 tests failed out of 10   (Total Test time (real) = 7.61 sec)
```

Arms (all served with the same binary/home; only the model path differs per YAML):

| arm | container | size (B) | sha256 |
|---|---|---:|---|
| stock | `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad` | 284,954,742,784 | `a1484898bda1c6a609ef288377922fdf9fdaf729fd904264de2537a93e2aae55` |
| uncensored daily | `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad` | 284,954,742,784 | `35b1b467734a81ac95ddd6e10c122d813f90dd6b88af2feabfaeaeed4d7480dc` |
| UD-IQ2_XXS | `/home/don/llms/models-rad/deepseek/iq2/ds41-1214-ud-iq2xxs.rad` | 312,218,279,936 | `72fb9b8449a409e9605dc1249d3b0c1d3a5069637243e889361481c3a812e59b` |

(`sha256` values are the hashes recorded when each container was built in slices
33b/35/37; every container's size, mtime and inode were re-checked before and after
the window and are unchanged.)

Serve flags: copy of the freeze `daily-host.yaml` with only `port: 8010 -> 8011`
and the model path per arm: TP4, `tp-wire: exact`, `max-model-len: 409600`,
`max-num-seqs: 4`, `max-num-batched-tokens: 6144`, `kv-cache-dtype: fp8`,
`placement: expert_tiered`, `host-pool-mib: 64000`, `weights-disk-tier: true`,
`ngram-placement: disk`, `prefix-resume: nearest`,
`chat-template-kwargs: {"enable_thinking": false}`, `num-speculative-tokens: 12`,
`spec-ngram: 12`, `prefill-room-gate: off`, `checkpoint-interval: 8192`,
`expert-profile: .../xstats/expert-stats.json`, `expert-pin-top: 0.20`,
`prefill-staging: off`. All three logged `template loaded (17134 bytes) ... [1214 contract]`
and `DeepSeek-V4.1-Flash: loaded on card(s) 0,1,2,3, holding 30.66 GiB a card`
(load 19.8 s stock, 17.4 s uncensored, 51.7 s UD; UD also logged
`weights-from-disk: 5.74 GiB of weights a rank are read from the container on disk`).

## Window state

Pre-window: `CURRENT -> ds41-1214-uncensored-20261215`, `:8010` health ok
(`resident`, uncensored container), `serve-watchdog.timer` active/enabled, daily
listen PID 239679. Stopped the timer, then stopped the daily with SIGTERM
(`down_after=2s`, no radiance process, `:8010` closed, `kfd_open=0`). Each arm was
booted on `:8011` as a transient user unit (`systemd-run --user`, same environment
as the slice-34/36/37 spare pattern: `ROCR_VISIBLE_DEVICES=0,1,3,2`,
`HSA_USERPTR_FOR_PAGED_MEM=0`, `RADIANCE_HOME=<worktree>/build/radiance_home`,
`RADIANCE_R4D_MOE_LIVE=1`, `RAD_SINK_LDS_TR=1`), verified via `/v1/models` root and
`ss` (one listener), and stopped after its runs (`stopped_after=1s`, no radiance,
`8011=0`, `kfd_open=0`).

## Agentic coding gate

Command per arm (full 10-task set, default max turns 12, thinking off via the
request's `chat_template_kwargs`, temperature 0, run with the benchmark venv
because `run_tests` invokes `sys.executable -m pytest`):

```text
$ env -u PYTHONPATH ~/llms/research/llm_benchmarks/.venv/bin/python \
    ~/llms/research/llm_benchmarks/scripts/aagent.py \
    --endpoint http://127.0.0.1:8011/v1 --model DeepSeek-V4.1-Flash \
    --max-turns 12 --out $S/agentic-<arm>-{a,b}.json \
    --only <six basic ids>   # then <four big/hidden ids>
```

(The first stock attempt used the Hermes python, whose `run_tests` failed with
`No module named pytest` and scored 0/6 on the six-task chunk (12 turns each);
that harness-failure run is kept as `agentic-stock-a-nopytest.json` and is not a
model result. All reported runs use `~/llms/research/llm_benchmarks/.venv/bin/python`.)

| arm | agentic solved | turns | wall (s) | prompt tokens | gen tokens |
|---|---:|---:|---:|---:|---:|
| stock | **10/10** | 72 | 140.5 | 115,867 | 8,923 |
| uncensored daily | **9/10** | 68 | 128.1 | 102,143 | 7,840 |
| UD-IQ2_XXS | **10/10** | 71 | 228.3 | 113,051 | 8,461 |

Per task (PASS/FAIL, turns, wall seconds):

| task | stock | uncensored | UD-IQ2_XXS |
|---|---|---|---|
| calc-unary | PASS 6t/13.8s | PASS 5t/13.8s | PASS 5t/36.3s |
| store-lookup | PASS 6t/11.0s | PASS 6t/10.4s | PASS 6t/19.0s |
| dedupe-unhashable | PASS 6t/9.5s | PASS 6t/11.2s | PASS 6t/15.7s |
| rolling-max-fast | PASS 7t/15.4s | PASS 5t/11.0s | PASS 11t/36.7s |
| ledger-sign | PASS 5t/6.9s | PASS 6t/11.6s | PASS 6t/19.2s |
| calc-regression | PASS 9t/22.3s | PASS 6t/12.9s | PASS 5t/19.6s |
| bigrepo-window | PASS 6t/10.6s | PASS 8t/12.1s | PASS 7t/17.3s |
| prices-rounding | PASS 6t/11.7s | PASS 6t/9.8s | PASS 6t/14.6s |
| dedupe-generalize | PASS 9t/23.1s | PASS 12t/20.1s | PASS 7t/27.1s |
| rolling-contract | PASS 12t/16.2s | FAIL 8t/15.2s | PASS 12t/22.8s |

The only agentic failure was uncensored on `rolling-contract`: its hidden test
`test_accepts_iterator` failed with `assert [5, 5, 6] == [5, 6]` — a real logic
failure in the model's fix (iterator consumption), not a harness failure
(`truncated=False`, `stopped_early=False`). Stock and UD both pass all ten.

## Standard quick suite

Command per arm (same endpoint, quick profile, no NIAH):

```text
$ cd ~/llms/scripts/bench/standard
$ ./run.sh --base-url http://127.0.0.1:8011 --label 39-<arm> \
    --profile quick --suites quality,coding,tools,speed --out-dir $S/suite
```

| arm | quality | coding | tools | speed mean_open_tg / best_code_tg (tok/s) | prefill 8k / 32k char (tok/s) |
|---|---:|---:|---:|---:|---:|
| stock | 5/7 | 4/4 | 3/3 | 61.71 / 63.85 | 3439 / 2198 |
| uncensored daily | 6/7 | 3/4 | 3/3 | 61.70 / 60.38 | 3417 / 2183 |
| UD-IQ2_XXS | 5/7 | 3/4 | 3/3 | 40.52 / 35.94 | 2277 / 1038 |

Failure detail:

- `json_schema` failed on all three arms; `bat_ball` failed on stock and UD.
  Server logs show `finish=length` at the suite's own caps (`json_schema` 128
  tokens on all three arms; `bat_ball` 32 tokens on stock and UD), and the captured
  content is reasoning-style prose truncated before any JSON/answer — a suite cap
  vs this model's verbosity artifact, not a pass/fail separation between quants.
  (Uncensored's `bat_ball` happened to finish in time and passed.)
- `coding` failures are real model output defects: uncensored `fizzbuzz_list`
  emitted reasoning prose inside the Python code (syntax error at line 12); UD
  `two_sum_indices` raised an assertion traceback on `two_sum([2,7,11,15], 9)`
  (empty code preview). Stock passed all four.
- Suite size is 7 quality / 4 coding / 3 tools cases, so one test is 14 / 25 / 33
  percentage points — these suites cannot rank quants at 98–99% resolution either.
- Speed is not directly comparable to the device-resident daily: at these identical
  flags UD had `weights-from-disk: 5.74 GiB a rank` (it is 290.78 GiB vs 265.38 GiB
  / 312.2 GB vs 285.0 GB and booted in 51.7 s vs 17.4–19.8 s), which explains its
  lower tok/s and longer agentic wall time (228.3 s vs 140.5 s). Accuracy numbers
  are unaffected; the speed figures are reported for this serve configuration only.

HE/GSM from slices 34/36/37 (stock 155/164 & 196/200, uncensored 156/164 &
196/200, UD 161/164 & 194/200) are recorded here only as context; they saturate at
this model class and were not used to rank the arms.

## KLD reference provenance check

`~/llms/research/llm_benchmarks/results/kld/` contains exactly two DeepSeek
reference dirs (plus `ref-qwen-top64`):

| dir | recorded model | created (UTC) | corpus | format / rows |
|---|---|---|---:|---|
| `ref-ds-iq2xxs` | `/home/don/llms/models/rad/deepseek/iq2/ds41-iq2xxs.rad` | 2026-11-13T17:05:12Z | `corpus.jsonl`, fnv1a64 `cf6e048179d3b303` | `radiance-kld-top-1`, top 64, 129,280 vocab, 333,258 rows |
| `ref-ds-iq2xxs-daily-vision` | `/home/don/llms/models/rad/deepseek/iq2/ds41-iq2xxs-abl075-vision.rad` | 2026-11-21T19:18:45Z | same corpus/hash | same |

Both are **1017-era** anchors: they were recorded on 2026-11-13 and 2026-11-21,
weeks before the 1214 source arrived (safetensors at
`/home/don/llms/models/hf-src/DeepSeek-V4.1-Flash-1214`, 2026-12-14) and before the
1214 `.rad` containers were built (2026-12-14/15). No `ref-ds-1214*` or other
same-model higher-precision 1214 reference dir exists in `results/kld/` (or
elsewhere under `~/llms`; the 1214 safetensors source is not a recorded Radiance
ref dir). Neither recorded model path currently exists on disk (the 1017-era
vision container that does exist is
`.../iq2/ds41-iq2xxs-iq3xxs36-39-abl075-vision.rad`, mtime 2026-11-21).

Therefore **no 1214 was scored against these refs** — comparing 1214 weights against
a 1017 anchor measures model-refresh drift, not quant error. A 1214 KLD number
requires recording a new same-model higher-precision 1214 anchor (e.g. a
higher-precision/fp8 1214 `.rad` served through Radiance, recorded with the same
corpus/hash and `top=64` into a new ref dir) and then scoring each arm against that
anchor on the same engine. No retention percentage is fabricated here.

## Verdict on the 98–99% retention claim

**Not supported as a measurement.** On the non-saturating agentic coding gate the
three arms are statistically indistinguishable at this resolution: stock 10/10,
uncensored daily 9/10 (one real hidden-test logic failure), UD-IQ2_XXS 10/10.
That is consistent with **parity** for UD (no measured loss vs stock), but the
gate has 10 tasks, so one task is 10 percentage points: it can resolve 100% vs
90%, not 98% vs 100%. The standard quick suite is smaller (7 quality / 4 coding /
3 tools) and its quality failures are dominated by token-cap truncation; HE/GSM
saturate (±1–2 tasks). The KLD refs are 1017-era and there is no higher-precision
1214 anchor, so distribution retention against 1214 cannot be computed at all.

Plain answer: **the 98–99% claim cannot be made from these runs.** The honest
statement is: *UD-IQ2_XXS matches stock and uncensored on the 10-task agentic gate
within one task (10/10 vs 9/10 vs 10/10), with no measured accuracy regression;
a 98–99% retention figure requires a larger task set (~100+ comparable coding
tasks) or a new higher-precision 1214 KLD anchor.* In this slice's spare config UD
also paid a serving-cost penalty (`weights-from-disk` 5.74 GiB/rank: 40.5 vs 61.7
mean open decode tok/s, 228.3 s vs 140.5 s agentic wall), which is a config/placement
effect, separate from accuracy.

## Close-out

Stopped the UD arm (`stopped_after=1s`), restored the daily:

```text
$ timeout 280 bash /home/don/llms/research/radiance/restore-radiance
READY 08:43:10 radiance-daily-ds41-tp4 :8010 in 25s | models: DeepSeek-V4.1-Flash
answer check attempt 1/1: {"q1":{"content":"OK","ok":true},"q2":{"content":"391","ok":true},"pass":true}
RESTORE_RC=0
$ systemctl --user start serve-watchdog.timer
timer=active enabled=enabled
$ readlink -f /home/don/llms/research/radiance/ds41-daily/CURRENT
/home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-20261215
$ curl -sf http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
$ curl -s http://127.0.0.1:8010/v1/models   # root = ...-atomic-uncensored.rad, resident
$ /home/don/llms/scripts/vllm/serve-watchdog status | head -1
daily=radiance fallback=radiance fails=0 deep=0/0 last=21:23:53 :8010=UP serving= reset=clean
```

Post-restore answers on `:8010`: `39-SLICE-DONE` (stop) and `17 * 23 = 391` (stop);
watchdog timer ticked at 08:43:11 and is scheduled for 08:45:11 (`systemctl --user
list-timers serve-watchdog.timer`). `gpu-reset-state check` rc=1 (clean), `dmesg`
MES count stayed 2. `CURRENT` and the three container stat/size/mtime/inode are
unchanged.

## Artifacts

Scratch `~/.hermes/profiles/harbor-abl/cache/scratch/s39/`: `arm-stock.yaml`,
`arm-uncensored.yaml`, `arm-ud.yaml`, `boot-arm.sh`, `stop-arm.sh`,
`arm-{stock,uncensored,ud}.log`, `models-{stock,uncensored,ud}.json`,
`agentic-{stock,uncensored,ud}-{a,b}.json` (+ `.out`), `agentic-stock-a-nopytest.json`,
`suite/20261215-083208_39-stock-1214.{json,md}`,
`suite/20261215-083556_39-uncensored-1214.{json,md}`,
`suite/20261215-084225_39-ud-iq2xxs.{json,md}`, `suite-{stock,uncensored,ud}.out`,
`window-state.txt`, `post-state.txt`, `rads-stat-{before,after}.txt`, `restore.out`,
`build.log`, `build2.log`, `build-config.log`, `kickoff.txt`.
