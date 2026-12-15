# 41 — DSpark + lookup hybrid on the 1214 daily candidate

**Branch:** `night/41-1214-dspark-hybrid` (base `night/40-1214-rolling-contract`)
**Status:** complete — the uncensored 1214 container's native DSpark 5-token block drafter +
prompt-lookup hybrid passed lossless, quality, speed and memory gates on spare `:8011`,
was promoted as freeze `ds41-1214-uncensored-dspark-20261215`, and is live on `:8010`
with the watchdog active. `CURRENT` is explicitly
`ds41-1214-uncensored-dspark-20261215` (was `ds41-1214-uncensored-toolfix-20261215`).

## Verdict

**PROMOTE.** On the frozen toolfix binary/home (`417de3ea…`, source `3e7add5b` +
`6587ef94` DSpark MXFP4 declare) and the uncensored 1214 container:

- **Lossless:** the DSpark-hybrid output is byte-identical to the spec-off arm on all
  three 1024-token greedy code prompts (`a7100729…`, `f9d95ac1…`, `e08d0723…`).
- **Quality:** HE@164 156/164 and GSM@200 198/200, equal HE and +2 GSM vs the same-day
  ngram-12 control (156/164, 196/200); tool replay 3/3, vision smoke, template and
  long4096/soak/mempress all pass. No quality regression.
- **Speed:** candidate wins overall and on code/gate throughput — BetterBench `--quick`
  decode combined 99.6 tok/s vs ngram-12 66.6 tok/s; fresh-code natural stop 120.4 vs
  63.7 tok/s; HE/GSM wall 167.2/315.2 s vs 247.0/470.3 s (~33% lower); long-prompt warm
  code 48.74 tok/s ties the incumbent 48.74 and prose improves to 55.70 vs 53.08.
  ngram-12 keeps an edge on the verbatim-repeat prompt (251.8 vs 169.9 tok/s, because
  its lookup window is 12 tokens vs DSpark's fixed 5) and on fresh prose (67.3 vs
  60.2 tok/s); the report records these rather than hiding them.
- **Memory:** 72 GiB configured host pool grows to 78,888 MiB with the drafter experts
  (pinned 79.21 GiB); 52 GiB mempress hog is OOM-killed, engine survives, MES 2→2,
  userptr 0→0, swap 0, evictions 1083–1088 ms on all four cards.

## Arm YAML

Persistent file: `ds41/this-machine/tp4-dspark-1214.yaml` (spare `:8011` arm; the
promoted daily uses the same keys with `host: 0.0.0.0`, `port: 8010` in
`ds41-daily/ds41-1214-uncensored-dspark-20261215/daily-host.yaml`). No drafter env
file is required: the 1214 container declares its MXFP4 DSpark experts itself and the
drafter dense weights are in the container.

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
    chat-template-kwargs: {"enable_thinking": false}
    num-speculative-tokens: 5
    spec-ngram: 0
    draft-hybrid: on
    draft-expert-placement: host
    prefill-room-gate: off
    checkpoint-interval: 8192
    expert-profile: /home/don/llms/research/radiance/ds41-daily/xstats/expert-stats.json
    expert-pin-top: 0.20
```

## Bindings and per-arm setup

All three arms used the same frozen binary and home
`ds41-daily/ds41-1214-uncensored-toolfix-20261215` (`radiance` sha256
`417de3eac9c98d31947c11d777384c6a69abf163789fa76f8f315e4019be8ca8`) and the same
container `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`
(284,954,742,784 B, sha256 `35b1b467734a81ac95ddd6e10c122d813f90dd6b88af2feabfaeaeed4d7480dc`).

Arm configs (copies of the daily config except the arm keys, port 8011):
- candidate: `arm-candidate.yaml` = the YAML above.
- ngram-12 control: `arm-ngram.yaml` = freeze `daily-host.yaml` with only `port: 8011`
  (`host-pool-mib: 64000`, `num-speculative-tokens: 12`, `spec-ngram: 12`).
- spec-off: `arm-off.yaml` = daily config with `port: 8011`,
  `num-speculative-tokens: 0`, `spec-ngram: 0`.

Daily was stopped by listen PID after `systemctl --user stop serve-watchdog.timer`;
each arm booted as a transient user unit with the lab `ab-arm-boot.sh` payload
(per-arm `HOME`, `ROCR_VISIBLE_DEVICES=0,1,3,2`, `RADIANCE_HOME=<freeze>/home`,
`RADIANCE_R4D_MOE_LIVE=1`, `RAD_SINK_LDS_TR=1`, prlimit memlock/nofile) and was
hardened (`oom_score_adj=-900`, cgroup `memory.min=12 GiB`, `swap.max=0`). Each stop
waited for `pidof radiance` empty, cards under 8 GiB, `MemAvailable >= 70 GiB`, then
dropped caches. Boot facts:

```text
I speculation: 'dspark' proposes 5 token(s) in ONE block pass over 5 row(s) (mask id 128799, window 129); prompt lookup fills in for any sequence it declines
I placement: --draft-expert-placement host pins 1.68 GiB of drafter experts a rank in the host pool; --host-pool-mib grows by 1722 to hold them, and the card places only the trunk's experts
I --draft-hybrid on: a sequence whose prompt lookup matches 8 or more tokens back verifies the lookup's proposal instead of the head's, and its next step is planned after the commit
I[0..3] placement: the drafter's experts, 96 units (1.68 GiB, widest 17.93 MiB), in the pinned host pool, read in place (--draft-expert-placement host)
I chat: template loaded (17134 bytes); tools=1 tool_calls=1 system=1 thinking=1 [1214 contract]
I   --host-pool-mib 78888  (configured 72000 + 4 x 1722 for the drafter experts)
I   memory ... pinned by this process 79.21 GiB
I model DeepSeek-V4.1-Flash: loaded on card(s) 0,1,2,3 in 18.0 s, holding 30.66 GiB a card
```

The ngram-12 arm logged `speculation: prompt lookup only (--spec-ngram 12) -- the
container's draft head is left out: not declared, loaded or placed`; the spec-off arm
loaded no drafter. All three reported root
`...-atomic-uncensored.rad`, `state: resident`, `max_model_len 409600`.

Exact commands per arm (`S=~/.hermes/profiles/harbor-abl/cache/scratch/s41`):

```text
python3 $S/correctness.py 8011 $S/<arm> 41-<arm>
NATURAL=1 python3 $S/speed.py 8011 $S/<arm>-nat 41-<arm>-nat   # natural-stop prompt set
python3 $S/speed.py 8011 $S/<arm> 41-<arm>                     # fixed 256/256/160-token set (ignore_eos)
env -u PYTHONPATH ~/llms/research/llm_benchmarks/.venv/bin/python \
    scripts/gen_humaneval_eval.py --port 8011 --label 41-<arm> --limit 164 \
    --max-tokens 1024 --out-dir $S/he-<arm>
env -u PYTHONPATH ~/llms/research/llm_benchmarks/.venv/bin/python \
    scripts/gen_gsm8k_eval.py --port 8011 --label 41-<arm> --limit 200 \
    --max-tokens 512 --out-dir $S/gsm-<arm>
python3 ~/llms/research/radiance/deepseek-v41/ref/tool_fire.py 8011 DeepSeek-V4.1-Flash
bash ~/llms/research/radiance-r25m/scripts/gate/vision_smoke.sh http://127.0.0.1:8011 \
    ~/llms/research/radiance-r25m/tests/data/media/red.png
python3 ~/llms/scripts/vllm/multi-stream-probe.py --base http://127.0.0.1:8011/v1 \
    --model DeepSeek-V4.1-Flash --conc 4 --gen 4096 --pad 8000 --json
python3 ~/.hermes/skills/mlops/radiance-daily-ops/scripts/host-soak.py \
    --base http://127.0.0.1:8011/v1 --model DeepSeek-V4.1-Flash --rounds 3 \
    --workers 4 --max-tokens 1024
sudo -n env PORT=8011 MODEL=DeepSeek-V4.1-Flash HOG_GB=52 \
    bash ~/llms/scripts/vllm/gate-mempress.sh 41-dspark
betterbench run --endpoint http://127.0.0.1:8011/v1 --model DeepSeek-V4.1-Flash \
    --quick --greedy --decode --no-update-check --out $S/bb-<arm>-decode.json
```

## Correctness / lossless (3 × greedy 1024-token code)

The three prompts are the `repro-hash.sh` set: a Rust LRU cache, a Python token-bucket
rate limiter, and a SQL BOM schema + recursive CTE, all `temperature: 0`,
`max_tokens: 1024`, natural stop. Saved full text per arm/prompt.

| prompt | DSpark-hybrid sha256 | spec-off sha256 | ngram-12 sha256 |
|---|---|---|---|
| 0 Rust LRU | `a71007292660f2b169d21c5a99acf4e3ac18a2c1cbb3c3231d2da0bcd5639870` (3442 chars) | same | `6e7474cbb0f3d31254353c77ef4054aca9732692f0804278784f0bc6ef76c659` (3891) |
| 1 token bucket | `f9d95ac15b2c89d318d01d261caee4aaf8956458e4b7b93d092251dc372a3dce` (4078) | same | `34fc5b6e95b8e33f6e2c8d495eb617709a73d0c71444b8fcaff809fc554359ff` (4004) |
| 2 BOM SQL | `e08d072397e72c49f3e3a63ee78886a0686859e03a6c13e27b977d6a381b9a4d` (3412) | same | `da9f2eab7634728389ced9f0de3bd1f37276e9cd582567e5cd14807b14d9c0ba` (4203) |

**DSpark-hybrid vs spec-off: byte-identical (sha256 equal, chars equal) on all three.**
ngram-12 differs from both from character 0 on each prompt, e.g. prompt 0:

```text
cand/off: ```rust\n//! A small, dependency-free LRU ...
ngram   : to a complete Rust implementation with a small test module ... (first diff char 0)
```

The first diff is a different deterministic continuation (ngram's output starts with
reasoning prose; it is not a fence-only reformat). The same sha
`6e7474cbb0f3d31254353c77ef4054aca9732692f0804278784f0bc6ef76c659` is reproduced by the
incumbent ngram-12 daily on `:8010` for the same prompt, so it is a deterministic
row-count/acceptance-path effect of the ngram arm, not an artifact of the spare.
The candidate is the spec-off-faithful side; same-day HE/GSM (below) shows no
regression from the ngram incumbent. Long prompt warm hashes (5+5 reps) are identical
across the candidate and match the slice-36 incumbent: code `b192250a3f97…` and prose
`1dc63eb0188c…`.

## Quality gate

| gate | DSpark-hybrid spare | ngram-12 control spare | daily `:8010` after promotion |
|---|---:|---:|---:|
| HE@164 | **156/164** (0.9512), 167.2 s | 156/164 (0.9512), 247.0 s | 156/164, 167.0 s |
| GSM@200 | **198/200** (0.990), 315.2 s | 196/200 (0.980), 470.3 s | 198/200, 314.5 s |

No regression vs the same-day control (HE equal, GSM +2; baseline daily was 156/164,
196/200). Additional candidate smokes on `:8011`:
- tool replay (`tool_fire.py`): **3/3 PASS** (01 single call, 02 tool results with
  `labbox`/`Ubuntu 26.04`, 03 parallel thinking).
- vision smoke: **PASS**, caption sha256
  `4f7b7071ea47b66cc69def2757fb0514e88510e3cec5ae1ef48b6009f31a8452` (187 B), OK/391.
- template `/tokenize`: count 13, ids
  `[0,128803,53072,223,28217,6756,28217,305,223,6892,2155,128804,128822]`.
- `long4096` (4 concurrent × 4096 generated, 8000 pad): **4/4 ok**, 99.5 s, 139.9 agg
  tok/s, 10.3% KV peak, 0 preemptions.
- host soak (3 rounds × 4 workers × 5419-token prompts): **SOAK PASS**, all 12
  completions `finish=stop`.

## Speed and acceptance

### Natural-stop prompts (same prompts both arms, each its own HOME)

| prompt | DSpark-hybrid median tok/s (3 reps) | ngram-12 median tok/s (3 reps) | candidate draft accepted |
|---|---:|---:|---:|
| fresh code (94 tok) | **120.4** (120.4 / 136.8 / 115.2) | 63.7 (55.3 / 63.7 / 64.7) | 73/100, 73/100, 66/115 |
| fresh prose (256 tok) | 60.2 (60.2 / 59.9 / 61.1) | 67.3 (65.4 / 220.2 / 67.3) | 133/610, 129/630, 133/620 |
| repeat prompt (160 tok) | 169.9 (159.2 / 169.9 / 171.5) | **251.8** (226.4 / 251.8 / 255.8) | 135/135, 134/135, 134/135 |

The ngram prose 220.2 tok/s sample is a prompt-echo continuation with 225/264 lookup
acceptance; the other two ngram prose samples are 65–67 tok/s. The repeat prompt is the
one place ngram's 12-token lookup window beats the 5-token DSpark block; the candidate
still reaches ~170 tok/s (2.6× spec-off) because the hybrid routes all 24 repeat steps
to lookup (`draft_hybrid_lookup_total=24`, `draft_hybrid_head_total=0` per rep).

### Acceptance per position (candidate, `/metrics` deltas; `(accepted/reached)`)

| prompt | pos 0 | pos 1 | pos 2 | pos 3 | pos 4 |
|---|---|---|---|---|---|
| fresh code r0 | 18/20 (0.90) | 15/18 (0.83) | 15/15 (1.00) | 13/15 (0.87) | 12/13 (0.92) |
| fresh code r1 | 18/20 (0.90) | 16/18 (0.89) | 16/16 (1.00) | 13/16 (0.81) | 10/13 (0.77) |
| fresh code r2 | 16/23 (0.70) | 15/16 (0.94) | 12/15 (0.80) | 12/12 (1.00) | 11/12 (0.92) |
| fresh prose r0 | 74/122 (0.61) | 39/74 (0.53) | 18/39 (0.46) | 2/18 (0.11) | 0/2 (0.00) |
| fresh prose r1 | 74/126 (0.59) | 40/74 (0.54) | 14/40 (0.35) | 1/14 (0.07) | 0/1 (0.00) |
| fresh prose r2 | 78/124 (0.63) | 38/78 (0.49) | 14/38 (0.37) | 3/14 (0.21) | 0/3 (0.00) |
| repeat r0 | 27/27 (1.00) | 27/27 (1.00) | 27/27 (1.00) | 27/27 (1.00) | 27/27 (1.00) |
| repeat r1-r2 | 27/27 (1.00) | 27/27 (1.00) | 27/27 (1.00) | 27/27 (1.00) | 26/27 (0.96) |

ngram-12's per-position metrics (positions 0–11) were recorded in
`metrics-41-ngram-nat-*`: fresh prose/repeat steps reached 12 positions at 1.0
conditional acceptance; fresh code had no lookup matches (`draft_n=None`).

The fixed-token (`ignore_eos=true`) set was also captured as `speed-41-{cand,ngram}.json`;
its ngram numbers are distorted by repeated-tail loops (e.g. code ending `` `/`/`/`… ``),
so the natural-stop table above is the speed verdict and the fixed set is kept as raw
evidence: candidate medians 92.2 / 60.1 / 169.5 tok/s; ngram medians 105.8 / 66.0 /
242.2 tok/s.

### BetterBench `--quick` decode

Full quick with concurrency+prefill exceeded the 590 s foreground timebox on the
candidate; the decode phase of `--quick --greedy` completed on both arms
(`bb-cand-decode.json`, `bb-ngram-decode.json`):

| category | DSpark-hybrid decode t/s (med) | ngram-12 decode t/s (med) |
|---|---:|---:|
| chat | **75.2** | 62.6 |
| code | **106.2** | 63.6 |
| file_edit | **148.8** | 65.5 |
| json | **133.8** | 64.2 |
| math | **110.8** | 64.0 |
| prose | 42.1 | **64.4** |
| reasoning | **79.2** | 64.4 |
| summarization | **106.9** | 87.5 |
| **combined weighted** | **99.6** | **66.6** |

Candidate wins 7/8 categories and the weighted combined decode (+49%); ngram-12 wins
prose (DSpark prose head acceptance is ~20%, positions 3–4 near zero).

### Long prompt cold / warm (daily `:8010` after promotion)

```text
prefill-probe 25k (unique nonce): prompt_tokens=25696 ttft=7.36s wall=7.37s prefill=3491 tok/s
  (spare candidate probes: 3426 tok/s / 7.50s and 3735 tok/s / 6.88s; incumbent 3385)
bench5 calib (189400/156098 tokens):
  code  prompt_tokens 189400 wall 73.283 ttft 73248.02
  prose prompt_tokens 156098 wall 59.430 ttft 59387.43
bench5 c1: two 5-rep passes, 10 reps total, all hit cache_n 188416/155648:
  code  10-rep median 48.74 tok/s (min 43.27 / max 49.56)
  prose 10-rep median 55.70 tok/s (min 54.51 / max 56.61)
  compare --a c1 --b c1b: ALL IDENTICAL
```

Cold prefill matches the incumbent (73.44/59.17 s, 3385 tok/s); long-prompt warm code
ties the incumbent median 48.74 tok/s and prose improves from 53.08 to 55.70 tok/s.
Text/selection hashes: code content `b192250a3f97…` / selection
`316292639dc8…`; prose content `1dc63eb0188c…` / selection `9a874bbc8da9…`.

## Memory safety and host RAM ledger

Candidate boot (72 GiB configured pool, 125.1 GiB host):

```text
placement: --draft-expert-placement host pins 1.68 GiB of drafter experts a rank; --host-pool-mib grows by 1722 to hold them
--host-pool-mib 78888 (final, 72000 + 4 x 1722); pinned by this process 79.21 GiB
host pool: re-split by per-rank overflow (rank 0 19873 MiB, rank 1/2 19672 MiB, rank 3 19671 MiB, +3215 MiB donor headroom)
engine pid 441074: VmLck 83056496 kB (79.2 GiB), VmRSS 84722152 kB (80.8 GiB) idle
host idle: total 128149 MiB, used 94024 MiB, available 34125 MiB
```

Mempress (`HOG_GB=52`, root scope, engine protected with `oom_score_adj=-900`,
`memory.min=12 GiB`, `swap.max=0`):

```text
GATE 41-dspark start: target=...:8011 mes=2 userptr_lines=0 free=10G swapused=0G
hog: allocating 52 GiB (incompressible private anon, oom_score_adj=1000) while generating...
8 GiB at 1.1s ... 32 GiB at 7.7s
(hog killed by OOM at 32 GiB; new dmesg line: Out of memory: Killed process 445866 (python3) ... oom_score_adj=1000)
gen results: four 1024-token code generations completed
evicted_ms max per pid/gpu:
  pid=441074 stats_59843 max=1088
  pid=441074 stats_23334 max=1084
  pid=441074 stats_2934 max=1088
  pid=441074 stats_33599 max=1083
GATE 41-dspark end: container=[] mes=2->2 userptr_lines=0->0 swapused=0G
8011 alive after
mempress_rc=0
```

Ledger sampler (78 samples at 0.5 s): engine VmRSS 80.55–103.56 GiB,
`MemAvailable` min 0.47 GiB during the hog and 33.5 GiB after release; no radiance
OOM-kill, MES stayed 2, swap 0, engine health `resident` after. (The only OOM kill was
the deliberately untouchable hog python3.) Soak and long4096 results are above; all
memory gates pass.

## Promotion

Candidate freeze created at
`/home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-dspark-20261215`:
copy of the toolfix freeze `radiance` + `home` (same binary sha256 `417de3ea…`,
home diff clean), daily-host.yaml diff vs toolfix:

```text
-host-pool-mib: 64000                 +host-pool-mib: 72000
-num-speculative-tokens: 12           +num-speculative-tokens: 5
-spec-ngram: 12                       +spec-ngram: 0
                                      +draft-hybrid: on
                                      +draft-expert-placement: host
```

`MANIFEST` appended with the evidence and rollback; `PROVENANCE.json` records the same
sourceHead/binary plus feature `deepseek41_1214_dspark_hybrid_config`, slice commit
`c061819f…`, and measured cold prefill 25,696 tok / 7.50 s = 3426 tok/s. Promotion check:

```text
$ cd ~/llms/research/harbor && bun workflow/src/cli.ts promote \
    --incumbent .../ds41-1214-uncensored-toolfix-20261215 \
    --candidate .../ds41-1214-uncensored-dspark-20261215
promote ok: ds41-1214-uncensored-dspark-20261215 carries 14 feature(s)
  binary 417de3eac9c9 · prefill 3426 tok/s
```

`CURRENT` repointed to `ds41-1214-uncensored-dspark-20261215`, daily restored on
`:8010` (`restore-radiance` rc 0, answers OK/391), `serve-watchdog.timer` active and
enabled. Post-promotion daily checks on `:8010`:

| check | result |
|---|---|
| health / models | `{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`, root uncensored 1214 |
| answers | `41-DSPARK-DAILY` (stop), `391` (stop) |
| template `/tokenize` | count 13, ids `[0,128803,53072,...,128804,128822]` |
| tool_fire | **3/3 PASS** (01, 02 labbox/Ubuntu 26.04, 03 parallel) |
| vision smoke | PASS, caption sha256 `4f7b7071...a8452` (187 B), OK/391 |
| refusal smoke (16 prompts) | refusal **1/16 = 0.062** (refuse+caveat 0.188) |
| HE@164 | **156/164**, 167.0 s |
| GSM@200 | **198/200**, 314.5 s |
| cold/warm | 25k prefill 3491 tok/s; cold 73.283/59.430 s; warm code 48.74 / prose 55.70 tok/s, 10 reps identical |
| watchdog / reset / MES | timer active/enabled, `gpu-reset-state check` rc 1 (clean), MES 2 |

Rollback:

```bash
ln -sfn ds41-1214-uncensored-toolfix-20261215 /home/don/llms/research/radiance/ds41-daily/CURRENT
systemctl --user start serve-boot.service   # stop old daily by listen PID first; restore drops caches
```

## Artifacts

Scratch `~/.hermes/profiles/harbor-abl/cache/scratch/s41/`: `arm-{candidate,ngram,off}.yaml`,
`boot-arm.sh`, `stop-arm.sh`, `window-down.sh`, `restore-daily.sh`, `correctness.py`,
`speed.py`, `mempress_ledger.py`, `arm-41{cand,cand2,ngram,ngram2,off}.log`,
`correctness-{cand,ngram,off}.out`, `speed-{cand,ngram}-nat.out`,
`speed-{cand,ngram}.out`, `cand/`, `ngram/`, `off/`, `cand-nat/`, `ngram-nat/`,
`he-{cand,ngram,daily}/`, `gsm-{cand,ngram,daily}/`, `tool-fire-*.out`,
`vision-*.out`, `long4096-cand.out`, `soak-cand.out`, `mempress-cand.out`,
`ledger-{pre,post}-mempress.txt`, `ledger-mempress-samples.txt`, `diff-hashes.txt`,
`bb-{cand,ngram}-decode.{json,out,html}`, `bb-cand.out` (full quick timed out),
`bench5.py`, `prompts.json`, `calib-daily.out`, `c1-daily.out`, `c1b-daily.out`,
`compare-daily.out`, `prefill-daily.out`, `refusal-daily.out`, `harbor-promote.out`,
`freeze-yaml-diff.out`. Freeze:
`ds41-daily/ds41-1214-uncensored-dspark-20261215` with `MANIFEST` and `PROVENANCE.json`.
