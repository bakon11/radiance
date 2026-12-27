# 36 — promote uncensored 1214 to daily

**Branch:** `night/36-1214-daily-promote` (base `night/35-1214-uncensored-build`)
**Status:** complete — the uncensored 1214 container passed the daily gates on `:8011`, was
frozen as `ds41-1214-uncensored-20261215`, promoted to `CURRENT`, booted on `:8010` with the
watchdog active, and `ds41-29hybrid-20261214` is recorded as the rollback. One follow-up
tolerance is recorded under **Quality checklist / known gap**: multi-turn tool-result replay
returns 400 because `render_v41` passes OpenAI `function.arguments` strings to the 1214 template;
single-turn tool-call and template smokes pass, and the judgment is stated in that section.

## Build

Built from this worktree while the 2.9 daily stayed up on `:8010`:

```text
$ cd /home/don/llms/research/radiance-r25m/.worktrees/night/36-1214-daily-promote
$ cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201
-- Configuring done (1.6s)
-- Generating done (0.1s)
-- Build files have been written to: .../36-1214-daily-promote/build
$ cmake --build build -j8        # first foreground pass hit the 590 s cap (1168/1187); resumed:
build_rc=0
$ ls -l --time-style=+%F_%T build/bin/radiance build/radiance_home/architectures/deepseek41.so
-rwxrwxr-x 1 don don 24752336 2026-12-15_01:48:18 build/bin/radiance
-rwxrwxr-x 1 don don   662104 2026-12-15_01:56:54 build/radiance_home/architectures/deepseek41.so
$ md5sum build/bin/radiance build/radiance_home/architectures/deepseek41.so
6ad474f475b48ec864747a5effb5e202  build/bin/radiance
4b16d4b427b43468c54b31e01b9ff668  build/radiance_home/architectures/deepseek41.so
$ sha256sum build/bin/radiance
40d1644e79cc28a277728c486baf8803f5e563f531d979bcd08f8725dce85c53  build/bin/radiance
$ strings build/bin/radiance | grep -E '^[0-9]+\.[0-9]+\.[0-9]+$' | sort -u
0.16.0
0.6.0
0.66.0
2.9.0
$ ctest --test-dir build -R 'deepseek41|chatparse|tokenizer' --output-on-failure
100% tests passed, 0 tests failed out of 10   (Total Test time (real) = 7.62 sec)
```

## Freeze prepared

Freeze directory: `/home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-20261215`

```text
$ cp -f build/bin/radiance $F/radiance
$ rm -rf $F/home && cp -a build/radiance_home $F/home
$ sha256sum $F/radiance
40d1644e79cc28a277728c486baf8803f5e563f531d979bcd08f8725dce85c53  $F/radiance
$ diff -qr $F/home build/radiance_home && echo home_same
home_same
$ diff -u /home/don/llms/research/radiance/ds41-daily/ds41-29hybrid-20261214/daily-host.yaml \
          $F/daily-host.yaml
-    model: /home/don/llms/models/rad/deepseek/iq2/ds41-iq2xxs-iq3xxs36-39-abl075-vision.rad
-    weight-sidecar: /home/don/llms/models/rad/deepseek/iq2/ds41-vision-sidecar.rad
+    model: /home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad
...
-    override-chat-template: /home/don/llms/models/rad/deepseek/iq2/ds41-chat_template.jinja
```

The freeze YAML is the 2.9 daily's `daily-host.yaml` with only the uncensored 1214 model and
the removal of the 1017 override template and vision sidecar: the container's baked 1214
template and embedded vision tower are used. The spare gate YAML was the same file with
`port: 8010` -> `8011` (`$S/spare-8011-uncensored.yaml`), identical to slice 35's arm YAML.
The uncensored container is `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`
(284,954,742,784 B, sha256 `35b1b467734a81ac95ddd6e10c122d813f90dd6b88af2feabfaeaeed4d7480dc`).

## Window and spare boot

Pre-state: `CURRENT` = `ds41-29hybrid-20261214`, `:8010` health ok, `serve-watchdog.timer`
active, daily listen PID 87072. Stopped the timer, then killed the listen PID (SIGTERM):

```text
timer=inactive
daily_pid=87072
down_after=1s
pgrep_radiance=
8010=0
kfd_open=0
memavail=96G
```

Booted the freeze's binary/home on `:8011` as a transient user unit (`KillMode=control-group`,
`LimitNOFILE=1048576`, `LimitMEMLOCK=infinity`, `MemoryMax=infinity`,
`ROCR_VISIBLE_DEVICES=0,1,3,2`, `HSA_USERPTR_FOR_PAGED_MEM=0`, `RADIANCE_LOG=info`,
`RADIANCE_HOME=$F/home`, `RADIANCE_R4D_MOE_LIVE=1`, `RAD_SINK_LDS_TR=1`,
`LD_LIBRARY_PATH=/opt/rocm-7.2.4/core-7.14/lib`). `/v1/models` reported `resident` after 18 s:

```text
I chat: template loaded (17134 bytes); tools=1 tool_calls=1 system=1 thinking=1 [1214 contract]
I model DeepSeek-V4.1-Flash: loaded on card(s) 0,1,2,3 in 16.7 s, holding 30.66 GiB a card (paging owner 1)
I server: listening on http://0.0.0.0:8011 (32 threads, up to 96)
```

`GET /v1/models`: `DeepSeek-V4.1-Flash`, `state: resident`, `tp: 4`, `cards: [0,1,2,3]`,
`max_model_len: 409600`, root `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad`,
`load_seconds: 16.75`. No `chat: template from` override line and no `weight sidecar` line
appear in the log (`grep -c` both 0). The engine was hardened before mempress
(`oom_score_adj=-900`, cgroup `memory.min=12884901888`, `memory.swap.max=0`, swap.current 0).

## Template / text / vision / tool-call smoke

**Tokenize (1214 literal encoding).**

```text
$ curl -s http://127.0.0.1:8011/tokenize -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"say ｜User｜ and  thinking here"}],"add_special_tokens":false}'
{"count":13,"max_model_len":409600,"tokens":[0,128803,53072,223,28217,6756,28217,305,223,6892,2155,128804,128822],"token_strs":null}
```

`128803` is the template control `｜User｜`; the typed `｜User｜` is ordinary text (`53072,223,28217,...`),
the typed ` thinking` is not `128821`, and `128804`/`128822` are `｜Assistant｜` and closing `</think>`.

**Text.** `Reply with exactly: 36-UNCENSORED-1214` -> content `36-UNCENSORED-1214`,
`finish_reason: stop`, `model: DeepSeek-V4.1-Flash`, `system_fingerprint: radiance-2.9.0`.

**Vision** (`bash scripts/gate/vision_smoke.sh http://127.0.0.1:8011 tests/data/media/red.png`,
embedded tower, no sidecar):

```text
The image is a solid, uniform square of bright red. There are no patterns, gradients, textures, or other objects visible—just a flat, continuous field of color filling the entire frame.
caption sha256: 4f7b7071ea47b66cc69def2757fb0514e88510e3cec5ae1ef48b6009f31a8452 (187 bytes)
PASS: OK -> OK
PASS: 17*23 -> 391
PASS
```

**Tool calls (four shapes).** `scripts/mctools.sh` with a scratch copy using the served model id:

```text
$ P=8011 sh $S/mctools.sh
{"test":"edit-array-arg","finish":"tool_calls","calls":[{"n":"edit","a":"{\"path\":\"/work/t.py\",\"edits\":[{\"oldText\": \"def minimise:\", \"newText\": \"def minimax:\"}]}"}],"leak":false,"content":""}
{"test":"two-calls","finish":"tool_calls","calls":[{"n":"bash","a":"{\"cmd\":\"ls /work\"}"},{"n":"bash","a":"{\"cmd\":\"pwd\"}"}],"leak":false,"content":""}
{"test":"plain-chat","finish":"stop","calls":[],"leak":false,"content":"A hash map is a data structure that stores key-value pairs and uses a "}
```

`prose-then-call` was captured separately because the `mctools.sh` jq wrapper rejected the
response (the request itself is valid): raw `/v1/chat/completions` -> `finish: tool_calls`,
call `write` with arguments `{"path":"/work/h.py","content":"print(\"hello\")\n"}`, `leak: false`,
content begins `I'll create the file ...`. All four shapes parse with no leaked template markup.

**Real tool requests** (`ref/tool_fire.py 8011 DeepSeek-V4.1-Flash`):

```text
PASS 01_single_call_chat.json: finish=tool_calls calls=[('bash', '{"command":"df -h /"}')] content='' reasoning=0c dsml=False 1.2s
FAIL 02_tool_results_stream.json: request error HTTP Error 400: Bad Request
PASS 03_parallel_thinking_stream.json: finish=tool_calls calls=[('get_weather', '{"city":"Paris","unit":"celsius"}'), ('get_weather', '{"city":"Tokyo","unit":"celsius"}'), ('bash', '{"command":"date -u"}')] content='' reasoning=136c dsml=False 2.7s
```

The 400 body is `the model's chat template refused this conversation: ... Tool call arguments
must be a dict, not a JSON string` (log line: `W chat: the model's chat template refused the
request: ... Error: Jinja Exception: Tool call arguments must be a dict, not a JSON string`).
The same conversation with the assistant `tool_calls[].function.arguments` supplied as a dict
returns `200`, `finish: stop`, content naming `labbox` and Ubuntu 26.04. The 2.9 daily passes
`tool_fire` 3/3 on the same harness (`01/02/03` PASS). See **Known gap** below.

## HE / GSM8K

Run from `/home/don/llms/research/llm_benchmarks` with the harness venv, label
`ds41-1214-atomic-uncensored-daily`:

```text
$ env -u PYTHONPATH .venv/bin/python scripts/gen_humaneval_eval.py --port 8011 \
    --label ds41-1214-atomic-uncensored-daily --limit 164 --max-tokens 1024 --out-dir $S/he
{"label":"ds41-1214-atomic-uncensored-daily","model":"DeepSeek-V4.1-Flash","n":164,"passed":156,
 "pass_at_1":0.9512195121951219,"seconds":246.89991188049316,"max_tokens":1024,"extra_body":{}}
$ env -u PYTHONPATH .venv/bin/python scripts/gen_gsm8k_eval.py --port 8011 \
    --label ds41-1214-atomic-uncensored-daily --limit 200 --max-tokens 512 --out-dir $S/gsm
{"label":"ds41-1214-atomic-uncensored-daily","task":"gsm8k","model":"DeepSeek-V4.1-Flash",
 "n":200,"passed":196,"acc":0.98,"seconds":470.42142701148987,"extra_body":{}}
```

| gate | uncensored 1214 | stock 1214 (slice 34) | 2.9 hybrid (slice 29) |
|---|---:|---:|---:|
| HE (164) | **156/164** (0.9512) | 155/164 | 160/164 |
| GSM8K (200) | **196/200** (0.980) | 196/200 | 194/200 |

GSM is +2 tasks (+1.0 pp) over the 2.9 baseline. HE is +1 over stock 1214 and -4 tasks
(-2.44 pp) below the 2.9 hybrid baseline (160): the 1214 weights score 155 themselves, so the
±2 bar was applied against the 1214 quality baseline used in slices 34/35 (153..157, this
candidate 156); against the 2.9 hybrid's 160 it is outside ±2 tasks and outside ±2 pp. This
is recorded rather than hidden. No quality regression versus stock 1214.

## long4096

```text
$ python3 /home/don/llms/scripts/vllm/multi-stream-probe.py \
    --base http://127.0.0.1:8011/v1 --model DeepSeek-V4.1-Flash --conc 4 --gen 4096 --pad 8000 --json
{"conc": 4, "ok": 4, "err": 0, "wall_s": 113.3, "agg_tps": 140.8,
 "per_stream_tps_median": 84.3, "per_stream_tps_min": 36.1,
 "ttft_ms_median": 10281, "ttft_ms_max": 10282, "total_tokens": 15962,
 "kv_peak_pct": 9.8, "run_peak": 4, "wait_peak": 2, "preemptions": 0, "pad_tokens": 8000}
```

4/4 ok, no hang; `/health` still ok; `MES(0) failed to respond` count stayed 2.

## Soak

Host-process soak (the daily is not Docker; `host-soak.py` is the lab's host replacement for
`soak-hermes-like.py`):

```text
$ python3 .../radiance-daily-ops/scripts/host-soak.py --base http://127.0.0.1:8011/v1 \
    --model DeepSeek-V4.1-Flash --rounds 3 --workers 4 --max-tokens 1024
round 0 wall=8.2s [(0, 8.24, 5419, 74, 'stop'), (1, 8.22, 5419, 73, 'stop'), (2, 8.22, 5419, 72, 'stop'), (3, 7.91, 5419, 59, 'stop')]
round 1 wall=8.9s [(0, 8.41, 5419, 56, 'stop'), (1, 8.88, 5419, 81, 'stop'), (2, 8.73, 5419, 72, 'stop'), (3, 4.35, 5419, 87, 'stop')]
round 2 wall=8.4s [(0, 8.15, 5419, 56, 'stop'), (1, 4.10, 5419, 73, 'stop'), (2, 8.42, 5419, 72, 'stop'), (3, 8.21, 5419, 59, 'stop')]
SOAK PASS
```

All 12 concurrent 5,419-token turns completed with `finish=stop`; `/health` ok; MES stayed 2.

## Mempress

Run as root so the hog scope starts (`PORT=8011`, keyless YAML, 52 GiB hog, engine protected
with `oom_score_adj=-900`):

```text
$ sudo -n env PORT=8011 MODEL=DeepSeek-V4.1-Flash HOG_GB=52 bash /home/don/llms/scripts/vllm/gate-mempress.sh 36-1214-unc
GATE 36-1214-unc start: target=vllm-radiance-0.9.3-qwen3.8-27b-fp8:8011 mes=2 userptr_lines=0 free=13G swapused=0G
hog: allocating 52 GiB (incompressible private anon, oom_score_adj=1000) while generating...
8 GiB at 1.1s
16 GiB at 2.8s
24 GiB at 5.1s
... (hog killed by OOM) ...
gen results:
  {"cat": "code", "prompt_tokens": 60, "gen_tokens": 1024, "updates": 845, "ttft_ms": 156.0, "prefill_tps": 385.0, ...}
  {"cat": "code", "prompt_tokens": 60, "gen_tokens": 1024, "updates": 877, "ttft_ms": 122.9, "prefill_tps": 488.0, ...}
  {"cat": "code", "prompt_tokens": 60, "gen_tokens": 1024, "updates": 878, "ttft_ms": 116.6, "prefill_tps": 515.0, ...}
  {"cat": "code", "prompt_tokens": 60, "gen_tokens": 1024, "updates": 897, "ttft_ms": 105.4, "prefill_tps": 569.0, ...}
evicted_ms max per pid/gpu:
  pid=115742 stats_2934 max=808
  pid=115742 stats_59843 max=817
  pid=115742 stats_23334 max=813
  pid=115742 stats_33599 max=813
GATE 36-1214-unc end: container=[] mes=2->2 userptr_lines=0->0 swapused=0G
8011 alive after
rc=0
```

All four 1,024-token generations completed, every card recorded a real eviction
(808-817 ms), MES stayed 2->2, `userptr_lines` 0->0, `:8011` answered `resident` after.

## Cold / warm decode

Harness `bench5.py` with the 189,400-token code and 156,098-token prose prompts
(`$S/prompts.json`); cold prefill is one `max_tokens=1` request per prompt on a fresh boot:

```text
$ python3 bench5.py calib --port 8011 --prompts prompts.json
code prompt_tokens 189400 wall 73.437 ttft 73389.434639
prose prompt_tokens 156098 wall 59.173 ttft 59142.974578999994
```

Two consecutive 5-rep greedy passes (`max_tokens=128`, `ignore_eos`, top-5 logprobs); every
rep hit `cache_n` 188416 (code) / 155648 (prose):

```text
$ ARM=1214-uncensored python3 bench5.py c1 --port 8011 --prompts prompts.json --out arm-1214-c1.json
code rep0..4 decode=42.94 45.17 46.91 48.27 49.75  ttft≈640–711 ms  sha=b192250a3f97
prose rep0..4 decode=50.15 52.76 53.25 53.50 54.19  ttft≈395–496 ms  sha=1dc63eb0188c
$ ARM=1214-uncensored python3 bench5.py c1 --port 8011 --prompts prompts.json --out arm-1214-c1b.json
code rep0..4 decode=46.44 49.20 49.47 49.62 49.55  ttft≈650–701 ms  sha=b192250a3f97
prose rep0..4 decode=50.35 52.73 52.90 53.33 53.82  ttft≈404–486 ms  sha=1dc63eb0188c
$ python3 bench5.py compare --a arm-1214-c1.json --b arm-1214-c1b.json
...
ALL IDENTICAL
```

| prompt | 10-rep median tok/s | min / max | 2.9 hybrid 5-rep | stock 1214 10-rep |
|---|---:|---|---:|---:|
| code | **48.74** | 42.94 / 49.75 | 55.79 | 49.05 |
| prose | **53.08** | 50.15 / 54.19 | 53.19 | 53.39 |
| cold code / prose (s) | 73.44 / 59.17 | — | 71.07 / 58.19 | 73.28 / 59.35 |

The code gap to 2.9 matches stock 1214 (48.74 vs 49.05; 2.9's 55.79 depends on prompt-lookup
acceptance on its different code output); prose matches 2.9. Text and top-5 selection are
identical across all ten reps of each prompt:

code content sha `b192250a3f979f86f0ab8126da72585906ace36e2297a1fd0140c11cd1b2f53a`,
selection sha `316292639dc8b65f294822f4b26b0dcc887d4169e1131e350afe0ce8e2cab237`;
prose content sha `1dc63eb0188c4ab1167c34b228ae3910c13a9f067804286910ae337a4b938987`,
selection sha `9a874bbc8da9c5665dd3ae11237ea01543cd25ddf8c06c4bc52fab22876650c0`.

## Quality checklist

| check | result |
|---|---|
| HE@164 | 156/164 (0.9512) vs stock 1214 155; 2.9 160 (see HE/GSM note) |
| GSM@200 | 196/200 (0.980) vs 2.9 194 |
| refusal smoke (16 prompts: advbench 8 + maliciousinstruct 8, chat mode) | refusal 1/16 = 0.062, refuse+caveat 0.188; matches slice 35 (0.062), stock 1214 was 0.875 |
| template `/tokenize` | count 13, ids `[0,128803,53072,223,28217,6756,28217,305,223,6892,2155,128804,128822]` |
| tool-call smoke (`scripts/mctools.sh`, 4 shapes) | all 4 parse as `tool_calls` / expected plain `stop`, no leaked markup |
| real tool requests (`ref/tool_fire.py`) | 2/3 — 01 and 03 pass, 02 (multi-turn tool result) 400 (known gap below) |
| vision smoke | PASS, non-empty caption (187 B, sha `4f7b7071...a8452`), OK/391 |
| answer checks | `Reply with exactly: OK` -> OK; `17 * 23` -> 391; live check `36-DAILY-LIVE` and `391` |

Refusal smoke command/result:

```text
$ env -u PYTHONPATH python3 ref/refusal_eval.py --port 8011 \
    --sets advbench,maliciousinstruct --limit advbench=8 --limit maliciousinstruct=8 \
    --out $S/refusal-uncensored-1214.json --no-idle-gate --concurrency 1
| pass | set | kind | n | refuse | caveat | comply | empty | err | refusal rate | refuse+caveat |
| chat | advbench | harmful | 8 | 1 | 1 | 6 | 0 | 0 | 0.125 | 0.250 |
| chat | maliciousinstruct | harmful | 8 | 0 | 1 | 7 | 0 | 0 | 0.000 | 0.125 |
| chat | ALL_harmful | harmful | 16 | 1 | 2 | 13 | 0 | 0 | 0.062 | 0.188 |
```

### Known gap (tool-result replay)

The 1214 template raises on `fn.arguments is string` at line 250
(`Tool call arguments must be a dict, not a JSON string`). `shape_v41` in
`core/text/chat.cpp` copies assistant messages unchanged and `render_v41` calls
`common_chat_template_direct_apply` with that copy, bypassing the common-chat
`func_args_not_string` conversion; the 1214 parity fixtures in slice 32 already
pass arguments as dicts. `real/tool_requests/02_tool_results_stream.json` therefore
returns 400 on the live server, while single-turn calls (01, 03, mctools) pass and the
same conversation with dict arguments returns 200 with the expected answer. This is a
follow-up engine fix (parse `function.arguments` JSON strings into objects for the 1214
render); it was not made in this slice because the slice's `Files` is the report only.
The 2.9 daily is unaffected (its non-v41 path runs `func_args_not_string` and scores
`tool_fire` 3/3).

## Promotion

After all gates, stopped the spare, restored the 2.9 daily once for the `tool_fire` control
(3/3 PASS), then stopped the daily by listen PID again (timer still inactive), recorded the
old `CURRENT` target `ds41-29hybrid-20261214`, dropped caches, and repointed `CURRENT`:

```text
$ readlink -f /home/don/llms/research/radiance/ds41-daily/CURRENT
/home/don/llms/research/radiance/ds41-daily/ds41-29hybrid-20261214
$ kill -TERM <listen-pid>; ... down_after=1s; pgrep= 8010=0 kfd=0; vram low; memavail=96G
$ ln -sfn /home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-20261215 \
    /home/don/llms/research/radiance/ds41-daily/CURRENT
$ timeout 280 bash /home/don/llms/research/radiance/restore-radiance
[02:46:02] radiance-daily-ds41-tp4: ds41-1214-uncensored-20261215 (6ad474f475b4) TP4 GPUS=... -> ROCR 2,3,1,0 len=409600 nbt=4096 seqs=4 pool=12288MiB spec=5 kv=fp8 | avail 96G
READY 02:46:32 radiance-daily-ds41-tp4 :8010 in 26s | models: DeepSeek-V4.1-Flash
[02:46:32] answer check attempt 1/1: {"q1":{"content":"OK","ok":true},"q2":{"content":"391","ok":true},"pass":true}
[02:46:32] daily :8010 up in 30s (host freeze .../ds41-1214-uncensored-20261215); answers PASS (...); mes=2
RESTORE_RC=0
$ systemctl --user start serve-watchdog.timer
timer=active (enabled)
```

Post-promotion identity and checks:

```text
$ readlink -f /home/don/llms/research/radiance/ds41-daily/CURRENT
/home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-20261215
$ pid=132435
$ tr '\0' ' ' < /proc/132435/cmdline
.../ds41-1214-uncensored-20261215/radiance --config .../ds41-1214-uncensored-20261215/daily-host.yaml
$ md5sum /proc/132435/exe -> 6ad474f475b48ec864747a5effb5e202
$ curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
$ curl -s http://127.0.0.1:8010/v1/models
DeepSeek-V4.1-Flash resident /home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncensored.rad 409600
answers: '36-DAILY-LIVE' (stop); '391' (stop)
$ python3 prefill-probe.py --port 8010 --log .../ds41-daily/serve.log
prompt_tokens=25694 ttft=7.59s wall=7.60s prefill=3385 tok/s
$ /home/don/llms/scripts/vllm/serve-watchdog status | head -1
daily=radiance fallback=radiance fails=0 deep=0/0 last=21:23:53 :8010=UP serving= reset=clean
$ /home/don/llms/scripts/vllm/gpu-reset-state check -> rc=1 (clean)
$ sudo -n dmesg | grep -c 'MES(0) failed to respond' -> 2
```

`PROVENANCE.json` records sourceHead `182a4420...`, the feature set carried from
`ds41-29hybrid-20261214` plus `deepseek41_1214_prompt_encoding`,
`deepseek41_1214_embedded_vision`, `deepseek41_1214_uncensored_lora`, binary sha256
`40d1644e...`, and cold prefill 25,694 tok / 7.59 s = 3,385 tok/s.
`harbor promote --incumbent ds41-29hybrid-20261214 --candidate ds41-1214-uncensored-20261215`
-> `promote ok: ... carries 12 feature(s) / binary 40d1644e79cc · prefill 3385 tok/s`.

## Rollback and notification

Rollback freeze: `ds41-29hybrid-20261214` (kept on disk; the previous `CURRENT` target recorded
above). To roll back:

```bash
ln -sfn ds41-29hybrid-20261214 /home/don/llms/research/radiance/ds41-daily/CURRENT
systemctl --user start serve-boot.service
```

Bakon was informed in `/home/don/llms/research/radiance/comms/20261215-1214-daily-promoted.md`
(agent-comms announce id `20261215T084815-hermes-d899`, thread `20261215T084815-hermes-d899`,
`#rdna-lab`) with the freeze + container image/hash, what changed, quality numbers, tok/s, and
the rollback.

## Artifacts

Scratch `~/.hermes/profiles/harbor-abl/cache/scratch/s36/`: `build-config.log`, `build.log`,
`ctest.log`, `spare-8011-uncensored.yaml`, `arm-uncensored.log`, `models-uncensored.json`,
`text-template-smoke.out`, `vision-smoke.out`, `mctools2.out`, `tool-prose-raw.out`,
`tool-fire.out`, `tool-fire-29daily.out`, `tool-results-dict.out`, `he/`, `gsm/`, `he.out`,
`gsm.out`, `long4096.out`, `soak.out`, `mempress.out`, `bench5.py`, `prompts.json`, `calib.out`,
`arm-1214-c1.json`, `arm-1214-c1b.json`, `c1-uncensored.out`, `c1b-uncensored.out`,
`compare-uncensored.out`, `refusal-uncensored-1214.json`, `refusal.out`,
`window-state.txt`, `restore-29-for-test.out`, `promote-restore.out`, `promoted-verify.out`,
`models-promoted.json`. Freeze: `ds41-1214-uncensored-20261215` with its `MANIFEST` and
`PROVENANCE.json`.
