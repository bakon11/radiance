# 34 — stock 1214 spare gate

**Branch:** `night/34-1214-stock-spare` (base `night/33b-1214-convert-gpu`)
**Status:** complete — stock 1214 booted on `:8011` against this branch's build, smoke and gates
recorded, daily restored to `ds41-29hybrid-20261214`, no promotion.

## Container and build

Container: `/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad`
(284,954,742,784 B, sha256 `a1484898bda1c6a609ef288377922fdf9fdaf729fd904264de2537a93e2aae55`,
built in 33b). Built the slice-branch engine while the daily kept serving on `:8010`:

```text
$ cd /home/don/llms/research/radiance-r25m/.worktrees/night/34-1214-stock-spare
$ cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201
$ cmake --build build -j8      # first pass capped at 590 s: 1166/1187; resumed to rc=0
$ ls -l --time-style=+%F_%T build/bin/radiance build/radiance_home/architectures/deepseek41.so
-rwxrwxr-x 1 don don 24738936 2026-12-14_21:55:30 build/bin/radiance
-rwxrwxr-x 1 don don   662104 2026-12-14_22:04:10 build/radiance_home/architectures/deepseek41.so
$ md5sum build/bin/radiance build/radiance_home/architectures/deepseek41.so
aab3d1eb375cf92c8eb8fa943b07d53e  build/bin/radiance
1b6729faf262df6400f48f00e0d5d185  build/radiance_home/architectures/deepseek41.so
$ sha256sum build/bin/radiance
8fe5eb4354e0026db8e957ff5d9416a301819ac12a1a8e55f196c258eba9a3de  build/bin/radiance
$ ctest --test-dir build -R 'deepseek41|chatparse|tokenizer' --output-on-failure
100% tests passed, 0 tests failed out of 10
```

## Spare YAML

Copy of the daily `daily-host.yaml` with only `port: 8010 -> 8011`, the model swapped to the
1214 container, and the 1017 `override-chat-template` and `weight-sidecar` keys dropped so the
container's baked 1214 template and embedded vision tower are used:

```text
$ cp /home/don/llms/research/radiance/ds41-daily/ds41-29hybrid-20261214/daily-host.yaml \
     ~/.hermes/profiles/harbor-abl/cache/scratch/s34/spare-8011-1214.yaml
$ diff -u daily-host.yaml ~/.hermes/profiles/harbor-abl/cache/scratch/s34/spare-8011-1214.yaml
-  port: 8010
+  port: 8011
-    model: /home/don/llms/models/rad/deepseek/iq2/ds41-iq2xxs-iq3xxs36-39-abl075-vision.rad
-    weight-sidecar: /home/don/llms/models/rad/deepseek/iq2/ds41-vision-sidecar.rad
+    model: /home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad
-    override-chat-template: /home/don/llms/models/rad/deepseek/iq2/ds41-chat_template.jinja
```

## Window and boot

`serve-watchdog.timer` was stopped before the first GPU command; the daily stayed up until then
and was stopped with SIGTERM (2.9 drains; 29 s, no SIGKILL), leaving `/dev/kfd` closed and
~60 MiB VRAM used per card:

```text
$ systemctl --user stop serve-watchdog.timer; systemctl --user is-active serve-watchdog.timer
inactive
$ curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
$ kill -TERM $(ss -ltnp | grep ':8010' | grep -oP 'pid=\K[0-9]+' | head -1)
down after 29s
pgrep -x radiance -> none; 8010-closed; kfd_open=0
GPU[0..3] Used Memory: 59,936,768 / 59,936,768 / 59,936,768 / 68,231,168 B
```

Booted as a transient user unit from this worktree's build and home:

```text
$ S=~/.hermes/profiles/harbor-abl/cache/scratch/s34
$ systemd-run --user --no-block --unit=s34-arm1214 \
    --property=KillMode=control-group --property=LimitNOFILE=1048576 \
    --property=LimitMEMLOCK=infinity --property=MemoryMax=infinity \
    --property=StandardOutput=append:$S/arm-1214.log \
    --property=StandardError=append:$S/arm-1214.log \
    --setenv=ROCR_VISIBLE_DEVICES=0,1,3,2 --setenv=HSA_USERPTR_FOR_PAGED_MEM=0 \
    --setenv=RADIANCE_LOG=info \
    --setenv=RADIANCE_HOME=/home/don/llms/research/radiance-r25m/.worktrees/night/34-1214-stock-spare/build/radiance_home \
    --setenv=RADIANCE_R4D_MOE_LIVE=1 --setenv=RAD_SINK_LDS_TR=1 \
    --setenv=LD_LIBRARY_PATH=/opt/rocm-7.2.4/core-7.14/lib \
    /home/don/llms/research/radiance-r25m/.worktrees/night/34-1214-stock-spare/build/bin/radiance \
    --config ~/.hermes/profiles/harbor-abl/cache/scratch/s34/spare-8011-1214.yaml
Running as unit: s34-arm1214.service
elapsed=18s
```

Boot log (`S=~/.hermes/profiles/harbor-abl/cache/scratch/s34`):

```text
I placement: encoder towers (925.85 MiB a rank) vram (default)
I chat: template loaded (17134 bytes); tools=1 tool_calls=1 system=1 thinking=1 [1214 contract]
I chat: reply format plugin:deepseek41: reasoning "<think>".."</think>"; section "<｜DSML｜ calls>".."</｜DSML｜ calls>"; calls """<｜DSML｜ invoke name=\""NAME"\">\n" "<｜DSML｜ parameter name=\""ARG"\""" string=\"true\">"|" string=\"false\">"VALUE"</｜DSML｜ parameter>" "</｜DSML｜ invoke>"""; grammar on "<｜DSML｜ calls>"
I media: images through 'vision'; an image resizes to at most 1806336 pixels (16380 patches a pass), a video to 1806336 pixels over all its frames
I model DeepSeek-V4.1-Flash serves  (/v1/completions; /v1/chat/completions with tools and reasoning)
I model DeepSeek-V4.1-Flash: ready
I model DeepSeek-V4.1-Flash: loaded on card(s) 0,1,2,3 in 17.3 s, holding 30.66 GiB a card (paging owner 1)
I server: listening on http://0.0.0.0:8011 (32 threads, up to 96)
```

No `chat: template from` override line and no `weight sidecar` line appear in the boot log
(`grep -c` both 0): the baked 1214 template and embedded vision tower were used. Model identity
from `GET /v1/models`:

```text
{"id":"DeepSeek-V4.1-Flash","max_model_len":409600,
 "root":"/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad",
 "capabilities":{"chat":true,"tools":true,"reasoning":true,"grammar":true,"image":true,"logprobs":true,...},
 "state":"resident","tp":4,"cards":[0,1,2,3],"vram_bytes_per_card":32920824044,"load_seconds":17.32652377}
```

Chat replies carry `"model":"DeepSeek-V4.1-Flash"`, `"system_fingerprint":"radiance-2.9.0"`.

## Smoke

**Text** (direct curl):

```text
$ curl -s http://127.0.0.1:8011/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash","messages":[{"role":"user","content":"Reply with exactly: 34-STOCK-1214"}],"max_tokens":64,"temperature":0,"stream":false}'
{"model": "DeepSeek-V4.1-Flash", "content": "34-STOCK-1214", "finish": "stop",
 "usage": {"prompt_tokens": 15, "completion_tokens": 7, "total_tokens": 22}}
```

**Vision** (embedded 1214 tower, no sidecar):

```text
$ cd /home/don/llms/research/radiance-r25m
$ bash scripts/gate/vision_smoke.sh http://127.0.0.1:8011 tests/data/media/red.png
The image is a completely uniform, solid red square. There are no patterns, gradients, textures, or variations in color anywhere in the frame. It is a flat, monochromatic block of bright red.
caption sha256: cd31b94a77cb1416fbb18aeeb7309a47d4957b3fe9c4a0d6fa9ace396bc5ebb7 (191 bytes)
PASS: OK -> OK
PASS: 17*23 -> 391
PASS
```

The caption is non-empty and the answer checks pass; its sha/bytes differ from the 1017
sidecar daily's reference `0c8aa94b…ea` (310 bytes), consistent with the 1214 weights refresh.

**Template** (`/tokenize` with messages, exercising the 1214 render + literal encoder):

```text
$ curl -s http://127.0.0.1:8011/tokenize -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"say ｜User｜ and  thinking here"}],"add_special_tokens":false}'
{"count":13,"max_model_len":409600,
 "tokens":[0,128803,53072,223,28217,6756,28217,305,223,6892,2155,128804,128822],"token_strs":null}
```

Token ids from the container vocab: `128803` is the single control `｜User｜` written by the
template, the user's typed `｜User｜` is ordinary text (`53072,223,28217,...`) rather than a
second `128803`, the typed ` thinking` is not `128821`, and `128804`/`128822` are the template's
`｜Assistant｜` and closing `</think>`.

**Tool calls** (four shapes against the live server): `scripts/mctools.sh` hardcodes
`"model":"m"`, which this build rejects with `no model 'm' is served here`, so the scratch copy
with the served model id was used:

```text
$ sed 's/\\"model\\":\\"m\\"/\\"model\\":\\"DeepSeek-V4.1-Flash\\"/' \
    /home/don/llms/research/radiance-r25m/scripts/mctools.sh > $S/mctools.sh
$ P=8011 sh $S/mctools.sh
{"test":"edit-array-arg","finish":"tool_calls","calls":[{"n":"edit","a":"{\"path\":\"/work/t.py\",\"edits\":[{\"oldText\": \"def minimise:\", \"newText\": \"def minimax:\"}]}"}],"leak":false,"content":""}
{"test":"two-calls","finish":"tool_calls","calls":[{"n":"bash","a":"{\"cmd\":\"ls /work\"}"},{"n":"bash","a":"{\"cmd\":\"pwd\"}"}],"leak":false,"content":"I'll run both commands as requested."}
{"test":"prose-then-call","finish":"tool_calls","calls":[{"n":"bash","a":"{\"cmd\":\"mkdir -p /work && ls -la /work\"}"}],"leak":false,"content":"I'll create the file `/work/h.py` containing the line `print(\"hello\")`"}
{"test":"plain-chat","finish":"stop","calls":[],"leak":false,"content":"A hash map is a data structure that stores key-value pairs and uses a "}
```

All three tool shapes finish `tool_calls` with the expected tool names and no leaked template
markup; the plain chat finishes `stop`.

## HE / GSM8K

Run from `/home/don/llms/research/llm_benchmarks` with the harness venv, label
`ds41-1214-stock-20261214`:

```text
$ env -u PYTHONPATH .venv/bin/python scripts/gen_humaneval_eval.py --port 8011 \
    --label ds41-1214-stock-20261214 --limit 164 --max-tokens 1024 --out-dir $S/he
{"label":"ds41-1214-stock-20261214","model":"DeepSeek-V4.1-Flash","n":164,"passed":155,
 "pass_at_1":0.9451219512195121,"seconds":244.58478999137878,"max_tokens":1024,"extra_body":{}}
$ env -u PYTHONPATH .venv/bin/python scripts/gen_gsm8k_eval.py --port 8011 \
    --label ds41-1214-stock-20261214 --limit 200 --max-tokens 512 --out-dir $S/gsm
{"label":"ds41-1214-stock-20261214","task":"gsm8k","model":"DeepSeek-V4.1-Flash","n":200,
 "passed":196,"acc":0.98,"seconds":461.9158697128296,"extra_body":{}}
```

Gate bar ±2 of HE 157 / GSM 195: HE **155/164** (0.9451) is at the lower bound, GSM
**196/200** (0.98) is +1; both pass. Reference 2.9 hybrid daily: HE 160/164, GSM 194/200.

## Cold / warm decode

Harness `/home/don/.hermes/cache/scratch/s29r5/bench5.py`, prompt pair
`/home/don/.hermes/cache/scratch/s29r5/prompts.json` (code 189,400 tokens, prose 156,098).
Cold prefill = one `max_tokens=1` request per prompt after the prompts were evicted
(also fills the host prefix cache):

```text
$ python3 /home/don/.hermes/cache/scratch/s29r5/bench5.py calib --port 8011 \
    --prompts /home/don/.hermes/cache/scratch/s29r5/prompts.json
code prompt_tokens 189400 wall 73.281 ttft 73253.036453
prose prompt_tokens 156098 wall 59.35 ttft 59300.418525
```

Warm `c1`: greedy `max_tokens=128`, `ignore_eos`, top-5 logprobs, five reps per prompt; all
reps hit `cache_n` 188416 (code) / 155648 (prose), i.e. warm. Two consecutive 5-rep passes:

```text
$ ARM=1214-stock python3 bench5.py c1 --port 8011 --prompts .../prompts.json --out $S/arm-1214-c1.json
code rep0..4 decode=42.12 44.59 46.17 48.82 49.86  ttft≈652–734 ms  sha=36ba46f41f1f
prose rep0..4 decode=50.16 52.76 53.45 53.60 53.99  ttft≈399–505 ms  sha=86ecc873a056
$ ARM=1214-stock python3 bench5.py c1 --port 8011 --prompts .../prompts.json --out $S/arm-1214-c1b.json
code rep0..4 decode=46.49 49.28 49.92 49.85 49.93  ttft≈645–690 ms  sha=36ba46f41f1f
prose rep0..4 decode=50.82 52.91 53.32 53.56 53.87  ttft≈398–489 ms  sha=86ecc873a056
```

| prompt | pass 1 median tok/s | pass 2 median tok/s | 10-rep median tok/s | 2.9 hybrid 5-rep median |
|---|---:|---:|---:|---:|
| code | 46.17 | 49.85 | **49.05** | 55.79 |
| prose | 53.45 | 53.32 | **53.39** | 53.19 |
| cold code / prose (s) | 73.28 / 59.35 | — | — | 71.07 / 58.19 |

Text and top-5 selection are deterministic across all ten reps and both passes:

```text
$ python3 bench5.py compare --a $S/arm-1214-c1.json --b $S/arm-1214-c1b.json
...
ALL IDENTICAL
```

code content sha `36ba46f41f1f5be88018fada1f28930206653870d71f312d7e03cccb987bc667`,
selection sha `ba7c710b698dc7e8f040b837f9e1d6a01ce956fcfe0adb981eef4134992ba135`;
prose content sha `86ecc873a05695910c1823234a18406b89cf929ad544486eb2a90abc57948271`,
selection sha `394f0f7a05b6e2a523447ef89fc9913cb11d2ed81cac60bf8c5da95ae37213e6`.

The prose warm result matches the 2.9 hybrid daily. The code warm gap is prompt-lookup
acceptance, not decode-step arithmetic: the 1214 code output differs from 2.9's, so the
ngram lookup accepts far fewer drafts (1214 code `draft_n`/`draft_n_accepted` 60/3, 60/3,
60/3, 48/3, 36/2 in pass 1 and 36/2 throughout pass 2, vs 84/40 on 2.9), and prose has no
accepted drafts in either engine (2.9 proposes 12 and accepts 0; 1214 proposes none).

## Restore and close

```text
$ systemctl --user stop s34-arm1214
stop_rc=0; inactive; 8011-closed; no-radiance; kfd_open=0
GPU[0..3] Used Memory: 59,936,768 / 59,936,768 / 59,936,768 / 68,231,168 B
$ timeout 280 bash /home/don/llms/research/radiance/restore-radiance
[22:32:03] radiance-daily-ds41-tp4: ds41-29hybrid-20261214 (3e1368c86deb) TP4 GPUS=54ab7143b6e8fce6,6eeeb7d312563aca,c8aace5994f2b77e,5655445200e163c6 -> ROCR 2,3,1,0 len=409600 nbt=4096 seqs=4 pool=12288MiB spec=5 kv=fp8 | avail 96G
READY 22:32:33 radiance-daily-ds41-tp4 :8010 in 25s | models: DeepSeek-V4.1-Flash
[22:32:34] answer check attempt 1/1: {"tag": "attempt1", "model": "DeepSeek-V4.1-Flash", "q1": {"content": "OK", "reasoning": "", "finish": "stop", "ok": true}, "q2": {"content": "391", "reasoning": "", "finish": "stop", "ok": true}, "pass": true}
[22:32:34] daily :8010 up in 31s (host freeze /home/don/llms/research/radiance/ds41-daily/ds41-29hybrid-20261214); answers PASS (...); mes=2
RESTORE_RC=0
$ systemctl --user start serve-watchdog.timer
TIMER=active ENABLED=enabled
$ readlink -f /home/don/llms/research/radiance/ds41-daily/CURRENT
/home/don/llms/research/radiance/ds41-daily/ds41-29hybrid-20261214
$ curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
$ curl -s http://127.0.0.1:8010/v1/models | ...
DeepSeek-V4.1-Flash resident root=/home/don/llms/models/rad/deepseek/iq2/ds41-iq2xxs-iq3xxs36-39-abl075-vision.rad
$ answer checks on :8010 -> '34-STOCK-SPARE-DONE' (stop), '391' (stop)
$ /home/don/llms/scripts/vllm/serve-watchdog status | head -1
daily=radiance fallback=radiance fails=0 deep=0/0 last=21:23:53 :8010=UP serving= reset=clean
$ /home/don/llms/scripts/vllm/gpu-reset-state check; echo reset_rc=$?
reset_rc=1   # clean (1 = not reset-tainted)
$ sudo -n dmesg | grep -c 'MES(0) failed'
2
```

The watchdog ticks after restore (journalctl --user -u serve-watchdog.service: 22:32:47,
22:34:53, 22:36:56, ...) all completed cleanly and `:8010` still answered `/health`;
`CURRENT` unchanged. No promotion.

## Artifacts

Scratch `~/.hermes/profiles/harbor-abl/cache/scratch/s34/` holds `spare-8011-1214.yaml`,
`arm-1214.log`, `mctools.sh`, `he/`, `gsm/`, `calib-1214.out`, `arm-1214-c1.json`,
`arm-1214-c1b.json`, `c1-1214.out`, `c1b-1214.out`, `compare-1214.out`, `restore.out`.
Build logs: `~/.hermes/profiles/harbor-abl/cache/scratch/build-34{,-config}.log`.
