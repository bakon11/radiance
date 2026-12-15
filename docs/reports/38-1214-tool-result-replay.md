# 38 — 1214 multi-turn tool-result replay

**Branch:** `night/38-1214-tool-result-replay` (base `night/36-1214-daily-promote`)
**Status:** complete — `shape_v41` now normalises replayed OpenAI tool-call argument JSON strings
into objects before the 1214 template runs; the live spare on `:8011` passes `ref/tool_fire.py`
3/3, with `02_tool_results_stream.json` returning 200 and the expected `labbox` / Ubuntu 26.04
answer instead of 400. The 2.9 non-v41 path is unchanged. Daily
`ds41-1214-uncensored-20261215` is healthy on `:8010` with `serve-watchdog.timer` active and
`CURRENT` unchanged.

## Code change

File: `core/text/chat.cpp`

The 1214 contract render (`render_v41`) calls `common_chat_template_direct_apply` with the
shaped message JSON, bypassing the common-chat round-trip where `func_args_not_string` parses
OpenAI `tool_calls[].function.arguments` JSON strings into objects. The 1214 template requires
the parsed value (it raises `Tool call arguments must be a dict, not a JSON string` on a string).

- `shape_v41` now validates `messages` with the existing `bad_arguments(messages)` probe first
  (same value/depth bounds and `messages[i].tool_calls[j].function.arguments ...` wording) and
  returns `RAD_E_INVAL` with that message on malformed arguments.
- New `v41_args_to_objects` runs on each non-user/tool message copy in `shape_v41`: for every
  `tool_calls[].function.arguments` that is a string it parses with the same bounds as
  `func_args_not_string` / `bad_arguments` (`kArgumentsValueBudget` 2^20 values,
  `kArgumentsMaxDepth` 1024) and replaces the string with the parsed JSON value. This is the
  common-chat `func_args_not_string` conversion done where the v41 path needs it; the existing
  `v41_special_spans` grounding scan then also sees object arguments, matching the object-arg
  path.
- Only `shape_v41`/`render_v41` changed; the non-v41 (2.9) round-trip path still runs the
  common-chat `func_args_not_string` itself and was not modified.

Test coverage (`tests/chatparse_test.cpp`):
`deepseek41_1214_replays_json_string_tool_call_arguments` uses the release 1214 template and
tokenizer fixtures and renders an OpenAI history with JSON-string `arguments` plus two tool
results sent out of call order. It asserts the string-argument render equals the dict-argument
render byte for byte, both parameter names are emitted, results are sorted back into call order
(`call_a1` before `call_b2`), and a malformed arguments string is refused with
`messages[2].tool_calls[0].function.arguments is not JSON`.

## Before / after `02_tool_results_stream`

Before (live frozen 1214 daily on `:8010` at slice start, old binary; same failure recorded in
slice 36):

```text
$ curl -s -m 120 http://127.0.0.1:8010/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d @/home/don/llms/research/radiance/deepseek-v41/real/tool_requests/02_tool_results_stream.json
http=400 bytes=443 time=0.002042
{"error":{"message":"messages: the model's chat template refused this conversation: \n------------\nWhile executing CallExpression at line 250, column 69 in source:\n...guments is string -%}{{- raise_exception(\"Tool call arguments must be a dict, no...\n                                           ^\nError: Jinja Exception: Tool call arguments must be a dict, not a JSON string","type":"invalid_request_error","param":"messages","code":null}}
```

After (branch build booted on spare `:8011`, request unchanged):

```text
$ curl -sN -m 180 -o after-02-stream.sse \
    -w 'stream http=%{http_code} bytes=%{size_download} time=%{time_total}\n' \
    http://127.0.0.1:8011/v1/chat/completions \
    -H 'Content-Type: application/json' \
    --data-binary @real/tool_requests/02_tool_results_stream.json
stream http=200 bytes=11824 time=1.196804
finish= stop content= 'Here\'s what I found:\n\n- **Hostname:** `labbox`\n- **/etc/os-release (first 2 lines):**\n  ```\n  PRETTY_NAME="Ubuntu 26.04 LTS"\n  NAME="Ubuntu"\n  ```' reasoning_len= 0 calls= {}
expected_host= True expected_ubuntu= True
```

Non-stream variant of the same conversation (stream=false, no stream_options):

```text
$ curl -s -m 180 ... --data-binary @02_tool_results_nonstream.json
nonstream http=200 bytes=954 time=1.186154
finish= stop content= 'Here\'s what I found:\n\n- **Hostname:** `labbox`\n- **/etc/os-release (first 2 lines):**\n  ```\n  PRETTY_NAME="Ubuntu 26.04 LTS"\n  NAME="Ubuntu"\n  ```' tool_calls= None prompt_tokens= 572
```

## Real server `tool_fire` 3/3

Spare booted on `:8011` with `build/bin/radiance` + `build/radiance_home` (from this branch)
and the daily YAML adjusted to `port: 8011`; log line
`I chat: template loaded (17134 bytes); tools=1 tool_calls=1 system=1 thinking=1 [1214 contract]`.

```text
$ python3 ref/tool_fire.py 8011 DeepSeek-V4.1-Flash
PASS 01_single_call_chat.json: finish=tool_calls calls=[('bash', '{"command":"df -h /"}')] content='' reasoning=0c dsml=False 1.3s
PASS 02_tool_results_stream.json: finish=stop calls=[] content="Here's what I found:\n\n- **Hostname:** `labbox`\n- **/etc/os-release (first 2 line" reasoning=0c dsml=False 1.3s
PASS 03_parallel_thinking_stream.json: finish=tool_calls calls=[('get_weather', '{"city":"Paris","unit":"celsius"}'), ('get_weather', '{"city":"Tokyo","unit":"celsius"}'), ('bash', '{"command":"date -u"}')] content='' reasoning=136c dsml=False 2.6s
tool_fire_rc=0
```

## Parity / unit tests

Built this worktree with `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
-DRAD_GPU_TARGETS=gfx1201` and `cmake --build build -j8` (resumed once at the 590 s foreground
cap; `build_rc=0`).

```text
$ ctest --test-dir build -R 'deepseek41|chatparse|tokenizer|chat_test' --output-on-failure
 1/13 Test #131: tokenizer_test ...................   Passed    2.92 sec
 2/13 Test   #3: chatparse_test_perf ..............   Passed    0.28 sec
 3/13 Test   #4: tokenizer_perf_test_perf .........   Passed    0.71 sec
 4/13 Test  #61: chat_test ........................   Passed    0.20 sec
 5/13 Test  #62: chatparse_harmony_test ...........   Passed    0.03 sec
 6/13 Test  #63: ernie55_chat_test ................   Passed    0.03 sec
 7/13 Test  #67: spark25_chat_test ................   Passed    0.03 sec
 8/13 Test  #70: tokenizer_regex_test .............   Passed    0.06 sec
 9/13 Test #125: chatparse_test ...................   Passed    2.88 sec
10/13 Test #126: chatparse_gemma4_test ............   Passed    0.11 sec
11/13 Test #127: chatparse_inkling2_test ..........   Passed    0.06 sec
12/13 Test #132: tokenizer_perf_test ..............   Passed    0.43 sec
13/13 Test #151: deepseek41_test ..................   Passed    0.02 sec

100% tests passed, 0 tests failed out of 13
```

Targeted new test:

```text
$ build/tests/rad_suite_legacy --suite chatparse_test \
    deepseek41_1214_replays_json_string_tool_call_arguments
  ok   deepseek41_1214_replays_json_string_tool_call_arguments
11 check(s) over 1 case(s) in 0.08 s, 0.11 s of CPU
```

(The slice 32 `deepseek41_1214_matches_the_official_encoder_and_tokenizer` parity test runs in
the same `chatparse_test` binary above and still passes.)

## Window and daily restore

Pre-state: `CURRENT` = `ds41-1214-uncensored-20261215`, `:8010/health`
`{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`, `serve-watchdog.timer` active,
daily listen PID 132435. Stopped the timer, killed the listen PID (SIGTERM), confirmed
`pgrep -x radiance` empty, `kfd_open=0`, `:8010`/`:8011` free, memavail 94G. Booted the spare as
a transient user unit (`s38-arm1214.service`, same runtime env as slice 34/36) and it was
resident in 18 s.

After testing, stopped the spare (`pgrep=0`, `kfd_open=0`), ran
`timeout 280 bash /home/don/llms/research/radiance/restore-radiance` (rc 0):

```text
READY 04:13:59 radiance-daily-ds41-tp4 :8010 in 25s | models: DeepSeek-V4.1-Flash
[04:14:00] answer check attempt 1/1: {"tag": "attempt1", "model": "DeepSeek-V4.1-Flash", "q1": {"content": "OK", ... "ok": true}, "q2": {"content": "391", ... "ok": true}, "pass": true}
[04:14:00] daily :8010 up in 31s (host freeze /home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-20261215); answers PASS (...); mes=2
$ systemctl --user start serve-watchdog.timer
timer=active
$ readlink -f /home/don/llms/research/radiance/ds41-daily/CURRENT
/home/don/llms/research/radiance/ds41-daily/ds41-1214-uncensored-20261215
$ curl -s http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
```

`CURRENT` was not changed. The frozen daily binary was not repointed in this slice; the fix is
in this branch's build and tests.

## Artifacts

Scratch `~/.hermes/profiles/harbor-abl/cache/scratch/s38/`: `spare-8011.yaml`,
`arm-1214.log`, `tool-fire-after.out`, `after-02-stream.sse`, `after-02-nonstream.json`,
`02_tool_results_nonstream.json`, `restore.out`, build logs
`../s38-build-config.log`, `../s38-build.log`, `../s38-ctest.log`, and the before body
`../s38-before-02.json`.
