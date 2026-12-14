# 31b — 1214 encoding port: review fixes

**Branch:** `night/31b-1214-encoding-fixes` (based on `night/31-1214-encoding`)
**Base for diff:** `night/31-1214-encoding`
**Branch tip:** `HEAD` of this branch (the commit carrying this report; parent code/test tip `2f49266f`)
**Gate:** `ctest --test-dir build -R 'tokenizer|chatparse' --output-on-failure` 9/9 passed

## Review fixes

### 1. Hook `special_spans` into serving

- `core/server/iface.h`: `ChatRender` gains `special_spans`; `ITokenizer` gains `encode_prompt` (old
  path as default for fakes/non-1214).
- `core/server/bridges.h`: `ChatTemplateBridge::apply` forwards `ChatPrompt::special_spans`;
  `TokenizerBridge::encode_prompt` calls `Tokenizer::encode_prompt`.
- `core/server/oai.cpp`: chat serving uses `encode_prompt` when `special_spans` is non-empty
  (no-media path, media segmenting, and history-end prefix), keeping `encode_no_special_spans` for
  non-1214 renders.
- `core/server/admin.cpp`: `/tokenize` with messages also uses `encode_prompt` when the render has
  special spans, preserving requested BOS/EOS.
- `tests/tokenizer_test.cpp`: new test drives the real `parse_chat_request` path with
  `TokenizerBridge` + `ChatTemplateBridge` and the sanitized 1214 template. User content is
  `say ｜User｜ and  thinking here`; the template's own headers/think opener must remain the single
  token of each spelling while the user's typed copies stay literal bytes.

Before (`night/31-1214-encoding` code with new test):

```text
$ build/tests/rad_suite_tokref --suite tokenizer_test chat_1214_serving_path
  FAIL chat_1214_serving_path_keeps_user_special_spellings_literal
    tests/tokenizer_test.cpp:2211: CHECK_EQ(std::count(ids.begin(), ids.end(), f->user), 1): 2 vs 1
    tests/tokenizer_test.cpp:2212: CHECK_EQ(std::count(ids.begin(), ids.end(), f->think), 1): 2 vs 1
```

After:

```text
$ build/tests/rad_suite_tokref --suite tokenizer_test chat_1214_serving_path
  ok   chat_1214_serving_path_keeps_user_special_spellings_literal
```

### 2. Never throw on ordinary adjacent user/tool turns

`v41_content` now always returns a `content_blocks` array for a `user` message (wrapping string
content in a text block) and keeps tool content as the reference does. Adjacent user/user and
user/tool turns extend an array instead of calling `push_back` on a JSON string.

Before:

```text
$ build/tests/rad_suite_tokref --suite tokenizer_test chat_1214_adjacent
  FAIL chat_1214_adjacent_user_and_tool_turns_never_throw
    tests/tokenizer_test.cpp:2235: CHECK(!threw)
    tests/tokenizer_test.cpp:2236: REQUIRE_EQ((st), RAD_OK): -16 vs 0
```

After:

```text
$ build/tests/rad_suite_tokref --suite tokenizer_test chat_1214_adjacent
  ok   chat_1214_adjacent_user_and_tool_turns_never_throw
```

### 3. Grounding markers belong to the assistant occurrence

`v41_special_spans` now walks every non-assistant message first to move the search cursor past its
rendered text, retries a `prompt.find` hit that is not inside caller input, and only marks grounding
markers whose byte range is inside caller input. User `quote ｜box｜` + assistant `｜box｜` marks only
the assistant copy.

Before:

```text
$ build/tests/rad_suite_tokref --suite tokenizer_test chat_1214_grounding
  FAIL chat_1214_grounding_marker_marks_only_the_assistant_occurrence
    tests/tokenizer_test.cpp:2282: CHECK(!user_marked)
    tests/tokenizer_test.cpp:2283: CHECK(assistant_marked)
```

After:

```text
$ build/tests/rad_suite_tokref --suite tokenizer_test chat_1214_grounding
  ok   chat_1214_grounding_marker_marks_only_the_assistant_occurrence
```

### 4. Prefer user `content_blocks`

For user turns `v41_content` now prefers `content_blocks` even when string `content` is also present,
matching `encoding.merge_tool_messages`; tool turns keep the reference's string-content rule.

Before:

```text
$ build/tests/rad_suite_tokref --suite tokenizer_test chat_1214_prefers
  FAIL chat_1214_prefers_user_content_blocks_over_string_content
    tests/tokenizer_test.cpp:2302: CHECK(p.prompt.find("preferred block") != std::string::npos)
    tests/tokenizer_test.cpp:2303: CHECK(p.prompt.find("fallback text") == std::string::npos)
```

After:

```text
$ build/tests/rad_suite_tokref --suite tokenizer_test chat_1214_prefers
  ok   chat_1214_prefers_user_content_blocks_over_string_content
```

### 5. Render `response_format`

`render_v41` puts the parsed request JSON schema on the leading system message as `response_format`
(creating an empty system message when the conversation has none), so the 1214 template emits its
`## Response Format:` section; `gp.json_schema` still feeds the auto-parser grammar.

Before:

```text
$ build/tests/rad_suite_tokref --suite tokenizer_test chat_1214_renders
  FAIL chat_1214_renders_response_format_on_system_message
    tests/tokenizer_test.cpp:2319: CHECK(p.prompt.find("## Response Format:") != std::string::npos)
    tests/tokenizer_test.cpp:2320: CHECK(p.prompt.find("\"answer\"") != std::string::npos)
    tests/tokenizer_test.cpp:2324: CHECK(p.prompt.find("## Response Format:") != std::string::npos)
```

After:

```text
$ build/tests/rad_suite_tokref --suite tokenizer_test chat_1214_renders
  ok   chat_1214_renders_response_format_on_system_message
```

### 6. Guard empty control-token spellings

`v41_special_spans` skips `t.empty()` before `prompt.find(t, p + t.size())`, which otherwise never
advances. Test `chat_1214_skips_an_empty_control_token_spelling` adds an empty control token to a
test vocabulary.

Before (guard removed temporarily):

```text
$ timeout 5 build/tests/rad_suite_tokref --suite tokenizer_test chat_1214_skips
I chat: template loaded (17136 bytes); tools=1 tool_calls=1 system=1 thinking=1 [1214 contract]
EXIT:124
```

After:

```text
$ timeout 20 build/tests/rad_suite_tokref --suite tokenizer_test chat_1214_skips
I chat: template loaded (17136 bytes); tools=1 tool_calls=1 system=1 thinking=1 [1214 contract]
  ok   chat_1214_skips_an_empty_control_token_spelling
4 check(s) over 1 case(s) in 0.01 s, 0.04 s of CPU
EXIT:0
```

### 7. Report correction

`docs/reports/31-1214-encoding.md` now records the corrected branch tip/stat, states that the serving
path uses `encode_prompt` with the probe evidence above, points at this report, and keeps all prior
1214 rules while adding the 31b probes. This report records every finding and the final diff stat.

## Acceptance evidence

Commands run in this worktree on the final tree:

```text
$ cmake --build build -j8
...
[13/15] Linking CXX executable tests/posemb_device_test
[14/15] Linking CXX executable tests/sconv_device_test
BUILD_EXIT:0

$ ctest --test-dir build -R 'tokenizer|chatparse' --output-on-failure
1/9 Test #131: tokenizer_test ...................   Passed    3.22 sec
2/9 Test   #3: chatparse_test_perf ..............   Passed    0.30 sec
3/9 Test   #4: tokenizer_perf_test_perf .........   Passed    0.71 sec
4/9 Test  #62: chatparse_harmony_test ...........   Passed    0.05 sec
5/9 Test  #70: tokenizer_regex_test .............   Passed    0.07 sec
6/9 Test #125: chatparse_test ...................   Passed    2.78 sec
7/9 Test #126: chatparse_gemma4_test ............   Passed    0.11 sec
8/9 Test #127: chatparse_inkling2_test ..........   Passed    0.07 sec
9/9 Test #132: tokenizer_perf_test ..............   Passed    0.43 sec
100% tests passed, 0 tests failed out of 9

$ curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
```

No daily restart or promotion was performed during this slice.

## Final diff stat

`git diff --stat night/31-1214-encoding..HEAD`:

```text
 core/server/admin.cpp                   |  18 ++-
 core/server/bridges.h                   |  13 ++
 core/server/iface.h                     |  11 ++
 core/server/oai.cpp                     |  80 +++++++++---
 core/text/chat.cpp                      | 222 +++++++++++++++++++++++++++-----
 docs/reports/31-1214-encoding.md        |  43 +++++--
 docs/reports/31b-1214-encoding-fixes.md | 204 +++++++++++++++++++++++++++++
 tests/tokenizer_test.cpp                | 177 +++++++++++++++++++++++++
 8 files changed, 707 insertions(+), 61 deletions(-)
```
