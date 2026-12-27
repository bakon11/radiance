# 32 — DeepSeek-V4.1-Flash-1214 encoding parity tests

**Branch:** `night/32-1214-encoding-parity` (base `night/31b-1214-encoding-fixes`)
**Report scope:** `tests/chatparse_test.cpp`, `tests/deepseek41_test.cpp`,
`tests/data/chat/deepseek41-1214/`

## Fixtures

- `tests/data/chat/deepseek41-1214/chat_template.jinja` is the release template byte for byte:
  `sha256(fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910)`.
- `tests/data/chat/deepseek41-1214/tokenizer.json` is the release vocabulary with the vision
  marker in the sanitized `«IMG»` spelling (`sha256(18dd6c88b92b27e7...)`).
- `tests/data/chat/deepseek41-1214/official/` holds the sanitized `encoding/tests` inputs and
  golden outputs (`test_input_1..5.json`, `test_output_1..5.txt`) and the sanitized inference
  examples.
- `tests/data/chat/deepseek41-1214/parity_cases.json` holds the oracle prompt and token ids for
  the five official cases plus the targeted edge cases below. `«IMG»` in a stored prompt is the
  server's `<__media__>` marker in the engine render.

## Oracle

The release self-test was run against the 1214 `encoding/encoding.py` with the marker restored from
`mapping.json`'s `utf8_hex` bytes (and the same restored `tokenizer.json`); the release fixtures and
examples were used unchanged. Command and result:

```text
$ cd /home/don/.hermes/profiles/harbor-abl/cache/scratch/oracle1214
$ /home/don/llms/research/llm_benchmarks/.venv/bin/python -m pytest test_encoding.py
============================= test session starts ==============================
platform linux -- Python 3.14.4, pytest-9.2.0, pluggy-1.7.0
rootdir: /home/don/.hermes/profiles/harbor-abl/cache/scratch/oracle1214
plugins: anyio-4.14.2, platformdirs 4.14.5
collected 47 items

test_encoding.py ...............................................         [100%]

=============================== warnings summary ===============================
../../../../../../llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14
  /home/don/llms/research/llm_benchmarks/.venv/lib/python3.14/site-packages/anyio/pytest_plugin.py:14: PytestRemovedIn10Warning: `_pytest.python.CallSpec2` has been renamed to `CallSpec`.
  The `CallSpec2` alias will be removed in pytest 10.
  Please update to `CallSpec2` instead.
    from _pytest.python import CallSpec2

-- Docs: https://docs.pytest.org/en/stable/deprecations.html#call-spec2-renamed
======================== 47 passed, 1 warning in 0.80s ========================
```

`parity_cases.json` was generated from that same module with:

```text
$ python3 /home/don/.hermes/profiles/harbor-abl/cache/scratch/gen_parity.py
wrote 22 cases; refusals: ['vision_marker_in_user_text', 'vision_marker_in_tool_text',
  'vision_marker_in_content_block', 'vision_marker_in_reasoning']
```

## C++ parity tests

`tests/chatparse_test.cpp` adds `deepseek41_1214_matches_the_official_encoder_and_tokenizer`: it
loads the release template through `ChatTemplate::load_from_vocab` with the 1214 tokenizer
vocabulary, renders every case through `ChatTemplate::apply`, checks the prompt byte for byte (with
`«IMG»` normalised to the server's `<__media__>`), and checks the exact `Tokenizer::encode_prompt`
token ids. It also verifies the five shipped official inputs parse and agree with their checked-in
golden outputs.

`tests/deepseek41_test.cpp` adds static checks on
`arch/deepseek41/rad_deepseek41_chat.h`: the declaration must spell the 1214 spaced DSML tags
(`<｜DSML｜ calls>`, `<｜DSML｜ invoke name="`, `<｜DSML｜ parameter name="`), the typed value
prefixes, the thinking block and the generation-prompt flag, and must not declare the unspaced V4
tags.

Command and result:

```text
$ ctest --test-dir build -R 'deepseek41|chatparse|tokenizer' --output-on-failure
Test project /home/don/llms/research/radiance-r25m/.worktrees/night/32-1214-encoding-parity/build
      Start 131: tokenizer_test
 1/10 Test #131: tokenizer_test ...................   Passed    3.11 sec
      Start   3: chatparse_test_perf
 2/10 Test   #3: chatparse_test_perf ..............   Passed    0.38 sec
      Start   4: tokenizer_perf_test_perf
 3/10 Test   #4: tokenizer_perf_test_perf .........   Passed    0.71 sec
      Start  62: chatparse_harmony_test
 4/10 Test  #62: chatparse_harmony_test ...........   Passed    0.05 sec
      Start  70: tokenizer_regex_test
 5/10 Test  #70: tokenizer_regex_test .............   Passed    0.07 sec
      Start 125: chatparse_test
 6/10 Test #125: chatparse_test ...................   Passed    2.93 sec
      Start 126: chatparse_gemma4_test
 7/10 Test #126: chatparse_gemma4_test ............   Passed    0.11 sec
      Start 127: chatparse_inkling2_test
 8/10 Test #127: chatparse_inkling2_test ..........   Passed    0.07 sec
      Start 132: tokenizer_perf_test
 9/10 Test #132: tokenizer_perf_test ..............   Passed    0.44 sec
      Start 151: deepseek41_test
10/10 Test #151: deepseek41_test ..................   Passed    0.03 sec

100% tests passed, 0 tests failed out of 10
```

## 1214 edge cases exercised

Expected/actual pairs below are the oracle prompt (bytes / sha256 prefix) and token ids (count /
sha256 prefix). The engine columns are what `ChatTemplate::apply` + `Tokenizer::encode_prompt`
returned; the C++ test asserts they match the oracle exactly (for `official_5` the oracle's `«IMG»`
is normalised to `<__media__>` in the engine, so its prompt pair differs only in that spelling).

| Case | Oracle prompt | Engine prompt | Oracle token ids | Engine token ids |
|---|---|---|---|---|
| `official_1` (system+tools, assistant call, tool result, assistant) | `2476B / 91f79aa955717b41` | `2476B / 91f79aa955717b41` | `548 / 5a1a7d6333e881a1` | `548 / 5a1a7d6333e881a1` |
| `official_2` (multi-turn chat) | `294B / 9fa162587b73ab9b` | `294B / 9fa162587b73ab9b` | `40 / e9474ff95ec601a0` | `40 / e9474ff95ec601a0` |
| `official_3` (mid-conversation system + reminder + tools) | `2481B / cf2b801d0738c88a` | `2481B / cf2b801d0738c88a` | `579 / 25bb5fc873cca4b5` | `579 / 25bb5fc873cca4b5` |
| `official_4` (task/action token, mask) | `574B / 94433b68370dcc69` | `574B / 94433b68370dcc69` | `101 / 557944b76525a3c9` | `101 / 557944b76525a3c9` |
| `official_5` (thinking, effort=max, image blocks) | `378B / 59cc9e6357f90d7f` | `386B / c69367d84d07dac1` | render-only (media marker) | render-only (media marker) |
| `user_special_tokens` (` thinking`, `｜DSML｜`, `طريق` in user text) | `110B / 1bd49abb18a9c8c1` | `110B / 1bd49abb18a9c8c1` | `17 / e177e55f29307b5c` | `17 / e177e55f29307b5c` |
| `previous_prompt_literal` (previous prompt in user and tool text) | `311B / de6abd586cdf0b14` | `311B / de6abd586cdf0b14` | `65 / 4446638f99e08914` | `65 / 4446638f99e08914` |
| `grounding_tokens` (assistant grounding vs user/tool literal) | `496B / da88d49a662784da` | `496B / da88d49a662784da` | `104 / 90cb0275d0af41a9` | `104 / 90cb0275d0af41a9` |
| `parallel_tool_calls_sorted` (two calls, reversed results) | `512B / 24a67f25e94281b2` | `512B / 24a67f25e94281b2` | `94 / 7287e25bcfb2c4cd` | `94 / 7287e25bcfb2c4cd` |
| `non_user_content_blocks` (system and assistant content_blocks) | `141B / 32ace492b3566564` | `141B / 32ace492b3566564` | `17 / b3a49a6ec7835e80` | `17 / b3a49a6ec7835e80` |
| `tool_result_content_blocks` (tool content_blocks array) | `347B / 5b282c42a9b9325d` | `347B / 5b282c42a9b9325d` | `59 / 54e00c02bf119f9c` | `59 / 54e00c02bf119f9c` |
| `vision_marker_in_user_text` | refusal | refusal | — | — |
| `vision_marker_in_tool_text` | refusal | refusal | — | — |
| `vision_marker_in_content_block` | refusal | refusal | — | — |
| `vision_marker_in_reasoning` | refusal | refusal | — | — |
| `thinking_effort_low` (budget 50) | `178B / 9023d355795ab839` | `178B / 9023d355795ab839` | `31 / 43a58092d7b73952` | `31 / 43a58092d7b73952` |
| `thinking_effort_max` (budget 100) | `179B / 63c0ce6d01febb73` | `179B / 63c0ce6d01febb73` | `31 / 176e1883776a42a6` | `31 / 176e1883776a42a6` |
| `thinking_effort_default` (budget 75) | `178B / b5c4d1e6e59bd2d9` | `178B / b5c4d1e6e59bd2d9` | `31 / 8c51c19edb7300c1` | `31 / 8c51c19edb7300c1` |
| `chat_mode_no_effort` (no effort/system token) | `71B / 5ec6ff56a432b916` | `71B / 5ec6ff56a432b916` | `5 / f47e43378418b481` | `5 / f47e43378418b481` |
| `mid_conversation_system` (mid system triggers assistant header) | `250B / babbbc73946e8eaa` | `250B / babbbc73946e8eaa` | `41 / a539b52fd6bcd435` | `41 / a539b52fd6bcd435` |
| `drop_thinking_with_tools` (tools disable dropping) | `450B / 1e71896b4c7afa11` | `450B / 1e71896b4c7afa11` | `80 / 3133eb2119d60d0b` | `80 / 3133eb2119d60d0b` |
| `task_token_action` (`task: action`) | `233B / a1f9ff52cae356f5` | `233B / a1f9ff52cae356f5` | `20 / 04721236f97bc7a0` | `20 / 04721236f97bc7a0` |

Vision-marker-in-text refusals also match the oracle's categories. The oracle raises:

| Case | Oracle `ValueError` (sanitized) | Engine `ChatPrompt::error` |
|---|---|---|
| `vision_marker_in_user_text` | `Message content contains image special token '«IMG»'. Images should be provided as image content blocks.` | `message content contains the image placeholder; pictures are image blocks` |
| `vision_marker_in_tool_text` | `Message content contains image special token '«IMG»'. Images should be provided as image content blocks.` | `message content contains the image placeholder; pictures are image blocks` |
| `vision_marker_in_content_block` | `Text block contains image placeholder '«IMG»': 'hi «IMG»'. Images should be separate content blocks.` | `a text block contains the image placeholder; pictures are image blocks` |
| `vision_marker_in_reasoning` | `reasoning_content contains image special token '«IMG»'` | `reasoning_content contains the image placeholder` |

## Notes

- `official_5` carries real image blocks; its render is compared, but its tokenisation goes through
  the server media path instead of a literal marker and is not part of the id vector comparison.
- The official vectors' OpenAI tool arguments (JSON strings) are parsed to the object shape the 1214
  template expects before rendering and before oracle encoding; both forms encode to the same prompt.
- The 1214 template's integer effort comparison (`1 <= reasoning_effort <= 100`) hits Radiance's
  vendored Jinja limitation; the parity vectors use the string budget aliases `low`/`high`/`max`,
  which cover the same 50/75/100 budgets.

## Daily health

```text
$ curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}
```
