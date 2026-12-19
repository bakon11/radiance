# 68 — Accept the 1214 image marker as literal text

**Branch:** `night/68-image-marker-literal-text` (base `base/daily-574b1750`)
**Status:** complete — `radiance-1214-hip` gate passed (final digest `c8d6b8c7cfd97f6a`);
`chatparse_test` 27914 checks / 86 cases including the four literal-marker cases and
`official_5`. Sentinel `<|rad_img_literal_sn|>`. Daily `:8010` unchanged,
`serve-watchdog.timer` active.

## Kickoff brief

Task as understood: live daily `:8010` returns HTTP 400 `messages: message content contains
the image placeholder; pictures are image blocks` whenever any text / tool result / reasoning
in the history contains the literal 1214 marker `<｜deepseek_image｜>`. A Hermes session that
quotes `encoding.py` or the Harbor skill in a tool result then fails every later request.
Remote endpoints accept that spelling as ordinary reference text. Only Radiance's `shape_v41`
plus the 1214 template `raise_exception` reject it. Fix the engine: a marker in caller text is
literal, not a picture. Real image blocks, `official_5`, and media tokenisation stay unchanged.
No recipe / live-daily / freeze edit; no GPU boot.

Plan:
1. Commit this kickoff brief.
2. Stop refusing `img_marker()` in `shape_v41` / `v41_content` / `v41_blocks` /
   `reasoning_content`.
3. Before the 1214 template render, replace each literal marker in caller text (user/tool
   strings, text blocks, nested tool_result text, reasoning, system/assistant content,
   tool_calls argument strings, and any other rendered text) with a same-byte-length
   collision-safe sentinel so span offsets stay valid and the template's `IMG in ...`
   checks do not fire. Real image blocks keep writing `img_marker()` themselves.
4. After `v41_to_media_markers` (real pictures → `<__media__>`), restore the sentinel to
   `img_marker()` in the prompt. Literal markers stay outside `special_spans` so
   `Tokenizer::encode_prompt` encodes them as ordinary text.
5. Update `tests/chatparse_test.cpp`: the four `vision_marker_in_*` cases are accepted
   (prompt contains the exact marker, no `<__media__>` / no media part when there is no
   picture block). Add a direct unit check for user string, tool-result string, text block,
   and `reasoning_content`, plus a real-image control. Update
   `tests/tokenizer_test.cpp` (`chat_1214_accepts_the_picture_marker_in_text`) to assert
   the same literal acceptance. Grep and list every test touched.
6. Run focused `chatparse_test` and the `radiance-1214-hip` gate (configure + build, no card).
7. Finish this report (name the sentinel and every claimed file), append MEMORY.md, commit,
   push `night/68-image-marker-literal-text` to `fork`.

Acceptance: `radiance-1214-hip` gate passes; `chatparse_test` passes including the four
literal-marker cases and existing real-image cases; a direct unit check proves the four
text sites render without error and keep the literal marker, while real image blocks still
render `<__media__>`; report names the sentinel and files; branch pushed; no changes outside
the listed files; live daily remains healthy and `serve-watchdog.timer` active.

## Sentinel

Name: `<|rad_img_literal_sn|>` (`kImgLiteralSentinel` in `core/text/chat.cpp`).
Length: 22 bytes, same as `kImgMarker` (`static_assert(sizeof kImgMarker == sizeof kImgLiteralSentinel)`).
Family on collision: `<|rad_img_literal_XX|>` with `XX` in `[a-z0-9]{2}` so a request that already
contains the default does not get that text rewritten on restore. ASCII, JSON-stable (no
quote, backslash, or control byte), not a substring of the 1214 template.

## Code (`core/text/chat.cpp`)

- `shape_v41` / `v41_content` / `v41_blocks` no longer return `RAD_E_INVAL` on `img_marker()`
  in user strings, tool strings, text blocks, nested `tool_result` text, or
  `reasoning_content`.
- After a successful `shape_v41`, every string value in the shaped JSON is rewritten
  `img_marker()` → sentinel (`json_replace_string`) *before* `flatten_v41`. The analysis
  `common_chat_templates_apply` runs the same 1214 template and would `raise_exception` on
  `IMG in content` if the real marker were still in caller text. Real `image`/`image_url`
  blocks are not strings of the marker; the template still writes `img_marker()` for them.
- `render_v41` also rewrites tools, `json_schema`, and `template_kwargs` extra context (any
  other text the template renders). After `v41_to_media_markers` converts remaining
  `img_marker()` (pictures) to `<__media__>`, `v41_restore_literal_markers` puts the
  sentinel back to `img_marker()` in the prompt. Same length, so `input_spans` /
  `special_spans` stay valid. Literal markers are outside `special_spans`, so
  `Tokenizer::encode_prompt` reads them as ordinary text.

The 1214 Jinja source (fixture `chat_template.jinja` and the copy in
`tests/tokenizer_test.cpp`) is unchanged: the reference template still raises.

## Tests touched

Grep of `image placeholder` / `vision_marker_in_` in `*.cpp`:

- `tests/chatparse_test.cpp` (this slice):
  - `deepseek41_1214_matches_the_official_encoder_and_tokenizer` — the four
    `vision_marker_in_user_text` / `_tool_text` / `_content_block` / `_reasoning`
    fixtures still carry the oracle `refusal` field; the engine now accepts them.
    Prompt contains the exact marker (except `_reasoning` with `thinking_mode=chat`,
    which does not write reasoning); no `<__media__>`; `encode_prompt` succeeds.
    `official_5` (real `image_url` blocks) still matches `<__media__>`.
  - `deepseek41_1214_keeps_a_literal_image_marker_as_text` (new) — user string,
    tool-result string, text block, `reasoning_content` with thinking on, system /
    assistant content + tool-call argument string, a real image block, and mixed
    literal+picture. Literal cases keep the marker, stay in `input_spans`, stay
    out of `special_spans`, decode round-trips the marker, and do not leak the
    sentinel. Real images still render `<__media__>` with no 1214 marker.
- `tests/tokenizer_test.cpp` — `TEST(chat_1214_accepts_the_picture_marker_in_text)` (renamed
  from `..._refuses_...`) now asserts `ChatTemplate::apply` returns `RAD_OK`, the prompt
  keeps the literal `kImg`, and no `<__media__>` is produced. The embedded raw
  `kV41Template` `raise_exception` strings stay for direct template tests.
  `rad_suite_tokref chat_1214_accepts_the_picture_marker_in_text` → 8 checks pass.
- Not 1214 chat: `core/server/adapters/nemotron35.cpp`, `core/mm/processor.h`,
  `core/mm/item.cpp` — unrelated "image placeholder" comments, untouched.

## chatparse_test

```text
$ ./build/tests/rad_suite_legacy --suite chatparse_test deepseek41_1214
  ok   deepseek41_1214_matches_the_official_encoder_and_tokenizer (0.10 s)
  ok   deepseek41_1214_replays_json_string_tool_call_arguments
  ok   deepseek41_1214_keeps_a_literal_image_marker_as_text
61 check(s) over 3 case(s) in 0.13 s

$ ./build/tests/rad_suite_legacy --suite chatparse_test
  ok   deepseek41_1214_matches_the_official_encoder_and_tokenizer (0.16 s)
  ok   deepseek41_1214_replays_json_string_tool_call_arguments
  ok   deepseek41_1214_keeps_a_literal_image_marker_as_text
27914 check(s) over 86 case(s) in 3.31 s, 3.34 s of CPU
```

## Gate

```bash
cd /home/don/llms/research/harbor
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/research/radiance-r25m/.worktrees/night/68-image-marker-literal-text --json
```

Result: `verdict: pass`, `status: passed`, final digest `c8d6b8c7cfd97f6a` (configure 395 ms
exit 0, build 34 ms exit 0; re-run after the tokenizer test update; code gate `009339528e91b398`
was the first pass). Evidence:
`/home/don/llms/research/harbor/.harbor/evidence/2026-12-19T00-17-01-132Z-radiance-1214-hip-c8d6b8c7cfd97f6a.json`.

`build/bin/radiance` sha256 `680f56fce5b3e4d861267b2377567cded384f3cd20210dc11c250517028163ed`
(24,757,896 B); `build/radiance_home/architectures/deepseek41.so` sha256
`d3960129242acce36b660be68caa631e1d2423593c9a3631b314dfada4611ecc`. No card opened.

## Files claimed

- `core/text/chat.cpp`
- `tests/chatparse_test.cpp`
- `tests/tokenizer_test.cpp`
- `docs/reports/68-image-marker-literal-text.md`
- `MEMORY.md`

No recipe, no live `:8010`, no daily freeze.

## Daily

`:8010` still serves `DeepSeek-V4.1-Flash` from
`/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39-atomic-uncen…`.
`serve-watchdog.timer` ActiveState=active UnitFileState=enabled. No GPU window.
