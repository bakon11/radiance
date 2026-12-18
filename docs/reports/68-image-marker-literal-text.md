# 68 — Accept the 1214 image marker as literal text

**Branch:** `night/68-image-marker-literal-text` (base `base/daily-574b1750`)
**Status:** in progress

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
   and `reasoning_content`, plus a real-image control. Leave `tests/tokenizer_test.cpp` as-is
   (raw Jinja `raise_exception` stays; the engine accepts what the reference template
   refuses). Grep and list every test touched.
6. Run focused `chatparse_test` and the `radiance-1214-hip` gate (configure + build, no card).
7. Finish this report (name the sentinel and every claimed file), append MEMORY.md, commit,
   push `night/68-image-marker-literal-text` to `fork`.

Acceptance: `radiance-1214-hip` gate passes; `chatparse_test` passes including the four
literal-marker cases and existing real-image cases; a direct unit check proves the four
text sites render without error and keep the literal marker, while real image blocks still
render `<__media__>`; report names the sentinel and files; branch pushed; no changes outside
the listed files; live daily remains healthy and `serve-watchdog.timer` active.
