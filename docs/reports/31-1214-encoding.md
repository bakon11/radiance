# 31 — DeepSeek-V4.1-Flash-1214 prompt-encoding port

## Summary

Radiance's chat path now recognises the 1214 chat template and renders it from the raw message JSON, preserving the 1214 contract instead of going through the common chat-message round-trip. The tokenizer gains a literal prompt-encoding mode with explicit control-token spans so a template's own markers are control tokens while the same spelling typed by a user remains ordinary text.

All slice-31 work is on `night/31-1214-encoding`; the merge-review fixes are on
`night/31b-1214-encoding-fixes` (HEAD of that branch; code/test tip `2f49266f`), recorded in
`docs/reports/31b-1214-encoding-fixes.md`. The serving path now consumes `special_spans` and calls
`Tokenizer::encode_prompt` whenever they are non-empty (oai.cpp, admin.cpp), so the literal encoder
is no longer unused by the server.

## Changes

- `core/text/tokenizer.h`, `core/text/tokenizer.cpp`
  - Added `Tokenizer::encode_prompt(text, out, special_spans)`: every sorted, disjoint `[begin, end)` span in `special_spans` is emitted as the added token it spells (control or user-defined); every byte between spans is encoded strictly literally with the added-token table removed. No padding/truncation and no BOS/EOS insertion — the prompt carries them. Returns `RAD_E_INVAL` for an empty, unsorted, or unknown span.
  - Kept the existing `encode(..., no_special_spans)` path for non-1214 templates.
- `core/text/chat.h`, `core/text/chat.cpp`
  - Added `ChatPrompt::special_spans` and 1214 detection (`is_v41_1214`: `content_blocks`, `Reasoning Effort: `, DSML calls marker).
  - 1214 templates are rendered through a raw-JSON `direct_apply` path: merges `tool_result` content blocks into the user turn, sorts results by call order, preserves per-message `tools`, `task`, `wo_eos`, and non-user `content_blocks` joined as text.
  - Refuses the picture marker in any text field/content block; pictures must arrive as `image`/`image_url`/`media_marker` blocks. The marker is constructed from bytes, not written as a literal in the tree; the sanitized reference spelling `«IMG»` is translated to the real marker when a template is loaded.
  - Builds `special_spans` from template-written control boundaries plus assistant grounding markers, leaving caller content literal.
  - Converts the render's picture marker to the server's media marker while shifting spans, so `tokenize_with_media` still sees pictures.
- `tests/tokenizer_test.cpp`
  - Added tests for `encode_prompt` span emission/refusal, the 1214 render contract, the `task` token, and picture-marker refusal in text.

## Acceptance

Commands run in the worktree on the committed tree:

```text
$ cmake --build build -j8 --target rad_suite_text rad_suite_legacy
[0/2] Re-checking globbed directories...
ninja: no work to do.

$ ctest --test-dir build -R 'tokenizer|chatparse' --output-on-failure
1/9 Test #131: tokenizer_test ...................   Passed    2.89 sec
2/9 Test   #3: chatparse_test_perf ..............   Passed    0.28 sec
3/9 Test   #4: tokenizer_perf_test_perf .........   Passed    0.68 sec
4/9 Test  #62: chatparse_harmony_test ...........   Passed    0.01 sec
5/9 Test  #70: tokenizer_regex_test .............   Passed    0.04 sec
6/9 Test #125: chatparse_test ....................  Passed    2.79 sec
7/9 Test #126: chatparse_gemma4_test .............  Passed    0.08 sec
8/9 Test #127: chatparse_inkling2_test ...........  Passed    0.04 sec
9/9 Test #132: tokenizer_perf_test ...............  Passed    0.43 sec

100% tests passed, 0 tests failed out of 9
```

Diff against `night/31-1214-encoding` for the 31b fixes (including both reports):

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

The slice-31 diff against `night/29-ced` was 6 files / 1213 insertions including the original
report; the current 31b branch stat above is the authoritative one.

Daily remained up and healthy on `:8010` during the work and at close (`{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`).

## 31b review fixes and new probes (2026-12-14)

- Serving now threads `special_spans` through `ChatRender` -> `ChatTemplateBridge` ->
  `TokenizerBridge`; `oai.cpp` (chat, media, history-end) and `admin.cpp` (`/tokenize` messages)
  call `encode_prompt` when non-empty and keep `encode_no_special_spans` otherwise. Probe:
  `parse_chat_request` with user `say ｜User｜ and  thinking here` yields one template `｜User｜` and
  one ` thinking` token (was two each before the fix; see `docs/reports/31b-1214-encoding-fixes.md`).
- `shape_v41` always builds a user `content_blocks` array and prefers caller `content_blocks` over
  string `content`; adjacent user/user and user/tool turns never throw.
- Grounding markers are searched after preceding message text and only inside caller input, so a
  user quoting `｜box｜` does not steal the assistant occurrence.
- `response_format` is placed on the leading system message so the template writes
  `## Response Format:` when a request schema is present.
- Empty control-token spellings are skipped in `v41_special_spans`.
- All prior 1214 rules remain: user text is literal, template markers are control, picture markers
  inside text are refused, and the sanitized references are the only template source in the tree.

## Notes / limits

- This is the text-only 1214 prompt path; the vision tower is not ported in this slice.
- The 1214 template is handled dynamically; a fully static 1214 template with no `content_blocks` would not match `is_v41_1214` and would use the old path.
- `continue_final` still uses the common pre-1214 lift; the 1214 template does not carry `continue_final_message` in its contract.
- Grounding-marker scanning covers assistant text/content-block text/argument string values; non-string JSON argument structures are not scanned.
- Sanitized references under `checkpoints/1214-encoding-sanitized/` were used to avoid provider image-marker rejection; no raw marker literal is committed.
