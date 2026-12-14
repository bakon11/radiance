# 31 — DeepSeek-V4.1-Flash-1214 prompt-encoding port

## Summary

Radiance's chat path now recognises the 1214 chat template and renders it from the raw message JSON, preserving the 1214 contract instead of going through the common chat-message round-trip. The tokenizer gains a literal prompt-encoding mode with explicit control-token spans so a template's own markers are control tokens while the same spelling typed by a user remains ordinary text.

All work is on `night/31-1214-encoding`, branch tip after the slice commits: `1465ca44` (`31: tests for the literal encoder and the 1214 render contract`).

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

Diff against the base `night/29-ced`:

```text
 core/text/chat.cpp       | 561 +++++++++++++++++++++++++++++++++++++++++++++--
 core/text/chat.h         |   6 +
 core/text/tokenizer.cpp  |  68 +++++-
 core/text/tokenizer.h    |  11 +
 tests/tokenizer_test.cpp | 526 ++++++++++++++++++++++++++++++++++++++++++++
 5 files changed, 1148 insertions(+), 24 deletions(-)
```

Daily remained up and healthy on `:8010` during the work and at close (`{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}`).

## Notes / limits

- This is the text-only 1214 prompt path; the vision tower is not ported in this slice.
- The 1214 template is handled dynamically; a fully static 1214 template with no `content_blocks` would not match `is_v41_1214` and would use the old path.
- `continue_final` still uses the common pre-1214 lift; the 1214 template does not carry `continue_final_message` in its contract.
- Grounding-marker scanning covers assistant text/content-block text/argument string values; non-string JSON argument structures are not scanned.
- Sanitized references under `checkpoints/1214-encoding-sanitized/` were used to avoid provider image-marker rejection; no raw marker literal is committed.
