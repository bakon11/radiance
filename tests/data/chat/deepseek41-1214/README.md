# DeepSeek-V4.1-Flash-1214 encoding parity fixtures

This directory pins the prompt format and tokenizer contract of the 1214 release against the
release's own `encoding/encoding.py` and `tokenizer.json`.

- `chat_template.jinja` is the release template byte for byte
  (`sha256 fdcec095c496ddd4f7bf5272d906814a2f59c781a9a5075feefa6eae337b9910`).
- `tokenizer.json` is the release vocabulary with the vision marker written in the sanitized
  `«IMG»` spelling at added-token id 129264.
- `official/test_input_*.json`, `official/test_output_*.txt`, and `official/example*` are the
  release's `encoding/tests` and `inference/examples` vectors with the vision marker sanitized to
  `«IMG»`.
- `parity_cases.json` records the oracle prompt and token ids for those official cases plus the
  targeted edge cases. `tests/chatparse_test.cpp` renders each case through
  `ChatTemplate::apply`, tokenizes it through `Tokenizer::encode_prompt`, and compares it with the
  oracle. `«IMG»` in the stored prompt is the server's `<__media__>` marker in the engine render.
