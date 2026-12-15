# 33 — 1214 conversion ready

**Kickoff brief**

Task as understood: verify the complete 48-shard official DeepSeek-V4.1-Flash-1214
safetensors release (510.3 GB) and its hashes, confirm `config.json` and
`tokenizer.json` are byte-identical to 1017 and the release `encoding/test_encoding.py`
passes 47/47, then run `rad-convert --plan-only`, the full stock conversion to
`/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad`, and
`rad-info -v`. The 2.9 hybrid daily on `:8010` must remain `ds41-29hybrid-20261214`
and healthy, with no promotion or `CURRENT` change.

Plan:

1. Verify 48/48 shard sha256 values against the Hugging Face release tree metadata;
   check config/tokenizer byte parity with the 1017 source and run the official
   encoding tests.
2. Run plan-only conversion with the prepared recipe, imatrix, Engram tables and
   full source map; record weight count and GiB.
3. Stop `serve-watchdog.timer`, stop the daily, run the full conversion (memory
   window), run `rad-info -v`, record binary/input hashes.
4. Restore `ds41-29hybrid-20261214` on `:8010`, re-enable/verify the watchdog timer,
   verify health, and commit the report.

Acceptance: this report quotes 48/48 verification, plan-only output, full
`rad-convert` exit status, output size and `rad-info`, names the exact `.rad`
path, records binary/input hashes, and `:8010` remains on
`ds41-29hybrid-20261214` with a passing health check.

## Completed by slice 33b

Slice 33's CPU conversion was killed at its 570 s timeout after writing the `.rad.part` and a
journal with 4 DONE large weights. Slice 33b resumed that partial on GPU (`--resume`,
`--gpus 0,1,2,3`, no `--cpu`), exited 0, sealed and renamed the container to
`/home/don/llms/models/rad/deepseek/iq2/ds41-1214-iq2xxs-iq3xxs36-39.rad`, ran `rad-info -v`, and
restored the `ds41-29hybrid-20261214` daily with the watchdog active. Full command, hashes,
counts, and restore evidence are in `docs/reports/33b-1214-convert-gpu.md`.
