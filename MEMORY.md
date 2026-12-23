# MEMORY.md

- 2026-12-23 · harbor-abl · `--prefill-staging` in core/config.cpp needs a legal value in tests/config_test.cpp's legal_values() or every_listed_option_parses_and_is_reported_as_given fails; the daily line fixed this separately in 4ccf36c8, and slice 95 carries the same one-line entry although its Files list omitted tests/config_test.cpp.
