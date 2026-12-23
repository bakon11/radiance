# MEMORY.md

- 2026-12-23 · harbor-abl · slice 96: the CED prefill split is entirely self-contained in `arch/deepseek41/deepseek41.cpp` (10 hunks from night/92 minus the `kv_fmt` `rad_kv_group_replicated` hunk); `RADIANCE_DS41_CED=0` is the A/B control and is a measurement-branch-only instrument that must be removed before the upstream PR, and the split only engages for single-sequence prefill `n_tok > 1024` with `n_out <= 1` when the attention world covers every rank.
