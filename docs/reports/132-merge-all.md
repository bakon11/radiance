# 132 — one main: merge Metal chain + daily-line + prefix-KV docs

Branch `night/132-merge-all` from `main` (`715e169d`). 2026-12-30, after slices 131 and 130
finished and the Mac `:8000` daily was back up (DeepSeek-V4.1-Flash, `radiance`).

## Merged

- `night/131-mistral-metal-next` (`33d12950`): Mistral Metal chain 119–127 (rows, fusion, verify),
  DeepSeek Metal indexer 128 (opt-in), 131 `gdp_chunk` row split + moe v-form TG32
  (warm 887.0 / 909.1 prefill; decode 45.05 / 29.64).
- `night/130-amd-ar-fusion-dailybase` (`334a15fd`): daily-line `night/115` (CED chunk 12288 + pool
  80000, index score 1.277x) + slice 129/130 TP4 `all_reduce` fusion (PARK).
- `docs/p1.6-prefix-kv-sharing` (docs-only, P1.6 prefix-KV proposal).

`night/132-prefix-kv-layer1` (a separate active slice task branch, 919736ae) was left alone.

## Conflicts (130 merge only; 131 and docs merged clean)

5 files: `abi/rad_op_schemas.h`, `arch/deepseek41/deepseek41.cpp`,
`libr4d/r4d_ggml_wmma.hip`, `libref/ref_sparse_kv.cpp`, `tests/arch_test.cpp`.

- `ref_index_score`: took 130's version (per-run keep rows, `a->t` null guard, keep shape check)
  because the merged caller slices `keep` per `index_runs()` row run.
- `deepseek41.cpp`: kept main's newer comments/calls; took 130's `(g.world == 4 && g.wire_exact)`
  `ar_pcn_f` condition; took 130's `bcol_at(m.keep, Rb + r0, …, rows)` per-run keep slice
  (same as the i_cand/i_topk lines below it).
- `r4d_ggml_wmma.hip`: took 130's `if (kGwSa) {` guard.
- `arch_test.cpp`: one `flux2` include, main's position.
- Build caught a duplicate `index_keep_on()` (both sides added the same helper) — removed the
  second definition in a follow-up commit `ebe8be77`.

## Verification (local AMD box, compile only; :8010 stayed up)

- `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201` →
  configure rc 0; `cmake --build build -j8` → rc 0 (511/512 links, no errors).
- Host tests (built binaries, `RADIANCE_HOME=build/radiance_home`): `ref_test` rc 0,
  `arch_test` rc 0 (423,247 checks / 386 cases), `deepseek41_test` rc 0 (170,279 checks / 39 cases).
- Mac build: `MAC_SRC=ai/src/radiance-merge132 bash scripts/mac/mac-build.sh` → rc 0, no errors;
  `~/ai/src/radiance-merge132/build/bin/radiance` + `architectures/mistrallarge5.so` built; daily
  `:8000` stayed up (HTTP 200) through the compile.

## Docs (same branch)

- New `docs/MISTRAL-METAL.md`: model download (`StillDeadcode/mistral-5-nano-uncensored-iq8r-rtn`,
  55.15 GiB `.rad`), clone/build, `deploy/mac/mistral5-nano.yaml`, serve, quality 4/4, profile
  map, kernel/row locations, MSL pitfalls, M5 Max notes, next levers.
- New `scripts/mac/serve-mistral.sh` (port-substitution wrapper for the Mistral yaml).
- `docs/MAC-METAL.md`, `docs/AGENT-CONTRIBUTING.md`, `README.md`: branch `mac/metal` → `main`,
  Mistral pointers.

## State

- AMD `:8010` up (never taken down); Mac `:8000` Daily up; Mac build `:8020` not started here.
- Push: `night/132-merge-all` to GitHub fork; main updated to this tip.
