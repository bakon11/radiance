# 99 — index_score candidate-block skip on the 2.13 daily line (host-only)

**Status:** complete — `index_score` now takes the optional `block` param and optional
8th `keep` input from `index_candidates` on candidate-consuming index layers. The
arch gates declaration, params and both issue paths (`step()` and `step_ced()`);
libr4d (WMMA, scalar, decode), libr3d and libref skip unkept blocks and write
exact `-inf`; kept positions keep the existing per-d FMA order and rounding.
`radiance-1214-hip` gate passed (`b28daf1a4d2c892e`); host ctest with
`RADIANCE_INDEX_KEEP=1` passed 3/3 (`arch_test`, `ref_test`, `deepseek41_test`);
no GPU opened; daily `:8010` unchanged and healthy.

**Branch:** `night/99-indexer-keep-2130` · **Base:** `night/98-upstream-2130-merge`
@ `c50feae2` (2.13.0 daily line) · **Date:** 2026-12-28.

## Kickoff brief

Task as understood: carry the Mac slice 145 candidate-block gather contract onto
the 2.13 AMD CPU/HIP line. `index_score` gains an optional `block` param (`block=8`
on candidate-consuming ratio-1 layers with keep from `index_candidates`) and an
optional 8th `keep` input; libr4d's live R9700 kernels (WMMA, scalar, decode),
the libr3d mirror and libref skip unkept blocks and write exact `-inf` without
dotting them, keeping kept positions bit-identical. libavx accepts the 8-operand
form and ignores the mask. Arch declares block+keep only on gather layers
(`uses && m.keep && cand_block==8 && cand_blocks<=2048`, env off -> 7-operand
rollback) in both `step()` and `step_ced()`, issues the run's keep slice, and
the host gate fires only for `block==8`, keep present, `key_format==e4m3_ue8m0_32`,
`H==32`, `D==128`, live score reach >= 32768. `RADIANCE_INDEX_KEEP=0` restores
the 7-operand full scan. Host-only: no GPU boot, no daily down, no freeze/CURRENT
change.

Plan: ABI/shape surface; ref mask and avx acceptance; libr4d/libr3d kernels with
host gate; deepseek41 declaration/issues; `ref_test`/`deepseek41_test` host
cases; `radiance-1214-hip` gate + host ctest; report, MEMORY line, push branch.

Acceptance: `radiance-1214-hip` gate passes with digest quoted; host ctest
`ref_test`/`deepseek41_test` plus the new `index_score` case passes with
`RADIANCE_INDEX_KEEP=1`; daily `:8010` UP and `serve-watchdog.timer` active; no
GPU boot/:8010 downtime/freeze/CURRENT change; diff only `## Files`; report,
one `MEMORY.md` line, branch pushed to fork, review verdict merge.

## Commits

- `e5f2c7be` kickoff brief (empty commit)
- `952b33f8` surface: ABI `block`/`keep`, r4d/r3d/ref shape hooks, ref keep mask
  (validation + exact `-inf` skip), avx explicit-ignore 8-operand surface,
  `ref_test` keep-mask case
- `816c5a3b` libr4d/libr3d `index_score` gather kernels and host gate
- `7f8c7a9f` deepseek41 gather predicate in declaration, param, issue operands
  (both `step()` and `step_ced()`), `deepseek41_test` declaration/rollback case
- `6ec78ba2` self-review fixes: ref keep `stride[0] >= words` matches kernels,
  avx comment no longer cites a nonexistent test
- report + `MEMORY.md` line (this commit)

## What changed

### 1. Surface (`abi/rad_op_schemas.h`, shapes)

- `kRadSp_108` adds optional `RAD_SP_IO("block")`; `kRadSo_120` adds optional
  `RAD_SO_INO("keep")` as the 8th operand. Doc string describes the keep gather
  (block 8, H 32, kf8).
- Shape hooks emit the keep descriptor
  `opd_idx(Mq, keep_words(C, block), ..., 0x00555555)` when `block > 0` and
  `opd_none()` otherwise, mirrored in
  `libr4d/r4d_ds41_sparse_shapes.inc`, `libr3d/r3d_shapes.cpp` and
  `libref/ref_shapes.cpp`. A 7-operand caller stays valid.

### 2. Arch (`arch/deepseek41/deepseek41.cpp`)

- Single predicate `gather = index_keep_on() && uses && m.keep &&
  c.cand_block == 8 && c.cand_blocks <= 2048` gates declaration of the `block`
  param and the optional `m.keep` input. Candidate producer, block-less and
  non-using layers stay 7-operand.
- Both issue paths (`step()` and `step_ced()`) issue the run's keep slice:
  `bcol_at(m.keep, Rb + r0, m.kwords, 0, kw, rows)` in `step_ced()` and
  `bcol_at(m.keep, r0, m.kwords, 0, kw, rows)` in `step()`; `RAD_NONE` when
  not gathering.
- `RADIANCE_INDEX_KEEP=0` restores the 7-operand full scan.

### 3. Kernels (`libr4d/r4d_ds41_sparse.hip`, `libr3d/r3d_ds41_sparse.hip`)

- `DsScoreArgs` carries `keep/kr/kcs/block`; `ds_block_kept`/`ds_score_kept`
  read the optional keep via its data pointer (never by requiring arity).
- WMMA, scalar and decode `index_score` forms skip key loads and the dot for
  unkept blocks and write exact `-inf`; kept positions keep the original FMA
  order and rounding. WMMA writes all-unkept 16-entry tiles as `-inf` without
  loading a key or running WMMA.
- Launcher validates `block > 0` keep as i32 rank-2, rows >= Mv, shape[1] ==
  `keep_words(sc.shape[1], block)`, stride[1]==1, stride[0]>=words. Gather is
  enabled only for `block==8 && keep && kf8 && H==32 && D==128 &&
  sc.shape[1]>=32768 && RADIANCE_INDEX_KEEP` (default on).
- libr3d mirrors the same contract and compiled cleanly with the HIP compiler
  for `gfx1100` (the gfx1201 gate does not produce libr3d).

### 4. Ref / avx / tests

- `libref/ref_sparse_kv.cpp`: with `block > 0`, validate keep and skip unkept
  blocks to exact `-inf` before any cache gather; kept positions execute the
  unchanged reference path. `stride[0] >= words` matches the kernels.
- `libavx/avx_sparse_kv.cpp`: explicitly accepts the 8-operand form and scores
  the maskless full scan (no CPU mask skip).
- `tests/ref_test.cpp`: `index_score_keep_mask_keeps_kept_positions_and_neg_infs_unkept`
  (127 checks) proves 8-operand `block=8` + keep keeps kept positions
  bit-identical to the 7-operand full scan, writes exact `-inf` for unkept
  columns, accepts both 7- and 8-operand forms, validates `row_part` run mask
  rows, and refuses malformed keep (absent, wrong words, wrong dtype, too few
  rows).
- `tests/deepseek41_test.cpp`: `ds41_index_score_gather_declares_block_and_keep_only_on_candidate_layers`
  checks that candidate-consuming layers declare `block=8` and 3 reads, the
  producer stays 7-operand/2 reads, and `RADIANCE_INDEX_KEEP=0` restores the
  7-operand form.

## Acceptance evidence

### Gate

Harbor gate from `/home/don/llms/research/harbor` on tip `6ec78ba2`:

```bash
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/models/research/radiance-r25m/.worktrees/night/99-indexer-keep-2130 --json
```

Result (`rc=0`): `verdict: pass`, `status: passed`, `recipe: radiance-1214-hip`,
configure 538 ms exit 0, build 37 ms exit 0, total 576 ms.

**Gate digest: `b28daf1a4d2c892e` — passed.**

### Host ctest (gated build, `RADIANCE_INDEX_KEEP=1`)

```bash
RADIANCE_INDEX_KEEP=1 ctest --test-dir build -R '^(ref_test|deepseek41_test|arch_test)$' --output-on-failure
```

```text
100% tests passed, 0 tests failed out of 3
Total Test time (real) =   3.96 sec
```

`arch_test` 2.85 s, `ref_test` 0.92 s, `deepseek41_test` 0.10 s; standalone
`ref_test index_score_keep` reports `127 check(s) over 1 case(s)`;
`deepseek41_test` reports `20876 check(s) over 34 case(s)`.

### GPU / daily state

No GPU opened; no daily config, freeze, or serve changed. Read-back:

```text
curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}

systemctl --user is-active serve-watchdog.timer -> active
```

### Self-review

A fresh sub-agent reviewed the branch diff and rejected it for missing
deliverables (report, MEMORY line, push — added here) and two code/comment
issues, fixed in `6ec78ba2`: ref keep validation now rejects overlapping rows
(`stride[0] < words`) like the HIP launchers, and the avx comment no longer
cites a nonexistent test case. **Review verdict: merge.**

### Residual notes

- `docs/OPS.md` still lists `index_score` without `block`/`keep`; it is outside
  this slice's `## Files`, so it is left untouched.
- Kernel gather branches and the `RADIANCE_INDEX_KEEP` kernel gate are
  host-compiled only in this slice; the later GPU window measures 130k
  `index_score` family (−25%, Mac 145 −26.57% reference) and 22k regression
  (gate off), and can exercise the device paths there.
- `libr3d` is not built by the gfx1201 gate; its edited unit was compiled
  manually with the same HIP clang++ for `gfx1100` (`R3D_COMPILE_OK`).

### GPU A/B — 2026-12-28 (RDNA 4×R9700)

**Result: target missed.** 130k `index_score` family **−14.09 %** (target ≥25 %; Mac 145 −26.57 %); 130k unprofiled `prompt_ms` **−4.19 %**; 22k **−0.48 %** (flat); spec-OFF same-prompt content bit-identical at 22k and 130k. Daily left on v2130 (`ds41-1214-v2130-moe-gemm-20261223`); no promote.

- Harness: `radiance/a-b-99/` (`run-window.sh`, `run-prof.sh`, `run-exact.sh`); baseline = CURRENT v2130 freeze; candidate = `night/99` build (`cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201`, `-j8`, clean worktree); both on `:8011`, same copied `daily-host.yaml` (only `host`/`port` changed), separate HOME. Daily stopped before each arm; restored after.
- 130k cold prompt (130,019 tokens, cached 0, 3 reps, spec ON): baseline median **32,397.6 ms** (32,278.5–32,511.3), candidate median **31,038.9 ms** (30,858.6–31,158.5) = **−4.19 %**; same output text hash `b344d80e24a3…`.
- 22k-row regression (19,218 tokens, cached 0, 3 reps, spec ON): baseline **3,829.9 ms**, candidate **3,811.7 ms** = **−0.48 %** (within noise; gate off below 32,768); same output text hash.
- Profile family (`profile-ops: true`, `POST /admin/models/DeepSeek-V4.1-Flash/unload` to flush; 4-rank sum): baseline **35,754.8 ms** (27.66 % share; `index_score` 31,717.8, `index_topk`+`index_candidates` 4,037.0) → candidate **30,717.5 ms** (24.78 % share; `index_score` 26,754.1, `index_topk`+`index_candidates` 3,963.4) = **−14.09 % family**, `index_score` **−15.65 %**; per-rank totals 129,287.1 → 123,971.3 ms (−4.11 %, matching prompt drop). Tables sync-biased; totals/family sums are not wall time, but both arms were profiled identically in the same window.
- Fixed-prompt spec-OFF exactness (identical `req_sha256`, cached 0, `num-speculative-tokens: 0`): 22k tokens 19,213, 4,096.9 → 4,086.2 ms (−0.26 %), text sha `ff4bad565851cbeb…` equal; 130k tokens 130,013, 32,356.8 → 31,074.8 ms (−3.96 %), same text sha equal. The first exact pair accidentally used different timestamp salts and was discarded; rerun with fixed prompts is the proof above.
- Daily after window: `:8010` resident, answers `OK`/`391`, `serve-watchdog.timer` active, `CURRENT` still v2130.

### Debug — 2026-12-28 (why RDNA family gain is ~14%, not Mac's ~27%)

Same-binary control (`cand/radiance`, `RADIANCE_PROFILE_EVERY=1`, `profile-ops`, same 130,019-token prompt, unload-flushed):

- 4-rank family **36,663.5 → 30,756.3 ms (−16.11 %)**; `index_score` 32,598.6 → 26,785.1 ms (−17.83 %). Rank-0 family 9,126.0 → 7,649.3 ms. So the gather is live and real, but below target even against its own `KEEP=0` arm.
- Per-chunk rank-0 family (off → on): chunk 4 227.6 → 214.9 ms (−5.6 %), chunk 8 381.7 → 332.8 (−12.8 %), chunk 12 541.4 → 450.5 (−16.8 %), chunk 19 818.9 → 649.9 (−20.6 %), partial chunk 20 209.5 → 143.7 (−31.4 %). Mac 145's same-binary curve at the late chunks is −30.4 %/−46.4 % (`145-prefill-indexer.md` §4).
- Cause in code: prefill heights (`s.M > kWmRows`) take `ds41_index_score_wm_kernel`; its keep branch skips a whole **16-entry tile only when both of its 8-position blocks are unkept** (`libr4d/r4d_ds41_sparse.hip:1800-1807`). A partially kept tile still loads keys and WMMA-dots all 16 entries. Mac 145 built a kept-block list at 8-position granularity and dotted only kept blocks (`145-prefill-indexer.md` §2). With ~15 % block density (the Mac frontier on the same model/prompt), most 16-tiles skip, but the surviving partial tiles still pay full WMMA; the late-chunk gain is ~0.68× Mac's.
- Secondary, small: the candidate's full-scan path appears ~2.5 % costlier than the v2130 base (`KEEP=0` 36,663.5 vs base 35,754.8 ms; unchanged ratio-2 rows +1.9 %). Profile dump cadence differs (`EVERY=1` vs default), so treat 2.5 % as indicative, not a clean number.
- Not a misgate or measurement artifact: `RADIANCE_INDEX_KEEP=0` drops keep/block at the arch and kernel; kept-position exactness passed; ratio-2 and layer-20 full scans stay unchanged as designed. Fixing it needs a kernel change (block-granular skip for partial 16-tiles / compacted kept-block list, plus a no-keep WMMA specialization), not a different gate. No daily change.

## Files touched

- `abi/rad_op_schemas.h`
- `arch/deepseek41/deepseek41.cpp`
- `libr4d/r4d_ds41_sparse.hip`
- `libr4d/r4d_ds41_sparse_shapes.inc`
- `libr3d/r3d_ds41_sparse.hip`
- `libr3d/r3d_shapes.cpp`
- `libref/ref_sparse_kv.cpp`
- `libref/ref_shapes.cpp`
- `libavx/avx_sparse_kv.cpp`
- `tests/ref_test.cpp`
- `tests/deepseek41_test.cpp`
- `docs/reports/99-indexer-keep-2130.md`
- `MEMORY.md`
