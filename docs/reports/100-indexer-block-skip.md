# 100 — index_score block-granular WMMA skip on 2.13 (99b, host-only)

**Status:** complete — the prefill `index_score` WMMA gather now builds a kept 8-entry
block plan for each 128-entry workgroup segment and runs WMMA over two kept blocks
per 16-entry tile, writing exact `-inf` for every unkept/past-reach column without
dotting it. Maskless rows dispatch to a compile-time no-keep instantiation with no
keep field reads or per-tile keep tests. The block plan is a pure host+device helper
in `libr4d/r4d_ds41_sparse.h`, proven by a new `ref_test` case (75 checks).
`radiance-1214-hip` gate passed (`93f434aa0c09610b`); host ctest 3/3 with
`RADIANCE_INDEX_KEEP=1`; no engine GPU boot, no `:8010` downtime.

**Branch:** `night/100-indexer-block-skip` · **Base:** `night/99-indexer-keep-2130`
@ `3cb9a4bb` · **Date:** 2026-12-28.

## Kickoff brief

Task as understood: slice 99's WMMA prefill gather skips a whole 16-entry tile
only when both of its 8-position blocks are unkept, so partially kept tiles still
load keys and run the full 16-column WMMA dot. This slice (the 99b kernel-only fix
on the 99 tip) compacts each row wave's 128-entry (`kIwEB`, 16 x 8) segment to
the ordered list of kept 8-entry blocks from the keep mask and reach, runs WMMA
over two kept blocks per 16-entry tile mapping tile columns back to the original
score positions, writes exact `-inf` for every unkept column including past reach
without dotting it, and handles odd kept-block counts (dummy second block),
partial segment ends and non-8/16-aligned reach. Kept positions keep the existing
WMMA per-d summation order, bf16 roundings, relu x weight and head-order sum
(bits identical to the 99 WMMA result). The WMMA kernel also splits on a
compile-time keep flag: maskless rows (ratio-2/layer-20 and
`RADIANCE_INDEX_KEEP=0`) take a no-keep instantiation with no per-tile keep
test/field reads and unchanged bits; gather rows dispatch to the compaction
instantiation. The kept-block plan is factored into a small pure host+device
helper in `libr4d/r4d_ds41_sparse.h` used by the kernel, with a host unit case in
`tests/ref_test.cpp`. No schema/param/operand/arch/libref/libr3d/libavx/shape
changes.

Plan: kickoff commit; add the block-plan helper and `ref_test` case; rewrite the
WMMA kernel for block-plan gather plus the compile-time keep/no-keep split and
dispatch; run the `radiance-1214-hip` gate and host ctest with
`RADIANCE_INDEX_KEEP=1`; verify daily `:8010` and watchdog; self-review; write
report, one `MEMORY.md` line, push branch to fork.

Acceptance: `radiance-1214-hip` gate passes on the final tip with digest quoted;
host ctest from the gated build passes `ref_test`, `deepseek41_test`, `arch_test`
plus the new block-plan case; the new case runs with `RADIANCE_INDEX_KEEP=1` and
proves all-kept/all-unkept, alternating masks making every 16-tile partial, odd
kept-block counts, a full 128-entry/16-block segment, and a partial reach with
ordering/count/mapped original positions matching the mask; gate build compiles
the WMMA and scalar paths; no new schema/ABI; no GPU boot, no `:8010` downtime,
no freeze/CURRENT change; diff only `## Files`; report, one `MEMORY.md` line,
branch pushed to fork, review verdict merge. Performance is out of this host-only
slice; the next GPU window measures the same-binary 130k `index_score` family
(target >=25% from the 99 tip's -16.11%, Mac 145 -26.57% reference), 130k
prompt, 22k flat regression, and spec-OFF exactness; park if family gain < 20%.

## Commits

- `6b8e4b37` kickoff brief (empty commit)
- `482d4c59` pure block-8 keep-plan helper in `libr4d/r4d_ds41_sparse.h` and
  `ref_test` block-plan host case
- `24af4851` WMMA block-granular gather and compile-time keep/no-keep
  specialization with dispatch
- report + `MEMORY.md` line (this commit)

## What changed

### 1. Pure block plan (`libr4d/r4d_ds41_sparse.h`)

- `r4d_ds41_keep_plan8(keep_row, word_stride, b0, n_entries, out_pos)` is
  `static inline` with `__host__ __device__` under HIP and plain host otherwise
  (valid inside `r4d_plugin.h`'s `extern "C"`). It reads the 16 keep bits of a
  segment from one mask word at bit offset `b0 % 32` (`b0 = jb / 8` is a multiple
  of 16), clamps `n_entries` to `0..128`, and writes the ascending original
  segment-relative entry offsets (`block * 8`) of kept blocks whose first entry
  is before `n_entries`. A block straddling a partial reach/segment end is listed
  so the kernel dots its in-reach entries and writes `-inf` for the rest.

### 2. WMMA kernel (`libr4d/r4d_ds41_sparse.hip`)

- Template is now `ds41_index_score_wm_kernel<HT, KF8, KEEP>`.
- `KEEP=true` (the existing gather gate: `block==8 && keep && kf8 && H==32 &&
  D==128 && C>=32768 && RADIANCE_INDEX_KEEP`): pre-writes the whole segment
  `[jb, jend)` to exact `-inf`, computes `lim = min(reach, jend)` and the plan
  via the helper, then iterates `k += 2` kept blocks. Each 16-entry tile maps
  lane column `c = lane & 15` to plan block `k + (c >> 3)` at entry
  `jb + plan[...] + (c & 7)` (or `j = -1` for an odd-count dummy second block),
  loads the key only when `0 <= j < lim`, runs the same 8-step WMMA and head
  reduction, and stores only `hf == 1` lanes at `0 <= j < lim`; unkept and
  past-reach columns remain `-inf` and are never keyed or stored.
- `KEEP=false`: the original 16-entry tile loop with no `a.keep` / `a.block`
  field reads, no per-tile keep test and no `ds_score_kept` call; all maskless
  bits are unchanged. `RADIANCE_INDEX_KEEP=0` still takes the same 7-operand
  maskless path.
- Dispatch sends `s.keep != nullptr` to the `KEEP=true` instantiation and all
  maskless rows (ratio-2/layer-20 and `KEEP=0`) to `KEEP=false`.
- Scalar/decode `index_score`, `libr3d`, `libref`, `libavx`, schemas, shape
  hooks and `arch/deepseek41` are untouched.

### 3. Host test (`tests/ref_test.cpp`)

- Includes `../libr4d/r4d_ds41_sparse.h` and adds
  `TEST(index_score_block_plan_maps_kept_blocks_in_order)` (75 checks): all-kept
  and all-unkept masks, alternating `0x5555`/`0xaaaa` masks making every
  16-entry tile partial, sparse odd kept-block counts, full 128-entry/16-block
  ordering, partial reach/segment ends not aligned to 8/16 (83-, 21-, 1-, 45-,
  40-entry cases), clamping and null mask, mask word offset (`b0=16`, `b0=32`)
  and row word stride.

## Acceptance evidence

### Gate

Harbor gate from `/home/don/llms/research/harbor` on code tip `24af4851`:

```bash
GIT_TERMINAL_PROMPT=0 bun workflow/src/cli.ts gate radiance-1214-hip \
  --repo /home/don/llms/models/research/radiance-r25m/.worktrees/night/100-indexer-block-skip --json
```

Result (`rc=0`): `verdict: pass`, `status: passed`, `recipe: radiance-1214-hip`,
configure 927 ms exit 0, build 13,031 ms exit 0, total 13,959 ms.

**Gate digest: `93f434aa0c09610b` — passed.**

### Host ctest (gated build, `RADIANCE_INDEX_KEEP=1`)

```bash
RADIANCE_INDEX_KEEP=1 ctest --test-dir build -R '^(ref_test|deepseek41_test|arch_test)$' --output-on-failure
```

```text
100% tests passed, 0 tests failed out of 3
Total Test time (real) =   3.82 sec
```

Standalone cases:

```text
RADIANCE_INDEX_KEEP=1 ./build/tests/ref_test index_score_block_plan
ok   index_score_block_plan_maps_kept_blocks_in_order
75 check(s) over 1 case(s) in 0.00 s, 0.03 s of CPU

RADIANCE_INDEX_KEEP=1 ./build/tests/ref_test index_score_keep
ok   index_score_keep_mask_keeps_kept_positions_and_neg_infs_unkept
127 check(s) over 1 case(s) in 0.00 s, 0.04 s of CPU
```

`arch_test` 2.70 s, `ref_test` 0.93 s, `deepseek41_test` 0.11 s.

### GPU / daily state

No engine GPU boot; no daily config, freeze, or serve changed. Read-back:

```text
curl -sf -m 5 http://127.0.0.1:8010/health
{"status":"ok","models":{"DeepSeek-V4.1-Flash":"resident"}}

systemctl --user is-active serve-watchdog.timer -> active
```

## GPU A/B — 2026-12-28 (`a-b-100`, 09:41–09:56)

Window on :8011 owned by `a-b-100/run-all100.sh` (daily down once, restored
09:56:22; same `arm.yaml` as 99; 3 cold reps, salted prompts, `cache=0`).
Baseline is the daily freeze `ds41-1214-v2130-moe-gemm-20261223`; candidate is
`cand/radiance` built from `night/100-indexer-block-skip` `a984ebd8`
(sha256 `b06288a274bdc2d3…`).

| prompt | base ×3 median | cand100 ×3 median | delta |
|---|---:|---:|---:|
| 22k (`19218` tok) | 3841.5 ms | 3814.7 ms | **−0.70%** |
| 130k (`130019` tok) | 32488.3 ms | 30501.4 ms | **−6.12%** (−1987 ms) |

Spec-off fixed-prompt exactness (`arm-exact.yaml`, no timestamp salt):
22k/130k `req_sha256` and `text_sha256` are identical across base and cand
(`ff4bad565851cbeb…`; `19213`/`130013` tok, 16 completion tokens). Prompt time
130k base 32384.2 → cand 30528.7 ms (−5.73%); 22k 4084.8 → 4092.2 ms (+0.18%,
noise).

Same-binary profiles (`arm-prof.yaml`, `RADIANCE_PROFILE_EVERY=1`, cold 130k
prefill, one request; 4 ranks summed; unload-flushed):

| | KEEP=0 | KEEP=1 (default) | delta |
|---|---:|---:|---:|
| `index_score` | 31745.5 ms | 24388.1 ms | **−23.18%** |
| family (`score+topk+candidates`) | 35782.9 ms | 28386.8 ms | **−20.67%** |
| family share | 27.60% | 23.28% | −4.32 pp |
| all-op table total | 129638.0 ms | 121959.2 ms | −5.92% |

So the block-plan path lifts the 99 same-binary family gain from **−16.11%**
to **−20.67%** (+4.56 pp) and the 130k end-to-end prompt from 99's −4.19% to
**−6.12%**. The no-keep specialization restores the 99 off-arm overhead:
`KEEP=0` family 35782.9 ms vs base 35754.8 ms (+0.08%, noise; 99 off was
36663.5 ms). The ≥25% family target is still missed by 4.33 pp (above the 20%
park floor); 22k is flat, exactness holds, and the 130k e2e prompt clears the
~5% daily bar. Candidate is eligible for the daily gauntlet; no freeze or
CURRENT change yet.

## check-12 + daily promotion — 2026-12-28

`check-12` window (`a-b-100/task12-window.sh`, :8011, 13:57–14:04): exact GSM8K
task-12 prompt (92 tokens) on base v2130 and cand100, spec-OFF and spec-ON.
Base and cand are bit-identical in both modes: spec-OFF text_sha256
`eb5e7bc93aa614ed…` both (512 completion tokens, same tail); spec-ON
`7d02bdd01164666e…` both (447 tokens, finish stop, ends `#### 12`). So the
gauntlet's 195 vs old 196 GSM delta is current-base drift, not a candidate
regression: current base also answers 12 to task 12; the old a-b-98 detail was
13. Candidate quality is unchanged relative to the current incumbent.

Promoted to daily after the check:
- Freeze `ds41-1214-v2130-indexer-block-20261228` (binary sha256
  `b06288a274bdc2d39d3d330719038cc7f1f1e26028e565766c905374fa37e57c`,
  26,398,456 B; `home/` from same build; `daily-host.yaml` identical to v2130;
  MANIFEST + PROVENANCE written; source tip `27c8a3a4`, binary built at `a984ebd8`).
- `CURRENT` → `ds41-1214-v2130-indexer-block-20261228`; rollback
  `ds41-1214-v2130-moe-gemm-20261223`.
- Live check 14:07:02: READY in 31 s; `:8010` health ok/resident; answer check
  OK/391 PASS; keyless `/v1/models` 200; `system_fingerprint radiance-2.13.0`;
  pid exe from the new freeze; `oom_score_adj -900`; `serve-watchdog.timer`
  active/enabled; dmesg resets 8 (unchanged). No GPU reset, no re-run of the
  gauntlet; gauntlet artifacts remain in `a-b-100/gauntlet/`.

## Self-review

A fresh sub-agent reviewed the branch diff and returned **verdict: merge** with no
blocking findings. It additionally checked the generated `KEEP=false` disassembly
(no keep-pointer or block-field loads), and ran a scratch device harness (no repo
edits) on gfx1201 comparing `RADIANCE_INDEX_KEEP=1` vs `=0` across all-kept,
all-unkept, alternating, odd-sparse, partial-reach and partial-segment rows:
637,602 kept positions bit-identical, 1,197,910 unkept/past-reach positions exact
`-inf` (`0xff800000`), 0 mismatches. Non-blocking notes: only `<2,true,true>` is
reachable among the `KEEP=true` instantiations (the generic dispatch keeps the
others harmless), and the keep-path `-inf` prefill/overwrite ordering relies on
same-wave in-order issue (validated by the harness). **Review verdict: merge.**

## Residual notes

- Performance is deferred to the next GPU window: same-binary 130k
  `index_score` family target >=25% from the 99 tip's -16.11% (Mac 145 -26.57%
  reference), 130k prompt, 22k flat regression, spec-OFF exactness; park if the
  family gain stays below 20%.
- No schema/ABI/param/operand changes; `libr4d` gfx1201 gate compiles the WMMA
  and scalar paths.

## Files touched

- `libr4d/r4d_ds41_sparse.hip`
- `libr4d/r4d_ds41_sparse.h`
- `tests/ref_test.cpp`
- `docs/reports/100-indexer-block-skip.md`
- `MEMORY.md`
