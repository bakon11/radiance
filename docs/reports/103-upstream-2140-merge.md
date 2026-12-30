# 103 — Merge upstream Radiance v2.14.0 onto the AMD daily line

**Status:** complete — upstream `v2.14.0` (`9de96b5f`) merged into the daily line
(`night/102-prefill-span` `6a406d60`) at `d51f8a85`; all 19 content conflicts resolved
keeping both sides; auto-merged files audited; `radiance-1214-hip` gate passed
(`9bd31d837dac877a`); host tests 31/31 passed; no GPU opened. **No merge;** branch pushed
to `fork` as `night/103-upstream-2140`.

**Merge commit:** `d51f8a85` (parents `e33e8295` kickoff "tasks: open 103 merge upstream
v2.14.0 onto the AMD daily line" on `6a406d60`, and `9de96b5f` `v2.14.0`)
**Branch:** `night/103-upstream-2140`
**Base:** `night/102-prefill-span` @ `6a406d60` (v2.13.0 + 229 daily commits)
**Date:** 2026-12-28.

## Merge

- Upstream release delta `v2.13.0..v2.14.0` (`fdf733d9..9de96b5f`, tag object
  `604a82af`, commit `9de96b5f`): `1009 files changed, 84720 insertions(+), 22899 deletions(-)`.
- Dry `git merge-tree --write-tree night/102-prefill-span v2.14.0` → tree `7d12457660512d9baa33b8a5e497e9d9ca2c9dac`
  with exactly **19 content conflicts** (listed below).
- `git merge --no-ff v2.14.0` in the worktree: same 19 conflicts. Resolved and committed
  as `d51f8a85` with parents `e33e8295` and `9de96b5f` (`v2.14.0` and `6a406d60` both ancestors of `HEAD`).
- `git merge-base night/102-prefill-span v2.14.0` = `fdf733d9` (`v2.13.0`).

## Conflict table (stage 1 = base `fdf733d9`, stage 2 = daily `6a406d60`, stage 3 = upstream `9de96b5f`, resolved = merge blob)

| File | stage 1 | stage 2 | stage 3 | resolved |
|---|---|---|---|---|
| `abi/rad_op_schemas.h` | `2440faafc1` | `c69c5a2ba5` | `869dbea899` | `91bd962f6f` |
| `arch/deepseek41/deepseek41.cpp` | `94684f5746` | `3ad17f8181` | `e0af002e42` | `02faee08db` |
| `core/rad_core.h` | `0cdb82c2c5` | `7e54fc5704` | `dfb37e7cbf` | `dfb37e7cbf` |
| `core/server/oai.cpp` | `b7b8c0e19b` | `81940bc2b2` | `a454ae8c22` | `da415ad45c` |
| `core/text/chat.cpp` | `361851a755` | `684f2a6b4f` | `010cbe47ab` | `bae463d60f` |
| `core/text/tokenizer.cpp` | `ea3a987b42` | `9492cc900b` | `c71e145bd9` | `e78cbb6e69` |
| `libr3d/r3d_ds41_sparse.hip` | `67ecb4f576` | `eb1bbbd658` | `5034ab7db5` | `891202c7f4` |
| `libr3d/r3d_shapes.cpp` | `9168cc571e` | `a1dedfb4bc` | `39e4eeaa11` | `759d19c0ce` |
| `libr4d/r4d_ds41_ggml.hip` | `b2d75cbf84` | `0e41d65b02` | `7b21d0719d` | `a2fb8134e8` |
| `libr4d/r4d_ds41_sparse.hip` | `e6a336a627` | `b159cc78cf` | `56c1f7f627` | `0ca6df573d` |
| `libr4d/r4d_ds41_sparse_shapes.inc` | `9d720bc28c` | `9c267609bd` | `16234924a6` | `1a30cf283b` |
| `libr4d/r4d_ggml_wmma.hip` | `09c79cb970` | `2b5c0306ec` | `fa6e13c8a9` | `f223c63c3a` |
| `libr4d/r4d_moe_mxfp4.hip` | `5dfedb71fc` | `4292e3e132` | `03f0e4a76b` | `03f0e4a76b` |
| `libref/ref_shapes.cpp` | `f903759260` | `dedcdf1617` | `592231a228` | `0338120884` |
| `libref/ref_sparse_kv.cpp` | `fa612297c1` | `56f7f6a01b` | `156375d84a` | `68d43891fa` |
| `tests/chatparse_test.cpp` | `b1ea86f5eb` | `ef03d0ff13` | `43ff004499` | `acf414babb` |
| `tests/config_test.cpp` | `a39b29601d` | `db6b743e59` | `3f9be5d378` | `2940065ac4` |
| `tests/deepseek41_test.cpp` | `e3691e50bc` | `bc318bd7d3` | `b74b986031` | `8554ad8a54` |
| `tests/tokenizer_test.cpp` | `fcbec65346` | `a2a13f9343` | `4bcbdd6c5a` | `fcba4bd904` |

Note `core/rad_core.h` and `libr4d/r4d_moe_mxfp4.hip` resolve to the upstream blob: the
daily-side hunks there were comment/whitespace only (a reworded `--prefill-staging`
comment; one removed blank line).

## Resolutions

### `arch/deepseek41/deepseek41.cpp` (19 hunks — upstream unified `step()`/`step_ced()`)

Upstream 2.14 folded the CED two-pass prefill split into `step()` (the daily's separate
`step_ced()` is gone: one `for (int pass = 0, np = ced ? 2 : 1; pass < np; ++pass)` loop
with `band = ced && pass == 1`, `li_begin/li_end`, `kvonly`, and GLP `steer`/`cv_cn`/
`fin_redo` handled inside it). All 19 hunks are comment rewrites, the merged CED helpers,
or the unified body; the file was rebuilt from upstream's `v2.14.0` blob with the daily
features re-applied:

- **CED config knobs kept** (`Cfg.ced_replay`, `ced_band_rows`, `ced_force` + `read_cfg`
  keys `attention.ced_replay` (default 1), `attention.ced_band_rows`,
  `attention.ced_force`, and the `RADIANCE_DS41_CED=0` A/B env):
  ```cpp
  const bool ok = ced_shape_gate(m.c, &cut);
  m.ced_cut = ok ? cut : -1;
  /* Every rank must participate in attention so collective order and payloads match. */
  m.ced = m.ced && m.ced_cut > 0 && m.aw == m.g.world;
  /* One line, so an A/B that reads flat can say whether the split engaged at all. */
  std::fprintf(stderr, "radiance: deepseek41: ced=%d cut=%d n_layer=%lld kv_max=%lld\n",
               (int)m.ced, m.ced_cut, (long long)m.c.n_layer, (long long)cut);
  ```
  (`m.ced = m.c.ced_replay != 0;` set first.)
- **`ced_band_geom` keeps the daily override/`band_min`**:
  ```cpp
  b.band_min = std::max<int64_t>(window + spec, (n_layers - cut) * window + spec);
  b.band_rows = override_rows > b.band_min ? override_rows : b.band_min;
  ```
  and `ced_split_gate` passes `m.c.ced_band_rows`, with the daily's `ced_force` escape:
  ```cpp
  (bg.R0c >= bg.band_rows || m.c.ced_force > 0) && bg.R0c >= bg.ced_tail &&
  ```
- **slice 99 index_score block/keep gate kept** (`index_keep_on()` helper, the same
  predicate in `layer()` and in `step()`'s `i_score`/`i_topk` issue sites):
  ```cpp
  const bool gather = index_keep_on() && uses && m.keep && c.cand_block == 8 &&
                      c.cand_blocks <= 2048;
  ...
  if (gather) ps.push_back(RAD_INT("block", c.cand_block));
  const rad_op h = gather
      ? op(b, "index_score", ps, {}, { m.iq, m.iw, m.keep }, { m.score })
      : op(b, "index_score", ps, {}, { m.iq, m.iw }, { m.score });
  ```
  and in `step()`: `cand_gather ? bcol_at(m.keep, Rb + r0, m.kwords, 0, kw, rows) : RAD_NONE`
  on the `i_runs` and `i_topk` issues (`i_cand` still always writes/reads the mask).
- **daily `full_group` replicated KV groups kept** (0eee7585):
  ```cpp
  const rad_kvgroup g = rad_decl_kv_group(b, m.nm.f(fmt, (long long)r), &d);
  if (!g) return 0;
  if (m.aw == m.g.world && rad_kv_group_replicated(b, g) < 0) return 0;
  return g;
  ```
- **Superseded on the daily side:** `step_ced()` itself, its `ced_prefill_dispatch`
  `n_tok > 1024` router, the 98 GLP mirror (`cv_attn`/`cv_fold`/`fin_redo` now issued by
  upstream's unified loop), `ced_cu`/`ced_used` without `RAD_BUF_PERSIST` (upstream adds
  it), and the cut-layer `cv_cn` suppression (upstream's `need_col_a` handles the cut
  layer's unfused collapse). Note upstream's `ced_split_gate` requires
  `!batch->control_vector`: a GLP-steered prefill runs the full path (correct, no split) —
  the daily's CED+GLP mix is superseded by that stricter gate.

### `core/rad_core.h` (1 hunk, comment only)
Took upstream's `--prefill-staging` comment (documents the flag); resolved blob == stage 3.

### `abi/rad_op_schemas.h` (1 hunk, `index_score` doc string)
Both the daily's `block`/keep gather sentence and upstream's keep sentence describe the same
surface; merged into one row:
```cpp
"With `block` and keep (index_candidates' bits over blocks of `block`, the score's rows), a
 position outside it scores -inf and its key is not read; the gather form scores only the
 kept blocks (same bits for every kept position; block 8, H 32, kf8)."
```

### shapes — `libref/ref_shapes.cpp`, `libr3d/r3d_shapes.cpp`, `libr4d/r4d_ds41_sparse_shapes.inc`
Keep operand descriptor takes upstream's `{M, keep_words(C, block)}` with `idx_max 0x7fffffff`
in all three (identical across libref/r3d/r4d; the daily's `{Mq, ...}` / const `0x00555555`
pattern is dropped):
```cpp
opd_idx(M, 0x7fffffff, -1, 0, keep_words(C, block))      /* r3d, behind block > 0 */
opd_idx(M, keep_words(C, block), 0x7fffffff)             /* r4d inc */
o.idx({ M, ref_keep_words(C, block) }, 0x7fffffff)       /* libref */
```

### `libref/ref_sparse_kv.cpp` (2 hunks — shape checks + score loop)
Upstream's stricter shape checks (`bt.shape[0] < S`, `cu` bounds/non-decreasing, capped
`row0 = part > Mq / M + 1 ? Mq : part * M`) plus the daily's stricter keep validation
(required when `block > 0`, i32, `laststride == 1`, `stride[0] >= words`, `Mv` rows):
```cpp
if (block > 0) {
    const int64_t words = ref_keep_words(C, block);
    if (!keep || keep->dtype != RAD_I32 || keep->rank != 2 || keep->shape[0] < Mv ||
        keep->shape[1] != words || laststride(keep) != 1 || keep->stride[0] < words)
        return RAD_E_SHAPE;
} else if (keep) {
    return RAD_E_SHAPE;
}
```
and upstream's loop with the daily's `keep` name:
```cpp
const bool in = !keep || ((uint32_t)ld_int(keep->dtype, keep->data,
                        rowoff(keep, i, keep->shape[1]) +
                        j / block / 32 * laststride(keep)) >> (j / block % 32) & 1u);
if (in && j < reach && col < bt.shape[1]) {
```

### `libr4d/r4d_ds41_sparse_shapes.inc` / `libr3d/r3d_shapes.cpp` — see shapes above.

### `libr3d/r3d_ds41_sparse.hip` (2 hunks — auto-merge duplicated `DsScoreArgs` fields)
The auto-merge left `keep`/`kr`/`block` twice in `DsScoreArgs` and both `ds_kept` (upstream)
and `ds_block_kept`/`ds_score_kept` (daily) helpers; resolved by keeping **upstream's
generalized `ds_kept`** (block 8 shift or any `block`) and dropping the daily helpers, with
the daily's stricter keep validation (required with `block`, i32, `stride[1]==1`,
`stride[0] >= words`, any `block` size) and upstream's `seq`/`row_part` (`Mv`) kernel:
```cpp
if (block > 0) {
    const long long words = keep_words(sc.shape[1], block);
    if (block > INT_MAX || !keep || keep->dtype != RAD_I32 || keep->rank != 2 ||
        keep->shape[0] < Mv || keep->shape[1] != words || keep->stride[1] != 1 ||
        keep->stride[0] < words)
        return R3D_NO(RAD_E_SHAPE);
} else if (keep) {
    return R3D_NO(RAD_E_SHAPE);
}
...
s.keep = keep ? (const int*)keep->data : nullptr;
s.kr = keep ? (long)keep->stride[0] : 0;
s.block = keep ? (int)block : 1;
```
and `if (j < a.C && j < reach && ds_kept(a, m, j)) {` in the scoring loop. Daily's
`index_keep_on()`/`gather` local dropped (the skip is now unconditional for any keep; the
env knob still gates the arch declaration).

### `libr4d/r4d_ds41_sparse.hip` (5 hunks — slice 100 KEEP kernel vs upstream keep/row_part)
Upstream 2.14 rewrote `index_score`'s decode kernel (row_part `Mv`/`seq`, keep via
`ds_kept`, chained address-space scalar `q`/`w` loads), the scalar kernel (`ds_kept`), the
WMMA kernel's keep skip (`ballot` tile skip + `ds_kept`), `ds_xor16` (`permlanex16 … true,false`),
the top-K split (`kDsMergeCh`, `cand2`/`cnt2`, STAGE 3) and the decode dispatch
(`s.S >= 1 && s.M <= 8 && s.C <= 65535 * 64`). Daily 2.14 deltas kept:
- **slice 100 block-granular WMMA gather + KEEP template** kept intact:
  ```cpp
  template <int HT, bool KF8, bool KEEP>
  __global__ __launch_bounds__(256) void ds41_index_score_wm_kernel(DsScoreArgs a) {
  ...
    if constexpr (KEEP) {
        /* Block-granular gather: write the segment -inf, then compact kept blocks two to a tile. */
        ...
        const int nk = r4d_ds41_keep_plan8((const unsigned int*)(a.keep + m * a.kr),
                                           (int)a.kcs, (int)(jb / 8), (int)(lim - jb), plan);
  ```
  and its dispatch (`keep_on` = `s.keep && s.block == 8`; all 8 KEEP/non-KEEP
  instantiations of `ds41_index_score_wm_kernel<1|2, true|false, true|false>`).
- The **no-KEEP** instantiation got upstream's per-tile keep skip so any non-block-8 keep
  (or block-8 keep with the env off) is still masked exactly:
  ```cpp
  if (a.keep && !__builtin_amdgcn_ballot_w32(j < jend && j < reach && ds_kept(a, m, j))) {
      if (hf == 1 && j < jend) srow[j * a.scs] = -kDsInf;
      continue;
  }
  if (j < jend && j < reach && ds_kept(a, m, j)) {
  ```
- `DsScoreArgs`: kept the daily's `kr, kcs, block` fields (single set; auto-merge had
  duplicated them in the r3d file only), `s.keep/s.kr/s.kcs/s.block` set from `keep`
  whenever the tensor is given (upstream's generalized validation folded into the daily's
  `if (block > 0)` block + `else if (keep) RAD_E_SHAPE`), not gated on `gather`.
- `index_score_body`: the daily's old `gather` gating (block 8/H32/kf8/width≥32768) is
  replaced by keep-for-any-block (upstream), except the WMMA KEEP template still only for
  `block == 8`; the daily `index_keep_on()` local dropped (arch emission gates it).

### `libr4d/r4d_ds41_ggml.hip` (1 hunk — `GgTiledArgs`)
Upstream moved `GgTiledArgs` to the top of the file (before the `R4D_GG_PART` sections).
The daily's IQ2 i8 fields (`xq`, `xs`, `xq_ld`, `xs_ld`, slice 71/73's
`RADIANCE_MOE_IQ2_I8` path) were re-attached to the moved struct; the old in-place struct
was dropped and the hunk resolved to upstream's `#if R4D_GG_PART == 4`:
```cpp
struct GgTiledArgs {
    ...
    int n_expert, top_k, a_sorted, AR, x_al, tab_bytes;
    /* IQ2_XXS MoE int8 path (RADIANCE_MOE_IQ2_I8=1): the quantised activation rows [AR, K]
     * (int8, K bytes a row) and their one f32 scale per 32 values (K / 32 a row). Unused by
     * the stock kernels. */
    const int8_t* xq;
    const float* xs;
    long long xq_ld, xs_ld;
};
```
The IQ2 i8 kernel path (`gg_wm_i8_kernel`, `gg_iq2_i8_quant_kernel`, `A.xq`/`A.xs` writes)
survived the auto-merge, but upstream's `R4D_GG_PART` split left `Wqi8`/`gg_wm_i8_kernel`/
`gg_iq2_i8_quant_kernel` (device code, inside the `5 || 6 || 13` WM part) invisible to the
part-0 host TU that launches them, and the host `gg_launch_wm_i8` inside the part-0 block.
Fixed the way upstream splits WM launches: `gg_wm_i8_lds` + `extern "C" r4d_gg_launch_wm_i8`
and `extern "C" r4d_gg_iq2_i8_quant` now live in the `#if R4D_GG_PART == 5` host block
(declared in part 0's `extern "C"` list), and part 0 calls those two entries
(`r4d_gg_iq2_i8_quant(...)`, `r4d_gg_launch_wm_i8(s, &A, gxi, gy)`). Without this the build
failed on `use of undeclared identifier 'Wqi8'` / `'gg_wm_i8_kernel'` at the part-0 call sites.

### `libr4d/r4d_ggml_wmma.hip` (1 hunk — MoE `gy` pick)
Daily slice 89b's `pick_gy` lambda kept; upstream's T≥ne walking-grid extension (`sa`)
kept in the `else if (sa)` branch:
```cpp
unsigned gy = (unsigned)L;
if (T < ne) {
    gy = pick_gy(gx, 96u);
} else if (sa) {
    gy = (gx + 255u) / gx;
    if (gy > (unsigned)L) gy = (unsigned)L;
}
```
(`pick_gy(gx, cap)` is also still used by the `dx` and `ls` grids; `dx` keeps the
`iq2w_kw(K) == 8` guard unchanged.)

### `libr4d/r4d_moe_mxfp4.hip` (1 hunk — whitespace only)
Daily's side removed one blank line; resolved to upstream's new `moe_mxfp4_run_kernel`
block (resolved blob == stage 3).

### `core/server/oai.cpp` (1 hunk)
Daily's `chat_history_end` wrapper kept beside upstream's `parse_chat_request_json`:
```cpp
int64_t chat_history_end(const ITokenizer& tok, const std::string& rendered,
                         const std::string& generation_prompt, const std::vector<int32_t>& tokens,
                         int64_t lead,
                         const std::vector<std::pair<size_t, size_t>>* input_spans) {
    return chat_history_end_spans(tok, rendered, generation_prompt, tokens, lead, input_spans,
                                  nullptr);
}

int parse_chat_request_json(const json& b, const OaiDeps& d, const OaiLimits& lim,
                            OaiRequest* out, ApiError* err) {
```
The daily's `chat_history_end_spans` (with `special_spans`) and its call site at the 1214
render are untouched; upstream's `parse_chat_request` wrapper at the end of the section is
intact.

### `core/text/chat.cpp` (3 hunks)
- includes: both (`<cstring>` + upstream's `<initializer_list>`/`<string_view>`/`<unordered_*>`).
- `Impl`: both daily fields (`v41`, `ctrl`, `tpl`) and upstream's `names_results`.
- the load log: upstream's `names_results` line with the daily's `[1214 contract]` tag and
  `impl_->src.size()` (the local `src` is moved-from by then):
  ```cpp
  impl_->names_results =
      impl_->caps.tool_calls && finds_result_names(impl_->tmpls.get(), impl_->src);
  RAD_INFO("chat: template loaded (%zu bytes)%s; tools=%d tool_calls=%d system=%d thinking=%d "
           "names_results=%d%s",
           impl_->src.size(), fallback ? " [ChatML fallback]" : "",
           (int)impl_->caps.tools, (int)impl_->caps.tool_calls,
           (int)impl_->caps.system_role, (int)thinking, (int)impl_->names_results,
           impl_->v41 ? " [1214 contract]" : "");
  ```

### `core/text/tokenizer.cpp` (4 hunks)
Upstream replaced the trie walk with an Aho-Corasick automaton (`fail_`/`out_next_`/
`first_`/`root_next_`/`only_first_`, `split()` fast paths). Daily's `literal` (1214
`tokenize_prompt`) and `no_special` span handling folded into upstream's:
- `split()`: `if (literal || toks_.empty() || n == 0)` early return (no added token cut);
  upstream's automaton loop otherwise unchanged.
- `encode_segment` signature carries both: `bool parse_special, bool literal, const std::vector<std::pair<size_t, size_t>>* no_special = nullptr, size_t seg_off = 0`.
- `encode_impl` per-segment cache condition: daily's `literal` bypass + upstream's
  `seg_overlaps` / `(!parse_special || seg_overlaps)` bypass; call passes
  `parse_special, literal, seg_overlaps ? no_special : nullptr, f.off`; cache-miss call
  `encode_segment(..., parse_special, literal)`.

### `tests/config_test.cpp` (1 hunk)
Took upstream's option ordering (`--prefill-staging` before `--weight-prefetch`); both
rows present.

### `tests/arch_test.cpp` (auto-merged, adapted to upstream's gate)
The daily test `deepseek41_ced_pass_key_is_exact_split_gate` (added with 48's pass_key work)
referenced the daily-local `ced_prefill_dispatch()` helper and the `step_ced` gate's
`batch->enc_n_patch <= 0` check. Upstream's `ced_split_gate` uses `batch->enc` and has no
`ced_prefill_dispatch`; the test now drops the helper CHECK and sets `b.enc = 1` / `b.enc = 0`
in the encoder-pass case. All its `pass_key` expectations (0 at 6144/5141 tokens, 1 for
multi-seq/mixed/spec/draft/enc/sub-band/wskip/tap/aw/ced_cut/zero) hold against upstream's
gate.

### `tests/chatparse_test.cpp` (2 hunks) / `tests/tokenizer_test.cpp` (1 hunk) / `tests/deepseek41_test.cpp` (1 hunk)
Both sides appended tests at the end of each file (the auto-merge interleaved half-tests).
Rebuilt each tail as base + one side's added block + the other's:
- `chatparse_test.cpp`: upstream `v2.14.0` file + the daily 1214 parity block (`KICKOFF`:
  `/* ==== DeepSeek-V4.1-Flash-1214 parity` through `deepseek41_1214_keeps_a_literal_image_marker_as_text`)
  before `RAD_TEST_MAIN()`, plus `#include "text/tokenizer.h"`.
- `tokenizer_test.cpp`: merged head + daily's 1214 prompt contract block + upstream's new
  tests (`detokenizer_defer_stops_until…` … `tokenizer_json_rejects_sparse_ids_and_deep_sequences`)
  + `RAD_TEST_MAIN()`.
- `deepseek41_test.cpp`: kept both `ds41_index_score_gather_declares_block_and_keep_only_on_candidate_layers`
  (daily slice 99) and upstream's `ds41_rank_split_covers_every_row_once`.

## Audit of auto-merged files

Scripted line-set check (`git diff -U0 v2.13.0 <parent>` added lines vs the merged worktree)
over the 26 files both sides changed since `v2.13.0` — every daily-added non-comment line
present except the ones named as superseded above:

- `core/sched/scheduler.cpp`: daily's `draft_head_` comment update present
  (`the hybrid is on by default beside a chain head`) on top of upstream's +219 (scheduler
  admission/`admit_one`, `plan_chunk`, `close_request`, `fail_request` changes).
- `core/engine_bringup.cpp`: daily's `cfg_.prefill_staging &&` gate on the prefill stager
  present (`core/engine_bringup.cpp:3848`).
- `core/format/checkpoint.{cpp,h}`: auto-merged, no daily line lost (upstream adds
  `expert_units.{cpp,h}` + 2108 lines).
- `core/server/admin.cpp`, `bridges.h`, `iface.h`: daily lines all present.
- `core/text/chat.cpp`, `core/rad_core.h`, `core/server/oai.cpp`: resolved (above).
- `arch/deepseek41/ds41_vision.h`: auto-merged clean (daily lines present).
- `libr4d/r4d_ds41_gg_mr_forms.h`: untouched by upstream 2.14; `#define R4D_GG_MR_FORMS_N 274`
  at line 15 (slice 87 form table intact).
- `libr4d/r4d_ds41_ggml.hip`: IQ2 i8 path greps below.
- `libr4d/r4d_ggml_wmma.hip`: `iq2w_kw(K) == 8` dx guard (line 1222), `iq3w_kernel` (1030),
  `GW_L(iq3w_kernel, …)` (1177), `r4d_ggml_wmma_moe_iq3` (1302), `GW_MOE_I3` (1328) all
  present; `R4D_GG_MR_FORMS_N` and `r4d_ds41_keep_plan8` present.

Grep evidence in the merged tree:
- `libr4d/r4d_ds41_gg_mr_forms.h:15`: `#define R4D_GG_MR_FORMS_N 274`
- `libr4d/r4d_ggml_wmma.hip:1222`: `const bool dx = iq2w_kw(K) == 8 && nb > KW && …`
- `libr4d/r4d_ds41_sparse.h:19`: `r4d_ds41_keep_plan8` (slice 100 plan helper)
- `libr4d/r4d_ds41_sparse.hip:1788,1795,1828`: slice 100 KEEP template/comment
- `libr4d/r4d_ds41_ggml.hip`: `gg_wm_i8_kernel`, `gg_iq2_i8_quant_kernel`, `gg_launch_wm_i8`,
  `A.xq`/`A.xs` (slice 71/73 IQ2 i8 path)
- `arch/deepseek41/deepseek41.cpp:75,225,228,1229,2080,2866,3340,3783`:
  `ced_replay`/`ced_band_rows`/`ced_force`, `RADIANCE_DS41_CED`, `index_keep_on`,
  `ced_split_gate`, `cand_gather`
- `arch/common/rad_block_moe_q.h:796`: `act_bf16()` producer rule.

## Upstream 2.14.0 highlights (DeepSeek / engine / scheduler / chat / format)

- **DeepSeek-V4.1 arch (`arch/deepseek41/deepseek41.cpp`, `ds41_vision.h`)**: `step()` now
  carries the CED prefill split itself (single `step_ced` body folded in: encoder pass +
  cut-layer `kvonly` pass + decoder band at `[R0, R0+ced_tail)`, `ced_split_gate` with
  `!enc`, `RAD_PHASE_PREFILL`, `!n_bidi`, `!score_only`, `!n_checkpoints`,
  `!control_vector`); `index_score` takes `block` + `keep` (per score-row mask, `row_part`
  aware); `index_runs`/`index_score` runs and rank split updates; GLP `steer` fold/collapse
  inside the pass loop; CED buffers `RAD_BUF_PERSIST`; vision (`ds41_vision.h`) changes.
- **libr4d/libr3d sparse (`r4d_ds41_sparse.hip` +130, `r4d_ds41_ggml*.hip` new)**: index_score
  `keep` for any block size (`ds_kept`), `row_part`/`Mv` decode-band support, chained
  address-space scalar `q`/`w` loads in the FP8 decode kernel, WMMA tile-wholly-outside-keep
  skip, `ds_xor16` permlanex16 fix, top-K split merge groups (`kDsMergeCh`, STAGE 3,
  `cand2`/`cnt2`); `r4d_ds41_ggml.hip` decomposed into `r4d_ds41_ggml_gemv*.hip`,
  `ggml_md*.hip`, `ggml_tiled.hip`, `ggml_wm_*.hip` (`R4D_GG_PART`), `GgTiledArgs` moved up.
- **Other libr4d**: `r4d_moe_mxfp4.hip` +251 (`moe_mxfp4_run_kernel` decode form, K=2048
  run-layout), `r4d_ggml_wmma.hip` +21, new `libr2d/r2d_moe_mxfp4.hip`, `r4d_attn_paged_h128_gqa16w.hip`,
  `r4d_had_rotate.*`, `r4d_gemm_w4asym_split.h`, `r4d_gemm_wa16_nt_m64_body.h`.
- **Scheduler (`core/sched/scheduler.cpp` +219, `mem_iface.h` +163)**: `admit_one` /
  `plan_chunk` / `close_request` / `fail_request` changes, `IKVManager` additions
  (`drafter_window_snapshot`, `reserve_reply_checkpoint`), sentinel-block/unallocated
  block guards in KV lookup, cross-attending encoder items' content-hash prefix keys,
  `in_runs_lo` item tracking, `geometry.{cpp,h}`, `batch.*`, `draft_depth.h`, `derive.cpp`.
- **Runtime (`core/runtime/`)**: new `cputail_mxfp4.{cpp,h}`, `cputail_mxfp4_ct.cpp`,
  `cputail_trellis.cpp` (CPU tail MXFP4/trellis), `cputail_state.h` +169, `ctx.*`,
  `issue.cpp`, `oracle.cpp`, `tierexec.*`, `xprefetch.*`, `rowprefetch.h`.
- **Engine**: `engine.cpp` +463, `engine_load.cpp` +435, `engine_bringup.cpp` +334,
  `engine_draft.cpp` +158, `engine_mm.cpp` +121, `engine_lora*`, `engine_kv.cpp`,
  `engine_kld.cpp`, `engine_disagg.cpp`, `engine_server.cpp` +119.
- **Format (`core/format/checkpoint.cpp` +2108, `checkpoint.h` +51)**: new
  `expert_units.{cpp,h}`; checkpoint/import changes.
- **Server (`core/server/`)**: `oai.cpp` +329 (`parse_chat_request_json`), `videos.cpp` +671,
  `audio_gen.cpp` +445, `realtime.cpp` +185, `images.cpp` +184, `history.cpp` +195,
  `http.cpp` +233, `server.cpp` +385, `shapes.cpp` +121, new `trace_context.{cpp,h}`,
  `filter.cpp` +110, `speech*`.
- **Text (`core/text/`)**: tokenizer Aho-Corasick matcher (+640, +436 tests),
  `chatfmt.cpp` +430, `chatparse.cpp` +640, `gguf.cpp` +158, `tokenizer_json.cpp` +186,
  `chat.cpp` +405 (`names_results`).
- **ABI/arch**: `abi/rad_op_schemas.h` +44, new `arch/ben2`, `arch/clef*`, `qwen*`,
  `rad_expert_order.h`; tests: `tests/CMakeLists.txt` +298, `chatparse_test` +923,
  `tokenizer_test` +436, `deepseek41_test` +246, `config_test` +100, new hyv4flash_dfly21
  test (in the 2.14 test list).

## Gate and tests

(prewarm build: `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201`
then `cmake --build build -j8`, CPU-only, no card opened)

Harbor gate from the worktree (`GIT_TERMINAL_PROMPT=0 bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-1214-hip --repo "$PWD" --json`):

```json
{ "verdict": "pass", "status": "passed", "recipe": "radiance-1214-hip",
  "steps": [ { "id": "configure", "exit": 0, "ms": 458, "status": "passed" },
             { "id": "build", "exit": 0, "ms": 466, "status": "passed" } ],
  "digest": "9bd31d837dac877a" }
```

**Gate digest: `9bd31d837dac877a` — passed** (configure 458 ms exit 0, build 466 ms exit 0,
total 498 ms).

Re-run on the report tip (`63d5039b`, identical source): `verdict: pass`, digest
`dedd15d50ad8d924` (configure 551 ms exit 0, build 37 ms exit 0). It is a build-only recipe,
so the docs commits after the merge do not change the result.

Host tests from the gated build, regex plus the new 2.14 test `hyv4flash_dfly21_test`:

```bash
ctest --test-dir build -R 'ref_test|arch_test|deepseek41_test|chatparse_test|config_test|sched_test|engine_e2e_test|hyv4flash_dfly21_test' --output-on-failure
```

Exact totals:

```text
100% tests passed, 0 tests failed out of 31
Total Test time (real) = 197.94 sec
```

The regex alone matches 30 tests (up from 23 at v2.13.0: upstream adds new arch/perf variants);
`hyv4flash_dfly21_test` is the new 2.14 test (31st). Named suites: `arch_test` 2.97 s,
`ref_test` 0.87 s, `sched_test` 0.73 s, `deepseek41_test` 0.11 s, `chatparse_test` 3.27 s,
`config_test` 0.05 s, `engine_e2e_test` 8 shards 20.65/22.37/13.95/23.73/28.43/28.05/22.07/24.96 s,
`hyv4flash_dfly21_test` 0.01 s.

## GPU / daily state

No GPU opened (build + host ctest only). Daily `:8010` untouched.

## Files touched

- Merge-resolved: the 19 conflict files above.
- Merge-context fixes (outside the conflicts): `libr4d/r4d_ds41_ggml.hip` (IQ2 i8
  `extern "C"` entries in `R4D_GG_PART 5`, part-0 declarations + calls),
  `tests/arch_test.cpp` (CED `pass_key` test to upstream's gate: `batch->enc`).
- Auto-merged upstream 2.14 files (1009-file surface).
- `docs/reports/103-upstream-2140-merge.md`
- `MEMORY.md`
