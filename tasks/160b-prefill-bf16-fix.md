# 160b — fix the 160 review reject: scratch-buffer leak + honest claims (keep the two prefill levers)

**Status:** merged · **Size:** S · **Base:** `mac/metal` @ `f5a03ba7` (160 merged) · **Branch:** `night/160b-prefill-bf16-fix` (tip `4d6abd3d`, review `2026-12-28T04-48-21-038Z-night-160b-prefill-bf16-fix-1798429546329.json` merge, merged `4880e4a2`, gate `5298dc932bbe5082` / merge gate `a59adce833d243ab`)

## Why

160 merged (`f5a03ba7`), review `2026-12-28T03-03-05-340Z-night-160-prefill-3k-1798425978983.json` =
**reject**:

1. **Leak (must fix):** `dense_scr_buf` in `libr4d/r4d_ds41_dense_metal.mm` overwrites `e.first`
   (an `id<MTLBuffer>`) without `CFRelease`, and has no stream-destroy cleanup like
   `attn_kw_release` — each longer caller prompt leaks the previous `M*N*4` scratch; unified-memory
   exhaustion on long prompts.
2. **Claims:** the report's "bit-identical, verified by identical greedy md5s on every prompt" is
   not demonstrated — the quoted comparison is rollback-vs-default whose p16k/decode md5s differ;
   no isolated rN-vs-default md5 is quoted; the rec138_fuse manifest still describes the old
   `ds_mhc_mix_part`/`fin` trace.
3. **Scope/bar (context, not code):** the task bounded files to `r4d_ds41_ggml.*`/`attn.*` but the
   measured levers were in `r4d_ds41_dense.*` (gemm_nt bf16 NAX) and `attn_metal.mm` (mhc wide
   fold) — the task's bound was too narrow (parent's error); bar +12 % was missed (+7.3–7.5 %,
   2502/2724 tok/s). The reviewer's sentence "the mergeable miss path was the NO-CHANGE report,
   not these edits" means the fix must make the change clean, not re-litigate the bar.

## Do

1. **Fix the leak in `r4d_ds41_dense_metal.mm`:** release the replaced buffer (store the old
   pointer, `CFRelease` after swapping — or keep a single retained buffer and only re-allocate
   when M*N grows, releasing the old one), and add a destroy/reset path that releases `dense_scr_buf`
   the way `attn_kw_release` releases its resource (find the right hook in the Metal destroy path;
   no leak on repeated growing prompts; no double release on shutdown; the buffer must stay valid
   for in-flight command buffers — check `RADIANCE_DENSE_BF16_NAX=0` path unaffected).
2. **Honest report edit** (`docs/reports/160-prefill-3k.md`): replace the bit-identical sentence
   with what was actually measured (rollback-vs-default md5 equal at p1k/p8k; p16k/decode coherent
   but a different near-tie; mhc wide fold bit-equal at the tested prompt — quote the isolated
   rN-vs-default comparison you actually ran, or state it was not run), and fix the rec138_fuse
   manifest wording if it still names the old trace. One quick isolated rN-vs-default md5 check at
   p8k (greedy 16 tokens) is cheap — do it and quote it, plus a repeated-growing-prompt run
   (2–3 increasing prompts on one server) to show the leak is gone (no memory growth beyond the
   biggest buffer; e.g. RSS/footprint before/after).
3. **No speed re-bench needed** (no perf change): a quick same-build smoke (serve :8020, one
   prompt) to prove boot + answer is enough; do NOT claim new numbers. If the leak fix forces
   re-alloc per call, prove the 8k/16k numbers hold within noise (one paired A/B rep is fine).
4. Gate PASS on final tip; push `fork night/160b-prefill-bf16-fix` (own call, askpass, no -f).
   **No merge.** Report: short `docs/reports/160b-prefill-bf16-fix.md` (what leaked, fix, proof,
   claim corrections), Result in task file, one MEMORY line (optional if nothing durable).

## Harness

- **WAIT FOR THE MAC:** another slice (161) owns the Mac until the parent touches
  `/home/don/.hermes/cache/scratch/mac_free_161`. Do all code reading/patching/committing first
  (worktree `~/.../radiance-mac/.worktrees/night/160b-prefill-bf16-fix`), poll for that file
  (e.g. every 30 s, max ~75 min) before ANY ssh to the Mac / build / serve / gate.
- Mac `hlabs@192.168.1.165`, key `~/.ssh/id_ed25519_mac`. Daily `:8000` is down; leave down.
  Never touch `:8010`. Build: `scripts/mac/mac-build.sh` from the worktree. `:8020` from a copy of
  `deploy/mac/mac-daily.yaml` (sed port 8020, sed `radiance-home:` to build/radiance_home), script
  file + nohup, poll `/v1/models`, kill by PID. Gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1
  CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun
  /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --repo "$PWD"`; ccache
  `__FILE__` trap: rebuild only the failing `.o` (text/quant/recipe/trigger) with
  `CCACHE_DISABLE=1 cmake --build build-host -j8`, re-gate. Deadline: RC3 cut 02:00 CST — finish
  by 23:40 CST max; hard stop 70 min after the Mac is free. Artifacts `~/m160b/`.

## Result

**Done — leak fixed, claims corrected, no perf change.** The two 160 prefill levers are unchanged.
- **Leak fix** (`libr4d/r4d_ds41_dense_metal.mm`): per-stream `dense_scr_buf` now keeps one
  retained `MTLBuffer` (`DenseScr{buf, cap}`), `CFRelease`s the replaced buffer after the swap on
  growth (in-flight command buffers retain encoded buffers), and registers `dense_scr_release`
  via `rad_metal_on_stream_destroy` in `metal_init()` (same hook as `attn_kw_release`, called by
  `m_stream_destroy` after sync); map entry erased so no double release; allocation failure
  leaves the old buffer and falls back to the scalar path; `RADIANCE_DENSE_BF16_NAX=0` never
  allocates scratch.
- **Isolated wide-fold md5:** fresh `:8020` boots, same 8 174-token p8k prompt, greedy 16
  tokens, `cache_n 0`: default vs `rN` (`RADIANCE_MHC_WIDE_R2=0`, gemm_nt on both) content md5
  **identical `9930007f90518ebc411c113b3db545e7`** (93 chars).
- **Growing-prompt proof (one server, 3 058 → 4 076 → 5 096 → 6 028 tokens):** RSS after each
  5 813.5 → 5 848.5 → 5 887.3 → 5 911.5 MB (boot idle 2 956.7) = **+98.0 MB total across the
  three increases**, about the single largest scratch (94.2 MiB at M=6 028, N=4096), not the
  285.3 MiB the old code retained; clean shutdown.
- **`rec138_fuse` replay:** 14/14, worst rel_l2 6.758e-05; manifest trace updated to the 160
  `ds_mhc_mix_r2` grid=48 dispatch (138-fix2 trace kept as recorded history).
- **Report claims corrected** (`docs/reports/160-prefill-3k.md`): removed "bit-identical, verified
  by identical greedy md5s on every prompt"; qualified 4-token md5 arms; `rec138_fuse` is a
  libref tolerance check; scratch lifetime wording fixed.
- Report `docs/reports/160b-prefill-bf16-fix.md`; artifacts `~/m160b/` (Mac) and
  `~/.hermes/cache/scratch/m160b/`; `:8020` killed, `:8000` left down, `:8010` untouched; fork
  `night/160b-prefill-bf16-fix`; no merge; no perf re-bench.
- **Gate:** `radiance-mac` **PASS `bafecea10b280b06`** on `27002be0` (build-host 197 tests / 2 skipped after the known ccache `__FILE__` objects text/quant/recipe rebuilt with `CCACHE_DISABLE=1`, build-mac 5.3 s, smoke-mac `radiance-on-mac-ok`); this gate-id/docs-only commit re-gated on the final tip.
