# 160b — fix the 160 review reject: dense scratch leak + honest claims

**Branch:** `night/160b-prefill-bf16-fix` · **Base:** `mac/metal` @ `f5a03ba7` (160 merged).
**Review reject:** `2026-12-28T03-03-05-340Z-night-160-prefill-3k-1798425978983.json` (leak,
over-claimed bit-identity, stale `rec138_fuse` manifest trace). **No new perf claims**; the two
160 prefill levers (`gemm_nt` bf16 NAX, wide-row `mhc` r2 fold) are unchanged.

## What leaked

`dense_scr_buf` in `libr4d/r4d_ds41_dense_metal.mm` held `std::map<RadStream, std::pair<void*,
long>>`; when a larger dense `M*N` arrived it allocated a new retained `MTLBuffer` and overwrote
`e.first` without `CFRelease`, and no stream-destroy hook released the map's buffer. Each growth
leaked the previous `M*N*4` f32 scratch (up to 100 MB at M=6144, N=4096); a long-lived server
seeing progressively longer prompts accumulated all prior buffers in unified memory.

## Fix

`libr4d/r4d_ds41_dense_metal.mm` only:

- `DenseScr { void* buf; long cap; }` per stream; `cap` is the 256-byte-rounded allocation length,
  so a need inside the padding reuses the buffer.
- On growth: allocate the new buffer, retain it (`CFBridgingRetain`), `CFRelease` the old buffer
  after the swap, store the new pointer/capacity. In-flight command buffers retain the buffers
  they encode (`[s->q commandBuffer]` is a retained-references command buffer), so the old
  buffer stays valid for any already-encoded dispatches; no retired list is needed. Allocation
  failure leaves the old buffer in place and returns noexcept `nullptr` (the scalar bucket path
  still runs).
- `dense_scr_release(RadStream)` erases the stream's map entry after `CFRelease`; registered once
  in `metal_init()` via `rad_metal_on_stream_destroy` (same hook as `attn_kw_release`, invoked
  by `m_stream_destroy` after the stream is synced). Erasing makes a repeated destroy harmless
  (no double release). `metal_init()` is also called at plugin open (`r4d_ds41_metal_warm_dense`),
  so the hook is in place before any scratch can be allocated.
- `RADIANCE_DENSE_BF16_NAX=0` path is untouched: `dense_scr_buf` is only called inside the
  `dense_bf16_nax` branch.

## Proof

- **Isolated wide-fold md5 (rN vs default), p8k greedy 16 tokens:** two fresh `:8020` boots of
  the same binary, same prompt (8 174 tokens, `cache_n 0`), `temperature 0`, `max_tokens 16`:
  default and `rN` (`RADIANCE_MHC_WIDE_R2=0`, gemm_nt on in both) returned the identical content
  md5 **`9930007f90518ebc411c113b3db545e7`** (93 chars; both start `"Continuing the technical
  notes:\n\nThe remaining endpoint cate"`). That is the isolated wide-fold comparison the 160
  report lacked. (Default's first request after the build was cold: `prompt_ms` 5 096.9 vs rN
  3 417.3 — not a perf measurement.)
- **Growing prompts on one server, leak gone:** one `:8020` boot, four increasing fresh prompts
  below the 6 144-token chunk (`max_tokens 4`, `cache_n 0`), RSS of the server process after
  each request (3 s settle):

  | prompt tokens | RSS after (MB) | Δ vs previous (MB) | largest dense scratch expected (`tokens*4096*4`) |
  |---:|---:|---:|---:|
  | 3 058 | 5 813.5 | (first request; boot idle 2 956.7) | 47.8 MiB |
  | 4 076 | 5 848.5 | +35.0 | 63.7 MiB |
  | 5 096 | 5 887.3 | +38.8 | 79.6 MiB |
  | 6 028 | 5 911.5 | +24.2 | 94.2 MiB |

  Total RSS growth across the three increases is **+98.0 MB** — about the single largest scratch
  (94.2 MiB), including the KV/other per-request growth; the old code retained all four buffers
  (47.8+63.7+79.6+94.2 = **285.3 MiB**) plus that same KV growth. Server shut down cleanly after
  the run (stream destroy hook exercised).
- **`rec138_fuse` replay on the same build:** 14/14 passed, worst rel_l2 6.758e-05, 7 cases in
  guarded allocations, 0 wrote outside (`data/kbench_rows/rec138_fuse.md` manifest updated: the
  wide-row case's recorded 138-fix2 trace `ds_mhc_mix_part`+`ds_mhc_mix_fin` is now dispatched as
  `ds_mhc_mix_r2` grid=48 with 160's default `RADIANCE_MHC_WIDE_R2`).
- **Build/smoke:** `scripts/mac/mac-build.sh` RC 0; boot + answer proven by the md5 arms above;
  gate below.
- Not run: no speed re-bench (no perf change), no kbench suite beyond `rec138_fuse` (leak fix only
  touches scratch lifetime; `rec160_gemm_nt_bf16` replay not repeated).

## Claim corrections in `docs/reports/160-prefill-3k.md`

- Removed "bit-identical, verified by identical greedy md5s on every prompt" for the wide-row
  `ds_mhc_mix_r2` fold. Now: bit-equal at the one isolated tested prompt (rN vs default p8k
  greedy-16, md5 above); the 4-token paired arms had identical p1k/p8k md5s, while
  p16k/decode md5s differ on a near-tie (those arms vary both levers, so not isolated to either).
- Qualified the 4-token md5s as `max_tokens 4` in §4.
- Stated `rec138_fuse` is a libref tolerance check (6.758e-5), not bit-identity; fixed its
  manifest trace wording for the 160 `ds_mhc_mix_r2` dispatch.
- Updated the "scratch never freed / `shortcut:` comment" statements to the fixed lifetime.

## Gate

`radiance-mac` **PASS `bafecea10b280b06`** on `27002be0`: build-host (197 tests, 2 skipped, after
the known ccache `__FILE__` objects `text_test`/`quant_test`/`recipe_test` were rebuilt with
`CCACHE_DISABLE=1`), build-mac 5.3 s, smoke-mac `radiance-on-mac-ok`. This gate-id/docs-only
commit is re-gated on the final tip.

## Risks / skipped

- Immediate `CFRelease` of the replaced scratch relies on the Metal backend's command buffers
  retaining encoded buffers (default `[queue commandBuffer]` semantics). If the backend ever
  switches to `commandBufferWithUnretainedReferences`, the scratch must be retired until sync
  like `attn_kw`'s old list.
- The RSS proof includes non-scratch allocations (KV/other), so it bounds growth rather than
  isolating the buffer byte-for-byte; the code path (single retained buffer, `CFRelease` on
  swap, destroy hook) is the direct guarantee.
- No new perf numbers claimed; the 160 numbers stand as reported there.
