# 136 — prefill `attn_sparse_sink` after 128: per-call pre-widened bf16 key cache (`kw`)

**Result:** on the 135/136 tip (`52dc5422` + task commit `c8efb717`) the 4-chunk 22k profile with
`RADIANCE_ATTN_KW=0` is **2386.0 ms `attn_sparse_sink`** (chunk 1 **589.4 ms**, 20 % of its
2587.1 ms chunk) — the slice-128 `ds_attn_sparse_sink_nax_lf8` tile at **18.7 ms/call** in the row
bench. The tile's remaining 13 ms is the scattered LF8 key read (~2.1 GB of 544-byte entries a
call at ~27 % sector efficiency); a probe shows the pre-widened bf16 cache cuts it to 12.1 ms, but
a per-key `kslot < n` fallback branch costs ~5 ms (the inlined decode fallback blows the tile's
registers; re-run ablation `bench136w_fix.log`: 17.36 / 17.01 ms with the branch vs 12.12 / 12.60
without), so the landed knob widens **exactly the call's block-table pitch `ncbt`** (the widest
selection list the batch holds; `S == 1`, `cbs == ratio`) and the fast kernel has no per-key
fallback. Landed in `libr4d/r4d_ds41_attn.metal` + `_metal.mm`: **`ds_attn_widen_lf8`** (one
threadgroup a selected entry; E4M3 codes x block scale to bf16 via the same `e4a` arithmetic,
bit-identical) + **`ds_attn_sparse_sink_nax_lf8_w`** (bf16 key read, one 8-byte load a key, no
scale/e4a in the QK loop; `kslot` carries the selection's logical entry), into a per-stream
monotonic MTLBuffer (cap power-of-two entries, `ncbt x 1 KiB`), released when the stream is
destroyed. Row bench against the committed `r4d_ds41_attn.metal` at the chunk shape:
**18.71 → 12.53 ms (1.49×) ratio 1**, **18.60 → 13.09 (1.42×) ratio 2** (all-valid: 1.52×/1.46×;
256-valid: 1.47×/1.40×; M=2048: 1.50×/1.41×), **bitdiff 0** on all 201 326 592 + 67 108 864
outputs, non-finite 0. Same-binary quiet `:8020` profile A/B (`RADIANCE_ATTN_KW=0/1`, two pairs,
`:8000` untouched): **`attn_sparse_sink` 4-chunk sum 2386.0 / 2381.5 → 1633.7 / 1636.2 ms
(−31.5 / −31.3 %)** — ratio 1 10.70 → **7.09 ms/call (−33.8 %)**, ratio 2 20.82 → **14.45
(−30.6 %)**; chunk sums 11062.2/10933.9 → 10153.6/10259.3 (**−8.2 / −6.2 %**), 22k `prompt_ms`
11703.9/11575.6 → **10800.8/10910.0 (−7.7 / −5.8 %)**. Unprofiled spec-OFF 22k `prompt_ms`
11277.0 → **10528.3 (−6.64 %)**, doc + 22k 16-token continuations **byte-identical**
(`60676ab8` / `17b28504`). Kbench floors unchanged (rows_ggml 22/22, rec78 40/40, rec91c_m3 56/56,
rec91c_attn 144/144, rec74 29/30 pre-existing + index 10/10, rec93b 16/16, rec97 4/4, rec113 8/8,
rec116 8/8); `RADIANCE_ATTN_KW=0` gives the same floors. `RADIANCE_ATTN_KW=0` runs slice 128's
decode-on-read kernel — the A/B arm and rollback. No merge.

## 1. Re-profile at the tip (`RADIANCE_ATTN_KW=0` = slice 128 behavior)

Fresh `--profile-ops` 22k chunk (`profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, doc 2337 then 22k
22202, `max_tokens 4`, spec ON): 4 chunks are 2587.1 / 2768.2 / 2868.9 / 2837.9 ms (Σ **11062.2
ms**), 160 attention calls: **`attn_sparse_sink` 2386.0 ms** — ratio 1 (20 calls a chunk, 80 total)
856.2 ms = **10.70 ms/call**, ratio 2 (18 calls a chunk, 72) 1498.7 ms = **20.82 ms/call**, ratio 0
(2 a chunk, 8) 31.1 ms = 3.89 ms/call. Chunk 1 family table (`kw0`, dump 1→2, 2587.1 ms):
`moe_gemm_ggml` 888.1 (34.3 %), **`attn_sparse_sink` 589.4 (22.8 %)**, `gemm_nt_ggml` 391.4
(15.1 %, post-135), `gemm_nt_f32` 196.3, `mhc_mix` 124.2, `gemm_nt` 100.7, `index_score` 53.3.

## 2. Where the 18.7 ms tile goes now (`~/m136/bench136w.mm` against `attn_probe136.metal` for the branch ablation; `~/m136/bench136f.mm` against the committed `r4d_ds41_attn.metal` for the landed numbers)

Row-bench ablations at the chunk shape (M=6144, H=64, D=512, win=128, topk=512, lf8, 4 TGs a row,
512 valid `sel`, wused=128, best of 3×2): full tile **18.71 ms** (ratio 1) / **18.60** (ratio 2);
slice 128's `nokey` probe (`docs/reports/128-prefill-attn.md`) put the two key reads at 78 % of the
29.45 ms pre-KC tile; on the existing probe (`bench136w` against `attn_probe136.metal`, log
`bench136w_fix.log`): `wide` (a bf16 read from a pre-widened buffer, no e4a/scale) with a per-key
`kslot < n` fallback branch **17.36 / 17.01 ms**, and the same wide kernel **without the branch
12.12 / 12.60 ms** — the landed widened kernel (`bench136f` against the committed
`r4d_ds41_attn.metal`, log `bench136_fix.log`) is **12.53 / 13.09 ms** (the branch's inlined
decode fallback costs ~5 ms; the branch itself and the production wrapper ~0.4 ms). The key read is **sector/transaction
bound**, not ALU: each key's 128-dim slice is 4 lanes x 16 B codes + a separate scale-byte
gather; the widened entry turns that into one aligned 32 B/key/warp request and drops the
`e4a` scale decode entirely (the widen kernel decodes every entry once a call: **0.051 ms** at
ncbt=6144, ~0.18 ms at the 22k chunk's ncbt). Rejected/measured: preloading scale bytes (128:
noise), u32 code load (128: 3 %), widen with a fallback branch (cost above), widening from
`cc`'s physical block index instead of logical `c` (would widen the whole 4x409600-slot pool).

## 3. Lever: per-call widened bf16 key cache

`libr4d/r4d_ds41_attn.metal`:
- **`ds_attn_widen_lf8`** (`grid ncbt`, 128 threads): one threadgroup a logical selection slot
  `c`; `col = (c*ratio)/cbs`, `blk = cbt[col*cbtc]` (`S == 1`, row 0), `koff = (blk*cbs +
  (c*ratio)%cbs)*cslot`, decode `e4a(cc[koff+dim]) * e4a(cc[koff+512+(dim>>4)])` into
  `kw[c*512 + dim]` as bf16 (zeros when `blk` is absent/invalid). Same arithmetic as `load_key4k`,
  so every value is the slice-128 kernel's bf16 bit.
- **`ds_attn_sparse_sink_nax_lf8_w`** (`DSNX_KARGS_W`: `kw` at buffer 11, `DsAttnA` at 12) —
  `ds_attn_sparse_sink_nax_impl<LF8, KC, WIDE>`; in the `s == 0` offset fill `kslot[lane]` stores
  the selection's logical `c` (`kc`); `load_key4w` returns zero (invalid), the window bf16 read
  (`kmode == 0`), or one aligned `bfloat4` from `kw + kslot*512 + dim` (no fallback branch).

`libr4d/r4d_ds41_attn_metal.mm`:
- `g_pipe_nax_lf8_w` / `g_pipe_widen_lf8` (optional, loaded like the other NAX rows);
  `attn_kw_on()` (`RADIANCE_ATTN_KW=0` = rollback + A/B arm), `attn_kw_buf` per-stream buffer
  (`std::map<RadStream,...>`, mutex, capacity a power of two of `ncbt*1024` B). Grown-out buffers
  are retired until stream destroy; `attn_kw_release` (registered via `rad_metal_on_stream_destroy`
  in `metal_init`) frees the current and retired `MTLBuffer`s and erases the stream entry from
  `m_stream_destroy` (`core/device/metal.cpp`, after its sync; new host hook in `abi/rad_metal.h`).
- Dispatch (after the NAX gate, before slice-128's `pn`): when `lf8 && attn_kc_on() &&
  attn_kw_on() && S == 1 && cbs == ratio && ncbt > 0` it launches `ds_attn_widen_lf8` over
  `ncbt` entries then `ds_attn_sparse_sink_nax_lf8_w` on the same stream; otherwise slice 128's
  kernel. Evidence the bound covers every valid `c`: `ncbt` is the batch's block-table pitch (its
  per-step rounded context bound: trace widen counts `1536/3072` doc, `7168/13312/19456/22528` the
  22k chunks' ratio 1 and `3584/6656/9728/11264` ratio 2), and the kernel treats `col >= ncbt`
  as invalid. `RADIANCE_ATTN_KC=0` still reaches `ds_attn_sparse_sink_nax_lf8_old`.

## 4. Row bench (`~/m136/bench136f.mm` against the committed `r4d_ds41_attn.metal`; log `m136/bench136_fix.log`)

Real chunk geometry (M rows, H=64, D=512, win=128, topk=512, lf8, 4 TGs a row, `sel` random valid
prefix then -1; selmode 1 all-valid over the full cache, selmode 3 256-valid; wused=128; widen and
main best of 3×2), compared bit-for-bit with slice-128's `ds_attn_sparse_sink_nax_lf8` (in the
same metal source):

| shape | 128 ms | 136 ms (widen+wide) | speedup | bitdiff |
|---|---:|---:|---:|---:|
| M=6144, 512 valid, ratio 1 | 18.71 | **12.53** | **1.49×** | 0 / 201 326 592 |
| M=6144, 512 valid, ratio 2 | 18.60 | **13.09** | **1.42×** | 0 |
| M=6144, all-valid full cache, ratio 1 | 19.67 | **12.91** | **1.52×** | 0 / 201 326 592 |
| M=6144, all-valid full cache, ratio 2 | 20.28 | **13.92** | **1.46×** | 0 |
| M=6144, 256 valid, ratio 1 | 10.09 | **6.88** | **1.47×** | 0 |
| M=6144, 256 valid, ratio 2 | 10.24 | **7.32** | **1.40×** | 0 |
| M=2048, 512 valid, ratio 1 | 5.87 | **3.92** | **1.50×** | 0 / 67 108 864 |
| M=2048, 512 valid, ratio 2 | 5.30 | **3.75** | **1.41×** | 0 |
| M=2048, 256 valid, ratio 1 | 3.36 | **2.34** | **1.44×** | 0 |
| M=2048, 256 valid, ratio 2 | 3.26 | **2.39** | **1.37×** | 0 / 67 108 864 |

Widen alone: 0.044–0.062 ms per call at M=6144; non-finite 0 everywhere. `bench136w` probe log
(`m136/bench136w_fix.log`) holds the 12.12/12.60 ms no-branch wide arm and the 17.36/17.01 ms
fallback-arm measurement (probe `attn_probe136.metal`).

## 5. Quiet engine A/B (same binary; `RADIANCE_ATTN_KW=0` vs `1`; `:8020`, profile-ops)

`~/m136/prof136.sh TAG [ENV...]` = daily config on `:8020` + `profile-ops: true`,
`RADIANCE_PROFILE_EVERY=1`, doc 2337 then 22k 22202, `max_tokens 4`, spec ON; `qwatch.py` on the
`:8000` daily throughout. `:8000` (pid 48914) never killed: max `requests_running` 0.0,
`nonzero_samples` 0 in every arm; `:8020` killed after every arm (`8020_dead`). Two pairs
(`prof135_kw0/kw1`, `prof135_kw0b/kw1b`; second pair carried `RAD_R4D_TRACE=1` and logged 190
`ds_attn_sparse_sink_nax_lf8_w` launches with the widen counts above):

| 22k (4 chunks) | pair 1 KW=0 | pair 1 KW=1 | Δ | pair 2 KW=0 | pair 2 KW=1 | Δ |
|---|---:|---:|---:|---:|---:|---:|
| `attn_sparse_sink` sum ms | 2386.0 | **1633.7** | **−31.5 %** | 2381.5 | **1636.2** | **−31.3 %** |
| ratio 1, ms/call (80) | 10.70 | **7.09** | −33.8 % | 10.70 | **7.09** | −33.7 % |
| ratio 2, ms/call (72) | 20.82 | **14.45** | −30.6 % | 20.82 | **14.45** | −30.6 % |
| chunk 1 / 2 / 3 / 4 total ms | 2587 / 2768 / 2869 / 2838 | **2412 / 2530 / 2637 / 2575** | −6.8 / −8.6 / −8.1 / −9.3 % | 2584 / 2737 / 2843 / 2771 | **2412 / 2593 / 2643 / 2613** | −6.7 / −5.3 / −7.1 / −5.7 % |
| 4-chunk sum ms | 11062.2 | **10153.6** | **−8.2 %** | 10933.9 | **10259.3** | **−6.2 %** |
| 22k `prompt_ms` | 11703.9 | **10800.8** | **−7.7 %** | 11575.6 | **10910.0** | **−5.8 %** |
| doc `prompt_ms` | 1847.6 | **1719.0** | −7.0 % | 1808.6 | **1728.9** | −4.4 % |

Non-attn families hold within run noise across pair 1 (`moe_gemm_ggml` 3394.0→3408.3,
`gemm_nt_ggml` 1486.5→1476.8, `gemm_nt_f32` 746.4→746.4, `mhc_mix` 478.3→478.1, `index_score`
683.6→684.0; `gemm_nt` 653.3→606.2 is a noisy row), so the chunk delta is the attention saving.

Unprofiled quiet row pair (`SPECOFF=1`, `~/m136/row136.sh s0/s1`, daily config, doc 16 then 22k
16; `:8000` untouched, max requests_running 0, `:8020` dead): doc `prompt_ms` 3497.7 → 3166.4
(cold first request), 22k `prompt_ms` **11277.0 → 10528.3 (−6.64 %)**, `predicted_ms` 645.2 →
643.8; **doc and 22k 16-token continuations byte-identical across arms** (`60676ab8` len 52,
`17b28504` len 98) — the widened key values are the same bf16 bits. Spec-ON continuations differ
per boot (existing 132 note: `33148752`/`e3fcb610` etc), not used as an equality requirement.

## 6. Kbench / exactness

Same Mac build (`scripts/mac/mac-build.sh`, `libr4d.so` relinked, bin unchanged), `rad-kbench
--kernels libr4d,libref` (`~/m136/kb136.sh`, log `m136/kb136_final.log`): `rows_ggml` **22/22**
(1.824e-06), `rec78` **40/40** (4.418e-05), `rec91c_attn_m3` **56/56** (1.635e-04, 4 vacuous),
`rec91c_attn` **144/144** (4.236e-04, 4 vacuous), `rec74` **29/30** (pre-existing `mhc_mix hc=8`
exact fail, 2.520e-03), `rec74 --op index` **10/10** exact, `rec93b_prefill` **16/16**
(7.390e-03), `rec97_nax_i8` **4/4** (7.390e-03), `rec113_dec256` **8/8** (1.652e-05),
`rec116_slots` **8/8** (7.785e-05). `rec93b_prefill` lf8 case runs the wide path (`RAD_R4D_TRACE=1`:
`ds_attn_sparse_sink_nax_lf8_w grid=4 x 65 tg=128 (widen 66)`) and passes at the same 7.390e-03
floor (re-checked on the 136-fix clean-tree build: 16/16, 7.390e-03); `RADIANCE_ATTN_KW=0` gives
the same numbers on rec93b (16/16, 7.390e-03), rec91c_attn
(144/144, 4.236e-04) and rec91c_attn_m3 (56/56, 1.635e-04). The exactness oracles for the new
path are the row bench (bitdiff 0: output bits equal slice-128's kernel) and the spec-OFF
byte-identical engine continuations.

## 7. Rollback / gate / notes

- **Rollback knob:** `RADIANCE_ATTN_KW=0` (env, read once in `attn_kw_on()`) restores slice 128's
  `ds_attn_sparse_sink_nax_lf8` decode-on-read kernel; default on. `RADIANCE_ATTN_KC=0` still
  reaches slice 99's `..._old`. No config/row/schema change; adds one host Metal bridge export
  `rad_metal_on_stream_destroy` (`abi/rad_metal.h`) for per-stream buffer release.
- `deploy/mac/mac-daily.yaml` untouched; `:8000` daily pid 48914 untouched; `:8020` killed after
  every arm; no TF restart; no broad pkill.
- Code gate (136): **de91a7685d382b58** PASS on the working tree (build-host 202 tests green — the
  known ccache `__FILE__` trap rebuilt `text_test`/`quant_test`/`recipe_test` with
  `CCACHE_DISABLE=1` — build-mac, smoke-mac `radiance-on-mac-ok`). 136-fix gate:
  **2bc41e4a2f57a494** PASS on the working tree (build-host 202/202 after the ccache `__FILE__`
  rebuild, build-mac from a cleaned shared tree, smoke-mac `radiance-on-mac-ok`).
- Artifacts: Mac `~/m136/` (`bench136p.mm`, `bench136f.mm`, `bench136w.mm`,
  `attn_probe136.metal`, `attn_prod136.metal`, `attn_landed136.metal`, `bench136_final*.log`,
  `bench136_fix.log`, `bench136w_fix.log`, `prof136.sh`, `row136.sh`, `prof135_kw*.log`,
  `qwatch_*.json`, `kb136.sh`, `kb136_final.log`); host
  `~/.hermes/cache/scratch/m136/` (same logs, `bench136.mm`, `bench136f.mm`, report).

## Skipped / risks

- The wide path is gated to the prefill NAX lf8 tile: `S == 1` (single sequence), `ncbt > 0`,
  `cbs == ratio`, `M >= 64`, `H % 16 == 0`, `nk <= 768`; multi-sequence/mixed prefill, bf16 cache
  (`nax_bf`), ratio-0 rows and the decode band (`M < 64`) stay on their existing kernels (correct,
  no change). This covers the 22k chunk target; a future slice can widen per-sequence for S > 1.
- The per-stream widened buffer is outside the engine arena / VRAM budget accounting (like slice
  126's `g_i8scr`) while the stream lives: power-of-two growth, grown-out buffers retired until
  the stream is destroyed (sum < 2x final capacity), then current + retired buffers are freed and
  the map entry erased by `attn_kw_release` on `rad_stream_destroy` (`rad_metal_on_stream_destroy`
  hook in `m_stream_destroy`). Live footprint 32 MiB at 22k per stream; 512 MiB at 409.6k context.
  Allocation failure falls back to slice 128.
- No kbench fixture is added; `rec93b_prefill` (M=65) and rec91c exercise the widened path and
  agree with `KW=0`, and the row bench is the bit-exact oracle.
- Profiled chunk totals vary ±5 % run to run (pair 1 −8.2 %, pair 2 −6.2 %); the family and
  per-call deltas agree across both pairs and the row bench.
- Spec-ON continuations differ per boot (132/135 note); spec-OFF is byte-identical.
