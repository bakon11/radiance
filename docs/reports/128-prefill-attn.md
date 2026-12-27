# 128 — prefill `attn_sparse_sink`: one key read per 32-key block (KC), arithmetic E4M3 decode, all-invalid block skip

**Result:** fresh `--profile-ops` 22k chunk on 127 is 3228.4 ms with **`attn_sparse_sink` 850.6 ms
(26.3 %)** — 20 ratio=1 calls at 15.3 ms and 18 ratio=2 at 29.7 ms (2 ratio=0 at 4.6). The whole
family is the 99 NAX prefill tile (`ds_attn_sparse_sink_nax_lf8`, H=64, nk=640), and a probe of
that tile at the chunk shape (M=6144) puts **78 % of its 29.45 ms in the LF8 key read**: the
32-key block's 512-dim slice was decoded once for QK and again for PV, through the 256-entry
threadgroup E4M3 table. Landed in `libr4d/r4d_ds41_attn.metal` — (1) **KC**: the block's
`bfloat4 tkey[8][4]` (the sgroup's 128-dim slice of the 32 keys) is read and decoded once and PV
reads it (`tkey[2c][2kb]` = the QK `dim 16t+home.x..+3` / `key home.y+8j` element); (2) **`e4a`**:
E4M3 → float in arithmetic (table gone, its 1 KB tgmem cost 5 % when left declared); (3) **skip**
a 32-key block whose keys are all invalid (`simd_all(kmode[lane] < 0)`; `index_topk` fills a row's
`sel` tail with -1, a -inf block leaves m/l/acc untouched). All three are **bit-identical**
(row bench bitdiff 0 on 201 326 592 outputs, both ratios; 0 non-finite). Row bench at the chunk
shape: **29.46 → 18.61 ms (1.58×)** and 29.27 → 18.48 (1.58×) at 512 valid keys, 20.83 → 10.02
(2.08×) at 256 valid. Same-binary profile A/B (`RADIANCE_ATTN_KC=0/1`, two pairs, `:8020`, doc
then 22k): **`attn_sparse_sink` 3233 / 3225 → 2372 / 2376 ms (−26.5 %, r1 and r2 both −27 %)**,
chunk (4 chunks summed) 13159 / 13126 → 12263 / 12273 (**−6.8 / −6.5 %**), `prompt_ms` 22k
13859.0 / 13798.4 → 12967.0 / 12965.7 (**−6.4 / −6.0 %**). `RADIANCE_ATTN_KC=0` runs slice 99's
kernel (`ds_attn_sparse_sink_nax_lf8_old`: e4 table, two reads, no skip) — the A/B and rollback.
Kbench: same floors as the slice-99 arm (rec93b 16/16, rec97 4/4, rec91c_attn 144/144, kc0 == kc1).
No merge.

## 1. Re-profile on top of 127

`~/m128/prof128.sh` (`:8020`, `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`, doc 2337 then 22k
22202, `max_tokens 4`, spec ON; `~/m128/prof128.log`, host `m128/`). Delta of the dumps either
side of the first 22k chunk (Σ = **3228.4 ms**, 40 layers, 4 chunks of the prompt; `--profile-ops`
rows carry sync overhead, ranking only): `moe_gemm_ggml` 1043.5 (32.3 %), **`attn_sparse_sink`
850.6 (26.3 %)**, `gemm_nt_ggml` 602.8 (18.7 %), `gemm_nt_f32` 200.6, `mhc_mix` 121.5, `gemm_nt`
100.4, `rope_rows_roundtrip` 63.3, `index_score` 53.3, `moe_gather_inv` 47.0,
`mhc_post_collapse_rmsnorm` 46.8.

Attention at 22k: **20 ratio=1 calls 306.2 ms (15.3 ms each), 18 ratio=2 calls 535.2 (29.7 ms
each), 2 ratio=0 calls 9.2 (4.6 ms)** — same shape (`heads=64 dim=512 window=128 topk=512
latent_format=e4m3_e4m3_16`) but 2× apart in time, so the cost is data-dependent (the r1
selections index the 1-entry-a-token cache, r2 the 2-token blocks). M per call is the chunk
(6144 rows: the trace's `mhc_mix_fin grid=6144`), 4 TGs a row (`grid (H/16, M)`), nk = 128 + 512.

## 2. Where the NAX tile's time goes (probe, `~/m128/bench128.mm`)

Standalone `ds_attn_sparse_sink_nax_lf8` at the chunk shape (M=6144, H=64, D=512, win=128,
topk=512, lf8, 4 TGs a row, 512 valid `sel` a row, wused=128, best of 3×2): **29.45 ms**.
Ablation copies of the kernel:

| probe | ms | reads |
|---|---:|---|
| base (slice 99) | 29.45 | |
| `nodecode` — keys read as bf16 (no LF8 decode) | 13.85 | decode ≈ 15.6 ms (53 %) |
| `nokey` — `load_key4` returns 0 | 6.79 | the two key reads ≈ 22.7 ms (78 %) |
| `norun` — no `mma_16x32` `op.run` | 4.30 | the mma ≈ 2.5 ms (8.5 %) |
| `base_noscale` — no scale byte load | 28.49 | scale load ≈ 1 ms |
| `arith` — `e4a` arithmetic decode, no e4 table | 24.55 | table lookup ≈ 4.9 ms (−17 %) |
| `kcache` — 32 keys decoded once, PV reads them | 21.47 | second read ≈ 6.4 ms (−27 %) |
| kcache + arith | 20.55 | |
| kcache + arith + all-invalid block skip | **18.6** | |

So the tile is a key-read tile: 32 keys × 512 dims, decoded twice per block for 16 heads, while
the MMA is ~2.5 ms. Rejected before landing: K=32 `matmul2d_descriptor(16,32,32)` (probed layout
left (k,m), right (k,n) TB=true / (n,k) TB=false, dst (n,m); bit-exact but **21.05 vs 18.73 ms**,
the bigger tile loses), u32 value load (3 %), branchless `e4a` + u32 (0 %), preloading the 8
scale bytes a key a block (18.45 vs 18.75, noise, and it reads past `cc` for window keys),
dropping the p2 residual mma (bitdiff 0 on the bench but no faster: 2.73 vs 2.68 ms at M=1024).

## 3. Landed change

`libr4d/r4d_ds41_attn.metal` — `ds_attn_sparse_sink_nax_impl<LF8, KC>`:
- **KC** (`KC=true`, the default): the QK loop fills `bfloat4 tkey[8][4]` (t = dim 16-block,
  j = key `home.y+8j`) and the PV loop reads `tkey[2c][2kb]`, `tkey[2c][2kb+1]`,
  `tkey[2c+1][2kb]`, `tkey[2c+1][2kb+1]` — the same elements the old PV `load_key4` refetched
  (PV reads dim 32c(+16) and key 16kb+home.y(+8) = QK's `t = 2c, 2c+1`, `j = 2kb, 2kb+1`), so
  the values, the mma order and the output are identical. The LF8 read drops from 2 to 1 a block.
- **`e4a(uint b)`**: E4M3 → float in arithmetic (sign, 4-bit exponent, 3-bit mantissa; `e == 0`
  is `m·2^-9`, `0x7f/0xff` NaN) replacing the 256-entry `e4[]` threadgroup table in the KC
  kernels — verified equal on all 256 codes (`probe_e4f`) and on 201 M outputs. The table stays
  only in the `KC=false` kernel (its 1 KB tgmem, declared in the KC kernel but unused, measured
  +5 %: 19.62 vs 18.73 ms).
- **all-invalid block skip**: after the `kmode` barrier, `if (KC && simd_all(kmode[lane] < 0))`
  skip the block (with a barrier before `continue` to keep the loop's barrier cadence). Invalid
  keys score -inf → p = 0, m/l/acc unchanged, so this is bit-identical (it also skips the 4
  window blocks for rows whose window holds nothing, which is most rows in the chunk).

`libr4d/r4d_ds41_attn_metal.mm` — `g_pipe_nax_lf8_old`, `attn_kc_on()` (`RADIANCE_ATTN_KC=0`
selects the old kernel, read once like `RADIANCE_MOE_QXQ`), and the dispatch picks it for lf8
prefill. `ds_attn_sparse_sink_nax_lf8_old` = `impl<true,false>`: slice 99's e4 table, two key
reads and no skip (the A/B arm and the rollback). `ds_attn_sparse_sink_nax_bf` = `impl<false,true>`.

## 4. Row bench (`~/m128/bench128.mm`; log `m128/bench128_final.log`)

Real chunk geometry (M rows, H=64, D=512, win=128, topk=512, lf8, 4 TGs a row, `sel` random
valid prefix then -1, wused=128, best of 3×2), compared bit-for-bit against the slice-99 kernel:

| shape | slice 99 ms | slice 128 ms | speedup | bitdiff |
|---|---:|---:|---:|---|
| M=6144, 512 valid sel, ratio 1 | 29.46 | **18.61** | **1.58×** | 0 / 201 326 592 |
| M=6144, 512 valid sel, ratio 2 | 29.27 | **18.48** | **1.58×** | 0 |
| M=6144, 256 valid sel, ratio 1 | 20.83 | **10.02** | **2.08×** | 0 |
| M=6144, 256 valid sel, ratio 2 | 21.01 | **10.16** | **2.07×** | 0 |
| M=2048, 512 valid sel, ratio 1 | 9.54 | **5.82** | 1.64× | 0 / 67 108 864 |
| M=2048, 256 valid sel, ratio 1 | 7.07 | **3.32** | 2.13× | 0 |

`ds_attn_sparse_sink_nax_lf8_old` reads 29.57 / 29.44 ms — the base numbers — so the knob's arm
is the old kernel. 0 non-finite anywhere.

## 5. Engine A/B (same binary, `RADIANCE_ATTN_KC=0` vs `1`, `--profile-ops`, `:8020`)

Two pairs of fresh serves, doc-2337 then 22k-22202 each (`~/m128/prof128ab2.sh`), `:8000` daily
untouched (`already held` 181.4–184.7 GiB in all four), 4 chunks summed (`prof128_[gh]_kc[01].log`):

| 22k chunk | KC=0 (slice 99) | KC=1 | Δ |
|---|---:|---:|---:|
| `attn_sparse_sink`, g / h | 3233 / 3225 ms | **2372 / 2376** | **−26.6 / −26.3 %** |
| — ratio 1, ms/call (20 calls) | 13.1 / 13.1 | **9.5 / 9.5** | −27.5 % |
| — ratio 2, ms/call (18 calls) | 29.7 / 29.7 | **21.6 / 21.6** | −27.3 % |
| chunk 1 only, attn | 803 / 804 | **585 / 586** | −27.2 % |
| chunk total (4 chunks), g / h | 13159 / 13126 | **12263 / 12273** | **−6.8 / −6.5 %** |
| `prompt_ms` 22k, g / h | 13859.0 / 13798.4 | **12967.0 / 12965.7** | **−6.4 / −6.0 %** |

The 4th chunk (3770 rows) has r1/r2 at 0.61× the per-call of the 6144-row chunks, as expected.
Numbers shift ±5 % run to run (an earlier pair with a coarser knob: 749→604 ms), so the two
pairs are reported together; the family and chunk deltas agree with the row bench.

## 6. Kbench / exactness

Same Mac build (`scripts/mac/mac-build.sh`, libr4d relinked), `rad-kbench --kernels libr4d,libref`
(`~/m128/kb128.sh`, log `m128/kb128_final.log`): rows_ggml 22/22 (1.824e-06), rec78 40/40
(4.418e-05), rec91c_attn_m3 56/56 (1.635e-04), rec91c_attn 144/144 (4.236e-04), rec74 29/30 +
`--op index` 10/10 (pre-existing `mhc_mix hc=8` exact fail, 2.843e-03), rec93b_prefill 16/16
(7.390e-03 — cases 6/7 are the NAX bf and lf8 kernels, so both new paths are exercised), rec97
4/4 (7.390e-03). `RADIANCE_ATTN_KC=0` gives the **same** numbers on rec93b (16/16 7.390e-03),
rec91c_attn (144/144 4.236e-04) and rec91c_attn_m3 (56/56 1.635e-04); the rec91c floors differ
from the 1.161e-04 / 3.261e-09 127 cited but are identical on both arms (not this change).
`e4a` == `ds_e4m3` on all 256 codes (`~/m128/probe_e4f`). The exactness oracle for the new path
is the row bench (bitdiff 0: the outputs are the slice-99 kernel's bits) and the kbench rows.

## Files

- `libr4d/r4d_ds41_attn.metal` — `e4a`, `load_key4k`, `ds_attn_sparse_sink_nax_impl<LF8,KC>`
  (`tkey`, skip), `ds_attn_sparse_sink_nax_lf8_old` (+~90 lines).
- `libr4d/r4d_ds41_attn_metal.mm` — `g_pipe_nax_lf8_old`, `attn_kc_on`, dispatch (+20 lines).
- Evidence (host scratch `~/.hermes/cache/scratch/m128/`, Mac `~/m128/`): `bench128.mm`,
  `bench128_final.log`, `probe_e4f.mm`, `probe_k32.mm`, `prof128.log`, `prof128_ab*.log`,
  `kb128.sh`, `kb128_final.log`, `prof128.sh`, `prof128ab2.sh`.
- Gate: code **cb41d7ec42eda999** PASS on `c065b27b`; report/task/MEMORY final gate **b2db64f34d053498** PASS on `93b6d300`.
  Fork `night/128-prefill-attn` pushed; no merge.
