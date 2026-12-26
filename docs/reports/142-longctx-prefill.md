# 142 — long-context prefill (130k–176k prompts): `index_score` is the growth term, q4/uint2 loads

**Result:** on the 130k prompt (`130 099` pt, cache 0, quiet `:8020`, `--profile-ops`, daily
config, spec ON) the growth term is **`index_score`**: **19 700.4 ms of the 73 677.7 ms 21-chunk
prefill (26.7 %)** vs 2.6 % of chunk 0; per-chunk it rises linearly with the live reach
**191 → 1 780 ms** (chunk 0 → 19) while every other family is flat (`moe_gemm_ggml` 831–854,
`attn_sparse_sink` 427–444, `gemm_nt_ggml` 382–386, `gemm_nt_f32` 196, `mhc_mix` 124 ms a chunk;
`index_topk` only 1 125 ms = 1.5 % total, `index_candidates` 259 ms). Landed in
`libr4d/r4d_ds41_attn.metal` + `_metal.mm`: **`ds_index_score_q4`** — the H=32 lf8 fast path keeps
q in an aligned `threadgroup uint4 q4[512]` and reads it as one 128-bit threadgroup load per 4 `i`
words (4× fewer q loads) and reads the key as one `uint2` per 4 `i` instead of 8 byte loads; same
fma operands and per-`d` order, **bit-exact** (row bench diff 0 on 33 305 344/44 800 000 outputs;
kbench rec74 `--op index` 10/10 exact 0.000). Plus a host grid.y headroom for long prefill
(`M >= 64` and LIVE `C >= 32768`: `parts = min(128, 8192/M, C/256)`, M=256 → 32 vs old 8,
bit-equal columns). **130k `index_score` family 19 700.4 → 15 512.2 ms (−21.3 %)** (per-chunk
−19.7 … −21.8 %; 4-chunk window 16–19 6 590.8 → 5 171.4 = **−21.5 %**), whole-prompt prefill
device sum 73 677.7 → 69 756.4 ms (−5.3 %), **profiled `prompt_ms` 75 315.1 → 71 379.7 ms
(−5.2 %)**; **unprofiled 130k `prompt_ms` 73 367.8 → 68 993.6 ms (−5.96 %, 3 767→3 885 tok/s
profiled 1 772.8→1 885.2)**; **175k verify 109 438.9 → 101 571.8 ms (−7.19 %)**; **22k check
13 057.8 → 12 929.6 ms (−0.98 %, no regression)** and spec-OFF 22k 10 590.7 → 10 472.8 ms
(−1.11 %) with **content md5 `7e6de7fe…` byte-identical**. Rollback knob
**`RADIANCE_INDEX_SCORE_Q4=0`** (env, read once; restores slice 101's `ds_index_score` kernel and
slice-129 parts). Kbench floors unchanged (rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56,
rec91c_attn 144/144, rec74 29/30 pre-existing + index 10/10, rec93b 16/16, rec97 4/4, rec113 8/8,
rec116 8/8, rec121 8/8, rec140 12/12, rec141 14/14). No merge.

## 1. Profile at 130k — the growth term

Fresh `:8020` serve (daily config, `profile-ops: true`, `RADIANCE_PROFILE_EVERY=1`,
`RADIANCE_INDEX_SCORE_Q4=0` / tip 36b4b019, prompt `p130150` = 130 099 tokens, `max_tokens 4`;
`:8000` daily untouched, qwatch 440 samples max `requests_running` 0). 21 prefill chunks
(6 144 tokens each + a 1 075-token tail). The tip `base36` log matches the old-kernel arm `q0`
(19 729.1 / 19 700.4 ms `index_score`), so the same-binary A/B below is the "after" pair.

Per-chunk `index_score` at the tip (ms, chunk 0..20): 191.2, 223.9, 313.8, 398.9, 483.1, 572.2,
656.5, 742.0, 829.1, 914.2, 999.3, 1 085.0, 1 172.8, 1 255.9, 1 343.5, 1 432.9, 1 514.8, 1 602.7,
1 693.6, 1 779.6, 495.2 — linear in live `C` (proportional to rows × compressed reach; 6 indexer
layers = 3 ratio-1 + 3 ratio-2, 24 row_part runs of 256 rows each). Every other family holds
(`attn_sparse_sink` 427 → 444 ms/chunk, +4 %, flat per call; `moe_gemm_ggml` 845, `gemm_nt_ggml`
382, `gemm_nt_f32` 196, `mhc_mix` 124; `index_topk` 18.6 → 104.8 ms/chunk = 1 125.0 ms total;
`index_candidates` 259.0 ms total).

### Family table, 130k before → after (`q0` old kernel+parts → `q1b` new; same binary)

Whole 21-chunk prefill (device sums, positive rows):

| family | before ms (%) | after ms (%) | Δ |
|---|---:|---:|---:|
| **`index_score`** | **19 700.4 (26.7 %)** | **15 512.2 (22.2 %)** | **−21.3 %** |
| `moe_gemm_ggml` | 18 043.0 (24.5 %) | 18 035.3 (25.9 %) | −0.0 % |
| `attn_sparse_sink` | 9 268.1 (12.6 %) | 9 271.8 (13.3 %) | +0.0 % |
| `gemm_nt_ggml` | 8 114.8 (11.0 %) | 8 136.1 (11.7 %) | +0.3 % |
| `gemm_nt_f32` | 4 161.8 (5.6 %) | 4 162.8 (6.0 %) | +0.0 % |
| `mhc_mix` | 2 634.5 (3.6 %) | 2 637.2 (3.8 %) | +0.1 % |
| `gemm_nt` | 2 248.0 (3.1 %) | 2 258.9 (3.2 %) | +0.5 % |
| `token_map` | 1 999.4 (2.7 %) | 2 004.5 (2.9 %) | +0.3 % |
| `embed_lookup_ggml` | 1 404.6 (1.9 %) | 1 630.6 (2.3 %) | +16.1 % (host page-fault noise) |
| `rope_rows_roundtrip` | 1 240.1 (1.7 %) | 1 239.2 (1.8 %) | −0.1 % |
| `index_topk` | 1 125.0 (1.5 %) | 1 123.9 (1.6 %) | −0.1 % |
| `moe_gather_inv` | 1 022.5 (1.4 %) | 1 022.5 (1.5 %) | −0.0 % |
| `mhc_post_collapse_rmsnorm` | 974.8 (1.3 %) | 975.9 (1.4 %) | +0.1 % |
| `index_candidates` | 259.0 (0.4 %) | 261.7 (0.4 %) | +1.0 % |
| **all families (pos sum)** | **73 677.7** | **69 756.4** | **−5.3 %** |

4-chunk window at long reach (chunks 16–19, live C ≈ 104k–127k):

| family | before ms (%) | after ms (%) | Δ |
|---|---:|---:|---:|
| **`index_score`** | **6 590.8 (39.9 %)** | **5 171.4 (34.1 %)** | **−21.5 %** |
| `moe_gemm_ggml` | 3 361.4 (20.3 %) | 3 366.2 (22.2 %) | +0.1 % |
| `attn_sparse_sink` | 1 773.0 (10.7 %) | 1 774.6 (11.7 %) | +0.1 % |
| `gemm_nt_ggml` | 1 523.4 (9.2 %) | 1 532.1 (10.1 %) | +0.6 % |
| `gemm_nt_f32` | 783.5 (4.7 %) | 784.1 (5.2 %) | +0.1 % |
| `mhc_mix` | 495.2 (3.0 %) | 496.4 (3.3 %) | +0.2 % |
| `gemm_nt` | 403.0 (2.4 %) | 403.1 (2.7 %) | +0.0 % |
| `index_topk` | 384.5 (2.3 %) | 385.6 (2.5 %) | +0.3 % |
| `rope_rows_roundtrip` | 233.3 (1.4 %) | 233.8 (1.5 %) | +0.2 % |
| `moe_gather_inv` | 192.9 (1.2 %) | 193.4 (1.3 %) | +0.3 % |
| `mhc_post_collapse_rmsnorm` | 183.8 (1.1 %) | 183.9 (1.2 %) | +0.1 % |
| `index_candidates` | 92.9 (0.6 %) | 93.6 (0.6 %) | +0.8 % |
| **4-chunk pos sum** | **16 523.4** | **15 162.2** | **−8.2 %** |

The 22k table from 136 is unchanged in shape (chunk 1 `index_score` 53.3 ms at C≈6k, chunk 4
270 ms); the growth at 22k (53→270 ms) extrapolates linearly to the 191→1 780 ms measured here.
The only growth term is `index_score` (rows × compressed reach); attention is flat per call,
MoE/dense are flat per chunk.

## 2. Probe / row bench at the chunk shape (`~/m142/bench_final142b`, 15-rep median)

First decomposition at M=256, C=130 099, ratio 1, slot 144, cbs 1/ratio, H=32, kf8 (production
`.metal`, 9 reps; `bench_probe*142`): base 17.85 ms; `nokey` 15.86 +11 %; `noq` 11.45 (key decode
kept, q loads/extracts replaced by constants); `noscale` 17.76 (+0.5 %); `lint` (e4 lookup
replaced by byte cvt) 17.32 (+3 %); `kvec` (uint4 key loads) 14.64 (1.22×); `qv4` (uint4 q loads)
14.50 (1.23×); `qv4e` (arithmetic e4a) 16.81 (1.06×); `qf4` (float q, 16 KiB tgmem) 18.37
(0.97× — occupancy: same 8 KiB q keeps the TG budget); two-pass qf16 19.6 (0.91×, key decode
twice); 2-column per thread 18.88 (0.95×, 64 accumulators spill). The landed kernel combines the
two wins that did stack in instruction count without changing registers/occupancy: aligned uint4
q loads + uint2 key loads (`qv4ak2`).

Row bench old `ds_index_score` → **`ds_index_score_q4`** (bitdiff 0 on every case):

| shape | ratio 1 old → new (parts 8) | speedup | ratio 2 old → new (parts 8) | speedup |
|---|---:|---:|---:|---:|
| M=256, ctx 22 147 | 3.223 → 2.625 ms | **1.228×** | 1.795 → 1.497 ms | **1.199×** |
| M=256, ctx 64 150 | 8.884 → 7.163 ms | **1.240×** | 4.841 → 3.945 ms | **1.227×** |
| M=256, ctx 130 099 | 17.842 → 14.322 ms | **1.246×** | 9.814 → 7.801 ms | **1.258×** |
| M=256, ctx 175 000 | 23.864 → 19.162 ms | **1.245×** | 12.644 → 10.403 ms | **1.215×** |

parts sweep (ctx 130 099): old base p8 17.842 / p16 17.618 / p32 17.464 ms; new p8 14.322 /
p16 14.246 / p32 14.130 ms (ratio 1), ratio 2 new p8 7.801 / p16 7.777 / p32 7.712. **Bitdiff
0** on 33 305 344 (130k r1), 16 422 400 (64k), 16 652 544 (130k r2), 44 800 000 (175k r1),
22 400 000 (175k r2), plus 22k r1/r2 outputs across p8/p16/p32, non-finite 0.

## 3. Landed change

- `libr4d/r4d_ds41_attn.metal` — new kernel **`ds_index_score_q4`** (same signature/struct as
  `ds_index_score`): in the `H == 32 && kf8` fast path q is stored in
  `threadgroup uint4 q4[512]` (`threadgroup u32* qsu` writes it as before) and read as
  `q4[e * 16 + (i0 >> 2)]` once per 4 `i`; the key's 8 dims per `i0` group are one aligned
  `uint2 kw` (`b + 2*i0`, 8-byte aligned since slot 144) decoded with the same `e4` table and
  scale; the 8 fma per `(e, i0)` keep the old per-`d[e]` order (`i0..i0+3`, lo then hi), so the
  result is the old kernel's bits. Generic path and tail fill unchanged.
- `libr4d/r4d_ds41_attn_metal.mm` — `P_SCORE_Q4` (`ds_index_score_q4`), `index_score_q4_on()`
  (`RADIANCE_INDEX_SCORE_Q4=0` = rollback/A-B arm, read once), dispatch in `index_score_m`;
  and long-context parts headroom: when `index_score_q4_on() && M >= 64 &&
  sc->shape[1] >= 32768`, `want = 8192/M` and `cols = C/256` (M=256 → parts 32, every part ≥256
  columns), else slice 129's `2048/M`, `C/64`. 22k rows (C < 32k) and decode stay on slice 129's
  parts; every column is still written by one part, so the score is bit-equal.
- No **new** fixture: `index_score_q4` is the same op row `index_score`; `rec74 --op index`
  (10/10 exact 0.000 on default and `RADIANCE_INDEX_SCORE_Q4=0`) runs the new kernel, and the
  row bench (bitdiff 0 across all M=256/ratio/ctx/parts shapes) is the exactness oracle.
  `rec93b_prefill` (M=65) and `rec91c` exercise the generic/H!=32 path identically.

## 4. Quiet `:8020` engine A/B (`:8000` daily pid 79736 untouched, qwatch max 0)

Fresh serve per arm, daily config `:8020`; qwatch sampled `:8000` `vllm:num_requests_running`
every 0.2 s: **nonzero 0** in every arm (`qwatch_ab_a0/b1`, `qwatch_prof_q0/q1/q1b`,
`qwatch_aboff_o0/o1`; samples 968–1027 / 405–445). Arms differ only in env
`RADIANCE_INDEX_SCORE_Q4=0` (old kernel + old parts) vs default.

**Unprofiled (`ab142.sh`, `max_tokens 4`, fresh prompts, cache 0):**

| prompt | old `prompt_ms` | new `prompt_ms` | Δ | old → new tok/s |
|---|---:|---:|---:|---:|
| 22 081 (spec ON) | 13 057.8 | **12 929.6** | **−0.98 %** | 1 691 → 1 708 |
| 130 064 (spec ON) | 73 367.8 | **68 993.6** | **−5.96 %** | 1 773 → 1 885 |
| 175 131 (spec ON) | 109 438.9 | **101 571.8** | **−7.19 %** | 1 600 → 1 724 |

**Profile-ops (`prof142.sh`, 130 099 pt):** `q0` `prompt_ms` 75 315.1 → `q1b` 71 379.7 ms
(−5.2 %, 1 727 → 1 823 tok/s), prefill pos sum 73 677.7 → 69 756.4 ms (−5.3 %), `index_score`
19 700.4 → 15 512.2 ms (**−21.3 %**), all other families flat except host `embed_lookup_ggml`
noise (+16 %, profile row noted as page-fault noise). Chunk totals −5 to −10 % across the
prompt; the growth family is the whole delta.

**22k spec-OFF exactness/regression row** (`ab142off.sh`, `max_tokens 16`, deterministic):
old `prompt_ms` 10 590.7 → new **10 472.8 ms (−1.11 %)**, content **md5 `7e6de7fe85a11d871afa0b21c2deb7a4`
identical** (len 90) both arms. Spec-ON content is not seed-pinned per boot (132/135/141 note);
the deterministic md5 and the bit-exact row bench are the exactness oracle.

## 5. Kbench / exactness (`~/m142/kb142b.log`, build 00:53; re-ran on gate build 01:03 `kb142c.log`, same floors)

`rad-kbench --home build/radiance_home --kernels libr4d,libref` on the Mac build of the branch:
`rows_ggml` **22/22** (1.824e-06), `rec78` **40/40** (4.418e-05), `rec91c_attn_m3` **56/56**
(1.404e-04, 4 vacuous), `rec91c_attn` **144/144** (4.236e-04, 4 vacuous), `rec74` **29/30**
(pre-existing `mhc_mix hc=8` exact fail, 2.520e-03), `rec74 --op index` **10/10 exact
0.000e+00** on default **and** `RADIANCE_INDEX_SCORE_Q4=0`, `rec93b_prefill` **16/16**
(1.886e-02), `rec97_nax_i8` **4/4** (1.886e-02), `rec113_dec256` **8/8** (1.652e-05),
`rec116_slots` **8/8** (7.785e-05), `rec121_attn_dec` **8/8** (5.307e-05), `rec140_attn_dec`
**12/12** (5.307e-05, 2 vacuous), `rec141_fuse` **14/14** (1.952e-04) — the 140/141 tip floors.

Note: the shared Mac tree had a **stale `libref.so`/`libr4d.so` object set** from cross-branch
`rsync -a` mtimes (141's libref source mtime 00:14 < objects built 00:18; rec141 initially read
`0 checked, 7 stale`, `o_rope_pos` schema mismatch 9 vs 12 params). Deleting the `libr4d`/`libref`
`.o` and both `.so` and re-running `scripts/mac/mac-build.sh` fixed it; the floors above are from
that clean rebuild. `build/bin/radiance` mtime 00:26 unchanged (plugin-only change),
`libr4d.so` relinked 00:53 and carries `ds_index_score_q4` (strings 2).

## 6. Rollback / gate / notes

- **Rollback knob:** `RADIANCE_INDEX_SCORE_Q4=0` (env, read once in `index_score_q4_on()`)
  restores slice 101's `ds_index_score` kernel and slice-129's parts; default on. No config
  change, no ABI/op/schema change, no fixture. `RADIANCE_INDEX_SCORE_SPLIT` still caps parts.
- `deploy/mac/mac-daily.yaml` untouched; `:8000` daily pid 79736 untouched (and pid 66369 before
  the 00:22 restart); `:8020` killed after every arm; no TF restart; no broad pkill;
  `mac_free_142` touched when done.
- Gate: **`2fcc1384e1045fc4` PASS** on the branch working tree (build-host 202 tests green
  after the known ccache `__FILE__` trap rebuilt `text_test`/`quant_test`/`recipe_test` with
  `CCACHE_DISABLE=1`; build-mac, smoke-mac `radiance-on-mac-ok`).
- Artifacts host `~/.hermes/cache/scratch/m142/`: `attn142p*.metal` probes, `bench142.mm`,
  `bench_probe142*.mm`, `bench_final142b.mm`, `bench_final142*.mm`, `parse_prof.py`,
  `index_stats.py`, `run142.py`, `prof142.sh`, `ab142.sh`, `ab142off.sh`, `qwatch142.py`,
  `prof_base36/q0/q1/q1b.log`, `ab_a0/b1.log`, `aboff_o0/o1.log`, `qwatch_*.json`,
  `kb142.sh`, `kb142b.log`; Mac `~/m142/` (same + `bench142.log`).

## Skipped / risks

- **Family goal met (≥20 %: −21.3 % at 130k), prompt_ms goal −5.96 %** (the task's OR asks
  family ≥20 % *or* prompt ≥8 %; prompt is −6.0 % at 130k and **−7.2 % at 175k**). The
  130k/175k unprofiled rows are single pairs (quiet, `requests_running` 0); run-to-run variance
  is ±1–3 % on non-index families, while the index_score cut is consistent across all 21 chunks
  (−19.7 … −21.8 %), the row bench (1.23–1.26×) and kbench.
- Only the H=32 kf8 fast path is reworked; generic path, H!=32, kf8 bf16, and decode (`M<64`
  parts) stay on the old code. `ds_index_score_q4` is a new kernel name but no new fixture (same
  op row `index_score`; rec74 index exact 0/0.000 on both arms; row bench bitdiff 0 is the
  oracle). If a reviewer requires a fixture per new kernel name, the existing rec74 index
  cases already cover the op; a `--record-rows` fixture would need a case hitting H=32/kf8 at
  M=256 (not present in the current fixtures).
- The long-reach parts bump uses `sc->shape[1]` (live compressed width); 22k chunks stay on
  slice-129 parts (C < 32768) and the 22k A/B improved −1.0 % / −1.1 %. Decode parts unchanged.
- q4/uint2 loads assume the index key's 144-byte entry alignment (`kslots = 144` for
  `e4m3_ue8m0_32`, n=128, ratio 1/2: `b + 2*i0` is 16-byte aligned; q4 is a 16-byte-aligned
  threadgroup array). The kernel still uses the same `kp/col` block-table path; any other key
  format takes the generic path.
- Mac shared-tree stale-object trap (see §5): any later `build-mac` on a tree with older source
  mtimes can reuse stale 140/141 objects — our forced clean rebuild fixed this tree; a future
  branch switch may need `find build/{libr4d,libref} -name '*.o' -delete` again.
