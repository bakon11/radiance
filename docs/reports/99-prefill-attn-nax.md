# 99 — Prefill ≥ 1000: Metal 4 tensor attention (NAX) re-landed — doc text re-baselined

**Result:** re-landed the 93 Metal 4 tensor-attention path in `libr4d/r4d_ds41_attn.metal` +
`libr4d/r4d_ds41_attn_metal.mm` (16 heads/threadgroup, `matmul2d` bf16, online softmax). Row bench
at the 93 doc shapes (`M=2337`, H=64, win=128, topk=512, ratio 2) gives **2.49× vs mh4** on
`~/m93/test_attn_nax` (confirming the 93 2.4× number) and **1.32× vs the current mh8 path** on the
merged source; ratio 1 is **1.49× vs mh8**. Paired quiet battery in the held-176 window (TF
`requests_running` 0 pre/mid/end, sampled max 0): base 98-tip `b1` doc prefill
`2337/3895.5 ms = 599.93 tok/s`; slice `s1` **3624.5 ms = 644.77** (+7.0 %), `s1b`
**3619.0 ms = 645.76** (+7.1 %), decode/code unchanged (0.03994/0.05234 vs 0.04008/0.05239).
Profile table 0: `attn_sparse_sink` **697.7 → 423.1 ms (−39.4 %, 1.65×)**, table 0 total
5409.2 → 5139.3 ms (−5.0 %), prompt_ms 5924.9 → 5648.7 ms (−4.7 %). Doc text changed:
**443 / `940076c3`** (was 393 / `1ac81e4f`; now identical to `m90_battery.json`), other five
contents stay m90. Stretch 700/1000 missed. Branch `night/99-prefill-attn-nax` (base
`night/98-prefill-moe-1k` @ `d6efc0e2`); no merge. Code commit `6cd7f866` gate
**`b3af5ec194823fd3` PASS** (26.9 s); report/task commit `a5c54387` final gate
**`2c41dab82006f5ea` PASS** (26.0 s); citation commit follows.

## Code diff (exact, 300 lines added)

- `libr4d/r4d_ds41_attn.metal` (+273): the 272-line `#if __METAL_VERSION__ >= 400` NAX block from
  `d5198ed9` (namespace `ds_nax`: `frag_home`, `frag_get_q`, `frag_put_out`, `mma_16x32`,
  `row_max/row_sum`, `load_key4<LF8>`, `ds_attn_sparse_sink_nax_impl<LF8>` with `koff/kmode/e4`
  staging, cooperative `matmul2d(16,32,16)` fragments, online softmax) re-appended after
  `DS_ATTN_MH8_KERNEL(ds_attn_sparse_sink_mh8_640, 640)`. No change to mh4/mh8 bodies.
- `libr4d/r4d_ds41_attn_metal.mm` (+27): two optional pipelines `g_pipe_nax_lf8` /
  `g_pipe_nax_bf` loaded after the mandatory pipes only when `g_init_ok` (MSL 4 source compiled);
  dispatch in `attn_sparse_m` before mh8:
  `small && pn && q->shape[0] >= 64 && (H % 16) == 0`, grid `(H/16, M)`, 128 threads,
  `lf8 ? g_pipe_nax_lf8 : g_pipe_nax_bf`; returns directly. If the NAX kernels are absent
  (`__METAL_VERSION__ < 400` compile fallback), `pn` is nil and the existing mh8 branch runs
  unchanged (fallback, not a dead-code path).
- No new kbench fixture: `rec93b_prefill` attention cases 6/7 (M=65, H=64) now execute
  `nax_bf` (ratio 0, no compression) and `nax_lf8` (ratio 2, `e4m3_e4m3_16`, nk=32);
  `rec91c_attn*` attention rows take NAX where M≥64/H%16=0.

## Bench first (row bench, Mac `~/m99`, before the build)

`~/m93/test_attn_nax` reads `~/m93/attn_nax_test.metal`; M=64/256/2337, ratio=2, H=64, win=128,
topk=512, cslot=272, lf8/comp on, 4 reps, old `ds_attn_sparse_sink_mh4_768` vs
`ds_attn_sparse_sink_nax_lf8`:

| M | mh4 ms | nax ms | speedup | mh4/nax bitdiff |
|---:|---:|---:|---:|---:|
| 64 | 2.09 | 0.82 | **2.53×** | 170 / 2,097,152 (0.008 %) |
| 256 | 3.29 | 1.62 | **2.04×** | 647 / 8,388,608 (0.008 %) |
| 2337 (doc shape) | 26.30 | 10.56 | **2.49×** | 5360 / 76,578,816 (0.007 %) |

Merged-source harness `~/m99/bench_attn99` (loads `~/m99/attn_merged.metal` = tree
`r4d_ds41_attn.metal` at `6cd7f866`, MSL 4; min of 6–8 interleaved rounds; checks mh8/nax output
diff) — the current tree's baseline is mh8, not mh4:

| M, ratio | mh4 ms | mh8 ms | nax ms | vs mh4 | vs mh8 | mh8/nax bitdiff |
|---:|---:|---:|---:|---:|---:|---:|
| 64, 2 | 1.20 | 0.65 | 0.52 | 2.32× | 1.25× | 170 (0.008 %) |
| 256, 2 | 2.72 | 1.81 | 1.58 | 1.72× | 1.15× | 647 (0.008 %) |
| 2337, 2 | 22.23 | 13.98 | 10.56 | 2.10× | **1.32×** | 5360 (0.007 %) |
| 2337, 1 | 27.23 | 17.97 | 12.02 | 2.27× | **1.49×** | 14350 (0.019 %) |

So the 93 ~2.4× claim is reproduced against mh4; the whole-doc-speed lever is 1.32–1.49× against
the scalar mh8 kernel that landed later in 93 (the profile confirms 1.65× combined). Log:
host `~/.hermes/cache/scratch/m99/artifacts/bench99.log`, Mac `~/m99/bench99.log`.

## kbench (Mac `~/m99f/snap`, `--kernels libr4d,libref`)

`rad-kbench --home ~/m99f/snap/radiance_home --fixture ... --all-rows` as in 98 (`~/m99f/kb99.sh`,
log `~/m99f/kbench_final.log`, host copy `.../m99/artifacts/kbench_final.log`):

- `rows_ggml.rkb` **22/22**, worst rel_l2 `1.824e-06`
- `rec78.rkb` **40/40**, worst `4.418e-05` (40 capped)
- `rec91c_attn_m3.rkb` **56/56**, worst `3.261e-09` (180 capped, 4 vacuous)
- `rec91c_attn.rkb` **144/144**, worst `1.161e-04` (4 vacuous; was `4.507e-05` before NAX —
  the attention rows now take NAX and its reduction order gives a larger rel_l2, still pass)
- `rec74.rkb` **29/30**, worst `2.626e-03` (pre-existing `mhc_mix` hc=8), `--op index` **10/10**
  exact
- `rec93b_prefill.rkb` **16/16**, worst `7.390e-03` (attention cases 6/7 exercise
  `nax_bf`/`nax_lf8`)
- `rec97_nax_i8.rkb` **4/4**, worst `7.390e-03`

## Quiet battery (paired 98-tip base + slice, held-176 warm window)

Both rows run `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>` on `:8020` only; the
serve is killed after each row (`lsof -nP -iTCP:8020` empty afterwards). TF `:8000` was never
stopped/restarted: `tensorfold:requests_running` is **0** at qpre/qmid/qpost and sampled every
0.3 s throughout (all 287/310/262 samples zero, max 0). State prepared by 2×220 GiB anonymous
touch plus `dd if=<model>.rad of=/dev/null bs=1m count=180000` (97 report warm); final window:
`already held 178.58 / 178.69 / 178.78 GiB`, `elastic 306.24 / 306.13 / 306.03 GiB`, inactive
~10.3M pages (warm page cache). Commands: `BIN=~/m98f/snap/radiance` or `~/m99f/snap/radiance`
`~/m98/bat98b.sh <tag> ~/m99`; quiet JSONs under Mac `~/m99/` and host
`~/.hermes/cache/scratch/m99/artifacts/`.

| row (snapshot) | UTC start→end | held / elastic | doc prefill 2337 (column A) | doc decode 128 | code 128 |
|---|---|---|---:|---:|---:|
| base `b1` (`m98f`) | 09:25:58→09:26:10Z | 178.58 / 306.24 GiB | 2337/3895.5 ms = **599.93** | 128/3193.6 = **0.04008** | 128/2443.5 = 0.05239 |
| **slice `s1`** (`m99f`) | 09:26:31→09:26:44Z | 178.69 / 306.13 GiB | 2337/3624.5 ms = **644.77** | 128/3204.8 = **0.03994** | 128/2445.7 = 0.05234 |
| **slice `s1b`** (`m99f`) | 09:27:05→09:27:19Z | 178.78 / 306.03 GiB | 2337/3619.0 ms = **645.76** | 128/3205.3 = **0.03993** | 128/2444.5 = 0.05236 |

No regression: column A doc prefill `s1` 644.77 ≥ `b1` 599.93 (+7.0 %), `s1b` 645.76 ≥ `b1`
(+7.1 %); doc decode 0.03994/0.03993 vs base 0.04008 (−0.36 % / −0.37 %, noise); code
0.05234/0.05236 vs base 0.05239 (−0.09 % / −0.04 %, noise). Rows at held ~325 were very noisy
(slice 314–541 tok/s in four runs) and are not used; the held-176 pair is the good window.

### Six contents (slice `s1`, `s1b` byte-identical; five stay m90)

| tag | len | md5 |
|---|---:|---|
| 29x37 | 4 | `390e982518a50e280d8e2b535462ec1f` (m90) |
| haiku | 87 | `b9744b105e723358c8b28c2b4e0405ca` (m90) |
| 17x23 | 28 | `78fde286d6e432c45c766b7b08d46512` (m90) |
| hello | 26 | `a771e39869e1d51f4502a605d202385f` (m90) |
| code | 480 | `c2f6cbc45129cc5d1c841fc71514343d` (m90) |
| doc | 443 | `940076c365b619ba8aa24cb8690d698e` (was 98's 393 / `1ac81e4f`; equals m90's doc) |

`s1`/`s1b` are byte-identical for all six; the earlier slice rows at held ~325 also had doc
443/`940076c3`, so doc is deterministic. Only doc changes: the NAX reduction order cancels 98's
MoE text drift and lands on m90's pre-98 doc byte-for-byte.

## Profile before/after (`prof97.sh`, doc 2337, max_tokens 4, qpost=0, `:8020` only)

Before = `~/m98f/snap` (98 final build), after = `~/m99f/snap` (this slice). Commands and outputs:
`~/m99/prof_before99.log`/`prof_before99.txt`, `~/m99/prof_after99.log`/`prof_after99.txt` (host
copy `.../m99/artifacts/`). Before serve `up=1 qpre=0 held=178.79/306.03`, `prompt_ms 5924.88`;
after `up=1 qpre=0 held=319.11/165.70`, `prompt_ms 5648.73` — after is under more residency
(held 319 vs 179), conservative for the slice. Table 0 (first prefill dump; 5 dumps total):

| family (table 0) | before | after | delta |
|---|---:|---:|---:|
| `attn_sparse_sink` | 697.7 ms | 423.1 ms | **−274.6 ms (−39.4 %, 1.65×)** |
| `moe_gemm_ggml` | 1030.0 ms | 1037.3 ms | +7.3 (no code change) |
| `gemm_nt_ggml` | 893.2 ms | 894.3 ms | +1.1 (no code change) |
| `token_map` | 1682.9 ms | 1678.3 ms | −4.6 (unchanged; event-pair/page-cache artifact) |
| table 0 total (dump `total`) | 5409.2 ms | 5139.3 ms | **−269.9 ms (−5.0 %)** |
| prompt_ms (doc 2337) | 5924.9 ms | 5648.7 ms | **−276.2 ms (−4.7 %)** |

Only `attn_sparse_sink` has a code change; its −274.6 ms matches the total −269.9 ms. Ratio split
of the changed rows (matched subset): ratio=1 374.3→226.3 ms, ratio=2 315.6→193.2 ms (40 calls
each direction; full family total 697.7→423.1). The `token_map` row is the same in both runs
(1682.9 vs 1678.3 ms; 98's table 0 read −0.199 ms for it — profiling event-pair/timing state), so
absolute table totals are not comparable with 98's 3636 ms; shares and the only-changed-family
delta are.

## Gate

- Code commit `6cd7f866` gate **`b3af5ec194823fd3` PASS** (build-host 177/177 tests, build-mac,
  smoke-mac, 26.9 s).
- First gate on this worktree failed only build-host tests 69 `text_test`, 84 `quant_test`,
  86 `recipe_test`, 103 `front_test` — the 98 ccache note: `CCACHE_BASEDIR` makes `__FILE__`
  relative; those four objects were rebuilt with `CCACHE_DISABLE=1` (no repo change), all 177
  tests pass, then the gate PASSed. Report/task/MEMORY commit `a5c54387` is the final gate
  commit: final gate **`2c41dab82006f5ea` PASS** (26.0 s, 3 steps); its digest is cited in
  Result by the following citation commit (as in 98).

## Risks / limits

- NAX requires MSL 4 + MPP; on a default-version fallback compile the `#if __METAL_VERSION__ >= 400`
  kernels are absent, the optional pipes stay nil, and mh8 serves M≥64/H%8=0/nk≤640 (unchanged
  path). NAX also serves H%16=0 with 641≤nk≤768, which mh8 did not.
- NAX reduction order differs from mh8: random-shape bitdiff 0.007 % (ratio 2) / 0.019 %
  (ratio 1) of outputs; doc text moved to 443/`940076c3`; the five other contents stay m90.
- The Mac memory state makes absolute prefill swing (rows at held ~325 ranged 314–541 tok/s);
  the held-176 pair is the quoted evidence. `token_map` table-0 timing was inflated in both
  99 profiles (unchanged), unlike 98's profile; only the attention family delta is used.
- No new fixture; `rec91c_attn` worst rel_l2 rose to `1.161e-04` (still pass) because attention
  rows now take NAX. Stretch doc ≥700 (measured 645.8 max) and ≥1000 are missed.

## Files changed

- `libr4d/r4d_ds41_attn.metal`, `libr4d/r4d_ds41_attn_metal.mm`
- `docs/reports/99-prefill-attn-nax.md`, `tasks/99-prefill-attn-nax.md`
- `MEMORY.md` (one line)
