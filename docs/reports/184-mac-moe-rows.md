# 184 — Mac prefill MoE: staging-load rework + hot-first expert dispatch (`moe_gemm_ggml`)

**Status:** done — row bench MET (gate_up iq2 real **1.064×** ≥5 %, every other shape ≥1.015×, bit-identical diff 0), paired quiet A/B MET (130k **−2.09 %** vs −2.0 % bar, 64k **−1.29 %** ≤ base), kbench floors same as base, code gate PASS `8bc1d3849c0a75ae` on `d1f41e79`, docs-tip gate PASS `6b42428fae1e356d` on `32bbe040` (final tip re-gate recorded in final answer); stretch (−10..−15 % family) not met (MoE kernels ~1.03–1.064×). No merge.
**Size:** L · **Base:** `night/183-mac-indexer-nax-gather` @ `315ca342` · **Branch:** `night/184-mac-moe-rows` · **Date:** 2026-12-31

## 1. What changed

- **`gg_q128_stage64c` + `gg_nax_moe_dev_iq2/iq3_q128w2`** in `libr4d/r4d_ds41_ggml_i8.metal` (+159 lines):
  the slice-146 256-thread staging path (`gg_q128_stage64`) duplicates each weight unit load across
  the `par`/`hf` pair (16 B per thread per unit); `stage64c` assigns one 32-K unit per thread, decodes
  all four G groups, takes `d_max` via `simd_shuffle_xor` 1/2, and cuts per-thread weight loads to
  8 B; same 16×64×128 int8 MMA, same `Q128W_PITCH` 144 double-buffer and same per-128-K fma chain.
- **Hot-first expert dispatch** inside the new kernel macro: `ey = ne − 1 − tg.y` maps the skewed hot
  experts (root-bucket top of routing) to the first threadgroups instead of the last, reducing the
  end-of-grid load-imbalance tail; bit-identical rows, +~2–4 % on real skew over stage64c alone.
- **Host gate** `libr4d/r4d_ds41_ggml_metal.mm`: new `g_pipe_moe_dev_q128w2[2]` pipelines loaded in
  the same core set; `RADIANCE_MOE_Q128W2` default **on**, `=0` restores slice-146 q128w;
  `RADIANCE_MOE_Q128W=0` and `RADIANCE_MOE_Q128=0` still fall back further down the 146/137 chain.
  Gate: `moe_q128w2 && moe_q128w && moe_q128 && N%64==0 && K%128==0`; same grid `(N/64, ne)` × 256
  threads as q128w. Decode bands, m2/hot fallback, M=128 and 182/183 indexer paths untouched.
- **Row bench** `tools/bench184.mm` (+~250 lines committed): real skew dist generator BN/BR/BLO/BHI
  (T=36 871, 347 active, 37 zero, 59 hot>160), uniform 96-row control; gate_up/down iq2/iq3; 2 warmup
  + 9 reps alternating base (146 `gg_nax_moe_dev_iq2/iq3_q128w`) vs new (`..._q128w2`), medians,
  bit-diff/nonfinite/max|d| checks.
- Bounded files: `libr4d/r4d_ds41_ggml_i8.metal`, `libr4d/r4d_ds41_ggml_metal.mm`,
  `tools/bench184.mm`, this report, task card, one MEMORY line.

## 2. Row bench (`tools/bench184.mm`, final source, reps=9, Mac Metal, quiet)

Compiled on Mac from the final `r4d_ds41_ggml_i8.metal` sha256
`b1ad79ba99432cee4a1482727fa8076ed6796d8e3731e11a2f013d4e30707512`
(`~/m184/184_metal_repo.metal`, `bench184f`, output `~/m184/bench184_repo_final.out`),
`Apple M5 Ultra maxTgMem=32768 reps=9`, `real dist T=36871 active=347 zero=37 hot(>160)=59`:

| shape | dist | base ms | new ms | base/new | bit-exact | T |
|---|---:|---:|---:|---:|---|---:|
| gate_up_iq2 | real | 15.570 | **14.630** | **1.064×** | diff 0 / 169 901 568 | 36 871 |
| gate_up_iq2 | uniform96 | 12.162 | 11.569 | **1.051×** | diff 0 / 169 869 312 | 36 864 |
| gate_up_iq3 | real | 15.947 | 15.360 | **1.038×** | diff 0 / 169 901 568 | 36 871 |
| gate_up_iq3 | uniform96 | 12.410 | 12.227 | **1.015×** | diff 0 / 169 869 312 | 36 864 |
| down_iq2 | real | 7.708 | 7.251 | **1.063×** | diff 0 / 188 779 520 | 36 871 |
| down_iq2 | uniform96 | 6.119 | 5.779 | **1.059×** | diff 0 / 188 743 680 | 36 864 |
| down_iq3 | real | 7.752 | 7.518 | **1.031×** | diff 0 / 188 779 520 | 36 871 |
| down_iq3 | uniform96 | 6.200 | 6.069 | **1.022×** | diff 0 / 188 743 680 | 36 864 |

`nonfin 0`, `max|d| 0.0`, `rel_l2 0.0` on every row. Bar ≥1.05× on gate_up iq2 real: **MET** (1.064×);
no slower on the other shapes: all ≥1.015×. (stage64c alone measured 1.037× real gate_up_iq2; reverse
dispatch lifts it to 1.064×; uniform rows stay ≥1.015×.)

## 3. Row / padding audit (real skew generator from bench137/m160)

BN bucket counts 37/67/36/51/59/36/39/59; BR rows 0/261/446/1 213/2 782/2 830/4 812/24 527; total
**T=36 871**: active **347**, zero **37**, hot (>160) **59** holding 24 527 rows (66.5 % of T),
max 1 871, median active 44; 73 experts ≥128 rows (72 >128), 524 128-row chunks, 2 484 16-row tiles.

| gran | padded rows | waste rows | waste % of T |
|---|---:|---:|---:|
| 8  | 38 136 | 1 265 | 3.43 % |
| 16 | 39 744 | 2 873 | 7.79 % |
| 32 | 43 104 | 6 233 | 16.90 % |
| 64 | 50 752 | 13 881 | 37.65 % |
| 96 | 58 464 | 21 593 | 58.56 % |
| 128 | 67 072 | 30 201 | 81.91 % |

An 8-row tail tile can recover at most **1 608 rows = 4.36 % of T** (the 16→8 gap); earlier 8-row
dual-tile prototypes cost ~2.5 % on uniform / regressed iq3/down, so it was not landed. Note the task
brief's "55 hot / 43 zero" differs from the exact m137 bucket-generator recompute here (59 hot /
37 zero; active 347 and T 36 871 match).

## 4. Paired quiet engine A/B (same slice binary, port 8021, spec ON, fresh cache_n=0)

`~/m184/ab184.yaml` = slice 183 A/B config with port 8021 and `radiance-home:
/Users/hlabs1/ai/src/radiance-mac-184/build/radiance_home`; `~/m184/run184.py` sends the same
130 099- and 64 083-token fresh prompts (`~/m183/prompts/p130150_0.txt`, `p64150_15000.txt`), greedy
4. Both arms same binary `~/ai/src/radiance-mac-184/build/bin/radiance`; off arm
`RADIANCE_MOE_Q128W2=0` (slice-146 q128w), on arm default (q128w2). **Quiet window:** daily `:8000`
stopped, `:8000` held by a small python accept-close dummy, `local.tensorfold` boot wrapper parked
(`tensorfold-dsv41.park184`) during the window and restored after; no MLX/eval engine running (the
pre-existing eval wrapper/MLX were gone after the mid-session Mac reboot); one boot per arm
sequentially. Outputs `~/m184/ab184_off.out` / `ab184_on.out`, log `~/m184/ab184_run5.log` v6 section:

| prompt | arm | prompt_tokens | prompt_ms | prompt tok/s | delta vs base | wall_s | content_md5 | content |
|---|---:|---:|---:|---:|---:|---:|---|---|
| 64k | base q128w (`Q128W2=0`) | 64 083 | 18 225.1 | 3 516.2 | — | 18.36 | `757acf6a6c24448cfc3037589952e11d` | `Here is a continuation` |
| 64k | q128w2 default | 64 083 | **17 990.8** | 3 562.0 | **−1.29 %** (bar ≤ base **MET**) | 18.11 | `757acf6a6c24448cfc3037589952e11d` | `Here is a continuation` |
| 130k | base q128w (`Q128W2=0`) | 130 099 | 37 222.9 | 3 495.1 | — | 37.36 | `b4892c858d370a8376d9c5674ed8e573` | `Here are the remaining` |
| 130k | q128w2 default | 130 099 | **36 443.4** | 3 569.9 | **−2.094 %** (bar −2.0 % **MET**) | 36.58 | `c35d2b67749e460696c2afdfec9d1f40` | `Here are the key` |

64k content hash identical; 130k md5 differs across arms (`Here are the key` vs `Here are the
remaining`), but the **same drift appears between two base-kernel boots** (earlier base run gave
`c35d…`, this base run `b489…`) — pre-existing spec-ON greedy nondeterminism, not kernel arithmetic
(row bench diff 0). Stretch (−10..−15 % on family) not met; measured A/B is −2.09 % of the 130k
prompt, consistent with ~6 % off the MoE kernel share.

## 5. kbench floors (final Mac build, `~/ai/src/radiance-mac-184/build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture <rkb> --all-rows`)

Output `~/m184/kbfloors184.out`; fixtures `~/m149/base/data/kbench_rows/*.rkb`, `~/m93b/{rows_ggml,rec78,rec91c_attn_m3,rec91c_attn,rec74}.rkb`, `~/m97/rec97_nax_i8.rkb`.
`rec93b_prefill` **16/16** (worst 1.886e-02); `rec97_nax_i8` **4/4** (1.886e-02, ≤3e-2); `rows_ggml`
**22/22** (1.824e-06); `rec78` **40/40** (4.418e-05); `rec91c_attn_m3` **56/56** (1.404e-04);
`rec91c_attn` **144/144** (4.236e-04); `rec74 --all-rows` **30 checked, 29 passed, 1 failed** (pre-existing
`mhc_mix hc=8` exact miss, 9.284e-08, same as base/off); `rec74 --op index` **10/10 exact 0.0**;
`rec113_dec256` **8/8** (1.652e-05); `rec116_slots` **8/8** (7.785e-05); `rec121_attn_dec` **8/8**
(5.307e-05); `rec140_attn_dec` **12/12** (5.307e-05); `rec141_fuse` **14/14** (1.952e-04). All match
base floors; the new MoE path is exercised by the row bench bit-exactness and engine A/B (kbench
fixtures have M≤65 so they do not reach the prefill q128w band).

## 6. Gate, isolation, daily restore

- Baseline tip `315ca342` already carries gate PASS `cdf3600c1515ee97` (did not rerun).
- Code/final gate: `CCACHE_BASEDIR=$PWD CCACHE_NOHASHDIR=1 CMAKE_ARGS="-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache" bun …/cli.ts gate radiance-mac-184 --repo "$PWD"` → code gate **PASS `8bc1d3849c0a75ae`** on `d1f41e79` (build-host all tests, build-mac `radiance-on-mac-ok`, smoke-mac pass; evidence `…/2027-01-01T03-32-18-631Z-radiance-mac-184-8bc1d3849c0a75ae.json`); docs-only tip `32bbe040` gate **PASS `6b42428fae1e356d`** (evidence `…/2027-01-01T03-35-09-877Z-radiance-mac-184-6b42428fae1e356d.json`); final re-gate after quoting these digests recorded in final answer; a pre-run build-host failure from stale ccache `__FILE__` test
  objects (`text_test`, `quant_test`, `recipe_test`) was fixed by rebuilding those 3 `.o` with
  `CCACHE_DISABLE=1` (no test edits).
- Mac isolation: build only in `MAC_SRC=ai/src/radiance-mac-184`; daily 183 snapshot `~/ai/src/radiance-mac-183`
  and shared `~/ai/src/radiance-mac` untouched; Mistral `:8020` not touched; one engine on Mac at a time
  during A/B (daily stopped, wrapper parked); only one radiance engine on :8000 at end.
- Daily `:8000` restore: dummy killed, `tensorfold-dsv41.park184` renamed back to `tensorfold-dsv41`, local.tensorfold
  KeepAlive launched the pinned `~/ai/src/radiance-mac-135/scripts/mac/serve-mac-daily.sh 8000`
  (pid1423 → radiance pid1433); `/v1/models` 200 and smoke reply `back online.`; `tf-dash-proxy.py` running.
- **Session incident:** an earlier A/B attempt preceded a Mac reboot (uptime 3 min at recovery); boot
  wrappers relaunched daily on `:8000`, the pre-existing MLX eval wrapper was no longer running; after
  reboot we parked/restored the wrapper as above and ran the final A/B quiet. Eval job not restored by us.
- Fork push: `night/184-mac-moe-rows` pushed to fork; verified `git ls-remote fork refs/heads/night/184-mac-moe-rows` == `git rev-parse HEAD`; no merge.

## 7. Caveats

- Row bench is exact bitwise on the kernels; engine A/B content hashes show pre-existing spec-ON greedy
  boot drift (130k differs between arms and between base boots), not kernel arithmetic.
- A/B is one boot per arm sequentially, quiet; the mid-session reboot dropped the background eval job
  and MLX, so the final numbers are cleaner than the earlier contended runs but the machine state
  changed from the parent context (daily/wrappers restored).
- Stretch family −10..−15 % not met; 8-row tail tile audited (≤4.36 % rows) but not landed.
- Payload gate uses `q128w2` only for prefill q128w band; other MoE bands unchanged.
