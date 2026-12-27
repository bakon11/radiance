# 144 — MTP coupled verify: `dspark.fc` bf16 gemm_nt + host `sample_topk`

**Verdict:** **met.** The 172k reasoning request (`reasoning_effort: max`, 26 tools, 72k/173 645
prompt tokens) goes from **3.3–4.4 s/step (0.3 tok/s, ~3.6 s per coupled-verify step)** to
**0.054 s/token** profiled (16 tokens, ttft 101.2 s) and **0.054 s/token** unprofiled (ttft 99.6 s);
the fast non-reasoning arm is unchanged at **0.047 s/token** (task baseline 0.05). Both hot rows
fall: `gemm_nt N=5120 K=15360 bf16 #1965 dspark.fc.weight` 1.4–2.5 s → **0.12–0.22 ms/call** on
decode steps, and host `sample_topk n_vocab=129280 #2105` 785–1267 ms → **1.33–1.94 ms/call**.
Engine log line `MTP coupled verify completed: step 30, 3 bound row(s) over request(s) [1],
kernel spechub_mtp_trav_verify, domain device` present. Gate **`1f45bb46a60862b3` PASS** on code
commit `3c3a7540`; kbench rec140 12/12, rec141 14/14, `data/kernels.rkb --op sample_topk` 7/7
exact. No config change, no new env knob.

## What landed

- **Dense `gemm_nt` takes its operand byte offsets in the args, not in `setBuffer:offset:`**
  (`libr4d/r4d_ds41_dense.metal`, `libr4d/r4d_ds41_dense_metal.mm`): `DsDenseGemm` /
  `DsDenseGemmA` gain `long xoff, woff, yoff` (byte offsets of the three bound bases);
  `ds_gemm_nt_body` and `ds_gn_c4_body` add them to `x`/`w`/`y` first thing, and
  `dense_gemm_m` copies `offs[0..2]` into the args and passes zeros to the dispatch (every
  operand binds at offset 0). Covers every `gemm_nt`/`gemm_nt_f32` row (m1..m8) and the 150 MiB
  `dspark.fc` weight in the ~160 GiB shared weight arena. No arithmetic change: pointer base is
  the same bytes; `bench144` bind-vs-arg outputs **bitdiff 0**.
- **Host `sample_topk` one pass instead of `k` passes** (`libref/ref_sample.cpp`,
  `libavx/avx_sample.cpp`): `ref_sample_topk` used to call `topk_next` once per candidate `r`
  (k = 1024, n_vocab = 129280 → 132 M strided loads per row). Replaced by a single scan that
  maintains the sorted k-set (descending value, ties to the lower index, NaN skipped, holes
  -1 / -inf — the exact `topk_next` contract), O(n_vocab + inserts·k). The libavx copy gets the
  same one-pass change for x86; the Mac host path is libref (`libr4d,libref` loaded).

## Root causes

- **`dspark.fc` — the `setBuffer:offset:` of the weight arena.** The weight is 5120×15360 bf16 =
  150 MiB; at offset 0 the row benches **0.171–0.219 ms** (M=1..6, med). In the engine the same
  weight lives at `woff = 161 780 989 952` (~150.7 GiB) inside the weight arena and is bound with
  `setBuffer:offset:` that far into the MTLBuffer. `bench144` at a 4 GiB bind offset, after a 2 s
  idle: **bind-offset 178.5 ms** vs the same offset carried in args **101.1 ms** (both cold first
  touch of the 150 MiB); at 150 000 MiB: **bind 3 343.4 ms**, matching the 1.4–3.4 s/call the
  engine paid. A plain 150 MiB read probe at 157 GB confirms the bind cliff (cold bind 3 310 ms vs
  cold arg 21 244 ms; hot both ~22 ms) — i.e. a huge `setBuffer:offset:` re-pays GPU page mapping
  on every launch, while offset in args leaves one first-touch cost that the loader/prefill
  already paid. Engine profile of the fix: decode-row 0.12–0.22 ms, no multi-second call.
- **`sample_topk` — the reference host pool loop.** `debug-accept-reference-kernels` resolves the
  host-only sampler op to libref's `ref_sample_topk`; its `for r in 0..1024: topk_next(...)` is
  O(k·n_vocab) on the host thread (the Mac build has no libavx). `bench144` measures it at real
  shape: old **372.78 ms**, one-pass **0.93 ms**, **bitdiff 0** over all 1024 (id, value) pairs.

## Before / after profile (172k reasoning request, `profile-ops: true` + `RADIANCE_PROFILE_EVERY=1`)

Before = pre-fix long run kept at host scratch `m144/prof_reason.log`; after = the final Mac build
(`/tmp/prof144final_reason.log`, reason arm). Consecutive-table deltas:

| row | before (ms/step) | after (ms/step) |
|---|---:|---:|
| `gemm_nt N=5120 K=15360 dtype=bf16 #1965 dspark.fc.weight` (dev) | **1855.45** on the coupled-verify step; 0.53 on a normal step; 17 calls cumulative 12 287.3 ms (722.8 ms/call) | **0.12–0.22** decode steps; 17 calls cumulative 58.6 ms (3.45 ms/call, the one prefill M≈1325 call is ~46.6 ms) |
| `sample_topk n_vocab=129280 #2105` (host) | **784.83 / 796.89 / 1266.53**; 16 calls cumulative 15 936.3 ms (996.0 ms/call) | **1.33 / 1.37 / 1.94**; 16 calls cumulative 25.87 ms (1.62 ms/call) |
| profile table sum (last 3 deltas) | 3639.8 / 798.3 / 808.3 | 4.0 / 9.2 / 12.3 |
| everything else in the step | ~23 ms | ~2–10 ms (logits_gemm_ggml 0.9–1.5, embed_lookup_planes 0.6–0.9, index_candidates 0.5, row_topk 0.3, moe_gemm_q 0.1–0.4) |

## Repro (Mac, `:8020`, daily config + `profile-ops: true`)

| arm | before | after |
|---|---:|---:|
| 172k `reasoning_effort: max` + tools, 16 tok (profiled) | 3.3–4.4 s/token (task live: 0.3 tok/s); step table sum 3639.8 ms | **0.054 s/token**, ttft 101.2 s, `done ... gen=16 reason=16 ttft=101.09s 18.6 tok/s 101.91s` |
| 172k same prompt without reasoning (profiled) | 0.05 s/token (task baseline) | **0.054 s/token**, ttft 100.0 s, `gen=16 reason=0 ttft=99.94s 18.5 tok/s 100.76s` |
| 172k fast arm (unprofiled, no `profile-ops`) | 0.05 s/token (task baseline) | **0.047 s/token** (n=6), ttft 100.5 s |
| 172k reasoning arm (unprofiled) | 3.15–4.93 s/token (short-prompt pre-fix repro; 0.3 tok/s live) | **0.054 s/token** (n=6), ttft 99.6 s |

Engine log lines after the fix: `I MTP coupled verify completed: step 30, 3 bound row(s) over
request(s) [1], kernel spechub_mtp_trav_verify, domain device` (the fast arm never reached it).
The `:8000` daily was already stopped before this measurement window (killed earlier in this
slice's runs); `:8020` was the only engine and was killed after every arm.

## Row bench — `tools/bench144.mm` (sha256 `0ff0e0c490cceab929a3…`), loads `libr4d/r4d_ds41_dense.metal` (sha256 `8bc049d98bb3d69c…`)

    clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation tools/bench144.mm -o /tmp/bench144
    /tmp/bench144 libr4d/r4d_ds41_dense.metal [offset MiB, default 4096]

Measured on the Mac build (Dec 26 2026), committed source, default offset:

- `GEMM_NT_BF16 N=5120 K=15360 M=1..6 row=ds_gemm_nt_bf16_m1..m6` med **0.171 / 0.170 / 0.172 /
  0.182 / 0.198 / 0.216 ms**, `M=21 ds_gemm_nt_bf16_m8` med 1.088 ms (gx=320 gy=3).
- `GEMM_NT_OFFSET offset=4096 MiB arm=bind-offset cold=178.50 ms`; `arm=arg-offset cold=101.12 ms`;
  **bitdiff=0**. With `150000` MiB: bind 3 343.44 ms, arg 16 202.87 ms (cold first touch of a
  brand-new 150 MiB region; hot ~0.17 ms), bitdiff=0.
- `SAMPLE_TOPK n_vocab=129280 n_cand=1024 bitdiff=0 old=372.78 ms onepass=0.93 ms` (ties every
  4000 columns included).

## kbench (gate build, `rad-kbench --home build/radiance_home --kernels libr4d,libref --all-rows`)

- `rec140_attn_dec.rkb`: **12 checked, 12 passed**, 0 failed/skipped/diverged/capped, worst
  rel_l2 5.307e-05 (2 vacuous).
- `rec141_fuse.rkb`: **14 checked, 14 passed**, worst rel_l2 1.952e-04.
- `data/kernels.rkb` full replay: **824 checked, 821 passed**, the same three pre-existing
  failures (`rope_table_f32` rel 3.251e-01, `sample_penalties` ×2 exact; unchanged from base —
  see `docs/reports/122-decode-glue-waves.md`). `--op sample_topk` filtered replay: **7 checked,
  7 passed, 0 failed**, worst rel_l2 **0.000e+00** (exact, tol 0). No new fixture: no new kernel
  row, the arithmetic is unchanged (offset only), and `bench144` proves bitdiff 0; the existing
  `kernels.rkb` covers `ref_sample_topk`.

## Gate

- `harbor gate radiance-mac --repo <worktree> --json` **PASS** digest **`1f45bb46a60862b3`** on
  code commit `3c3a7540` (total 166.2 s: build-host 22.3 s — 202/202 100 % pass, 2 known skips
  `declare_matrix_test`, `dflash_couple_row_test`; build-mac 143.4 s; smoke-mac 0.47 s
  `radiance-on-mac-ok`).
- Report/task/MEMORY commit `171f09a7` final gate **`1ca4bd0a6c5e12e9` PASS** (37.0 s:
  build-host 31.7 s, build-mac 5.2 s, smoke-mac 0.14 s `radiance-on-mac-ok`).
- First attempts: `build-host` link failed `No space left on device` on `/home/don/llms/models`
  (separate 1.9 T btrfs, 100 % full from 35 old worktrees' `build-host` dirs); freed 13 completed
  worktrees' `build-host` (not sources) → 75 GB free. Then the ccache `__FILE__` trap:
  `text_test`/`quant_test`/`recipe_test` failed; removed those 3 `.o`, `CCACHE_DISABLE=1
  ./build.sh --no-hip -b build-host` (202/202), re-gate PASS above.

## Skipped / risks

- **First-touch cost remains one-off.** An offset carried in args on a brand-new/evicted 150 MiB
  region costs more on the first touch than `setBuffer:offset:` did in isolation (bench: 16.2 s vs
  3.34 s at 150 000 MiB; simple probe 21.2 s vs 3.31 s). In the engine the page set is resident
  from load/prefill (first prefill call 46.6 ms, decode calls 0.12–0.22 ms) — but a first decode
  call after the pages are evicted could pay a one-off multi-second map, not per-step.
- The 150 000 MiB bench arm allocates a ~146.5 GiB shared MTLBuffer; the default arm is 4 GiB.
- `data/kernels.rkb` coverage ratchet still prints "rows no longer reached"/"1 newly reached"
  (stale v6 fixture, pre-existing); its rc is 1 from the 3 pre-existing failures, not from this
  change; the `sample_topk` row passes exact.

## Files

- `libr4d/r4d_ds41_dense.metal` — `DsDenseGemm.xoff/woff/yoff`; offset rebase at the top of
  `ds_gemm_nt_body` and `ds_gn_c4_body`.
- `libr4d/r4d_ds41_dense_metal.mm` — `DsDenseGemmA` fields; `args.*off = offs[*]`, `offs[]` zeroed.
- `libref/ref_sample.cpp` — `ref_sample_topk` onepass.
- `libavx/avx_sample.cpp` — `sample_topk` onepass (x86).
- `tools/bench144.mm` — new row bench (gemm M=1..6 + offset trap + host sample_topk).
