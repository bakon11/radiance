# 98 — Prefill ≥ 1000: MoE doc band — i8 NAX main chunk + NAX for the 16/17-token tails

**Result:** the two MoE dispatch gates lowered in `libr4d/r4d_ds41_ggml_metal.mm`:
`gg_nax_moe_i8` `T >= 64*ne` → **`T >= 16*ne`** (doc main chunk 36.5 rows/expert now takes i8), and the
half `gg_nax_moe` `T >= 24*ne` → **`T >= 16*top_k`** (16 source tokens' routed rows; the doc
16/17-token tails, T=96/102, now take half NAX). Doc text changed (i8 lossy + half-rounded tails vs
the scalar float path): new doc = 393 chars / `1ac81e4f…`; the other five contents are byte-identical
to `m90_battery.json`. **Measured doc prefill is parity, not the planned 8–10 %** (matched pairs
+0.6 % / +0.9 %, within run-to-run noise; stretch missed): the 94 tail premise predates 95's
bf16-x scalar kernel, and the M=64 NAX tile is 3.1× slower than the scalar kernel at T=96 in
isolation. Quiet battery rows are deterministic (two final-build rows identical) and no regression
vs the paired 97-tip base row. Branch `night/98-prefill-moe-1k`; no merge. Final gate
**2c37f4663abb82c2 PASS** on commit `ad44e843` (code commit `f02c30c5` gate `8d31a57c9f4855a5`).

## Gates (the whole code diff)

`libr4d/r4d_ds41_ggml_metal.mm` `gg_moe_m`:

- i8: `if (mt >= 0 && T >= 64LL * ne)` → `if (mt >= 0 && T >= 16LL * ne)`.
- half: `if (mt >= 0 && T >= 24 * ne)` → `if (mt >= 0 && T >= 16LL * top_k)`.

`T = AR*top_k` routed rows (`Y->shape[0]`). `T >= 16*top_k` is "at least 16 source tokens"; with
top_k=6 that is 96, so the doc AR=16/17 tails (T=96/102) take half NAX while the 6-token decode
verify batch (T=36) and the 13-token code prompt (T=78) stay on the scalar `gg_moe_bf16`.

### Why not the literal `T >= 16` (omlx #6485 pattern)

The literal `T >= 16` (trial commit `34063e65`) also routed decode verify (AR=6, T=36, 6-token spec
batch) and the 13-token code prompt (T=78) to the M=64 NAX tile. Paired quiet rows at the same
`already held 324.8 GiB` (Mac `~/m98/`, ×`b2` = 97-tip base, `s2` = T>=16 build; qpre/qmid/qpost=0,
sampled max 0, UTC 08:19:34→08:20:45Z):

| row | doc prefill (prompt_n/prompt_ms) | doc decode (predicted_n/predicted_ms) | code decode |
|---|---:|---:|---:|
| base `b2` | 2337/5614.6 ms = **416.2 tok/s** | 128/3437.1 ms = **0.03724 n/ms** | 128/2565.5 = 0.04989 |
| slice `s2` (T>=16) | 2337/5370.3 ms = **435.2 tok/s** (+4.5 %) | 128/4701.2 ms = **0.02723 n/ms** (−26.9 %) | 128/3662.0 = 0.03495 (−30.0 %) |

The decode regression (+25 ms/step for ~36 routed rows in a 64-row MMA tile) is why the final gate
is 16 source tokens (`16*top_k`), not 16 routed rows.

## Bench first (before any rebuild; `~/m98/nax98` = 97 harness `nax97.mm` + scalar `gg_moe_bf16`)

Same `nax97.metal` (includes `gg_nax_moe_iq2/iq3_bf16`, `gg_nax_moe_i8_iq2/iq3`, `gg_moe_bf16`),
min of 8 interleaved rounds, argv `bench T N K ne topk type reps`:

| shape | half NAX | i8 NAX | scalar `gg_moe_bf16` |
|---|---:|---:|---:|
| tail gate_up T=96 N=4608 K=5120 ne=384 topk=6 (AR=16) | 3.23 ms | 2.83 ms | **1.04 ms** |
| main gate_up T=14022 N=4608 K=5120 ne=384 (36.5 rows/expert) | 13.42 ms | 13.87 ms | 144.88 ms |
| main down T=14022 N=5120 K=2304 ne=384 | 6.60 ms | 6.58 ms | 64.70 ms |

i8 is at parity with half (97 measured 14.63 vs 14.95; today 13.87 vs 13.42 — noise). At T=96 the
half NAX kernel is **3.1× slower** than the scalar bf16-x kernel: the M=64×128×32 tile does 64
rows of MMA for ~1 row per expert. The 94 claim that the tails are ~25 % of MoE time (6–7 ms per
call) does not reproduce on 95's `gg_moe_bf16` (1.04 ms here).

## Dispatch probe (`RAD_MOE_DBG`, commit `34063e65` probe build; final gate keeps T=96/102 on NAX)

400 probe lines from one doc-2337 request (`RAD_MOE_DBG=1 prof97.sh`, `~/m98/prof_after.log`,
copied to `~/.hermes/cache/scratch/m98/artifacts/m98/prof_after.log`), 40 layers × iq2(36)+iq3(4):

| call | AR | T | path |
|---|---:|---:|---|
| main gate_up | 2304 | 13824 | **i8** (N=4608 K=5120 sorted=0) |
| main down | 13824 | 13824 | **i8** (N=5120 K=2304 sorted=1) |
| tail gate_up 16 | 16 | 96 | **nax** (was scalar) |
| tail gate_up 17 | 17 | 102 | **nax** (was scalar) |
| tail down 16 | 96 | 96 | **nax** (was scalar) |
| tail down 17 | 102 | 102 | **nax** (was scalar) |

No scalar call in the doc request. Under the final gate `T >= 16*top_k` (=96 at top_k=6) T=96/102
still take nax; decode T=36 and code T=78 take scalar.

## Quiet battery (Mac `~/m98f` = final build `f02c30c5`; `~/m98b` = literal-96 build, same predicate at topk=6; `~/m97` = 97-tip base)

Every row: TF `tensorfold:requests_running` **0** at pre/start/end, sampled max 0 over the whole
battery, `:8020` killed after; `already held` / `elastic` quoted. Artifacts (JSON + quiet + logs)
copied to host `~/.hermes/cache/scratch/m98/artifacts/`.

| row (snapshot) | UTC start→end | held / elastic | doc prefill 2337 | doc decode 128 | code 128 |
|---|---|---|---:|---:|---:|
| base `b6` (97-tip) | 08:36:18→08:36:45Z | 325.22 / 159.60 GiB | 2337/16669.4 ms = 140.20 | 128/3429.6 = 0.03732 n/ms | 128/2550.8 = 0.05018 |
| **slice `f1` (final)** | 08:37:14→08:37:33Z | 325.44 / 159.38 GiB | 2337/7706.8 ms = **303.24** | 128/3248.9 = **0.03940** | 128/2545.6 = 0.05028 |
| **slice `f2` (final)** | 08:38:17→08:38:36Z | 325.42 / 159.40 GiB | 2337/7802.0 ms = **299.54** | 128/3261.8 = **0.03924** | 128/2559.8 = 0.05000 |
| base `b7` (97-tip) | 08:39:13→08:39:31Z | 325.44 / 159.38 GiB | 2337/7756.9 ms = 301.28 | 128/3420.7 = 0.03742 | 128/2569.1 = 0.04982 |
| slice `t1` (m98b) | 08:22:53→08:23:07Z | 176.46 / 308.36 GiB | 2337/3934.0 ms = **594.06** | 128/3191.7 = **0.04010** | 128/2445.0 = 0.05235 |
| base `b4` (97-tip) | 08:23:36→08:23:50Z | 176.44 / 308.38 GiB | 2337/3969.5 ms = 588.74 | 128/3283.1 = 0.03899 | 128/2444.3 = 0.05236 |

Paired no-regression (column A): slice doc prefill **≥** paired base in both matched windows —
`t1` 594.06 vs `b4` 588.74 (+0.9 %), `f1` 303.24 vs `b7` 301.28 (+0.65 %), and `f1` vs `b6`
(303.24 vs 140.20); `f2` vs `b7` is −0.58 % (noise). Decode/code are unchanged path and read
within ±5 % / ±1 % (no regression: `f1` decode 0.03940 vs `b7` 0.03742). Absolute prefill is
depressed vs 96's 589.6 by the Mac's current state (`already held` swings 176↔325 GiB with an
external TF client 192.168.1.173; base rows alone ranged 140–589 tok/s today; the held-176 pair
matches 96's floor).

### Six new contents (deterministic across `f1`, `f2`, `t1`, `t2`, `t3`)

| tag | len | md5 |
|---|---:|---|
| 29x37 | 4 | `390e982518a50e280d8e2b535462ec1f` (same as m90) |
| haiku | 87 | `b9744b105e723358c8b28c2b4e0405ca` (same as m90) |
| 17x23 | 28 | `78fde286d6e432c45c766b7b08d46512` (same as m90) |
| hello | 26 | `a771e39869e1d51f4502a605d202385f` (same as m90) |
| code | 480 | `c2f6cbc45129cc5d1c841fc71514343d` (same as m90) |
| doc | 393 | `1ac81e4fc297371aca248a33f43b4906` (was 443/`940076c3`) |

Two final-build quiet batteries `f1`/`f2` (and three earlier `t1`/`t2`/`t3`) give byte-identical
contents; only the doc changes (main chunk i8 + tails half-rounded vs scalar float).

## Profile before/after (`prof97.sh`, doc 2337, max_tokens 4, spec ON, `RADIANCE_PROFILE_EVERY=1`, `:8020` only)

Before = 97-tip base `~/m97/snap`, after = final `~/m98f/snap`; both qpost=0, before held 305.86 /
elastic 178.96 GiB prompt_ms 4960.4, after held 329.11 / 155.71 GiB prompt_ms 4126.2 (TF grew
during after; conservative). Table 0:

| family (table 0) | before (`prof_before98.log`) | after (`prof_after98.log`) | delta |
|---|---:|---:|---:|
| `moe_gemm_ggml` | 1166.0 ms | 1036.0 ms | **−130.0 (−11.1 %)** |
| `gemm_nt_ggml` | 915.1 ms | 893.8 ms | −21.3 (no code change) |
| `attn_sparse_sink` | 697.6 ms | 697.3 ms | −0.3 (no code change) |
| table 0 all rows | 4539.8 ms | 3636.0 ms | −903.8 |
| prompt_ms (doc 2337) | 4960.4 ms | 4126.2 ms | **−16.8 %** |

MoE gate_up 781.0→693.9 ms (−11.1 %), down 385.0→342.0 ms (−11.2 %). Only the MoE family has a
code change.

## kbench (`~/m98f/snap/rad-kbench --home .../radiance_home --kernels libr4d,libref`)

- `rows_ggml.rkb` **22/22**, worst `1.824e-06`
- `rec78.rkb` **40/40**, worst `4.418e-05`
- `rec91c_attn_m3.rkb` **56/56**, worst `3.261e-09` (4 vacuous)
- `rec91c_attn.rkb` **144/144**, worst `4.507e-05` (4 vacuous)
- `rec74.rkb` **29/30** (pre-existing `mhc_mix` hc=8, worst `2.626e-03`), `--op index` **10/10**
- `rec93b_prefill.rkb` **16/16**, worst `7.390e-03`
- `rec97_nax_i8.rkb` **4/4**, worst `7.390e-03`

## Files changed

- `libr4d/r4d_ds41_ggml_metal.mm` (two gates + comment; no metal kernel change)
- `docs/reports/98-prefill-moe-1k.md` (this report)
- `tasks/98-prefill-moe-1k.md` (Result), `MEMORY.md` (one line)

## Risks / notes

- The slice is **prefill parity** (±1 %), not the planned 8–10 %: tails on NAX are slower than the
  current scalar bf16-x kernel in isolation and i8 is parity with half; the 1000 stretch is missed.
  Chose `T >= 16*top_k` over literal `T >= 16` because the latter regressed doc decode 26.9 % and
  code 30.0 % in a paired quiet row (b2/s2 above).
- Battery timings on the Mac are currently noisy: external TF client 192.168.1.173 runs 73k-prompt
  requests and `already held` swings 176↔325 GiB; base doc prefill ranged 140–589 tok/s across
  quiet rows. Paired comparisons were taken within the same held state.
- Gate notes: host `RAD_TEST_CPU_BUDGET` flaked once under host load (`device_test` 34.5 s > 30 s;
  rerun PASS), and `CCACHE_BASEDIR` ccache hits gave relative `__FILE__` in `recipe_test`,
  `quant_test`, `text_test` (their `load_shipped` fixture path broke); those 3 objects were rebuilt
  with `CCACHE_DISABLE=1` (no repo change) and the gate PASSed. Final gate PASS
  `2c37f4663abb82c2` on `ad44e843` (report commit; code commit `f02c30c5` gate
  `8d31a57c9f4855a5`, 28.4 s).
- No merge.
