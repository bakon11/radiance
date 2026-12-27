# 158 — MoE shared-weight slot GEMV across multi-stream decode (T = 48 / 96 / 192)

**Base** `mac/metal` @ `d0eaed4b` · **Branch** `night/158-moe-slots-wide` · **Verdict: met**
(bars and stretch met; one gate-scope deviation explained below).

## What landed

`libr4d/r4d_ds41_ggml_metal.mm` (`gg_moe_m`): the sparse slot GEMV gate was
`mt >= 0 && T <= 6*top_k && T < 4*ne` and sat **after** the NAX prefill tile
(`T >= 16*top_k`), so only single-stream M<=6 (T<=36 on DS41) took it; multi-stream
decode N=2..8 at M=4 verify (T = 24*N = 48/96/192) fell to the scalar `gg_moe_bf16`
at T=48 and the NAX 64-row tile at T=96/192. The slot block now comes **before** the
NAX tile and its gate is

    T < 4*ne && T < 0x10000 && (wide ? T <= 64*top_k : T <= 6*top_k)

with `RADIANCE_MOE_SLOTS_WIDE=0` restoring the old T<=6*top_k gate (read once;
default on). `RADIANCE_MOE_SLOTS=0` still disables the slot-list compaction and
falls to the grid.y slot kernel (smoke: 4 concurrent requests, all `finish=length`).
`RADIANCE_MOE_SLOTS_DBG=1` prints the first call of each T that takes the slot band
(used for the live proof below).

No kernel change was needed: `gg_dec_moe_gated_iq2/iq3` and `gg_dec_moe_slotlist`
already handle arbitrary `cnt` through the `multi` 4-token-chunk template and the
16-bit `(start<<16)|cnt` packing (guarded by `T < 0x10000`); only the launcher gate
and the kbench row constraint (`libr4d/r4d_ds41_ggml.inc`,
`cDs41GgMoeDec256` M 1..6 → 1..64 so kbench selects `moe_gemm_ggml_dec256` for the
new fixture) changed.

**Scope note (64 token rows, not the literal whole T<4*ne):** an uncapped first A/B
(T<4*ne, no 64*top_k cap) gave the same N=4/N=8 decode gains but regressed the N=8
7-request prompt prefill (`T~954`, skewed routing): prompt_ms 503 vs 376 ms (+34 %)
because the slot kernel's `multi` template re-decodes a hot expert's weight per
4-token chunk, while the NAX 64-row tile skips empty experts and amortises high-cnt
experts. Capping at 64 token rows (`64*top_k` = 384 on DS41, still `T < 4*ne`)
keeps N=2..8 M=4 decode (48/96/192) with 2× margin (up to N=8 M=8) and restores
prompt_ms parity; the cap sits above the skewed-routing crossover (uniform T=768
row bench still favours the slot GEMV, so the crossover is skew-driven).

## Live proof the slot path ran at T=48 / 96 / 192

`RADIANCE_MOE_SLOTS_DBG=1` on the quiet `:8020` A/B serve (`~/m158/out/armnew.log`,
final build): the slot band logged `list=1` for **T=48 (4×), T=96 (6×), T=192 (3×)**
plus the other live decode/prefill values (T=24/72/102/120/126/132/144/168/252/264/270);
the base arm (`RADIANCE_MOE_SLOTS_WIDE=0`) logged only `T=24`. Raw lines:

    [libr4d metal] moe_gemm_ggml slot path T=48 ne=384 list=1 (slice 158 wide gate)
    [libr4d metal] moe_gemm_ggml slot path T=96 ne=384 list=1 (slice 158 wide gate)
    [libr4d metal] moe_gemm_ggml slot path T=192 ne=384 list=1 (slice 158 wide gate)

T=192 is the full 8-stream M=4 verify step (32 rows × top_k 6); T=96 the 4-stream
step; T=48 the 2-stream step.

## Committed row bench (`tools/bench158.mm`)

Same weights/routing/x for both arms; medians of alternating 7 × 12-dispatch rounds;
DS41 MoE geometry (ne=384, top_k=6, down N=5120 K=2304, gate_up N=4608 K=5120
Yw=2304, iq2/iq3); slot = `gg_dec_moe_slg(g)_iq2/iq3` via slot-list + grid.z
indirect dispatch; base fallback = `gg_moe_bf16` scalar at T=48 and the NAX
`gg_nax_moe_iq2/iq3_bf16` 64-row tile at T=96/192 (the pre-change launcher path;
gate_up swiglu applied on host). Representative routing (slot histogram/≤4 counts
in the log): T=192 has 152–163 active experts, max cnt 3; `multi` (cnt>4) is
covered by the T=384/768 rows (max cnt 5–7) and by the kbench fixture at T=192.

    clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
      tools/bench158.mm -o /tmp/bench158
    /tmp/bench158 libr4d/r4d_ds41_ggml_dec.metal libr4d/r4d_ds41_ggml.metal

| shape (K, N) | T | base ms (med) | slot ms (med) | ratio | maxabs | rel_l2 | bitdiff / elems |
|---|---:|---:|---:|---:|---:|---:|---:|
| down_iq2 (2304, 5120) | 48 | 0.2592 | 0.2402 | 1.079× | 4.00 | 6.221e-05 | 99 / 245760 |
| down_iq2 | 96 | 1.4267 | 0.4475 | **3.188×** | 16.0 | 9.101e-04 | 48398 / 491520 |
| down_iq2 | 192 | 2.3256 | 0.8059 | **2.886×** | 16.0 | 9.204e-04 | 96355 / 983040 |
| down_iq3 (2304, 5120) | 48 | 0.2545 | 0.2413 | 1.055× | 16.0 | 5.372e-05 | 112 / 245760 |
| down_iq3 | 96 | 1.4719 | 0.4453 | **3.306×** | 32.0 | 8.672e-04 | 48536 / 491520 |
| down_iq3 | 192 | 2.5618 | 0.8566 | **2.990×** | 32.0 | 8.717e-04 | 98208 / 983040 |
| gate_up_iq2 (5120, 4608) | 48 | 0.4733 | 0.4221 | 1.121× | 0.25 | 1.972e-05 | 181 / 110592 |
| gate_up_iq2 | 96 | 2.8245 | 0.8031 | **3.517×** | 4.50 | 1.770e-03 | 10539 / 221184 |
| gate_up_iq2 | 192 | 4.8424 | 1.4703 | **3.293×** | 7.53 | 1.954e-03 | 20829 / 442368 |
| gate_up_iq3 (5120, 4608) | 48 | 0.4686 | 0.4305 | 1.089× | 0.25 | 4.012e-05 | 115 / 110592 |
| gate_up_iq3 | 96 | 2.8881 | 0.7901 | **3.656×** | 13.9 | 3.159e-03 | 6196 / 221184 |
| gate_up_iq3 | 192 | 4.9041 | 1.4646 | **3.348×** | 15.0 | 3.104e-03 | 12111 / 442368 |

Non-finite outputs: 0 everywhere. T=48 base is the scalar `gg_moe_bf16` (same f32
per-unit `gg_dot` order → rel_l2 2e-5–6e-5); T=96/192 base is the NAX half-staged
matmul2d tile (half weight/activation rounding → rel_l2 8.7e-4–3.2e-3, still far
under the 3e-2 `moe_gemm_ggml` tolerance). `bitdiff != 0` is the stated sum-order +
half-tile drift. Context rows from the same log (uniform routing): T=384 ratio
2.47–2.98×; T=768 uniform ratio 1.85–2.22× (slot still faster; the live cap is for
skewed routing, see scope note).

## Quiet `:8020` paired A/B (same binary/config/window)

Daily `:8000` stopped before any build/serve and kept down; `:8010` untouched. One
fresh boot per arm, arm A env `RADIANCE_MOE_SLOTS_WIDE=0` vs arm B default, same
binary and `deploy/mac/mac-daily.yaml` copy (port 8020, radiance-home build tree,
`max-num-seqs: 8` in **both** arms to admit N=8; daily stays 4). Greedy
(`temperature 0`, thinking off), 128 tokens, same prompts both arms; N=1 = 5
sequential reps on 3 fixed prompts; N=4/N=8 = 3 concurrent rounds of 8 distinct
prompt topics each. `:8000` down the whole window; one transient engine restart in
arm B N=4 r2 attempt 1 (4 request errors, cause not logged) with a clean retry, no
other retries.

| N | metric | base (`WIDE=0`) | new (default) | Δ |
|---|---|---:|---:|---:|
| 1 | decode step ms (median of 5) | 48.68 (48.50–48.93) | 48.77 (48.54–48.95) | **+0.19 %** |
| 1 | decode tok/s (median) | 37.92 | 39.03 | +2.9 % (draft acceptance drift) |
| 1 | prompt_ms / TTFT (median) | 243.2 / 244.4 | 167.3 / 168.4 | −31 % (short prompt T≤144 in slot) |
| 4 | per-request decode tok/s (median of round medians) | 9.39 (9.05–9.44) | 13.58 (13.05–14.02) | **+44.6 %** |
| 4 | aggregate tok/s (median of 3 rounds) | 34.74 (34.60–35.13) | 49.98 (49.03–50.65) | **+43.9 %** |
| 4 | prompt_ms / TTFT (median of round medians) | 309.0 / 546.0 | 309.4 / 471.2 | +0.15 % / **−13.7 %** |
| 8 | per-request decode tok/s (median of round medians) | 5.52 (5.50–5.65) | 6.88 (6.84–7.00) | **+24.5 %** |
| 8 | aggregate tok/s (median of 3 rounds) | 41.85 (40.92–42.24) | 51.77 (51.11–52.50) | **+23.7 %** |
| 8 | prompt_ms / TTFT (median of round medians) | 375.9 / 651.6 | 375.9 / 666.5 | +0.01 % / +2.3 % |
| 8 | TTFT tail (max round median) | 720.1 | 666.7 | **−7.4 %** |

- **Bars:** N=4 aggregate +43.9 % and per-req +44.6 % ≥ +10 %; N=8 aggregate
  +23.7 % and per-req +24.5 % ≥ +10 % (stretch N=4 per-req ≥20 % / agg ≥15 % and
  N=8 tail improved all met). N=1 step time within ±1 % (+0.19 %); its tok/s is
  +2.9 % because the same-prompt greedy continuation/draft acceptance drifts
  (base draft 207/59 vs new 201/62 etc.), not because the T=24 path changed.
- **Prompt/TTFT:** prompt_ms flat at N=4 (+0.15 %) and N=8 (+0.01 %); N=4 TTFT
  −13.7 %; N=8 TTFT median +2.3 % (base round medians 623.9/720.1/651.6 vs new
  666.5/653.0/666.7) while the tail max improves −7.4 % — the median move is the
  request-arrival 1+7 vs 2+6 prefill split, not MoE prefill cost. N=1 short-prompt
  prompt_ms −31 %.
- **Outputs:** all 4×3 + 8×3 + 5 requests coherent English, `finish=length`/`stop`;
  no reference md5 matches across arms (expected token-level drift from slot sum
  order; e.g. new "Ocean tides are the regular rise and fall of sea levels caused
  primarily by the gravitational pull of the Moon…"). Draft acceptance
  changes with the drifted tokens (as noted).

## kbench fixture and ratchets

`data/kbench_rows/rec158_slots_wide.rkb` (+ `.md`, 4 cases, 20 367 B, sha256
`ef4d806c…ca4d967`): `moe_gemm_ggml`, iq2/iq3 token and sorted+drop4 at T=48/96/192,
N=3072 K=512 ne=64 top_k=6 (crafted from rec97 native-block cases; iso N by
`--rerecord --ref libref`). Replay on the Mac build:

    rad-kbench --home build/radiance_home --kernels libr4d,libref \
      --fixture data/kbench_rows/rec158_slots_wide.rkb --all-rows \
      --coverage data/kbench_rows --coverage-write

**14 checked, 14 passed, 0 failed, worst rel_l2 = 3.491e-05** (tolerance 3e-2;
slot f32 re-baseline vs libref). Rows reached: `moe_gemm_ggml_dec256` (the widened
row), `moe_gemm_ggml_qk256_gemv`, `moe_gemm_ggml_qk256_tiled`; coverage ratchets
`kbench_rows_rec158_slots_wide_{libr4d,libref}.txt` committed. Existing fixture
floors re-checked: rec116 8/8; rec97/rec113 unchanged by the row widen (their
N=200 or M=5 shapes still resolve as before).

## Files

- `libr4d/r4d_ds41_ggml_metal.mm` — widened/moved slot gate, `RADIANCE_MOE_SLOTS_WIDE=0`
  rollback, `RADIANCE_MOE_SLOTS_DBG=1` proof print.
- `libr4d/r4d_ds41_ggml.inc` — `moe_gemm_ggml_dec256` M constraint 1..64 + text.
- `tools/bench158.mm` — committed row bench (T=48/96/192 + 384/768 context).
- `data/kbench_rows/rec158_slots_wide.{rkb,md}` + coverage ratchets.
- `docs/reports/158-moe-slots-wide.md`, `tasks/158-moe-slots-wide.md`, `MEMORY.md`.

## Gate

`radiance-mac` **PASS `c7cb49ed9ad7cbe9`** on `fd8a5721` (build-host 197 tests /
2 skipped after the ccache `__FILE__` trap rebuilt `text_test`/`quant_test`/
`recipe_test` with `CCACHE_DISABLE=1`; build-mac 5.1 s; smoke-mac
`radiance-on-mac-ok`). Docs commit after it edits only this report, the task
Result and the MEMORY line (re-gated on the final tip). `:8020` killed, `:8000`
daily left down (parent restarts), `:8010` untouched; **no merge**.

## Risks / notes

- The 64-token-row cap is a deliberate scope cap inside `T < 4*ne` (not the literal
  full sparse region) to keep prompt prefill parity under skewed routing; widening
  it to `4*ne` without fixing `multi`'s per-chunk weight re-decode regresses N=8
  7-request prompt_ms ~+34 %. If a later slice makes `multi` share one weight
  decode across >4 tokens (e.g. 8/16-token chunks), the cap can be lifted.
- The gate keeps the old `T <= 6*top_k` fallback under `RADIANCE_MOE_SLOTS_WIDE=0`;
  `RADIANCE_MOE_SLOTS=0` remains the slot-list rollback (grid.y slot kernel, smoke
  tested at N=4).
- One exploratory uncapped 8-stream run hit a pre-existing `libref ref_ngram_ids`
  shape refusal (`ngram_ids` M=152 vs declared M=6144) unrelated to MoE; the final
  capped A/B had one clean-retried N=4 round (cause not logged).
- Artifacts on the Mac under `~/m158/` (`bench158`, `bench158_wide.log`, `ab158.py`,
  `out/summary_{base,new}.json`, `out/arm{base,new}.log`, `rec158_*`).
