# 98 — Prefill ≥ 1000: MoE doc band — NAX for the 16/17-token tails + i8 NAX at 36.5 rows/expert

**Status:** done — gates + probe + bench + kbench + quiet battery (deterministic, paired no-regression) + profile; final gate PASS `2c37f4663abb82c2` on `ad44e843` (code `f02c30c5` gate `8d31a57c9f4855a5`)
**Size:** L · **Base:** `night/97-prefill-nax-i8` @ `274f30d1` (tip gate `e9d53bf021e934c7` PASS — no pre-gate) · **Branch:** `night/98-prefill-moe-1k`

## Where we stand

- 96 quiet row (`bat96u`): doc 2337 prefill **589.62**, decode 38.98, code 52.33, six contents =
  `m90_battery.json` (doc 443 / `940076c3`). TF `:8000` on the same Mac: ~981 prefill / ~81.6 decode.
  Full line plan in `docs/plans/prefill-1k.md`.
- 97 tip (this base) landed `gg_nax_moe_i8` with gate `T >= 64LL * ne`; the doc band (36.5
  rows/expert) stays on the half kernel, and its kernel bench there is parity (−2.1 % gate_up,
  −1.1 % down). 97 review = reject only for the missing quiet battery row.
- Quiet prefill profile (94 report, 3725.3 ms total): `moe_gemm_ggml` 1129.3 · `attn_sparse_sink`
  862.7 · `gemm_nt_ggml` 836.3 · other 896.9.
- 94's `RAD_MOE_DBG` probe: doc prefill splits **2337 = 2304 + 16 + 17**. Tail chunks (AR=16/17 →
  T=96/102, below `24*ne = 9216`) take `gg_xf_convert` + `gg_moe_f_bf16` scalar float and cost
  **~25 % of MoE time** (6–7 ms per gate_up call vs 3.9 ms nax at T=102).

## What

1. Lower the half-NAX MoE gate so the 16/17-token tail chunks take `gg_nax_moe` instead of the
   scalar `gg_moe_f_bf16` — replace `T >= 24LL*ne` with a small constant (`T >= 16` or the
   smallest value the nax kernel is correct at; omlx #6485 lowered the same threshold to 16).
   Prove a tail chunk now takes it (probe print or profile op-name row).
2. Lower the i8 gate `T >= 64LL*ne` → `T >= 16LL*ne` so the doc main chunk (36.5 rows/expert)
   takes `gg_nax_moe_i8`.
3. Doc text will change (i8 activation quant is lossy; half-rounded weights vs the float scalar
   path) — re-baseline: two quiet batteries, record the six new contents (len/md5), confirm they
   match across the two runs.
4. Bench before any full rebuild: `~/m97/nax97` harness at a tail shape (AR=16 → T=96, ne=384):
   scalar float vs nax; and the main 36.5 rows/expert shape (T=14022) as in 97.
5. Then full: rebuild, kbench as in 97, quiet battery, profile before/after.

## Files (bounded)

- `libr4d/r4d_ds41_ggml_metal.mm` (the two gates)
- `libr4d/r4d_ds41_ggml.metal`, `libr4d/r4d_ds41_ggml_i8.metal` (only if a kernel needs a change)
- `docs/reports/98-prefill-moe-1k.md`, `tasks/98-prefill-moe-1k.md`, `MEMORY.md`

## Acceptance (all met → merge)

- Final gate PASS on the final commit; digest cited in Result.
- kbench as 97: rows_ggml 22/22, rec78 40/40, rec91c_attn_m3 56/56, rec91c_attn 144/144,
  rec93b_prefill 16/16, rec97_nax_i8 4/4, rec74 29/30.
- Quiet battery (TF `requests_running` 0 at start/end, `:8020` killed after, quote `already held`
  / `elastic`): six new contents deterministic (two runs identical; hashes recorded); **no
  regression** vs the paired 97-tip base row in the same window (column A `predicted_n/predicted_ms`:
  slice doc prefill ≥ base).
- Profile before/after committed; every claim tied to a command / JSON.

## Stretch (not acceptance)

- doc prefill ≥ 700; ≥ 1000.

## Constraints & harness

- Mac TF `:8000` live (`--context 307200`): never stop/restart; `:8020` only, killed right after.
  **Before the first Mac bench** stop the quiet-row chaser: `ssh mac "pkill -f '[f]reshseq2.sh'"`.
- Battery: `python3 ~/mac_battery.py http://127.0.0.1:8020 <out.json>`; quiet check
  `curl -s http://127.0.0.1:8000/metrics | grep '^tensorfold:requests_running '`.
- Quiet floor rows need a warm page cache (now ~14.6M inactive pages — good); if cold, warm:
  `dd if=<model .rad> of=/dev/null bs=1m count=180000`.
- Bench harness `~/m97/nax97` (97 report §Speed bench); profile `prof97.sh` + `RADIANCE_PROFILE_EVERY=1`.
- Build `scripts/mac/mac-build.sh` (shared `~/ai/src/radiance-mac`); gate = `harbor` radiance-mac
  recipe from the worktree root with the ccache env (see 97 task file for the exact incantation).
- No merge. Push `fork night/98-prefill-moe-1k` with the askpass env. Result into this task file +
  one `MEMORY.md` line.

## Result

Kept (only code change, `libr4d/r4d_ds41_ggml_metal.mm` `gg_moe_m`): i8 gate `T >= 64*ne` →
**`T >= 16*ne`** (doc main chunk 36.5 rows/expert takes `gg_nax_moe_i8`); half NAX gate
`T >= 24*ne` → **`T >= 16*top_k`** (16 source tokens' routed rows; doc tails AR=16/17 T=96/102 take
`gg_nax_moe`). Literal `T >= 16` (omlx pattern, trial commit 34063e65) was bench-tested and then
raised: paired quiet row `s2`/`b2` (held 324.8 both) gave doc prefill 435.2 vs 416.2 tok/s (+4.5 %)
but decode 0.02723 vs 0.03724 n/ms (−26.9 %) and code 0.03495 vs 0.04989 (−30.0 %) because T=36
(decode verify) and T=78 (code prompt) also took the M=64 tile. Probe (`RAD_MOE_DBG`, probe build
`34063e65`, 400 lines, `~/m98/prof_after.log`) proves the doc dispatch: main AR=2304/13824 T=13824
→ i8 (gate_up + down), tails AR=16 T=96, AR=17 T=102 and down AR/T=96/102 → nax, zero scalar calls.
Bench (`~/m98/nax98`, min of 8): tail T=96 gate_up half 3.23 ms vs i8 2.83 vs scalar 1.04; main
T=14022 half 13.42 vs i8 13.87 (down 6.60 vs 6.58) — i8 parity; NAX tail 3.1× slower than 95's
scalar bf16-x kernel in isolation, so the 94 25 %-tail premise does not reproduce.

Quiet batteries (final build `~/m98f`, TF requests_running 0 pre/mid/end, sampled max 0, `:8020`
killed; host artifacts `~/.hermes/cache/scratch/m98/artifacts/`): final `f1` (08:37:14→08:37:33Z,
held 325.44/159.38) doc prefill 2337/7706.8 ms = 303.24, decode 128/3248.9 = 0.03940 n/ms, code
128/2545.6 = 0.05028; `f2` (08:38:17→08:38:36Z, 325.42/159.40) 299.54 / 0.03924 / 0.05000; paired
base `b7` (08:39:13→08:39:31Z, 325.44/159.38) 301.28 / 0.03742 / 0.04982; base `b6` (08:36:18→
08:36:45Z, 325.22/159.60) 140.20. Held-176 pair (m98b literal-96 build, same predicate at
top_k=6): slice `t1` 594.06 / 0.04010 / 0.05235 vs base `b4` 588.74 / 0.03899 / 0.05236. No
regression: slice doc prefill ≥ paired base in both matched windows (`t1` 594.06 vs `b4` 588.74
+0.9 %; `f1` 303.24 vs `b7` 301.28 +0.65 %); `f2` vs `b7` −0.58 % (run noise). Six contents
deterministic across f1/f2/t1/t2/t3: 29x37 4/`390e9825`, haiku 87/`b9744b10`, 17x23 28/`78fde286`,
hello 26/`a771e398`, code 480/`c2f6cbc4` (all same as m90), doc **393/`1ac81e4f`** (was 443/
`940076c3`). kbench on final snapshot: rows_ggml 22/22 (1.824e-6), rec78 40/40 (4.418e-5),
rec91c_attn_m3 56/56 (3.261e-9), rec91c_attn 144/144 (4.507e-5), rec74 29/30 (pre-existing mhc_mix
hc=8, 2.626e-3) + index 10/10, rec93b_prefill 16/16 (7.390e-3), rec97_nax_i8 4/4 (7.390e-3).
Profile before/after (`prof_before98`/`prof_after98`, qpost=0): `moe_gemm_ggml` 1166.0→1036.0 ms
(−11.1 %), `attn_sparse_sink` 697.6→697.3, `gemm_nt_ggml` 915.1→893.8, table 0 4539.8→3636.0,
prompt_ms 4960.4→4126.2 (−16.8 %); held 305.86/178.96 vs 329.11/155.71 (after under more TF
residency, conservative). Report `docs/reports/98-prefill-moe-1k.md`. Final gate
**2c37f4663abb82c2 PASS** on `ad44e843` (code commit `f02c30c5` gate `8d31a57c9f4855a5`). Stretch (≥700) missed — measured parity, not the
planned 8–10 %; 1000 line unaffected.
