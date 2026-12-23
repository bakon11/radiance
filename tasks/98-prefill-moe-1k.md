# 98 — Prefill ≥ 1000: MoE doc band — NAX for the 16/17-token tails + i8 NAX at 36.5 rows/expert

**Status:** ready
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
