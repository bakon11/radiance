# RC3 roadmap — Metal (Mac daily, DeepSeek-V4.1-Flash 1214)

Status at 2026-12-27 late (after slice 159 dispatch). Numbers are the M5 Ultra TP1 fp8-KV daily;
BetterBench `--quick` unless named otherwise.

| # | Item | Target | Status |
|---|---|---|---|
| 1 | Vision on Metal (tower rows: embed_attn, gemm_nt_bias, act_mul, add) | vision TTFT ~374 s → seconds | **done** — 155: 373.6 s → 2.44 s (daily smoke 1.06 s; warm repeat 1.04 s) |
| 2 | Decode 58.6 → 70+ tok/s | ≥ 70 | **open** — 156 (16-head attn tile) reverted after review (M=4 1.03×, bars missed); 157 NO-CHANGE (lawless 4/5 lose: −0.02…−11.4 %); attention avenue at M=4 closed; next lever is MoE-side/step glue |
| 3 | Prefill 2.5k → 3k tok/s | ≥ 3k at 8k–64k | **open** — unchanged (1.7k @2k; 2.53–2.65k @8k–64k); continue after the dense f32 NAX win |
| 4 | Concurrency: per-request decode at 8 streams | 15 → ≥ 21 tok/s | **improved** — 158 MoE slot band widened (T ≤ 64 rows): L8 per-req med 15.3 → 19.9 (+30 %), L4 14.7 → 20.9 (+42 %), agg L8 46.9 → 59.3 (+26 %), L4 47.3 → 58.0 (+23 %) — BB 20261227-173420 |
| 5 | TTFT p99 tail at 8 streams | ≤ 5 s | **open** — 143.4 s → 125.9 s (still ~100 s waits on a few of 48 requests; L4/L2 p99 sub-second) — slice 159 attributing (diag queue_ms vs prefill) and fixing |
| 6 | Hygiene | — | BB re-baseline done (release tarball + 158); 152 optional; **adv_row one-off SIGSEGV** seen twice (157 child, 08:37 earlier) — watch, no repro; release automation for the next tag — not started; `:8010` AMD untouched |

## Landed on `main`/`mac/metal` since rc2 (`6e00386b`)

- 155 vision Metal rows (tip `f3ae9dcd`), 157 verify-depth NO-CHANGE (`d0eaed4b`),
  158 MoE slots wide (`f148312b`), 156 revert (`2a5a1dab`), status flips to `eba007ce`.
- GitHub is the home repo: `github.com/bakon11/radiance` (`fork`); Codeberg = `mirror`.
