# RC4 roadmap — Metal (Mac daily, DeepSeek-V4.1-Flash 1214) — CUT 2026-12-28 02:38 CST

Released: **v2.13.0-rc4** — https://github.com/bakon11/radiance/releases/tag/v2.13.0-rc4
(`6a7ce632`, both tarballs; daily `:8000` runs this build).
Numbers: BetterBench `--quick` `20261228-020538-ds41-1214-macmetal-rc4-cand`, M5 Ultra TP1 fp8-KV.

| # | Item | Target | RC3 | RC4 | Status |
|---|---|---|---|---|---|
| 1 | Decode 70+ | ≥ 70 | 61.6 | **67.2 tok/s** (+9.1 %) | **improved, not to 70** — 163 + 163b concurrent Metal encoder (operand-range barriers, `RADIANCE_DEC_CONC=0` rollback, hazard test), 162 map + `RadMetalStats`. Wall: serial per-layer chain (~19 ms dispatch drain). 70 → rc5 item 1 |
| 2 | TTFT p99 tail at 8 streams | ≤ 10 s | 50.3 s | **49.1 s** (p50 14.5 → 16.1 s) | **open** — 166: queue wait = 97–99 % of TTFT (prefill only 0.43 s p50); 4 slots at 89–90 % occupancy; chunked prefill already on; ≤ 25 s needs 8 slots (M=32 `ref_ngram_ids` crash, −40 % decode) or preemption → rc5 item 2 |
| 3 | Prefill 3k @8k–64k | ≥ 3k | 2847 / 2798 / 2690 / 2752 | **3089 / 3009 / 2819 / 2839** | **met at 8k + 16k, short at 32k/64k** — 164 attn K=32 tile (+2.5 % bit-exact; `RADIANCE_ATTN_K32=0`); 163's encoder also lifted prefill. 165 bench (barrier gap) reverted — bench bug (165b) → rc5 item 3 |
| 4 | Per-request decode at 8 streams | ≥ 21 | 21.2 | **21.4 tok/s** (agg 60.2) | **held** — no slice |
| 5 | Hygiene | — | — | release script `scripts/release/cut-rc.sh` used for this cut (first run, clean); hazard host test; BB re-baseline rc4-cand; 165b bench fix, profile-ops fix, adv_row watch, 152 optional → rc5 | partial |

## Landed on `main` since rc3 (`4880e4a2`)

162 (decode launch map + counters, NO-CHANGE), 163 + 163b (concurrent encoder + review fixes
`6a7ce632`), 164 (attn K=32 tile), 166 (TTFT map, NO-CHANGE), 165 revert, rc5 roadmap draft
(`3c14533b`). Reviews: 162 merge, 163 reject→163b, 164 merge (partial), 165 reject→revert, 166 merge.

## RC5

`docs/plans/rc5-roadmap.md` — 167 decode layer-chain, 168 8-slot M=32 fix, 169 preemption,
170 165b bench, 171 4-sg shared-tensor attn tile, hygiene.
