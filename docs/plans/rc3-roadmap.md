# RC3 roadmap — Metal (Mac daily, DeepSeek-V4.1-Flash 1214) — CUT 2026-12-27 22:20 CST

Released: **v2.13.0-rc3** — https://github.com/bakon11/radiance/releases/tag/v2.13.0-rc3
(`4880e4a2`, both tarballs; daily `:8000` runs this build).
Numbers: BetterBench `--quick` `20261227-214710-ds41-1214-macmetal-rc3-cand`, M5 Ultra TP1 fp8-KV.

| # | Item | Target | RC2 | RC3 | Status |
|---|---|---|---|---|---|
| 1 | Vision on Metal | seconds | ~374 s | **~1–2 s** | **done** (155) |
| 2 | Decode single stream | ≥ 70 | 60.5 | **61.6 tok/s** | **open** — 156 reverted, 157 NO-CHANGE, 161 wide mhc fold (+5 % step). Wall = 941 GPU launches/step, 35.5 ms launch gaps → rc4 item 1 |
| 3 | Prefill | ≥ 3k at 8k–64k | 2547–2630 | **2690–2847** (+6–12 %) | **improved, short of 3k** — 160 gemm_nt bf16 NAX + wide mhc fold; 160b leak fix |
| 4 | Per-request decode at 8 streams | ≥ 21 | 15.3 | **21.2 tok/s** | **done** (158 slots wide + 159 aging + 161) |
| 5 | TTFT p99 tail at 8 streams | ≤ 5 s | 137 s | **50.3 s** (max 50.4; p50 3.5 → 14.5 s) | **improved, not to 5 s** — 159 `sched_max_wait_ms` 120 s → 5 s; floor ~19 s at max-num-seqs 4 → rc4 item 2 |
| 6 | Hygiene | — | — | BB re-baseline done (rc2 tarball + 158 + rc3 cand); profile-ops breaks draft acceptance (open, rc4); release cut still manual (rc4); adv_row crash no repro; 152 optional | open |

Also: aggregate 8-stream 46.9 → **58.1 tok/s**; L4 agg 47.3 → 57.7, per-req 14.7 → 20.1.

## Landed on `main` since rc2 (`6e00386b`)

155 vision (`f3ae9dcd`), 156 revert (`2a5a1dab`), 157 NO-CHANGE (`d0eaed4b`), 158 slots wide
(`f148312b`), 159 aging (`34928ace`), 160 prefill (`f5a03ba7`), 161 decode fold (`d7886517`),
160b leak fix (`4880e4a2`). GitHub `github.com/bakon11/radiance` is the only home; Codeberg
archived.
