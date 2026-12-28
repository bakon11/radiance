# RC4 roadmap — Metal (Mac daily, DeepSeek-V4.1-Flash 1214)

Draft 2026-12-27 late, from rc3 state: 155 vision, 158 slots wide, 159 aging 5 s, 160 prefill
levers (+8 %; leak fix in 160b), 161 wide mhc fold. Numbers = M5 Ultra TP1 fp8-KV daily.

| # | Item | Target | Start state | First slice |
|---|---|---|---|---|
| 1 | Decode 70+ tok/s | ≥ 70 | 161 map: 941 GPU launches/step, kernels 15.8 ms + **35.5 ms launch gaps** (≈ 37.7 µs/launch) = 51.3 ms; MoE already at bandwidth bound. 161 fold: 56.7 probe (≈ 62 daily) | **162** — launch-gap map then chain/fuse the biggest decode chain (mhc+rope+attn, or fewer command buffers / arg buffers). Bar +5 % decode |
| 2 | TTFT p99 tail at 8 streams | ≤ 10 s | 159: 126 → 49 s (queue wait); floor ~19 s at max-num-seqs 4; L8 median 3.7 → 15.4 s; 8 slots kills decode (−40 %) and steps crash (M=32 `ref_ngram_ids`) | **163** — fix M=32 step path, then chunked prefill (interleave a long prompt's prefill chunks with decode) so no request waits a full prefill. Bar: L8 p99 ≤ 10 s, L8 median ≤ 5 s, decode −0 % |
| 3 | Prefill 3k tok/s | ≥ 3k at 8k–64k | 160: 2502 / 2724 @8k/16k (+8 %); top families int8-MMA bound: moe_gemm_ggml 37 %, gemm_nt_ggml 20 %, attn_sparse_sink 16 % (310 ms/chunk), mhc 6.5 % | **164** — attn_sparse_sink prefill tile (16 % share, least-touched family) + int8 MMA utilisation for the moe chunk shapes. Bar +6 % prompt |
| 4 | Per-request decode at 8 streams | ≥ 21 tok/s | 19.9 after 158; 161's +5 % should put it at ~21 — re-measure first, no slice unless the BB says it is still short | BB check after rc3 |
| 5 | Hygiene | — | profile-ops still breaks draft acceptance at M>1 (161 could not profile the real verify band); release automation for the next tag not built; adv_row rare crash (2 sightings, no repro); 152 optional | fold profile-ops fix into the first slice that needs a verify-band profile; write `scripts/release/cut-rc.sh` from the rc2/rc3 manual steps |

## Known floor (state plainly in rc4, do not re-litigate)

- Launch gaps are the decode wall: getting to 70 needs ≥ ~9 ms of the 35.5 ms gap gone
  (≈ 250 fewer launches, or shorter gaps), not another kernel.
- Prefill 3k needs ≥ +10 % over 2724; int8-MMA-bound families cap any single-kernel lever near
  +5 % — plan two slices or accept 2.9k.

## Landed since rc2 (`6e00386b`)

155, 156 revert, 157 NO-CHANGE, 158, 159, 160 (+ 160b leak fix), 161.
