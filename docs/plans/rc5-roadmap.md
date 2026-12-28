# RC5 roadmap — Metal (Mac daily, DeepSeek-V4.1-Flash 1214)

Draft 2026-12-28 ~02:15 CST, from RC4 state (rc3 + 162, 163/163b, 164, 166; 165 reverted).
Goal: finish what RC3/RC4 chased — decode 70+, prefill 3k, 8-stream TTFT tail — plus hygiene.

| # | Item | Target | State after RC4 | First slice |
|---|---|---|---|---|
| 1 | Decode 70+ tok/s | ≥ 70 | 163/163b concurrent encoder: +5.1–5.4 % step (probe 56.6 → 59.5; daily ≈ 65). 162 map: step ~44 ms = ~25 ms kernels + ~19 ms serial per-layer chain (808 launches × ~20 µs); 163 cut 664 barriers but the in-layer chain is serial; `haz_ranges` ceiling ~5 % | **167** — cut the layer chain: fuse the small per-layer ops (rope+attn, logits+sample, mhc fold+post already folded) and/or cut remaining launches (gemm_nt_ggml 1.6 ms, drafter moe_q 1.6, rope 1.7, logits 1.7). Bar +5 % decode; 70 needs ~−4 ms/step — plan 2 slices |
| 2 | 8-stream TTFT tail | p99 ≤ 10 s (median ≤ 5 s) | 166: p99 48–54 s, **queue wait 97–99 %** of it (prefill only 0.43 s p50); 4 slots at 89–90 % occupancy; chunked prefill already on, irrelevant for BB's short prompts + long decodes; replay: best non-preemptive policy p99 38.9–46.9 s vs ~18 s floor → **needs 8 slots or preemption**; 8 slots hits the M=32 `ref_ngram_ids` crash + −40 % decode | **168** — fix the M=32 verify band (`ref_ngram_ids`) and recover its decode, raise `max-num-seqs` 4 → 8; measure L8 p99/p50 + per-req decode (must hold ≥ 21) + agg. Bar: L8 p99 ≤ 25 s with agg ≥ 58; stretch ≤ 10 s. If 8 slots cannot hold decode, **169 preemption** (evict/pause a long decode slot for the queue head) |
| 3 | Prefill 3k tok/s | ≥ 3k at 8k–64k | 164 K=32 attn tile (+2.5 %, bit-exact; ~2.92k @8k, 2.87k @16k). 165 said the remaining 1.6× attn gap is the per-block 4-sgroup partial-exchange barrier — but the bench was **broken (reject, reverted)**; re-measure first (`165b`), then the 4-sgroup shared-tensor tile rewrite (MPP `matmul2d<16x32x512, 4 sg>` hits 129 TOPS; needs softmax/PV layout change) | **170** — 165b (fix the bench: buffer order, real bit-compare) then **171** — 4-sg shared-tensor attn tile. Bar +5 % prompt @8k & 16k; stretch 3k |
| 4 | Hygiene | — | 165b bench fix; profile-ops breaks draft acceptance at M>1 (161 couldn't profile the verify band); `adv_row` rare crash (2 sightings, no repro); 152 optional; rec165/rec166 fixtures not needed (no kernel) | fold 165b into item 3; profile-ops fix in the first slice that needs a verify-band profile; keep the 163b hazard test pattern (host test per state machine) |

## Floors (state plainly)

- Decode: MoE gate_up/down at bandwidth bound (~875–910 GB/s of a 630 GB/s-roof per card
  accounting for reuse); every remaining ms is launch overhead or a serial dependency. 70 needs
  ~250 fewer launches or a fused multi-op kernel — not micro-tunes.
- TTFT: no scheduling tweak gets p99 ≤ 25 s at 4 slots (replay). It is 8 slots (fix + decode
  recovery) or preemption.
- Prefill: single-kernel levers cap near +3 % after 164; 3k needs the attention layout rewrite
  (≈ +5–7 % prompt) plus one more family.

## Landed since rc3 (`4880e4a2`)

162 (decode launch map + RadMetalStats), 163 + 163b (concurrent encoder + hazard fixes),
164 (attn K=32 tile +2.5 %), 166 (TTFT map, NO-CHANGE), 165 revert.
