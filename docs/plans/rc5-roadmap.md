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

## Update 2026-12-28 ~14:20 CST — after 167..176 (supersedes the slice column above)

| Item | State now |
|---|---|
| 1 Decode | 167 NO-CHANGE (launch map). **171** PLE overlap: −0.7 ms / +1.46 %. **174** drafter `moe_gemm_q` vectorized E2M1: family −47 %, step −0.7 ms, +1.75 %, bit-exact. **175** fold split-pcn `ds_pcn_mix_qfs4`: fold family −17 %, step −0.4 ms, +2.0 %; OOB `tg[16]`+race → **175b** fixed (`tg[16*2]`, done-counter; rec175 back to 1.337e-07, burst 48/48 ok, +3.2 % paired). Probe ≈ 62.3 tok/s. **BB `rc5-cand-c` (daily :8000, 753ac82c, 40/40 ok): single-stream per-category median ≈ 72.0 tok/s (rc4 67.5); L1 48-req median 72.7 (rc4 67.6); pooled sample median 66.4 (rc4 67.2, bimodal — prose 34.9 pulls it); mean 65.2 vs 63.0 (+3.5 %); 7/8 categories up (reasoning median 44.0 vs 51.0, noisy)** |
| 2 8-stream TTFT | 168/168b: 8-slot works on `:8020` (p50 ~0.99 s / p99 ~2.85 s) with honest non-nax tiled pipes; agg 67.6; per-req decode ~12.6 (below the 21 bar) → daily stays 4 slots until MoE multi-row band; stale-`cu` refusal 1/5 under 8-slot load (169 verify_rows assert, staging corruption dump only) |
| 3 Prefill | 165b: corrected bench killed the 4-sg barrier-gap claim (nobar only 4–15 %); 165c: `persistent` arm bit-exact but 0.96× → **NO-CHANGE**; needs a new lever (3k @32k/64k still open) |
| 4 Hygiene | **176**: `adv_row` segfault root-caused — `m_memcpy_ranges_async` shared extent → `span_of(src)` `gpuAddress` fallback blitted garbage over `cu/sid/q/rows`; fixed (separate sext/dext extents) + `n_slot` guard + host test; repro 3/9 → 0/12; 3 production `.ips` (04:23, 12:33, 13:05) all in this stack. 170/172/173/175's 16-head TG: NO-CHANGE (fold `fn` L2-resident; attn MMA-bound; split-K matmul2d under bar; 16-head TG 0 %). **RC5 cut 15:02 CST** (tag `v2.13.0-rc5` on `43485e2c`, both tarballs on GitHub). **Tarball re-baselined** quiet `:8020` (`rc5-tarball-b`, 40/40 + 48/48 ok): catmed 73.6 / pooled 67.7 / L1 72.1, prefill 2123/3241/3040/2846/2867, L8 59.8 / 21.1 p50 15.3 p99 48.3 — matches `rc5-cand-c`. |

Closed 12-28 16:15: decode 70 confirmed on BB (`rc5-cand-c`), RC5 cut + tarball re-baseline done.
Closed 12-28 17:53: **prefill 3k @32k/64k — 177 map (per-chunk fixed cost ~0.6–0.8 s +
`index_score` O(N^1.79)) → 178 config-only chunk 12288 + prefill-span 2 → BB `rc6-cand` prefill
2130/3218/3654/3654/3525 (2k/8k/16k/32k/64k), decode 73.6; RC6 cut (tag `v2.13.0-rc6`, `719bd582`).**
Closed 12-28 19:46: **179 `gg_mrow` multi-row shared-weight GEMV (M 7..32) — dense band 83.0 → 45.3
ms/step, kernel-sum step 197.2 → 153.3 ms; BB `rc7-cand` L8 agg 59.0 → 66.4, per-req 20.4 → 23.9,
p99 47.6 → 35.2 s; single-stream flat; RC7 cut (tag `v2.13.0-rc7`, `f878ccf9`).**
Closed 12-28 20:39: **180 daily 8 slots (`max-num-seqs: 8`, config only) → BB `rc7-8slot`:
L8 agg 74.6 / per-req 12.8 / TTFT p50 0.84 / p99 1.15 s (4 slots 66.4 / 23.9 / 13.3 / 35.2 s),
single-stream 74.4, prefill 3678/3535 @32k/64k; RC8 cut (tag `v2.13.0-rc8`, `bf45de52`). RC3
roadmap complete — all goal items closed.**
Open (next line): 8-slot per-req ≥21 (needs tensor-core dense kernel + MoE slot rewrite — MoE
at BW floor ~773 GB/s); `index_score` 2× at depth; cut-rc.sh nit: BODY.md inside `$OUT` is
deleted by its own `rm -rf` (pass a path outside `$OUT`).
