# 180 — daily 8 slots: `max-num-seqs: 4 → 8` (config only)

**Branch:** `night/180-daily-8slots` · **Base:** `main` @ `88c40acd` (rc7 + roadmap) · config only, no engine
change, no rebuild (measured on the existing Mac main build `build/bin/radiance`, Dec 28 18:00).

## Result (bar MET)

Quiet `:8020` from the new `deploy/mac/mac-daily.yaml` (port 8020 via sed), `probe_l8_ttft.py --levels 8
--requests 48` (BB v1 corpus `~/m166/corpus/v1`, temp 0.7, 8 clients) ×2:

| arm | ok | wall s | agg tok/s | TTFT p50 / p99 | decode p50 (p90) tok/s |
|---|---:|---:|---:|---:|---:|
| 4 slots, BB `rc7-cand` L8 (reference) | 48/48 | — | 66.4 | 13.3 s / 35.2 s | 23.9 (—) |
| 8 slots, 179 paired off (`RADIANCE_GG_MROW=0`) | 48/48 | 206.5 | 69.9 | 0.884 / 1.193 s | 12.92 (16.6) |
| 8 slots, 179 on ×3 (runs A/B/C) | 48/48 | 191.7–200.2 | 72.7–75.6 | 0.847–0.874 / 1.202–3.266 s | 13.05–13.34 (17.0–18.2) |
| **8 slots, this slice — run A** | 48/48 | 195.5 | 72.9 | 0.844 / 6.907 s | **13.80** (18.76) |
| **8 slots, this slice — run B** | 48/48 | 201.5 | 72.7 | 0.888 / 6.702 s | **13.65** (18.56) |

Bars: TTFT p50 ≤ 5 s **MET** (0.844 / 0.888 s) · p99 ≤ 10 s **MET** (6.907 / 6.702 s) · agg ≥ 58 **MET**
(72.9 / 72.7) · per-req reported (decode p50 13.80 / 13.65, +2–3 % vs 179's 13.05–13.34) · no `cu`
refusal (0 `cu` lines in serve + smoke logs; both runs 48/48, only the startup `--control-vector ...
refused` note) · single-stream 3/3 token-id md5 same **`6cb97536` / `55451685` / `b2e5c399`** (decode
43.21 / 46.43 / 47.40 tok/s vs 179's 43.55 / 46.69 / 47.77; M ≤ 6 path untouched) · 4-doc + image smoke:
caps chat/tools/reasoning/grammar/image/logprobs true, 4 docs coherent (KV cache, quant bullets, prefix
caching, MoE router), image `Red`.

**The p99 is the cold first wave, not steady state.** Requests 9–48 (40 reqs): TTFT p50 0.819 / 0.815 s,
p99 1.243 / 1.068 s. The 6.7–6.9 s tail is the first 8 requests of the boot (prefill/queue 5.99–6.25 s in
both runs); 179's boots paid 1.2–3.3 s for the same 8 requests. Well under the ≤10 s bar, but don't
expect 1.2 s p99 on every boot.

## The honest trade

- Slots do not make the engine faster per request. Single stream is unchanged (md5 3/3). Under a full
  8-way burst each request decodes at **13.7 tok/s instead of 23.9** at 4 slots (~43 % slower) because the
  step verifies 8 streams (M 13–18) instead of 4, and aggregate only rises 66.4 → 72.9 (+10 %).
- What it buys is admission: at 4 slots the 5th–8th request of a burst waited 13.3 s median / **35.2 s
  p99** for its first token (queue wait); at 8 slots nobody queues (p50 0.82 s, steady-state p99 1.1–1.2 s).
- Net for the daily: one user reading long output still gets ~43–47 tok/s; eight concurrent users each
  get ~13.7 tok/s and all start in under a second. The TTFT tail goal item closes at this cost.

## Files changed

- `deploy/mac/mac-daily.yaml`: `max-num-seqs: 4 → 8` + one-line comment. No engine/MSL/test/build change.

## Artifacts / state

`~/m180/` (`l8_a.json/txt`, `l8_b.json/txt`, `serve.log`, `m1.json/txt`, `smoke180.py`, `smoke180.log`,
`smoke180_out.json`, `mac-daily.yaml`, `mac-8020.yaml`; host copy `~/.hermes/cache/scratch/m180/`).
Mac: daily `:8000` stopped for the window and left **down**; `:8020` killed (smoke's exit); `:8010`
untouched. Gate PASS `dd28f30b5c6618d8` on `fbcef60e` (build-host after the known ccache `__FILE__` trap
`text_test`/`quant_test`/`recipe_test` objects rebuilt `CCACHE_DISABLE=1`; build-mac, smoke-mac ok);
docs follow-up re-gated on the final tip. Fork `night/180-daily-8slots` pushed, `ls-remote == rev-parse
HEAD`; **no merge**.
