# 149 — decode MoE per-expert slot grouping (verify band M = 1 + draft depth)

**Base** `mac/metal` @ `9c5c5612` (rebased clean: 145/146/147/154 merged) · **Branch**
`night/149-decode-moe-slots` · **Code tip** `a6f661ec` (docs commit follows). **Gate PASS**
`69fbf3fb78ca8d77` on `a6f661ec` (see Result).

## Finding: the base already groups by expert slot

Slice 116 is in the base: `gg_dec_moe_gated_iq2/iq3` and `gg_dec_moe_slots_iq2/iq3` already
carry `cnt` templates (1/2/3/4 tokens per slot) and grid.y = routed-row slot, and `gg_moe_m`'s
gated/sparse-verify predicates route the M=4 verify band to them. Row bench old arm at M=4
grouped (14 slots: 10×cnt2 + 4×cnt1, T=24) reads **gated iq2 0.1814 ms/call**, matching the
129/143 profile gated ~0.182 ms/call — the brief's "works per routed row" premise is stale
and the 25 % bar is asked against a base that already pays one weight decode per expert slot.
149 stacks on 116 with:

1. `gg_dec_moe_slotlist` — 32-thread prefix kernel (chunk counts in threadgroup memory →
   ascending `slots[k] = (expert<<32)|(start<<16)|cnt`) plus
   `MTLDispatchThreadgroupsIndirectArguments {tiles,1,nslots}`.
2. `gg_slg_moe<T,G>` kernels (`gg_dec_moe_slg_iq2/iq3`, `gg_dec_moe_slgg_iq2/iq3`) run grid
   `(tiles,1,nslots)` through `dispatchThreadgroupsWithIndirectBuffer` — no idle routed-row
   line, no per-slot binary search; same `gg_slot_emit` / `gg_slot_gated_emit` bodies and
   arithmetic order (bit-identical to 116).
3. `GG_SLOT_FF` loads the 8 bf16 x values of a group as one 16-B aligned `uint4`
   (`as_type<float>(w<<16)` == `gg_bf2f`), bit-identical.
4. Path enabled only for `T > 3*top_k` (M ≥ 4, the spec-ON greedy verify band); M = 1..3
   (spec-OFF) stay on 116's grid. Env rollback `RADIANCE_MOE_SLOTS=0` (default on).

Files: `libr4d/r4d_ds41_ggml_dec.metal` (sha256 `77e3701f3916f8c62154f569fb8e376b24de1d0653c175e01f1dfba29a234d80`),
`libr4d/r4d_ds41_ggml_metal.mm` (sha256 `3a9bd1a5c431fc33c1726909781ea05ceacb8ad733a9a244986d6208fd0a5ab5`),
`tools/bench_moe_decode.mm` (sha256 `e9227b1b1b07854e3e810729098aa85cb00807dc0e29a19fbbf2ae7baad3ad65`),
`docs/reports/149-decode-moe-slots.md`, `tasks/149-decode-moe-slots.md`, `MEMORY.md`.

## Committed row bench

From the repo root (compiled/run on the Mac against `~/m149/r4d_ds41_ggml_dec.metal`, same
sha256 `77e3701f…a234d80`):

```
clang++ -O2 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
  tools/bench_moe_decode.mm -o /tmp/bench_moe_decode
/tmp/bench_moe_decode libr4d/r4d_ds41_ggml_dec.metal
```

Shapes: DS41 iq2/iq3 gate_up (N=4608, K=5120, gated Yw=2304) and down (N=5120, K=2304), 384
experts, top_k=6, tpt=32*ks (256/192); M=4 grouped = 14 slots (10 cnt2 + 4 cnt1) or 24
single slots; M=1 = 6 slots. `old` = 116 routed-row grid `(tiles,T,1)`; `new` = build +
indirect `grid.z = nslots` (engine default path); `ind` = indirect GEMV alone. min/median
ms/call over 7×12 reps; bitdiff = u16 differences over the whole bf16 output.

| case (M=4 unless noted) | old | new | ind | bitdiff |
|---|---|---|---|---|
| gated_iq2 | 0.1744 / 0.1767 | 0.1723 / 0.1735 | 0.1666 / 0.1695 | 0 |
| gated_iq3 | 0.1850 / 0.1869 | 0.1863 / 0.1869 | 0.1819 / 0.1826 | 0 |
| down_iq2 | 0.1033 / 0.1050 | 0.0948 / 0.0969 | 0.0912 / 0.0929 | 0 |
| down_iq3 | 0.1072 / 0.1096 | 0.1035 / 0.1046 | 0.0993 / 0.1001 | 0 |
| gated_iq2 M=1 | 0.0755 | 0.0801 | 0.0766 | 0 |
| gated_iq3 M=1 | 0.0868 | 0.0893 | 0.0861 | 0 |
| down_iq2 M=1 | 0.0465 | 0.0508 | 0.0437 | 0 |
| down_iq3 M=1 | 0.0489 | 0.0508 | 0.0455 | 0 |
| gated_iq2 M=4 24 single slots | 0.2355 | 0.2357 | 0.2328 | 0 |
| down_iq2 M=4 24 single slots | 0.1375 | 0.1284 | 0.1243 | 0 |

Pre-change base (`44838a25`, no vector x load, no slot list): gated_iq2 M=4 old 0.1814 /
ind 0.1715; gated_iq3 0.1884 / 0.1872; down_iq2 0.1056 / 0.0939; down_iq3 0.1091 / 0.1009.
Default `new` vs pre-change base old: **gated iq2 −5.0 %, gated iq3 −1.1 %, down iq2
−10.2 %, down iq3 −5.1 %**; the pure slot-grid part inside the new binary (`new` vs `old`) is
gated iq2 −1.2 %, iq3 +0.7 %, down iq2 −8.2 %, down iq3 −3.5 %. M=1 `new` is 4–9 % slower →
the `T > 3*top_k` gate keeps M=1..3 on the old grid (spec-OFF; only shared uint4 x load).

Ablations (`~/m149`, not shipped): no-grid-table saved 33 % of gated iq2 M=4, no-x-dot saved
31 %, no-raw-load 9 %, empty dot 33 µs (18 %); table index masked to 8 entries saved 1.5 %
(cache footprint not the cost; selects/shifts are). `ks` sweep (1/2/3/4/8): ks=4 NOT faster
on repeat (0.189 vs 0.181 ms), ks=1/2/3 worse; a first ks=4 read of 0.103 ms was a transient
boost state, not reproducible. Half variant (half grid + half4 dot + preconverted half x):
0.1421 vs 0.1715 gated iq2 M=4 but needs a prep kernel, regresses iq3 (0.1646 vs 0.1872),
slower at M=1, rel_l2 1.9e-2–3.4e-2 (tol 3e-2) — rejected as mixed/risky.

## Engine A/B — quiet `:8020`, same binary (spec ON)

One server boot per arm on `~/ai/src/radiance-mac` (shared tree built from the branch:
`build/radiance_home/kernels/libr4d.so` 03:28:56 with `gg_dec_moe_slotlist`; exe mtime
02:39:59 unchanged — plugin only; `lsof` confirms the pid loads the fresh `libr4d.so`).
Daily `:8000` had no listener for the whole window (fact 2035); one battery
(`~/mac_battery.py`, temp 0, thinking off, spec ON config) per arm.

| arm | A old (`RADIANCE_MOE_SLOTS=0`) | B new (default) | Δ |
|---|---|---|---|
| `radiance:decode_step_seconds_recent` | 0.052333 s | 0.050886 s | **−2.77 %** |
| `radiance:decode_tokens_per_second` | 46.35 | 49.83 | +7.5 % |
| battery quick combined (296 tok) | 5494.6 ms / 53.87 tok/s | 5325.3 ms / 55.58 tok/s | **+3.17 %** |
| draft_tokens / accepted | 330 / 186 | 330 / 186 | unchanged |

Per prompt (n, old → new ms): 29x37 (3) 8.98 → 8.96; haiku (23) 778.6 → 746.9 (−4.1 %);
17x23 (8) 98.25 → 96.22 (−2.1 %); hello (6) 149.3 → 144.7 (−3.1 %); code (128) 2063.9 →
1993.9 (−3.4 %); doc (128) 2395.5 → 2334.5 (−2.5 %).

Content md5 (both arms byte-identical, all six prompts): 29x37 `390e9825`, haiku `b9744b10`,
17x23 `78fde286`, hello `9d9d58b4`, code `c2f6cbc4`, doc `940076c3` (the warm 443-char doc
variant).

Base snapshot arm (`~/m149/base`, mac/metal @ 9c5c5612, own plugins; run last): battery
55.41 tok/s (298 tok / 5378.2 ms), step 0.051675 s, decode tok/s 53.11, md5 hello `a771e398`
(8 tok) / doc `29b3ce6a` differ from both slice arms (spec-ON content is boot-dependent per
147's note; the slice's own old-vs-new arms matched). Same-window base-vs-new step Δ is then
**−1.5 %**; the paired arm A/B is the isolated 149 effect.

## Engine A/B — spec OFF (M=1)

Temp yaml `num-speculative-tokens: 0` + `draft-hybrid: off` + `draft-depth: fixed` +
`draft-coupling: off` (the adaptive depth keys refuse with depth 0; `fixed` accepted), same
binary, one battery per arm: `draft_tokens_total` 0 and `decode_rows_unspeculated_total` 294
both arms.

| arm | old (`RADIANCE_MOE_SLOTS=0`) | new (default) | Δ |
|---|---|---|---|
| `decode_step_seconds_recent` | 0.038663 s | 0.038693 s | **+0.08 %** |
| `decode_tokens_per_second` | 25.645 | 25.638 | −0.03 % |
| battery quick combined (298 tok) | 11149.9 ms / 26.73 tok/s | 11158.9 ms / 26.71 tok/s | +0.08 % |

**No spec-OFF regression >2 %** (both arms identical code path: `T ≤ 3*top_k` takes the old
116 grid). Content md5 identical both arms: 29x37 `390e9825`, haiku `b9744b10`, 17x23
`78fde286`, hello `a771e398`, code `c2f6cbc4`, doc `29b3ce6a` — equals the base snapshot
arm's content (spec-OFF law is deterministic).

## Kbench (new `libr4d.so` on Mac, `--home build/radiance_home --fixture … --all-rows`)

All fixtures in this tree's `data/kbench_rows/*.rkb` pass (the named floors rows_ggml /
rec91c_attn / m3 / rec74 are not present in this tree — `find` empty):

- **rec116_slots 8/8**, worst rel_l2 **7.785e-05** — the sparse-band MoE fixture runs the
  default path; it is the committed fixture for the new kernel (plus the committed
  `tools/bench_moe_decode.mm` bitdiff-0 row bench)
- rec113_dec256 8/8 1.652e-05 · rec121_attn_dec 8/8 5.307e-05 · rec122_glue 64/64 6.821e-04 ·
  rec138_fuse 14/14 6.758e-05 · rec138_pcn_hc3 4/4 7.796e-08 · rec140_attn_dec 12/12 5.307e-05
  (2 vacuous) · rec141_fuse 14/14 1.952e-04 · rec145_index_gather 80/80 exact · rec78 40/40
  4.418e-05 · rec93b_prefill 16/16 1.886e-2 · rec97_nax_i8 4/4 1.886e-2.

## Verdict

- **MoE decode family bar ≥25 % (stretch ≥35 %): MISSED.** Bench deltas vs pre-change base:
  −5.0 % gated iq2, −1.1 % gated iq3, −10.2 % down iq2, −5.1 % down iq3 → family
  ≈ **−4…−10 %**; measured engine step **−2.77 %** (same-binary pair), battery +3.17 %.
  The base already had 116's per-expert grouping; the remaining lever is slot-list
  compaction + vector x load, bit-identical.
- Spec-OFF: **no regression (+0.08 % step)**, content identical.
- Determinism: old/new arms byte-identical md5 (spec ON and OFF); bench bitdiff 0 every case;
  kbench rec116 8/8.
- Gate **`69fbf3fb78ca8d77` PASS** on `a6f661ec`: build-host 677.2 s (197 tests, 2 skipped),
  build-mac 5.1 s, smoke-mac `radiance-on-mac-ok`; evidence
  `/home/don/llms/research/harbor/.harbor/evidence/2026-12-27T09-38-18-290Z-radiance-mac-69fbf3fb78ca8d77.json`.
- Mac state: `:8020` killed, `:8000` daily restored from `~/ai/src/radiance-mac-daily` and
  smoked, `mac_free_149` touched, fork `night/149-decode-moe-slots` pushed (no merge).
