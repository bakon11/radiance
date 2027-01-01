# Slice 188 — AMD prefill mhc family kernel/fold (`mhc_mix` + `mhc_post_collapse_rmsnorm`)

**Status:** done — landed on branch `night/188-amd-mhc-prefill` (base
`night/186-amd-engram-kv` @ `4ad02a67`), code commits `bd8ec367` (bench188) and
`6c609e9b` (mix WV4 FMA + pcn vector fast paths + bench exactness); gate **PASS digest
`90b4e9c27bd2dc3e`** (`radiance-1214-hip-p188`, incremental configure 714 ms / build
22,608 ms on commit `6c609e9b`, evidence
`.../2027-01-01T14-16-53-691Z-radiance-1214-hip-90b4e9c27bd2dc3e.json`); docs-tip re-gate
**PASS `DOCS_GATE_DIGEST` on `DOCS_COMMIT`**; pushed to fork, left unmerged.
**Date:** 2027-01-01 · **Size:** L.

## Result

Both prefill MHC forms landed with size-guarded fast paths in `libr4d/r4d_ds41_elem.hip`:

- **`mhc_mix`** — WV4 split kernel (`mix_split_kernel<HC, RB, 4, 2, CH, true>`, 4 waves per
  block, 2 accumulation tiles) with **FMA** (`__fmaf_rn`) product fusion; applies only when
  `RADIANCE_MHC_PREFILL` bit 2 is on (default), `HC <= 4` and `rows >= 128`. Weighted
  prefill family **5559.42 → 3942.63 ms per 4-rank aggregate = 1.4101×** (both arms
  3874.34 ms = 1.4349×); rows=12288 call **2.5825 → 1.8207 ms = 1.4184×**.
- **`mhc_post_collapse_rmsnorm`** — 128-thread vector kernel
  (`post_collapse_norm_vec_kernel` / `post_collapse_norm_vec_run`, 8-column loads, virtual
  256-lane sumsq fold) behind bit 1 + `hc <= 4 && rows >= 128 && n%8==0` and 8-aligned
  strides; weighted family **5174.68 → 5081.72 ms = 1.0183×**, rows=12288 call
  **2.5599 → 2.5158 ms = 1.0175×**; **bit-identical** (`bitdiff 0`, same hash) on every rows
  shape and both pcn width arms (w32/w16).
- Combined weighted family **10734.10 → 8957.38 ms = 1.1984×** (≥1.10× acceptance; stretch
  ≥1.25× missed). `mix_wv4`-only combined 1.1895×, pcn unchanged in that arm.
- **Exactness recorded** (mix FMA is not bit-identical): bitdiff `119568 / 294912` words,
  maxabs **2.384e-7**, rel_l2 **4.78e-8** at rows=12288; 67203 maxabs 2.384e-7 rel_l2 4.42e-8
  @7104; 25080 maxabs 1.788e-7 rel_l2 4.86e-8 @2560; rows 29/1 (unfused old path) bitdiff 0.
  Non-finite 0 everywhere. Summation order: the same lane-strided column partial order is
  kept; only the multiply-add product is fused (one rounding instead of two) in the WV4
  path; pre/post/comb math and all guards unchanged.
- `RADIANCE_MHC_PREFILL` bit mask: `0` rolls both paths back (bit-identical baseline),
  `1` = pcn vector only, `2` = mix WV4 only, `3`/unset/other = both (default).
- Decode 138 `ds_mhc_mix_qf` path and rows 29/1 unchanged; no non-mhc kernel or host dispatch
  change; generic any-world TP4/host ABI kept.

## Bench-first evidence

- Build: `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201`
  then `cmake --build build -j8` (host + gfx1201, `build/radiance_home/kernels/libr4d.so`).
- Harness: `tools/bench188.cpp` (sha256
  `eab41f818045e33b75536715b94da43fdf17eb5c41fe967a0dbd486b8fb2fa0e`, commit `6c609e9b`)
  compiled `hipcc -std=c++17 -O2 -I abi tools/bench188.cpp -o .../bench188 -ldl`; run
  `/home/don/.hermes/cache/scratch/bench188 build/radiance_home/kernels/libr4d.so 20`
  (`n=5120 hc=4 iterations=20`; rows from the 130k spec-OFF call mix: `12288` full chunks
  ×10, `7104` tail ×1, `2560` CED band ×11 per band weight, `29` tiny tail ×1, `1` decode
  step ×15). Only in a leased AMD daily-down window; daily restored after and before every
  engine arm (health ok, `OK`/`391`, timer active).
- Profile baseline rows (main136 `a-b-136prof`, 130k spec OFF, 4-rank aggregate):
  `mhc_mix` 5.7 s = 4.75 % wall (27 calls × 80 weights rows, `n=5120 hc=4`);
  `mhc_post_collapse_rmsnorm` 4.8 s = 4.03 % wall (11 calls + 4×27 output_norm);
  together 8.78 % of the 120,072 ms wall. bench baseline weighted family 10,734 ms ≈ the
  profiled 10.5 s pair.

### `mhc_mix` (min / avg ms per call; base vs mix_wv4 vs both)

| rows | base min/avg | mix_wv4 min/avg | both min/avg | ratio (base/mix_wv4) | ratio (base/both) | bitdiff | maxabs | rel_l2 |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 12288 | 2.5825 / 2.6911 | 1.8207 / 1.8527 | 1.7819 / 1.8117 | 1.4184 | 1.4493 | 119568 | 2.384e-7 | 4.784e-8 |
| 7104 | 1.5096 / 1.5683 | 1.0913 / 1.1096 | 1.0805 / 1.0946 | 1.3833 | 1.3971 | 67203 | 2.384e-7 | 4.417e-8 |
| 2560 | 0.5881 / 0.6069 | 0.4005 / 0.4060 | 0.3978 / 0.4025 | 1.4684 | 1.4784 | 25080 | 1.788e-7 | 4.862e-8 |
| 29 | 0.0398 / 0.0410 | 0.0397 / 0.0402 | 0.0396 / 0.0401 | 1.0025 | 1.0051 | 0 | 0 | 0 |
| 1 | 0.0288 / 0.0294 | 0.0286 / 0.0292 | 0.0287 / 0.0291 | 1.0070 | 1.0035 | 0 | 0 | 0 |

Weighted 4-rank family (`mix` weighting from profile multiplicities):
base **5559.42 ms**; `mix_wv4` **3942.63 ms = 1.4101×**; `both` **3874.34 ms = 1.4349×**.
Candidate rows 12288 hash `4906467a8f63e507` (base `d31987429db15432`).

### `mhc_post_collapse_rmsnorm` (w32 main / w16 main; min / avg ms per call)

| rows | w32 base | w32 pcn_vec | ratio | w16 base | w16 pcn_vec | ratio | bitdiff |
|---:|---|---|---:|---|---|---:|---:|
| 12288 | 2.5599 / 2.5958 | 2.5158 / 2.5193 | 1.0175 | 2.5530 / 2.5843 | 2.5166 / 2.5199 | 1.0145 | 0 |
| 7104 | 1.4892 / 1.5134 | 1.4679 / 1.4813 | 1.0145 | 1.4923 / 1.5092 | 1.4682 / 1.4801 | 1.0164 | 0 |
| 2560 | 0.5520 / 0.5746 | 0.5399 / 0.5530 | 1.0224 | 0.5517 / 0.5741 | 0.5399 / 0.5525 | 1.0219 | 0 |
| 29 | 0.0273 / 0.0278 | 0.0272 / 0.0276 | 1.0037 | 0.0272 / 0.0275 | 0.0270 / 0.0276 | 1.0074 | 0 |
| 1 | 0.0261 / 0.0265 | 0.0259 / 0.0264 | 1.0077 | 0.0259 / 0.0263 | 0.0258 / 0.0262 | 1.0039 | 0 |

Weighted 4-rank family: base **5174.68 ms**; `pcn_vec` **5081.72 ms = 1.0183×**; hash
`b5b88c3b6a935f95` unchanged w32, `67ebe64f8d57cf6f` unchanged w16. Every other measured
form is ≥1.003× (min-row noise included), safely above the 0.995× floor; no non-finite.

Combined pair family: base **10734.10 ms** → `mix_wv4` 9024.35 ms (1.1895×), `both`
8957.38 ms (**1.1984×**). Acceptance floor 1.10× cleared; stretch 1.25× missed by 0.4 %.

## Engine A/B (`:8011`, same slice binary, env off vs default on)

- Daily AMD `:8010` down windows leased with `/home/don/.hermes/cache/scratch/daily_window.lease`
  (Mac `:8000` up/check before each down; `window-down.sh` stopped timer + ONE `kill -TERM`;
  `restore-daily.sh` restored daily, health ok + `OK`/`391` answers + timer active; lease
  released after every arm).
- Config: `/home/don/.hermes/cache/scratch/arm-unprof136.yaml` (`port: 8011`, `profile-ops:
  false`, `max-num-batched-tokens: 12288`, `num-speculative-tokens: 0`); binary =
  `build/bin/radiance` + `build/radiance_home/libr4d.so` from commit `6c609e9b`; fresh boot
  for every arm; each arm ran 64k then 130k once; off arms exported
  `RADIANCE_MHC_PREFILL=0`, on arms left the env unset (default both).
- **130k prompt** (`probe130k.py`, `req_sha256
  0abe58c8d915ea252ce0692594d0488fe42e1c9eb2f358f89bab20a43e656cda`, 130,013 tokens,
  completion 16, cached 0, `text_sha256 ff4bad565851cbeb9a22394e664180984d53a9d59f0e23b7e62fb015d55907e6`):
  off reps `25468.1 / 25326.4 / 25339.0` ms mean **25377.8 ms**; on reps
  `24825.4 / 24817.9 / 24832.5` ms mean **24825.3 ms**; **−2.177 %** vs base (bar −0.8 %).
- **64k prompt** (`probe64k.py`, `req_sha256
  ea65d05cbda41d0c8fdd4942f44f8e46fb4ec104c9ef294e22fddcbc0bb64194`, 64,083 tokens,
  completion 16, cached 0, `text_sha256 04f55498c1bfaafd8fceb8137cd1e92cc2fe176052b498a7553770b550c2ccd1`):
  off reps `12604.3 / 12691.0 / 12647.8` ms mean **12647.7 ms** (extra off4 12621.8 ms);
  on reps `12429.1 / 12390.3 / 12438.2` ms mean **12419.2 ms**; **−1.807 %** vs base
  (bar −0.5 %). Output text hashes identical across all 7 boots for both prompts.
- **Spec-ON quality quick check** (config copy of `arm-P1` with `num-speculative-tokens: 5`,
  `profile-ops: false`, port 8011; fresh boots env off vs default on; `gen_gsm8k_eval.py
  --limit 8 --max-tokens 256`, `gen_humaneval_eval.py --limit 4 --max-tokens 512`): GSM
  **8/8 both**, HumanEval **4/4 both** (100 % pass held). Output text not 100 % bit-identical
  under spec-ON: GSM 7/8 identical predictions (1 differing prediction still passes),
  HE 3/4 identical raw prefixes/lengths (HumanEval/1 code_len 864 vs 891, both pass);
  consistent with spec-ON greedy drift plus the small FMA rounding recorded above.

## Tests / gate

- `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201` +
  `cmake --build build -j8` full build OK (838 s first build; incremental 22.6 s after the
  final comment edit; gfx1201).
- `ctest --test-dir build -R '^(ref_test|arch_test|deepseek41_test|config_test)$'
  --output-on-failure`: **4/4 PASS** (no changes to config flag inventory, arch fake or
  ref/arch tests; 186's pre-existing config flag legal values untouched).
- Gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-1214-hip-p188
  --repo "$PWD"`: **PASS `90b4e9c27bd2dc3e`** on code commit `6c609e9b` (configure 714 ms /
  build 22,608 ms; evidence
  `/home/don/llms/research/harbor/.harbor/evidence/2027-01-01T14-16-53-691Z-radiance-1214-hip-90b4e9c27bd2dc3e.json`);
  docs-tip re-gate **PASS `DOCS_GATE_DIGEST` on `DOCS_COMMIT`**.

## Files

- `libr4d/r4d_ds41_elem.hip` — `mhc_prefill_mode()` env mask, `mix_split_kernel` FMA
  variant (`FMA` template flag) and `HC<=4 && rows>=128` WV4 branch, pcn 8-column vector
  kernel + guarded dispatch; decode rows 29/1 still old path.
- `tools/bench188.cpp` — standalone HIP bench (dlopens `libr4d.so`; min/avg ms/call,
  nonfinite, bitdiff + maxabs/rel_l2, hash, profile-weighted 4-rank family totals; rows
  argument overridable).
- `docs/reports/188-amd-mhc-prefill.md`, `tasks/188-amd-mhc-prefill.md`, `MEMORY.md`.
- Scratch-only harness helpers: `ab188_arm.sh`, `ab188_quality.sh` under
  `/home/don/.hermes/cache/scratch/` (not repo code).

## Risks / not changed

- `mhc_mix` WV4 FMA is **not bit-identical**: 119568 differing f32 words at the largest call
  (maxabs 2.384e-7, rel_l2 4.78e-8, no non-finite); 130k and 64k 16-token `text_sha256`
  remained equal, and spec-ON HE/GSM pass rates held 4/4 and 8/8, with a couple of greedy
  texts differing under spec-ON. `RADIANCE_MHC_PREFILL=0` restores bit-identical baseline.
- pcn vector alone is only 1.018× (bandwidth-bound); the ≥1.20× bar is met by `mhc_mix`
  (1.418× at 12288 rows, 1.410× family); combined family 1.198× misses stretch 1.25×.
- Fast paths guard `rows >= 128` (and pcn alignment/shape); decode 138 `ds_mhc_mix_qf` and
  rows 29/1 are unchanged. No host dispatch, ABI, world/TP4 or host-backend change; no
  merge.
- Not measured: independent TP4/any-world collectives outside the single-card exported-entry
  bench, full 164 HumanEval / 200 GSM spec-ON suites (quick 4/8 subset run instead), and
  Mac arm re-run (no Mac code touched).
