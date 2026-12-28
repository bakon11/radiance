# 175b — fix 175 review reject: `tg[16]` OOB write + rstd/slice-done race; daily crash

**Branch:** `night/175b-fold-oob` · **Base:** `main` @ `5fee3613` (175 merged `9bda7a45`)
**Rollback:** `RADIANCE_FOLD_SPLITPCN=0` (unchanged; base `ds_pcn_mix_qfw`, grid 56).
**Files changed:** `libr4d/r4d_ds41_attn.metal` only (sizing + ordering; no arithmetic change, no new fixture).

## Fix 1 — `tg[16]` OOB write (64 B every launch)

`ds_pcn_mix_qfs4` declared `threadgroup float tg[16]` (libr4d/r4d_ds41_attn.metal:2544) while the q
stage writes `tg[i * 16 + sg]` with `QPT = 2` (:2489 → indices 16–31). The q stage is 512 threads
(16 warps) × 2 q per TG, so `tg` must hold `16 * QPT`. Fixed to `threadgroup float tg[16 * 2]`,
matching `ds_pcn_mix_qfw`.

Scratch/stride audit for the same bound:
- `QPT` is `constexpr int QPT = 2` in `ds_pcn_mix_qfw_body`; the only QPT-indexed shared array is
  `tg` (threadgroup). `acc[QPT]` is per-thread (local), not scratch/threadgroup.
- `STRIDE = Q + (SPLIT > 1 ? 5 + SPLIT : 2)` = `Q + 9` for the 4-slice kernel; .mm allocates
  `mix_cnt_buf(s, rows * (Q + 9))` and launches grid `rows * 4 + rows * NQ` (68 at rows=4,
  `NQ = (Q+1)/2 = 13`). Kernel slot map (all within `Q+9`): `0..Q-1` q partials, `Q` q-done
  counter, `Q+1` row flag, `Q+2` slice counter (now arrival S + completion S), `Q+3..Q+6` slice
  ss partials, `Q+7` rstd, `Q+8` rstd-ready flag (tail `5+S` = 9 entries zeroed by fin). No other
  QPT/SPLIT-indexed scratch or stride in the new path.

## Fix 2 — rstd / slice-done zeroing race

175's `fin` zeroed all `Q+9` entries (`rowp[0..Q+8]`) as soon as all q TGs finished. Nothing
guaranteed the four pcn slice TGs had already read `rstd` (`Q+7`) or left their spin on the
rstd-ready flag (`Q+8`): a scheduled-late slice could read 0 into `rstd` (zeroing its `y` range)
or spin forever on a zeroed flag.

Fix (counter before zeroing):
- `rowp[Q+2]` now counts slice **arrivals** (`S`) and then slice **completions** (`S`), total
  `2*S`; the last slice no longer resets it early (175's reset is removed).
- Each slice's tid 0 reads `rstd` once (after the flag/spin), hands it to its warps through
  `tg[0]` (threadgroup broadcast instead of 512 device atomic loads), and increments the
  completion count **at the read**, before the `y` pass. The last slice reads its own `inv`
  directly into `tg[0]` and signals the same way.
- `ds_pcn_mix_qf_fin<HC, TAIL, SPLIT>` spins in tid 0 until `rowp[Q+2] >= 2*S` before zeroing
  `rowp[0..Q+TAIL-1]` (SPLIT>1 only; SPLIT=1 unchanged, no wait).

This adds no barrier beyond 175's: the non-last slice reuses its existing spin barrier to
publish `tg[0]`, the last slice reuses the existing arrival barrier; the signal happens before
`y` so fin's wait overlaps the `y` pass instead of extending the kernel. An earlier version that
signalled after `y` with a post-`y` barrier measured a ~0.1–0.2 ms/step slowdown and was replaced
by this version (`out_ab`/`out_ab2` vs `out_ab3`). Math is unchanged: `rstd` is still the f32 sum
of the 4 slice partials in slice order, `y` bits identical to 175's fold.

**Evidence the race was live on 175:** `rec175` replay on 175 gave worst rel_l2 `2.470e-03`
(attributed to bf16 y ulps); on 175b the same fixture passes at `1.337e-07`, identical to the
`SPLITPCN=0` arm. 175's own fold arm was not deterministic across boots: `out_ab`/`out_ab2` rep1
md5 `8e04f511` vs `out_ab3` rep1 `1b1b67d8`. After the fix the three 3-rep paired boots
(`out_ab`, `out_ab2`, `out_ab3`) all reproduce `95fb4e77 / 53010bc8 / 95fb4e77`.

## Crash — `~/ai/daily.log` context, plausibility (no promise)

- First boot (the crash build): `ENVIRONMENT` lists only `RADIANCE_API_KEY` → `RADIANCE_FOLD_SPLITPCN`
  unset → split-pcn default **on** (`daily.log:315-316`).
- Timeline: boot listens on `:8000` (:402); a 4-token chat completes (:403); a 200-token chat stream
  (`msgs=3, prompt=94, max_tokens=200`) completes at 34.3 tok/s / 7.73 s (:404-406); a second
  same-shape stream (`prompt=92`) starts (:407) and the process dies before any `done` line:
  `Segmentation fault: 11` (:409). No `.ips` report exists for `radiance` under
  `~/Library/Logs/DiagnosticReports`.
- Plausibility: the OOB is a 64-byte threadgroup write on **every** fold launch (77 calls/step) and
  the race can zero the rstd of a slice or stall a slice TG on the flag (GPU timeout / corrupt y).
  Either is a credible destabiliser under the BetterBench burst, and the crash is a SIGSEGV with no
  host dump. It is **not proven**: a GPU-side fault normally surfaces as a Metal command-buffer error
  rather than a host SIGSEGV, and the 48-request burst on the fixed build did not crash. Treated as
  plausible contributor only; no guarantee that this fix alone removes every crash source.

## Verification

**Quiet `:8020` same-build paired A/B** (doc 2346 tok greedy 120 × 3 fresh reps, cache 0, one boot
per arm, `~/m175b/out_ab3`, env `RADIANCE_FOLD_SPLITPCN` 0 vs 1; build = worktree rsynced +
`scripts/mac/mac-build.sh`):

| rep | base step ms / tok/s / tok/step | fold step ms / tok/s / tok/step | paired step | md5 base / fold |
|---:|---|---|---:|---|
| 1 | 43.9 / 60.80 / 2.67 | 43.5 / 62.75 / 2.73 | −0.4 ms | 92257d74 / 95fb4e77 |
| 2 | 44.6 / 61.20 / 2.73 | 44.2 / 63.19 / 2.79 | −0.4 ms | 53010bc8 / 53010bc8 |
| 3 | 44.4 / 60.10 / 2.67 | 44.2 / 60.35 / 2.67 | −0.2 ms | 93ae9b85 / 95fb4e77 |
| median | **44.4 / 60.80** | **44.2 / 62.75** | **−0.4 ms** | |

- Step **−0.4 ms median** (paired −0.4/−0.4/−0.2; bar ≤ −0.35 met), decode **+3.21 % paired median**
  (block median 60.80 → 62.75 = **+3.21 %**; per-rep +3.21/+3.25/+0.42 %; bar ≥ +0.8 % met).
- tok/step: rep 3 equal (2.67/2.67); reps 1/2 gain exactly one accepted draft (2.67→2.73,
  2.73→2.79) because the bf16 drift changes the text — same pattern 175 reported (2/5 reps gained
  one draft).
- **Drift honest:** rep 2 md5 identical to base (53010bc8); reps 1/3 diverge at bf16 near-ties
  (base 92257d74/93ae9b85 → fold 95fb4e77, coherent same-topic paraphrase, finish `length`).
  `SPLITPCN=0` reproduces `92257d74/53010bc8/93ae9b85` exactly. A separate 5-rep sweep (intermediate
  build, `out_ab5`) showed adaptive draft-depth variance (2.61–2.79 tok/step, rep1/4 md5 matches or
  differs with the random warmup state) — the existing adaptive-draft regime, not a kernel race;
  the bar run is the 3-rep paired `out_ab3`.

**rec175 fixture re-checked** (math unchanged; `RADIANCE_FOLD_SPLITPCN=1`):
`rad-kbench --fixture data/kbench_rows/rec175_mhc_fold_split.rkb --all-rows --coverage data/kbench_rows`
→ **6/6 pass, worst rel_l2 1.337e-07** (same as `=0` arm; trace `ds_pcn_mix_qfs4 grid=68 x 1 tg=512`).
The 175 replay's `2.470e-03` is not reproduced; the fixture's recorded oracle rows are unchanged, so
no re-record was needed.

**48-request concurrent burst at 4 slots** (`~/m175b/burst.py`, `~/m175b/burst.json`, fold build
`RADIANCE_FOLD_SPLITPCN=1`, `max-num-seqs 4`, 16 client workers → 4 in-flight + ≤12 queued):
**48/48 ok=true** (HTTP 200, non-empty content, finish stop/length), wall 57.7 s, server alive and
a follow-up request ok after the burst, no crash. `:8020` killed after.

**Smoke** (`~/m175b/smoke175b.py`, fold default on): caps chat/tools/reasoning/grammar/image/
logprobs true; 4 docs coherent (KV cache, quantization bullets, prefix caching, MoE router) +
image `Red`.

## Artifacts / harness

`~/m175b/`: `cfg8020.yaml`, `arms_ab.json`, `run170.py`, `smoke175b.py`, `burst.py`, `burst.json`,
`burst_serve.log`, `ab.log`, `ab2.log`, `ab3.log`, `ab5.log`, `out_ab`, `out_ab2`, `out_ab3`,
`out_ab5`, `smoke175b.log`, `smoke_out.json`. Build via `scripts/mac/mac-build.sh` from the
worktree. `:8020` killed, daily `:8000` stopped and left **down**, `:8010` untouched.
Gate: PASS `0f284466b783c105` on `0afb381c`.
