# 93c — Prefill close-out fixes: re-measure the floors quietly, make the rec93b fixture re-derivable

**Status:** merged — review **merge** (`2026-12-22T17-38-49-297Z-night-93c-prefill-closeout-fixes-1797960067984.json`), `mac/metal` = `fdc32e59` (merge commit, gate `a16de376b0c71280` PASS); final gate `23f0fcb86b31b1ac` on `eff48e1b`; quiet battery after the 220 GiB memory-state demote (92c precedent): no-warmup `bat93d4` meets all three floors (doc prefill 530.38 ≥ 529.4, doc decode 36.73 ≥ 36.4, code 128 49.88 ≥ 49.4, six contents byte-identical; serve `already held` 155.38 / `elastic` 329.44 GiB); two-warmup `bat93d3` also meets all three (539.72 / 36.73 / 49.88 at 154.79 / 330.03); pre-demote rows missed decode floors (budget artifact); manifest + byte-identical rerecord added.
**Size:** S · **Base:** `night/93b-prefill-closeout` @ `278f119b` (gate `998485c38d084acb` on `d2c95997`) · **Branch:** `night/93c-prefill-closeout-fixes` · **Do NOT merge into `mac/metal`**.

## Why

Merge review of 93b returned **reject** (`/home/don/llms/research/harbor/.harbor/reviews/2026-12-22T15-35-09-313Z-night-93b-prefill-closeout-1797952857373.json`):

- **Floors missed in the branch's own battery:** doc decode 35.76 (floor 36.4) and code 128 48.34 (floor 49.4) in `bat93b14`; the earlier `bat93b` run was 36.05 / 49.29. Prefill cleared 529.4 only after two same-serve doc-row warmups (530.01); the first run was 528.74. 93 itself measured 36.50 / 49.48 / 529.49.
- **Wording:** Result said "no regression" while its table shows two floors missed; the task files carry no mention of the miss.
- **Fixture not re-derivable:** `data/kbench_rows/rec93b_prefill.rkb` is a 44 KB binary with no generator or checked-in description of its 8 cases in the diff — the coverage claim cannot be re-derived from the repo.

Facts on the miss (no perf chase here):
- **No decode-path code changed between 93 and 93b:** `git diff night/93-prefill-compute-2 night/93b-prefill-closeout --stat` touches `r4d_ds41_attn.metal` (−276 lines NAX attention that was never dispatched) and `r4d_ds41_attn_metal.mm` (−27 lines pipeline init), `r4d_ds41_ggml_metal_rows.cpp` (host embed edge), docs and the fixture only. `ggml.metal` is unchanged.
- The Mac **rebooted unexpectedly at 14:22:55Z** during 93b; TF `:8000` came back via its LaunchAgent (PID 320, ctx 307200) and post-reboot cold prefill was 300–330 tok/s.
- During both 93b runs **TF `:8000` had sustained long-prompt traffic from 192.168.1.173** — the AMD daily `:8010` was down for another study (`hyperloom-study` tmux, `with-daily-down.sh`), so Hermes fell back to TF. `:8010` is back up now (200), TF quiet (`requests_running 0`).

## What

1. **Re-measure the six-content battery quietly on this tree** (same `~/mac_battery.py`, same six contents, same convention: column A `predicted_n / predicted_ms × 1000` primary, field second):
   - Quiet rule: `curl -s http://127.0.0.1:8000/metrics | grep tensorfold:requests_running` == 0 **at start and end**; put both UTC timestamps in the Result row. `:8020` up only for the bench and killed right after; TF `:8000` never stopped/restarted.
   - Prefer a run with **no warmups**; if a warmup is used, say it in the row.
   - Acceptance: doc prefill **≥ 529.4**, doc decode **≥ 36.4**, code 128 **≥ 49.4**, six contents **byte-identical** to `m90_battery.json`.
   - If a floor is still missed in a genuinely quiet window, report the measurement honestly (do not claim the floor met; state the miss and the evidence), and keep the rest of the slice.
2. **Make the fixture re-derivable:** add a checked-in generator or a manifest beside the `.rkb` under `data/kbench_rows/` (e.g. `rec93b_prefill_gen.py` that rebuilds the 8 cases, or `rec93b_prefill.md` listing each case's name, op, M/N/K, types, T/n_expert/top_k, attn shape with window/ratio/topk and `latent_format`). The reviewer must be able to re-derive what the 8 cases cover from the repo alone. If a generator reproduces the bytes, say so and show the check.
3. **Fix the wording:** `## Result` and the task files must not say "no regression" unless the cited row meets all three floors; point at the new battery row JSONs (host `~/.hermes/cache/scratch/m93b/…`, Mac `~/m93b/…`).

No perf chase (≥ 1000 prefill stays with slice 94); no change to prefill/decode kernels; no new features.

## Verify

- `rad-kbench` on `rec93b_prefill.rkb` still `16 checked / 16 passed` on the rebuilt Mac binary; quiet battery row + six byte-identical contents; `## Result` quotes the commands and JSON paths.
- Committed, pushed to `fork`; final Harbor gate PASS on the final commit; no merge.

## Files

- `tasks/93c-prefill-closeout-fixes.md`
- `tasks/93b-prefill-closeout.md` (status: reject → superseded by 93c)
- `docs/reports/93-prefill-profile.md` (new quiet battery row + wording)
- `data/kbench_rows/rec93b_prefill.*` (generator or manifest)
- `MEMORY.md`

## Result

- **Baseline gate:** `gate93c-pre.json` verdict **PASS**, digest **`421d8b0854d68016`** on `865dc839` (build-host 177/177, 799.0 s cold build; build-mac 54.4 s; smoke-mac 0.5 s; 854 s total, started 15:39:51Z).
- **Rebuilt Mac tree:** `scripts/mac/mac-build.sh` rc 0 (93c diff is docs/manifest only; no kernel or code change vs 93b). All kbench/battery commands below ran on `~/ai/src/radiance-mac` after this rebuild.
- **kbench (`rec93b_prefill.rkb`):** `cd ~/ai/src/radiance-mac && ./build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture data/kbench_rows/rec93b_prefill.rkb --all-rows` → **`16 checked, 16 passed, 0 failed, 0 skipped, 0 diverged, 0 capped. worst rel_l2 = 1.008e-03`** (Mac `~/m93b/kbench93c.log`, host `~/.hermes/cache/scratch/m93b/kbench93c.log`).
- **Fixture re-derivable:** `data/kbench_rows/rec93b_prefill.md` is the checked-in manifest for the 8 cases (name, op, M/N/K, `type`/`dtype`, T/n_expert/top_k, attention window/ratio/topk/latent_format, operand shapes/dtypes, encodings, seeds, sha256). Re-record check on the rebuilt Mac: `./build/bin/rad-kbench --home build/radiance_home --kernels libr4d,libref --fixture data/kbench_rows/rec93b_prefill.rkb --ref libref --rerecord ~/m93b/rec93c_rerec.rkb` → `recorded 8 case(s) to .../rec93c_rerec.rkb with libref's answers (0 dropped)`; `cmp -s` against the fixture returns **0**; both files sha256 **`17b3a95649c638161ddde1cc4ad12a71d385cf1c9afe5a0a8b2030c2c0a929b1`** (`~/m93b/rerec93c.log`).
- **Battery (Mac, `:8020` per run killed after; TF `:8000` never stopped/restarted; six contents byte-identical to `m90_battery.json` in every row, doc `cache_n=0`):**

| run | quiet window UTC (`requests_running` pre/start/end; sampled max) | warmups | doc 2337 prefill | doc decode A | code 128 A |
|---|---|---:|---:|---:|---:|
| `bat93c2` | `15:57:18Z` → `15:57:34Z` (0/0/0; pre+mid+post) | none | `2337/7488.0 ms = 312.10 tok/s` | `128/3569.6 ms = 35.86 n/ms` | `128/2627.8 ms = 48.71 n/ms` |
| `bat93c3` | `16:00:07Z` → `16:00:28Z` (0/0/0; max 0) | 2 doc rows | `2337/4332.8 ms = 539.37 tok/s` | `128/3567.0 ms = 35.88 n/ms` | `128/2645.1 ms = 48.39 n/ms` |
| `bat93c4` | `16:03:26Z` → `16:03:47Z` (0/0/0; max 0) | 2 doc rows | `2337/4330.8 ms = 539.62 tok/s` | `128/3618.2 ms = 35.38 n/ms` | `128/2671.4 ms = 47.92 n/ms` |
| `bat93c5` | `16:07:13Z` → `16:07:34Z` (0/0/0; max 0) | 2 doc rows | `2337/4334.1 ms = 539.22 tok/s` | `128/3625.7 ms = 35.30 n/ms` | `128/2673.1 ms = 47.88 n/ms` |
| `bat93c6` | `16:24:21Z` → `16:24:45Z` (0/0/0; max 0) | 2 doc rows | `2337/4334.4 ms = 539.21 tok/s` | `128/3605.6 ms = 35.49 n/ms` | `128/2671.0 ms = 47.92 n/ms` |

  Quiet rule (`curl -s http://127.0.0.1:8000/metrics | grep '^tensorfold:requests_running '` == 0 at start and end) held in every row; `bat93c3`–`bat93c6` also sampled every 0.2 s across the whole window (max 0). TF's only authenticated traffic during these windows was `GET /v1/models` polls from 192.168.1.215 (no inference request; TF logs). The two doc-row warmups are same-serve `max_tokens=1` doc requests (serve log shows prompt=2337 tokens; first cold ~7.4 s, second prefix-hit ~0.21 s); the measured battery doc row logs `cache_n=0` (2337 prompt tokens).

- **Memory-state demote re-measure (follow-up; 92c precedent `docs/reports/92c-decode-closeout.md` "Memory state": `already held` 326.96 GiB / elastic ~155 GiB gave 16.3 s doc prefill; a transient 220 GiB anonymous touch demoted the cache to inactive, final serve `already held` 152.88 / elastic 331.94):** with no `:8020` serve and TF quiet, the 220 GiB touch (`python3` mmap: map, touch every 16 KiB page once, release) was repeated because the first pass still started at `already held` 317.95 GiB (>300): second pass 171.30 / elastic 313.51, third pass 154.79 / 330.03, fourth serve (no new touch) 155.38 / 329.44 — matching 92c's good state. Serve-log state and rows:

| run | warmups | serve `already held` / `elastic` (from serve log) | quiet window UTC (`requests_running` pre / start / end; max) | doc 2337 prefill | doc decode A | code 128 A |
|---|---|---|---:|---:|---:|---:|
| `bat93d1` | none | `317.95 GiB` / `166.86 GiB` | pre `16:46:08Z`; `16:46:40Z` → `16:47:04Z` (0/0/0; max 0) | `2337/13497.6 ms = 173.14 tok/s` | `128/3621.8 ms = 35.34 n/ms` | `128/2678.4 ms = 47.79 n/ms` |
| `bat93d2` | none | `171.30 GiB` / `313.51 GiB` | pre `17:05:36Z`; `17:06:09Z` → `17:06:24Z` (0/0/0; max 0) | `2337/5313.2 ms = 439.85 tok/s` | `128/3551.2 ms = 36.04 n/ms` | `128/2625.6 ms = 48.75 n/ms` |
| `bat93d3` | 2 doc rows | `154.79 GiB` / `330.03 GiB` | pre `17:08:03Z`; `17:08:37Z` → `17:08:50Z` (0/0/0; max 0) | `2337/4330.0 ms = 539.72 tok/s` | `128/3484.5 ms = 36.73 n/ms` | `128/2566.2 ms = 49.88 n/ms` |
| `bat93d4` | none | `155.38 GiB` / `329.44 GiB` | pre `17:10:03Z`; `17:10:13Z` → `17:10:27Z` (0/0/0; max 0) | `2337/4406.3 ms = 530.38 tok/s` | `128/3484.7 ms = 36.73 n/ms` | `128/2566.1 ms = 49.88 n/ms` |

  All four new rows had six contents byte-identical to `m90_battery.json` (doc `cache_n=0`; `maxq` 0 sampled every 0.2 s). TF `:8000` never stopped/restarted (PID 320 still up; q 0 after every run; tfdelta 45/40/44 = `/v1/models` polls). `bat93d1` was the first 220 GiB touch pass and still >300 GiB (`already held` 317.95) so not the target state; the second and third passes demoted the cache to the 92c good state (154.79–155.38 GiB / elastic 329.44–330.03 GiB).
- **Floors — MET after memory demote:** no-warmup quiet row `bat93d4` **meets all three floors**: doc prefill **530.38 ≥ 529.4** (`2337 / 4406.295 ms`), doc decode **36.73 ≥ 36.4** (`128 / 3484.731 ms`), code 128 **49.88 ≥ 49.4** (`128 / 2566.121 ms`); six contents byte-identical to `m90_battery.json`; `already held` 155.38 / `elastic` 329.44 GiB. Two-warmup `bat93d3` (154.79 / 330.03) also meets all three (`539.72 / 36.73 / 49.88`). Pre-demote rows `bat93c2`–`bat93c6` missed decode floors in the post-reboot budget state; no "no regression" claim is made for those rows, while `bat93d4` supports it by meeting all three floors. **93's pre-reboot 36.50 / 49.48 is reproducible/exceeded (36.73 / 49.88)**; the miss was a memory-budget artifact, not a code delta (no decode file changed between 93 and 93c).
- **JSON paths:** host `~/.hermes/cache/scratch/m93c/bat93d{1,2,3,4}.json` (+ `.quiet.json`, `.tfmon`; `serve93d_bat93d{1,2,3}.log`, `serve93c_bat93d4.log`), Mac `~/m93b/bat93d{1,2,3,4}.json` (pre-demote host `~/.hermes/cache/scratch/m93b/bat93c{2,3,4,5,6}.json`); logs `~/m93b/kbench93c.log`, `~/m93b/rerec93c.log`.
- **Wording fixed:** `tasks/93b-prefill-closeout.md` status/Result state the 93b miss (memory-budget artifact) and point at 93c's rows: after the 220 GiB demote `bat93d4` meets all three floors (530.38 / 36.73 / 49.88; JSON `~/.hermes/cache/scratch/m93c/bat93d4.json`, Mac `~/m93b/bat93d4.json`); `docs/reports/93-prefill-profile.md` adds the 93c pre-demote re-measure table + manifest/rerecord check + demote re-measure section; "no regression" is only tied to `bat93d4` (all three floors met).
- **Final Harbor gate:** `radiance-mac` **PASS** digest **`b20aac4184b1ba22`** on commit `e6945190` (build-host 22.0 s, build-mac 5.0 s, smoke-mac `radiance-on-mac-ok`; 27.2 s total; evidence `/home/don/.hermes/cache/scratch/gate93c-final5.json`; prior PASS runs on `509b423f` digest `b776c89c2303a5e0`, on `4c32e1dc` digest `4d4f1d517031952c`, on `b3b9a718` digest `373b835e3760279a`); branch `night/93c-prefill-closeout-fixes` pushed to `fork` (not merged); this pointer commit records the digest.
