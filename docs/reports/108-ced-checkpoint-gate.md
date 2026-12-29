# 108 — CED on checkpoint-ending chunks: drop the `!batch->n_checkpoints` gate term

**Status:** complete — `ced_split_gate` no longer refuses a chunk that ends on a checkpoint: the
snapshot is taken from the live slots **after the whole step** (`deepseek41` sets no
`ckpt_snap_ok`/`ckpt_cut`, so every checkpoint is at a chunk's end and `save_checkpoints()` runs
behind both CED passes on the same stream). 22k spec-OFF 22k **4 035.7 ms** (A 4 126.9, 106-C
4 438.7), 130k **28 304.0 ms** (A 30 752.8), hashes exact, decode median **60.94 tok/s**; the
12 288 checkpoint is byte-identical to arm A (`5cdd9230e34034bf` all 4 ranks) and a prompt resumed
from it matches a cold full prefill. Gate `222c5db471f69660` PASS, requested ctest 24/24, daily
`:8010` restored + watchdog active; no merge.

**Size:** M · **Base:** `night/107-gg-wm-args` (`1e07f7d9`) · **Branch:** `night/108-ced-checkpoint-gate`

## 1. Gate diff (`arch/deepseek41/deepseek41.cpp:3357`)

```diff
+    /* deepseek41 has no mid-step snapshot (ckpt_snap_ok 0): a checkpoint at a chunk's end is copied
+     * from the live slots after the whole step (save_checkpoints), so both CED passes have written it. */
     const bool ok = m.ced && m.ced_cut > 0 && m.aw == g.world && !m.zero &&
                     batch->draft_pass == 0 && !batch->enc &&
                     batch->phase == RAD_PHASE_PREFILL &&
                     batch->n_seq_decode == 0 && batch->n_seq == 1 && batch->n_spec <= 0 &&
-                    !batch->n_bidi && !batch->score_only && !batch->n_checkpoints &&
+                    !batch->n_bidi && !batch->score_only &&
                     !batch->control_vector && batch->n_out <= 1 &&
```

`!batch->control_vector` kept as-is (GLP-steered stays full-path). `pass_key()` shares
`ced_split_gate()`, so the split pass still reports live/unkeyed (`pass_key == 0`) on a
checkpoint-bearing chunk. Host test added in `tests/deepseek41_test.cpp`
(`ds41_ced_prefill_splits_encoder_and_decoder_passes`): `RadBatch b_ckpt.n_checkpoints = 1` →
`pass_key == 0`; the existing `b_cv.control_vector = 1` refusal stays `1`.

## 2. What `n_checkpoints` means and when the snapshot is taken

- `core/sched/batch.cpp:1417-1426,1725`: every step entry with `ckpt_tok >= 0 && ckpt_slot >= 0`
  adds one `checkpoint_tok`/`checkpoint_slot` pair (`n_checkpoints = n_ck`). The entry's
  `ckpt_tok` is the sequence's last token of a checkpoint interval, and the scheduler plans
  chunks so a checkpoint lands where a step ends. **`ckpt_cut`** (the interior, mid-chunk cut
  `e.ckpt_tok + 1 < e.n_tokens`) is only set when `ckpt_cut_on_`, i.e.
  `RadArchProbe::ckpt_snap_ok` (`core/engine.cpp:2887`, `engine_bringup.cpp:1866`).
- `deepseek41` never sets `ckpt_snap_ok` and never calls `rad_ckpt_snap` (`grep` in
  `arch/deepseek41/`: no hits). So for this arch `ckpt_inside_ = 0`, `ckpt_cut == 0`, and every
  checkpoint is at a chunk's end (`inside=0` in every `ckpt-hash` line below).
- `core/engine.cpp:2335-2339`: `save_checkpoints()` is called in the step loop **after** the step's
  issue/join, and `checkpoint_save()` is enqueued on each rank's `ctx.stream()` — the same stream
  that already carries CED pass 0 (encoder layers + cut layer KV/index over all T rows) and pass 1
  (cut + decoder layers over the staged trailing band, including the chunk's last token). The
  copy therefore reads the state after the entire step, with the band's tail rows already written
  by pass 1. No mid-split snapshot exists, so the minimal safe variant is the full drop; no
  `ced_force`/pass-1 special case needed.

## 3. Build, gate, host tests

Tip `8c43b4fc` (`cmake` configure + `cmake --build build -j8`, gfx1201), harbor evidence
`2026-12-29T06-33-57-004Z-radiance-1214-hip-222c5db471f69660.json`:

```json
{ "verdict": "pass", "status": "passed", "recipe": "radiance-1214-hip",
  "steps": [ { "id": "configure", "exit": 0, "ms": 2928, "status": "passed" },
             { "id": "build", "exit": 0, "ms": 808297, "status": "passed" } ],
  "digest": "222c5db471f69660" }
```

- `ctest --test-dir build -j8 -R 'ref_test|arch_test|deepseek41_test|engine_e2e_test'`:
  **100% tests passed, 0 failed out of 24** (29.24 s), `ctest.txt`.
- Extra checkpoint/prefix tests: `ckpt_store_test` and `kv_prefix_state_test` pass (2/2).
- `checkpoint_test` (weight-checkpoint format suite) **SEGFAULTs** pre-existing in
  `Checkpoint::add_lora` right after `a_deepseek_v4_release_is_imported_as_fp8_blocks_and_mxfp4_experts`;
  reproduced identically on the 106 and 107 builds (untouched by this one-line gate change). Not
  in the requested set.
- Final-tip gate re-run on `413376a3` (report/task/MEMORY only after `8c43b4fc`, source unchanged):
  PASS digest `5d012332d1a1152d` (configure 714 ms, build 544 ms), `gate-final.log`.

## 4. Checkpoint correctness (`:8011`, `arm-exact.yaml`, `RADIANCE_DEBUG_CKPT_HASH=1` on the kA/kC arms)

`ckpt_probe.py`: P22 = the 19 213-token fixed 22k prompt; P2 = P22's first 700 `unit` lines
(~14 000 tokens, crossing 12 288) + a divergent tail = 20 023 tokens.

**(a) 22k twice (C, `warm`):** request 1 cold `cached: 0`, 4 024.0 ms; request 2
`cached: 19200` (>0), 252.1 ms, **same `text_sha256 ff4bad565851cbeb…`** (and same
`req_sha256 df50bee4…`). A's `coldp2` boot also sees 22k hitting `cached: 12288` from P22's
prefix, then `19200`.

**(b) resume after the 12 288 checkpoint:** C `p2-resumed` matched the cached prefix at exactly
**`cached: 12288`** (the snapshot that 108's CED-split chunk 1 wrote) and continued to 20 023
tokens: 1 865.1 ms, `text_sha256 ff4bad565851cbeb…` / `req_sha256 6b0c33ee…` — identical to
both cold full prefills of P2: C fresh `p2-cold` 4 219.0 ms and A `p2-cold` 4 305.2 ms (same
hashes; see §5). Its tail snapshot at 20 016 is also byte-identical to A's (`4bcd0e76d1f269f9`).

**(c) 12 288 checkpoint written on both arms:** grep of `ckpt-hash` lines (`a-b-108/A-ckpt-hash.txt`,
`C-ckpt-hash.txt`), 12 lines per arm (3 snapshots × 4 ranks):

| pos | A (CURRENT) | C (108) | bytes | inside |
|---|---|---|---|---|
| **12 288** | `5cdd9230e34034bf` (r0–r3) | **`5cdd9230e34034bf`** (r0–r3) | 5 922 840 | 0 |
| 19 200 | `aafcd8e93d781e4c` | `aafcd8e93d781e4c` | 5 922 840 | 0 |
| 20 016 | `4bcd0e76d1f269f9` | `4bcd0e76d1f269f9` | 5 922 840 | 0 |

Every snapshot is byte-for-byte equal across arms, and `linear_checkpoints_written_total` is 3 on
both. No E/W lines beyond the shared startup warnings in any arm log.

## 5. GPU A/B (`:8011`, A = CURRENT freeze `ds41-1214-v2130-indexer-block-20261228`, C = 108 build `eebb369678e1eae9`)

`a-b-108/run_all108.sh`, `window.log`; exact arms spec-OFF `arm-exact.yaml`, decode arm spec-ON
`arm-speed.yaml` (= daily recipe), 48-token decode ×3. A binary sha `b06288a274bdc2d3`.

| probe | A | C (108) | C vs A |
|---|---:|---:|---:|
| 22k cold (19 213 tok) `prompt_ms` | 4 126.9 | **4 035.7** | −2.21 % |
| 130k cold (130 013 tok) `prompt_ms` | 30 752.8 | **28 304.0** | −7.96 % |
| P2 cold (20 023 tok) `prompt_ms` | 4 305.2 | 4 219.0 | −2.00 % |
| P2 resumed (`cached: 12288`) `prompt_ms` | — | **1 865.1** | — |
| decode 48 tok, 3 reps (tok/s) | 48.76 / 57.72 / 59.11 (med 57.72) | 52.17 / 60.94 / 62.03 (**med 60.94**) | +5.6 % |
| `req_sha256` 22k / 130k / P2 | `df50bee4…` / `0abe58c8…` / `6b0c33ee…` | identical | — |
| `text_sha256` all prompts | `ff4bad565851cbeb…` | `ff4bad565851cbeb…` | exact |

Acceptance: 22k ≤ ~4 250 ms ✓ (4 035.7; 106-C was 4 438.7 → −9.1 %), 130k ≤ ~31.5 s ✓
(28.30 s), hashes `ff4bad565851cbeb…` identical ✓, decode ≥ 59 tok/s ✓ (60.94 median).
Layout unchanged from 2.14 (`activation arena 3.20 GiB`, `checkpoint interval 12288, max_tok 6144`,
device allocations 12 / 110.68 GiB; `ced=1 cut=20 n_layer=40 kv_max=20` on both).

**Verdict: candidate for promote** — 109 = daily gauntlet (long4096 + soak + mempress + quality)
then the `CURRENT` swap. No merge here.

## Artifacts — `/home/don/llms/models/research/radiance/a-b-108/`

`run_all108.sh`, `window.log`, `exact_probe.py` `decode.py` `ckpt_probe.py` `arm-exact.yaml`
`arm-speed.yaml`, `A-exact.json` `C-exact.json`, `A-ckpt.json` `A-ckpt-hash.txt` `C-ckpt.json`
`C-ckpt-hash.txt` `A-ckpt-metric.txt` `C-ckpt-metric.txt` `C-p2cold.json`, `A-decode.json`
`C-decode.json`, `arm-eA.log` `arm-eC.log` `arm-cC.log` `arm-kA.log` `arm-kC.log` `arm-sA.log`
`arm-sC.log`, `ctest.txt` `ctest-extra.txt`, `gate.log`. Shared `a5-exp/boot-arm.sh` +
`arm-payload.sh` gained an optional `CKPT_HASH` argument (`RADIANCE_DEBUG_CKPT_HASH=1`, empty
default, no behaviour change).
