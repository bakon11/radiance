# 88 — Long-context decode collapse + 12k prefill + prefix cache

Size L · Base `mac/metal` @ `9026bb35` · Branch `night/88-prefill-long-context`
Harbor recipe: `radiance-mac`. Gate must be PASS (digest recorded) before finishing.
**Do NOT merge into `mac/metal`.** Commit + push `night/88-prefill-long-context` to `fork`, fill Result + MEMORY.md.

## Where we are (slice 87 Result, 2026-12-20, gate 9810e233ff4508c3)

- `mac/metal` @ `9026bb35` (87 merged). Mac daily config baked: `deploy/mac/mac-daily.yaml`
  (spec ON 5 / ngram 0 / draft-hybrid on / host-pool-mib 4096) + `scripts/mac/serve-mac-daily.sh [PORT]`.
- 87's prefault fix works: cold first prefill 3466 → 2317.8 ms; short-ctx decode quiet **205 tok/s**.
- Prefill (max_tokens 2): 819 → 50.8 · 2989 → 54.2 · 9726 → 38.0 tok/s.
- **THE BLOCKER — decode slows linearly with context.** ~5 ms/token at ctx 22 (~205 tok/s) but
  ≈ 0.22 ms MORE per context token: ctx ~85 → ~40 ms/tok (code 128 tok, 24.6 tok/s), ctx 2337 → 523 ms/tok
  (doc 128 tok, 66.9 s = 1.91 tok/s), ctx 5.4–9.5k → ~1.17 s/tok (long4k 4096 tok = 4,807 s = 0.85 tok/s).
  0.22 ms per context token is the size of ONE Metal command-buffer round-trip → suspect a per-key/per-token
  GPU dispatch or host read-back inside the attention path (e.g. a per-position loop in `attn_sparse_sink` or the
  indexer/kv path), not bandwidth. Verify before fixing.
- **Prefix cache:** turn 2 with the identical 2391-token prefix got `cache_n 0` and re-prefilled 37.3 s.
- **11k prompt kills the engine:** prefill_p12k prompt 11,019 → after 126.6 s step 0 failed:
  `moe_gemm_ggml … the weight stager could not stage this op's weights` (file tier 4208 demand reads, 19.24 GiB;
  hint: raise --host-pool-mib) → HTTP 500 then 503; engine stopped. `host-pool-mib: 4096` too small.
- TensorFold (live `:8000`, greedy): 29×37 46.5 tok/s · code 106.5 · doc 2337 prefill **981** tok/s, decode **81.6**.
- Open caveats: rec74 libref host `mhc_mix` hc=8 mismatch; 22 unrelated Metal `device_test` fails;
  stale iq2/iq3 fixtures; M=1-only MXFP4 fixture.

## Scope

### A. Diagnose the context-scaling decode (investigate first, measure before touching code)

1. On `:8020` with `mac-daily.yaml`: decode a fixed short prompt to 256 tokens at a pre-filled ~2.3k context
   (one prompt, same text twice) with `--profile-ops` (or the serve per-op profile) — per-op ms for one decode
   step at ctx 22 vs ctx 2.3k. Also run spec ON vs OFF (`--num-speculative-tokens 0` or config) to split
   spec-verify cost from the base step.
2. Name the op that grows with context and its scaling (per-context-token cost, number of dispatches/syncs).
   Write the finding down before changing anything.

### B. Fix the dominant path (Metal, general — any model/TP, no lab special cases)

3. Likely targets (pick by the profile): per-position sync/dispatch loop in `libr4d/r4d_ds41_attn_metal.mm` /
   `r4d_ds41_attn.metal` (`attn_sparse_sink`), a host read-back per token, or spec-verify walking positions one
   by one. The fix should make one decode step at ctx ~2.3k cost ≈ a few ms over ctx 22 (TF's 12 ms/token is
   the yardstick). Do NOT trade exactness: the four serve answers must stay byte-identical (below).
4. If the cost turns out to be the indexer/top-k or kv_store read, say so and fix there.

### C. 12k prefill survives

5. Size the host pool so an ~11–12k-token prompt completes on the baked daily config (raise `host-pool-mib`
   and/or make it follow the model's largest MoE weight set; do not just document a bigger flag in the task).
   Re-run `m87_pfx12k.py` (Mac `~/m87_pfx12k.py`, 11,019 tokens) to completion — no 500/503, engine alive.

### D. Prefix cache (investigate; fix or document)

6. Find why turn2 with the same 2391-token prefix reports `cache_n 0`: is prefix reuse implemented on this
   path at all / knob off in `mac-daily.yaml` / broken on Metal? Fix if small (config or one bug), else state
   plainly in Result what would be needed.

### E. Bench + proof

7. Same-prompt table after the fix: 29×37 (ctx 19), code (128 tok), doc 2337 (128 tok), long4k prompt
   5414 → 2048 tok. Report prompt tok/s, decode tok/s, `cache_n`, wall. Compare to TF rows above.
8. Any touched row: kbench vs libref. Gate PASS; commit + push; Result + MEMORY.md; `:8020` stopped;
   TensorFold `:8000` and AMD `:8010` untouched.

## Discipline

- Build `scripts/mac/mac-build.sh`; SSH `-i ~/.ssh/id_ed25519_mac -o BatchMode=yes hlabs@192.168.1.165`;
  single rsync target `~/ai/src/radiance-mac`. `:8020` only for test serves; stop when done.
- Never touch TensorFold `:8000`/LaunchAgent or restart AMD `:8010`.
- Exactness: scalar summation order = libref; kbench fixture + the four serve answers byte-identical
  (`1073`; exact winter haiku `Snow-capped peaks stand tall,\nWinter's breath upon the ridge,\nSilent, white, and still.`;
  `17 multiplied by 23 is **391`; `Hello! How can\n can I help`).
- `/home` 91 G free: if the host build hits ENOSPC delete `build-host` in OLD merged worktrees
  (`.worktrees/night/70..86-*/build-host`, recomputable), never model files.
- Harbor gate: `bun /home/don/llms/research/harbor/workflow/src/cli.ts gate radiance-mac --json --repo <worktree>`;
  evidence under `~/llms/research/harbor/.harbor/evidence/`.
- Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0`. Codeberg sometimes rejects
  ref-updates with `cannot lock references` — retry a few times before giving up.
- The AMD→Mac stock-weight rsync (DeepSeek-V4.1-Flash-1214 → `~/ai/models/`) may still be running the first
  ~45 min: it is NOT a bench input; Mac CPU/disk contention is possible early on.

## Result (slice 88, 2026-12-21, gate **2e125ac27341b8b9** PASS, commits `77e16070` + `b2f80d7c` + this Result commit)

**A + B — the context-scaling op is the Metal indexer, fixed by 256-thread rows.** Before (slice 87,
`--profile-ops` on `mac-daily.yaml`, short + 2337-token doc): the rows that grew with context are
`index_topk` and `index_candidates` at `width=409601`: `index_topk` **2091.9 ms / 49 calls =
42.69 ms a call** (four layers `#1390 #1222 #1054 #1558`; width=204801 rows 573 ms / 49 = 11.7 ms a
call) and `index_candidates` **351.8 ms / 49 = 7.18 ms a call** (`#885`). Both MSL kernels began
`if (t != 0 || row >= M) return;` — **one thread a row** scanning all 409,601 keys serially, which is
the ~0.22 ms per context token. `attn_sparse_sink` (40 calls, 240 ms; per call grows with keys) and
host `embed_lookup_planes` were secondary. Fix in `libr4d/r4d_ds41_attn.metal` +
`libr4d/r4d_ds41_attn_metal.mm` (`77e16070`): `ds_index_candidates` and `ds_index_topk` run 256
threads a row — threadgroup `taken` bitset, per-warp `simd_shuffle_xor` key/index max, one 8-warp
combine by thread 0 with barriers; the `nw > 2048` / `C > 32768` cases keep the original one-thread
path. After rebuild: profile `index_topk` **16.4 ms / 12 = 1.37 ms a call** (×31), `index_candidates`
**4.8 ms / 14 = 0.34 ms a call** (×21). No selection or ABI change; both rows already resolved to
`ds41_*` on Metal, the slowdown was in the kernels' thread count.

**C — 12k prefill completes.** `deploy/mac/mac-daily.yaml` `host-pool-mib: 4096 → 8192` (host pool
budget 4.51 → 8.51 GiB, 372 → 935 pinned slots). On the baked config, `~/m87_pfx12k.py` (11,019
tok) **completes both turns**: turn1 prefill **118.1 s = 93.28 tok/s**, 4 tok decode 208.7 ms,
wall 118.34 s, finish length, engine alive; turn2 `cache_n 10992`, wall **0.73 s** (was step-0
`moe_gemm_ggml … weight stager could not stage` at 126.6 s → HTTP 500/503). Caveat: the Mac rebooted
between slice 87 and this test and the finished 476 GiB rsync left the page cache cold, so the
startup "already held" card memory fell 372 → 176 GiB and the weights pool grew 121.38 → 150.98 GiB
(all experts resident, SSD tier 0 B); the 8192 setting is the baked margin for the low-memory case.

**D — turn2 `cache_n 0` root cause: linear-state chunk geometry ignored the trunk window's tail
snapshot.** DS41 declares 40 `RAD_KV_WINDOW` trunk layers *and* `RAD_KV_CONV` state (the 2 eng tokens
layers, `kv_engram_tokens conv`), so `restored_state()` sets `has_linear=true`; `ChunkGeometry::
window_ckpt = !has_linear && interval > 0` is therefore **false** while the checkpoint slot does carry
the trunk window (`KVManager::has_window_snapshot()` true, "a checkpoint slot carries its window").
Under `prefix-resume: nearest` + `checkpoint-interval: 12288`, `tail_checkpoint` on the linear path
returns −1 below the interval, so a <12288-token prompt takes **no snapshot at all**
(`checkpoints_written 0`); turn2 finds the block hit (956/2391 tok) but `deepest_ckpt` has no slot →
`reuse 0` (`hit_cut no_snapshot`). Fix (`b2f80d7c`): `ChunkGeometry::window_tail` = `has_linear &&
has_window && prefix_cache && interval > 0`; `tail_checkpoint` applies the window-margin rule
(block − 16, floor `min(I, 528)`); `plan_chunk` cuts the chunk at that `wtail` when linear (so the
saved linear state is the snapshot's last token, unlike the window-only in-chunk snapshot). Turn2
now reuses **2368/2394** tokens in 0.53 s (was 37.3 s re-prefill); 11k turn2 reuses 10992/11019.

**E — same-prompt benches after the fix (final Mac build, quiet; `mac_battery.py` + `m87_pfx12k.py`).**

| prompt | before slice 87 | after slice 88 |
|---|---|---|
| 29×37 (ctx 19) | 205 tok/s decode quiet (≈5 ms/tok) | **197.5 tok/s** decode (15.2 ms / 3 tok = 5.1 ms/tok), prompt_ms 1809.1, wall 1.83 s, `1073` |
| code (13 tok prompt, 128 gen) | 24.6 tok/s (≈40 ms/tok at ctx ~85) | **26.81 tok/s** (4774.6 ms / 128 = 37.3 ms/tok), prompt_ms 393.7, wall 5.17 s |
| doc 2337 (128 gen) | 1.91 tok/s (523 ms/tok; 66.9 s) | **19.40 tok/s** (6596.8 ms / 128 = 51.5 ms/tok), prefill 32.2 s = 72.6 tok/s, wall 38.8 s |
| long4k 5414 → 2048 gen | 0.85 tok/s (1.17 s/tok; 4096 gen 4807 s) | **25.18 tok/s** (81.35 s / 2048 = 39.7 ms/tok), prefill 36.2 s = 149.4 tok/s, wall 117.6 s |
| 11k prompt 11019 | step 0 stager fail at 126.6 s, HTTP 500/503 | **turn1 prefill 118.1 s = 93.28 tok/s**, 4 tok 19.2 tok/s, wall 118.3 s; turn2 cache 10992 wall 0.73 s |
| prefix 2391 tok turn2 | cache_n 0, re-prefill 37.3 s | **cache_n 2368**, wall 0.53 s (turn1 22.7 s) |

The context slope is gone: spec OFF after the fix is **short ctx 14 = 64.8 ms/tok** (15.44 tok/s)
vs **doc ctx 2337 = 55.9 ms/tok** (17.89 tok/s) — flat/slightly faster at long ctx, versus old
0.22 ms per context token. What remains (~40–52 ms/tok typical, 5.1 ms/tok when DSpark accepts 3)
is fixed per-token forward work/acceptance, not context scaling. TF yardstick still ahead:
doc 81.6 tok/s, code 106.5, 29×37 46.5 (Mac 197.5 beats it).

**Exactness / kbench.** Four serve answers byte-identical (`mac_battery_on.json` vs
`m88_battery.json`: `1073`, haiku `Snow-capped peaks…still.`, `17 multiplied by 23 is **391`,
`Hello! How can\n can I help`; all six contents same). Mac rad-kbench: `rec74.rkb --all-rows
--max-cases 0 -v --op index_topk --op index_candidates`: **6 checked, 6 passed, 0 failed**, rel
0.000e+00 for both device rows vs libref host (both `ds41_index_*` exact). Full `rec74.rkb --all-rows`:
30 checked, 29 passed, 1 failed — the known pre-existing libref host `mhc_mix` hc=8 exact mismatch
(1.055e-08, tol 0), unchanged. `device_test` 22 pre-existing unrelated fails; rec85 8 pre-existing
`stream_gate_add` gap untouched.

**Gate:** PASS **2e125ac27341b8b9** (build-host 177/177, build-mac, smoke-mac `radiance-on-mac-ok`). Commit on branch `night/88-prefill-long-context`; `:8020` stopped, no
radiance process left; TensorFold `:8000` and AMD `:8010` untouched. Not merged to `mac/metal`.
