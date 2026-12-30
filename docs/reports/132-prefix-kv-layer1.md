# Slice 132 — prefix-KV layer 1 (P1.6 fingerprint, block inventory, read-only probe)

**Status:** complete — branch `night/132-prefix-kv-layer1`, code commit `9604c3f5`
(`9604c3f5786abbee023b0027141af00762733f63`; base main `ed60c377`; report + MEMORY follow-up
commit on top). Harbor gate PASS digest
**`8bca6aa34aa3ce8a`**; full `rad_suite_server` 535/535 (592 862 checks); review **VERDICT:
merge** (`/home/don/llms/research/harbor/.harbor/reviews/2026-12-30T19-58-20-562Z-night-132-prefix-kv-layer1-1798659692974.json`);
pushed to fork, left unmerged to main.

## Result

Layer 1 of the P1.6 gateway contract is exposed on the HTTP surface without changing the
plain `/sessions` payload or touching the running dailies:

1. `GET /server_info` → `engine.prefix_layout` fingerprint; no container path/size/mtime or
   `RAD_VERSION`; snapshot mismatch is a named reject (`snapshot_store.bytes_each`, live TP4
   `26,558,720` vs Mac TP1 `6,639,680` = 4×).
2. `GET /sessions?blocks=1` → per-session token-exact chain block hashes, label, tier block
   counts, idle/age, and snapshot/resume fields; `label` ungated on this inventory call (the
   keyless LAN gateway reads it), plain/`?blocks=0` `/sessions` keeps privileged gating and its
   byte/size shape.
3. `POST /prefix-cache/probe` → read-only (`PrefixCache::probe_hit`, no LRU/clock/stat moves)
   with `prompt` (engine tokenizer) or `token_ids`; returns matched tokens/blocks/identity
   (`blocks`), resume tokens, echoed model.

## What changed

- `core/engine.cpp`, `core/engine.h`: `prefix_layout_json()` (schema 1, model, arch, quant,
  `tensor_parallel`, KV dtypes, rope scaling, `block_size`, `checkpoint_interval`, `resume`,
  `grid`, `grid_origin`, per-group `kv_groups` name/kind/dtype/ck_dtype/block_size/bytes/
  state_bytes/layers/blocks, `snapshot_store.bytes_each`/`checkpoint_slots`). Wired into
  `Engine::engine_info()` from rank-0 plans and the checkpoint store (`ck_store_.slot_bytes()`,
  `capacity()`); plan fields are omitted when no rank exists (uninitialised test Engine). The
  fingerprint reuses the layout half of `Engine::prefix_file_identity()` (`engine.cpp:4344`)
  and excludes container path/size/mtime and build version. `engine_info()` declaration moved
  to the public read-only section for the wiring test.
- `core/server/iface.h`: `SessionStat::blocks`, `PrefixProbe`; `IScheduler::sessions_with_blocks`;
  `prefix_layout_reject()` compares schema/arch/model/quant/dtypes/rope/block_size/checkpoint
  interval/grid/grid_origin/resume/kv_groups then snapshot-store bytes each/slots, naming the
  first mismatch.
- `core/server/bridges.h`: `fill_prefix_probe()` (shared by engine_server and tests) calls
  `probe_hit(..., include_host=true)` and `PrefixCache::block_hashes()`; `SchedulerBridge::
  sessions_with_blocks()` fills hashes from `IdleTiers::session_chain`.
- `core/mem/prefix.h`: added `PrefixCache::block_hashes()` using the same `chain_all` chain
  (token ids, block index, block size; never raw text), read-only.
- `core/server/admin.cpp`: `handle_prefix_cache_probe` validates `model`, exactly one of
  `prompt`/`token_ids`, token-id shape, and `token_ids` count ≤ `lim_.max_ctx` (400 with
  named `param`; same bound covers the engine prompt-token path after tokenizing); errors
  named `model` / `prompt` / `token_ids`; 501 when no cache.
- `core/server/dashboard.cpp`, `core/server/front.cpp`: `?blocks=1` dispatches to
  `sessions_with_blocks`, ungates `label` there, and bypasses the Front `/sessions` cache
  (plain shape's `{name, privileged}` cache key stays).
- `core/server/server.cpp`, `server.h`, `engine_server.cpp`: route `POST /prefix-cache/probe`;
  `Deps::prefix_probe` callback wired to engine ranks under `sched_.hold()` calling the shared
  helper (`core/engine_server.cpp` and `core/server/front.cpp` are outside the task's bounded
  file list but needed for the engine callback and Front cache-shape bypass).
- `tests/server_test.cpp`: 4 new cases (`prefix_kv_layer1_*`) — fingerprint shape and named
  rejects (incl. block_size/schema), real IdleTiers→SchedulerBridge inventory + plain gating,
  probe prompt/token_ids hit/miss/model/errors/`max_ctx` bound, and a real `PrefixCache`
  configure+insert probe checked against `prefix_key` chain hashes; also constructs a real
  `Engine` and checks `Engine::engine_info()` carries `prefix_layout`.
- Docs: `docs/PREFIX-KV-SHARING.md` line refs refreshed (`prefix_file_identity` now
  `core/engine.cpp:4344`); `tasks/132-prefix-kv-layer1.md` header base corrected to `ed60c377`,
  same line ref.

## Commands and outputs

- `cmake --build build -j8` → exit 0; `[93/98] Linking HIP executable tests/rad_suite_server`.
- `./build/tests/rad_suite_server prefix_kv_layer1` → `4 case(s) ... 171 check(s) ... 0.02 s`,
  exit 0 (`/home/don/.hermes/cache/scratch/test-132-fix2.log`).
- `./build/tests/rad_suite_server` → `535 case(s) ... 592862 check(s) in 19.48 s`, exit 0
  (`/home/don/.hermes/cache/scratch/test-132-full2.log`).
- Harbor gate (build-only, AMD daily untouched):
  `cd /home/don/llms/research/harbor && bun workflow/src/cli.ts gate radiance-1214-hip-p132 --repo
  /home/don/llms/models/research/radiance-r25m/.worktrees/night/132-prefix-kv-layer1 --json`
  → PASS `digest=8bca6aa34aa3ce8a`, configure 532 ms / build 36 ms, evidence
  `.harbor/evidence/2026-12-30T19-30-55-774Z-radiance-1214-hip-8bca6aa34aa3ce8a.json`.
  Earlier pre-fix evidence digest `15e005301a72d8c8`; earlier baseline `c25ff68ca77e9050`.
  AMD `:8010/server_info` HTTP 200 before the gate; Mac `:8000` untouched.
- Harbor review:
  `cd /home/don/llms/research/harbor && bun workflow/src/cli.ts review --repo
  /home/don/llms/models/research/radiance-r25m/.worktrees/night/132-prefix-kv-layer1 --head
  night/132-prefix-kv-layer1 --base main` → **VERDICT: merge** (17 min, 51 063-byte diff,
  1 007 602 ms; scope one slice exact; four tests rerun 4 cases/171 checks pass; edge/security/
  honesty review clean; minor gaps documented: TP1 fixture does not vary `tensor_parallel`,
  `prefix_layout_reject` has no in-repo caller yet); record
  `/home/don/llms/research/harbor/.harbor/reviews/2026-12-30T19-58-20-562Z-night-132-prefix-kv-layer1-1798659692974.json`.
  (First review on `28cc68de` rejected; fixes above: rejected-input layout keys, real
  integration tests, probe bound, docs line refs/task base; re-review merge above.)
- Push: `GIT_ASKPASS=$HOME/.config/codeberg/git-askpass.sh GIT_TERMINAL_PROMPT=0 git push fork
  refs/heads/night/132-prefix-kv-layer1` then `git ls-remote fork
  refs/heads/night/132-prefix-kv-layer1` equals `git rev-parse HEAD` (verified after push; branch
  left unmerged to main).

## Skipped / risks

- Portability depends on the layout object, not container name; nodes compare `kv_groups` and
  `snapshot_store` with `prefix_layout_reject()`, so TP4 vs TP1 with differing snapshot bytes is
  named rejected, never silently shared.
- `/sessions?blocks=1` is keyless-readable on LAN (label exposed by design) and not cached in
  Front; session chain hashes remain per-block only (no raw text).
- Probe still takes the scheduler hold while `probe_hit` hashes the prefix; input is bounded by
  `max_ctx` when the server knows it (0 leaves the input unbounded — residual risk if a server
  is started with no model context limit). `matched_tokens` is attention-block-cover tokens;
  `resume_tokens` is the hybrid snapshot position.
- `core/engine_server.cpp` / `core/server/front.cpp` touched beyond the named bounded list for
  Deps callback / Front cache bypass; `engine_info()` made public for the real engine wiring test;
  `PrefixCache::block_hashes` added to prefix.h as the probe surface.
- Hash chain helper is verified against `PrefixCache::prefix_key` (the public chain hash), not a
  separate chain_all call; both use `chain_all`.
