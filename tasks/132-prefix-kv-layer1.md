# 132 — P1.6 prefix-KV layer 1: layout fingerprint + session-chain inventory + engine-side probe

**Status:** ready · **Size:** L · **Base:** `main` (`ed60c377`, after 132-merge-all) · **Branch:** `night/132-prefix-kv-layer1` · **Date:** 2026-12-30

## Why

Harmonic Compute Labs' P1.6 gateway roadmap is blocked on Radiance layer 1: the gateway now sends a
stable `session_id` label on every request (body field → `x-session-id` → conversation fingerprint),
but the engine still gives it no compatible-layout proof, no chain inventory and no prefix probe.
PR #1's doc (`docs/p1.6-prefix-kv-sharing`, head `30aa536`, written against `f5a03ba`) is merged
into main by `night/132-merge-all`; main is now `ed60c377`. Refresh its revision header and line
refs for `ed60c377`, then land layer 1 on the same main line. Layers 2/3 ride on layer 1.

## What (one slice, cap 2026-12-30 23:59 CST)

1. **Fingerprint on `GET /server_info`** -> `engine.prefix_layout` object. Reuse
   `Engine::prefix_file_identity()` (`core/engine.cpp:4344`) minus the container path, size/change
   time and `RAD_VERSION`; include `tensor_parallel`, the per-group KV plan (`kv_groups`: name,
   kind, dtypes, block size, bytes, layers, blocks), checkpoint interval and grid, and the snapshot
   layout (`snapshot_store.bytes_each` / `checkpoint_slots`). Snapshot layout mismatch is a
   **named reject**, never a silent fallback (TP4 `bytes_each` 26,558,720 vs Mac TP1 6,639,680 =
   4x).
2. **Inventory** — `GET /sessions?blocks=1` (plain `/sessions` unchanged/small) surfaces
   `IdleTiers::SessionChain` for each stored session: chain block hashes as token-exact block
   identity (hash chain over token ids, block index, block size — never raw text), `label`,
   location (on_device / on_host blocks), idle/age/last use. `label` is ungated on this inventory
   call (keyless gateway reads over LAN need it); `/sessions` keeps its privileged gating. A
   dedicated `GET /prefix-cache` is acceptable if `?blocks=1` gets unwieldy — either way the
   gateway contract is a block-inclusive session inventory.
3. **`POST /prefix-cache/probe`** — body `{model, prompt | token_ids}`, engine tokenizer owns
   prompt/image/doc keys (`token_ids` skips tokenizing). Returns at least matched token count and
   matched block count/identity (the prefix a request would resume), `model` echoed, a named
   error for unknown model or missing/both prompt fields. Read-only (`PrefixCache::probe_hit` /
   `probe` style — no LRU/clock/stat mutation).
4. Tests in `tests/server_test.cpp` (fingerprint shape, `?blocks=1` chain, probe hit/miss + both
   input forms, model unknown); `radiance-1214-hip` gate; review VERDICT merge; report
   `docs/reports/132-prefix-kv-layer1.md`, Result, ONE MEMORY line; push branch to `fork`.

## Acceptance

- `GET /server_info` has `engine.prefix_layout` with kv_groups, tensor_parallel, snapshot layout,
  and a named reject when snapshot bytes differ (TP4 vs TP1); no container path/mtime/RAD_VERSION
  appears in it.
- `GET /sessions?blocks=1` includes chain hashes + label; plain `/sessions` byte/size unchanged.
- `POST /prefix-cache/probe` with `prompt` and with `token_ids` returns matched tokens/blocks;
  unknown model -> 400.
- `radiance-1214-hip` gate pass digest quoted; review merge; tests in `tests/server_test.cpp`
  pass.

## Files (bounded)

- `core/engine.cpp`, `core/engine.h` (prefix_layout)
- `core/server/server.cpp`, `core/server/server.h`, `core/server/admin.cpp`,
  `core/server/dashboard.cpp`, `core/server/iface.h`, `core/server/bridges.h`
- `core/mem/kvtier.h`, `core/mem/kvtier.cpp`, `core/mem/prefix.h` (only if probe/inventory needs a
  new surface)
- `tests/server_test.cpp`
- `docs/reports/132-prefix-kv-layer1.md`, `MEMORY.md`

## Harness / rules

- Base main `ed60c377`; branch `night/132-prefix-kv-layer1` worktree
  `.worktrees/night/132-prefix-kv-layer1`; harbor ARMED `radiance-1214-hip`; AMD `:8010` stays 200
  (gate is build only, no card opened). No literal `git push ... main` / `-f`; fork=GitHub; push
  branch name; ls-remote == HEAD. Hard cap 23:59 CST 2026-12-30.
