# 135 — P1.6 prefix-KV layer 2: layout-normalized HTTP export/import

**Status:** ready · **Size:** L · **Base:** `main` (`0d3cdc2e`, after 134) · **Branch:** `night/135-prefix-kv-layer2` · **Date:** 2026-12-30

## Why

HarmonicGrid's P1.6 gateway consumer needs layer 2 to move a stored conversation's prefix KV
from one Radiance node to another for failover/balancing. Layer 1 is on main (`9604c3f5`):
`GET /server_info` carries `engine.prefix_layout`, `GET /sessions?blocks=1` has chain hashes and
labels, `POST /prefix-cache/probe` is read-only. The remaining piece is an opt-in HTTP
export/import over the existing host tier and snapshot store. Reuse `prefix_file.cpp`'s versioned,
checksummed records (`SaveSnapshot` / `write_save` / `load`) but drop its machine-bound save
identity (container path/size/mtime/`RAD_VERSION`) and validate against `prefix_layout` instead.

The live pair for 2026-12-30 is deliberately NOT compatible under this slice: AMD TP4
`:8010` (`checkpoint_interval 12288`, `snapshot_store.bytes_each 26,558,720`, `checkpoint_slots 36`)
vs Mac TP1 `:8000` (`6144`, `6,639,680`, `80`), plus `kv_groups[*].blocks` capacity differences
and `tensor_parallel` 4 vs 1. Only the capacity fields are normalized here; the real layout gates
stay named rejects. Acceptance uses same-layout nodes (or the unit-level roundtrip).

## What (one slice)

1. **Layout compare normalization** in `core/server/iface.h` `prefix_layout_reject`: compare
   `kv_groups` entries by every field EXCEPT `blocks` (a per-node pool capacity) and ignore
   `snapshot_store.checkpoint_slots` (a local slot capacity); `snapshot_store.bytes_each`,
   `checkpoint_interval`, all other top-level fields and `kv_groups` name/kind/dtype/ck_dtype/
   block_size/bytes/state_bytes/layers remain strict. `tensor_parallel` stays provenance-only
   in the engine comparator (gateway keeps its own TP reject). Update layer-1 reject tests:
   differing `blocks` and differing `checkpoint_slots` now pass; `bytes_each`/`interval` still
   reject by name.
2. **Opt-in config** `--prefix-cache-share` (boolean, default off; config key `prefix_cache_share`).
   Add to `ServerOptions` / config / `GUIDE.md` config table; when off both endpoints answer
   `501` named (`code: prefix_cache_share_off`). Requires the host prefix tier (`--prefix-cache-mib`
   > 0) and a demotable cache; when the tier is off answer `501` named
   (`code: prefix_cache_host_tier_off`). Same LAN-keyless trust boundary as `/prefix-cache/probe`.
3. **Payload codec** (in `core/mem/prefix_file.*` / `prefix.h`; reuse `SaveSnapshot` records):
   `RPKV` wire payload, version 1, little-endian:
   - bytes `RPKV`; u32 version=1; u64 header_len; header JSON:
     `{"prefix_layout":<engine.prefix_layout object>,"block_size":<i64>,"slot_bytes":<i64>,
       "ck_bytes":<i64>,"label":<string>,"n_tokens":<i64>}`
   - then exactly `prefix_file.cpp`'s record block WITHOUT the identity string:
     u64 `entries`, u64 `snapshots`, u64 `sessions`, then entry records `(hash, age_ns, depth,
     children, tokens[block_size], slot_bytes)`, snapshot records `(prefix, session, pos, age_ns,
     ck_bytes)`, session records `(id, n_tokens, first_age_ns, last_age_ns, label, chain hashes)`,
     then u64 checksum over the encoded payload after the magic. Entry/snapshot data bytes are
     host-tier slots and checkpoint slots (all rank shards, exactly as `prefix_file` writes them).
     Reject corrupt/short/version/endian payloads with `400 body`.
   - Drop path/size/mtime/`RAD_VERSION`; validate `prefix_layout` via
     `prefix_layout_reject` (normalized) plus exact `block_size`/`slot_bytes`/`ck_bytes`; return
     `409` with `error.code = <named reject field>` for a layout mismatch. Do not silently fall back.
4. **HTTP endpoints** (no partial sub-range query in this slice; export is the stored chain
   root..tip, keyed by `BlockHash` records; `label` carried in header + session row):
   - `GET /sessions/<label>/export` -> `200`, `Content-Type: application/vnd.radiance.prefix-kv.v1`,
     body the RPKV payload. If multiple rows carry the label choose the most recently used
     (tie: longest chain). Unknown/evicted label -> `404`. Empty label -> `400`.
     On a hybrid model (`ck_bytes > 0`) include all valid snapshots on the chain; if none exist
     reject `409` named `code: snapshot_missing` (blocks-only is not a resume point). A
     non-hybrid model exports blocks only.
   - `POST /sessions/import` (body is the export payload, no query) -> `200` JSON
     `{"label": "...", "entries": N, "tokens": T, "snapshots": S, "sessions": R,
       "bytes": B, "resume_tokens": P}`; `R` is 0 if no row root survived capacity truncation;
     `resume_tokens` = deepest loaded snapshot's position (0 if none). Import loads into the
     host tier / checkpoint store only (off-device, like `PrefixCache::load`), allocating fresh
     host slots and checkpoint slots, with fresh restored session ids; if capacity is smaller than
     the payload, load what fits (most valuable first, chain trimmed at first missing block) and
     report actual counts. Do not evict live VRAM/checkpoint slots beyond what `load` semantics
     do. `400` for malformed/short/bad-checksum/version; `409` layout reject with named code;
     `501` flag/host-tier off. (Request body cap is the server's existing `max_body_bytes` 512 MiB.)
   - Add `Deps` callbacks (in `server.h` / engine_server.cpp) for export/import behind
     `sched_.hold()`; server routes registered plain keyless like `/prefix-cache/probe` but
     gated by the flag. No mutation of `/sessions` plain output.
5. Tests in `tests/server_test.cpp` (and config tests):
   - `prefix_kv_layer2_normalize`: blocks + checkpoint_slots differences accepted; bytes_each,
     interval, group dtype still named rejects; tensor_parallel provenance-only.
   - `prefix_kv_layer2_roundtrip`: construct real host-tier `PrefixCache`/`IdleTiers` session with
     blocks+label+at least one snapshot, export payload, import into a fresh receiver cache/
     host arena, verify entries/snapshots/session label/n_tokens and a probe/lookup hit/resume
     equals source (unit-level; no GPU card).
   - HTTP handler tests with fake deps: flag off -> 501 named; host tier off -> 501 named;
     GET unknown label -> 404; POST malformed/checksum -> 400; layout mismatch -> 409 named
     `error.code`; successful roundtrip JSON fields exact. Also no label -> 400.
   - `radiance-1214-hip` gate only (build/test host-only; no card opened, daily stays up).
   - Report `docs/reports/135-prefix-kv-layer2.md` with contract, tests, gate digest, skipped/risks,
     one `MEMORY.md` line; update `docs/GUIDE.md`; refresh `docs/PREFIX-KV-SHARING.md` layer-2
     status/contract if needed. Push `night/135-prefix-kv-layer2` to fork, leave unmerged to main.

## Acceptance

- `prefix_layout_reject` ignores only `kv_groups[*].blocks` and `snapshot_store.checkpoint_slots`;
  all other layout mismatches still named rejects (tests prove both sides).
- `GET /sessions/<label>/export` returns a checksummed RPKV v1 payload with header layout +
  entry/snapshot/session records, `404` unknown, `501` when flag/host-tier off, no machine path/
  mtime/`RAD_VERSION` in payload; hybrid with no snapshot is `409 snapshot_missing`.
- `POST /sessions/import` loads the payload into a fresh host-tier cache as a stored session
  (label/chain/snapshots), returns the exact JSON fields above, names layout rejects in
  `error.code` with `409`, and validates checksum.
- `--prefix-cache-mib > 0` required on both nodes when testing; endpoints `501` otherwise;
  live AMD TP4 vs Mac TP1 STILL rejects (`checkpoint_interval` first, then
  `snapshot_store.bytes_each`, and gateway TP reject); capacity-normalized same-layout nodes can
  share.
- New tests pass; harbor gate PASS digest quoted; report/Result + MEMORY line done; pushed fork.

## Files (bounded)

- `core/mem/prefix.h`, `core/mem/prefix_file.cpp`, `core/mem/kvtier.h` (export/import codec hooks;
  reuse SaveSnapshot; no editing of block hashing)
- `core/server/iface.h` (prefix_layout_reject normalization)
- `core/server/server.h`, `core/server/server.cpp`, `core/server/admin.cpp` (new handlers/routes),
  `core/server/bridges.h`, `core/engine.h`, `core/engine.cpp`, `core/engine_server.cpp` (Deps
  callbacks; host-tier export/import under scheduler hold)
- `core/config.cpp`, `docs/GUIDE.md`, `docs/PREFIX-KV-SHARING.md`
- `tests/server_test.cpp`, `tests/config_test.cpp` (if config parser table)
- `docs/reports/135-prefix-kv-layer2.md`, `MEMORY.md`

## Harness / rules

- Base `main` `0d3cdc2e`; branch `night/135-prefix-kv-layer2`; worktree
  `.worktrees/night/135-prefix-kv-layer2`; gate `radiance-1214-hip` via recipe
  `radiance-1214-hip-p135` (build-only, no card opened); AMD `:8010` stays up.
- Do NOT restart/modify the dailies; no GPU probes or installs. No literal `git push ... main`
  or `-f`; push branch name to `fork` and verify `ls-remote` == HEAD. Hard cap 2026-12-31
  06:00 CST.
