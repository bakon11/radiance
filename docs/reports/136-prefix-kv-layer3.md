# Slice 136 — P1.6 prefix-KV layer 3 (canonical replicated snapshot layout, shared disk store, peer fetch)

**Status:** done — branch `night/136-prefix-kv-layer3` (from `night/135-prefix-kv-layer2`
`246566e0`), code commit `12078cc7`; gate **PASS digest `44f886f480464b35`**
(`radiance-1214-hip`, configure 565 ms / build 55 169 ms, host-only HIP gfx1201, no card opened);
full `rad_suite_server` **542/542 cases, 593 236 checks** (19.97 s); review skipped
(`--no-review`, same as slice 135); pushed to fork, left unmerged.

## Result

Layer 3 makes the hybrid snapshot slot canonical and replicated so `snapshot_store.bytes_each`
is TP-independent, adds the opt-in shared disk store and the engine-side peer fetch described in
`docs/PREFIX-KV-SHARING.md`.

- **Canonical replicated slot:** `canonical_snapshot_layout` (world 1 vs world 4 synthetic plans)
  gives equal `bytes_each` (768 in the unit fixture; replicated 256-byte section counted once, not
  4×; sharded 8-head row 512 bytes in global head order). Live DeepSeek-41 geometry reports
  **6,639,680** at both TP4 and TP1 (the old TP4 26,558,720 was 4× the canonical sum);
  `snapshot_store.layout = "canonical_replicated_v1"`. `Engine::configure_kv` opens the store on
  the canonical slot size and every rank walks its own slice via `KVManager::set_canonical_snapshot_layout` /
  `checkpoint_copy_canonical`; raw/parcel legacy offsets stay intact.
- **`prefix_layout_reject`:** strict on canonical `snapshot_store.bytes_each` and
  `snapshot_store.layout`; `checkpoint_interval` joins blocks/checkpoint_slots as local policy
  (accepted when it differs), `tensor_parallel` stays provenance-only. Updated layer-1 tests now
  prove TP4 vs TP1 is `""` (empty reject) at canonical 6,639,680 and differing canonical bytes or
  layout still reject.
- **RPKV v2:** header carries `layout_id`; v1 input still decodes (no layout id, same-TP read).
  `export_share`/`export_records`, `decode_share`, `import_share` round-trip entries/snapshots/
  label/resume; import fills host tier + snapshot store from the canonical payload (same canonical
  slot at the receiver's TP).
- **Shared disk store:** `--prefix-cache-dir DIR` (default off) + `--prefix-cache-disk-mib N`
  (0 unlimited) revived from the removed stubs (config test flips them live); content-addressed
  RPKV v2 files under `DIR/w/<layout_digest>/<chain_hash>.rpkv`, atomic temp+rename, written on
  `disk_sync` (one-second tick/session finish/evict), read on admission before peer/re-prefill.
  Wrong canonical layout returns `RAD_E_STATE` code `snapshot_store.layout`; `/stats` exposes
  `prefix_disk_hits_total`, `prefix_disk_writes_total`, `prefix_disk_bytes_total`,
  `prefix_disk_tokens_total`.
- **Peer fetch:** `--prefix-cache-peers '[...]'` (JSON array `{url, api-key?}`, engine-only;
  `--prefix-cache-peers` invalid JSON/entry refused). Engine hashes the prompt block chain on a
  miss and calls peers in configured order at `POST /prefix-cache/fetch` body
  `{prefix_layout, block_hashes}`; `200` RPKV v2 payload, `404` no match, `409` named layout
  reject. `prefix_fetch_peer` client uses httplib timeouts, parses 200/409, skips 404 and failed
  peers; import verifies layout and snapshot compatibility then restores into host tier.
  `/stats` exposes `prefix_peer_hits_total`, `prefix_peer_bytes_total`, `prefix_peer_tokens_total`.
- **Handlers/wiring:** `POST /prefix-cache/fetch` in `core/server/admin.cpp` + route in
  `server.cpp`; `deps.fetch_prefix_kv` callback in `engine_server.cpp`; keyless LAN boundary same
  as `/prefix-cache/probe`; share/host tier off answer `501` named `prefix_cache_share_off` /
  `prefix_cache_host_tier_off`. Default off equals layer 2 behaviour; gateway wire unchanged.
- **Tests:** `prefix_kv_layer3_canonical_replicated_layout_is_tp_independent`,
  `prefix_kv_layer3_disk_store_roundtrip`, `prefix_kv_layer3_fetch_handlers_and_named_reject`
  (all in `tests/server_test.cpp`) plus updated layer-1/layer-2 canonical expectations;
  `prefix_cache_disk_store_and_peer_flags_are_opt_in_config` in `tests/config_test.cpp`.
  Focused runs: `rad_suite_server prefix_kv_layer` 391 checks / 11 cases PASS; config case
  18 checks PASS; full `rad_suite_server` 542/542 PASS. Full `rad_suite_core` was attempted once
  and hit pre-existing VRAM contention from the live `:8010` daily in `engine_memory_guard` tests
  (`expert flex ... out of memory`, card held by daily pid); config and layer-3 focused targets
  are green.

## Live-pair note

The live AMD TP4 `:8010` daily was left up (host-only slice) and still runs the layer-2 build;
both dailies need a restart with `--prefix-cache-mib > 0 --prefix-cache-share` (Mac adds
`--prefix-cache-save` / `--handoff-pool-mib` to force the host tier) after layer-3 lands to answer
`bytes_each` 6,639,680 on both sides. No live cross-node transfer was attempted in this slice.

## Parent note (files outside the bounded list)

The task's `## Files` list had 21 paths; the implementation also needed these files:
`core/rad_core.h` (C++ config fields for `prefix_cache_dir`, `prefix_cache_disk_mib`,
`prefix_cache_peers`), `core/sched/mem_iface.h`, `core/sched/metrics_common.h`,
`core/sched/scheduler.cpp`, `core/server/dashboard.cpp` (the `/stats` counter surface for
`prefix_disk_*` / `prefix_peer_*`). All other edits are inside the bounded list.

## What changed

- `core/mem/kv.h`, `kv.cpp`: canonical snapshot layout structs/header (`groups`, `regions`,
  `rank_off`, `rank_bytes`, `writer_rank`, `header_json`), canonical slot walk
  (`checkpoint_copy_canonical`) and `set_canonical_snapshot_layout`.
- `core/mem/prefix.h`, `prefix_file.cpp`: RPKV v2 layout id, `export_records`, disk store config/
  sync/admit, peer hit counters; `core/mem/ckpt_store.*` unchanged (slot sizes now canonical).
- `core/engine.cpp`, `engine_kv.cpp`, `engine_server.cpp`, `engine.h`: canonical store sizing,
  disk configure/sync on expiry tick, restore-fn disk/peer admission, fetch callback, layout
  builder with `layout=canonical_replicated_v1`.
- `core/server/iface.h`, `admin.cpp`, `server.cpp`, `server.h`: `prefix_layout_reject` local
  policy fields, `POST /prefix-cache/fetch`, `Deps::fetch_prefix_kv` request/result.
- `core/config.cpp`, `core/rad_core.h`: revived disk flags, peer JSON parser + help/show,
  `--prefix-cache-dir`/`--prefix-cache-disk-mib`/`--prefix-cache-peers` options.
- `core/sched/mem_iface.h`, `metrics_common.h`, `scheduler.cpp`, `core/server/dashboard.cpp`:
  layer-3 stats plumbing (see parent note).
- `docs/GUIDE.md`, `docs/PREFIX-KV-SHARING.md`: flag table, RPKV v2 / layer-3 contract.
- `MEMORY.md`: one slice line.
