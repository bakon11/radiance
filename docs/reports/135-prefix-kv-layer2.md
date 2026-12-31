# Slice 135 — P1.6 prefix-KV layer 2 (opt-in HTTP export/import, layout-normalized)

**Status:** complete — branch `night/135-prefix-kv-layer2` (from `main` `0d3cdc2e`),
code commits `6d5cb7f6` + `8828b579`; report/docs follow-up on top; gate PASS digest
**`06a80d4ee88cf9e8`** (recipe `radiance-1214-hip`, configure 617 ms / build 326 510 ms);
full `rad_suite_server` 539/539 (593 091 checks); review skipped by `--no-review`; pushed to fork,
left unmerged to main.

## Result

Layer 2 gives Radiance nodes in one same-layout pool an opt-in path to move a stored
conversation's prefix KV over HTTP, keyed by `BlockHash` records and validated by `prefix_layout`
with local pool capacities normalized away.

- **Layout normalization:** `prefix_layout_reject` ignores `kv_groups[*].blocks` (per-node pool
  capacity) and `snapshot_store.checkpoint_slots` (local slot capacity); every other field stays
  strict, and group differences are named `kv_groups` (`snapshot_store.bytes_each`,
  `checkpoint_interval`, dtypes, geometry, etc. still named rejects). `tensor_parallel` remains
  provenance-only in the engine comparator; the gateway keeps its own TP reject.
- **Flag:** `--prefix-cache-share` (config `prefix_cache_share`, default off). With the flag off
  both endpoints answer `501` named `prefix_cache_share_off`; with the flag on and
  `--prefix-cache-mib` 0 (no host prefix tier) both answer `501` named
  `prefix_cache_host_tier_off`. Same keyless LAN boundary as `/prefix-cache/probe`.
- **RPKV v1 codec (`prefix_file.cpp`, `prefix.h`):** little-endian payload: magic `RPKV`, version
  1, header length, JSON header `{prefix_layout, block_size, slot_bytes, ck_bytes, label,
  n_tokens}`, the `prefix_file` entry / snapshot / session records without the machine-bound
  save identity (no path/size/mtime/`RAD_VERSION`), then a checksum over every byte after the
  magic. `decode_share` rejects bad magic/version/short/bad-checksum/trailing bytes with
  `RAD_E_FORMAT`; header length is overflow-safe.
- **`GET /sessions/<label>/export`:** `200`, `Content-Type:
  application/vnd.radiance.prefix-kv.v1`, body is the RPKV payload for the most-recently-used
  stored row carrying `label` (tie: longest chain), whole chain root..tip (no `from/to` query in
  this slice). Unknown/evicted label `404`; empty label `400`; hybrid model (`ck_bytes > 0`)
  requires at least one valid snapshot on the chain, else `409` `code: snapshot_missing`.
  Export `bytes` is the actual payload size only on HTTP; server response is the raw binary body.
- **`POST /sessions/import`:** body is the export payload; `200` JSON
  `{label, entries, tokens, snapshots, sessions, bytes, resume_tokens}`. Malformed/short/bad
  checksum/version `400`; layout mismatch `409` with `error.code` set to the first
  `prefix_layout_reject` name; `block_size` / `slot_bytes` / `ck_bytes` geometry mismatches are
  also `409` with those codes. Import allocates fresh host-tier slots and checkpoint slots
  (off-device like `PrefixCache::load`) with fresh restored session ids; a receiver smaller than
  the payload keeps the chain's root prefix, trimming at the first missing block. Export orders
  blocks root-first with deterministic tie-breaking.
- **Wiring:** `Deps::export_prefix_kv` / `Deps::import_prefix_kv` callbacks run under
  `sched_.hold()`, wired in `engine_server.cpp`; server routes are plain keyless (not guarded)
  and gated by the flag/tier. No plain `/sessions` shape change.

Live pair note (AMD TP4 `:8010` vs Mac TP1 `:8000`): after capacity normalization the
AMD↔Mac layout still rejects on `checkpoint_interval` first (`12288` vs `6144`), then
`snapshot_store.bytes_each` (`26,558,720` vs `6,639,680`), plus gateway `tensor_parallel`;
`kv_groups[*].blocks` and `checkpoint_slots` differences now pass. Both current dailies report
`prefix_cache_mib="0"` in metrics, so both need restart with `--prefix-cache-mib > 0` and
`--prefix-cache-share` after a layer-2 build is deployed; on a unified-memory node (the Mac),
`--prefix-cache-mib` alone is inert because the host tier collapses — add
`--prefix-cache-save <scratch>/prefix.save` or `--handoff-pool-mib` to force the host tier.
Until then endpoints answer `501`. A positive cross-node test needs two same-layout nodes
(same TP + interval + snapshot bytes); the live pair is the negative/409 case.

## What changed

- `core/mem/prefix.h`: `ShareHeader`, `ShareStats`, `encode_share` / `decode_share` /
  `export_share` / `import_share` declarations and RPKV contract.
- `core/mem/prefix_file.cpp`: RPKV codec using `SaveSnapshot` record shapes, small wire
  readers/writers (explicit little-endian), checksummed decode, label export selection,
  host/snapshot import with fresh slots/session ids, root-first trimming.
- `core/server/iface.h`: normalized `prefix_layout_reject` (blocks/slots ignored; rest strict).
- `core/server/admin.cpp`, `server.cpp`, `server.h`: handlers/routes and `Deps` results;
  `--prefix-cache-share` flag option in `core/config.cpp`, `rad_core.h`.
- `core/engine_server.cpp`: export/import callbacks under scheduler hold; layout + exact geometry
  validation before import; clear named reject in `code`.
- `tests/server_test.cpp`: layer-2 normalization, real host-tier roundtrip, hybrid snapshot
  missing/roundtrip, smaller-receiver root trim, corrupt/checksum refuses, geometry/session
  mismatch names, HTTP handler gates/404/400/409/200 shape/content-type; `tests/config_test.cpp`:
  flag default off/opt-in.
- `docs/GUIDE.md`: flag row. `docs/PREFIX-KV-SHARING.md`: layer-2 landed contract and status.
- `MEMORY.md`: one appended result line (gate `c8e77f77640f6463` from the initial runner gate
  before the follow-up ordering/hardening fix; final code gate below).

## Commands and outputs

- `cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201` → exit 0.
- `cmake --build build -j8 --target rad_suite_server` → exit 0; `./build/tests/rad_suite_server`
  → `593091 check(s) over 539 case(s) in 19.63 s`, exit 0.
- `./build/tests/rad_suite_core prefix_cache_share` → 4 checks / 1 case; ok.
- `./build/tests/rad_suite_server prefix_kv_layer2` → 145 checks / 4 cases; ok
  (`prefix_kv_layer2_normalize_capacity_fields`, `prefix_kv_layer2_real_host_roundtrip`,
  `prefix_kv_layer2_hybrid_snapshot_missing_and_roundtrip`,
  `prefix_kv_layer2_handlers_flag_tier_errors_and_success`); `prefix_kv_layer1` still 171/4.
- Harbor gate:
  `cd /home/don/llms/research/harbor && bun workflow/src/cli.ts gate radiance-1214-hip-p135 --repo /home/don/llms/models/research/radiance-r25m/.worktrees/night/135-prefix-kv-layer2 --json`
  → PASS `status=passed`, digest **`06a80d4ee88cf9e8`**, recipe `radiance-1214-hip`, 327 137 ms
  total; configure 617 ms, build 326 510 ms. AMD `:8010` stayed up; no GPU probe/install ran.
- Branch push: `fork` `night/135-prefix-kv-layer2` == HEAD verified after report commit; no merge.

## Skipped / limits

- No `from/to` partial block-range query; export is the stored chain root..tip.
- No cross-TP snapshot canonicalization; gateway `tensor_parallel` reject stays.
- No live daily restart/deploy in this slice; no gateway consumer edits.
- Risk: a 200k–400k-token export at ~1.72 KB/token is ~350–700 MB, above the existing 512 MiB
  POST body cap; chunked range/shared-store layer is the follow-up. A 32k test session fits.
- 135 number collides with earlier Mac-lane `135-prefill-dense` task/report; branch slug differs
  (`night/135-prefix-kv-layer2`), gate recipe is p135 HIP, no code collision.
