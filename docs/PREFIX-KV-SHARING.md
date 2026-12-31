# Cross-node prefix-KV sharing (proposal)

Status: proposal for review — requested to unblock P1.6 of the Harmonic Compute Labs gateway roadmap.
Revised 2026-12-30 on main (`ed60c377`, after `night/132-merge-all`): layer 1 (visibility) is the first slice and
is committed as slice 132 (`night/132-prefix-kv-layer1`); layers 2/3 ride on it. Gateway side now
sends a stable `session_id` label on every upstream request (body field preserved → `x-session-id`
header → conversation fingerprint). Slice 135 (`night/135-prefix-kv-layer2`, branch, gate
`06a80d4ee88cf9e8` passed) implements the opt-in layer-2 HTTP export/import contract below;
layer 3 is still proposal.

## Problem

Radiance's prefix cache is per process, per node. A finished conversation stays on the engine
instance that served it (VRAM blocks held by the prefix cache, plus the `prefix-cache-mib` host
tier; `docs/spec.md` §7.3 and the `prefix-cache-*` rows in `docs/GUIDE.md`), and nothing is written
to a drive by default (`docs/KV-STREAMING.md` §1). The existing `prefix-cache-save` option only
files the host tier and checkpoints on a graceful stop and loads them at the next start.

A load-balancing gateway in front of several Radiance nodes serving the **same model** therefore
loses the prefix whenever a follow-up request lands somewhere else:

- failover: the node that holds the conversation is down, paused or removed;
- a restart or eviction on that node;
- normal balancing after idle, when the next turn of a long conversation is picked for another
  node by load/session rules.

The miss is expensive on long-context models: with DeepSeek-V4.1-Flash at 409 600 tokens of
context, re-prefilling a 200k–400k token prompt on the neighbour node that never saw the
conversation is the dominant cost of the turn — even though the exact KV blocks for the prefix
already exist in the first node's VRAM or host tier.

Live example (Dec 2026, Harmonic Compute Labs): one cluster, two Radiance v2.13.0 nodes on
DeepSeek-V4.1-Flash — `amd-tp4` (AMD box, 4× R9700, TP4) and `mac-studio-m5-ultra` (Mac Studio M5
Ultra, TP1) — both with the prefix cache and host tier on, load-balanced by the gateway.

## Current state in Radiance

- Prefix cache per engine: `prefix-cache-mib` host tier (attention blocks in host memory; hybrid
  DeepSeek-41 linear-state snapshots in the `checkpoint-slots` store), `prefix-cache-ttl`, LRU
  eviction, `GET /sessions` listing and `DELETE /sessions/<label>` / `DELETE /sessions?id=`.
- `/stats` reports counters (`prefix_hit_rate`, `kv_tokens_cached`, `prefix_evictions`,
  `checkpoints_written`, `released`, …) but not which prefixes are cached or their content.
- `/sessions` entries already carry `tokens`, `on_device`/`on_host`, `snapshots`, `resume_tokens`,
  but no chain hashes and no label until the engine surfaces them; chain hashes already exist in
  `IdleTiers::SessionChain`.
- Hybrid DeepSeek-41 snapshots are part of the layout, not optional: `docs/spec.md` §7.3 says the
  snapshot decides whether there is a hit at all. On the live pair `snapshot_store.bytes_each` is
  `26,558,720` on `amd-tp4` vs `6,639,680` on the Mac (4×, one shard per rank) — TP4↔TP1 snapshot
  slots differ.
- No export/import of a cached conversation's KV blocks, no cross-node lookup; `prefix-cache-dir`
  and `prefix-cache-disk-mib` are currently *removed* flags (`core/config.cpp:1891`;
  `tests/config_test.cpp` expects `RAD_E_INVAL`); `memory.disk-tier` is `dev_page_spill` for parked
  model pages, not a prefix-cache tier.

## Proposal

Let Radiance nodes in one same-model cluster expose and exchange prefix-KV. Three independent
layers, smallest first; **layer 1 alone is enough for gateway prefix-affinity routing**, layers 2/3
should ride on it.

### 1. Layout fingerprint + cache inventory (visibility)

**Fingerprint first, on `GET /server_info`** (the engine's `prefix_layout` field). It already returns `engine.kv_groups` and
`tensor_parallel`; `/stats` is polled every second and `/v1/models` has the wrong shape. Reuse
`Engine::prefix_file_identity()` (`engine.cpp:4344`) but drop path/mtime/`RAD_VERSION`; keep
arch/quant, KV dtypes, block size, checkpoint interval and per-group plan. On the live pair
`kv_groups` are identical (same 8 groups, kinds, layers, bytes, blocks) despite TP4 vs TP1, so the
fingerprint must prove compatibility rather than infer it from the model name. Include snapshot
layout (`snapshot_store.bytes_each` / checkpoint slots) and either choose canonical replicated
state or report an explicit named reject; never silently fall back. The gateway gates cluster
pooling on this fingerprint.

**Inventory.** Surface `IdleTiers::SessionChain` chain hashes with token-exact block identity
(hash chain over token ids, block index, block size — not raw text) plus label, location
(VRAM/host), last use. Put block enumeration behind `?blocks=1` on `GET /sessions` or a dedicated
`GET /prefix-cache` so `/sessions` stays small (hashing 285k tokens ≈ 18k blocks ≈ 600 KB of hex).
The gateway already sends `session_id` as the conversation label on every upstream request (body
`session_id` preserved, else `x-session-id`, else its conversation fingerprint), so `/sessions`
rows can show `label` once the engine surfaces it (the running binaries don't yet answer with a
`label` field on `/sessions`).

**Engine-side probe.** The gateway cannot hash for itself—the engine owns the tokenizer and
image/document content keys. For prefix-affinity it needs an engine-side probe, e.g.
`POST /prefix-cache/probe` on `{model, prompt | token_ids}` returning matched tokens/blocks. A
text-only shortcut via `/tokenize` + a published hash recipe is possible but images/docs break it.

### 2. KV export / import (transfer)

One of (deferred until layer 1 is consumed; an export of 200k–400k tokens is ~350–700 MB at the
measured ~1.72 KB/token, so a content-addressed store or peer fetch is the better second step;
reuse `prefix_file.cpp`'s versioned, checksummed format):

- **HTTP snapshot**: `GET /sessions/<label>/export` (or by block-hash range) returns a versioned,
  checksummed payload: metadata (layout fingerprint, snapshot layout, token count, block list) +
  raw blocks/snapshots for all groups. `POST /sessions/import` loads it into the receiver's prefix
  cache as a stored conversation, validated against the layout fingerprint; exporting blocks only is
  not enough on hybrid models because there is then no resume point. Unknown/evicted conversations
  answer 404 as today.
- **Slice 135 contract (branch `night/135-prefix-kv-layer2`, opt-in `--prefix-cache-share`)**:
  needs `--prefix-cache-mib > 0` and a demotable host tier (unified-memory nodes need a forcing
  option such as `--prefix-cache-save <scratch>` or `--handoff-pool-mib`); flag
  off or host tier off answers 501 named `prefix_cache_share_off` /
  `prefix_cache_host_tier_off`; keyless LAN boundary like `/prefix-cache/probe`.
  `GET /sessions/<label>/export` → `200 application/vnd.radiance.prefix-kv.v2` body `RPKV` v2
  little-endian: signature, version `2`, `layout_id` (the layout id string), JSON header
  `{prefix_layout, block_size, slot_bytes, ck_bytes, label, n_tokens}`, the `prefix_file`
  entry/snapshot/session records without machine identity, then checksum. v1 without a layout id
  stays readable. Unknown label 404; hybrid with no snapshot 409 `snapshot_missing` (blocks only;
  no arbitrary `from/to` sub-range in this slice). `POST /sessions/import` body is the export
  payload → `200` JSON `{label, entries, tokens, snapshots, sessions, bytes, resume_tokens}`;
  malformed/checksum 400; layout mismatch 409 with `error.code` = named reject; import fills host
  tier + snapshot store (off-device) and trims at the first missing block on a smaller receiver.
  Layout compare normalizes capacities: `kv_groups[*].blocks`, `snapshot_store.checkpoint_slots`
  and `checkpoint_interval` may differ; strict fields are `kv_groups[*].name/kind/dtype/ck_dtype/
  bytes/state_bytes/layers`, `snapshot_store.bytes_each` and `snapshot_store.layout`; `tensor_parallel`
  is provenance-only in the engine comparator (the gateway's own TP reject is dropped once this
  layout is deployed).
- **Slice 136 contract (branch `night/136-prefix-kv-layer3`, `snapshot_store.layout =
  "canonical_replicated_v1"`)**: the snapshot slot holds each replicated stateful/window section
  once and each sharded stateful section in global head order (`head_off`/`n_head` across ranks),
  not once per rank, so `snapshot_store.bytes_each` is canonical and TP-independent (live
  DeepSeek-41 geometry = 6,639,680 at TP1 and TP4). A canonical layout header (schema, per-region
  group/layer/dtype/bytes) lets each rank's save/restore walk its own slice; `checkpoint_interval`
  is local policy. RPKV v2 carries the layout id in its header; the receiver allocates canonical
  slots the same size at any TP and fills host tier + snapshot store from the canonical payload.
- **Shared disk store**: `--prefix-cache-dir DIR` (config `prefix_cache_dir`, default off) with
  `--prefix-cache-disk-mib N` cap; content-addressed checksummed RPKV v2 files keyed by canonical
  layout id + chain hash under `DIR/w/<layout_digest>/<chain_hash>.rpkv`, atomic temp+rename,
  written on session finish/evict (one-second tick / `disk_sync`) and read on admission before
  peer/re-prefill. Layout mismatch returns a named reject (`snapshot_store.layout`); `/stats`
  reports `prefix_disk_hits_total`, `prefix_disk_writes_total`, `prefix_disk_bytes_total`,
  `prefix_disk_tokens_total`. No endpoint change. Reusing the removed flag name is fine; its
  migration message and config test moved with it.

### 3. Peer fetch (ergonomics, optional)

- Engine-side `prefix-cache-peers: [{ url, api-key? }]` (engine-only; gateway never calls the peer
  route): on a prefix miss and before re-prefill, hash the prompt block chain, call peers in
  configured order at `POST /prefix-cache/fetch` with body `{prefix_layout, block_hashes}`
  (block hashes as 32-hex strings), longest matching chain as an RPKV v2 payload (`200`),
  `404` no match, `409` named layout reject. The engine checks layout + snapshot compatibility
  and imports the chain into host tier/snapshot store. `/stats` counters `prefix_peer_hits_total`,
  `prefix_peer_bytes_total`, `prefix_peer_tokens_total`.
- With this, a gateway only needs to keep routing affinity and pass the session id; failover
  across nodes becomes cache-preserving even when the warm node is unreachable from the gateway.
- Slice 136 acceptance: canonical layout at world 1 vs world 4 (synthetic plans) gives equal
  `bytes_each`, replicated sections stored once; cross-TP export/import roundtrip preserves
  entries/snapshots/label/resume; `prefix_layout_reject` accepts differing interval/slots/blocks/TP
  and still rejects differing canonical bytes/layout; disk write→admission read in a fresh cache;
  `POST /prefix-cache/fetch` hit/404/409; default off equals layer 2 behaviour.

### 3. Peer fetch (ergonomics, optional)

- Engine-side `prefix-cache-peers: [{ url, api-key? }]`: on a prefix miss and before re-prefill,
  hash the request's prompt blocks, ask peers for them, verify layout fingerprint + snapshot
  compatibility, restore. Counters: `prefix_peer_hits_total`, restored tokens/bytes in `/stats`.
- With this, a gateway only needs to keep routing affinity and pass the session id; failover
  across nodes becomes cache-preserving even when the warm node is unreachable from the gateway.

## What the gateway does with it (P1.6)

1. Route follow-up turns to the node whose inventory holds the matching prefix (prefix-affinity
   routing), not only by session pin + load; probe via `/prefix-cache/probe` where needed.
2. On failover, let the receiving node restore the prefix from the peer or shared store.
3. Report cache-hit savings in usage/receipts once restored tokens are observable.
4. Gate cluster compatibility on the layout fingerprint (including snapshot layout) so clusters
   only pool nodes that can actually share blocks.

## Acceptance test

Same model on two Radiance nodes with matching layout fingerprint (including snapshot layout),
prefix cache on. Node A has a stored conversation (label `chat-7`, e.g. 32k-token shared system
prompt + history). A request carrying the same `session_id` is routed to node B while A is
unreachable (or with peers configured): B restores the prefix from A/shared store without
re-prefilling it; `/stats` shows the peer/import hit; response is identical. With the feature off
(default), behaviour is exactly as today. Layout mismatch (for example a differing canonical `bytes_each` or
`snapshot_store.layout`) falls back to re-prefill and records a named reject reason; with the
canonical replicated layout TP4 and TP1 match once `layout = "canonical_replicated_v1"`.

## Non-goals

Cross-model sharing, a cross-process scheduler, global eviction, compression changes. Radiance
stays the owner of tokenization, cache layout and KV correctness.

## References

- `docs/spec.md` §7.3 — hybrid snapshot store decides prefix hits (`snapshot_store.bytes_each`)
- `docs/GUIDE.md` config table `prefix-cache-mib`, `prefix-cache-ttl`, `prefix-cache-save`
- `docs/KV-STREAMING.md` §1 — idle tiers: host-authoritative KV, blocks copied between identical
  layouts on publish and admission
- source: `core/server/oai.cpp:937-939` (`session_id` label), `core/server/dashboard.cpp:333-424`
  (`/sessions` rows/fields), `core/engine.cpp:4344` (`prefix_file_identity`),
  `core/config.cpp:1891` (removed prefix-cache-dir flags)
- `/stats` / `/metrics` prefix-cache counters
