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
  `GET /sessions/<label>/export` → `200 application/vnd.radiance.prefix-kv.v1` body `RPKV` v1
  little-endian: JSON header `{prefix_layout, block_size, slot_bytes, ck_bytes, label, n_tokens}`,
  then the `prefix_file` entry/snapshot/session records without machine identity, then checksum.
  Unknown label 404; hybrid with no snapshot 409 `snapshot_missing` (blocks only; no arbitrary
  `from/to` sub-range in this slice). `POST /sessions/import` body is the export payload → `200`
  JSON `{label, entries, tokens, snapshots, sessions, bytes, resume_tokens}`; malformed/checksum
  400; layout mismatch 409 with `error.code` = named reject; import fills host tier + snapshot
  store (off-device) and trims at the first missing block on a smaller receiver. Layout compare
  normalizes capacities: `kv_groups[*].blocks` and `snapshot_store.checkpoint_slots` may differ;
  `snapshot_store.bytes_each`, `checkpoint_interval`, all other group fields stay strict;
  `tensor_parallel` is provenance-only in the engine comparator (gateway keeps its TP reject).
- **Shared disk store**: `prefix-cache-dir: /path` — opt-in content-addressed store written when a
  conversation finishes or is evicted from VRAM/host tier, read on admission. Nodes that mount the
  same directory share prefixes with no network protocol. (Reusing the removed flag name is fine,
  but its migration message and config test must move.)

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
(default), behaviour is exactly as today. Layout mismatch (including a snapshot-layout mismatch
such as TP4 vs TP1) falls back to re-prefill and records a named reject reason.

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
