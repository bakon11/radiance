# Cross-node prefix-KV sharing (proposal)

Status: proposal for review — requested to unblock P1.6 of the HarmonicAILabs gateway roadmap.

## Problem

Radiance's prefix cache is per process, per node. A finished conversation stays on the engine
instance that served it (VRAM blocks held by the prefix cache, plus the `prefix-cache-mib` host
tier; `docs/GUIDE.md` §4.8), and nothing is written to a drive (`docs/KV-STREAMING.md` §1).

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

Live example (Dec 2026, HarmonicAILabs lab): one cluster, two Radiance v2.13.0 nodes on
DeepSeek-V4.1-Flash — `amd-tp4` (AMD box, 4× R9700) and `mac-studio-m5-ultra` (Mac Studio M5
Ultra) — both with the prefix cache and host tier on, load-balanced by `harmonics-gateway`.

## Current state in Radiance

- Prefix cache per engine: `prefix-cache-mib` host tier (attention blocks in host memory; hybrid
  linear-state snapshots in the `checkpoint-slots` store), `prefix-cache-ttl`, LRU eviction,
  `GET /sessions` listing and `DELETE /sessions/<label>` / `DELETE /sessions?id=`
  (`docs/GUIDE.md` §4.8).
- `/stats` reports counters (`prefix_hit_rate`, `kv_tokens_cached`, `prefix_evictions`,
  `checkpoints_written`, `released`, …) but not which prefixes are cached or their content.
- No export/import of a cached conversation's KV blocks, no cross-node lookup, no disk tier.

## Proposal

Let Radiance nodes in one same-model cluster expose and exchange prefix-KV. Three independent
layers, smallest first.

### 1. Cache inventory + layout fingerprint (visibility)

- Extend `GET /sessions` entries (and/or a dedicated `GET /prefix-cache`) with the cached prefix
  identity, not just counters: `tokens`, `block_size`, block hashes, session/label, last use, and
  whether it lives in VRAM or the host tier.
- Define a **token-exact block hash** (e.g. hash chain over token ids, block index, block size —
  not raw text) so a gateway or peer can ask "do you have the cache for this exact prefix?".
  The engine owns tokenization; clients like the gateway only have a character heuristic.
- Expose a **layout fingerprint** in `/v1/models` or `/stats`: model/weights fingerprint,
  architecture, KV dtype, block size, TP degree/group plan (sharded vs replicated groups). Two
  nodes can share blocks only when fingerprints match; an import must reject mismatches by name.

### 2. KV export / import (transfer)

One of:

- **HTTP snapshot**: `GET /sessions/<label>/export` (or by block-hash range) returns a versioned
  payload: metadata (layout fingerprint, token count, block list) + raw KV blocks (all groups,
  including quant scale factors). `POST /sessions/import` loads it into the receiver's prefix
  cache as a stored conversation, validated against the layout fingerprint. Unknown/evicted
  conversations answer 404 as today.
- **Shared disk store**: `prefix-cache-dir: /path` — opt-in content-addressed block store written
  when a conversation finishes or is evicted from VRAM/host tier, read on admission. Nodes that
  mount the same directory share prefixes with no network protocol. (Today nothing is written to
  a drive; this would be the first disk tier.)

### 3. Peer fetch (ergonomics, optional)

- Engine-side `prefix-cache-peers: [{ url, api-key? }]`: on a prefix miss and before re-prefill,
  hash the request's prompt blocks, ask peers for them, verify layout fingerprint, restore.
  Counters: `prefix_peer_hits_total`, restored tokens/bytes in `/stats`.
- With this, a gateway only needs to keep routing affinity and pass the session id; failover
  across nodes becomes cache-preserving even when the warm node is unreachable from the gateway.

## What the gateway wants to do with it (P1.6)

1. Route follow-up turns to the node whose inventory holds the matching prefix (prefix-affinity
   routing), not only by session pin + load.
2. On failover, let the receiving node restore the prefix from the peer or shared store.
3. Report cache-hit savings in usage/receipts once restored tokens are observable.
4. Gate cluster compatibility on the layout fingerprint so clusters only pool nodes that can
   actually share blocks.

## Acceptance test

Same model on two Radiance nodes with matching layout fingerprint, prefix cache on. Node A has a
stored conversation (label `chat-7`, e.g. 32k-token shared system prompt + history). A request
carrying the same session label is routed to node B while A is unreachable (or with peers
configured): B restores the prefix from A/shared store without re-prefilling it; `/stats` shows
the peer/import hit; response is identical. With the feature off (default), behaviour is exactly
as today. Layout mismatch falls back to re-prefill and records a named reject reason.

## Non-goals

Cross-model sharing, a cross-process scheduler, global eviction, compression changes. Radiance
stays the owner of tokenization, cache layout and KV correctness.

## References

- `docs/GUIDE.md` §4.8 — Host tier for finished conversations (`/sessions`, TTL, eviction, counts)
- `docs/KV-STREAMING.md` §1 — idle tiers: host-authoritative KV, blocks copied between identical
  layouts on publish and admission
- `/stats` / `/metrics` prefix-cache counters
