/* prefix_file.cpp -- the prefix cache across a restart (--prefix-cache-save); see prefix.h.
 *
 * Layout, native byte order (the identity names the build, so a file never crosses machines it
 * could be misread on):
 *
 *   u32 identity length, identity bytes (the caller's, plus the slot and block sizes),
 *   u64 entries, u64 snapshots, u64 sessions,
 *   entries:   hash, u64 age ns, i64 depth, u8 children, i32 tokens[block], slot bytes
 *   snapshots: hash, u64 session, i64 pos, u64 age ns, slot bytes
 *   sessions:  u64 id, i64 tokens, u64 first-seen age, u64 last-used age, u32 label length,
 *              label, u64 chain length, hashes
 *   u64 checksum of everything after the identity.
 *
 * Entries are written most valuable first (recent, then shallow), so a smaller host tier at load
 * keeps what it would have kept anyway and skips the rest. */
#include "mem/kvtier.h"
#include "mem/prefix.h"

#include "rad_internal.h"
#include "util/json.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string_view>
#include <unordered_set>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {

namespace {

/* Restored sessions get ids no request of this process takes: request ids count up from one, so
 * the top bit keeps them apart and leaves each saved id distinct. */
constexpr uint64_t kRestoredId = 1ull << 63;

/* Not FNV-1a (the core's fnv() copies hash a byte at a time, ~8x slower on tens of GiB): FNV's
 * constants over 64-bit words with a shift to mix the high bits down. It guards against a short or
 * damaged file, not an adversary. Writer and reader call it with the same record boundaries. */
uint64_t sum64(uint64_t h, const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (; n >= 8; n -= 8, b += 8) {
        uint64_t w;
        std::memcpy(&w, b, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    for (; n; --n, ++b) h = (h ^ *b) * 0x100000001b3ull;
    return h;
}

struct Out {
    FILE* f = nullptr;
    uint64_t sum = 0xcbf29ce484222325ull;
    bool ok = true;
    void raw(const void* p, size_t n) {
        if (ok && n && std::fwrite(p, 1, n, f) != n) ok = false;
    }
    void put(const void* p, size_t n) { sum = sum64(sum, p, n); raw(p, n); }
    template <class T> void val(const T& v) { put(&v, sizeof v); }
};

struct In {
    FILE* f = nullptr;
    uint64_t sum = 0xcbf29ce484222325ull;
    uint64_t rem = 0;
    bool ok = true;
    bool raw(void* p, size_t n) {
        if (!ok) return false;
        if (n > rem) { ok = false; return false; }
        if (n && std::fread(p, 1, n, f) != n) { ok = false; return false; }
        rem -= n;
        return true;
    }
    bool get(void* p, size_t n) {
        if (!raw(p, n)) return false;
        sum = sum64(sum, p, n);
        return true;
    }
    template <class T> bool val(T* v) { return get(v, sizeof *v); }
};

uint64_t age_of(uint64_t now, uint64_t t) { return now > t ? now - t : 0; }
/* After a host reboot the monotonic clock can be younger than an entry: such entries all land on
 * the clock's start, still ordered by depth on the host list. */
uint64_t stamp_of(uint64_t now, uint64_t age) { return now - std::min(age, now - 1); }

int64_t slot_bytes_of(const HostArena* a) { return a && a->enabled() ? a->slot_bytes() : 0; }

/* snapshot_store.layout from a prefix_layout JSON; empty if absent/unreadable. */
std::string layout_id_of(const std::string& layout_json) {
    try {
        const Json l = Json::parse(layout_json);
        if (!l.is_object()) return {};
        const auto ss = l.find("snapshot_store");
        if (ss == l.end() || !ss->is_object()) return {};
        const auto li = ss->find("layout");
        if (li == ss->end() || !li->is_string()) return {};
        return li->get<std::string>();
    } catch (const std::exception&) {
        return {};
    }
}

/* The caller's identity plus what this file's records are cut to. */
std::string file_id(const std::string& identity, int64_t slot, int64_t ck, int64_t block) {
    return identity + fmt("; slot %lld, snapshot %lld, block %lld", (long long)slot, (long long)ck,
                          (long long)block);
}

uint64_t remap_saved_sid(std::unordered_map<uint64_t, uint64_t>* sid_map, uint64_t* next_sid,
                         uint64_t id) {
    auto [it, inserted] = sid_map->emplace(id, kRestoredId | *next_sid);
    if (inserted) ++(*next_sid);
    return it->second;
}

/* Little-endian wire helpers for the RPKV v1 payload. Unlike the save file (native byte order,
 * bound to one build's identity), a wire payload crosses machines, so every field is written in
 * an explicit byte order. */
inline void put_u8(std::string* s, uint8_t v) { s->push_back((char)v); }
inline void put_u32(std::string* s, uint32_t v) {
    for (int i = 0; i < 4; ++i) s->push_back((char)((v >> (8 * i)) & 0xffu));
}
inline void put_u64(std::string* s, uint64_t v) {
    for (int i = 0; i < 8; ++i) s->push_back((char)((v >> (8 * i)) & 0xffu));
}
inline void put_i32(std::string* s, int32_t v) { put_u32(s, (uint32_t)v); }
inline void put_i64(std::string* s, int64_t v) { put_u64(s, (uint64_t)v); }
inline void put_hash(std::string* s, const BlockHash& h) { put_u64(s, h.hi); put_u64(s, h.lo); }

inline uint32_t le32_at(const char* p) {
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= (uint32_t)(unsigned char)p[i] << (8 * i);
    return v;
}
inline uint64_t le64_at(const char* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t)(unsigned char)p[i] << (8 * i);
    return v;
}

struct WireR {
    const std::string& s;
    size_t pos, lim;
    bool ok = true;
    bool span(size_t n, const void** ptr) {
        if (!ok || pos > lim || n > lim - pos) { ok = false; return false; }
        if (ptr) *ptr = s.data() + pos;
        pos += n;
        return true;
    }
    bool str(size_t n, std::string* out) {
        if (!ok || pos > lim || n > lim - pos) { ok = false; return false; }
        out->assign(s.data() + pos, n);
        pos += n;
        return true;
    }
    bool u8(uint8_t* v) {
        if (!ok || pos >= lim) { ok = false; return false; }
        *v = (uint8_t)(unsigned char)s[pos++];
        return true;
    }
    bool u32(uint32_t* v) {
        if (!ok || pos > lim || lim - pos < 4) { ok = false; return false; }
        *v = le32_at(s.data() + pos);
        pos += 4;
        return true;
    }
    bool u64(uint64_t* v) {
        if (!ok || pos > lim || lim - pos < 8) { ok = false; return false; }
        *v = le64_at(s.data() + pos);
        pos += 8;
        return true;
    }
    bool i32(int32_t* v) {
        uint32_t u = 0;
        if (!u32(&u)) return false;
        *v = (int32_t)u;
        return true;
    }
    bool i64(int64_t* v) {
        uint64_t u = 0;
        if (!u64(&u)) return false;
        *v = (int64_t)u;
        return true;
    }
};

}  /* namespace */

void PrefixCache::collect_save_entries_locked(uint64_t now, SaveSnapshot* out,
                                              std::unordered_set<BlockHash, BlockHashHash>* want,
                                              std::unordered_map<uint64_t, uint64_t>* sid_map,
                                              uint64_t* next_sid) const {
    IdleTiers& T = *tiers_;
    /* Rows, minus the adapter ones: an adapter's load uid is in every block's key, and the next
     * process loads it under a new one. Their blocks and snapshots stay out with them. */
    struct RowRef { uint64_t id; const IdleTiers::Session* s; };
    std::vector<RowRef> rows;
    for (const auto& [id, s] : T.sessions_) {
        if (s.last_lora_slot >= 0 || s.chain.empty()) continue;
        rows.push_back({ id, &s });
        want->insert(s.chain.begin(), s.chain.end());
    }

    struct EntRef { const BlockHash* key; const Entry* e; const IdleTiers::Rec* r; };
    std::vector<EntRef> ents;
    for (const BlockHash& h : *want) {
        auto e = map_.find(h);
        auto r = T.recs_.find(h);
        if (e == map_.end() || r == T.recs_.end()) continue;
        const IdleTiers::Rec& rec = r->second;
        if (rec.host_slot < 0 || rec.pending || rec.doomed) continue;
        ents.push_back({ &e->first, &e->second, &rec });
    }
    std::sort(ents.begin(), ents.end(), [](const EntRef& a, const EntRef& b) {
        return a.e->used_ns != b.e->used_ns ? a.e->used_ns > b.e->used_ns : a.r->depth < b.r->depth;
    });

    out->slot_bytes = T.arena_.slot_bytes();
    out->ents.reserve(ents.size());
    for (const EntRef& x : ents) {
        const void* ptr = T.arena_.at(x.r->host_slot);
        if (!ptr) continue;
        SaveSnapshot::Ent e;
        e.key = *x.key;
        e.age_ns = age_of(now, x.e->used_ns);
        e.depth = x.r->depth;
        e.n_children = x.e->n_children;
        e.tokens = x.e->tokens;
        e.host_slot = x.r->host_slot;
        e.data = ptr;
        out->ents.push_back(std::move(e));
    }
    out->rows.reserve(rows.size());
    for (const RowRef& r : rows) {
        const IdleTiers::Session& s = *r.s;
        SaveSnapshot::Row row;
        row.id = remap_saved_sid(sid_map, next_sid, r.id);
        row.n_tokens = s.n_tokens;
        row.first_age_ns = age_of(now, s.first_seen_ns);
        row.last_age_ns = age_of(now, s.last_used_ns);
        row.label = s.label;
        row.chain = s.chain;
        out->rows.push_back(std::move(row));
    }
}

void PrefixCache::collect_save_ckpts(uint64_t now, const HostArena* ck_store,
                                     const std::unordered_set<BlockHash, BlockHashHash>& want,
                                     bool skip_reserved,
                                     const std::unordered_set<int32_t>* skip_ck_slots,
                                     std::unordered_map<uint64_t, uint64_t>* sid_map,
                                     uint64_t* next_sid,
                                     std::vector<SaveSnapshot::Ck>* out) const {
    for (const auto& [h, c] : ck_by_prefix_) {
        if (!c.valid || c.slot < 0 || !want.count(h)) continue;
        if (skip_reserved && reserved(h)) continue;
        if (skip_ck_slots && skip_ck_slots->count(c.slot)) continue;
        const void* ptr = ck_store->at(c.slot);
        if (!ptr) continue;
        SaveSnapshot::Ck ck;
        ck.prefix = c.prefix;
        ck.session = remap_saved_sid(sid_map, next_sid, c.session);
        ck.pos = c.pos;
        ck.age_ns = age_of(now, c.used_ns);
        ck.ck_slot = c.slot;
        ck.data = ptr;
        out->push_back(std::move(ck));
    }
}

int PrefixCache::prepare_save(const std::string& identity, HostArena* ck_store, SaveSnapshot* out,
                              const std::unordered_set<int32_t>* skip_ck_slots) const {
    if (!out) return RAD_E_INVAL;
    *out = SaveSnapshot{};
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;
    IdleTiers& T = *tiers_;
    const uint64_t now = rad_mono_ns();
    std::unordered_set<BlockHash, BlockHashHash> want;
    std::unordered_map<uint64_t, uint64_t> sid_map;
    uint64_t next_sid = 1;
    {
        std::lock_guard lk(T.mu_);
        /* Build metadata copies before pinning so a vector allocation failure cannot leak pins. */
        collect_save_entries_locked(now, out, &want, &sid_map, &next_sid);
        /* Pin host slots after all allocations under T.mu_ have succeeded. */
        size_t kept = 0;
        for (size_t i = 0; i < out->ents.size(); ++i) {
            if (!T.arena_.pin(out->ents[i].host_slot)) continue;
            if (kept != i) out->ents[kept] = std::move(out->ents[i]);
            ++kept;
        }
        out->ents.resize(kept);
    }

    /* Checkpoint arena is governed by the caller's scheduler lock (not T.mu_), matching
     * finish_save(). Build metadata first, then pin. */
    const int64_t ck_bytes = slot_bytes_of(ck_store);
    out->id = file_id(identity, out->slot_bytes, ck_bytes, block_size_);
    out->block_size = block_size_;
    out->ck_bytes = ck_bytes;
    if (ck_bytes > 0 && ck_store) {
        std::vector<SaveSnapshot::Ck> cks;
        collect_save_ckpts(now, ck_store, want, /*skip_reserved=*/true, skip_ck_slots,
                           &sid_map, &next_sid, &cks);
        size_t kept = 0;
        for (size_t i = 0; i < cks.size(); ++i) {
            if (!ck_store->pin(cks[i].ck_slot)) continue;
            if (kept != i) cks[kept] = std::move(cks[i]);
            ++kept;
        }
        cks.resize(kept);
        out->cks = std::move(cks);
    }
    return RAD_OK;
}

void PrefixCache::finish_save(SaveSnapshot* snap, HostArena* ck_store) const {
    if (!snap) return;
    if (tiers_) {
        IdleTiers& T = *tiers_;
        std::lock_guard lk(T.mu_);
        bool unpinned_any = false;
        for (const SaveSnapshot::Ent& e : snap->ents)
            if (e.host_slot >= 0) {
                (void)T.arena_.unpin(e.host_slot);
                unpinned_any = true;
            }
        /* Unpinning restores host_lru_ eviction eligibility even when no slot had a deferred free,
         * so always clear wb_stuck_ to let deferred writebacks resume. */
        if (unpinned_any) T.wb_stuck_ = false;
    }
    if (ck_store) {
        for (const SaveSnapshot::Ck& c : snap->cks)
            if (c.ck_slot >= 0) (void)ck_store->unpin(c.ck_slot);
    }
    *snap = SaveSnapshot{};
}

int PrefixCache::write_save(const std::string& path, const SaveSnapshot& snap, FileStats* out) {
    if (!out) return RAD_E_INVAL;
    *out = FileStats{};
    if (snap.block_size <= 0 || snap.slot_bytes <= 0 || snap.ck_bytes < 0) return RAD_E_IO;
    for (const SaveSnapshot::Ent& x : snap.ents)
        if (!x.data || x.tokens.size() != (size_t)snap.block_size) return RAD_E_IO;
    for (const SaveSnapshot::Ck& c : snap.cks)
        if (!c.data || snap.ck_bytes <= 0) return RAD_E_IO;
    const std::string tmp = path + ".tmp";
    Out o;
    /* Owner-only and new: the file holds every saved conversation's token ids. A .tmp left by a
     * crash is removed first; one that cannot be (another user's) fails the exclusive create. */
    std::remove(tmp.c_str());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    o.f = fd >= 0 ? ::fdopen(fd, "wb") : nullptr;
    if (!o.f && fd >= 0) ::close(fd);
    if (!o.f) {
        RAD_WARN("prefix cache: cannot write %s: %s", tmp.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    std::setvbuf(o.f, nullptr, _IOFBF, 1 << 20);   /* records are a few small fields and a slot */
    const uint32_t id_len = (uint32_t)snap.id.size();
    o.raw(&id_len, sizeof id_len);
    o.raw(snap.id.data(), snap.id.size());
    o.val((uint64_t)snap.ents.size());
    o.val((uint64_t)snap.cks.size());
    o.val((uint64_t)snap.rows.size());
    for (const SaveSnapshot::Ent& x : snap.ents) {
        o.val(x.key);
        o.val(x.age_ns);
        o.val(x.depth);
        o.val(x.n_children);
        o.put(x.tokens.data(), (size_t)snap.block_size * sizeof(int32_t));
        o.put(x.data, (size_t)snap.slot_bytes);
    }
    for (const SaveSnapshot::Ck& c : snap.cks) {
        o.val(c.prefix);
        o.val(c.session);
        o.val(c.pos);
        o.val(c.age_ns);
        o.put(c.data, (size_t)snap.ck_bytes);
    }
    for (const SaveSnapshot::Row& r : snap.rows) {
        o.val(r.id);
        o.val(r.n_tokens);
        o.val(r.first_age_ns);
        o.val(r.last_age_ns);
        o.val((uint32_t)r.label.size());
        o.put(r.label.data(), r.label.size());
        o.val((uint64_t)r.chain.size());
        o.put(r.chain.data(), r.chain.size() * sizeof(BlockHash));
    }
    const uint64_t sum = o.sum;
    o.raw(&sum, sizeof sum);

    /* Written whole or not at all: a crash mid-write leaves only the .tmp, which is never read. */
    bool ok = o.ok && std::fflush(o.f) == 0 && ::fsync(::fileno(o.f)) == 0;
    out->bytes = (int64_t)std::ftell(o.f);
    ok = std::fclose(o.f) == 0 && ok;
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        RAD_WARN("prefix cache: writing %s failed: %s", path.c_str(), std::strerror(errno));
        std::remove(tmp.c_str());
        return RAD_E_IO;
    }
    out->entries = (int64_t)snap.ents.size();
    out->snapshots = (int64_t)snap.cks.size();
    out->sessions = (int64_t)snap.rows.size();
    return RAD_OK;
}

int PrefixCache::save(const std::string& path, const std::string& identity,
                      const HostArena* ck_store, FileStats* out) const {
    if (!out) return RAD_E_INVAL;
    *out = FileStats{};
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;
    IdleTiers& T = *tiers_;
    std::lock_guard lk(T.mu_);
    const uint64_t now = rad_mono_ns();

    std::unordered_set<BlockHash, BlockHashHash> want;
    std::unordered_map<uint64_t, uint64_t> sid_map;
    uint64_t next_sid = 1;
    SaveSnapshot snap;
    collect_save_entries_locked(now, &snap, &want, &sid_map, &next_sid);
    const int64_t ck_bytes = slot_bytes_of(ck_store);
    snap.id = file_id(identity, snap.slot_bytes, ck_bytes, block_size_);
    snap.block_size = block_size_;
    snap.ck_bytes = ck_bytes;
    if (ck_bytes > 0 && ck_store)
        collect_save_ckpts(now, ck_store, want, /*skip_reserved=*/false, nullptr,
                           &sid_map, &next_sid, &snap.cks);
    return write_save(path, snap, out);
}

int PrefixCache::load(const std::string& path, const std::string& identity, HostArena* ck_store,
                      FileStats* out) {
    if (!out) return RAD_E_INVAL;
    *out = FileStats{};
    In in;
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT ? RAD_E_NOTFOUND : RAD_E_IO;
    auto cold = [&](const char* why) {
        RAD_WARN("prefix cache: %s is not used (%s); starting cold", path.c_str(), why);
        return RAD_E_FORMAT;
    };
    /* Its bytes are served as KV: only a file this server's user wrote and nobody else can
     * change is read. Validate ownership/mode and host-tier availability BEFORE unlinking so an
     * untrusted path or misconfigured server never deletes a file it did not consume. */
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
        (st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        ::close(fd);
        return cold("not a regular file owned and writable only by this server's user");
    }
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) {
        ::close(fd);
        return cold("this server has no host tier to load it into");
    }
    in.f = ::fdopen(fd, "rb");
    if (!in.f) { ::close(fd); return RAD_E_IO; }
    in.rem = st.st_size > 0 ? (uint64_t)st.st_size : 0;
    /* Used once, whatever happens below. */
    std::remove(path.c_str());
    struct Closer { FILE* f; ~Closer() { std::fclose(f); } } closer{ in.f };

    IdleTiers& T = *tiers_;
    const int64_t slot_bytes = T.arena_.slot_bytes();
    const int64_t ck_bytes = slot_bytes_of(ck_store);
    const std::string want_id = file_id(identity, slot_bytes, ck_bytes, block_size_);
    uint32_t id_len = 0;
    std::string id;
    if (in.raw(&id_len, sizeof id_len) && id_len == want_id.size()) {
        id.resize(id_len);
        in.raw(id.data(), id_len);
    }
    if (!in.ok || id != want_id) return cold("written by another model, build or KV layout");
    uint64_t n_ent = 0, n_ck = 0, n_rows = 0;
    if (!in.val(&n_ent) || !in.val(&n_ck) || !in.val(&n_rows)) return cold("short file");
    if (n_ck > 0 && (ck_bytes <= 0 || !ck_store || !kv_))
        return cold("file contains snapshots but no memory snapshot store is active");
    const uint64_t ent_min = sizeof(BlockHash) + sizeof(uint64_t) + sizeof(int64_t) +
                             sizeof(uint8_t) + (uint64_t)block_size_ * sizeof(int32_t) +
                             (uint64_t)slot_bytes;
    const uint64_t ck_min = sizeof(BlockHash) + sizeof(uint64_t) + sizeof(int64_t) +
                            sizeof(uint64_t) + (uint64_t)ck_bytes;
    const uint64_t row_min = sizeof(uint64_t) + sizeof(int64_t) + sizeof(uint64_t) +
                             sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t);
    if (in.rem < sizeof(uint64_t)) return cold("short file");
    uint64_t avail = in.rem - sizeof(uint64_t);
    if (n_ent > avail / ent_min) return cold("short file");
    avail -= n_ent * ent_min;
    if (n_ck > 0) {
        if (n_ck > avail / ck_min) return cold("short file");
        avail -= n_ck * ck_min;
    }
    if (n_rows > avail / row_min) return cold("short file");

    const uint64_t now = rad_mono_ns();
    std::vector<char> skip((size_t)std::max(slot_bytes, ck_bytes));
    std::vector<int32_t> toks((size_t)block_size_);
    {
        std::lock_guard lk(T.mu_);
        for (uint64_t i = 0; i < n_ent && in.ok; ++i) {
            BlockHash h;
            uint64_t age = 0;
            int64_t depth = 0;
            uint8_t children = 0;
            in.val(&h); in.val(&age); in.val(&depth); in.val(&children);
            in.get(toks.data(), toks.size() * sizeof(int32_t));
            /* Most valuable first: once the arena is full the rest is read past. */
            const int32_t slot = in.ok && !map_.count(h) ? T.arena_.alloc() : -1;
            void* dst = slot >= 0 ? T.arena_.at(slot) : skip.data();
            if (!in.get(dst, (size_t)slot_bytes)) {
                if (slot >= 0) T.arena_.free(slot);
                break;
            }
            if (slot < 0) continue;
            const uint64_t used = stamp_of(now, age);
            Entry e;
            e.tokens = toks;
            e.n_children = children;
            e.used_ns = used;
            map_.emplace(h, std::move(e));
            IdleTiers::Rec& r = T.recs_[h];
            r.tier = KVTier::Host;
            r.host_slot = slot;
            r.used_ns = used;
            r.depth = depth;
            T.relist(h, r);
            ++out->entries;
        }
    }

    for (uint64_t i = 0; i < n_ck && in.ok; ++i) {
        Ckpt c;
        uint64_t age = 0;
        in.val(&c.prefix); in.val(&c.session); in.val(&c.pos); in.val(&age);
        int32_t slot = -1;
        const bool fits = in.ok && ck_bytes > 0 && ck_store && kv_ &&
                          !ck_by_prefix_.count(c.prefix) && c.pos > 0 &&
                          c.pos % block_size_ == 0;
        if (fits && kv_->alloc_checkpoint(&slot) < 0) slot = -1;
        void* dst = slot >= 0 ? ck_store->at(slot) : skip.data();
        if (slot >= 0 && !dst) {
            kv_->free_checkpoint(slot);
            in.ok = false;
            break;
        }
        if (!in.get(dst, (size_t)ck_bytes)) {
            if (slot >= 0) kv_->free_checkpoint(slot);
            break;
        }
        if (slot < 0) continue;
        c.slot = slot;
        c.valid = true;
        c.used = c.made = ++clock_;
        c.used_ns = stamp_of(now, age);
        ck_by_prefix_.emplace(c.prefix, c);
        ++ck_positions_[c.pos];
        ck_by_session_[c.session].push_back(c.prefix);
        T.note_snapshot(c.prefix, slot, c.pos);
        ++out->snapshots;
    }

    {
        std::lock_guard lk(T.mu_);
        for (uint64_t i = 0; i < n_rows && in.ok; ++i) {
            uint64_t sid = 0, first = 0, last = 0, n_chain = 0;
            IdleTiers::Session s;
            uint32_t label_len = 0;
            in.val(&sid); in.val(&s.n_tokens); in.val(&first); in.val(&last); in.val(&label_len);
            if (!in.ok || label_len > (1u << 20) || label_len > in.rem) { in.ok = false; break; }
            s.label.resize(label_len);
            in.get(s.label.data(), label_len);
            in.val(&n_chain);
            if (!in.ok || n_chain > (1ull << 24) || n_chain > in.rem / sizeof(BlockHash)) {
                in.ok = false;
                break;
            }
            s.chain.resize((size_t)n_chain);
            in.get(s.chain.data(), s.chain.size() * sizeof(BlockHash));
            if (!in.ok || s.chain.empty() || T.sessions_.count(sid)) continue;
            /* Trim chains at the first block that was not loaded (e.g. smaller host arena than the
             * saved file) and drop sessions whose root was not loaded so non-hybrid models do not
             * keep phantom session rows. */
            size_t loaded = 0;
            while (loaded < s.chain.size() && map_.count(s.chain[loaded])) ++loaded;
            if (loaded == 0) continue;
            if (loaded < s.chain.size()) {
                s.chain.resize(loaded);
                s.n_tokens = std::min<int64_t>(s.n_tokens, (int64_t)loaded * block_size_);
            }
            s.first_seen_ns = stamp_of(now, first);
            s.last_used_ns = stamp_of(now, last);
            T.roots_[s.chain[0]].push_back(sid);
            T.sessions_.emplace(sid, std::move(s));
            ++out->sessions;
        }
    }

    uint64_t sum = 0;
    const uint64_t want = in.sum;
    if (!in.ok || !in.raw(&sum, sizeof sum) || sum != want) {
        clear();
        {
            std::lock_guard lk(T.mu_);
            T.sessions_.clear();
            T.roots_.clear();
        }
        *out = FileStats{};
        return cold("short file or bad checksum");
    }
    out->bytes = (int64_t)std::ftell(in.f);
    /* Rows whose chain lost a block that was not saved (no host copy) are cut at the next step. */
    dead_pending_ = true;
    return RAD_OK;
}

/* ------------------------------------------------------------------ layer 2: RPKV v1 */

int PrefixCache::encode_share(const ShareHeader& hdr, const SaveSnapshot& snap, std::string* out,
                              std::string* why) {
    if (why) why->clear();
    if (!out) return RAD_E_INVAL;
    out->clear();
    const auto bad = [&](const char* w) {
        if (why) *why = w;
        return RAD_E_INVAL;
    };
    if (hdr.block_size <= 0 || hdr.slot_bytes <= 0 || hdr.ck_bytes < 0 || hdr.n_tokens < 0)
        return bad("invalid header sizes");
    if (snap.block_size != hdr.block_size || snap.slot_bytes != hdr.slot_bytes ||
        snap.ck_bytes != hdr.ck_bytes)
        return bad("header and records disagree");
    for (const SaveSnapshot::Ent& x : snap.ents)
        if (!x.data || x.tokens.size() != (size_t)hdr.block_size)
            return bad("entry tokens/slot mismatch");
    for (const SaveSnapshot::Ck& c : snap.cks)
        if (!c.data || hdr.ck_bytes <= 0) return bad("snapshot data without ck bytes");

    Json layout;
    try {
        layout = Json::parse(hdr.layout_json);
    } catch (const std::exception&) {
        return bad("bad prefix_layout JSON");
    }
    if (!layout.is_object()) return bad("prefix_layout not an object");
    Json hj;
    hj["prefix_layout"] = layout;
    hj["block_size"] = hdr.block_size;
    hj["slot_bytes"] = hdr.slot_bytes;
    hj["ck_bytes"] = hdr.ck_bytes;
    hj["label"] = hdr.label;
    hj["n_tokens"] = hdr.n_tokens;
    std::string lid = hdr.layout_id;
    if (lid.empty()) {
        const auto ss = layout.find("snapshot_store");
        if (ss != layout.end() && ss->is_object()) {
            const auto li = ss->find("layout");
            if (li != ss->end() && li->is_string()) lid = li->get<std::string>();
        }
    }
    if (lid.empty()) return bad("RPKV v2 needs snapshot_store.layout");
    hj["layout_id"] = lid;
    const std::string hjs = hj.dump();

    out->append("RPKV", 4);
    put_u32(out, 2);
    put_u64(out, (uint64_t)hjs.size());
    out->append(hjs);
    put_u64(out, (uint64_t)snap.ents.size());
    put_u64(out, (uint64_t)snap.cks.size());
    put_u64(out, (uint64_t)snap.rows.size());
    for (const SaveSnapshot::Ent& x : snap.ents) {
        put_hash(out, x.key);
        put_u64(out, x.age_ns);
        put_i64(out, x.depth);
        put_u8(out, x.n_children);
        for (int64_t i = 0; i < hdr.block_size; ++i) put_i32(out, x.tokens[(size_t)i]);
        out->append((const char*)x.data, (size_t)hdr.slot_bytes);
    }
    for (const SaveSnapshot::Ck& c : snap.cks) {
        put_hash(out, c.prefix);
        put_u64(out, c.session);
        put_i64(out, c.pos);
        put_u64(out, c.age_ns);
        out->append((const char*)c.data, (size_t)hdr.ck_bytes);
    }
    for (const SaveSnapshot::Row& r : snap.rows) {
        if (r.label.size() > (size_t)(1u << 20)) return bad("label too long");
        put_u64(out, r.id);
        put_i64(out, r.n_tokens);
        put_u64(out, r.first_age_ns);
        put_u64(out, r.last_age_ns);
        put_u32(out, (uint32_t)r.label.size());
        out->append(r.label);
        put_u64(out, (uint64_t)r.chain.size());
        for (const BlockHash& h : r.chain) put_hash(out, h);
    }
    const uint64_t sum = sum64(0xcbf29ce484222325ull, out->data() + 4, out->size() - 4);
    put_u64(out, sum);
    return RAD_OK;
}

int PrefixCache::decode_share(const std::string& payload, ShareHeader* hdr, SaveSnapshot* snap,
                              std::string* why) {
    if (why) why->clear();
    if (!hdr || !snap) return RAD_E_INVAL;
    *hdr = ShareHeader{};
    *snap = SaveSnapshot{};
    const auto bad = [&](const char* w) {
        if (why) *why = w;
        return RAD_E_FORMAT;
    };
    if (payload.size() < 48u) return bad("short payload");
    if (payload.compare(0, 4, "RPKV") != 0) return bad("bad magic");
    const uint32_t ver = le32_at(payload.data() + 4);
    if (ver != 1u && ver != 2u) return bad("unsupported version");
    hdr->version = (int32_t)ver;
    const size_t limit = payload.size() - 8u;            /* trailing checksum excluded */
    const uint64_t hlen = le64_at(payload.data() + 8);
    const uint64_t got_sum = le64_at(payload.data() + payload.size() - 8u);
    if (sum64(0xcbf29ce484222325ull, payload.data() + 4, limit - 4) != got_sum)
        return bad("bad checksum");
    if (hlen == 0 || hlen > limit - 16u) return bad("short payload");

    std::string_view hv(payload.data() + 16u, (size_t)hlen);
    Json hj;
    try {
        hj = Json::parse(hv);
    } catch (const std::exception&) {
        return bad("bad header JSON");
    }
    if (!hj.is_object()) return bad("bad header JSON");
    bool hdr_ok = true;
    std::string hmsg = "bad header";
    try {
        const auto il = hj.find("prefix_layout");
        if (il == hj.end() || !il->is_object()) { hdr_ok = false; hmsg = "prefix_layout missing"; }
        else hdr->layout_json = il->dump();
        const auto take_i64 = [&](const char* k, int64_t* o, int64_t minv, int64_t maxv) {
            const auto it = hj.find(k);
            if (it == hj.end() || !it->is_number_integer()) return false;
            const int64_t v = it->get<int64_t>();
            if (v < minv || v > maxv) return false;
            *o = v;
            return true;
        };
        if (hdr_ok && !take_i64("block_size", &hdr->block_size, 1, (int64_t)1 << 24))
            { hdr_ok = false; hmsg = "block_size"; }
        if (hdr_ok && !take_i64("slot_bytes", &hdr->slot_bytes, 1, (int64_t)(1ull << 40)))
            { hdr_ok = false; hmsg = "slot_bytes"; }
        if (hdr_ok && !take_i64("ck_bytes", &hdr->ck_bytes, 0, (int64_t)(1ull << 40)))
            { hdr_ok = false; hmsg = "ck_bytes"; }
        if (hdr_ok && !take_i64("n_tokens", &hdr->n_tokens, 0, (int64_t)(1ull << 40)))
            { hdr_ok = false; hmsg = "n_tokens"; }
        if (hdr_ok) {
            const auto ilab = hj.find("label");
            if (ilab == hj.end() || !ilab->is_string()) { hdr_ok = false; hmsg = "label"; }
            else hdr->label = ilab->get<std::string>();
        }
        if (hdr_ok && ver == 2u) {
            const auto iid = hj.find("layout_id");
            if (iid == hj.end() || !iid->is_string()) { hdr_ok = false; hmsg = "layout_id"; }
            else hdr->layout_id = iid->get<std::string>();
        }
    } catch (const std::exception&) {
        hdr_ok = false;
        hmsg = "bad header fields";
    }
    if (!hdr_ok) return bad(hmsg.c_str());

    WireR r{payload, 16u + (size_t)hlen, limit};
    uint64_t n_ent = 0, n_ck = 0, n_rows = 0;
    if (!r.u64(&n_ent) || !r.u64(&n_ck) || !r.u64(&n_rows)) return bad("short payload");
    const uint64_t avail = limit - r.pos;
    const uint64_t ent_min = 16ull + 8ull + 8ull + 1ull +
                             (uint64_t)hdr->block_size * 4ull + (uint64_t)hdr->slot_bytes;
    if (n_ent > avail / ent_min) return bad("short payload");
    uint64_t rem = avail - n_ent * ent_min;
    if (n_ck > 0) {
        if (hdr->ck_bytes <= 0) return bad("snapshots without ck_bytes");
        const uint64_t ck_min = 16ull + 8ull + 8ull + 8ull + (uint64_t)hdr->ck_bytes;
        if (n_ck > rem / ck_min) return bad("short payload");
        rem -= n_ck * ck_min;
    }
    const uint64_t row_min = 8ull + 8ull + 8ull + 8ull + 4ull + 8ull;
    if (n_rows > rem / row_min) return bad("short payload");

    snap->block_size = hdr->block_size;
    snap->slot_bytes = hdr->slot_bytes;
    snap->ck_bytes = hdr->ck_bytes;
    snap->ents.reserve((size_t)std::min<uint64_t>(n_ent, 1ull << 20));
    for (uint64_t i = 0; i < n_ent; ++i) {
        SaveSnapshot::Ent e;
        if (!r.u64(&e.key.hi) || !r.u64(&e.key.lo) || !r.u64(&e.age_ns) ||
            !r.i64(&e.depth) || !r.u8(&e.n_children))
            return bad("short payload");
        e.tokens.resize((size_t)hdr->block_size);
        for (int64_t j = 0; j < hdr->block_size; ++j)
            if (!r.i32(&e.tokens[(size_t)j])) return bad("short payload");
        const void* dp = nullptr;
        if (!r.span((size_t)hdr->slot_bytes, &dp)) return bad("short payload");
        e.data = dp;
        snap->ents.push_back(std::move(e));
    }
    snap->cks.reserve((size_t)std::min<uint64_t>(n_ck, 1ull << 20));
    for (uint64_t i = 0; i < n_ck; ++i) {
        SaveSnapshot::Ck c;
        if (!r.u64(&c.prefix.hi) || !r.u64(&c.prefix.lo) || !r.u64(&c.session) ||
            !r.i64(&c.pos) || !r.u64(&c.age_ns))
            return bad("short payload");
        const void* dp = nullptr;
        if (!r.span((size_t)hdr->ck_bytes, &dp)) return bad("short payload");
        c.data = dp;
        snap->cks.push_back(std::move(c));
    }
    snap->rows.reserve((size_t)std::min<uint64_t>(n_rows, 1ull << 20));
    for (uint64_t i = 0; i < n_rows; ++i) {
        SaveSnapshot::Row row;
        uint32_t llen = 0;
        if (!r.u64(&row.id) || !r.i64(&row.n_tokens) || row.n_tokens < 0 ||
            !r.u64(&row.first_age_ns) || !r.u64(&row.last_age_ns) || !r.u32(&llen))
            return bad("short payload");
        if (llen > (1u << 20) || (size_t)llen > limit - r.pos) return bad("short payload");
        if (!r.str((size_t)llen, &row.label)) return bad("short payload");
        uint64_t clen = 0;
        if (!r.u64(&clen)) return bad("short payload");
        if (clen == 0 || clen > (1ull << 24) || (size_t)clen > (limit - r.pos) / 16)
            return bad("short payload");
        row.chain.resize((size_t)clen);
        for (uint64_t j = 0; j < clen; ++j) {
            BlockHash h;
            if (!r.u64(&h.hi) || !r.u64(&h.lo)) return bad("short payload");
            row.chain[(size_t)j] = h;
        }
        snap->rows.push_back(std::move(row));
    }
    if (r.pos != limit) return bad("trailing bytes");
    return RAD_OK;
}

int PrefixCache::export_records(uint64_t sid, int64_t n_tokens, uint64_t first_seen_ns,
                                uint64_t last_used_ns, const std::string& label,
                                const std::vector<BlockHash>& chain, int64_t keep_blocks,
                                const std::string& layout_json, const HostArena* ck_store,
                                std::string* payload, ShareStats* out, std::string* code) const {
    if (code) code->clear();
    if (out) *out = ShareStats{};
    if (payload) payload->clear();
    if (!payload) return RAD_E_INVAL;
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;
    IdleTiers& T = *tiers_;
    const uint64_t now = rad_mono_ns();
    const int64_t keep = std::min<int64_t>(keep_blocks, (int64_t)chain.size());
    if (keep <= 0) return RAD_E_NOTFOUND;
    const std::string lid = layout_id_of(layout_json);
    if (lid.empty()) {
        if (code) *code = "snapshot_store.layout";
        return RAD_E_STATE;
    }

    std::unordered_set<BlockHash, BlockHashHash> want;
    want.insert(chain.begin(), chain.begin() + keep);
    struct EntRef { const BlockHash* key; const Entry* e; const IdleTiers::Rec* r; };
    std::vector<EntRef> ents;
    {
        std::lock_guard lk(T.mu_);
        for (const BlockHash& h : want) {
            auto e = map_.find(h);
            auto r = T.recs_.find(h);
            if (e == map_.end() || r == T.recs_.end()) continue;
            const IdleTiers::Rec& rec = r->second;
            if (rec.host_slot < 0 || rec.pending || rec.doomed) continue;
            ents.push_back({ &e->first, &e->second, &rec });
        }
    }
    /* Root first: import fills the host arena in payload order, so a smaller receiver keeps a
     * contiguous chain prefix rather than a tip with a missing root. Ties broken by LRU age and
     * hash for a deterministic wire payload. */
    std::sort(ents.begin(), ents.end(), [](const EntRef& a, const EntRef& b) {
        if (a.r->depth != b.r->depth) return a.r->depth < b.r->depth;
        if (a.e->used_ns != b.e->used_ns) return a.e->used_ns > b.e->used_ns;
        if (a.key->hi != b.key->hi) return a.key->hi < b.key->hi;
        return a.key->lo < b.key->lo;
    });

    SaveSnapshot snap;
    snap.block_size = block_size_;
    snap.slot_bytes = T.arena_.slot_bytes();
    snap.ck_bytes = slot_bytes_of(ck_store);
    snap.ents.reserve(ents.size());
    for (const EntRef& x : ents) {
        const void* ptr = T.arena_.at(x.r->host_slot);
        if (!ptr) continue;
        SaveSnapshot::Ent e;
        e.key = *x.key;
        e.age_ns = age_of(now, x.e->used_ns);
        e.depth = x.r->depth;
        e.n_children = x.e->n_children;
        e.tokens = x.e->tokens;
        e.host_slot = x.r->host_slot;
        e.data = ptr;
        snap.ents.push_back(std::move(e));
    }
    std::unordered_map<uint64_t, uint64_t> sid_map;
    uint64_t next_sid = 1;
    SaveSnapshot::Row row;
    row.id = remap_saved_sid(&sid_map, &next_sid, sid);
    row.n_tokens = std::min<int64_t>(n_tokens, keep * block_size_);
    row.first_age_ns = age_of(now, first_seen_ns);
    row.last_age_ns = age_of(now, last_used_ns);
    row.label = label;
    row.chain.assign(chain.begin(), chain.begin() + keep);
    snap.rows.push_back(std::move(row));
    if (snap.ck_bytes > 0 && ck_store)
        collect_save_ckpts(now, ck_store, want, /*skip_reserved=*/false, nullptr, &sid_map,
                           &next_sid, &snap.cks);
    if (snap.ck_bytes > 0 && snap.cks.empty()) {
        if (code) *code = "snapshot_missing";
        return RAD_E_STATE;
    }

    ShareHeader hdr;
    hdr.version = 2;
    hdr.layout_json = layout_json;
    hdr.layout_id = lid;
    hdr.block_size = block_size_;
    hdr.slot_bytes = snap.slot_bytes;
    hdr.ck_bytes = snap.ck_bytes;
    hdr.label = label;
    hdr.n_tokens = row.n_tokens;
    const int rc = encode_share(hdr, snap, payload);
    if (rc < 0) {
        if (rc == RAD_E_INVAL) {
            if (code) *code = "snapshot_store.layout";
            return RAD_E_STATE;
        }
        return rc;
    }
    if (out) {
        out->label = label;
        out->entries = (int64_t)snap.ents.size();
        out->tokens = out->entries * block_size_;
        out->snapshots = (int64_t)snap.cks.size();
        out->sessions = 1;
        out->bytes = (int64_t)payload->size();
        for (const SaveSnapshot::Ck& c : snap.cks)
            if (c.pos > out->resume_tokens) out->resume_tokens = c.pos;
    }
    return RAD_OK;
}

int PrefixCache::export_share(const std::string& label, const std::string& layout_json,
                              const HostArena* ck_store, std::string* payload, ShareStats* out,
                              std::string* code) const {
    if (code) code->clear();
    if (out) *out = ShareStats{};
    if (payload) payload->clear();
    if (!payload) return RAD_E_INVAL;
    if (label.empty()) return RAD_E_INVAL;
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;
    IdleTiers& T = *tiers_;
    const IdleTiers::Session* best = nullptr;
    uint64_t best_id = 0;
    {
        std::lock_guard lk(T.mu_);
        for (const auto& [id, s] : T.sessions_) {
            if (s.last_lora_slot >= 0 || s.chain.empty() || s.label != label) continue;
            if (!best || s.last_used_ns > best->last_used_ns ||
                (s.last_used_ns == best->last_used_ns && s.chain.size() > best->chain.size()) ||
                (s.last_used_ns == best->last_used_ns && s.chain.size() == best->chain.size() &&
                 id < best_id)) {
                best = &s;
                best_id = id;
            }
        }
    }
    if (!best) return RAD_E_NOTFOUND;
    const IdleTiers::Session chosen = *best;
    return export_records(best_id, chosen.n_tokens, chosen.first_seen_ns,
                          chosen.last_used_ns, chosen.label, chosen.chain,
                          (int64_t)chosen.chain.size(), layout_json, ck_store, payload, out, code);
}

int PrefixCache::export_chain_share(const std::vector<BlockHash>& hashes,
                                    const std::string& layout_json, const HostArena* ck_store,
                                    std::string* payload, ShareStats* out, std::string* code) const {
    if (code) code->clear();
    if (out) *out = ShareStats{};
    if (payload) payload->clear();
    if (!payload) return RAD_E_INVAL;
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;
    IdleTiers& T = *tiers_;
    IdleTiers::Session best;
    uint64_t best_id = 0;
    int64_t best_match = 0;
    bool have = false;
    {
        std::lock_guard lk(T.mu_);
        for (const auto& [id, s] : T.sessions_) {
            if (s.last_lora_slot >= 0 || s.chain.empty() || hashes.empty()) continue;
            size_t m = 0;
            while (m < s.chain.size() && m < hashes.size() && s.chain[m] == hashes[m]) ++m;
            if (m == 0) continue;
            const int64_t mm = (int64_t)m;
            if (!have || mm > best_match ||
                (mm == best_match && s.last_used_ns > best.last_used_ns) ||
                (mm == best_match && s.last_used_ns == best.last_used_ns &&
                 s.chain.size() > best.chain.size()) ||
                (mm == best_match && s.last_used_ns == best.last_used_ns &&
                 s.chain.size() == best.chain.size() && id < best_id)) {
                best = s;
                best_id = id;
                best_match = mm;
                have = true;
            }
        }
    }
    if (!have) return RAD_E_NOTFOUND;
    return export_records(best_id, best.n_tokens, best.first_seen_ns, best.last_used_ns,
                          best.label, best.chain, best_match, layout_json, ck_store, payload, out,
                          code);
}

int PrefixCache::import_share(const SaveSnapshot& snap, const ShareHeader& hdr, HostArena* ck_store,
                              ShareStats* out, std::string* code) {
    if (code) code->clear();
    if (!out) return RAD_E_INVAL;
    *out = ShareStats{};
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;
    IdleTiers& T = *tiers_;
    const int64_t slot_bytes = T.arena_.slot_bytes();
    const int64_t ck_bytes = slot_bytes_of(ck_store);
    const auto mismatch = [&](const char* f) {
        if (code) *code = f;
        return RAD_E_STATE;
    };
    if (snap.block_size != block_size_) return mismatch("block_size");
    if (snap.slot_bytes != slot_bytes) return mismatch("slot_bytes");
    if (snap.ck_bytes != ck_bytes) return mismatch("ck_bytes");
    if (!snap.cks.empty() && (ck_bytes <= 0 || !ck_store)) return mismatch("ck_bytes");

    uint64_t max_low = 0;
    for (const auto& [id, s] : T.sessions_)
        if (id & kRestoredId) max_low = std::max(max_low, id & ~kRestoredId);
    for (const auto& [id, keys] : ck_by_session_)
        if (id & kRestoredId) max_low = std::max(max_low, id & ~kRestoredId);
    for (const auto& [h, c] : ck_by_prefix_)
        if (c.session & kRestoredId) max_low = std::max(max_low, c.session & ~kRestoredId);
    uint64_t next_sid = max_low + 1;
    std::unordered_map<uint64_t, uint64_t> sid_map;
    const auto map_sid = [&](uint64_t id) -> uint64_t {
        auto [it, inserted] = sid_map.emplace(id, 0);
        if (inserted) {
            uint64_t low = next_sid;
            while (T.sessions_.count(kRestoredId | low) ||
                   ck_by_session_.count(kRestoredId | low))
                ++low;
            next_sid = low + 1;
            it->second = kRestoredId | low;
        }
        return it->second;
    };

    const uint64_t now = rad_mono_ns();
    int64_t loaded_entries = 0;
    {
        std::lock_guard lk(T.mu_);
        for (const SaveSnapshot::Ent& x : snap.ents) {
            if (!x.data || x.tokens.size() != (size_t)block_size_ || map_.count(x.key)) continue;
            const int32_t slot = T.arena_.alloc();
            if (slot < 0) continue;
            void* dst = T.arena_.at(slot);
            if (!dst) { T.arena_.free(slot); continue; }
            std::memcpy(dst, x.data, (size_t)slot_bytes);
            const uint64_t used = stamp_of(now, x.age_ns);
            Entry e;
            e.tokens = x.tokens;
            e.n_children = x.n_children;
            e.used_ns = used;
            map_.emplace(x.key, std::move(e));
            IdleTiers::Rec& r = T.recs_[x.key];
            r.tier = KVTier::Host;
            r.host_slot = slot;
            r.used_ns = used;
            r.depth = x.depth;
            T.relist(x.key, r);
            ++loaded_entries;
        }
    }

    int64_t loaded_snapshots = 0, resume_tokens = 0;
    for (const SaveSnapshot::Ck& ck : snap.cks) {
        bool fits = ck_bytes > 0 && ck_store && kv_ && ck.pos > 0 &&
                    ck.pos % block_size_ == 0 && !ck_by_prefix_.count(ck.prefix);
        int32_t slot = -1;
        if (fits && kv_->alloc_checkpoint(&slot) < 0) slot = -1;
        if (slot >= 0) {
            void* dst = ck_store->at(slot);
            if (!dst) {
                kv_->free_checkpoint(slot);
                slot = -1;
            } else {
                std::memcpy(dst, ck.data, (size_t)ck_bytes);
                Ckpt c;
                c.prefix = ck.prefix;
                c.session = map_sid(ck.session);
                c.pos = ck.pos;
                c.slot = slot;
                c.valid = true;
                c.used = c.made = ++clock_;
                c.used_ns = stamp_of(now, ck.age_ns);
                ck_by_prefix_.emplace(c.prefix, c);
                ++ck_positions_[c.pos];
                ck_by_session_[c.session].push_back(c.prefix);
                T.note_snapshot(c.prefix, slot, c.pos);
                ++loaded_snapshots;
                if (c.pos > resume_tokens) resume_tokens = c.pos;
            }
        }
    }

    int64_t loaded_rows = 0;
    {
        std::lock_guard lk(T.mu_);
        for (const SaveSnapshot::Row& row : snap.rows) {
            const uint64_t sid = map_sid(row.id);
            if (row.chain.empty() || T.sessions_.count(sid)) continue;
            size_t loaded = 0;
            while (loaded < row.chain.size() && map_.count(row.chain[loaded])) ++loaded;
            if (loaded == 0) continue;
            IdleTiers::Session s;
            s.n_tokens = row.n_tokens;
            s.first_seen_ns = stamp_of(now, row.first_age_ns);
            s.last_used_ns = stamp_of(now, row.last_age_ns);
            s.chain = row.chain;
            if (loaded < s.chain.size()) {
                s.chain.resize(loaded);
                s.n_tokens = std::min<int64_t>(s.n_tokens, (int64_t)loaded * block_size_);
            }
            s.label = row.label.empty() ? hdr.label : row.label;
            s.last_lora_slot = -1;
            T.roots_[s.chain[0]].push_back(sid);
            T.sessions_.emplace(sid, std::move(s));
            ++loaded_rows;
        }
    }
    dead_pending_ = true;

    out->label = hdr.label;
    out->entries = loaded_entries;
    out->tokens = loaded_entries * block_size_;
    out->snapshots = loaded_snapshots;
    out->sessions = loaded_rows;
    out->bytes = loaded_entries * slot_bytes + loaded_snapshots * ck_bytes;
    out->resume_tokens = resume_tokens;
    return RAD_OK;
}


/* ------------------------------------------------------------------ layer 3: shared disk store */

void PrefixCache::configure_disk(const std::string& dir, int64_t cap_bytes,
                                 const std::string& layout_json) {
    disk_on_ = false;
    disk_dir_.clear();
    disk_cap_ = 0;
    disk_layout_id_.clear();
    disk_layout_json_.clear();
    if (dir.empty()) return;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return;
    disk_dir_ = dir;
    disk_cap_ = cap_bytes > 0 ? cap_bytes : 0;
    disk_layout_json_ = layout_json;
    disk_layout_id_ = layout_id_of(layout_json);
    disk_on_ = true;
}

namespace {
struct DiskItem { std::string path; uint64_t size = 0; long long mtime = 0; };
std::vector<DiskItem> disk_items(const std::string& dir) {
    std::vector<DiskItem> out;
    std::error_code ec;
    for (auto it = std::filesystem::directory_iterator(dir, ec); !ec && it != std::filesystem::end(it); it.increment(ec)) {
        const std::string name = it->path().filename().string();
        if (name.size() < 6 || name.compare(name.size() - 5, 5, ".rpkv") != 0) continue;
        struct stat st;
        if (stat(it->path().c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        out.push_back({ it->path().string(), (uint64_t)st.st_size, (long long)st.st_mtime });
    }
    return out;
}
uint64_t disk_key_hash(const std::string& layout_id, const std::vector<BlockHash>& chain) {
    uint64_t h = 0xcbf29ce484222325ull;
    h = sum64(h, layout_id.data(), layout_id.size());
    for (const BlockHash& b : chain) h = sum64(h, &b, sizeof b);
    return h;
}
std::string disk_path(const std::string& dir, const std::string& layout_id,
                      const std::vector<BlockHash>& chain) {
    return dir + "/" + fmt("%016llx", (unsigned long long)disk_key_hash(layout_id, chain)) + ".rpkv";
}
bool read_all(const std::string& path, std::string* out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    if (std::fseek(f, 0, SEEK_END) != 0) { std::fclose(f); return false; }
    const long n = std::ftell(f);
    if (n < 0) { std::fclose(f); return false; }
    std::rewind(f);
    out->resize((size_t)n);
    const bool ok = n == 0 || std::fread(&(*out)[0], 1, (size_t)n, f) == (size_t)n;
    std::fclose(f);
    if (ok) out->resize((size_t)n);
    return ok;
}
void prune_disk(const std::string& dir, int64_t cap) {
    if (cap <= 0) return;
    std::vector<DiskItem> items = disk_items(dir);
    uint64_t total = 0;
    for (const DiskItem& x : items) total += x.size;
    if (total <= (uint64_t)cap) return;
    std::sort(items.begin(), items.end(), [](const DiskItem& a, const DiskItem& b) {
        if (a.mtime != b.mtime) return a.mtime < b.mtime;
        return a.path < b.path;
    });
    for (size_t i = 0; i < items.size() && total > (uint64_t)cap && items.size() > 1; ++i) {
        if (::unlink(items[i].path.c_str()) == 0) total -= items[i].size;
    }
}
}  /* namespace */

int PrefixCache::disk_sync(HostArena* ck_store) {
    if (!disk_on_ || !enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_OK;
    IdleTiers& T = *tiers_;
    std::vector<std::pair<uint64_t, IdleTiers::Session>> rows;
    {
        std::lock_guard lk(T.mu_);
        for (const auto& [id, s] : T.sessions_)
            if (s.last_lora_slot < 0 && !s.chain.empty()) rows.emplace_back(id, s);
    }
    for (const auto& [id, s] : rows) {
        std::string payload, code;
        ShareStats st;
        if (export_records(id, s.n_tokens, s.first_seen_ns, s.last_used_ns, s.label, s.chain,
                           (int64_t)s.chain.size(), disk_layout_json_, ck_store, &payload, &st,
                           &code) != RAD_OK)
            continue;
        const std::string path = disk_path(disk_dir_, disk_layout_id_, s.chain);
        if (::access(path.c_str(), F_OK) == 0) continue;
        const std::string tmp = path + ".tmp." + std::to_string((long long)getpid()) + "." +
                                std::to_string((unsigned long long)rad_mono_ns());
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) continue;
        bool ok = std::fwrite(payload.data(), 1, payload.size(), f) == payload.size() &&
                  std::fflush(f) == 0;
        if (ok) ok = fsync(fileno(f)) == 0;
        const int crc = std::fclose(f);
        if (!ok || crc != 0) { ::unlink(tmp.c_str()); continue; }
        if (std::rename(tmp.c_str(), path.c_str()) != 0) { ::unlink(tmp.c_str()); continue; }
        ++disk_writes_;
        disk_bytes_ += (int64_t)payload.size();
        disk_tokens_ += st.tokens;
    }
    prune_disk(disk_dir_, disk_cap_);
    return RAD_OK;
}

int PrefixCache::disk_admit(const std::vector<int32_t>& tokens, HostArena* ck_store,
                            int64_t* tokens_out, int64_t* bytes_out, std::string* code) {
    if (code) code->clear();
    if (tokens_out) *tokens_out = 0;
    if (bytes_out) *bytes_out = 0;
    if (!disk_on_ || block_size_ <= 0) return RAD_E_NOTFOUND;
    const int64_t n_blocks = (int64_t)tokens.size() / block_size_;
    if (n_blocks <= 0) return RAD_E_NOTFOUND;
    const std::vector<BlockHash> hs = chain_all(tokens, {}, n_blocks);
    if (hs.empty()) return RAD_E_NOTFOUND;

    std::string best_path;
    int64_t best_match = 0;
    for (const DiskItem& it : disk_items(disk_dir_)) {
        std::string payload;
        if (!read_all(it.path, &payload)) continue;
        ShareHeader hdr;
        SaveSnapshot snap;
        std::string why;
        if (decode_share(payload, &hdr, &snap, &why) != RAD_OK) continue;
        if (hdr.version == 2) {
            if (hdr.layout_id != disk_layout_id_) {
                if (code) *code = "snapshot_store.layout";
                return RAD_E_STATE;
            }
            /* The strict canonical layout fields are re-checked; local checkpoint cadence is not. */
            Json la, lb;
            try {
                la = Json::parse(hdr.layout_json);
                lb = Json::parse(disk_layout_json_);
            } catch (const std::exception&) {
                if (code) *code = "snapshot_store.layout";
                return RAD_E_STATE;
            }
            const auto sa = la.is_object() ? la.find("snapshot_store") : la.end();
            const auto sb = lb.is_object() ? lb.find("snapshot_store") : lb.end();
            auto same_ss = [&](const char* k) -> bool {
                if (sa == la.end() || sb == lb.end() || !sa->is_object() || !sb->is_object())
                    return false;
                const auto ia = sa->find(k), ib = sb->find(k);
                if (ia == sa->end() || ib == sb->end()) return false;
                return *ia == *ib;
            };
            if (!same_ss("bytes_each") || !same_ss("layout")) {
                if (code) *code = "snapshot_store.layout";
                return RAD_E_STATE;
            }
        }
        int64_t match = 0;
        for (const SaveSnapshot::Row& row : snap.rows) {
            size_t m = 0;
            while (m < row.chain.size() && m < hs.size() && row.chain[m] == hs[m]) ++m;
            if ((int64_t)m > match) match = (int64_t)m;
        }
        if (match > best_match) {
            best_match = match;
            best_path = it.path;
        }
    }
    if (best_path.empty()) return RAD_E_NOTFOUND;

    std::string payload;
    if (!read_all(best_path, &payload)) return RAD_E_NOTFOUND;
    ShareHeader hdr;
    SaveSnapshot snap;
    std::string why;
    if (decode_share(payload, &hdr, &snap, &why) != RAD_OK) return RAD_E_NOTFOUND;
    ShareStats st;
    std::string ic;
    const int rc = import_share(snap, hdr, ck_store, &st, &ic);
    if (rc != RAD_OK) {
        if (code && !ic.empty()) *code = ic;
        return rc;
    }
    ++disk_hits_;
    if (tokens_out) *tokens_out = st.tokens;
    if (bytes_out) *bytes_out = st.bytes;
    return RAD_OK;
}


}  /* namespace rad */
