/* metal.cpp -- the Metal device backend (Apple Silicon, unified memory).
 *
 * Compiled as Objective-C++ only on APPLE with RAD_WITH_METAL; elsewhere the guard leaves an
 * empty translation unit. Allocations are shared-storage MTLBuffers: one address space, so the
 * host pointer is the device pointer and the vram ledger is the machine's RAM. Copies and fills
 * that land inside registered buffers go through the stream's open command buffer; everything else
 * falls back to CPU memory, which is coherent because the storage is shared. A stream batches its
 * submissions into an open command buffer and commits it at sync and event points; blits encoded
 * into that buffer order against the dispatches beside them, and an event's signal/wait ordering
 * is the Metal event's. */
#include "metal.h"
#include "rad_metal.h"

#if defined(RAD_WITH_METAL) && RAD_WITH_METAL

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "../rad_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <vector>

#include <mach/mach_host.h>
#include <mach/vm_statistics.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <unistd.h>

namespace rad {
namespace {

using Clock = std::chrono::steady_clock;

constexpr int64_t kAlign = 4096;
constexpr int64_t kVmemGranule = RAD_ALIGN_POOL;

/* One RAM ledger: Metal buffers and mmap-backed elastic memory are the same physical memory. */
std::atomic<int64_t> g_used{0};
/* Host launch counter: one per rad_metal_dispatch (the decode launch probe's count). */
std::atomic<uint64_t> g_launches{0};
/* Submission counters for the launch-gap map (slice 162); deltas read by rad_metal_stats. */
std::atomic<uint64_t> g_st_cb{0}, g_st_commits{0}, g_st_enc{0}, g_st_blit{0};
std::atomic<uint64_t> g_st_evrec{0}, g_st_evwait{0}, g_st_waits{0}, g_st_gates{0};
std::atomic<uint64_t> g_st_barriers{0};

int64_t physical_ram() {
    int64_t mem = 0;
    size_t len = sizeof mem;
    if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) != 0 || mem <= 0) return 0;
    return mem;
}

/* Pages the OS can hand out now: free + inactive + speculative + purgeable. -1 if unavailable. */
int64_t available_ram() {
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm), &count) != KERN_SUCCESS)
        return -1;
    const int64_t page = (int64_t)sysconf(_SC_PAGESIZE);
    if (page <= 0) return -1;
    const int64_t pages = (int64_t)vm.free_count + (int64_t)vm.inactive_count +
                          (int64_t)vm.speculative_count + (int64_t)vm.purgeable_count;
    return pages * page;
}

std::once_flag g_dev_once;
id<MTLDevice> g_dev = nil;
int64_t       g_ram_total = 0;
int64_t       g_ram_base  = 0;   /* RAM already held by the OS and other processes at bring-up */

id<MTLDevice> metal_dev() {
    std::call_once(g_dev_once, [] {
        @autoreleasepool {
            id<MTLDevice> d = MTLCreateSystemDefaultDevice();
            if (d) g_dev = [d retain];
        }
        g_ram_total = physical_ram();
        if (g_ram_total <= 0) g_ram_total = 8ll << 30;
        const int64_t avail = available_ram();
        g_ram_base = (avail >= 0 && avail < g_ram_total) ? g_ram_total - avail : 0;
    });
    return g_dev;
}

/* ------------------------------------------------------------------ devices */

int m_count(void) { return metal_dev() ? 1 : 0; }

int m_set(int device) {
    if (!metal_dev() || device != 0) {
        device_set_error("rad_dev_set(%d): the Metal backend has %d device(s)", device, m_count());
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

int m_props(int device, RadDeviceProps* out) {
    if (!out) return RAD_E_INVAL;
    id<MTLDevice> d = metal_dev();
    if (!d || device != 0) {
        device_set_error("rad_dev_props(%d): the Metal backend has %d device(s)", device, m_count());
        return RAD_E_INVAL;
    }
    std::memset(out, 0, sizeof *out);
    @autoreleasepool {
        NSString* nm = [d name];
        const char* utf = nm ? [nm UTF8String] : nullptr;
        std::snprintf(out->name, sizeof out->name, "%s", utf ? utf : "Metal device");
    }
    std::snprintf(out->arch, sizeof out->arch, "metal");
    out->device_id = device;
    /* MTLDevice exposes no core count; report a warp-sized unit count so planners see a
     * plausible non-zero figure (the same default the runtime falls back to). */
    out->n_cu = 32;
    out->warp_size = 32;
    out->vram_bytes = g_ram_total;
    const int64_t used = g_used.load(std::memory_order_relaxed);
    const int64_t free = g_ram_total - g_ram_base - used;
    out->vram_free = free > 0 ? free : 0;
    out->lds_bytes = (int64_t)[d maxThreadgroupMemoryLength];
    if (out->lds_bytes <= 0) out->lds_bytes = 32 * 1024;
    out->supports_p2p = 0;
    out->is_host_backend = 0;
    out->unified = 1;
    return RAD_OK;
}

int m_enable_peer(int self, int peer) {
    const int n = m_count();
    if (self < 0 || self >= n || peer < 0 || peer >= n) {
        device_set_error("rad_dev_enable_peer(%d, %d): the Metal backend has %d device(s)",
                         self, peer, n);
        return RAD_E_INVAL;
    }
    return RAD_OK;   /* one unified address space; nothing to enable */
}

/* ------------------------------------------------------------------ allocations */

struct MAlloc {
    id<MTLBuffer> buf = nil;
    int64_t       bytes = 0;
    int           kind = 0;
};

std::mutex                        g_alloc_mu;
std::map<uintptr_t, MAlloc>       g_allocs;   /* start address -> buffer */

void* m_alloc(int64_t bytes, int kind) {
    if (bytes <= 0) {
        device_set_error("rad_dev_alloc(%lld): size must be positive", (long long)bytes);
        return nullptr;
    }
    if (kind < RAD_MEM_DEVICE || kind > RAD_MEM_HOST_MAPPED) {
        device_set_error("rad_dev_alloc: unknown memory kind %d", kind);
        return nullptr;
    }
    id<MTLDevice> d = metal_dev();
    if (!d) {
        device_set_error("rad_dev_alloc(%lld, kind=%d): no Metal device", (long long)bytes, kind);
        return nullptr;
    }
    const int64_t len = align_up(bytes, kAlign);
    id<MTLBuffer> buf = nil;
    @autoreleasepool {
        buf = [d newBufferWithLength:(NSUInteger)len options:MTLResourceStorageModeShared];
    }
    if (!buf) {
        device_set_error("rad_dev_alloc(%lld, kind=%d): Metal buffer allocation failed",
                         (long long)bytes, kind);
        return nullptr;
    }
    void* p = [buf contents];
    if (!p) {
        [buf release];
        device_set_error("rad_dev_alloc(%lld, kind=%d): Metal buffer has no host view",
                         (long long)bytes, kind);
        return nullptr;
    }
    {
        std::lock_guard<std::mutex> lk(g_alloc_mu);
        g_allocs[(uintptr_t)p] = MAlloc{buf, bytes, kind};
    }
    g_used.fetch_add(bytes, std::memory_order_relaxed);
    return p;
}

void m_free(void* p, int kind) {
    if (!p) return;
    id<MTLBuffer> buf = nil;
    int64_t bytes = 0;
    int akind = -1;
    {
        std::lock_guard<std::mutex> lk(g_alloc_mu);
        const auto it = g_allocs.find((uintptr_t)p);
        if (it == g_allocs.end()) {
            RAD_WARN("rad_dev_free(%p, kind=%d): pointer was not allocated by the device layer",
                     p, kind);
            return;
        }
        buf = it->second.buf;
        bytes = it->second.bytes;
        akind = it->second.kind;
        g_allocs.erase(it);
    }
    if (akind != kind)
        RAD_WARN("rad_dev_free(%p): freed as kind %d, allocated as kind %d", p, kind, akind);
    g_used.fetch_sub(bytes, std::memory_order_relaxed);
    [buf release];
}

/* Host and device views are the same pointer: unified memory, one address space. An interior
 * pointer into a registered buffer (a pool reservation, an offset in the arena) is a valid
 * host/device address; span_of finds the covering buffer when a kernel binds it. */
void* m_host_ptr(void* p) {
    if (!p) return nullptr;
    const uintptr_t a = (uintptr_t)p;
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    auto it = g_allocs.upper_bound(a);
    if (it == g_allocs.begin()) return nullptr;
    --it;
    if (a < it->first) return nullptr;
    return ((uint64_t)(a - it->first) < (uint64_t)it->second.bytes) ? p : nullptr;
}
void* m_device_ptr(void* p) { return m_host_ptr(p); }

/* GPU address of a pointer inside a registered buffer: a weight table stored in device memory
 * carries addresses the shader dereferences, and MTLBuffer.gpuAddress differs from contents on
 * Apple Silicon. Pointers outside every buffer (mapped files) are left unchanged. */
void* m_stored_ptr(void* p) {
    if (!p) return nullptr;
    const uintptr_t a = (uintptr_t)p;
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    auto it = g_allocs.upper_bound(a);
    if (it == g_allocs.begin()) return p;
    --it;
    if (a < it->first || (uint64_t)(a - it->first) >= (uint64_t)it->second.bytes) return p;
    return (void*)(uintptr_t)(it->second.buf.gpuAddress + (uint64_t)(a - it->first));
}

/* The registered buffer and byte offset covering [p, p + bytes), if any. */
bool span_of(const void* p, int64_t bytes, id<MTLBuffer>* out_buf, NSUInteger* out_off) {
    if (!p || bytes < 0) return false;
    const uintptr_t a = (uintptr_t)p;
    const uint64_t n = (uint64_t)bytes;
    if (n > UINTPTR_MAX - a) return false;
    std::lock_guard<std::mutex> lk(g_alloc_mu);
    auto it = g_allocs.upper_bound(a);
    if (it != g_allocs.begin()) {
        --it;
        if (a >= it->first) {
            const uintptr_t start = it->first;
            const uint64_t have = (uint64_t)it->second.bytes;
            if ((uint64_t)(a - start) + n <= have) {
                *out_buf = it->second.buf;
                *out_off = (NSUInteger)(a - start);
                return true;
            }
        }
    }
    for (const auto& e : g_allocs) {
        const uint64_t g = (uint64_t)e.second.buf.gpuAddress;
        if (g && (uint64_t)a >= g && (uint64_t)a - g + n <= (uint64_t)e.second.bytes) {
            *out_buf = e.second.buf;
            *out_off = (NSUInteger)((uint64_t)a - g);
            return true;
        }
    }
    return false;
}

/* ------------------------------------------------------------------ streams and events */
/* A stream keeps one command buffer open; dispatches and blits append to it and it is committed
 * at sync and at event records instead of after every launch. Committed buffers stay in flight (in
 * stream order) until a wait, or behind a closed gate until rad_gate_open commits them all. */

struct MStream {
    id<MTLCommandQueue> q = nil;
    std::mutex          m;        /* serialises command submission on this stream */
    id<MTLCommandBuffer> cb = nil;          /* open command buffer (retained) */
    id<MTLComputeCommandEncoder> enc = nil; /* open compute encoder on cb (retained) */
    std::vector<id<MTLCommandBuffer>> pending; /* committed, not yet waited (retained) */
    std::vector<uint64_t>              pending_l; /* dispatches in each pending cb (map) */
    std::vector<id<MTLCommandBuffer>> held;    /* finished behind a closed gate (retained) */
    std::vector<uint64_t>              held_l;
    int                                gates = 0;
    uint64_t                           cbl = 0;   /* dispatches encoded in the open cb */
    /* Live op order for the concurrent compute encoder (slice 163). Ranges are host addresses
     * (shared storage): every op's operand and scratch bytes, plus plugin per-stream scratch
     * noted with rad_metal_op_range. Only conflicts against the ops still in flight are barred. */
    int           conc = 0;          /* RADIANCE_DEC_CONC: 0 serial, 1 dep-aware, 2 barrier/dispatch */
    struct MHaz { uintptr_t lo, hi; bool wr; const char* nm; };
    std::vector<MHaz> hz_infl;       /* ranges of ops in flight on the open encoder */
    std::vector<MHaz> hz_cur;        /* the current op's ranges (merged over no-dispatch ops) */
    const char* hz_cur_name = "?";   /* for RADIANCE_HAZ_DUMP */
    bool hz_op_in = false;           /* op_hazard seen for the current op */
    bool hz_cur_opaque = false;      /* current op cannot be bounded: barrier both sides */
    bool hz_cur_disp = false;        /* current op has dispatched at least once */
    bool hz_infl_opaque = false;     /* an opaque/unknown op is in flight */
    bool hz_pend = false;            /* a memoryBarrier goes before the next dispatch */
    bool hz_any = false;             /* something dispatched since the encoder opened */
};

struct MEvent {
    std::mutex          m;
    bool                host = false;   /* RAD_EVENT_HOST_WAIT */
    uint64_t            recorded = 0;
    uint64_t            value = 0;      /* latest signal value on shared */
    id<MTLSharedEvent>  shared = nil;   /* created at the first record */
    id<MTLCommandBuffer> cb = nil;      /* command buffer of the latest record (retained) */
    Clock::time_point   stamp{};
};

/* Kernel-plugin callbacks for per-stream resources (rad_metal_on_stream_destroy). */
typedef void (*StreamDestroyHook)(RadStream);
static std::vector<StreamDestroyHook> g_stream_hooks;
static std::mutex g_stream_hooks_mu;

int check_stream(RadStream s, const char* who) {
    if (s) return RAD_OK;
    device_set_error("%s: null stream -- radiance does not use the default stream, "
                     "create one with rad_stream_create", who);
    return RAD_E_INVAL;
}

/* Caller holds s->m. Opens a command buffer on the stream's queue if none is open. */
static bool open_cb_locked(MStream* s) {
    if (s->cb) return true;
    @autoreleasepool { s->cb = [[s->q commandBuffer] retain]; }
    if (!s->cb) {
        device_set_error("metal: the stream's queue returned no command buffer");
        return false;
    }
    g_st_cb.fetch_add(1, std::memory_order_relaxed);
    s->cbl = 0;
    return true;
}

/* The stream's compute encoder, opened serial or concurrent per the schedule. Caller holds m. */
static bool open_enc_locked(MStream* s) {
    if (s->enc) return true;
    if (!open_cb_locked(s)) return false;
    @autoreleasepool {
        if (s->conc)
            s->enc = [[s->cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] retain];
        else
            s->enc = [[s->cb computeCommandEncoder] retain];
    }
    g_st_enc.fetch_add(1, std::memory_order_relaxed);
    if (!s->enc) {
        device_set_error("metal: no compute encoder");
        return false;
    }
    return true;
}

/* The hazard state belongs to one encoder: a blit, event or sync ends it, and the next encoder's
 * dispatches are ordered after it by the command buffer. Caller holds m. */
static void hz_reset_locked(MStream* s) {
    s->hz_infl.clear();
    s->hz_cur.clear();
    s->hz_op_in = s->hz_cur_opaque = s->hz_cur_disp = false;
    s->hz_infl_opaque = s->hz_pend = s->hz_any = false;
}

static bool hz_overlap(const MStream::MHaz& a, const MStream::MHaz& b) {
    return a.lo < b.hi && b.lo < a.hi;
}

/* A range of the op about to dispatch conflicts with anything in flight. Caller holds m.
 * Returns the op it clashed with (for RADIANCE_HAZ_DUMP), or null. */
static const char* hz_conflict_locked(MStream* s, const MStream::MHaz& r) {
    if (s->hz_pend) return nullptr;
    if (s->hz_infl_opaque) {
        s->hz_pend = true;
        s->hz_infl.clear();
        s->hz_infl_opaque = false;
        return "<opaque>";
    }
    for (const MStream::MHaz& f : s->hz_infl) {
        if (hz_overlap(r, f) && (r.wr || f.wr)) {
            s->hz_pend = true;
            s->hz_infl.clear();
            s->hz_infl_opaque = false;
            return f.nm;
        }
    }
    return nullptr;
}

/* Caller holds s->m. A device op is about to launch with these operand ranges. */
static void metal_op_hazard(RadStream stream, const RadOpRange* rd, int n_rd,
                            const RadOpRange* wr, int n_wr, bool opaque, const char* name) {
    auto* s = (MStream*)stream;
    if (!s->conc) return;
    std::lock_guard<std::mutex> lk(s->m);
    bool opq = opaque;
    std::vector<MStream::MHaz> prev;
    if (s->hz_op_in && !s->hz_cur_disp) {   /* an earlier op dispatched nothing (batched) */
        prev.swap(s->hz_cur);
        opq = opq || s->hz_cur_opaque;
    } else {
        s->hz_cur.clear();
    }
    s->hz_cur_name = name ? name : "?";
    for (int i = 0; i < n_rd; ++i)
        if (rd[i].lo < rd[i].hi) s->hz_cur.push_back({rd[i].lo, rd[i].hi, false, s->hz_cur_name});
    for (int i = 0; i < n_wr; ++i)
        if (wr[i].lo < wr[i].hi) s->hz_cur.push_back({wr[i].lo, wr[i].hi, true, s->hz_cur_name});
    if (!prev.empty()) s->hz_cur.insert(s->hz_cur.end(), prev.begin(), prev.end());
    s->hz_cur_opaque = opq;
    s->hz_op_in = true;
    s->hz_cur_disp = false;
    const char* clash = nullptr;
    if (opq) {
        s->hz_pend = true;
        s->hz_infl.clear();
        s->hz_infl_opaque = false;
    } else {
        for (const MStream::MHaz& r : s->hz_cur) {
            const char* c = hz_conflict_locked(s, r);
            if (!clash) clash = c;
        }
    }
    static const bool dump = [] {
        const char* e = std::getenv("RADIANCE_HAZ_DUMP");
        return e && *e && *e != '0';
    }();
    if (dump)
        std::fprintf(stderr, "HZ op=%s opaque=%d pend=%d clash=%s ncur=%zu\n", s->hz_cur_name,
                     (int)opq, (int)s->hz_pend, clash ? clash : "-", s->hz_cur.size());
}

/* Caller holds s->m. Extra range of the current op (plugin per-stream scratch). */
static void metal_op_range_locked(MStream* s, const void* p, int64_t bytes, int wr) {
    if (!s->conc || !p || bytes <= 0) return;
    const MStream::MHaz r{(uintptr_t)p, (uintptr_t)p + (uintptr_t)bytes, true, s->hz_cur_name};
    s->hz_cur.push_back(r);
    hz_conflict_locked(s, r);
}

/* Caller holds s->m. Opens the encoder and emits the barrier this dispatch needs, if any. */
static id<MTLComputeCommandEncoder> dispatch_begin_locked(MStream* s) {
    if (!open_enc_locked(s)) return nil;
    if (!s->conc) return s->enc;
    const bool known = s->hz_op_in;
    const bool intra = known && s->hz_cur_disp;   /* a later dispatch of the same op */
    if (intra) s->hz_pend = true;
    if (!known) s->hz_pend = s->hz_any;           /* a dispatch no op announced */
    if (s->conc == 2 && s->hz_any) s->hz_pend = true;
    if (s->hz_pend) {
        if (s->hz_any) {
            [s->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            g_st_barriers.fetch_add(1, std::memory_order_relaxed);
        }
        s->hz_infl.clear();
        s->hz_infl_opaque = false;
        s->hz_pend = false;
    }
    if (known) {
        if (s->hz_cur_opaque) s->hz_infl_opaque = true;
        else s->hz_infl.insert(s->hz_infl.end(), s->hz_cur.begin(), s->hz_cur.end());
        s->hz_cur_disp = true;
    } else {
        s->hz_infl_opaque = true;
    }
    s->hz_any = true;
    return s->enc;
}

/* Caller holds s->m. Ends the open compute encoder and closes the open command buffer: committed,
 * or held behind a closed gate. */
static void close_cb_locked(MStream* s) {
    if (s->enc) { [s->enc endEncoding]; [s->enc release]; s->enc = nil; }
    hz_reset_locked(s);
    if (!s->cb) return;
    @autoreleasepool {
        if (s->gates) { s->held.push_back(s->cb); s->held_l.push_back(s->cbl); }
        else {
            [s->cb commit];
            g_st_commits.fetch_add(1, std::memory_order_relaxed);
            s->pending.push_back(s->cb);
            s->pending_l.push_back(s->cbl);
        }
    }
    s->cb = nil;
}

static bool cb_time_on() {
    static const bool on = [] {
        const char* e = std::getenv("RADIANCE_METAL_CBTIME");
        return e && *e && *e != '0';
    }();
    return on;
}
static void cb_time_note(const char* who, id<MTLCommandBuffer> cb, uint64_t launches) {
    if (!cb_time_on() || [cb status] != MTLCommandBufferStatusCompleted) return;
    const double s0 = (double)[cb GPUStartTime], s1 = (double)[cb GPUEndTime];
    if (s0 > 0.0 && s1 > s0 && (s1 - s0) > 0.002)
        fprintf(stderr, "metal cb-time: %s gpu_span %.3f ms launches %llu\n", who,
                (s1 - s0) * 1000.0, (unsigned long long)launches);
}

/* Caller holds s->m. Commits the open buffer and waits for every buffer committed so far. */
static int sync_locked(MStream* s) {
    close_cb_locked(s);
    if (!s->held.empty()) {
        for (size_t hi = 0; hi < s->held.size(); ++hi) {
            id<MTLCommandBuffer> cb = s->held[hi];
            [cb commit];
            g_st_commits.fetch_add(1, std::memory_order_relaxed);
            s->pending.push_back(cb);
            s->pending_l.push_back(hi < s->held_l.size() ? s->held_l[hi] : 0);
        }
        s->held.clear();
        s->held_l.clear();
    }
    int rc = RAD_OK;
    for (size_t pi = 0; pi < s->pending.size(); ++pi) {
        id<MTLCommandBuffer> cb = s->pending[pi];
        @autoreleasepool {
            [cb waitUntilCompleted];
            g_st_waits.fetch_add(1, std::memory_order_relaxed);
            cb_time_note("sync", cb, pi < s->pending_l.size() ? s->pending_l[pi] : 0);
            if ([cb status] == MTLCommandBufferStatusError) {
                NSError* err = [cb error];
                const char* why = (err && err.localizedDescription)
                                      ? err.localizedDescription.UTF8String : "unknown";
                device_set_error("Metal command buffer failed: %s", why);
                rc = RAD_E_DEVICE;
            }
        }
        [cb release];
    }
    s->pending.clear();
    s->pending_l.clear();
    return rc;
}

/* Caller holds s->m and has an open command buffer. Ends its compute encoder (if any) and starts a
 * blit encoder on the same buffer; the caller ends it after encoding. */
static id<MTLBlitCommandEncoder> blit_begin_locked(MStream* s) {
    if (s->enc) { [s->enc endEncoding]; [s->enc release]; s->enc = nil; }
    hz_reset_locked(s);
    if (!open_cb_locked(s)) return nil;
    g_st_blit.fetch_add(1, std::memory_order_relaxed);
    return [s->cb blitCommandEncoder];
}

int m_stream_create(RadStream* out, int high_priority) {
    if (!out) return RAD_E_INVAL;
    (void)high_priority;
    id<MTLDevice> d = metal_dev();
    if (!d) { device_set_error("rad_stream_create: no Metal device"); return RAD_E_DEVICE; }
    auto* s = new (std::nothrow) MStream();
    if (!s) { device_set_error("rad_stream_create: out of memory"); return RAD_E_NOMEM; }
    {
        const char* e = std::getenv("RADIANCE_DEC_CONC");
        s->conc = !e ? 1 : (e[0] == '0' && e[1] == 0) ? 0 : (e[0] == '2' && e[1] == 0) ? 2 : 1;
        s->hz_cur.reserve(48);
        s->hz_infl.reserve(512);
    }
    @autoreleasepool {
        s->q = [d newCommandQueue];
    }
    if (!s->q) {
        delete s;
        device_set_error("rad_stream_create: Metal command queue failed");
        return RAD_E_DEVICE;
    }
    *out = (RadStream)s;
    return RAD_OK;
}

void m_stream_destroy(RadStream st) {
    if (!st) return;
    auto* s = (MStream*)st;
    {
        std::lock_guard<std::mutex> lk(s->m);
        (void)sync_locked(s);
    }
    {
        std::lock_guard<std::mutex> lk(g_stream_hooks_mu);
        for (auto fn : g_stream_hooks) fn(st);
    }
    if (s->q) [s->q release];
    delete s;
}

int m_stream_sync(RadStream st) {
    if (!st) {
        device_set_error("rad_stream_sync: null stream");
        return RAD_E_INVAL;
    }
    auto* s = (MStream*)st;
    std::lock_guard<std::mutex> lk(s->m);
    if (s->gates) {
        device_set_error("rad_stream_sync: stream has a closed gate -- a host wait could only end when it opens");
        return RAD_E_STATE;
    }
    return sync_locked(s);
}

int m_event_create(RadEvent* out, unsigned flags) {
    if (!out) return RAD_E_INVAL;
    auto* e = new (std::nothrow) MEvent();
    if (!e) { device_set_error("rad_event_create: out of memory"); return RAD_E_NOMEM; }
    e->host = (flags & RAD_EVENT_HOST_WAIT) != 0;
    *out = (RadEvent)e;
    return RAD_OK;
}

void m_event_destroy(RadEvent ev) {
    if (!ev) return;
    auto* e = (MEvent*)ev;
    std::lock_guard<std::mutex> lk(e->m);
    if (e->cb) { [e->cb release]; e->cb = nil; }
    if (e->shared) { [e->shared release]; e->shared = nil; }
    delete e;
}

/* Caller holds s->m then e->m. Ends the open encoder, signals `e` at the end of the open command
 * buffer, and closes it: the event completes when every submission before this point has. */
static int record_event_locked(MStream* s, MEvent* e) {
    if (s->enc) { [s->enc endEncoding]; [s->enc release]; s->enc = nil; }
    hz_reset_locked(s);
    /* An event with no new work since the last flush sits at the end of the command buffer that
     * already holds that work (behind a closed gate it can still be signalled there); only a
     * stream with nothing closed opens a signal-only buffer. */
    id<MTLCommandBuffer> target = s->cb;
    const bool reuse_held = !target && s->gates && !s->held.empty();
    if (reuse_held) target = s->held.back();
    if (!target) {
        if (!open_cb_locked(s)) return RAD_E_DEVICE;
        target = s->cb;
    }
    if (!e->shared) {
        @autoreleasepool { e->shared = [metal_dev() newSharedEvent]; }
        if (!e->shared) { device_set_error("rad_event_record: no Metal shared event"); return RAD_E_DEVICE; }
    }
    const uint64_t v = ++e->value;
    g_st_evrec.fetch_add(1, std::memory_order_relaxed);
    [target encodeSignalEvent:e->shared value:v];
    id<MTLCommandBuffer> keep = [target retain];
    if (!reuse_held && s->cb) {
        @autoreleasepool {
            if (s->gates) { s->held.push_back(s->cb); s->held_l.push_back(s->cbl); }
            else {
                [s->cb commit];
                g_st_commits.fetch_add(1, std::memory_order_relaxed);
                s->pending.push_back(s->cb);
                s->pending_l.push_back(s->cbl);
            }
        }
        s->cb = nil;
    }
    if (e->cb) [e->cb release];
    e->cb = keep;
    ++e->recorded;
    e->stamp = Clock::now();
    return RAD_OK;
}

int m_event_record(RadEvent ev, RadStream st) {
    if (!ev || !st) {
        device_set_error("rad_event_record: null %s", ev ? "stream" : "event");
        return RAD_E_INVAL;
    }
    auto* s = (MStream*)st;
    auto* e = (MEvent*)ev;
    std::lock_guard<std::mutex> lk(s->m);
    std::lock_guard<std::mutex> elk(e->m);
    return record_event_locked(s, e);
}

int m_event_wait(RadStream st, RadEvent ev) {
    if (!ev || !st) {
        device_set_error("rad_event_wait: null %s", ev ? "stream" : "event");
        return RAD_E_INVAL;
    }
    auto* s = (MStream*)st;
    auto* e = (MEvent*)ev;
    std::lock_guard<std::mutex> lk(s->m);
    std::lock_guard<std::mutex> elk(e->m);
    const uint64_t want = e->value;
    id<MTLSharedEvent> sh = e->shared;
    if (want == 0 || !sh) return RAD_OK;   /* recorded on nothing yet */
    if (!open_cb_locked(s)) return RAD_E_DEVICE;
    if (s->enc) { [s->enc endEncoding]; [s->enc release]; s->enc = nil; }
    hz_reset_locked(s);
    g_st_evwait.fetch_add(1, std::memory_order_relaxed);
    [s->cb encodeWaitForEvent:sh value:want];
    return RAD_OK;
}

int m_event_query(RadEvent ev) {
    if (!ev) return RAD_E_INVAL;
    auto* e = (MEvent*)ev;
    std::lock_guard<std::mutex> lk(e->m);
    if (e->recorded == 0 || e->value == 0 || !e->shared) return 1;
    @autoreleasepool {
        if (e->cb && [e->cb status] == MTLCommandBufferStatusError) {
            NSError* err = [e->cb error];
            const char* why = (err && err.localizedDescription)
                                  ? err.localizedDescription.UTF8String : "unknown";
            device_set_error("Metal event command buffer failed: %s", why);
            return RAD_E_DEVICE;
        }
        return e->shared.signaledValue >= e->value ? 1 : 0;
    }
}

int m_event_sync(RadEvent ev) {
    if (!ev) return RAD_E_INVAL;
    auto* e = (MEvent*)ev;
    if (!e->host) {
        device_set_error("rad_event_sync: the event was made without RAD_EVENT_HOST_WAIT");
        return RAD_E_INVAL;
    }
    std::lock_guard<std::mutex> lk(e->m);
    if (!e->cb) return RAD_OK;
    @autoreleasepool {
        [e->cb waitUntilCompleted];
        g_st_waits.fetch_add(1, std::memory_order_relaxed);
        cb_time_note("event", e->cb, 0);
        if ([e->cb status] == MTLCommandBufferStatusError) {
            NSError* err = [e->cb error];
            const char* why = (err && err.localizedDescription)
                                  ? err.localizedDescription.UTF8String : "unknown";
            device_set_error("Metal event command buffer failed: %s", why);
            return RAD_E_DEVICE;
        }
    }
    return RAD_OK;
}

static int event_stamp(MEvent* e, double* gpu_end, bool* have_gpu, Clock::time_point* host) {
    std::lock_guard<std::mutex> lk(e->m);
    if (e->recorded == 0) return RAD_E_STATE;
    *host = e->stamp;
    *have_gpu = false;
    if (e->cb && [e->cb status] == MTLCommandBufferStatusCompleted) {
        const double g = (double)[e->cb GPUEndTime];
        if (g > 0.0) { *gpu_end = g; *have_gpu = true; }
    }
    return RAD_OK;
}

int m_event_elapsed_ms(RadEvent a, RadEvent b, float* out) {
    if (!a || !b || !out) return RAD_E_INVAL;
    double ga = 0.0, gb = 0.0;
    bool have_a = false, have_b = false;
    Clock::time_point ta, tb;
    const int ra = event_stamp((MEvent*)a, &ga, &have_a, &ta);
    if (ra < 0) return ra;
    const int rb = event_stamp((MEvent*)b, &gb, &have_b, &tb);
    if (rb < 0) return rb;
    if (have_a && have_b) *out = (float)((gb - ga) * 1000.0);   /* GPU completion times, in ms */
    else *out = std::chrono::duration<float, std::milli>(tb - ta).count();
    return RAD_OK;
}

void m_host_wrote(void) {}   /* shared storage is coherent; Ctx::host_join orders the reads/writes */

/* ------------------------------------------------------------------ transfers */

/* Blits share the stream's open command buffer: encoding them as encoders in the same command
 * buffer orders them against the pending dispatches. A copy whose bytes are not in registered
 * buffers (or not 4-byte aligned) stays on the CPU and first waits the stream down, so no GPU work
 * is still reading or writing the memory it touches. */

int m_memcpy_async(void* dst, const void* src, int64_t bytes, RadStream st) {
    RAD_TRY(check_stream(st, "rad_memcpy_async"));
    if (bytes == 0) return RAD_OK;
    if (!dst || !src || bytes < 0) {
        device_set_error("rad_memcpy_async(%p <- %p, %lld): invalid argument",
                         dst, src, (long long)bytes);
        return RAD_E_INVAL;
    }
    auto* s = (MStream*)st;
    std::lock_guard<std::mutex> lk(s->m);
    id<MTLBuffer> sb = nil, db = nil;
    NSUInteger so = 0, dof = 0;
    const bool sspan = span_of(src, bytes, &sb, &so);
    const bool dspan = span_of(dst, bytes, &db, &dof);
    if (sspan && dspan && sb != db && (((uintptr_t)so | (uintptr_t)dof | (uintptr_t)bytes) & 3) == 0) {
        bool ok = false;
        @autoreleasepool {
            id<MTLBlitCommandEncoder> enc = blit_begin_locked(s);
            if (enc) {
                [enc copyFromBuffer:sb sourceOffset:so toBuffer:db destinationOffset:dof
                               size:(NSUInteger)bytes];
                [enc endEncoding];
                ok = true;
            }
        }
        if (ok) return RAD_OK;
        device_set_error("rad_memcpy_async: Metal blit copy failed");
        return RAD_E_DEVICE;
    }
    if (sspan || dspan) RAD_TRY(sync_locked(s));
    /* Shared storage is coherent host memory: a copy elsewhere in unified memory is plain.
     * A GPU address (a weight table pointer) names the same bytes as its buffer's contents. */
    const void* sp = sspan ? (const char*)[sb contents] + so : src;
    void*       dp = dspan ? (char*)[db contents] + dof : dst;
    std::memcpy(dp, sp, (size_t)bytes);
    return RAD_OK;
}

int m_memcpy_2d_async(void* dst, int64_t dpitch, const void* src, int64_t spitch,
                      int64_t width, int64_t height, RadStream st) {
    RAD_TRY(check_stream(st, "rad_memcpy_2d_async"));
    if (width == 0 || height == 0) return RAD_OK;
    if (!dst || !src || width < 0 || height < 0 || dpitch < width || spitch < width) {
        device_set_error("rad_memcpy_2d_async: w=%lld h=%lld dpitch=%lld spitch=%lld "
                         "-- a pitch shorter than the row is a caller bug",
                         (long long)width, (long long)height,
                         (long long)dpitch, (long long)spitch);
        return RAD_E_INVAL;
    }
    auto* s = (MStream*)st;
    std::lock_guard<std::mutex> lk(s->m);
    id<MTLBuffer> sb = nil, db = nil;
    NSUInteger so = 0, dof = 0;
    const int64_t se = (height - 1) * spitch + width;
    const int64_t de = (height - 1) * dpitch + width;
    const bool sspan = span_of(src, se, &sb, &so);
    const bool dspan = span_of(dst, de, &db, &dof);
    if (sspan && dspan &&
        (((uintptr_t)so | (uintptr_t)dof | (uintptr_t)width | (uintptr_t)spitch |
          (uintptr_t)dpitch) & 3) == 0) {
        bool ok = false;
        @autoreleasepool {
            id<MTLBlitCommandEncoder> enc = blit_begin_locked(s);
            if (enc) {
                for (int64_t r = 0; r < height; ++r)
                    [enc copyFromBuffer:sb sourceOffset:so + (NSUInteger)(r * spitch)
                               toBuffer:db destinationOffset:dof + (NSUInteger)(r * dpitch)
                                   size:(NSUInteger)width];
                [enc endEncoding];
                ok = true;
            }
        }
        if (ok) return RAD_OK;
        device_set_error("rad_memcpy_2d_async: Metal blit copy failed");
        return RAD_E_DEVICE;
    }
    if (sspan || dspan) RAD_TRY(sync_locked(s));
    const char* sp = sspan ? (const char*)[sb contents] + so : (const char*)src;
    char*       dp = dspan ? (char*)[db contents] + dof : (char*)dst;
    for (int64_t r = 0; r < height; ++r)
        std::memcpy(dp + r * dpitch, sp + r * spitch, (size_t)width);
    return RAD_OK;
}

int m_memset_async(void* dst, int value, int64_t bytes, RadStream st) {
    RAD_TRY(check_stream(st, "rad_memset_async"));
    if (bytes == 0) return RAD_OK;
    if (!dst || bytes < 0) {
        device_set_error("rad_memset_async(%p, %lld): invalid argument", dst, (long long)bytes);
        return RAD_E_INVAL;
    }
    const uint8_t v = (uint8_t)(value & 0xff);
    auto* s = (MStream*)st;
    std::lock_guard<std::mutex> lk(s->m);
    id<MTLBuffer> db = nil;
    NSUInteger off = 0;
    const bool span = span_of(dst, bytes, &db, &off);
    if (span && (((uintptr_t)off | (uintptr_t)bytes) & 3) == 0) {
        bool ok = false;
        @autoreleasepool {
            id<MTLBlitCommandEncoder> enc = blit_begin_locked(s);
            if (enc) {
                [enc fillBuffer:db range:NSMakeRange(off, (NSUInteger)bytes) value:v];
                [enc endEncoding];
                ok = true;
            }
        }
        if (ok) return RAD_OK;
        device_set_error("rad_memset_async: Metal blit fill failed");
        return RAD_E_DEVICE;
    }
    if (span) RAD_TRY(sync_locked(s));
    void* dp = span ? (char*)[db contents] + off : dst;
    std::memset(dp, v, (size_t)bytes);
    return RAD_OK;
}

int m_memcpy_ranges_async(void* dst, const void* src, int64_t prefix, const RadCopyRange* ranges,
                          int n, RadStream st) {
    RAD_TRY(check_stream(st, "rad_memcpy_ranges_async"));
    if (!dst || !src || prefix < 0 || (prefix & 15) || n < 0 || (n > 0 && !ranges)) {
        device_set_error("rad_memcpy_ranges_async(%p <- %p, prefix %lld (a multiple of 16), %d "
                         "ranges): invalid argument", dst, src, (long long)prefix, n);
        return RAD_E_INVAL;
    }
    if (prefix == 0 && n == 0) return RAD_OK;
    if (((uintptr_t)dst | (uintptr_t)src) & 15) {
        device_set_error("rad_memcpy_ranges_async(%p <- %p): both bases must be 16-byte aligned",
                         dst, src);
        return RAD_E_UNSUPPORTED;
    }
    auto* s = (MStream*)st;
    std::lock_guard<std::mutex> lk(s->m);
    int64_t extent = prefix;
    bool aligned = true;
    for (int i = 0; i < n; ++i) {
        if (ranges[i].src + ranges[i].bytes > extent) extent = ranges[i].src + ranges[i].bytes;
        if (ranges[i].dst + ranges[i].bytes > extent) extent = ranges[i].dst + ranges[i].bytes;
        aligned = aligned && (((uintptr_t)ranges[i].src | (uintptr_t)ranges[i].dst |
                               (uintptr_t)ranges[i].bytes) & 3) == 0;
    }
    id<MTLBuffer> sb = nil, db = nil;
    NSUInteger so = 0, dof = 0;
    const bool sspan = extent > 0 && span_of(src, extent, &sb, &so);
    const bool dspan = extent > 0 && span_of(dst, extent, &db, &dof);
    if (sspan && dspan && aligned &&
        (((uintptr_t)so | (uintptr_t)dof | (uintptr_t)prefix) & 3) == 0) {
        bool ok = false;
        @autoreleasepool {
            id<MTLBlitCommandEncoder> enc = blit_begin_locked(s);
            if (enc) {
                if (prefix > 0)
                    [enc copyFromBuffer:sb sourceOffset:so toBuffer:db destinationOffset:dof
                                   size:(NSUInteger)prefix];
                for (int i = 0; i < n; ++i)
                    [enc copyFromBuffer:sb sourceOffset:so + (NSUInteger)ranges[i].src
                               toBuffer:db destinationOffset:dof + (NSUInteger)ranges[i].dst
                                   size:(NSUInteger)ranges[i].bytes];
                [enc endEncoding];
                ok = true;
            }
        }
        if (ok) return RAD_OK;
        device_set_error("rad_memcpy_ranges_async: Metal blit copy failed");
        return RAD_E_DEVICE;
    }
    if (sspan || dspan) RAD_TRY(sync_locked(s));
    const char* sp = sspan ? (const char*)[sb contents] + so : (const char*)src;
    char*       dp = dspan ? (char*)[db contents] + dof : (char*)dst;
    if (prefix > 0) std::memcpy(dp, sp, (size_t)prefix);
    for (int i = 0; i < n; ++i)
        std::memcpy(dp + ranges[i].dst, sp + ranges[i].src, (size_t)ranges[i].bytes);
    return RAD_OK;
}

int m_memcpy_list_async(const RadCopySeg* segs, int n, unsigned, RadStream st) {
    RAD_TRY(check_stream(st, "rad_memcpy_list_async"));
    if (n < 0 || (n > 0 && !segs)) {
        device_set_error("rad_memcpy_list_async: %d segments at %p", n, (const void*)segs);
        return RAD_E_INVAL;
    }
    for (int i = 0; i < n; ++i)
        RAD_TRY(m_memcpy_async(segs[i].dst, segs[i].src, segs[i].bytes, st));
    return RAD_OK;
}

/* ------------------------------------------------------------------ elastic memory (mmap) */

/* Ordinary shared-storage MTLBuffers already are the device allocations on unified memory; a
 * separate mmap reserve would leave the engine's pointers outside every Metal buffer, where
 * kernels could not bind them. Report granularity 0 so VMem::supported() is false. */
int64_t m_vmem_granularity(void) { return 0; }

void* m_vmem_reserve(int64_t bytes, int64_t align) {
    if (bytes <= 0) return nullptr;
    if (align < kVmemGranule) align = kVmemGranule;
    const size_t raw_len = (size_t)(bytes + align);
    void* raw = ::mmap(nullptr, raw_len, PROT_NONE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (raw == MAP_FAILED) {
        device_set_error("vmem_reserve(%lld): mmap failed", (long long)bytes);
        return nullptr;
    }
    char* base = (char*)align_up((int64_t)(uintptr_t)raw, align);
    const size_t head = (size_t)(base - (char*)raw);
    if (head) ::munmap(raw, head);
    const size_t tail = raw_len - head - (size_t)bytes;
    if (tail) ::munmap(base + bytes, tail);
    return base;
}

void m_vmem_release(void* base, int64_t bytes) {
    if (!base || bytes <= 0) return;
    ::munmap(base, (size_t)bytes);
}

int m_vmem_commit(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0 || (uintptr_t)addr > UINTPTR_MAX - (uintptr_t)bytes) return RAD_E_INVAL;
    void* p = ::mmap(addr, (size_t)bytes, PROT_READ | PROT_WRITE,
                     MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != addr) {
        device_set_error("vmem_commit(%p, %lld): mmap failed", addr, (long long)bytes);
        return RAD_E_NOMEM;
    }
    g_used.fetch_add(bytes, std::memory_order_relaxed);
    return RAD_OK;
}

int m_vmem_commit_units(void* addr, int64_t bytes, int64_t unit) {
    if (unit <= 0 || bytes % unit) return RAD_E_INVAL;
    return m_vmem_commit(addr, bytes);
}

int m_vmem_decommit(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0 || (uintptr_t)addr > UINTPTR_MAX - (uintptr_t)bytes) return RAD_E_INVAL;
    void* p = ::mmap(addr, (size_t)bytes, PROT_NONE,
                     MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p != addr) {
        device_set_error("vmem_decommit(%p, %lld): mmap failed", addr, (long long)bytes);
        return RAD_E_INVAL;
    }
    g_used.fetch_sub(bytes, std::memory_order_relaxed);
    return RAD_OK;
}

int m_vmem_protect(void* addr, int64_t bytes) {
    if (!addr || bytes <= 0) return RAD_E_INVAL;
    if (::mprotect(addr, (size_t)bytes, PROT_READ | PROT_WRITE) != 0) {
        device_set_error("vmem_protect(%p, %lld): mprotect failed", addr, (long long)bytes);
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ gates */

struct MGate { RadStream s; };

int m_stream_gate(RadStream st, void** out) {
    RAD_TRY(check_stream(st, "rad_stream_gate"));
    if (!out) return RAD_E_INVAL;
    auto* s = (MStream*)st;
    auto* g = new (std::nothrow) MGate{st};
    if (!g) { device_set_error("rad_stream_gate: out of memory"); return RAD_E_NOMEM; }
    std::lock_guard<std::mutex> lk(s->m);
    close_cb_locked(s);   /* work ahead of the gate runs as usual */
    g_st_gates.fetch_add(1, std::memory_order_relaxed);
    ++s->gates;
    *out = g;
    return RAD_OK;
}

int m_gate_open(void* p) {
    if (!p) return RAD_E_INVAL;
    auto* g = (MGate*)p;
    auto* s = (MStream*)g->s;
    {
        std::lock_guard<std::mutex> lk(s->m);
        if (s->gates > 0) --s->gates;
        if (s->gates == 0) {
            for (size_t hi = 0; hi < s->held.size(); ++hi) {
                id<MTLCommandBuffer> cb = s->held[hi];
                [cb commit];
                g_st_commits.fetch_add(1, std::memory_order_relaxed);
                s->pending.push_back(cb);
                s->pending_l.push_back(hi < s->held_l.size() ? s->held_l[hi] : 0);
            }
            s->held.clear();
            s->held_l.clear();
        }
    }
    delete g;
    return RAD_OK;
}

int64_t m_gate_room(RadStream st) {
    return st ? 1024 : 0;
}

/* ------------------------------------------------------------------ observation */

int m_vram_used(int device, int64_t* out) {
    if (!out || device != 0 || !metal_dev()) return RAD_E_INVAL;
    *out = g_ram_base + g_used.load(std::memory_order_relaxed);
    return RAD_OK;
}

const DeviceBackend g_metal = {
    .name             = "metal",
    .count            = m_count,
    .set              = m_set,
    .props            = m_props,
    .enable_peer      = m_enable_peer,
    .alloc            = m_alloc,
    .free             = m_free,
    .host_ptr         = m_host_ptr,
    .device_ptr       = m_device_ptr,
    .stream_create    = m_stream_create,
    .stream_destroy   = m_stream_destroy,
    .stream_sync      = m_stream_sync,
    .event_create     = m_event_create,
    .event_destroy    = m_event_destroy,
    .event_record     = m_event_record,
    .event_wait       = m_event_wait,
    .event_query      = m_event_query,
    .event_sync       = m_event_sync,
    .event_elapsed_ms = m_event_elapsed_ms,
    .host_wrote       = m_host_wrote,
    .memcpy_async     = m_memcpy_async,
    .memcpy_2d_async  = m_memcpy_2d_async,
    .memset_async     = m_memset_async,
    .memcpy_ranges_async = m_memcpy_ranges_async,
    .memcpy_list_async   = m_memcpy_list_async,
    .vmem_granularity = m_vmem_granularity,
    .vmem_reserve     = m_vmem_reserve,
    .vmem_release     = m_vmem_release,
    .vmem_commit      = m_vmem_commit,
    .vmem_decommit    = m_vmem_decommit,
    .vmem_protect     = m_vmem_protect,
    .vram_used        = m_vram_used,
    .stream_gate      = m_stream_gate,
    .gate_open        = m_gate_open,
    .gate_room        = m_gate_room,
    .vmem_commit_units = m_vmem_commit_units,
    .stored_ptr       = m_stored_ptr,
    .op_hazard        = metal_op_hazard,
};

}  /* namespace */

const DeviceBackend* metal_backend(void) { return &g_metal; }

}  /* namespace rad */

extern "C" void* rad_metal_device(void) { return (__bridge void*)rad::metal_dev(); }

/* One 4-byte blit per large buffer after load: the first command that binds a shared MTLBuffer
 * pays the driver's setup for the whole buffer on the host, not in the kernel (slice 87 probes:
 * 32 GiB 331 ms, 64 GiB 695 ms, 128 GiB 1.24 s; GPU event time 0.02 ms). */
extern "C" void rad_metal_prefault_all(void) {
    @autoreleasepool {
        id<MTLDevice> d = rad::metal_dev();
        if (!d) return;
        std::vector<id<MTLBuffer>> bufs;
        {
            std::lock_guard<std::mutex> lk(rad::g_alloc_mu);
            for (const auto& e : rad::g_allocs)
                if (e.second.bytes >= (16ll << 20)) bufs.push_back(e.second.buf);
        }
        if (bufs.empty()) return;
        const auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandQueue> q = [d newCommandQueue];
        id<MTLBuffer> tmp = [d newBufferWithLength:(NSUInteger)rad::kAlign
                                          options:MTLResourceStorageModeShared];
        if (!q || !tmp) { [tmp release]; [q release]; return; }
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        for (id<MTLBuffer> b : bufs)
            [bl copyFromBuffer:b sourceOffset:0 toBuffer:tmp destinationOffset:0 size:4];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            NSError* e = [cb error];
            RAD_WARN("metal prefault: %s", e ? [[e localizedDescription] UTF8String] : "failed");
        }
        RAD_INFO("metal prefault: %zu buffer(s) >= 16 MiB first-touched in %.1f ms",
                 bufs.size(), ms);
        [tmp release];
        [q release];
    }
}

extern "C" void* rad_metal_queue(RadStream stream) {
    return stream ? (__bridge void*)((rad::MStream*)stream)->q : nullptr;
}

extern "C" int rad_metal_span(const void* p, int64_t bytes, void** buffer, int64_t* offset) {
    id<MTLBuffer> buf = nil;
    NSUInteger off = 0;
    if (!rad::span_of(p, bytes, &buf, &off)) return 0;
    if (buffer) *buffer = (__bridge void*)buf;
    if (offset) *offset = (int64_t)off;
    return 1;
}

extern "C" void* rad_metal_encoder(RadStream stream) {
    if (!stream) return nullptr;
    auto* s = (rad::MStream*)stream;
    std::lock_guard<std::mutex> lk(s->m);
    id<MTLComputeCommandEncoder> enc = rad::dispatch_begin_locked(s);
    return (__bridge void*)enc;
}

extern "C" int rad_metal_flush(RadStream stream) {
    if (!stream) return RAD_E_INVAL;
    auto* s = (rad::MStream*)stream;
    std::lock_guard<std::mutex> lk(s->m);
    rad::close_cb_locked(s);
    return RAD_OK;
}

extern "C" int rad_metal_dispatch(RadStream stream, void* pipeline, void* const* buffers,
                                  const int64_t* offsets, int n_buffers, const void* args,
                                  size_t args_size, uint32_t grid_x, uint32_t grid_y,
                                  uint32_t threadgroup, int threadgroups) {
    if (!stream || !pipeline || n_buffers < 0 || (n_buffers > 0 && (!buffers || !offsets)) ||
        (args_size > 0 && !args)) {
        rad::device_set_error("rad_metal_dispatch: invalid argument");
        return RAD_E_INVAL;
    }
    auto* s = (rad::MStream*)stream;
    std::lock_guard<std::mutex> lk(s->m);
    id<MTLComputeCommandEncoder> enc = rad::dispatch_begin_locked(s);
    if (!enc) return RAD_E_DEVICE;
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = (__bridge id<MTLComputePipelineState>)pipeline;
        [enc setComputePipelineState:pipe];
        for (int i = 0; i < n_buffers; ++i)
            [enc setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:(NSUInteger)offsets[i]
                    atIndex:(NSUInteger)i];
        if (args_size) [enc setBytes:args length:args_size atIndex:(NSUInteger)n_buffers];
        MTLSize g = MTLSizeMake((NSUInteger)grid_x, (NSUInteger)grid_y, 1);
        MTLSize t = MTLSizeMake((NSUInteger)threadgroup, 1, 1);
        if (threadgroups) [enc dispatchThreadgroups:g threadsPerThreadgroup:t];
        else [enc dispatchThreads:g threadsPerThreadgroup:t];
    }
    ++s->cbl;
    rad::g_launches.fetch_add(1, std::memory_order_relaxed);
    return RAD_OK;
}

extern "C" uint64_t rad_metal_launches(void) {
    return rad::g_launches.load(std::memory_order_relaxed);
}

extern "C" void rad_metal_stats(RadMetalStats* out) {
    if (!out) return;
    out->command_buffers  = rad::g_st_cb.load(std::memory_order_relaxed);
    out->commits          = rad::g_st_commits.load(std::memory_order_relaxed);
    out->compute_encoders = rad::g_st_enc.load(std::memory_order_relaxed);
    out->blit_encoders    = rad::g_st_blit.load(std::memory_order_relaxed);
    out->event_records    = rad::g_st_evrec.load(std::memory_order_relaxed);
    out->event_waits      = rad::g_st_evwait.load(std::memory_order_relaxed);
    out->cb_waits         = rad::g_st_waits.load(std::memory_order_relaxed);
    out->gates            = rad::g_st_gates.load(std::memory_order_relaxed);
    out->barriers         = rad::g_st_barriers.load(std::memory_order_relaxed);
}

extern "C" void rad_metal_op_range(RadStream stream, const void* p, int64_t bytes, int wr) {
    if (!stream) return;
    auto* s = (rad::MStream*)stream;
    std::lock_guard<std::mutex> lk(s->m);
    rad::metal_op_range_locked(s, p, bytes, wr);
}

extern "C" void rad_metal_on_stream_destroy(void (*fn)(RadStream)) {
    if (!fn) return;
    std::lock_guard<std::mutex> lk(rad::g_stream_hooks_mu);
    rad::g_stream_hooks.push_back(fn);
}

#endif  /* RAD_WITH_METAL */
