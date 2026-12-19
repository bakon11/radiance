/* metal.cpp -- the Metal device backend (Apple Silicon, unified memory).
 *
 * Compiled as Objective-C++ only on APPLE with RAD_WITH_METAL; elsewhere the guard leaves an
 * empty translation unit. Allocations are shared-storage MTLBuffers: one address space, so the
 * host pointer is the device pointer and the vram ledger is the machine's RAM. Copies and fills
 * that land inside registered buffers go through a per-stream command queue; everything else
 * falls back to CPU memory, which is coherent because the storage is shared. Streams are
 * synchronous (no command buffer left in flight), so a sync is already satisfied and events
 * complete at record time.
 */
#include "metal.h"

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

struct MStream {
    id<MTLCommandQueue> q = nil;
    std::mutex          m;        /* serialises command submission on this stream */
};

struct MEvent {
    std::mutex          m;
    bool                host = false;   /* RAD_EVENT_HOST_WAIT */
    uint64_t            recorded = 0;
    Clock::time_point   stamp{};
};

int check_stream(RadStream s, const char* who) {
    if (s) return RAD_OK;
    device_set_error("%s: null stream -- radiance does not use the default stream, "
                     "create one with rad_stream_create", who);
    return RAD_E_INVAL;
}

int m_stream_create(RadStream* out, int high_priority) {
    if (!out) return RAD_E_INVAL;
    (void)high_priority;
    id<MTLDevice> d = metal_dev();
    if (!d) { device_set_error("rad_stream_create: no Metal device"); return RAD_E_DEVICE; }
    auto* s = new (std::nothrow) MStream();
    if (!s) { device_set_error("rad_stream_create: out of memory"); return RAD_E_NOMEM; }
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
    return RAD_OK;   /* every submission already waited for its command buffer */
}

int m_event_create(RadEvent* out, unsigned flags) {
    if (!out) return RAD_E_INVAL;
    auto* e = new (std::nothrow) MEvent();
    if (!e) { device_set_error("rad_event_create: out of memory"); return RAD_E_NOMEM; }
    e->host = (flags & RAD_EVENT_HOST_WAIT) != 0;
    *out = (RadEvent)e;
    return RAD_OK;
}

void m_event_destroy(RadEvent ev) { if (ev) delete (MEvent*)ev; }

int m_event_record(RadEvent ev, RadStream st) {
    if (!ev || !st) {
        device_set_error("rad_event_record: null %s", ev ? "stream" : "event");
        return RAD_E_INVAL;
    }
    auto* e = (MEvent*)ev;
    std::lock_guard<std::mutex> lk(e->m);
    ++e->recorded;
    e->stamp = Clock::now();   /* stream is synchronous: the record completes at once */
    return RAD_OK;
}

int m_event_wait(RadStream st, RadEvent ev) {
    if (!ev || !st) {
        device_set_error("rad_event_wait: null %s", ev ? "stream" : "event");
        return RAD_E_INVAL;
    }
    return RAD_OK;   /* ordering is already satisfied; every earlier submission completed */
}

int m_event_query(RadEvent ev) {
    if (!ev) return RAD_E_INVAL;
    /* A recorded event has already completed: streams do not leave work in flight. */
    return 1;
}

int m_event_sync(RadEvent ev) {
    if (!ev) return RAD_E_INVAL;
    auto* e = (MEvent*)ev;
    if (!e->host) {
        device_set_error("rad_event_sync: the event was made without RAD_EVENT_HOST_WAIT");
        return RAD_E_INVAL;
    }
    return RAD_OK;
}

int m_event_elapsed_ms(RadEvent a, RadEvent b, float* out) {
    if (!a || !b || !out) return RAD_E_INVAL;
    auto stamp = [](RadEvent ev, Clock::time_point* t) {
        auto* e = (MEvent*)ev;
        std::lock_guard<std::mutex> lk(e->m);
        if (e->recorded == 0) return false;
        *t = e->stamp;
        return true;
    };
    Clock::time_point ta, tb;
    if (!stamp(a, &ta) || !stamp(b, &tb)) return RAD_E_STATE;
    *out = std::chrono::duration<float, std::milli>(tb - ta).count();
    return RAD_OK;
}

void m_host_wrote(void) {}

/* ------------------------------------------------------------------ transfers */

/* A command queue is shared per stream; the caller holds s->m. Returns false on a command
 * error, leaving the bytes in the shared storage only at CPU fallback's mercy. */
bool blit_copy(MStream* s, id<MTLBuffer> src, NSUInteger so, id<MTLBuffer> dst,
               NSUInteger dof, NSUInteger n) {
    bool ok = false;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [s->q commandBuffer];
        if (!cb) return false;
        id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
        if (!enc) return false;
        [enc copyFromBuffer:src sourceOffset:so toBuffer:dst destinationOffset:dof size:n];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ok = [cb status] != MTLCommandBufferStatusError;
    }
    return ok;
}

bool blit_fill(MStream* s, id<MTLBuffer> buf, NSUInteger off, NSUInteger n, uint8_t value) {
    bool ok = false;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [s->q commandBuffer];
        if (!cb) return false;
        id<MTLBlitCommandEncoder> enc = [cb blitCommandEncoder];
        if (!enc) return false;
        [enc fillBuffer:buf range:NSMakeRange(off, n) value:value];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        ok = [cb status] != MTLCommandBufferStatusError;
    }
    return ok;
}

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
    const bool both = sspan && dspan;
    if (both && sb != db && (((uintptr_t)so | (uintptr_t)dof | (uintptr_t)bytes) & 3) == 0) {
        if (blit_copy(s, sb, so, db, dof, (NSUInteger)bytes)) return RAD_OK;
        device_set_error("rad_memcpy_async: Metal blit copy failed");
        return RAD_E_DEVICE;
    }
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
    for (int64_t r = 0; r < height; ++r)
        std::memcpy((uint8_t*)dst + r * dpitch, (const uint8_t*)src + r * spitch, (size_t)width);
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
    if (span_of(dst, bytes, &db, &off) && (((uintptr_t)off | (uintptr_t)bytes) & 3) == 0) {
        if (blit_fill(s, db, off, (NSUInteger)bytes, v)) return RAD_OK;
        device_set_error("rad_memset_async: Metal blit fill failed");
        return RAD_E_DEVICE;
    }
    std::memset(dst, v, (size_t)bytes);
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
    std::memcpy(dst, src, (size_t)prefix);
    for (int i = 0; i < n; ++i)
        std::memcpy((uint8_t*)dst + ranges[i].dst, (const uint8_t*)src + ranges[i].src,
                    (size_t)ranges[i].bytes);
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

struct MGate {};

int m_stream_gate(RadStream st, void** out) {
    RAD_TRY(check_stream(st, "rad_stream_gate"));
    if (!out) return RAD_E_INVAL;
    // shortcut: streams are synchronous, so a gate is a no-op handle; upgrade when submissions queue asynchronously
    auto* g = new (std::nothrow) MGate();
    if (!g) { device_set_error("rad_stream_gate: out of memory"); return RAD_E_NOMEM; }
    *out = g;
    return RAD_OK;
}

int m_gate_open(void* p) {
    if (!p) return RAD_E_INVAL;
    delete (MGate*)p;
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
};

}  /* namespace */

const DeviceBackend* metal_backend(void) { return &g_metal; }

}  /* namespace rad */

extern "C" void* rad_metal_device(void) { return (__bridge void*)rad::metal_dev(); }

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

#endif  /* RAD_WITH_METAL */
