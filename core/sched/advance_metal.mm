/* advance_metal.mm -- the advance kernel on Metal (unified memory): one thread per row in the
 * stream's open encoder, instead of the host stream sync + row loop of advance.cpp. Runs the modes
 * a DSpark block drafter issues per step (ACCEPT, TRUNK, BLOCK, BTAKE); the other modes and the
 * tree/CAST forms fall back to the host path. Semantics mirror advance_impl.h's adv_row.
 *
 * The engine's arrays are host-addressable unified memory inside Metal allocations, so each is
 * bound as its MTLBuffer plus byte offset and the batch offsets (into the rank's slab) are passed
 * as scalars, as on the HIP kernel where the slab is one device allocation.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "advance_impl.h"
#include "rad_metal.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

struct MAdvArgs {
    long mode, round, n_seq, n_groups;
    long tok_off, pos_off, ctx_off, acc_off, out_off, arow_off, sid_off, cu_off, q_off, row_off;
    long row_pitch, grp_off, rope_off, rope_pitch, src_pitch, n_eog, parent_off, shared_kv, rot_shift;
    long st_stride;
    long st_ctx, st_nacc, st_head, st_acc, st_hrow, st_ntree, st_npath, st_tok, st_path;
};

static const char* const kAdvanceMslSource = R"RADMSL(
#include <metal_stdlib>
using namespace metal;

/* AdvanceArgs' scalar fields, all 64-bit so the layout is padding-free on both sides. */
struct MAdvArgs {
    long mode, round, n_seq, n_groups;
    long tok_off, pos_off, ctx_off, acc_off, out_off, arow_off, sid_off, cu_off, q_off, row_off;
    long row_pitch, grp_off, rope_off, rope_pitch, src_pitch, n_eog, parent_off, shared_kv, rot_shift;
    long st_stride;
    long st_ctx, st_nacc, st_head, st_acc, st_hrow, st_ntree, st_npath, st_tok, st_path;
};

struct MAdvGroup {
    int block_size, paged, pitch, pad;
    long slot_off, used_off, bt_off, first_off;
    int ring, ring_blocks;
    long rpos_off, tlen_off;
};

static inline device int* i32_at(device char* slab, long off) {
    return (device int*)(slab + off);
}
static inline device const int* ci32_at(device const char* slab, long off) {
    return (device const int*)(slab + off);
}
static inline device int* st_i32(device char* sp, long off) {
    return (device int*)(sp + off);
}

static inline int is_eog(device const int* eog, int n_eog, int t) {
    int lo = 0, hi = n_eog;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (eog[mid] < t) lo = mid + 1; else hi = mid;
    }
    return lo < n_eog && eog[lo] == t;
}

static inline int adv_slot(device const char* slab, const MAdvGroup& e, int i, int p) {
    const int first = ci32_at(slab, e.first_off)[i];
    const device int* bt = ci32_at(slab, e.bt_off) + (long)i * e.pitch;
    int bi = (p - first) / e.block_size;
    if (e.ring && e.ring_blocks > 0 && ci32_at(slab, e.tlen_off)[i] > 0) {
        const int rpos = ci32_at(slab, e.rpos_off)[i];
        if (p >= rpos) bi = rpos / e.block_size + ((p - rpos) / e.block_size) % e.ring_blocks;
    }
    return (p >= first && bi >= 0 && bi < e.pitch && bt[bi] >= 0)
               ? bt[bi] * e.block_size + p % e.block_size : -1;
}

static inline void adv_groups(device char* slab, constant MAdvArgs& a, int i, int k, int base, int n) {
    const device MAdvGroup* G = (const device MAdvGroup*)(slab + a.grp_off);
    const device int* pos = ci32_at(slab, a.pos_off);
    for (int g = 0; g < (int)a.n_groups; ++g) {
        const MAdvGroup e = G[g];
        const int first = ci32_at(slab, e.first_off)[i];
        const int tlen = e.ring ? ci32_at(slab, e.tlen_off)[i] : 0;
        const bool ring = e.ring && tlen > 0;
        long used = (long)base + (long)n - first;
        if (ring) {
            const long span = (long)tlen * e.block_size;
            if (used > span) used = span;
        }
        i32_at(slab, e.used_off)[i] = (int)used;
        if (!e.paged) continue;
        device int* slot = i32_at(slab, e.slot_off);
        for (int j = 0; j < n; ++j) {
            const int p = pos[k + j];
            slot[k + j] = p >= 0 ? adv_slot(slab, e, i, p) : -1;
        }
    }
}

static inline void adv_pos(constant MAdvArgs& a, device char* slab, int row, int p) {
    device int* pos = i32_at(slab, a.pos_off);
    const int was = pos[row];
    pos[row] = p;
    if (a.rope_off < 0 || was == p) return;
    device int* r = i32_at(slab, a.rope_off);
    const int shift = r[row] - was;
    r[row] = p + shift;
    r[(long)a.rope_pitch + row] = p + shift;
    r[2 * (long)a.rope_pitch + row] = p + shift;
}

/* Same row logic as advance_impl.h adv_row for the modes a DSpark block drafter runs: a chain
 * verify (no tree, no CAST planes), the block query rows and the block proposals. */
kernel void rad_step_advance(device char* slab [[buffer(0)]],
                             device char* st [[buffer(1)]],
                             device const char* src [[buffer(2)]],
                             device const char* eog [[buffer(3)]],
                             constant MAdvArgs& a [[buffer(4)]],
                             uint gid [[thread_position_in_grid]]) {
    const int i = (int)gid;
    if (i >= (int)a.n_seq) return;
    const device int* rows = ci32_at(slab, a.row_off);
    const int rtok = rows[(long)a.row_pitch + i];
    const int rout = rows[2 * (long)a.row_pitch + i];
    const int aux  = rows[3 * (long)a.row_pitch + i];
    if (a.mode == 1 ? rout < 0 : !rows[i]) return;

    const int slot = ci32_at(slab, a.sid_off)[i];
    const int k = ci32_at(slab, a.cu_off)[i];
    const int n = ci32_at(slab, a.q_off)[i];
    device char* sp = st + (long)slot * a.st_stride;
    device int* S_tok = st_i32(sp, a.st_tok);
    const int mode = (int)a.mode;

    if (mode == 1) {  /* ADV_ACCEPT: chain verify only */
        const device int* y = (const device int*)src + rout;
        const device int* tok = ci32_at(slab, a.tok_off);
        const int ctx = ci32_at(slab, a.ctx_off)[i];
        const device int* d = tok + rtok + 1;
        int acc = 0;
        while (acc < aux && d[acc] == y[acc]) ++acc;
        for (int j = 0; j <= acc; ++j)
            if (is_eog((const device int*)eog, (int)a.n_eog, y[j])) { acc = j; break; }
        const int head = ctx + (rtok - k) + acc;
        st_i32(sp, a.st_acc)[0] = acc;
        st_i32(sp, a.st_head)[0] = head;
        st_i32(sp, a.st_hrow)[0] = rtok + acc;
        st_i32(sp, a.st_ctx)[0] = head + 1;
        st_i32(sp, a.st_nacc)[0] = acc + 1;
        S_tok[0] = y[acc];
        st_i32(sp, a.st_npath)[0] = 0;
        return;
    }
    if (mode == 2) {  /* ADV_TRUNK: chain verify */
        const int base = st_i32(sp, a.st_ctx)[0];
        device int* tok = i32_at(slab, a.tok_off);
        for (int j = 0; j < n; ++j) {
            tok[k + j] = S_tok[j];
            adv_pos(a, slab, k + j, base + j);
        }
        i32_at(slab, a.ctx_off)[i] = base;
        i32_at(slab, a.acc_off)[i] = st_i32(sp, a.st_nacc)[0];
        adv_groups(slab, a, i, k, base, n);
        return;
    }
    if (mode == 6) {  /* ADV_BLOCK: the block query rows */
        const int base = st_i32(sp, a.st_ctx)[0];
        device int* tok = i32_at(slab, a.tok_off);
        tok[k] = S_tok[0];
        for (int j = 1; j < n; ++j) tok[k + j] = aux;
        for (int j = 0; j < n; ++j) adv_pos(a, slab, k + j, base + j);
        i32_at(slab, a.ctx_off)[i] = base;
        if (a.arow_off >= 0) i32_at(slab, a.arow_off)[i] = st_i32(sp, a.st_hrow)[0];
        adv_groups(slab, a, i, k, base, n);
        return;
    }
    if (mode == 7) {  /* ADV_BTAKE: block proposals into the slots */
        const device int* psrc = (const device int*)src;
        for (int j = 0; j < (int)a.round; ++j)
            S_tok[1 + j] = psrc[(long)i * a.src_pitch + j];
        st_i32(sp, a.st_ntree)[0] = 0;
        return;
    }
}
)RADMSL";

static id<MTLComputePipelineState> g_pipe = nil;
static bool g_tried = false;

static bool compile_pipe() {
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)rad_metal_device();
        if (!dev) return false;
        NSError* err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kAdvanceMslSource]
                                               options:nil error:&err];
        if (!lib) {
            std::fprintf(stderr, "[advance metal] %s\n",
                         err ? err.localizedDescription.UTF8String : "library failed");
            return false;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"rad_step_advance"];
        if (!fn) {
            std::fprintf(stderr, "[advance metal] missing kernel rad_step_advance\n");
            return false;
        }
        g_pipe = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!g_pipe) {
            std::fprintf(stderr, "[advance metal] %s\n",
                         err ? err.localizedDescription.UTF8String : "pipeline failed");
            return false;
        }
    }
    return true;
}

static bool ensure_pipe() {
    if (g_pipe) return true;
    if (g_tried) return g_pipe != nil;
    g_tried = true;
    return compile_pipe();
}

}  /* namespace */

/* 0: dispatched; 1: this mode/args go to the host path; <0: launch error. */
extern "C" int rad_step_advance_metal(const rad::AdvanceArgs* ap, RadStream s) {
    if (!ap || ap->n_seq <= 0) return 0;
    if (std::getenv("RADIANCE_NO_METAL_ADVANCE")) return 1;
    const rad::AdvanceArgs& a = *ap;
    if (std::getenv("RADIANCE_DEBUG_ADVANCE")) {
        static unsigned seen = 0;
        if (!(seen & (1u << a.mode))) {
            seen |= 1u << a.mode;
            std::fprintf(stderr, "[advance metal] first mode=%d n=%d par=%d parent=%ld proj=%d\n",
                         a.mode, a.n_seq, a.par != nullptr, a.parent_off, a.proj_on != nullptr);
        }
    }
    if (a.mode != rad::ADV_ACCEPT && a.mode != rad::ADV_TRUNK && a.mode != rad::ADV_BLOCK &&
        a.mode != rad::ADV_BTAKE)
        return 1;
    if (a.parent_off >= 0 || a.proj_on || a.cvec_init_off >= 0 || a.par) return 1;
    if (!a.slab || !a.st || !a.src) return 1;
    if (a.n_eog > 0 && !a.eog) return 1;
    if (!ensure_pipe()) return 1;

    void* bs = nullptr; int64_t os = 0;
    void* bt = nullptr; int64_t ot = 0;
    void* br = nullptr; int64_t orr = 0;
    if (!rad_metal_span(a.slab, 1, &bs, &os) || !bs) return 1;
    if (!rad_metal_span(a.st, 1, &bt, &ot) || !bt) return 1;
    if (!rad_metal_span(a.src, 4, &br, &orr) || !br) return 1;
    void* be = bs; int64_t oe = os;
    if (a.n_eog > 0 && (!rad_metal_span(a.eog, 4, &be, &oe) || !be)) return 1;

    MAdvArgs m{};
    m.mode = a.mode; m.round = a.round; m.n_seq = a.n_seq; m.n_groups = a.n_groups;
    m.tok_off = a.tok_off; m.pos_off = a.pos_off; m.ctx_off = a.ctx_off;
    m.acc_off = a.acc_off; m.out_off = a.out_off; m.arow_off = a.arow_off;
    m.sid_off = a.sid_off; m.cu_off = a.cu_off; m.q_off = a.q_off; m.row_off = a.row_off;
    m.row_pitch = a.row_pitch; m.grp_off = a.grp_off; m.rope_off = a.rope_off;
    m.rope_pitch = a.rope_pitch; m.src_pitch = a.src_pitch; m.n_eog = a.n_eog;
    m.parent_off = a.parent_off; m.shared_kv = a.shared_kv; m.rot_shift = a.rot_shift;
    m.st_stride = (long)sizeof(rad::StepSlot);
    m.st_ctx = (long)offsetof(rad::StepSlot, ctx);
    m.st_nacc = (long)offsetof(rad::StepSlot, n_acc);
    m.st_head = (long)offsetof(rad::StepSlot, head);
    m.st_acc = (long)offsetof(rad::StepSlot, acc);
    m.st_hrow = (long)offsetof(rad::StepSlot, hrow);
    m.st_ntree = (long)offsetof(rad::StepSlot, ntree);
    m.st_npath = (long)offsetof(rad::StepSlot, npath);
    m.st_tok = (long)offsetof(rad::StepSlot, tok);
    m.st_path = (long)offsetof(rad::StepSlot, path);

    void* bufs[4] = {bs, bt, br, be};
    int64_t offs[4] = {os, ot, orr, oe};
    const int gx = (a.n_seq + 63) / 64;
    const int rc = rad_metal_dispatch(s, (__bridge void*)g_pipe, bufs, offs, 4, &m, sizeof m,
                                      (uint32_t)gx, 1u, 64u, 1);
    return rc < 0 ? rc : 0;
}

/* Compile the small MSL library at load, so the first prefill step does not pay it. */
__attribute__((constructor)) static void advance_metal_warm() { ensure_pipe(); }
