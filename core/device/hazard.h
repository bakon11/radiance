/* hazard.h -- the concurrent-encoder dependency state machine (slice 163).
 *
 * One stream whose dispatches may overlap keeps the byte ranges of the ops in flight and of
 * the current op. A dispatch is barred only when its ranges clash with what is in flight
 * (read/write, write/read, write/write); an opaque op, or one that cannot be bounded, is
 * ordered on both sides. Host-testable: no Metal, no core link. */
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rad {
namespace haz {

struct Range {
    uintptr_t lo, hi;
    bool wr;
    const char* nm;
};

struct State {
    std::vector<Range> infl;       /* ranges of ops in flight on the open encoder */
    std::vector<Range> cur;        /* the current op's ranges (merged over no-dispatch ops) */
    const char* cur_name = "?";    /* for RADIANCE_HAZ_DUMP */
    bool op_in = false;            /* op_hazard seen for the current op */
    bool cur_opaque = false;       /* current op cannot be bounded: barrier both sides */
    bool cur_disp = false;         /* current op has dispatched at least once */
    bool infl_opaque = false;      /* an opaque/unknown op is in flight */
    bool pend = false;             /* a memoryBarrier goes before the next dispatch */
    bool any = false;              /* something dispatched since the encoder opened */
    const char* clash = nullptr;   /* name of the op the current op clashed with */

    void reset() {
        infl.clear();
        cur.clear();
        op_in = cur_opaque = cur_disp = false;
        infl_opaque = pend = any = false;
        clash = nullptr;
    }

    static bool overlap(const Range& a, const Range& b) { return a.lo < b.hi && b.lo < a.hi; }

    /* A range of the op about to dispatch conflicts with anything in flight; records the
     * barrier and clears the in-flight set. Returns the clashed op's name, or null. */
    const char* conflict(const Range& r) {
        if (pend) return nullptr;
        if (infl_opaque) {
            pend = true;
            infl.clear();
            infl_opaque = false;
            return "<opaque>";
        }
        for (const Range& f : infl) {
            if (overlap(r, f) && (r.wr || f.wr)) {
                pend = true;
                infl.clear();
                infl_opaque = false;
                return f.nm;
            }
        }
        return nullptr;
    }

    /* A device op is about to launch with these operand ranges. RD/WR are any struct with
     * uintptr_t lo, hi (RadOpRange on the backend). */
    template <class RD, class WR>
    void op_start(const RD* rd, int n_rd, const WR* wr, int n_wr, bool opaque,
                  const char* name) {
        bool opq = opaque;
        std::vector<Range> prev;
        if (op_in && !cur_disp) {   /* an earlier op dispatched nothing (batched) */
            prev.swap(cur);
            opq = opq || cur_opaque;
        } else {
            cur.clear();
        }
        cur_name = name ? name : "?";
        for (int i = 0; i < n_rd; ++i)
            if (rd[i].lo < rd[i].hi) cur.push_back({rd[i].lo, rd[i].hi, false, cur_name});
        for (int i = 0; i < n_wr; ++i)
            if (wr[i].lo < wr[i].hi) cur.push_back({wr[i].lo, wr[i].hi, true, cur_name});
        if (!prev.empty()) cur.insert(cur.end(), prev.begin(), prev.end());
        cur_opaque = opq;
        op_in = true;
        cur_disp = false;
        clash = nullptr;
        if (opq) {
            pend = true;
            infl.clear();
            infl_opaque = false;
        } else {
            for (const Range& r : cur) {
                const char* c = conflict(r);
                if (!clash) clash = c;
            }
        }
    }
    template <class WR>
    void op_start(std::nullptr_t, int, const WR* wr, int n_wr, bool opaque, const char* name) {
        op_start<Range, WR>(nullptr, 0, wr, n_wr, opaque, name);
    }
    template <class RD>
    void op_start(const RD* rd, int n_rd, std::nullptr_t, int, bool opaque, const char* name) {
        op_start<RD, Range>(rd, n_rd, nullptr, 0, opaque, name);
    }
    void op_start(std::nullptr_t, int, std::nullptr_t, int, bool opaque, const char* name) {
        op_start<Range, Range>(nullptr, 0, nullptr, 0, opaque, name);
    }

    /* Extra range of the current op (plugin per-stream scratch, or a deferred op's operands). */
    void add_range(const void* p, int64_t bytes, int wr) {
        if (!p || bytes <= 0) return;
        const Range r{(uintptr_t)p, (uintptr_t)p + (uintptr_t)bytes, wr != 0, cur_name};
        cur.push_back(r);
        conflict(r);
    }

    /* A dispatch is about to be encoded; returns whether a memoryBarrier must go before it. */
    bool dispatch(bool every) {
        const bool known = op_in;
        const bool intra = known && cur_disp;   /* a later dispatch of the same op */
        if (intra) pend = true;
        if (!known) pend = any;                 /* a dispatch no op announced */
        if (every && any) pend = true;
        bool barrier = false;
        if (pend) {
            barrier = any;
            infl.clear();
            infl_opaque = false;
            pend = false;
        }
        if (known) {
            if (cur_opaque) infl_opaque = true;
            else infl.insert(infl.end(), cur.begin(), cur.end());
            cur_disp = true;
        } else {
            infl_opaque = true;
        }
        any = true;
        return barrier;
    }
};

}  // namespace haz
}  // namespace rad
