/* hazard_test.cpp -- the live concurrent-encoder hazard state machine (slice 163).
 *
 * Ranges -> clash decision -> barrier placement, on the host: the Metal backend runs this exact
 * code through core/device/hazard.h. Checks read/write conflicts, opaque ops ordered both sides,
 * merged ranges of an op that batches its dispatches, scratch ranges' wr flag, intra-op
 * dispatches, the every-dispatch arm, and reset. */
#include "rad_test.h"

#include "device/hazard.h"

namespace {

struct R { uintptr_t lo, hi; };

R rng(uintptr_t lo, uintptr_t hi) { return R{lo, hi}; }

/* One op: optional ranges, returns whether its dispatch is barred. */
bool op(rad::haz::State& st, const R* rd, int n_rd, const R* wr, int n_wr, bool opaque = false) {
    st.op_start(rd, n_rd, wr, n_wr, opaque, "op");
    return st.dispatch(false);
}

}  /* namespace */

TEST(hazard_read_write_clash_placement) {
    using namespace rad::haz;
    State st;
    /* First dispatch never needs a leading barrier. */
    R w0 = rng(100, 200);
    CHECK(!op(st, nullptr, 0, &w0, 1));
    CHECK(st.any);
    CHECK(st.infl.size() == 1);

    /* A read of what is in flight (a write) clashes: a later write overlaps it. */
    R w1 = rng(50, 150);
    CHECK(op(st, nullptr, 0, &w1, 1));      /* write after in-flight write: barred */
    /* Now only w1 is in flight (the clash cleared the old set). */
    R r0 = rng(120, 260);
    CHECK(op(st, &r0, 1, nullptr, 0));      /* read overlaps in-flight write: barred */
    /* After a clash barrier, the barriered op is the only range in flight. */
    R r1 = rng(130, 140);
    CHECK(!op(st, &r1, 1, nullptr, 0));     /* read - read does not clash */
    R w2 = rng(1500, 1600);
    CHECK(!op(st, nullptr, 0, &w2, 1));     /* disjoint write */
    R r2 = rng(1550, 1650);
    CHECK(op(st, &r2, 1, nullptr, 0));      /* read overlaps w2: barred */
}

TEST(hazard_touching_ranges_do_not_overlap) {
    using namespace rad::haz;
    State st;
    R w = rng(0, 10);
    CHECK(!op(st, nullptr, 0, &w, 1));
    R r = rng(10, 20);
    CHECK(!op(st, &r, 1, nullptr, 0));      /* [0,10) and [10,20) touch, no shared byte */
}

TEST(hazard_write_write_and_read_read) {
    using namespace rad::haz;
    {
        State st;
        R a = rng(0, 100), b = rng(50, 120);
        CHECK(!op(st, nullptr, 0, &a, 1));
        CHECK(op(st, nullptr, 0, &b, 1));   /* write/write overlap: barred */
    }
    {
        State st;
        R a = rng(0, 100), b = rng(50, 120);
        CHECK(!op(st, &a, 1, nullptr, 0));
        CHECK(!op(st, &b, 1, nullptr, 0));  /* read/read overlap: concurrent */
    }
}

TEST(hazard_opaque_op_barriers_both_sides) {
    using namespace rad::haz;
    State st;
    /* Opaque as the first dispatch: no leading barrier (nothing before it), but it marks the
     * in-flight set opaque so the next op must bar. */
    CHECK(!op(st, nullptr, 0, nullptr, 0, true));
    CHECK(st.infl_opaque);
    R r = rng(1000, 1100);
    CHECK(op(st, &r, 1, nullptr, 0));       /* ordered behind the opaque op */
    CHECK(op(st, &r, 1, nullptr, 0) == false);  /* read after read now concurrent */

    /* Opaque after work in flight: it bars before itself and marks the set after. */
    State s2;
    R w = rng(4000, 4100);
    CHECK(!op(s2, nullptr, 0, &w, 1));
    CHECK(op(s2, nullptr, 0, nullptr, 0, true));   /* opaque: barred before */
    CHECK(s2.infl_opaque);
    R near = rng(4010, 4020);
    CHECK(op(s2, &near, 1, nullptr, 0));           /* next op barred by the opaque marker */
    CHECK(s2.dispatch(false));                     /* its second dispatch always bars */
}

TEST(hazard_batched_ops_merge_ranges_into_the_flushing_dispatch) {
    using namespace rad::haz;
    State st;
    R w0 = rng(0, 100);
    st.op_start(&w0, 0, &w0, 1, false, "batch0");
    CHECK(st.cur.size() == 1);
    /* The first op batched (dispatched nothing); the second op's ranges are merged with it. */
    R w1 = rng(500, 600);
    st.op_start(nullptr, 0, &w1, 1, false, "batch1");
    CHECK(st.cur.size() == 2);
    CHECK(!st.dispatch(false));             /* first real dispatch: both ranges in flight */
    CHECK(st.infl.size() == 2);
    /* A read of the first batched op's output must clash with the merged dispatch. */
    R r = rng(20, 30);
    CHECK(op(st, &r, 1, nullptr, 0));       /* clashes with batch0's write */
}

TEST(hazard_scratch_wr_flag) {
    using namespace rad::haz;
    /* Read-only scratch (wr = 0) against an in-flight read is concurrent; against a write bars. */
    {
        State st;
        R r = rng(0, 100);
        CHECK(!op(st, &r, 1, nullptr, 0));  /* in-flight read */
        st.op_start(nullptr, 0, nullptr, 0, false, "scratch");
        st.add_range((const void*)uintptr_t(50), 10, 0);  /* read of overlapping scratch */
        CHECK(st.pend == false);
        CHECK(!st.dispatch(false));
    }
    {
        State st;
        R r = rng(0, 100);
        CHECK(!op(st, &r, 1, nullptr, 0));
        st.op_start(nullptr, 0, nullptr, 0, false, "scratch");
        st.add_range((const void*)uintptr_t(50), 10, 1);  /* write of overlapping scratch */
        CHECK(st.pend == true);
        CHECK(st.dispatch(false));
    }
    {
        State st;
        R w = rng(0, 100);
        CHECK(!op(st, nullptr, 0, &w, 1));  /* in-flight write */
        st.op_start(nullptr, 0, nullptr, 0, false, "scratch");
        st.add_range((const void*)uintptr_t(50), 10, 0);  /* read conflicts with write */
        CHECK(st.pend == true);
        CHECK(st.dispatch(false));
    }
}

TEST(hazard_intra_op_and_unannounced_dispatch) {
    using namespace rad::haz;
    State st;
    R w = rng(0, 100);
    st.op_start(nullptr, 0, &w, 1, false, "multi");
    CHECK(!st.dispatch(false));             /* first dispatch of the op */
    CHECK(st.dispatch(false));              /* a later dispatch of the same op is barred */
    st.reset();
    /* A dispatch that no op announced is ordered after what is in flight. */
    CHECK(!st.dispatch(false));             /* unannounced first: no barrier */
    CHECK(st.infl_opaque);
    R r = rng(500, 600);
    CHECK(op(st, &r, 1, nullptr, 0));       /* barred behind the unknown op */
}

TEST(hazard_every_dispatch_arm_bars_after_any) {
    using namespace rad::haz;
    State st;
    R w0 = rng(0, 10);
    CHECK(!st.dispatch(false));             /* first dispatch of an empty state */
    st.op_start(&w0, 0, &w0, 1, false, "a");
    CHECK(st.dispatch(true));               /* every mode bars before any later dispatch */
    R w1 = rng(100, 110);
    st.op_start(nullptr, 0, &w1, 1, false, "b");  /* disjoint, still barred in every mode */
    CHECK(st.dispatch(true));
}

TEST(hazard_reset_clears_state) {
    using namespace rad::haz;
    State st;
    R w = rng(0, 100);
    CHECK(!op(st, nullptr, 0, &w, 1));
    st.op_start(nullptr, 0, nullptr, 0, true, "opaque");
    CHECK(st.pend);
    st.reset();
    CHECK(!st.any && !st.pend && !st.op_in && !st.cur_disp && !st.infl_opaque);
    CHECK(st.infl.empty() && st.cur.empty());
    R r = rng(0, 100);
    CHECK(!op(st, nullptr, 0, nullptr, 0, false));
    CHECK(!op(st, &r, 1, nullptr, 0));
}

RAD_TEST_MAIN()
