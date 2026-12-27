/* tests/dflash_couple_row_test.cpp -- `dflash_couple_propose`'s device row against its host oracle.
 *
 * The coupled block walk (abi/rad_spechub.h): one sequence a row, an FP64 softmax Q and a 53-bit
 * uniform at every position. The device row must agree with the host reference row bit for bit --
 * on the tokens it samples and on the state rows' q[] doubles the verify reads -- on ds41 shapes
 * (steps 5, top_k 32, rank 256, anchor_stride == steps), including the fallback shapes: greedy
 * rows (mode 0), a card mismatch (status -1), missing hp, NaN and out-of-vocabulary candidates,
 * and an anchor outside the vocabulary.
 *
 * Skipped where the loaded spechub has no device row (a host-only build) or the backend is the
 * host: no row to check. Run on the Mac/Metal build, or on a HIP card:
 *   RADIANCE_HOME=build/radiance_home build/tests/dflash_couple_row_test
 */
#include "rad_test.h"
#include "rad_dev_buf.h"
#include "plugin_loader.h"

#include "rad_spechub.h"

#include <cstring>
#include <string>
#include <vector>

namespace {

uint32_t g_seed = 0x51ce5u;
uint32_t rnd() { g_seed = g_seed * 1664525u + 1013904223u; return (g_seed >> 8) & 0xffffffu; }
float frnd(float lo, float hi) { return lo + (hi - lo) * ((float)(rnd() & 0xffffu) / 65536.0f); }

uint16_t bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t)(u >> 16);
}

/* One launch's geometry and the shapes its rows take. */
struct Case {
    int64_t M, steps, K, R, V, astr;
    float   q_temp;
    uint32_t mode;    /* draw mode: 1 sampled (q_temp), 1|tm<<8 request temp, 0 greedy */
    bool    hp;
    uint32_t card_bad;  /* bit i: row i's draw names another slot, so status -1 (the fallback) */
    bool    nasty;      /* NaN unary, -inf, repeated and out-of-vocabulary ids, anchor out of vocab */
};

struct Bufs {
    RadDevBuf cand, unary, hp, anchor, pred, succ, card, draw, tokens, state;
    Case c;

    explicit Bufs(const Case& k)
        : cand(RAD_I32, { k.M * k.steps, k.K }, 4),
          unary(RAD_F32, { k.M * k.steps, k.K }, 4),
          hp(RAD_BF16, { k.M * k.steps, k.R }, 2),
          anchor(RAD_I32, { k.M * k.astr }, 4),
          pred(RAD_BF16, { k.V, k.R }, 2),
          succ(RAD_BF16, { k.V, k.R }, 2),
          card(RAD_I32, { k.M }, 4),
          draw(RAD_U32, { k.M, 8 }, 4),
          tokens(RAD_I32, { k.M, k.steps }, 4),
          state(RAD_U32, { k.steps, k.M, (int64_t)RAD_MTP_COUPLE_STATE_WORDS }, 4),
          c(k) {
        int32_t* ci = (int32_t*)cand.host.data();
        float*   cu = (float*)unary.host.data();
        uint16_t* ch = (uint16_t*)hp.host.data();
        for (int64_t i = 0; i < c.M * c.steps * c.K; ++i) {
            const int64_t row = i / c.K, col = i % c.K;
            /* K distinct ids a row (K < V), so a top-8 is eight distinct ids and the law builds:
             * random ids collided in a top-8 and `rad_mtp_couple_build_q` refused the row
             * (review2). `rnd()` is still drawn so the rest of the stream is unchanged. */
            (void)rnd();
            ci[i] = (int32_t)((col + row * 5) % c.V);
            cu[i] = frnd(-2.0f, 2.0f);
        }
        for (int64_t i = 0; i < c.M * c.steps * c.R; ++i) ch[i] = bf16(frnd(-0.5f, 0.5f));
        for (int64_t i = 0; i < c.V * c.R; ++i) {
            ((uint16_t*)pred.host.data())[i] = bf16(frnd(-0.5f, 0.5f));
            ((uint16_t*)succ.host.data())[i] = bf16(frnd(-0.5f, 0.5f));
        }
        int32_t* an = (int32_t*)anchor.host.data();
        for (int64_t s = 0; s < c.M; ++s) an[s * c.astr] = (int32_t)(rnd() % (uint32_t)c.V);
        int32_t* cd = (int32_t*)card.host.data();
        for (int64_t s = 0; s < c.M; ++s) cd[s] = (int32_t)s;
        uint32_t* dr = (uint32_t*)draw.host.data();
        for (int64_t s = 0; s < c.M; ++s) {
            RadMtpCoupleDraw d{};
            d.seed = 0x1234000ull + (uint64_t)s * 7919ull;
            d.base = 17ull + (uint64_t)s;
            d.seq  = (uint64_t)s;
            d.card = ((c.card_bad >> (uint32_t)s) & 1u) ? (int32_t)(s + 3) : (int32_t)s;
            d.mode = c.mode;
            std::memcpy(dr + s * 8, &d, sizeof d);
        }
        for (int64_t i = 0; i < c.M * c.steps; ++i) ((int32_t*)tokens.host.data())[i] = 7;
        if (c.mode == 0) {
            /* a greedy request keeps the selector's tokens; make them distinguishable */
            for (int64_t i = 0; i < c.M * c.steps; ++i)
                ((int32_t*)tokens.host.data())[i] = (int32_t)(i % 11);
        }
        if (c.nasty) {
            /* row 0 step 0: one NaN score, one -inf, one repeated id and two off-plane ids */
            float* u0 = cu;
            int32_t* i0 = ci;
            u0[c.K - 1] = NAN;
            u0[0] = -INFINITY;
            i0[1] = i0[0];
            i0[2] = -1;
            i0[3] = (int32_t)c.V + 3;
            an[0] = c.V + 1;   /* predecessor outside the vocabulary: the edge is zero */
        }
    }

    std::vector<RadTensor> host() {
        return { cand.on_host(), unary.on_host(), c.hp ? hp.on_host() : RadTensor{},
                 anchor.on_host(), pred.on_host(), succ.on_host(), card.on_host(),
                 draw.on_host(), tokens.on_host(), state.on_host() };
    }
    std::vector<RadTensor> dev(RadStream s) {
        return { cand.on_dev(s), unary.on_dev(s), c.hp ? hp.on_dev(s) : RadTensor{},
                 anchor.on_dev(s), pred.on_dev(s), succ.on_dev(s), card.on_dev(s),
                 draw.on_dev(s), tokens.on_dev(s), state.on_dev(s) };
    }
};

int bitdiff(const void* a, const void* b, size_t n) {
    const uint8_t* x = (const uint8_t*)a;
    const uint8_t* y = (const uint8_t*)b;
    int bad = 0;
    for (size_t i = 0; i < n; ++i) bad += x[i] != y[i];
    return bad;
}

const RadKernelInfo* row_of(const KernelPlugin& p, int domain) {
    return p.find_if([&](const RadKernelInfo* r) {
        return r->op && !std::strcmp(r->op, "dflash_couple_propose") && r->domain == domain;
    });
}

}  /* namespace */

TEST(dflash_couple_propose_device_row_matches_the_host_reference_bit_for_bit) {
    KernelPlugin sp;
    if (!sp.open_named("spechub")) SKIP("no spechub plugin");
    const RadKernelInfo* ref = row_of(sp, RAD_DOMAIN_HOST);
    const RadKernelInfo* dev = row_of(sp, RAD_DOMAIN_DEVICE);
    if (!ref || !dev) SKIP("no device row for dflash_couple_propose");
    if (!rad_has_device()) SKIP("no device backend");

    RadStreamGuard stream;
    const std::vector<Case> cases = {
        /* sampled rows, hp present, row 1's draw names another card: the status -1 fallback */
        { 2, 5, 32, 256, 48, 5, 1.0f, 1u, true, 2u, false },
        /* greedy rows: the walk keeps the selector's tokens (status 0) */
        { 1, 5, 32, 256, 48, 5, 1.0f, 0u, true, 0u, false },
        /* the request's own temperature in the draw's high bits, hp absent */
        { 1, 5, 32, 256, 48, 5, 1.0f, rad_mtp_couple_pack_mode(1, 0.7f), false, 0u, false },
        /* fallback shapes: NaN / -inf / repeated / out-of-vocabulary / anchor outside vocab */
        { 2, 5, 32, 256, 48, 5, 0.8f, 1u, true, 0u, true },
    };

    for (const Case& k : cases) {
        Bufs B(k);
        auto td = B.dev(stream);
        REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);
        const std::vector<RadParam> pr = {
            rad_pint("M", k.M), rad_pint("steps", k.steps), rad_pint("top_k", k.K),
            rad_pint("rank", k.R), rad_pint("n_vocab", k.V), rad_pint("anchor_stride", k.astr),
            rad_pint("max_rounds", k.steps), rad_pf64("q_temp", (double)k.q_temp),
        };
        auto th = B.host();
        REQUIRE_EQ(rad_launch(ref->launch, th, pr, stream), RAD_OK);
        /* the reference's answers, before the device row overwrites them */
        const size_t tok_bytes = (size_t)(k.M * k.steps * 4);
        const size_t st_bytes  = (size_t)(k.steps * k.M * (int64_t)RAD_MTP_COUPLE_STATE_WORDS * 4);
        std::vector<uint8_t> ref_tok(tok_bytes), ref_st(st_bytes);
        std::memcpy(ref_tok.data(), B.tokens.host.data(), tok_bytes);
        std::memcpy(ref_st.data(), B.state.host.data(), st_bytes);

        REQUIRE_EQ(rad_launch(dev->launch, td, pr, stream), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);
        std::vector<uint8_t> dev_tok(tok_bytes), dev_st(st_bytes);
        REQUIRE_EQ(rad_memcpy_async(dev_tok.data(), B.tokens.dev, (int64_t)tok_bytes, stream), RAD_OK);
        REQUIRE_EQ(rad_memcpy_async(dev_st.data(), B.state.dev, (int64_t)st_bytes, stream), RAD_OK);
        REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);

        CHECK_EQ(bitdiff(ref_tok.data(), dev_tok.data(), tok_bytes), 0);
        CHECK_EQ(bitdiff(ref_st.data(), dev_st.data(), st_bytes), 0);
        /* not vacuous, and the fallback rows really are what they claim */
        int drafted = 0, fallen = 0;
        for (int64_t r = 0; r < k.M; ++r) {
            const auto* st = (const RadMtpCoupleState*)(ref_st.data() +
                (size_t)(r * (int64_t)RAD_MTP_COUPLE_STATE_WORDS * 4));
            if (k.mode == 0u) {
                /* greedy: no law, the selector's token stands */
                CHECK_EQ(st->status, 0);
            } else if ((k.card_bad >> (uint32_t)r) & 1u) {
                /* the draw names another card: no law, status -1, the token is the scores' argmax */
                ++fallen;
                CHECK_EQ(st->status, -1);
                CHECK_EQ(st->count, 0);
                CHECK_EQ(st->x, ((const int32_t*)ref_tok.data())[r * k.steps]);
            } else if (st->status == 1 && st->count > 0) {
                ++drafted;
            }
        }
        if (k.mode != 0u) CHECK(drafted >= 1);
        if ((k.card_bad & 1u) || (k.M > 1 && (k.card_bad >> 1) & 1u)) CHECK(fallen >= 1);
    }
}

RAD_TEST_MAIN()
