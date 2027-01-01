
/* ===== slice 185 prototype B: 4-simdgroup shared-tensor tile, 16 KiB chunked keys ===== */
[[kernel, max_total_threads_per_threadgroup(128)]] void ds_attn_185_b(
    device const ushort* q [[buffer(0)]], device const ushort* wc [[buffer(1)]],
    device const int* wbt [[buffer(2)]], device const int* wused [[buffer(3)]],
    device const ushort* cc [[buffer(4)]], device const int* cbt [[buffer(5)]],
    device const int* sel [[buffer(6)]], device const int* pos [[buffer(7)]],
    device const int* cu [[buffer(8)]], device const float* sink [[buffer(9)]],
    device ushort* out [[buffer(10)]], device const bfloat* kw [[buffer(11)]],
    constant DsAttnA* a [[buffer(12)]],
    uint2 tg [[threadgroup_position_in_grid]], uint s [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    using namespace ds_nax;
    using namespace mpp::tensor_ops;
    const uint mrow = tg.y;
    const uint h0 = tg.x * 16u;
    if (mrow >= (uint)a->M) return;
    const long lm = (long)mrow;
    const int sq = ds_seq_of_row(cu, a->cs, a->S, lm);
    const long p = pos[lm * a->ps];
    long lr = (long)cu[(long)(sq + 1) * a->cs] - 1;
    lr = lr < 0 ? 0 : (lr >= a->M ? a->M - 1 : lr);
    const long first = pos[lr * a->ps] + 1 - (long)wused[(long)sq * a->wus];

    device ushort* scr = out + (ulong)lm * a->outr + (long)h0 * 512ul;
    device bfloat* pst = reinterpret_cast<device bfloat*>(scr);
    device float* xm = reinterpret_cast<device float*>(scr + 512);
    device float* xs = reinterpret_cast<device float*>(scr + 768);
    device float* fac = reinterpret_cast<device float*>(scr + 1024);
    device float* facout = reinterpret_cast<device float*>(scr + 1056);

    const device bfloat* wb = reinterpret_cast<const device bfloat*>(wc);
    const short2 home = frag_home(ushort(lane));
    const uint mbase = ((lane >> 1) & 3u) | ((lane & 16u) >> 2);

    threadgroup bfloat kt[32 * 256];   /* 16 KiB: one 256-dim chunk of all 32 keys */

    constexpr auto qk_desc = matmul2d_descriptor(
        16, 32, 256, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    const device bfloat* qrow = reinterpret_cast<const device bfloat*>(q) + (ulong)lm * a->qr + (long)h0 * 512ul;
    auto qT0 = tensor(const_cast<device bfloat*>(qrow), dextents<int, 2>(256, 16), array<int, 2>{1, 512});
    auto qT1 = tensor(const_cast<device bfloat*>(qrow + 256), dextents<int, 2>(256, 16), array<int, 2>{1, 512});
    auto kQ = tensor(kt, dextents<int, 2>(256, 32), array<int, 2>{1, 256});
    auto qkT = qk_op.template get_destination_cooperative_tensor<decltype(qT0), decltype(kQ), float>();

    constexpr auto pv_desc = matmul2d_descriptor(
        16, 256, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;
    auto pT = tensor(pst, dextents<int, 2>(32, 16), array<int, 2>{1, 32});
    auto vT = tensor(kt, dextents<int, 2>(256, 32), array<int, 2>{1, 256});
    auto pvC0 = pv_op.template get_destination_cooperative_tensor<decltype(pT), decltype(vT), float>();
    auto pvC1 = pv_op.template get_destination_cooperative_tensor<decltype(pT), decltype(vT), float>();
    DSNX_UNROLL for (uint i = 0; i < 32; ++i) if (pvC0.is_valid_element(i)) pvC0[i] = 0.0f;
    DSNX_UNROLL for (uint i = 0; i < 32; ++i) if (pvC1.is_valid_element(i)) pvC1[i] = 0.0f;

    float mrun[2] = {-3.4028234663852886e38f, -3.4028234663852886e38f};
    float lrun[2] = {0.0f, 0.0f};
    const int nk = a->nk, win = a->win;
    const int b4lane = int(lane & 3u) * 16;   /* 16 bfloat4 = 64 dims per lane within a chunk */
    for (int j0 = 0; j0 < nk; j0 += 32) {
        const int j = j0 + int(lane);
        int mode = -1;
        uint o = 0, kc = 0;
        if (j < nk) {
            if (j < win) {
                const long jj = p - win + 1 + j;
                const long r = jj - first;
                if (jj >= 0 && r >= 0 && r / a->bs < a->nwbt) {
                    const long blk = wbt[(long)sq * a->wbtr + (r / a->bs) * a->wbtc];
                    if (blk >= 0 && blk < a->nwblk) {
                        mode = 0; o = (uint)((blk * a->bs + r % a->bs) * 512L);
                    }
                }
            } else if (a->comp) {
                const long c = sel[lm * a->selr + (long)(j - win) * a->selc];
                if (c >= 0) {
                    const long col = (c * a->ratio) / a->cbs;
                    if (col < a->ncbt) {
                        const long blk = cbt[(long)sq * a->cbtr + col * a->cbtc];
                        if (blk >= 0 && blk < a->ncblk) {
                            mode = 1; kc = (uint)c;
                        }
                    }
                }
            }
        }
        if (simd_all(mode < 0)) continue;

        const int kkey = int(s * 8u + (lane >> 2u));
        const int mk = metal::simd_shuffle(mode, ushort(kkey));
        const uint ko = metal::simd_shuffle(o, ushort(kkey));
        const uint ks = metal::simd_shuffle(kc, ushort(kkey));

        /* QK chunks 0 and 1: full 512-dim dot accumulated in qkT */
        DSNX_UNROLL for (uint i = 0; i < 8; ++i) if (qkT.is_valid_element(i)) qkT[i] = 0.0f;
        DSNX_UNROLL for (int cc = 0; cc < 2; ++cc) {
            threadgroup bfloat4* ktd = reinterpret_cast<threadgroup bfloat4*>(kt + kkey * 256 + b4lane * 4);
            if (mk < 0) {
                const bfloat4 z = bfloat4(bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f));
                DSNX_UNROLL for (int q = 0; q < 16; ++q) ktd[q] = z;
            } else if (mk == 0) {
                const device bfloat4* src = reinterpret_cast<const device bfloat4*>(wb + ko + cc * 256u + b4lane * 4);
                DSNX_UNROLL for (int q = 0; q < 16; ++q) ktd[q] = src[q];
            } else {
                const device bfloat4* src = reinterpret_cast<const device bfloat4*>(kw + (ulong)ks * 512ul + (ulong)(cc * 256 + b4lane * 4));
                DSNX_UNROLL for (int q = 0; q < 16; ++q) ktd[q] = src[q];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (cc == 0) qk_op.run(qT0, kQ, qkT);
            else qk_op.run(qT1, kQ, qkT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        float prem[8];
        float bm[2], bs[2];
        if (s < 2u) {
            const uint nbase = s * 16u + uint(home.x);
            uint vm = 0u;
            DSNX_UNROLL for (int jj = 0; jj < 4; ++jj) {
                const int mk2 = metal::simd_shuffle(mode, ushort(nbase + (uint)jj));
                if (mk2 >= 0) vm |= 1u << jj;
            }
            float sc[8];
            DSNX_UNROLL for (int i = 0; i < 8; ++i) {
                const uint hp = uint(i >> 2);
                sc[i] = ((vm >> (i & 3)) & 1u) ? (qkT[i] * a->scale) : -3.4028234663852886e38f;
            }
            DSNX_UNROLL for (int h = 0; h < 2; ++h) {
                float bmax = -3.4028234663852886e38f;
                DSNX_UNROLL for (int jj = 0; jj < 4; ++jj) bmax = max(bmax, sc[4 * h + jj]);
                bm[h] = row_max(bmax);
                float bsum = 0.0f;
                DSNX_UNROLL for (int jj = 0; jj < 4; ++jj) {
                    const float sv = sc[4 * h + jj];
                    const float pr = (sv > -3.4028234663852886e38f) ? precise::exp(sv - bm[h]) : 0.0f;
                    prem[4 * h + jj] = pr;
                    bsum += pr;
                }
                bs[h] = row_sum(bsum);
            }
            xm[((int)s * 32 + int(lane)) * 2] = bm[0];
            xm[((int)s * 32 + int(lane)) * 2 + 1] = bm[1];
            xs[((int)s * 32 + int(lane)) * 2] = bs[0];
            xs[((int)s * 32 + int(lane)) * 2 + 1] = bs[1];
        }
        threadgroup_barrier(mem_flags::mem_device);

        if (s < 2u) {
            const uint oth = 1u - s;
            float newm[2], eown[2], facv[2];
            DSNX_UNROLL for (int h = 0; h < 2; ++h) {
                const float obm = xm[((int)oth * 32 + int(lane)) * 2 + h];
                const float obs = xs[((int)oth * 32 + int(lane)) * 2 + h];
                newm[h] = max(mrun[h], max(bm[h], obm));
                eown[h] = (bm[h] > -3.4028234663852886e38f) ? precise::exp(bm[h] - newm[h]) : 0.0f;
                const float eoth = (obm > -3.4028234663852886e38f) ? precise::exp(obm - newm[h]) : 0.0f;
                facv[h] = (mrun[h] > -3.4028234663852886e38f) ? precise::exp(mrun[h] - newm[h]) : 0.0f;
                lrun[h] = lrun[h] * facv[h] + bs[h] * eown[h] + obs * eoth;
                mrun[h] = newm[h];
            }
            if (s == 0u && home.x == 0) {
                fac[mbase] = facv[0];
                fac[mbase + 8u] = facv[1];
            }
            const uint nbase = s * 16u + uint(home.x);
            DSNX_UNROLL for (int h = 0; h < 2; ++h) {
                const int hh = int(mbase) + 8 * h;
                DSNX_UNROLL for (int jj = 0; jj < 4; ++jj) {
                    pst[hh * 32 + int(nbase) + jj] = bfloat(prem[4 * h + jj] * eown[h]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device);

        const float f0 = fac[mbase], f1 = fac[mbase + 8u];
        /* PV chunks 0 and 1 (256 dims each) */
        DSNX_UNROLL for (int cc = 0; cc < 2; ++cc) {
            threadgroup bfloat4* ktd = reinterpret_cast<threadgroup bfloat4*>(kt + kkey * 256 + b4lane * 4);
            if (mk < 0) {
                const bfloat4 z = bfloat4(bfloat(0.0f), bfloat(0.0f), bfloat(0.0f), bfloat(0.0f));
                DSNX_UNROLL for (int q = 0; q < 16; ++q) ktd[q] = z;
            } else if (mk == 0) {
                const device bfloat4* src = reinterpret_cast<const device bfloat4*>(wb + ko + cc * 256u + b4lane * 4);
                DSNX_UNROLL for (int q = 0; q < 16; ++q) ktd[q] = src[q];
            } else {
                const device bfloat4* src = reinterpret_cast<const device bfloat4*>(kw + (ulong)ks * 512ul + (ulong)(cc * 256 + b4lane * 4));
                DSNX_UNROLL for (int q = 0; q < 16; ++q) ktd[q] = src[q];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (cc == 0) {
                DSNX_UNROLL for (uint i = 0; i < 32; ++i) pvC0[i] *= ((i >> 2) & 1u) ? f1 : f0;
                pv_op.run(pT, vT, pvC0);
            } else {
                DSNX_UNROLL for (uint i = 0; i < 32; ++i) pvC1[i] *= ((i >> 2) & 1u) ? f1 : f0;
                pv_op.run(pT, vT, pvC1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        }
    }

    if (s == 0u && home.x == 0) {
        DSNX_UNROLL for (int h = 0; h < 2; ++h) {
            const int hh = int(mbase) + 8 * h;
            const float sk = sink[(long)(h0 + (uint)hh) * a->sks];
            const float top = (sk > mrun[h]) ? sk : mrun[h];
            const float af = (mrun[h] > -3.4028234663852886e38f) ? precise::exp(mrun[h] - top) : 0.0f;
            const float es = precise::exp(sk - top);
            facout[hh] = af / fma(lrun[h], af, es);
        }
    }
    threadgroup_barrier(mem_flags::mem_device);
    const float out0 = facout[mbase], out1 = facout[mbase + 8u];
    threadgroup_barrier(mem_flags::mem_device);
    device bfloat* outb = reinterpret_cast<device bfloat*>(out) + (ulong)lm * a->outr + (long)h0 * 512ul;
    DSNX_UNROLL for (uint i = 0; i < 32; ++i) {
        const uint c = i >> 3, hp = (i >> 2) & 1u, jj = i & 3u;
        const int n = int(c * 64u + s * 16u + (uint)home.x + jj);
        const int hh = int(mbase) + 8 * (int)hp;
        outb[(long)hh * 512 + n] = bfloat(pvC0[i] * (hp ? out1 : out0));
    }
    DSNX_UNROLL for (uint i = 0; i < 32; ++i) {
        const uint c = i >> 3, hp = (i >> 2) & 1u, jj = i & 3u;
        const int n = int(256 + c * 64u + s * 16u + (uint)home.x + jj);
        const int hh = int(mbase) + 8 * (int)hp;
        outb[(long)hh * 512 + n] = bfloat(pvC1[i] * (hp ? out1 : out0));
    }
}
