// r4d_ar_gather_Nrank.hip: r4d_ar_gather_3rank -- multi-block one-shot P2P all-GATHER at width
// (ws > 2), on the wide family's transport, gfx1201.
//
// WHAT IT IS. r4d_ar_gather_2rank.hip with the peer count made a template parameter: the same push
// of this rank's slice into every peer's (parity, source) slot, the wide family's per-block
// handshake (r4d_ar_wide.h), then every peer's slice placed from this rank's own scratch. No
// reduction: the payload is the vocab-parallel sampler's (u32 token id, f32 logit) pairs, which
// are MOVED, never summed (see the 2-rank file for why summing them would destroy the ids).
//
// WHY IT IS A SEPARATE UNIT FROM THE 2-RANK GATHER. The two-rank kernel has its own flag layout
// (one word per block, no ws stride), its own spin and its own block ceiling, exactly as
// r4d_ar_wide.h says of the 2-rank all-reduce; the wide family lays flags out [block][source] and
// takes its slot parity from the shared counters. A gather that rides beside the wide all-reduce
// on ONE instance has to use the wide layout, so it is written against r4d_ar_wide.h and shares
// nothing with the 2-rank file but the idea.
//
// WHY IT EXISTS. The sampler's candidate merge issues `all_gather` at every world size > 1
// (core/sample/sampler.cpp), and lm_head is vocab-sharded at every world size (rad_arch.h). A box
// with three cards therefore needs this or the first sampled token has no kernel. The row-
// interleaved placement is generalised the obvious way: the output is [rows][world][row16].
#include "r4d.h"
#include "r4d_ar_wide.h"
#include <cstdint>
#include <stdexcept>
#include <string>

// Where rank `who`'s word k lands. row16 <= 0 (or a single row) is the plain concatenation at
// who * n16; otherwise the input is [rows][row16] and the output [rows][WS][row16].
template <int WS>
__device__ __forceinline__ int r4d_gw_dst(int k, int row16, int n16, int who) {
  if (row16 <= 0 || row16 >= n16) return who * n16 + k;
  const int m = k / row16, c = k - m * row16;
  return m * (WS * row16) + who * row16 + c;
}

template <int WS>
__global__ void r4d_ar_gather_wide_kernel(
    const int4* __restrict__ in4, R4DArWidePeers<int4, WS - 1> peers,
    const int4* __restrict__ my_base, unsigned int* __restrict__ my_flags,
    int4* __restrict__ out4, unsigned int* __restrict__ seq_ctrs, int n16, int slot_stride16,
    int rank, int row16, int drain, int acq, int pub) {
  constexpr int NPEERS = WS - 1;
  const int b = blockIdx.x, nb = gridDim.x, tid = threadIdx.x, nt = blockDim.x;
  __shared__ unsigned int s_seq, s_slot;
  r4d_ar_seq_take(seq_ctrs, R4D_AR_WIDE_MAX_BLOCKS, s_seq, s_slot);  // device-resident, replay-safe
  const unsigned int s = s_seq;
  const int parity = (int)s_slot;

  const int w = (n16 + nb - 1) / nb;
  const int start = b * w;
  int end = start + w; if (end > n16) end = n16;

  // Every peer lays its scratch out identically, so one index serves all of them.
  int4* ps[NPEERS];
#pragma unroll
  for (int p = 0; p < NPEERS; ++p)
    ps[p] = peers.scratch[p] + ((size_t)parity * WS + rank) * (size_t)slot_stride16;

  // push chunk -> every peer's slot for this source, and place this rank's own slice while the
  // pushes are in flight: a local store that needs no handshake, so it costs nothing to hide here.
  {
    int k = start + tid;
    for (; k + 3 * nt < end; k += 4 * nt) {
      const int4 v0 = in4[k], v1 = in4[k + nt], v2 = in4[k + 2 * nt], v3 = in4[k + 3 * nt];
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) {
        ps[p][k] = v0; ps[p][k + nt] = v1; ps[p][k + 2 * nt] = v2; ps[p][k + 3 * nt] = v3;
      }
      out4[r4d_gw_dst<WS>(k,          row16, n16, rank)] = v0;
      out4[r4d_gw_dst<WS>(k + nt,     row16, n16, rank)] = v1;
      out4[r4d_gw_dst<WS>(k + 2 * nt, row16, n16, rank)] = v2;
      out4[r4d_gw_dst<WS>(k + 3 * nt, row16, n16, rank)] = v3;
    }
    for (; k < end; k += nt) {
      const int4 v = in4[k];
#pragma unroll
      for (int p = 0; p < NPEERS; ++p) ps[p][k] = v;
      out4[r4d_gw_dst<WS>(k, row16, n16, rank)] = v;
    }
  }

  // The wide family's flag discipline (2*seq space, one word per (block, source)), so this gather
  // can share an instance -- flags, counters, scratch -- with the wide all-reduce it runs beside.
  r4d_ar_handshake<WS>(peers, my_flags, b, rank, 2u * s, drain, acq, pub);

  // Each peer's slice, now staged in this rank's scratch at slot (parity, peer), into the places
  // that name it. Our own slot in our scratch is never written.
#pragma unroll
  for (int r = 0; r < WS; ++r) {
    if (r == rank) continue;
    const int4* ms = my_base + ((size_t)parity * WS + r) * (size_t)slot_stride16;
    int k = start + tid;
    for (; k + 3 * nt < end; k += 4 * nt) {
      out4[r4d_gw_dst<WS>(k,          row16, n16, r)] = ms[k];
      out4[r4d_gw_dst<WS>(k + nt,     row16, n16, r)] = ms[k + nt];
      out4[r4d_gw_dst<WS>(k + 2 * nt, row16, n16, r)] = ms[k + 2 * nt];
      out4[r4d_gw_dst<WS>(k + 3 * nt, row16, n16, r)] = ms[k + 3 * nt];
    }
    for (; k < end; k += nt) out4[r4d_gw_dst<WS>(k, row16, n16, r)] = ms[k];
  }
}

// --- host side ---
// The checks are the wide all-reduce's (ar_wide_launch) plus the gather's own row rule; the
// extents are enforced against the real allocations, as r4d_ar_wide.h requires.
template <int WS>
static void ar_gather_wide_launch(const long* peer_scratch, const long* peer_flags,
                                  long my_scratch, long my_flags, long seq_ctrs,
                                  long slot_stride16, long inp, long out, long n_elem, long dtype,
                                  long rank, long row_elems, long stream_i, long nblocks,
                                  long nthreads, long drain, long acq, long pub) {
  constexpr int NPEERS = WS - 1;
  static_assert(NPEERS <= R4D_AR_WIDE_MAX_PEERS, "npeers exceeds the peer bundle bound");

  if (rank < 0 || rank >= WS)
    throw std::runtime_error("all_gather: rank " + std::to_string(rank) +
                             " out of range for the " + std::to_string(WS) +
                             " ranks this entry point is compiled for");

  const int esize = (dtype == 2) ? 4 : 2;
  const long nbytes = (long)n_elem * esize;
  if (nbytes % 16 != 0) throw std::runtime_error("all_gather: n_elem*esize not 16B-aligned");
  const long n16l = nbytes / 16;
  if (n16l > (long)slot_stride16)
    throw std::runtime_error("all_gather: message (" + std::to_string(n16l) +
                             " 16B words) exceeds the per-source slot stride (" +
                             std::to_string(slot_stride16) + ")");
  const int n16 = (int)n16l;

  // One row of this rank's contribution, in 16-byte words. Zero means "one row", which is the
  // plain concatenation; anything else has to divide evenly or a row would straddle a word.
  const long rowb = (long)row_elems * esize;
  if (row_elems > 0 && (rowb % 16 != 0 || nbytes % rowb != 0))
    throw std::runtime_error("all_gather: row is not a whole number of 16B words");
  const int row16 = row_elems > 0 ? (int)(rowb / 16) : 0;

  int nb = (int)nblocks;
  if (nb < 1) nb = R4D_AR_NB_DESIGN;
  if (nb > n16) nb = n16;
  if (nb > R4D_AR_WIDE_MAX_BLOCKS) nb = R4D_AR_WIDE_MAX_BLOCKS;
  int nt = (int)nthreads;
  if (nt < 64) nt = 64;
  if (nt > 1024) nt = 1024;

  R4DArWidePeers<int4, NPEERS> peers{};
  for (int i = 0; i < NPEERS; ++i) {
    if (!peer_scratch[i] || !peer_flags[i])
      throw std::runtime_error("all_gather: null peer scratch/flag pointer at index " +
                               std::to_string(i));
    peers.scratch[i] = (int4*)peer_scratch[i];
    peers.flags[i] = (unsigned int*)peer_flags[i];
    peers.rank[i] = (i < (int)rank) ? i : i + 1;
  }

  const long slot_bytes = 2L * WS * (long)slot_stride16 * 16;
  const long flag_bytes = (long)nb * WS * (long)sizeof(unsigned int);
  r4d_ar_check_extent(my_scratch, slot_bytes, "all_gather", "my_scratch");
  r4d_ar_check_extent(my_flags, flag_bytes, "all_gather", "my_flags");
  r4d_ar_check_extent(seq_ctrs, 2L * R4D_AR_WIDE_MAX_BLOCKS * (long)sizeof(unsigned int),
                      "all_gather", "seq_ctrs");
  r4d_ar_check_extent(out, (long)WS * nbytes, "all_gather", "out");
  for (int i = 0; i < NPEERS; ++i) {
    r4d_ar_check_extent(peer_scratch[i], slot_bytes, "all_gather", "peer scratch");
    r4d_ar_check_extent(peer_flags[i], flag_bytes, "all_gather", "peer flags");
  }

  hipStream_t st = (hipStream_t)stream_i;
  r4d_ar_gather_wide_kernel<WS><<<nb, nt, 0, st>>>(
      (const int4*)inp, peers, (const int4*)my_scratch, (unsigned int*)my_flags, (int4*)out,
      (unsigned int*)seq_ctrs, n16, (int)slot_stride16, (int)rank, row16, (int)drain, (int)acq,
      (int)pub);
}

void r4d_ar_gather_3rank(long peer_scratch0, long peer_scratch1, long peer_flags0,
                         long peer_flags1, long my_scratch, long my_flags, long seq_ctrs,
                         long slot_stride16, long inp, long out, long n_elem, long dtype,
                         long rank, long row_elems, long stream, long nblocks, long nthreads,
                         long drain, long acq, long pub) {
  const long ps[2] = {peer_scratch0, peer_scratch1};
  const long pf[2] = {peer_flags0, peer_flags1};
  ar_gather_wide_launch<3>(ps, pf, my_scratch, my_flags, seq_ctrs, slot_stride16, inp, out,
                           n_elem, dtype, rank, row_elems, stream, nblocks, nthreads, drain, acq,
                           pub);
}
