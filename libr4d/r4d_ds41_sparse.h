/* r4d_ds41_sparse.h -- launches and shape hooks of DeepSeek-V4.1's sparse ops; included by r4d_plugin.h
 * inside its extern "C". */
#ifndef R4D_DS41_SPARSE_H
#define R4D_DS41_SPARSE_H

/* Slice 100: the WMMA index_score gather's block plan for one kIwEB=128-entry segment
 * (16 blocks of 8). b0 is the segment's first global block index (a multiple of 16, so
 * the segment's 16 keep bits live in one word at bit offset b0 % 32); n_entries is how
 * many entries of the segment are inside C and reach (0..128). Writes the original
 * segment-relative entry offset (block * 8) of each kept block in ascending order and
 * returns the count. A block is listed when its keep bit is set and its first entry is
 * before n_entries; a block straddling n_entries is listed so the kernel dots its
 * in-reach entries and writes -inf for the rest. */
#if defined(__HIPCC__) || defined(__HIP__)
#define R4D_DS41_SPARSE_HD __host__ __device__
#else
#define R4D_DS41_SPARSE_HD
#endif
R4D_DS41_SPARSE_HD static inline int r4d_ds41_keep_plan8(
    const unsigned int* keep_row, int word_stride, int b0, int n_entries, int* out_pos) {
    if (!keep_row || n_entries <= 0) return 0;
    if (n_entries > 128) n_entries = 128;
    const unsigned int w = keep_row[(b0 >> 5) * word_stride];
    const unsigned int bits = (w >> (b0 & 31)) & 0xffffu;
    int n = 0;
    for (int i = 0; i < 16; ++i) {
        if (i * 8 >= n_entries) break;
        if ((bits >> i) & 1u) out_pos[n++] = i * 8;
    }
    return n;
}
#undef R4D_DS41_SPARSE_HD

/* r4d_ds41_sparse.hip */
int     r4d_rad_ds41_index_score(const RadArgs*, RadStream);
int     r4d_rad_ds41_index_candidates(const RadArgs*, RadStream);
int     r4d_rad_ds41_index_topk(const RadArgs*, RadStream);
int64_t r4d_rad_ds41_index_topk_scratch(const RadArgs*);
int     r4d_rad_ds41_attn_sparse_sink(const RadArgs*, RadStream);
int64_t r4d_rad_ds41_attn_sparse_sink_scratch(const RadArgs*);

/* r4d_ds41_sparse_shapes.inc */
int r4d_shape_index_score(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_index_candidates(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_index_topk(const RadParam*, int, int, RadOpdDesc*);
int r4d_shape_attn_sparse_sink(const RadParam*, int, int, RadOpdDesc*);

#endif
