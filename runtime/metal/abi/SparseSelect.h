#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/ExecutionGeometry.h"

#ifdef __METAL_VERSION__
inline uint sparse_address(device const uint *pages, uint position) {
  constexpr uint size = SPLASH_TARGET_KV_BLOCK_TOKENS;
  return pages[position / size] * size + position % size;
}
#endif

#define SPARSE_SELECT_THREADS 256u
#define SPARSE_SELECT_BINS 2048u
#define SPARSE_SELECT_MAX_SHARDS 64u
#define SPARSE_SELECT_MAX_CANDS 16384u
#define SPARSE_SELECT_HEADER_BYTES 72u
#define SPARSE_SELECT_GRID_SHARDED_OFFSET 48u
#define SPARSE_SELECT_GRID_ROWS_OFFSET 60u
#define SPARSE_SELECT_SAMPLE_KEYS 4096u
#define SPARSE_SELECT_SAMPLE_RUN 8u
#define SPARSE_SELECT_SAMPLE_TARGET 3u // Survivor target, in multiples of top_k.
#define SPARSE_SELECT_SAMPLED_KEYS 98304u // Longer contexts select from a sampled cutoff.

// The first key of the sample's run `run` in a row of `length` keys. Neighbours score alike: many short runs, spread
// evenly over the row.
inline uint32_t sparse_select_sample_run(uint32_t run, uint32_t length) {
  return static_cast<uint32_t>(uint64_t{run} * (length - SPARSE_SELECT_SAMPLE_RUN) /
                               (SPARSE_SELECT_SAMPLE_KEYS / SPARSE_SELECT_SAMPLE_RUN - 1u));
}

inline uint32_t sparse_select_row_bytes(uint32_t shards) {
  return SPARSE_SELECT_HEADER_BYTES + shards * SPARSE_SELECT_BINS * 4u + SPARSE_SELECT_MAX_CANDS * 2u * 4u;
}

struct SparseSelectHeader {
  uint32_t prefix;      // Matched prefix bits (top 11 or top 22 bits).
  uint32_t mask;        // Bitmask of matched prefix (0xffe00000 or 0xfffffc00).
  uint32_t wanted;      // Needed elements from the threshold bin.
  uint32_t bin_count;   // Total elements in the threshold bin.
  uint32_t above_total; // Total elements strictly above the threshold bin.
  uint32_t refined;     // 0 = 11-bit prefix, 1 = 22-bit refined prefix, 2 = sampled list.
  uint32_t cutoff;      // Order-key cutoff estimated from the sample.
  uint32_t fallback;    // 1 = the row runs the full path: its list was short or overflowed.
  // Offset 32: atomic cursors for lock-free gather.
  uint32_t gt_cursor;
  uint32_t cand_cursor;
  uint32_t pad0;
  uint32_t pad1;
  // Offset 48: row 0 only, the full path's grids, {shards, rows, 1} or {0, 0, 0}.
  uint32_t grid_sharded[3];
  uint32_t grid_rows[3];
};
static_assert(sizeof(SparseSelectHeader) == SPARSE_SELECT_HEADER_BYTES,
              "the sparse selection header is 72 bytes on both sides");

struct SparseSelectParams {
  uint32_t first_position;
  uint32_t score_stride;
  uint32_t top_k;
  uint32_t shards;
  uint32_t row_scratch_bytes;
};

struct SparseSelectDecideParams {
  uint32_t top_k;
  uint32_t shards;
  uint32_t rows;
  uint32_t row_scratch_bytes;
};

#define SPARSE_INDEX_WIDTH 128u
#define SPARSE_INDEX_HEADS 4u
#define SPARSE_QUERY_HEADS 16u
#define SPARSE_MQA_WIDTH 256u
#define SPARSE_KEYS 2048u
#define SPARSE_MQA_SPLIT_KEYS 128u
#define SPARSE_MQA_MAX_SPLITS 16u

struct SparseRows {
  uint32_t first_position;
  uint32_t rows;
  uint32_t score_stride;
  uint32_t splits;
  uint32_t slot_bias;
};

#define SPARSE_MAX_BATCH_ROWS 32u

struct SparseRowMeta {
  uint32_t position;
  uint32_t page_table;
  uint32_t src_row;
  uint32_t pad;
};

struct SparseBatchRows {
  uint32_t total_rows;
  uint32_t score_stride;
  uint32_t splits;
  uint32_t slot_bias;
  SparseRowMeta row[SPARSE_MAX_BATCH_ROWS];
};

struct SparseBatchSelectParams {
  uint32_t score_stride;
  uint32_t top_k;
  uint32_t shards;
  uint32_t row_scratch_bytes;
  uint32_t lengths[SPARSE_MAX_BATCH_ROWS];
  uint32_t dst_rows[SPARSE_MAX_BATCH_ROWS];
};
