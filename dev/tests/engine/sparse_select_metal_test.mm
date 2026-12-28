#include "TestBuffers.hpp"
#include "TestChecks.hpp"
#include "ops/SparseSelect.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using splash::metal::CommandGraph;
using splash::metal::MetalBackend;
using splash::ops::SparseSelect;
using namespace splash::test;

enum class Shape { Random, Normal, Zeros, SparseZeros, Equal, Ascending, Descending, Cluster, Overflow };

// The scores of one row: random integers, max(0, normal) sums with zeros,
// all equal, sorted, a short run of large keys the sample misses, or a mass
// of keys above the cutoff that overflows a candidate list.
void fillShape(float *s, uint32_t end, Shape shape, uint32_t row, std::mt19937 &rng) {
  std::normal_distribution<float> normal(0.0f, 1.0f);
  switch (shape) {
    case Shape::Random:
      for (uint32_t i = 0; i < end; ++i) s[i] = float(int(rng() % 8191) - 7000);
      s[0] = 9000.0F;
      s[end - 1] = 8000.0F;
      break;
    case Shape::Normal:
      for (uint32_t i = 0; i < end; ++i) s[i] = normal(rng);
      break;
    case Shape::Zeros:
      for (uint32_t i = 0; i < end; ++i) {
        float sum = 0.0f;
        for (uint32_t j = 0; j < 4; ++j) sum += std::max(0.0f, normal(rng));
        s[i] = sum;
      }
      break;
    case Shape::SparseZeros:
      for (uint32_t i = 0; i < end; ++i) s[i] = i % 2 ? 0.0F : -0.0F;
      for (uint32_t i = 0; i < std::min<uint32_t>(end, 1000u); ++i) s[i * 7 % end] = 1.0F + float(i);
      break;
    case Shape::Equal:
      for (uint32_t i = 0; i < end; ++i) s[i] = 1.5F;
      break;
    case Shape::Ascending:
      for (uint32_t i = 0; i < end; ++i) s[i] = float(i) * 0.001F;
      break;
    case Shape::Descending:
      for (uint32_t i = 0; i < end; ++i) s[i] = float(end - i) * 0.001F;
      break;
    case Shape::Cluster:
      // A short run of large keys, too few for the selection, among equal ones: the list overflows.
      for (uint32_t i = 0; i < end; ++i) s[i] = 0.0F;
      for (uint32_t i = 150; i < std::min<uint32_t>(end, 214u); ++i) s[i] = 1000.0F + float(i + row);
      break;
    case Shape::Overflow:
      // A quarter of the keys tied well above the rest: the sample's cutoff
      // leaves more than SPARSE_SELECT_MAX_CANDS survivors.
      for (uint32_t i = 0; i < end; ++i) s[i] = i % 4 == 0 ? 20.0F : 1.0F;
      break;
  }
}

uint32_t shardsFor(uint64_t keys, uint32_t rows) {
  const uint32_t perRowCap = std::max<uint32_t>(1u, 256u / rows);
  const uint32_t byLength = static_cast<uint32_t>(std::min<uint64_t>(SPARSE_SELECT_MAX_SHARDS, (keys + 4095) / 4096));
  return std::clamp<uint32_t>(std::min(byLength, perRowCap), 1u, SPARSE_SELECT_MAX_SHARDS);
}

const SparseSelectHeader *rowHeader(const splash::metal::MetalBuffer &scratch, uint32_t keys, uint32_t rows,
                                    uint32_t row) {
  const uint32_t bytes = sparse_select_row_bytes(shardsFor(keys, rows));
  return reinterpret_cast<const SparseSelectHeader *>(static_cast<const uint8_t *>(scratch.contents()) +
                                                      uint64_t{row} * bytes);
}

void verifyRow(const float *s, uint32_t end, uint32_t count, const uint32_t *indices, uint32_t row, const char *what) {
  std::vector<uint32_t> expected(end);
  std::iota(expected.begin(), expected.end(), 0u);
  std::partial_sort(expected.begin(), expected.begin() + count, expected.end(), [&](uint32_t a, uint32_t b) {
    return s[a] == s[b] ? a < b : s[a] > s[b];
  });
  expected.resize(count);
  std::sort(expected.begin(), expected.end());
  for (uint32_t i = 0; i < count; ++i) {
    const auto got = indices[i];
    if (expected[i] != got)
      throw std::runtime_error(std::string(what) + ": row " + std::to_string(row) + " selected key " +
                               std::to_string(got) + " at index " + std::to_string(i) + ", expected " +
                               std::to_string(expected[i]));
  }
}

void checkRows(MetalBackend &backend, uint32_t first, uint32_t rows, uint32_t count, bool tied, bool sharded = false) {
  const uint32_t stride = first + rows + 3;
  const auto scores = sharedBuffer(backend, uint64_t{rows} * stride * sizeof(float));
  const auto selected = sharedBuffer(backend, uint64_t{rows} * count * sizeof(uint32_t));
  const auto scratch = sharded ? sharedBuffer(backend, SparseSelect::scratchBytes(rows, count))
                               : splash::metal::MetalBuffer{};
  auto *values = static_cast<float *>(scores.contents());
  const auto *indices = static_cast<const uint32_t *>(selected.contents());
  std::mt19937 rng(481);
  for (uint32_t row = 0; row < rows; ++row) {
    auto *s = values + row * stride;
    const uint32_t end = first + row + 1;
    for (uint32_t i = 0; i < end; ++i)
      s[i] = tied ? (i % 2 ? 0.0F : -0.0F) : float(int(rng() % 8191) - 7000);
    if (!tied) {
      s[0] = 9000.0F;
      s[end - 1] = 8000.0F;
    }
    std::fill(s + end, s + stride, 10000.0F);
  }

  CommandGraph graph;
  SparseSelect::add(graph, scores, selected, rows, {first, stride, count, 1, 0}, scratch);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  for (uint32_t row = 0; row < rows; ++row)
    verifyRow(values + row * stride, first + row + 1, count, indices + row * count, row, "sharded selection");
}

// `fallback`: -1 = do not check, 0 = the sampled path must not fall back,
// 1 = every row must fall back to the full path.
void checkShape(MetalBackend &backend, Shape shape, uint32_t length, uint32_t rows, uint32_t count, int fallback) {
  const uint32_t first = length - rows;
  const uint32_t stride = first + rows + 3;
  const auto scores = sharedBuffer(backend, uint64_t{rows} * stride * sizeof(float));
  const auto selected = sharedBuffer(backend, uint64_t{rows} * count * sizeof(uint32_t));
  const auto scratch = sharedBuffer(backend, SparseSelect::scratchBytes(rows, count));
  std::fill_n(static_cast<uint8_t *>(scratch.contents()), scratch.sizeBytes(), uint8_t{0});
  auto *values = static_cast<float *>(scores.contents());
  std::mt19937 rng(481);
  for (uint32_t row = 0; row < rows; ++row) {
    auto *s = values + row * stride;
    fillShape(s, first + row + 1, shape, row, rng);
    std::fill(s + first + row + 1, s + stride, 10000.0F);
  }
  CommandGraph graph;
  SparseSelect::add(graph, scores, selected, rows, {first, stride, count, 1, 0}, scratch);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *indices = static_cast<const uint32_t *>(selected.contents());
  const std::string what = "shape " + std::to_string(int(shape)) + " at " + std::to_string(length) + " keys, " +
                           std::to_string(rows) + " rows";
  for (uint32_t row = 0; row < rows; ++row)
    verifyRow(values + row * stride, first + row + 1, count, indices + row * count, row, what.c_str());
  if (fallback >= 0) {
    for (uint32_t row = 0; row < rows; ++row) {
      const SparseSelectHeader *h = rowHeader(scratch, length, rows, row);
      if (fallback) {
        require(h->fallback == 1u, (what + ": the fallback did not run on row " + std::to_string(row)).c_str());
      } else {
        require(h->fallback == 0u && h->refined == 2u,
                (what + ": the sampled path did not run, or fell back, on row " + std::to_string(row)).c_str());
      }
    }
  }
}

void checkBatch(MetalBackend &backend, const std::vector<Shape> &shapes, const std::vector<uint32_t> &lengths,
                const std::vector<uint32_t> &dstRows, uint32_t count, int fallback) {
  const uint32_t rows = static_cast<uint32_t>(lengths.size());
  const uint32_t stride = *std::max_element(lengths.begin(), lengths.end());
  uint32_t maxDst = 0;
  for (const uint32_t d : dstRows) maxDst = std::max(maxDst, d);
  const auto scores = sharedBuffer(backend, uint64_t{rows} * stride * sizeof(float));
  const auto selected = sharedBuffer(backend, uint64_t{maxDst + 1} * count * sizeof(uint32_t));
  const auto scratch = sharedBuffer(backend, SparseSelect::scratchBytes(rows, count));
  std::fill_n(static_cast<uint8_t *>(scratch.contents()), scratch.sizeBytes(), uint8_t{0});
  auto *values = static_cast<float *>(scores.contents());
  std::mt19937 rng(481);
  SparseBatchSelectParams p{stride, count, 1, 0, {}, {}};
  for (uint32_t row = 0; row < rows; ++row) {
    auto *s = values + row * stride;
    fillShape(s, lengths[row], shapes[row], row, rng);
    std::fill(s + lengths[row], s + stride, 10000.0F);
    p.lengths[row] = lengths[row];
    p.dst_rows[row] = dstRows[row];
  }
  CommandGraph graph;
  SparseSelect::addBatch(graph, scores, selected, rows, p, scratch);
  static_cast<void>(backend.submitCommandAsync(graph.dispatches()).wait());
  const auto *indices = static_cast<const uint32_t *>(selected.contents());
  for (uint32_t row = 0; row < rows; ++row) {
    verifyRow(values + row * stride, lengths[row], count, indices + dstRows[row] * count, row, "batched selection");
    if (fallback >= 0) {
      const SparseSelectHeader *h = rowHeader(scratch, stride, rows, row);
      if (fallback) {
        require(h->fallback == 1u, ("batch: the fallback did not run on row " + std::to_string(row)).c_str());
      } else {
        require(h->fallback == 0u && h->refined == 2u,
                ("batch: the sampled path did not run, or fell back, on row " + std::to_string(row)).c_str());
      }
    }
  }
}

void bounds(MetalBackend &backend) {
  const std::array extents{BufferExtent{0, (12 + 9) * sizeof(float), sizeof(float), "sparse scores"},
                           BufferExtent{1, 2 * 4 * sizeof(uint32_t), sizeof(uint32_t), "sparse positions"}};
  requireExtents(backend, extents, [](CommandGraph &graph, const auto &buffers) {
    SparseSelect::add(graph, buffers[0], buffers[1], 2, {7, 12, 4, 1, 0});
  });
  for (const auto p : {SparseSelectParams{7, 8, 4, 1, 0}, {7, 12, 9, 1, 0}, {7, 12, 0, 1, 0},
                       {UINT32_MAX, UINT32_MAX, 1, 1, 0}}) {
    CommandGraph refused;
    rejects([&] { SparseSelect::add(refused, {}, {}, 2, p); }, "invalid sparse selection range",
            "invalid selection encoded");
    require(refused.empty(), "invalid selection left a dispatch");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::invalid_argument("usage: sparse-select METALLIB");
    MetalBackend backend(argv[1]);
    bounds(backend);
    checkRows(backend, 0, 7, 1, false);
    checkRows(backend, 2047, 19, 2048, false);
    checkRows(backend, 8191, 3, 2048, true);
    checkRows(backend, 1048574, 2, 2048, false);
    checkRows(backend, 16384, 4, 2048, false, true);
    checkRows(backend, 16384, 3, 2048, true, true);
    checkRows(backend, 1048574, 2, 2048, false, true);
    // Lengths across the single-kernel, full-path and sampled-path ranges, at 1, 4 and 64 rows.
    for (const uint32_t rows : {1u, 4u, 64u}) {
      for (const uint32_t length : {8193u, 32768u, 131072u, 300032u, 1048576u}) {
        const bool sampled = length > SPARSE_SELECT_SAMPLED_KEYS;
        checkShape(backend, Shape::Normal, length, rows, SPARSE_KEYS, sampled ? 0 : -1);
      }
    }
    for (const uint32_t rows : {1u, 4u}) {
      for (const uint32_t length : {8193u, 32768u, 131072u, 300032u, 1048576u}) {
        const bool sampled = length > SPARSE_SELECT_SAMPLED_KEYS;
        for (const Shape shape : {Shape::Random, Shape::Normal, Shape::Zeros}) {
          checkShape(backend, shape, length, rows, SPARSE_KEYS, sampled ? 0 : -1);
        }
        // A short run of large keys the sample misses, few keys above zero, all
        // equal and an overflowing list all fall back; sorted rows either fall
        // back or list their true top keys, both exact.
        for (const Shape shape : {Shape::SparseZeros, Shape::Equal, Shape::Cluster, Shape::Overflow}) {
          checkShape(backend, shape, length, rows, SPARSE_KEYS, sampled ? 1 : -1);
        }
        for (const Shape shape : {Shape::Ascending, Shape::Descending}) {
          checkShape(backend, shape, length, rows, SPARSE_KEYS, -1);
        }
      }
    }
    // Rows of different lengths and output rows in one batch: ordinary, falling
    // back, and one with a row that falls back among rows that do not.
    checkBatch(backend, {Shape::Normal, Shape::Normal, Shape::Normal, Shape::Normal, Shape::Normal, Shape::Normal},
               {2048u, 8193u, 32768u, 131072u, 300032u, 1048576u}, {5u, 3u, 1u, 0u, 2u, 4u}, SPARSE_KEYS, 0);
    checkBatch(backend, {Shape::Normal, Shape::Equal, Shape::Normal, Shape::Cluster},
               {131072u, 131072u, 300032u, 131072u}, {2u, 0u, 3u, 1u}, SPARSE_KEYS, -1);
    checkBatch(backend, {Shape::Normal, Shape::Normal, Shape::Zeros}, {2048u, 8193u, 32768u}, {2u, 0u, 1u},
               SPARSE_KEYS, -1);
    std::cout << "sparse selection passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
