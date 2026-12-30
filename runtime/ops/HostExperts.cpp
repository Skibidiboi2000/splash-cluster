#define ACCELERATE_NEW_LAPACK
#include "ops/HostExperts.hpp"

#include "metal/abi/LatentExperts.h"
#include "metal/abi/QuantFormat.h"
#include "metal/abi/QuantTables.h"
#include "ops/HybridText.hpp"

#include <Accelerate/Accelerate.h>
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <pthread/qos.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

namespace splash::ops {
namespace {

uint16_t bf16(float value) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  return uint16_t((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}
float widen(uint16_t value) noexcept { return std::bit_cast<float>(uint32_t{value} << 16); }

// Where the sign of each of a group's 32 elements lies in its plane0 bytes: a byte and a bit of it.
struct Signs final {
  std::array<uint8_t, 32> byte{}, bit{};
};
// quant_formats.h's quant_xxs_negated, over the word at byte `first` after quant_xxs_signs.
constexpr Signs xxsSigns(uint32_t first) {
  Signs s;
  for (uint32_t e = 0; e < 32; ++e) {
    const uint32_t c = (e & 15) >> 2, at = 4 * (c & 1) + (c >> 1) + 8 * ((e >> 1) & 1) + 2 * (e >> 4) + 16 * (e & 1);
    s.byte[e] = uint8_t(first + at / 8);
    s.bit[e] = uint8_t(1u << (at % 8));
  }
  return s;
}
// Element 8l + k's at bit k of byte first + l.
constexpr Signs byteSigns(uint32_t first) {
  Signs s;
  for (uint32_t e = 0; e < 32; ++e) {
    s.byte[e] = uint8_t(first + e / 8);
    s.bit[e] = uint8_t(1u << (e % 8));
  }
  return s;
}
constexpr Signs iq3sSigns() {
  Signs s;
  for (uint32_t e = 0; e < 32; ++e) {
    s.byte[e] = uint8_t(4 * ((e & 15) >> 2) + 2);
    s.bit[e] = uint8_t(1u << ((e & 3) + 4 * (e >> 4)));
  }
  return s;
}

// A group's plane0 bytes with its signs where `Signs` says, its 32 magnitudes, and the scales of its two halves over d.
struct Group final {
  uint8x16_t bytes;
  uint32_t words[8];
  float low, high;
};

struct IQ3XXS final {
  static constexpr uint32_t format = GGUF_FMT_IQ3XXS;
  static constexpr Signs signs = xxsSigns(8);
  static Group load(const uint8_t *p, const uint8_t *) noexcept {
    Group g;
    uint32_t word;
    std::memcpy(&word, p + 8, 4);
    for (uint32_t c = 0; c < 4; ++c) {
      g.words[c] = kIQ3XXSGrid[p[2 * c]];
      g.words[4 + c] = kIQ3XXSGrid[p[2 * c + 1]];
    }
    g.low = g.high = 0.25F * float(1 + 2 * (word & 15));
    g.bytes = vreinterpretq_u8_u32(vdupq_n_u32(word ^ std::rotl(word, 4)));
    return g;
  }
};
struct IQ2XXS final {
  static constexpr uint32_t format = GGUF_FMT_IQ2XXS;
  static constexpr Signs signs = xxsSigns(4);
  static Group load(const uint8_t *p, const uint8_t *) noexcept {
    Group g;
    uint32_t word;
    std::memcpy(&word, p + 4, 4);
    for (uint32_t l = 0; l < 4; ++l) std::memcpy(g.words + 2 * l, &kIQ2XXSGrid[p[2 * (l & 1) + (l >> 1)]], 8);
    g.low = g.high = 0.125F * float(1 + 2 * (word & 15));
    g.bytes = vreinterpretq_u8_u32(vdupq_n_u32(word ^ std::rotl(word, 4)));
    return g;
  }
};
void iq2Scales(Group &g, uint8_t scales) noexcept {
  g.low = 0.125F * float(1 + 2 * (scales & 15));
  g.high = 0.125F * float(1 + 2 * (scales >> 4));
}
struct IQ2XS final {
  static constexpr uint32_t format = GGUF_FMT_IQ2XS;
  static constexpr Signs signs = byteSigns(0);
  static Group load(const uint8_t *p, const uint8_t *q) noexcept {
    Group g;
    uint32_t negative = 0;
    for (uint32_t l = 0; l < 4; ++l) {
      uint16_t entry;
      std::memcpy(&entry, p + 2 * l, 2);
      const uint32_t seven = entry >> 9;
      std::memcpy(g.words + 2 * l, &kIQ2XSGrid[entry & 511], 8);
      negative |= (seven | uint32_t(std::popcount(seven) & 1) << 7) << (8 * l);
    }
    iq2Scales(g, q[0]);
    g.bytes = vreinterpretq_u8_u32(vdupq_n_u32(negative));
    return g;
  }
};
struct IQ2S final {
  static constexpr uint32_t format = GGUF_FMT_IQ2S;
  static constexpr Signs signs = byteSigns(4);
  static Group load(const uint8_t *p, const uint8_t *q) noexcept {
    Group g;
    for (uint32_t l = 0; l < 4; ++l)
      std::memcpy(g.words + 2 * l, &kIQ2SGrid[p[l] | uint32_t((q[0] >> (2 * l)) & 3) << 8], 8);
    iq2Scales(g, q[1]);
    g.bytes = vcombine_u8(vld1_u8(p), vdup_n_u8(0));
    return g;
  }
};
struct IQ3S final {
  static constexpr uint32_t format = GGUF_FMT_IQ3S;
  static constexpr Signs signs = iq3sSigns();
  static Group load(const uint8_t *p, const uint8_t *q) noexcept {
    Group g;
    uint16_t high;
    std::memcpy(&high, q, sizeof(high));
    uint8_t signs[16] = {};
    for (uint32_t c = 0; c < 4; ++c) {
      uint16_t grid;
      std::memcpy(&grid, p + 2 * c, sizeof(grid));
      const uint32_t ninth = (high >> (2 * c)) & 3;
      g.words[c] = kIQ3SGrid[(grid & 0xFF) | ((ninth & 1) << 8)];
      g.words[4 + c] = kIQ3SGrid[((grid >> 8) & 0xFF) | ((ninth & 2) << 7)];
      signs[4 * c + 2] = p[8 + c];
    }
    g.low = g.high = float(1 + 2 * ((high >> 8) & 15));
    g.bytes = vld1q_u8(signs);
    return g;
  }
};

constexpr uint32_t kRows = 128;
static_assert(kRows % QUANT_TILE_ROWS == 0 && LATENT_WIDTH % kRows == 0 && LATENT_HIDDEN % kRows == 0);

// kRows rows of a matrix, from `first` on, as floats.
template <class F> void unpack(const ExpertMatrix &m, uint64_t first, uint32_t inputs, float *out) noexcept {
  constexpr const QuantFormat &f = kQuantFormats[F::format];
  const auto *p0 = static_cast<const uint8_t *>(m.codes.contents()), *meta = static_cast<const uint8_t *>(m.scales.contents());
  const auto *p1 = f.plane1_bytes ? static_cast<const uint8_t *>(m.plane1.contents()) : p0;
  const uint32_t groups = inputs / 32;
  const uint8x16_t at[2] = {vld1q_u8(F::signs.byte.data()), vld1q_u8(F::signs.byte.data() + 16)};
  const uint8x16_t bit[2] = {vld1q_u8(F::signs.bit.data()), vld1q_u8(F::signs.bit.data() + 16)};
  for (uint32_t tile = 0; tile < kRows; tile += QUANT_TILE_ROWS)
    for (uint32_t g = 0; g < groups; ++g) {
      const uint64_t index = quant_tile_index(uint32_t(first + tile), g, groups);
      const uint64_t unit = quant_tile_index(uint32_t(first + tile), g / f.meta_groups, groups / f.meta_groups);
      for (uint32_t r = 0; r < QUANT_TILE_ROWS; ++r) {
        const Group group = F::load(p0 + (index + r) * f.plane0_bytes, p1 + (index + r) * f.plane1_bytes);
        __fp16 d;
        std::memcpy(&d, meta + (unit + r) * f.meta_bytes, 2);
        float *to = out + uint64_t{tile + r} * inputs + g * 32;
        for (uint32_t half = 0; half < 2; ++half) {
          const uint8x16_t negative = vtstq_u8(vqtbl1q_u8(group.bytes, at[half]), bit[half]);
          const uint8x16_t magnitude = vreinterpretq_u8_u32(vld1q_u32(group.words + 4 * half));
          const int8x16_t v = vreinterpretq_s8_u8(vsubq_u8(veorq_u8(magnitude, negative), negative));
          const float scale = float(d) * (half ? group.high : group.low);
          const int16x8_t w[2] = {vmovl_s8(vget_low_s8(v)), vmovl_high_s8(v)};
          for (uint32_t i = 0; i < 2; ++i) {
            vst1q_f32(to + 16 * half + 8 * i, vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(w[i]))), scale));
            vst1q_f32(to + 16 * half + 8 * i + 4, vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(w[i])), scale));
          }
        }
      }
    }
}

using Unpack = void (*)(const ExpertMatrix &, uint64_t, uint32_t, float *) noexcept;
Unpack unpackOf(uint32_t format) noexcept {
  switch (format) {
  case GGUF_FMT_IQ3XXS: return unpack<IQ3XXS>;
  case GGUF_FMT_IQ2XXS: return unpack<IQ2XXS>;
  case GGUF_FMT_IQ2XS: return unpack<IQ2XS>;
  case GGUF_FMT_IQ2S: return unpack<IQ2S>;
  case GGUF_FMT_IQ3S: return unpack<IQ3S>;
  default: return nullptr;
  }
}

// latent_activation.h's clamped_square of every bf16, as the kernels round it.
const std::vector<float> &activation() {
  static const std::vector<float> table = [] {
    std::vector<float> values(1 << 16);
    for (uint32_t bits = 0; bits < values.size(); ++bits) {
      const float value = 16.0F * std::tanh(std::max(0.0F, widen(uint16_t(bits))) / 16.0F);
      values[bits] = widen(bf16(value * value));
    }
    return values;
  }();
  return table;
}

// out[rows, outputs] = in[rows, inputs] x the expert's matrix.
void product(const ExpertMatrix &m, uint32_t expert, uint32_t inputs, uint32_t outputs, uint32_t rows, const float *in,
             float *weights, float *out) noexcept {
  const Unpack unpack = unpackOf(m.format);
  for (uint32_t first = 0; first < outputs; first += kRows) {
    unpack(m, uint64_t{expert} * outputs + first, inputs, weights);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, int(rows), int(kRows), int(inputs), 1.0F, in, int(inputs),
                weights, int(inputs), 0.0F, out + first, int(outputs));
  }
}

} // namespace

bool HostExperts::runs(uint32_t format) noexcept { return unpackOf(format) != nullptr; }

void HostExperts::run(const ExpertMatrix &expand, const ExpertMatrix &contract) const {
  struct Tile final {
    uint32_t expert, first, rows, place;
  };
  const auto *descs = static_cast<const Tile *>(tiles.contents());
  // latent_group's header: the GPU's tiles, and all of them.
  const uint32_t from = descs[0].first, to = descs[0].place;
  constexpr uint32_t kMost = 256;
  const auto *routes = static_cast<const uint32_t *>(grouped.contents());
  // A route and its row of `out`. An expert's go by route, as latent_group leaves them in no order of their own and a
  // row's last bits depend on the rows beside it.
  struct Row final {
    uint32_t route, place;
  };
  std::vector<Row> order;
  struct Part final {
    uint32_t expert, first, rows;
  };
  std::vector<Part> parts;
  for (uint32_t t = from; t < to;) {
    const uint32_t expert = descs[2 + t].expert, first = uint32_t(order.size());
    for (; t < to && descs[2 + t].expert == expert; ++t)
      for (uint32_t r = 0; r < descs[2 + t].rows; ++r)
        order.push_back({routes[descs[2 + t].first + r], descs[2 + t].place + r});
    std::ranges::sort(order.begin() + first, order.end(), {}, &Row::route);
    for (uint32_t at = first; at < order.size(); at += kMost)
      parts.push_back({expert, at, std::min(kMost, uint32_t(order.size()) - at)});
  }
  // Those with the most rows first, so that the cores end together.
  std::ranges::stable_sort(parts, std::greater{}, &Part::rows);
  const std::vector<float> &square = activation();
  const auto *x = static_cast<const uint16_t *>(latent.contents());
  auto *y = static_cast<uint16_t *>(out.contents());
  const Part *each = parts.data();
  const Row *ordered = order.data();
  dispatch_apply(parts.size(), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
    static thread_local std::vector<float> weights(uint64_t{kRows} * LATENT_HIDDEN), rows(kMost * LATENT_WIDTH),
        hidden(kMost * LATENT_HIDDEN);
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    const Part &part = each[i];
    const Row *own = ordered + part.first;
    for (uint32_t r = 0; r < part.rows; ++r) {
      const uint16_t *row = x + uint64_t{own[r].route / LATENT_ROUTES} * LATENT_WIDTH;
      for (uint32_t c = 0; c < LATENT_WIDTH; ++c) rows[r * LATENT_WIDTH + c] = widen(row[c]);
    }
    product(expand, part.expert, LATENT_WIDTH, LATENT_HIDDEN, part.rows, rows.data(), weights.data(), hidden.data());
    for (uint32_t c = 0; c < part.rows * LATENT_HIDDEN; ++c) hidden[c] = square[bf16(hidden[c])];
    product(contract, part.expert, LATENT_HIDDEN, LATENT_WIDTH, part.rows, hidden.data(), weights.data(), rows.data());
    for (uint32_t r = 0; r < part.rows; ++r) {
      uint16_t *made = y + uint64_t{own[r].place} * LATENT_WIDTH;
      for (uint32_t c = 0; c < LATENT_WIDTH; ++c) made[c] = bf16(rows[r * LATENT_WIDTH + c]);
    }
  });
}

} // namespace splash::ops
