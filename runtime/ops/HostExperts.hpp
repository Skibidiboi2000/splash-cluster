#pragma once

#include "metal/MetalBackend.hpp"

#include <cstdint>

namespace splash::ops {

struct ExpertMatrix;

// Routed experts of a prompt chunk of NemoChonk on the CPU's matrix unit, meanwhile the GPU runs the others: those
// latent_host_share took from it, which have the most routes. Two M1 Pros read prompts 8 % faster so.
struct HostExperts final {
  metal::MetalBuffer latent, grouped, tiles;
  // Rows of LATENT_WIDTH bf16, which latent_host_rows brings to their routes' places.
  metal::MetalBuffer out;

  [[nodiscard]] static bool runs(uint32_t format) noexcept;
  void run(const ExpertMatrix &expand, const ExpertMatrix &contract) const;
};

} // namespace splash::ops
