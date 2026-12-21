// SPDX-License-Identifier: Apache-2.0
#pragma once

// Runtime-only A/B for Muse's two SM70 NVFP4 MLP projections. The on-disk tensor's
// E2M1 nibbles, E4M3 block scales and trailing FP32 divisors retain their values.
#include "core/arena.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::detail::sm70 {
[[nodiscard]] bool supports_muse_mlp_tiles(std::span<const Weight> weights, bool check_headroom);
void prepare_muse_mlp_tiles(std::span<const Weight> weights, std::size_t rank, bool probe,
                            cudaStream_t stream);
void project_muse_mlp_tile(const Tensor& x, const Weight& w, float* out, WorkspaceArena& scratch,
                           cudaStream_t stream);
} // namespace ninfer::ops::detail::sm70
