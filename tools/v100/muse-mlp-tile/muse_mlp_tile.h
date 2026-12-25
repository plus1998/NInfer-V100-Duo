// SPDX-License-Identifier: Apache-2.0
#pragma once

// Runtime layout and narrow SM70 NVFP4 projections for Muse. The on-disk tensor's
// E2M1 nibbles, E4M3 block scales and trailing FP32 divisors retain their values.
#include "core/arena.h"
#include "core/weight.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace ninfer::ops::detail::sm70 {
[[nodiscard]] bool supports_muse_mlp_tiles(std::span<const Weight> weights, bool check_headroom, bool independent = false);
void prepare_muse_mlp_tiles(std::span<const Weight> weights, std::size_t rank, bool probe,
                            cudaStream_t stream, bool independent = false);
void prepare_muse_attention_tiles(std::span<const Weight> weights, std::size_t rank, bool probe, cudaStream_t stream);
void project_muse_mlp_tile(const Tensor& x, const Weight& w, float* out, WorkspaceArena& scratch,
                           cudaStream_t stream);
// A wide prompt may reuse one decoded weight slab across independent 512-row
// columns, retaining the original GEMM and saturation arithmetic per tile.
void project_muse_mlp_reuse(const Tensor& x, const Weight& w, float* out,
                            WorkspaceArena& scratch, cudaStream_t stream);
void project_muse_mlp_tile_bf16(const Tensor& x, const Weight& w, void* out, WorkspaceArena& scratch,
                               cudaStream_t stream);
void muse_draft_peer_copy(void* dst, const void* src, std::size_t bytes, cudaStream_t stream);
void muse_head_merge(void* dst, const void* src, int rows, int full, int first, int cols, cudaStream_t stream);
} // namespace ninfer::ops::detail::sm70
