// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <string_view>

#if defined(__CUDACC__)
#  define MUSE_LAYOUT_HD __host__ __device__
#else
#  define MUSE_LAYOUT_HD
#endif

namespace ninfer::ops::detail::sm70::muse_layout {

// The scope is a warp's 32 output rows and one 64-value K chunk. Within the
// tile, the two 16-byte vectors of each row are stored in separate planes;
// one warp issues one fully contiguous 512-byte load per vector. A third
// plane holds four original E4M3 bytes per row, independently from the codes.
inline constexpr int kRows = 32;
inline constexpr int kChunk = 64;
inline constexpr int kCodeHalf = 16;
inline constexpr int kCodeRow = 2 * kCodeHalf;
inline constexpr int kScaleRow = 4;

enum class Mode { automatic, disabled, required, invalid };
constexpr Mode parse_mode(const char* value) {
    if (value == nullptr) { return Mode::automatic; }
    if (std::string_view(value) == "0") { return Mode::disabled; }
    if (std::string_view(value) == "1") { return Mode::required; }
    return Mode::invalid;
}

constexpr bool eligible_profile(std::size_t ranks, bool draft_gemv_order, bool nvfp4_int8,
                                bool fast_prefill, std::size_t prefill, std::size_t limit) {
    return ranks == 2 && !draft_gemv_order && !nvfp4_int8 && !fast_prefill &&
           prefill > 0 && prefill <= limit;
}

// Repacking releases its scratch before serving. Do not make a tight-memory
// standard profile fail solely for a default speed optimization.
constexpr bool has_staging_headroom(std::size_t available, std::size_t scratch) {
    constexpr std::size_t spare = 64 * 1024 * 1024;
    return available >= scratch && available - scratch >= spare;
}

MUSE_LAYOUT_HD constexpr std::size_t tile_index(int row, int chunk, int chunks) {
    return static_cast<std::size_t>(row / kRows) * chunks + chunk;
}
MUSE_LAYOUT_HD constexpr std::size_t code_at(int row, int chunk, int chunks, int byte) {
    return tile_index(row, chunk, chunks) * kRows * kCodeRow +
           (byte / kCodeHalf) * kRows * kCodeHalf + (row % kRows) * kCodeHalf +
           byte % kCodeHalf;
}
MUSE_LAYOUT_HD constexpr std::size_t scale_at(int row, int chunk, int chunks) {
    return (tile_index(row, chunk, chunks) * kRows + (row % kRows)) * kScaleRow;
}
MUSE_LAYOUT_HD constexpr std::size_t original_code_at(int row, int chunk, int chunks) {
    return (static_cast<std::size_t>(row) * chunks + chunk) * kCodeRow;
}
MUSE_LAYOUT_HD constexpr std::size_t original_scale_at(int row, int chunk, int chunks) {
    // Original block_scale_k16_m128x4_v1: one 128-row/4-group scale tile.
    const int within128 = row & 127;
    return (static_cast<std::size_t>(row >> 7) * chunks + chunk) * 512 +
           (within128 & 31) * 16 + (within128 >> 5) * kScaleRow;
}

} // namespace ninfer::ops::detail::sm70::muse_layout
#undef MUSE_LAYOUT_HD
