#include "muse_tile_layout.h"

#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

using namespace ninfer::ops::detail::sm70::muse_layout;

static float value(std::uint8_t code) {
    constexpr float data[8] {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    return (code & 8) ? -data[code & 7] : data[code & 7];
}
static float scale(std::uint8_t b) {
    assert(b <= 126);
    const int m = b & 7, e = b >> 3;
    return std::ldexp(e ? float(8 + m) : float(m), (e ? e : 1) - 10);
}
static void check(int n, int k) {
    const int chunks = k / 64;
    const std::size_t cb = std::size_t(n) * k / 2, sb = std::size_t(n) * k / 16;
    std::vector<std::uint8_t> old(cb + sb + 8), packed(old.size(), 0xff), seen(cb + sb);
    std::uint32_t s = 27;
    for (std::size_t j = 0; j < old.size(); ++j) {
        s = 1664525u * s + 1013904223u;
        old[j] = static_cast<std::uint8_t>((s >> 18) % (j < cb ? 256 : 127));
    }
    for (int row = 0; row != n; ++row) {
        for (int chunk = 0; chunk != chunks; ++chunk) {
            for (int x = 0; x != 32; ++x) {
                const std::size_t i = code_at(row, chunk, chunks, x);
                assert(i < cb && !seen[i]++);
                packed[i] = old[original_code_at(row, chunk, chunks) + x];
            }
            for (int x = 0; x != 4; ++x) {
                const std::size_t i = cb + scale_at(row, chunk, chunks) + x;
                assert(i >= cb && i < cb + sb && !seen[i]++);
                packed[i] = old[cb + original_scale_at(row, chunk, chunks) + x];
            }
        }
    }
    for (auto x : seen) { assert(x == 1); }
    for (std::size_t j = cb + sb; j < packed.size(); ++j) { assert(packed[j] == 0xff); }
    for (int m : {1, 5, 8}) {
        for (int t = 0; t != m; ++t) {
            for (int row = 0; row != n; ++row) {
                const float divisor = row < n / 2 ? 2.75f : 0.875f;
                float a = 0.0f, b = 0.0f;
                for (int v = 0; v != k; ++v) {
                    const int chunk = v / 64, pair = (v % 64) / 2, group = (v % 64) / 16;
                    const auto before = old[original_code_at(row, chunk, chunks) + pair];
                    const auto after = packed[code_at(row, chunk, chunks, pair)];
                    const auto as = old[cb + original_scale_at(row, chunk, chunks) + group];
                    const auto bs = packed[cb + scale_at(row, chunk, chunks) + group];
                    const float activation = ((v * 39 + t * 9) % 47 - 23) * 0.125f;
                    a += value(before >> (4 * (v & 1))) * scale(as) * activation;
                    b += value(after >> (4 * (v & 1))) * scale(bs) * activation;
                }
                assert(std::bit_cast<std::uint32_t>(a / divisor) ==
                       std::bit_cast<std::uint32_t>(b / divisor));
            }
        }
    }
    std::cout << "N=" << n << " K=" << k << " byte bijection + divisor + M=1,5,8 FP32 exact\n";
}
static_assert(parse_mode(nullptr) == Mode::automatic);
static_assert(parse_mode("0") == Mode::disabled);
static_assert(parse_mode("1") == Mode::required);
static_assert(parse_mode("") == Mode::invalid && parse_mode("true") == Mode::invalid);
static_assert(eligible_profile(2, false, false, false, 512, 4096));
static_assert(!eligible_profile(1, false, false, false, 512, 4096));
static_assert(!eligible_profile(4, false, false, false, 512, 4096));
static_assert(!eligible_profile(2, true, false, false, 512, 4096));
static_assert(!eligible_profile(2, false, true, false, 512, 4096));
static_assert(!eligible_profile(2, false, false, true, 512, 4096));
static_assert(!eligible_profile(2, false, false, false, 4097, 4096));
static_assert(has_staging_headroom(66UL << 20, 2UL << 20));
static_assert(!has_staging_headroom(65UL << 20, 2UL << 20));
static_assert(!has_staging_headroom(1, 2));

int main() {
    for (auto [n,k] : {std::pair{128,64},std::pair{256,192},std::pair{384,256}}) { check(n,k); }
    for (auto [n,k] : {std::pair{11776,6656},std::pair{28160,6656},
                       std::pair{6656,5888},std::pair{6656,14080},
                       std::pair{4352,6656},std::pair{6656,2048}}) {
        assert(code_at(n-1,k/64-1,k/64,31) + 1 == std::size_t(n) * k / 2);
        assert(scale_at(n-1,k/64-1,k/64) + 4 == std::size_t(n) * k / 16);
        assert(code_at(0,0,k/64,0) == 0 && scale_at(0,0,k/64) == 0);
        std::cout << "actual TP shape N=" << n << " K=" << k << " plane bounds exact\n";
    }
}
