#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace rnb {

size_t w1(std::span<const int64_t> a, std::span<const int64_t> b, std::span<int64_t> out);
size_t w2(std::span<const int64_t> a, std::span<const uint8_t> valid, int64_t lo, int64_t hi,
          std::span<int64_t> out);
size_t w3(std::span<const int64_t> a, std::span<const int64_t> b, std::span<const uint8_t> valid,
          int64_t thresh, std::span<int64_t> out);
size_t w4(std::span<const int64_t> a, std::span<const uint8_t> valid, int64_t thresh,
          std::span<int64_t> out);
size_t w5(std::span<const uint8_t> packed, std::span<const uint8_t> valid, size_t n,
          std::span<uint32_t> out, std::span<uint32_t> tmp, uint64_t *popcount);
size_t w6(const uint8_t *zlib, size_t zlib_len, uint32_t n_pages, uint32_t page_rows, int64_t thresh,
          std::span<int64_t> out, uint8_t *page_scratch, const char *inflater);

}  // namespace rnb
