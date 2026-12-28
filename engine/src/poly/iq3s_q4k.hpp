// src/poly/iq3s_q4k.hpp - an IQ3_S matrix as Q4_K blocks, value for value.
// An IQ3_S weight is d * ls * v, v one of +-1, +-3, .. +-15 and ls = 1..31 per 32 values: with v = 2 n - 15 that is Q4_K's
// (2 d) * ls * n - (15 d) * ls.  Only 15 d is rounded (to a half, as the scales of every format are).  Q4_K has no
// codebook to look up, and an RTX 20 card reads it at about three times IQ3_S's rate.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

constexpr size_t kIq3sBlock = 110, kQ4kBlock = 144;   // bytes per 256 values

void iq3s_to_q4k(const uint8_t* src, uint8_t* dst, size_t blocks);

}  // namespace strata::poly
