// src/poly/iq3s_q4k.cpp - see iq3s_q4k.hpp.
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include "iq3s_q4k.hpp"

#include <cstring>

#include "strata/quant/fp16.hpp"

namespace strata::poly {

void iq3s_to_q4k(const uint8_t* src, uint8_t* dst, size_t blocks) {
    for (size_t b = 0; b < blocks; ++b, src += kIq3sBlock, dst += kQ4kBlock) {
        const uint8_t *qs = src + 2, *qh = src + 66, *signs = src + 74, *scales = src + 106;
        uint16_t h;
        std::memcpy(&h, src, sizeof h);
        const float d = quant::fp16_to_fp32(h);
        const uint16_t dm[2] = {quant::fp32_to_fp16(2.0f * d), quant::fp32_to_fp16(15.0f * d)};
        std::memcpy(dst, dm, sizeof dm);
        uint8_t *sm = dst + 4, *q = dst + 16, n[256];
        for (int g = 0; g < 8; ++g) {
            const int ls = 2 * ((scales[g / 2] >> (4 * (g & 1))) & 15) + 1;
            // Q4_K's packing of 6-bit scales and mins, which are the same number here
            if (g < 4) {
                sm[g] = sm[g + 4] = (uint8_t) ls;
            } else {
                sm[g + 4] = (uint8_t) ((ls & 15) * 0x11);
                sm[g - 4] |= (uint8_t) ((ls >> 4) << 6);
                sm[g] |= (uint8_t) ((ls >> 4) << 6);
            }
            for (int k = 0; k < 8; ++k) {
                const uint32_t w = iq3s_grid[qs[8 * g + k] | (((qh[g] >> k) & 1) << 8)];
                for (int j = 0; j < 4; ++j) {
                    const int i = 32 * g + 4 * k + j, v = (int) ((w >> (8 * j)) & 255);
                    n[i] = (uint8_t) (((((signs[i / 8] >> (i % 8)) & 1) ? -v : v) + 15) / 2);
                }
            }
        }
        for (int g = 0; g < 4; ++g)
            for (int i = 0; i < 32; ++i) q[32 * g + i] = (uint8_t) (n[64 * g + i] | (n[64 * g + 32 + i] << 4));
    }
}

}  // namespace strata::poly
