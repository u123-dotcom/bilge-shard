#ifndef BILGESHARD_QUANT_H
#define BILGESHARD_QUANT_H

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define BS_HAS_NEON 1
#else
#define BS_HAS_NEON 0
#endif

namespace bs {

static constexpr int GROUP_SIZE = 32;
static constexpr int Q4_0_BLOCK_BYTES = 18; // 2B f16 scale + 16B nibbles
static constexpr int Q2_A_BLOCK_BYTES = 12; // 2B f16 scale + 2B f16 min + 8B 2-bit packed

inline float fp16_to_fp32(uint16_t h) {
#if BS_HAS_NEON
    __fp16 f16;
    std::memcpy(&f16, &h, sizeof(h));
    return static_cast<float>(f16);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float res;
    std::memcpy(&res, &out, sizeof(res));
    return res;
#endif
}

struct alignas(16) BlockQ8 {
    float scale;
    float sum;
    int8_t qs[32];
};

// Quantize a float32 activation vector x[n] (n % 32 == 0) into Q8 blocks for SDOT kernels.
inline void quantize_act_q8(const float* __restrict__ x, BlockQ8* __restrict__ out, int n) {
    const int n_blocks = n / GROUP_SIZE;
    for (int b = 0; b < n_blocks; ++b) {
        const float* xb = x + b * GROUP_SIZE;
        float amax = 0.0f;
        float sum = 0.0f;
        for (int i = 0; i < GROUP_SIZE; ++i) {
            float v = xb[i];
            sum += v;
            float av = std::fabs(v);
            if (av > amax) amax = av;
        }
        float scale = amax / 127.0f;
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        out[b].scale = scale;
        out[b].sum = sum;
        for (int i = 0; i < GROUP_SIZE; ++i) {
            int q = static_cast<int>(std::lrintf(xb[i] * inv_scale));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            out[b].qs[i] = static_cast<int8_t>(q);
        }
    }
}

// Dot product: 1 row of Q4_0 weights against Q8 activations (ARM64 NEON SDOT accelerated).
inline float dot_q4_0_q8(const uint8_t* __restrict__ w_row, const BlockQ8* __restrict__ x_q8, int n_blocks) {
    float acc_total = 0.0f;
#if BS_HAS_NEON
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t offset8  = vdupq_n_s8(8);

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* bp = w_row + b * Q4_0_BLOCK_BYTES;
        uint16_t s_bits;
        std::memcpy(&s_bits, bp, 2);
        const float sw = fp16_to_fp32(s_bits);

        const uint8x16_t raw = vld1q_u8(bp + 2);
        const int8x16_t w_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_lo)), offset8);
        const int8x16_t w_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), offset8);

        const int8x16_t x_lo = vld1q_s8(x_q8[b].qs);
        const int8x16_t x_hi = vld1q_s8(x_q8[b].qs + 16);

        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, w_lo, x_lo);
        acc = vdotq_s32(acc, w_hi, x_hi);

        acc_total += static_cast<float>(vaddvq_s32(acc)) * (sw * x_q8[b].scale);
    }
#else
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* bp = w_row + b * Q4_0_BLOCK_BYTES;
        uint16_t s_bits;
        std::memcpy(&s_bits, bp, 2);
        const float sw = fp16_to_fp32(s_bits);
        int32_t idot = 0;
        for (int k = 0; k < 16; ++k) {
            uint8_t byte = bp[2 + k];
            int8_t w0 = static_cast<int8_t>((byte & 0x0F) - 8);
            int8_t w1 = static_cast<int8_t>((byte >> 4) - 8);
            idot += static_cast<int32_t>(w0) * static_cast<int32_t>(x_q8[b].qs[k]);
            idot += static_cast<int32_t>(w1) * static_cast<int32_t>(x_q8[b].qs[k + 16]);
        }
        acc_total += static_cast<float>(idot) * (sw * x_q8[b].scale);
    }
#endif
    return acc_total;
}

// Dot product: 1 row of Q2_A asymmetric weights against Q8 activations (ARM64 NEON SDOT accelerated).
inline float dot_q2_a_q8(const uint8_t* __restrict__ w_row, const BlockQ8* __restrict__ x_q8, int n_blocks) {
    float acc_total = 0.0f;
#if BS_HAS_NEON
    const uint8x8_t mask2 = vdup_n_u8(0x03);

    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* bp = w_row + b * Q2_A_BLOCK_BYTES;
        uint16_t s_bits, m_bits;
        std::memcpy(&s_bits, bp, 2);
        std::memcpy(&m_bits, bp + 2, 2);
        const float sw   = fp16_to_fp32(s_bits);
        const float wmin = fp16_to_fp32(m_bits);

        const uint8x8_t raw = vld1_u8(bp + 4);
        const uint8x8_t q0 = vand_u8(raw, mask2);
        const uint8x8_t q1 = vand_u8(vshr_n_u8(raw, 2), mask2);
        const uint8x8_t q2 = vand_u8(vshr_n_u8(raw, 4), mask2);
        const uint8x8_t q3 = vshr_n_u8(raw, 6);

        const int8x16_t w_lo = vreinterpretq_s8_u8(vcombine_u8(q0, q1));
        const int8x16_t w_hi = vreinterpretq_s8_u8(vcombine_u8(q2, q3));

        const int8x16_t x_lo = vld1q_s8(x_q8[b].qs);
        const int8x16_t x_hi = vld1q_s8(x_q8[b].qs + 16);

        int32x4_t acc = vdupq_n_s32(0);
        acc = vdotq_s32(acc, w_lo, x_lo);
        acc = vdotq_s32(acc, w_hi, x_hi);

        acc_total += static_cast<float>(vaddvq_s32(acc)) * (sw * x_q8[b].scale) + wmin * x_q8[b].sum;
    }
#else
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* bp = w_row + b * Q2_A_BLOCK_BYTES;
        uint16_t s_bits, m_bits;
        std::memcpy(&s_bits, bp, 2);
        std::memcpy(&m_bits, bp + 2, 2);
        const float sw   = fp16_to_fp32(s_bits);
        const float wmin = fp16_to_fp32(m_bits);
        int32_t idot = 0;
        for (int k = 0; k < 8; ++k) {
            uint8_t byte = bp[4 + k];
            idot += static_cast<int32_t>(byte & 0x03) * x_q8[b].qs[k];
            idot += static_cast<int32_t>((byte >> 2) & 0x03) * x_q8[b].qs[k + 8];
            idot += static_cast<int32_t>((byte >> 4) & 0x03) * x_q8[b].qs[k + 16];
            idot += static_cast<int32_t>((byte >> 6) & 0x03) * x_q8[b].qs[k + 24];
        }
        acc_total += static_cast<float>(idot) * (sw * x_q8[b].scale) + wmin * x_q8[b].sum;
    }
#endif
    return acc_total;
}

inline int block_bytes_for_qtype(int qtype) {
    return (qtype == 1) ? Q4_0_BLOCK_BYTES : Q2_A_BLOCK_BYTES;
}

inline float dot_qtype_q8(int qtype, const uint8_t* w_row, const BlockQ8* x_q8, int n_blocks) {
    if (qtype == 1) return dot_q4_0_q8(w_row, x_q8, n_blocks);
    return dot_q2_a_q8(w_row, x_q8, n_blocks);
}

} // namespace bs

#endif // BILGESHARD_QUANT_H
