#ifndef BILGESHARD_QWEN3_OPS_H
#define BILGESHARD_QWEN3_OPS_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace bs {

inline void rmsnorm(float* __restrict__ out, const float* __restrict__ x, const float* __restrict__ w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) {
        ss += x[i] * x[i];
    }
    float inv_rms = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) {
        out[i] = x[i] * inv_rms * w[i];
    }
}

// Qwen3 applies per-head RMSNorm to Q and K before RoPE.
inline void apply_per_head_rmsnorm(float* vec, const float* w, int n_heads, int head_dim, float eps) {
    for (int h = 0; h < n_heads; ++h) {
        float* head = vec + h * head_dim;
        rmsnorm(head, head, w, head_dim, eps);
    }
}

// Standard Hugging Face / Qwen3 NeoX RoPE (half-split pairs: i and i + head_dim/2).
inline void apply_rope_neox(float* vec, int n_heads, int head_dim, int pos, float rope_theta) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = 1.0f / std::pow(rope_theta, (2.0f * static_cast<float>(i)) / static_cast<float>(head_dim));
        const float angle = static_cast<float>(pos) * freq;
        const float c = std::cos(angle);
        const float s = std::sin(angle);
        for (int h = 0; h < n_heads; ++h) {
            float* head = vec + h * head_dim;
            const float x0 = head[i];
            const float x1 = head[i + half];
            head[i]        = x0 * c - x1 * s;
            head[i + half] = x1 * c + x0 * s;
        }
    }
}

inline void silu_mul_inplace(float* __restrict__ gate, const float* __restrict__ up, int n) {
    for (int i = 0; i < n; ++i) {
        float g = gate[i];
        float s = g / (1.0f + std::exp(-g));
        gate[i] = s * up[i];
    }
}

// Compact INT8 KV cache: stores per-(slot, layer, pos, kv_head) int8[head_dim] + float scale.
class Int8KVCache {
public:
    int max_slots = 0;
    int num_layers = 0;
    int max_seq_len = 0;
    int num_kv_heads = 0;
    int head_dim = 0;

    std::vector<int8_t> k_data;
    std::vector<float>  k_scale;
    std::vector<int8_t> v_data;
    std::vector<float>  v_scale;

    void init(int slots, int layers, int seq_len, int kv_heads, int h_dim) {
        max_slots = slots;
        num_layers = layers;
        max_seq_len = seq_len;
        num_kv_heads = kv_heads;
        head_dim = h_dim;

        const size_t total_heads = static_cast<size_t>(slots) * layers * seq_len * kv_heads;
        k_data.assign(total_heads * h_dim, 0);
        k_scale.assign(total_heads, 0.0f);
        v_data.assign(total_heads * h_dim, 0);
        v_scale.assign(total_heads, 0.0f);
    }

    uint64_t memory_bytes() const {
        return static_cast<uint64_t>(k_data.size() + v_data.size()) +
               static_cast<uint64_t>((k_scale.size() + v_scale.size()) * sizeof(float));
    }

    void reset_slot(int slot_id) {
        if (slot_id < 0) {
            std::fill(k_data.begin(), k_data.end(), 0);
            std::fill(k_scale.begin(), k_scale.end(), 0.0f);
            std::fill(v_data.begin(), v_data.end(), 0);
            std::fill(v_scale.begin(), v_scale.end(), 0.0f);
            return;
        }
        if (slot_id >= max_slots) return;
        const size_t heads_per_slot = static_cast<size_t>(num_layers) * max_seq_len * num_kv_heads;
        const size_t base = static_cast<size_t>(slot_id) * heads_per_slot;
        std::fill_n(k_scale.data() + base, heads_per_slot, 0.0f);
        std::fill_n(v_scale.data() + base, heads_per_slot, 0.0f);
    }

    inline size_t head_index(int slot, int layer, int pos, int kv_h) const {
        return (((static_cast<size_t>(slot) * num_layers + layer) * max_seq_len + pos) * num_kv_heads + kv_h);
    }

    void store(int slot, int layer, int pos, const float* k_vec, const float* v_vec) {
        for (int h = 0; h < num_kv_heads; ++h) {
            const size_t hidx = head_index(slot, layer, pos, h);
            quantize_vec(k_vec + h * head_dim, k_data.data() + hidx * head_dim, &k_scale[hidx], head_dim);
            quantize_vec(v_vec + h * head_dim, v_data.data() + hidx * head_dim, &v_scale[hidx], head_dim);
        }
    }

    void attend_gqa(
        int slot,
        int layer,
        int pos,
        int num_heads,
        const float* q_vec,
        float* out_vec,
        std::vector<float>& scores_scratch
    ) const {
        const int seq_len = pos + 1;
        if (static_cast<int>(scores_scratch.size()) < seq_len) {
            scores_scratch.resize(seq_len);
        }
        const int kv_mul = num_heads / num_kv_heads;
        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));

        for (int h = 0; h < num_heads; ++h) {
            const int kv_h = h / kv_mul;
            const float* qh = q_vec + h * head_dim;
            float* oh = out_vec + h * head_dim;

            float max_score = -1e30f;
            for (int t = 0; t < seq_len; ++t) {
                const size_t hidx = head_index(slot, layer, t, kv_h);
                const int8_t* kh = k_data.data() + hidx * head_dim;
                const float ks = k_scale[hidx];
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += qh[d] * static_cast<float>(kh[d]);
                }
                const float sc = dot * ks * inv_sqrt_d;
                scores_scratch[t] = sc;
                if (sc > max_score) max_score = sc;
            }

            float sum_exp = 0.0f;
            for (int t = 0; t < seq_len; ++t) {
                const float e = std::exp(scores_scratch[t] - max_score);
                scores_scratch[t] = e;
                sum_exp += e;
            }
            const float inv_sum = 1.0f / sum_exp;

            std::fill_n(oh, head_dim, 0.0f);
            for (int t = 0; t < seq_len; ++t) {
                const float prob = scores_scratch[t] * inv_sum;
                const size_t hidx = head_index(slot, layer, t, kv_h);
                const int8_t* vh = v_data.data() + hidx * head_dim;
                const float w = prob * v_scale[hidx];
                for (int d = 0; d < head_dim; ++d) {
                    oh[d] += w * static_cast<float>(vh[d]);
                }
            }
        }
    }

private:
    static inline void quantize_vec(const float* src, int8_t* dst, float* out_scale, int n) {
        float amax = 0.0f;
        for (int i = 0; i < n; ++i) {
            float av = std::fabs(src[i]);
            if (av > amax) amax = av;
        }
        float scale = amax / 127.0f;
        float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        *out_scale = scale;
        for (int i = 0; i < n; ++i) {
            int q = static_cast<int>(std::lrintf(src[i] * inv_scale));
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[i] = static_cast<int8_t>(q);
        }
    }
};

} // namespace bs

#endif // BILGESHARD_QWEN3_OPS_H
