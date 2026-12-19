#include "bilgeshard.h"
#include "quant.h"
#include "qwen3_ops.h"
#include "streamer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <iostream>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#endif

namespace bs {

static uint64_t get_process_rss_bytes() {
#if defined(__APPLE__)
    mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<uint64_t>(info.resident_size);
    }
#endif
    return 0;
}

// Lightweight persistent thread pool pinned to macOS QoS class (zero thread churn per layer).
class CoolThreadPool {
public:
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    bool stop = false;
    uint64_t gen = 0;
    int active_tasks = 0;
    std::function<void(int, int)> current_fn;
    int num_workers = 1;

    void init(int n_threads, int qos_mode) {
        num_workers = std::max(1, n_threads);
        if (num_workers <= 1) return;
        workers.reserve(num_workers - 1);
        for (int t = 1; t < num_workers; ++t) {
            workers.emplace_back([this, t, qos_mode]() {
                apply_thread_qos(qos_mode);
                uint64_t my_gen = 0;
                while (true) {
                    std::function<void(int, int)> fn;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        fn = current_fn;
                    }
                    fn(t, num_workers);
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        --active_tasks;
                        if (active_tasks == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~CoolThreadPool() {
        if (!workers.empty()) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop = true;
            }
            cv_work.notify_all();
            for (auto& w : workers) {
                if (w.joinable()) w.join();
            }
        }
    }

    // Execute fn(row_begin, row_end) across threads
    template <typename Fn>
    void parallel_for_rows(int total_rows, Fn&& fn) {
        if (num_workers <= 1 || total_rows < 64) {
            fn(0, total_rows);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            current_fn = [total_rows, &fn](int tid, int nt) {
                int r0 = (total_rows * tid) / nt;
                int r1 = (total_rows * (tid + 1)) / nt;
                if (r0 < r1) fn(r0, r1);
            };
            active_tasks = num_workers - 1;
            ++gen;
        }
        cv_work.notify_all();
        // Main thread handles slice 0
        int r0 = 0;
        int r1 = total_rows / num_workers;
        if (r0 < r1) fn(r0, r1);

        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]() { return active_tasks == 0; });
    }
};

} // namespace bs

struct BSEngine {
    // Model geometry
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int q_dim = 0;
    int kv_dim = 0;
    int vocab_size = 0;
    int tile_size = 64;
    int num_tiles = 0;
    float rms_norm_eps = 1e-6f;
    float rope_theta = 1000000.0f;
    uint64_t final_norm_off = 0;

    int max_seq_len = 0;
    int max_slots = 0;
    int n_threads = 4;
    int qos_mode = BS_QOS_UTILITY;

    // Runtime controls (dynamically adjustable by Python governor)
    float mlp_keep_ratio = 1.0f;
    int layer_pause_ms = 0;
    bool enable_prefetch = true;
    bool enable_nocache = true;

    std::vector<BSLayerDesc> layers;

    // Hot RAM-resident weights (all Attention Q4_0 + all norms)
    std::vector<uint8_t> hot_buf;

    // Zero-RAM disk file descriptors
    int embed_fd = -1;
    int lm_head_fd = -1;

    // Streamed chunk buffer for lm_head (4096 rows of Q4_0 -> ~8 MB for Bilge-9B!)
    static constexpr int LM_HEAD_CHUNK_ROWS = 4096;
    std::vector<uint8_t> lm_head_chunk_buf;

    bs::Int8KVCache kv;
    bs::MLPStreamer streamer;
    bs::CoolThreadPool pool;

    // Reusable activation buffers (resized on demand up to batch_size)
    std::vector<float> x_buf;
    std::vector<float> norm_buf;
    std::vector<float> q_buf;
    std::vector<float> k_buf;
    std::vector<float> v_buf;
    std::vector<float> attn_out_buf;
    std::vector<float> proj_buf;
    std::vector<float> gate_buf;
    std::vector<float> up_buf;
    std::vector<bs::BlockQ8> act_q8_buf;
    std::vector<bs::BlockQ8> tile_q8_buf;
    std::vector<uint16_t> embed_f16_row;
    std::vector<float> attn_scores_scratch;

    BSTelemetry telemetry{};
    float* neuron_stats_buf = nullptr;

    ~BSEngine() {
        streamer.shutdown();
        if (embed_fd >= 0) close(embed_fd);
        if (lm_head_fd >= 0) close(lm_head_fd);
    }

    void ensure_batch_buffers(int B) {
        const size_t bx = static_cast<size_t>(B) * hidden_size;
        if (x_buf.size() < bx) {
            x_buf.resize(bx);
            norm_buf.resize(bx);
            proj_buf.resize(bx);
            q_buf.resize(static_cast<size_t>(B) * q_dim);
            k_buf.resize(static_cast<size_t>(B) * kv_dim);
            v_buf.resize(static_cast<size_t>(B) * kv_dim);
            attn_out_buf.resize(static_cast<size_t>(B) * q_dim);
            gate_buf.resize(static_cast<size_t>(B) * intermediate_size);
            up_buf.resize(static_cast<size_t>(B) * intermediate_size);
            const int max_cols = std::max({hidden_size, q_dim, intermediate_size});
            act_q8_buf.resize(static_cast<size_t>(B) * (max_cols / bs::GROUP_SIZE));
            tile_q8_buf.resize(static_cast<size_t>(B) * (tile_size / bs::GROUP_SIZE));
        }
    }

    // Batched quantized matrix multiplication: out[B, out_dim] = act_q8[B, in_dim] @ W[out_dim, in_dim]^T
    void matmul_q_batch(
        int qtype,
        const uint8_t* w_base,
        const bs::BlockQ8* x_q8,
        float* out,
        int B,
        int out_dim,
        int in_dim
    ) {
        const int n_blocks = in_dim / bs::GROUP_SIZE;
        const size_t row_bytes = static_cast<size_t>(n_blocks) * bs::block_bytes_for_qtype(qtype);
        pool.parallel_for_rows(out_dim, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const uint8_t* w_row = w_base + static_cast<size_t>(r) * row_bytes;
                for (int b = 0; b < B; ++b) {
                    out[static_cast<size_t>(b) * out_dim + r] =
                        bs::dot_qtype_q8(qtype, w_row, x_q8 + static_cast<size_t>(b) * n_blocks, n_blocks);
                }
            }
        });
    }

    void read_embedding_row(int token_id, float* dst) {
        const size_t row_bytes = static_cast<size_t>(hidden_size) * sizeof(uint16_t);
        const uint64_t off = static_cast<uint64_t>(token_id) * row_bytes;
        if (!bs::pread_exact(embed_fd, embed_f16_row.data(), row_bytes, off)) {
            throw std::runtime_error("Failed to pread embedding row for token " + std::to_string(token_id));
        }
        for (int i = 0; i < hidden_size; ++i) {
            dst[i] = bs::fp16_to_fp32(embed_f16_row[i]);
        }
    }

    // Stream lm_head_q4.bin in chunks to compute logits without holding 300+ MB in RAM.
    uint64_t compute_lm_head_streamed(const float* final_h, int n_vecs, float* out_logits) {
        const int n_blocks = hidden_size / bs::GROUP_SIZE;
        const size_t row_bytes = static_cast<size_t>(n_blocks) * bs::Q4_0_BLOCK_BYTES;

        // Quantize the n_vecs final hidden states once
        for (int b = 0; b < n_vecs; ++b) {
            bs::quantize_act_q8(
                final_h + static_cast<size_t>(b) * hidden_size,
                act_q8_buf.data() + static_cast<size_t>(b) * n_blocks,
                hidden_size
            );
        }

        uint64_t bytes_read = 0;
        for (int v0 = 0; v0 < vocab_size; v0 += LM_HEAD_CHUNK_ROWS) {
            const int rows = std::min(LM_HEAD_CHUNK_ROWS, vocab_size - v0);
            const size_t chunk_bytes = static_cast<size_t>(rows) * row_bytes;
            const uint64_t off = static_cast<uint64_t>(v0) * row_bytes;
            if (!bs::pread_exact(lm_head_fd, lm_head_chunk_buf.data(), chunk_bytes, off)) {
                throw std::runtime_error("Failed to pread lm_head_q4.bin chunk");
            }
            bytes_read += chunk_bytes;

            pool.parallel_for_rows(rows, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const uint8_t* w_row = lm_head_chunk_buf.data() + static_cast<size_t>(r) * row_bytes;
                    for (int b = 0; b < n_vecs; ++b) {
                        out_logits[static_cast<size_t>(b) * vocab_size + (v0 + r)] =
                            bs::dot_q4_0_q8(w_row, act_q8_buf.data() + static_cast<size_t>(b) * n_blocks, n_blocks);
                    }
                }
            });
        }
        return bytes_read;
    }
};

extern "C" {

BSEngine* bs_engine_create(
    const BSModelConfig* cfg,
    int32_t max_seq_len,
    int32_t max_slots,
    int32_t n_threads,
    int32_t qos_mode
) {
    try {
        auto* eng = new BSEngine();
        eng->hidden_size = cfg->hidden_size;
        eng->intermediate_size = cfg->intermediate_size;
        eng->num_layers = cfg->num_layers;
        eng->num_heads = cfg->num_heads;
        eng->num_kv_heads = cfg->num_kv_heads;
        eng->head_dim = cfg->head_dim;
        eng->q_dim = cfg->num_heads * cfg->head_dim;
        eng->kv_dim = cfg->num_kv_heads * cfg->head_dim;
        eng->vocab_size = cfg->vocab_size;
        eng->tile_size = cfg->tile_size;
        eng->num_tiles = cfg->num_tiles;
        eng->rms_norm_eps = cfg->rms_norm_eps;
        eng->rope_theta = cfg->rope_theta;
        eng->final_norm_off = cfg->final_norm_off;

        eng->max_seq_len = max_seq_len;
        eng->max_slots = max_slots;
        eng->n_threads = std::max(1, n_threads);
        eng->qos_mode = qos_mode;
        eng->layers.assign(cfg->layers, cfg->layers + cfg->num_layers);

        bs::apply_thread_qos(qos_mode);
        eng->pool.init(eng->n_threads, qos_mode);

        const std::string dir(cfg->bshard_dir);

        // 1. Load Hot-Attention + Norms into RAM
        {
            const std::string hot_path = dir + "/hot_attention.bin";
            int fd = open(hot_path.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("Cannot open " + hot_path);
            struct stat st{};
            fstat(fd, &st);
            eng->hot_buf.resize(static_cast<size_t>(st.st_size));
            bool ok = bs::pread_exact(fd, eng->hot_buf.data(), eng->hot_buf.size(), 0);
            close(fd);
            if (!ok) throw std::runtime_error("Failed reading " + hot_path);
        }

        // 2. Open Zero-RAM Embedding & Streamed LM-Head FDs with F_NOCACHE
        {
            const std::string embed_path = dir + "/embed_f16.bin";
            eng->embed_fd = open(embed_path.c_str(), O_RDONLY);
            if (eng->embed_fd < 0) throw std::runtime_error("Cannot open " + embed_path);
            bs::set_fd_nocache(eng->embed_fd, true);

            const std::string lm_path = dir + "/lm_head_q4.bin";
            eng->lm_head_fd = open(lm_path.c_str(), O_RDONLY);
            if (eng->lm_head_fd < 0) throw std::runtime_error("Cannot open " + lm_path);
            bs::set_fd_nocache(eng->lm_head_fd, true);

            const size_t lm_row_bytes = static_cast<size_t>(eng->hidden_size / bs::GROUP_SIZE) * bs::Q4_0_BLOCK_BYTES;
            eng->lm_head_chunk_buf.resize(static_cast<size_t>(BSEngine::LM_HEAD_CHUNK_ROWS) * lm_row_bytes);
            eng->embed_f16_row.resize(eng->hidden_size);
        }

        // 3. Init INT8 KV Cache
        eng->kv.init(max_slots, eng->num_layers, max_seq_len, eng->num_kv_heads, eng->head_dim);

        // 4. Init Double-Buffered Cold MLP Streamer
        eng->streamer.init(dir, cfg->layers, cfg->num_layers, cfg->num_tiles, qos_mode, true);

        eng->telemetry.hot_ram_bytes = static_cast<uint64_t>(eng->hot_buf.size());
        eng->telemetry.kv_ram_bytes = eng->kv.memory_bytes();
        eng->telemetry.stream_buf_bytes = eng->streamer.buffer_bytes() + eng->lm_head_chunk_buf.size();
        eng->telemetry.rss_bytes = bs::get_process_rss_bytes();

        return eng;
    } catch (const std::exception& e) {
        std::cerr << "[BilgeShard C++ Error] bs_engine_create: " << e.what() << std::endl;
        return nullptr;
    }
}

void bs_engine_destroy(BSEngine* eng) {
    delete eng;
}

void bs_engine_reset_kv(BSEngine* eng, int32_t slot_id) {
    if (!eng) return;
    eng->kv.reset_slot(slot_id);
}

void bs_engine_set_runtime_opts(
    BSEngine* eng,
    float mlp_keep_ratio,
    int32_t layer_pause_ms,
    int32_t enable_prefetch,
    int32_t enable_nocache
) {
    if (!eng) return;
    eng->mlp_keep_ratio = std::clamp(mlp_keep_ratio, 0.05f, 1.0f);
    eng->layer_pause_ms = std::max(0, layer_pause_ms);
    eng->enable_prefetch = (enable_prefetch != 0);
    const bool nc = (enable_nocache != 0);
    if (nc != eng->enable_nocache) {
        eng->enable_nocache = nc;
        eng->streamer.set_nocache(nc);
        bs::set_fd_nocache(eng->embed_fd, nc);
        bs::set_fd_nocache(eng->lm_head_fd, nc);
    }
}

int32_t bs_engine_forward_batch(
    BSEngine* eng,
    const int32_t* token_ids,
    const int32_t* positions,
    const int32_t* slot_ids,
    int32_t batch_size,
    int32_t logits_mode,
    float* out_logits
) {
    if (!eng || batch_size <= 0) return -1;
    try {
        using Clock = std::chrono::steady_clock;
        const auto t_start = Clock::now();
        double io_ms = 0.0;
        double pause_ms = 0.0;
        uint64_t total_bytes_read = 0;
        uint64_t down_bytes_actual = 0;
        uint64_t down_bytes_possible = 0;
        uint64_t tiles_used_total = 0;
        uint64_t tiles_possible_total = 0;
        uint64_t down_pread_calls_total = 0;

        eng->ensure_batch_buffers(batch_size);
        const int H = eng->hidden_size;
        const int I = eng->intermediate_size;
        const int n_blocks_h = H / bs::GROUP_SIZE;
        const int n_blocks_q = eng->q_dim / bs::GROUP_SIZE;

        // 1. Kick off async prefetch of Layer 0 gate+up while reading embeddings & computing Layer 0 Attention!
        if (eng->enable_prefetch && eng->num_layers > 0) {
            eng->streamer.prefetch_gate_up(0);
        }

        // 2. Zero-RAM Embedding Lookup
        {
            const auto t0 = Clock::now();
            for (int b = 0; b < batch_size; ++b) {
                eng->read_embedding_row(token_ids[b], eng->x_buf.data() + static_cast<size_t>(b) * H);
                total_bytes_read += static_cast<uint64_t>(H) * 2;
            }
            io_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        }

        std::vector<std::pair<float, int>> tile_scores(eng->num_tiles);
        std::vector<int> selected_tiles;
        selected_tiles.reserve(eng->num_tiles);

        // 3. Transformer Layer Loop
        for (int l = 0; l < eng->num_layers; ++l) {
            const auto& L = eng->layers[l];
            const uint8_t* hot = eng->hot_buf.data();

            // 3a. Input RMSNorm
            const float* in_norm_w = reinterpret_cast<const float*>(hot + L.input_norm_off);
            for (int b = 0; b < batch_size; ++b) {
                bs::rmsnorm(
                    eng->norm_buf.data() + static_cast<size_t>(b) * H,
                    eng->x_buf.data() + static_cast<size_t>(b) * H,
                    in_norm_w,
                    H,
                    eng->rms_norm_eps
                );
                bs::quantize_act_q8(
                    eng->norm_buf.data() + static_cast<size_t>(b) * H,
                    eng->act_q8_buf.data() + static_cast<size_t>(b) * n_blocks_h,
                    H
                );
            }

            // 3b. Hot-Attention Projections (all in RAM!)
            eng->matmul_q_batch(BS_QTYPE_Q4_0, hot + L.q_proj_off, eng->act_q8_buf.data(), eng->q_buf.data(), batch_size, eng->q_dim, H);
            eng->matmul_q_batch(BS_QTYPE_Q4_0, hot + L.k_proj_off, eng->act_q8_buf.data(), eng->k_buf.data(), batch_size, eng->kv_dim, H);
            eng->matmul_q_batch(BS_QTYPE_Q4_0, hot + L.v_proj_off, eng->act_q8_buf.data(), eng->v_buf.data(), batch_size, eng->kv_dim, H);

            // 3c. Qwen3 QK-Norm + NeoX RoPE + INT8 KV Store + Causal GQA Attention
            const float* q_norm_w = reinterpret_cast<const float*>(hot + L.q_norm_off);
            const float* k_norm_w = reinterpret_cast<const float*>(hot + L.k_norm_off);

            for (int b = 0; b < batch_size; ++b) {
                float* qb = eng->q_buf.data() + static_cast<size_t>(b) * eng->q_dim;
                float* kb = eng->k_buf.data() + static_cast<size_t>(b) * eng->kv_dim;
                float* vb = eng->v_buf.data() + static_cast<size_t>(b) * eng->kv_dim;
                float* ab = eng->attn_out_buf.data() + static_cast<size_t>(b) * eng->q_dim;

                if (L.has_q_norm) {
                    bs::apply_per_head_rmsnorm(qb, q_norm_w, eng->num_heads, eng->head_dim, eng->rms_norm_eps);
                }
                if (L.has_k_norm) {
                    bs::apply_per_head_rmsnorm(kb, k_norm_w, eng->num_kv_heads, eng->head_dim, eng->rms_norm_eps);
                }

                bs::apply_rope_neox(qb, eng->num_heads, eng->head_dim, positions[b], eng->rope_theta);
                bs::apply_rope_neox(kb, eng->num_kv_heads, eng->head_dim, positions[b], eng->rope_theta);

                eng->kv.store(slot_ids[b], l, positions[b], kb, vb);
                eng->kv.attend_gqa(slot_ids[b], l, positions[b], eng->num_heads, qb, ab, eng->attn_scores_scratch);
            }

            // 3d. Output projection + Residual
            for (int b = 0; b < batch_size; ++b) {
                bs::quantize_act_q8(
                    eng->attn_out_buf.data() + static_cast<size_t>(b) * eng->q_dim,
                    eng->act_q8_buf.data() + static_cast<size_t>(b) * n_blocks_q,
                    eng->q_dim
                );
            }
            eng->matmul_q_batch(BS_QTYPE_Q4_0, hot + L.o_proj_off, eng->act_q8_buf.data(), eng->proj_buf.data(), batch_size, H, eng->q_dim);
            for (size_t i = 0; i < static_cast<size_t>(batch_size) * H; ++i) {
                eng->x_buf[i] += eng->proj_buf[i];
            }

            // 3e. Post-Attention RMSNorm -> quantize once for gate & up
            const float* post_norm_w = reinterpret_cast<const float*>(hot + L.post_norm_off);
            for (int b = 0; b < batch_size; ++b) {
                bs::rmsnorm(
                    eng->norm_buf.data() + static_cast<size_t>(b) * H,
                    eng->x_buf.data() + static_cast<size_t>(b) * H,
                    post_norm_w,
                    H,
                    eng->rms_norm_eps
                );
                bs::quantize_act_q8(
                    eng->norm_buf.data() + static_cast<size_t>(b) * H,
                    eng->act_q8_buf.data() + static_cast<size_t>(b) * n_blocks_h,
                    H
                );
            }

            // 3f. Cold-Streamed MLP Gate + Up (wait on double-buffered prefetch, then immediately prefetch l+1!)
            uint64_t gu_bytes = 0;
            const uint8_t* gu_ptr = nullptr;
            {
                const auto t0 = Clock::now();
                if (eng->enable_prefetch) {
                    gu_ptr = eng->streamer.wait_gate_up(l, &gu_bytes);
                } else {
                    gu_ptr = eng->streamer.sync_read_gate_up(l, &gu_bytes);
                }
                io_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                total_bytes_read += gu_bytes;
            }

            // Start async prefetch of NEXT layer's gate+up into the OTHER buffer slot!
            if (eng->enable_prefetch && (l + 1) < eng->num_layers) {
                eng->streamer.prefetch_gate_up(l + 1);
            }

            const uint8_t* gate_w = gu_ptr;
            const uint8_t* up_w   = gu_ptr + L.gate_bytes;

            eng->matmul_q_batch(L.mlp_qtype, gate_w, eng->act_q8_buf.data(), eng->gate_buf.data(), batch_size, I, H);
            eng->matmul_q_batch(L.mlp_qtype, up_w,   eng->act_q8_buf.data(), eng->up_buf.data(),   batch_size, I, H);

            // SwiGLU activation in-place into gate_buf
            for (int b = 0; b < batch_size; ++b) {
                float* gb = eng->gate_buf.data() + static_cast<size_t>(b) * I;
                bs::silu_mul_inplace(
                    gb,
                    eng->up_buf.data() + static_cast<size_t>(b) * I,
                    I
                );
                if (eng->neuron_stats_buf != nullptr) {
                    float* dst_stats = eng->neuron_stats_buf + static_cast<size_t>(l) * I;
                    for (int j = 0; j < I; ++j) {
                        dst_stats[j] += std::fabs(gb[j]);
                    }
                }
            }

            // 3g. EXPERIMENTAL: Activation-Guided Sparse Column-Tiled down_proj!
            int keep_tiles = std::clamp(
                static_cast<int>(std::ceil(eng->mlp_keep_ratio * static_cast<float>(eng->num_tiles))),
                1,
                eng->num_tiles
            );

            selected_tiles.clear();
            if (keep_tiles >= eng->num_tiles) {
                for (int t = 0; t < eng->num_tiles; ++t) selected_tiles.push_back(t);
            } else {
                // Score each tile by max L1 energy across batch items
                for (int t = 0; t < eng->num_tiles; ++t) {
                    const int c0 = t * eng->tile_size;
                    float max_e = 0.0f;
                    for (int b = 0; b < batch_size; ++b) {
                        const float* hb = eng->gate_buf.data() + static_cast<size_t>(b) * I + c0;
                        float e = 0.0f;
                        for (int j = 0; j < eng->tile_size; ++j) e += std::fabs(hb[j]);
                        if (e > max_e) max_e = e;
                    }
                    tile_scores[t] = {max_e, t};
                }
                std::nth_element(
                    tile_scores.begin(),
                    tile_scores.begin() + keep_tiles,
                    tile_scores.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; }
                );
                selected_tiles.resize(keep_tiles);
                for (int k = 0; k < keep_tiles; ++k) selected_tiles[k] = tile_scores[k].second;
                std::sort(selected_tiles.begin(), selected_tiles.end());
            }

            tiles_used_total += static_cast<uint64_t>(selected_tiles.size());
            tiles_possible_total += static_cast<uint64_t>(eng->num_tiles);
            down_bytes_possible += L.tile_bytes * static_cast<uint64_t>(eng->num_tiles);

            // Read ONLY the selected tiles via coalesced pread()!
            {
                const auto t0 = Clock::now();
                uint64_t calls = 0;
                const uint64_t dn_bytes = eng->streamer.read_down_tiles(l, selected_tiles, &calls);
                io_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                total_bytes_read += dn_bytes;
                down_bytes_actual += dn_bytes;
                down_pread_calls_total += calls;
            }

            // Accumulate tile contributions directly into proj_buf -> x_buf
            std::fill_n(eng->proj_buf.data(), static_cast<size_t>(batch_size) * H, 0.0f);
            const int tile_blocks = eng->tile_size / bs::GROUP_SIZE;
            const size_t tile_row_bytes = static_cast<size_t>(tile_blocks) * bs::block_bytes_for_qtype(L.mlp_qtype);

            for (size_t idx = 0; idx < selected_tiles.size(); ++idx) {
                const int t = selected_tiles[idx];
                const int c0 = t * eng->tile_size;
                for (int b = 0; b < batch_size; ++b) {
                    bs::quantize_act_q8(
                        eng->gate_buf.data() + static_cast<size_t>(b) * I + c0,
                        eng->tile_q8_buf.data() + static_cast<size_t>(b) * tile_blocks,
                        eng->tile_size
                    );
                }
                const uint8_t* tile_w = eng->streamer.down_tile_buf.data() + idx * static_cast<size_t>(L.tile_bytes);
                eng->pool.parallel_for_rows(H, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        const uint8_t* w_row = tile_w + static_cast<size_t>(r) * tile_row_bytes;
                        for (int b = 0; b < batch_size; ++b) {
                            eng->proj_buf[static_cast<size_t>(b) * H + r] += bs::dot_qtype_q8(
                                L.mlp_qtype,
                                w_row,
                                eng->tile_q8_buf.data() + static_cast<size_t>(b) * tile_blocks,
                                tile_blocks
                            );
                        }
                    }
                });
            }

            for (size_t i = 0; i < static_cast<size_t>(batch_size) * H; ++i) {
                eng->x_buf[i] += eng->proj_buf[i];
            }

            // 3h. Thermal Pacing (keeps fanless M2 MacBook Air cool in background mode)
            if (eng->layer_pause_ms > 0) {
                const auto tp0 = Clock::now();
                std::this_thread::sleep_for(std::chrono::milliseconds(eng->layer_pause_ms));
                pause_ms += std::chrono::duration<double, std::milli>(Clock::now() - tp0).count();
            }
        }

        // 4. Final RMSNorm + Streamed LM Head
        if (logits_mode != BS_LOGITS_NONE && out_logits != nullptr) {
            const float* final_norm_w = reinterpret_cast<const float*>(eng->hot_buf.data() + eng->final_norm_off);
            if (logits_mode == BS_LOGITS_LAST) {
                const int last = batch_size - 1;
                bs::rmsnorm(
                    eng->norm_buf.data(),
                    eng->x_buf.data() + static_cast<size_t>(last) * H,
                    final_norm_w,
                    H,
                    eng->rms_norm_eps
                );
                const auto t0 = Clock::now();
                total_bytes_read += eng->compute_lm_head_streamed(eng->norm_buf.data(), 1, out_logits);
                io_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            } else {
                for (int b = 0; b < batch_size; ++b) {
                    bs::rmsnorm(
                        eng->norm_buf.data() + static_cast<size_t>(b) * H,
                        eng->x_buf.data() + static_cast<size_t>(b) * H,
                        final_norm_w,
                        H,
                        eng->rms_norm_eps
                    );
                }
                const auto t0 = Clock::now();
                total_bytes_read += eng->compute_lm_head_streamed(eng->norm_buf.data(), batch_size, out_logits);
                io_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            }
        }

        const double total_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_start).count();
        eng->telemetry.last_step_ms = total_ms;
        eng->telemetry.last_io_ms = io_ms;
        eng->telemetry.last_pause_ms = pause_ms;
        eng->telemetry.last_compute_ms = std::max(0.0, total_ms - io_ms - pause_ms);
        eng->telemetry.last_bytes_read = total_bytes_read;
        eng->telemetry.last_down_bytes_actual = down_bytes_actual;
        eng->telemetry.last_down_bytes_possible = down_bytes_possible;
        eng->telemetry.last_tiles_used = tiles_used_total;
        eng->telemetry.last_tiles_total = tiles_possible_total;
        eng->telemetry.last_down_pread_calls = down_pread_calls_total;
        eng->telemetry.rss_bytes = bs::get_process_rss_bytes();

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[BilgeShard C++ Error] bs_engine_forward_batch: " << e.what() << std::endl;
        return -2;
    }
}

void bs_engine_get_telemetry(BSEngine* eng, BSTelemetry* out_tel) {
    if (!eng || !out_tel) return;
    eng->telemetry.rss_bytes = bs::get_process_rss_bytes();
    *out_tel = eng->telemetry;
}

void bs_engine_set_neuron_stats_buf(BSEngine* eng, float* stats_buf) {
    if (!eng) return;
    eng->neuron_stats_buf = stats_buf;
}

} // extern "C"
