#ifndef BILGESHARD_H
#define BILGESHARD_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BS_QTYPE_Q4_0 1
#define BS_QTYPE_Q2_A 2

// macOS QoS modes for cool / quiet M2 Air operation
#define BS_QOS_BACKGROUND 0  // E-cores preferred, coolest background mode
#define BS_QOS_UTILITY    1  // Cool / quiet utility mode (default)
#define BS_QOS_BALANCED   2  // User-initiated
#define BS_QOS_FAST       3  // User-interactive

// Logits computation mode in bs_engine_forward_batch
#define BS_LOGITS_NONE 0
#define BS_LOGITS_LAST 1
#define BS_LOGITS_ALL  2

typedef struct {
    // Offsets inside hot_attention.bin
    uint64_t input_norm_off;
    uint64_t post_norm_off;
    uint64_t q_norm_off;
    uint64_t k_norm_off;
    int32_t  has_q_norm;
    int32_t  has_k_norm;
    uint64_t q_proj_off;
    uint64_t k_proj_off;
    uint64_t v_proj_off;
    uint64_t o_proj_off;

    // Cold MLP shard info (layers/mlp_XX.bin)
    int32_t  mlp_qtype;
    uint64_t gate_off;
    uint64_t gate_bytes;
    uint64_t up_off;
    uint64_t up_bytes;
    uint64_t down_off;
    uint64_t tile_bytes;
} BSLayerDesc;

typedef struct {
    const char* bshard_dir;
    int32_t hidden_size;
    int32_t intermediate_size;
    int32_t num_layers;
    int32_t num_heads;
    int32_t num_kv_heads;
    int32_t head_dim;
    int32_t vocab_size;
    int32_t tile_size;
    int32_t num_tiles;
    float   rms_norm_eps;
    float   rope_theta;
    uint64_t final_norm_off;
    const BSLayerDesc* layers;
} BSModelConfig;

typedef struct {
    double last_step_ms;
    double last_io_ms;
    double last_compute_ms;
    double last_pause_ms;
    uint64_t last_bytes_read;
    uint64_t last_down_bytes_actual;
    uint64_t last_down_bytes_possible;
    uint64_t last_tiles_used;
    uint64_t last_tiles_total;
    uint64_t last_down_pread_calls;
    uint64_t hot_ram_bytes;
    uint64_t kv_ram_bytes;
    uint64_t stream_buf_bytes;
    uint64_t rss_bytes;
} BSTelemetry;

typedef struct BSEngine BSEngine;

BSEngine* bs_engine_create(
    const BSModelConfig* cfg,
    int32_t max_seq_len,
    int32_t max_slots,
    int32_t n_threads,
    int32_t qos_mode
);

void bs_engine_destroy(BSEngine* eng);

void bs_engine_reset_kv(BSEngine* eng, int32_t slot_id);

void bs_engine_set_runtime_opts(
    BSEngine* eng,
    float mlp_keep_ratio,
    int32_t layer_pause_ms,
    int32_t enable_prefetch,
    int32_t enable_nocache
);

// Forward a batch of tokens (supports single-token decode, chunked prefill, or multi-slot micro-batching).
// out_logits must have space for:
//   - BS_LOGITS_NONE: NULL allowed
//   - BS_LOGITS_LAST: vocab_size floats
//   - BS_LOGITS_ALL:  batch_size * vocab_size floats
// Returns 0 on success, non-zero on error.
int32_t bs_engine_forward_batch(
    BSEngine* eng,
    const int32_t* token_ids,
    const int32_t* positions,
    const int32_t* slot_ids,
    int32_t batch_size,
    int32_t logits_mode,
    float* out_logits
);

void bs_engine_get_telemetry(BSEngine* eng, BSTelemetry* out_tel);

// Optional calibration hook: pass a float[num_layers * intermediate_size] buffer (or NULL to disable)
// to accumulate mean |SwiGLU| neuron activations for Exact Permutation Hot-Neuron Packing.
void bs_engine_set_neuron_stats_buf(BSEngine* eng, float* stats_buf);

#ifdef __cplusplus
}
#endif

#endif // BILGESHARD_H
