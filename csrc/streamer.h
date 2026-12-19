#ifndef BILGESHARD_STREAMER_H
#define BILGESHARD_STREAMER_H

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

#include "bilgeshard.h"
#include "quant.h"

namespace bs {

inline void apply_thread_qos(int qos_mode) {
#if defined(__APPLE__)
    qos_class_t qc = QOS_CLASS_UTILITY;
    if (qos_mode == BS_QOS_BACKGROUND) qc = QOS_CLASS_BACKGROUND;
    else if (qos_mode == BS_QOS_UTILITY) qc = QOS_CLASS_UTILITY;
    else if (qos_mode == BS_QOS_BALANCED) qc = QOS_CLASS_USER_INITIATED;
    else if (qos_mode == BS_QOS_FAST) qc = QOS_CLASS_USER_INTERACTIVE;
    pthread_set_qos_class_self_np(qc, 0);
#else
    (void)qos_mode;
#endif
}

inline void set_fd_nocache(int fd, bool enable) {
#if defined(F_NOCACHE)
    fcntl(fd, F_NOCACHE, enable ? 1 : 0);
#else
    (void)fd;
    (void)enable;
#endif
}

inline bool pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* ptr = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, ptr + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

// Double-buffered async prefetcher for Cold MLP gate_proj + up_proj shards.
class MLPStreamer {
public:
    std::vector<int> layer_fds;
    std::vector<BSLayerDesc> layers;
    std::vector<uint8_t> gate_up_buf[2];
    std::vector<uint8_t> down_tile_buf;

    bool nocache_enabled = true;
    int qos_mode = BS_QOS_UTILITY;

    // Async prefetch state
    std::thread io_thread;
    std::mutex mtx;
    std::condition_variable cv_req;
    std::condition_variable cv_done;
    bool stop_flag = false;
    bool has_req = false;
    int req_layer = -1;
    int req_slot = 0;
    bool slot_ready[2] = {false, false};
    int slot_layer[2] = {-1, -1};
    bool slot_ok[2] = {false, false};
    uint64_t slot_bytes[2] = {0, 0};

    ~MLPStreamer() {
        shutdown();
    }

    void init(
        const std::string& bshard_dir,
        const BSLayerDesc* layer_descs,
        int num_layers,
        int num_tiles,
        int qos,
        bool enable_nocache
    ) {
        qos_mode = qos;
        nocache_enabled = enable_nocache;
        layers.assign(layer_descs, layer_descs + num_layers);
        layer_fds.assign(num_layers, -1);

        size_t max_gu = 0;
        size_t max_down = 0;
        for (int l = 0; l < num_layers; ++l) {
            char rel[64];
            std::snprintf(rel, sizeof(rel), "/layers/mlp_%02d.bin", l);
            std::string full = bshard_dir + rel;
            int fd = open(full.c_str(), O_RDONLY);
            if (fd < 0) {
                throw std::runtime_error("Failed to open MLP shard: " + full);
            }
            set_fd_nocache(fd, nocache_enabled);
            layer_fds[l] = fd;

            size_t gu = static_cast<size_t>(layers[l].gate_bytes + layers[l].up_bytes);
            if (gu > max_gu) max_gu = gu;
            size_t dn = static_cast<size_t>(layers[l].tile_bytes) * static_cast<size_t>(num_tiles);
            if (dn > max_down) max_down = dn;
        }

        gate_up_buf[0].resize(max_gu);
        gate_up_buf[1].resize(max_gu);
        down_tile_buf.resize(max_down);

        stop_flag = false;
        io_thread = std::thread([this]() {
            apply_thread_qos(qos_mode);
            this->io_loop();
        });
    }

    void set_nocache(bool enable) {
        nocache_enabled = enable;
        for (int fd : layer_fds) {
            if (fd >= 0) set_fd_nocache(fd, enable);
        }
    }

    uint64_t buffer_bytes() const {
        return static_cast<uint64_t>(gate_up_buf[0].size() + gate_up_buf[1].size() + down_tile_buf.size());
    }

    void shutdown() {
        if (io_thread.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mtx);
                stop_flag = true;
            }
            cv_req.notify_one();
            io_thread.join();
        }
        for (int& fd : layer_fds) {
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
        }
    }

    // Request async load of layer l's gate+up into slot (l & 1)
    void prefetch_gate_up(int layer_idx) {
        const int slot = layer_idx & 1;
        std::unique_lock<std::mutex> lk(mtx);
        // Wait if a previous prefetch is still in flight
        cv_done.wait(lk, [&]() { return !has_req; });
        slot_ready[slot] = false;
        slot_layer[slot] = layer_idx;
        slot_ok[slot] = false;
        req_layer = layer_idx;
        req_slot = slot;
        has_req = true;
        lk.unlock();
        cv_req.notify_one();
    }

    // Wait for async prefetch of layer l to complete and return pointer to [gate | up]
    const uint8_t* wait_gate_up(int layer_idx, uint64_t* out_bytes_read) {
        const int slot = layer_idx & 1;
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]() { return slot_ready[slot] && slot_layer[slot] == layer_idx; });
        if (!slot_ok[slot]) {
            throw std::runtime_error("Async pread failed for layer " + std::to_string(layer_idx));
        }
        if (out_bytes_read) *out_bytes_read = slot_bytes[slot];
        return gate_up_buf[slot].data();
    }

    // Synchronous read of layer l's gate+up (when prefetch is disabled for benchmarking)
    const uint8_t* sync_read_gate_up(int layer_idx, uint64_t* out_bytes_read) {
        const int slot = layer_idx & 1;
        const auto& L = layers[layer_idx];
        const int fd = layer_fds[layer_idx];
        const size_t total = static_cast<size_t>(L.gate_bytes + L.up_bytes);
        bool ok = pread_exact(fd, gate_up_buf[slot].data(), total, L.gate_off);
        if (!ok) {
            throw std::runtime_error("Sync pread failed for layer " + std::to_string(layer_idx));
        }
        if (out_bytes_read) *out_bytes_read = total;
        return gate_up_buf[slot].data();
    }

    // Coalesced sparse reader: reads ONLY the sorted selected tile indices of down_proj!
    // Tiles are packed contiguously into down_tile_buf in the exact order of `selected_tiles`.
    // Returns total bytes read and outputs the exact number of coalesced pread() syscalls.
    uint64_t read_down_tiles(
        int layer_idx,
        const std::vector<int>& selected_tiles,
        uint64_t* out_pread_calls = nullptr
    ) {
        if (out_pread_calls) *out_pread_calls = 0;
        if (selected_tiles.empty()) return 0;
        const auto& L = layers[layer_idx];
        const int fd = layer_fds[layer_idx];
        const uint64_t tb = L.tile_bytes;

        struct Run {
            uint64_t file_off;
            size_t dst_pos;
            size_t nbytes;
        };
        std::vector<Run> runs;
        runs.reserve(selected_tiles.size());

        uint64_t total_bytes = 0;
        size_t dst_pos = 0;
        size_t i = 0;
        while (i < selected_tiles.size()) {
            size_t j = i + 1;
            while (j < selected_tiles.size() && selected_tiles[j] == selected_tiles[j - 1] + 1) {
                ++j;
            }
            const int start_tile = selected_tiles[i];
            const size_t run_len = j - i;
            const size_t run_bytes = run_len * static_cast<size_t>(tb);
            const uint64_t file_off = L.down_off + static_cast<uint64_t>(start_tile) * tb;
            runs.push_back({file_off, dst_pos, run_bytes});
            dst_pos += run_bytes;
            total_bytes += run_bytes;
            i = j;
        }

        if (out_pread_calls) *out_pread_calls = static_cast<uint64_t>(runs.size());

        // Single or small run count: direct sequential pread
        if (runs.size() <= 2) {
            for (const auto& r : runs) {
                if (!pread_exact(fd, down_tile_buf.data() + r.dst_pos, r.nbytes, r.file_off)) {
                    throw std::runtime_error("pread failed for down_proj tiles on layer " + std::to_string(layer_idx));
                }
            }
            return total_bytes;
        }

        // Multiple non-contiguous runs: exploit Apple Silicon multi-queue NVMe with 2 concurrent readers
        std::atomic<bool> failed{false};
        const size_t mid = runs.size() / 2;
        std::thread t2([&]() {
            apply_thread_qos(qos_mode);
            for (size_t k = mid; k < runs.size(); ++k) {
                if (!pread_exact(fd, down_tile_buf.data() + runs[k].dst_pos, runs[k].nbytes, runs[k].file_off)) {
                    failed.store(true);
                    return;
                }
            }
        });
        for (size_t k = 0; k < mid; ++k) {
            if (!pread_exact(fd, down_tile_buf.data() + runs[k].dst_pos, runs[k].nbytes, runs[k].file_off)) {
                failed.store(true);
                break;
            }
        }
        t2.join();
        if (failed.load()) {
            throw std::runtime_error("parallel pread failed for down_proj tiles on layer " + std::to_string(layer_idx));
        }
        return total_bytes;
    }

private:
    void io_loop() {
        while (true) {
            int l = -1;
            int slot = 0;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_req.wait(lk, [&]() { return stop_flag || has_req; });
                if (stop_flag) return;
                l = req_layer;
                slot = req_slot;
            }
            const auto& L = layers[l];
            const int fd = layer_fds[l];
            const size_t total = static_cast<size_t>(L.gate_bytes + L.up_bytes);
            bool ok = pread_exact(fd, gate_up_buf[slot].data(), total, L.gate_off);
            {
                std::lock_guard<std::mutex> lk(mtx);
                slot_ok[slot] = ok;
                slot_bytes[slot] = total;
                slot_ready[slot] = true;
                has_req = false;
            }
            cv_done.notify_all();
        }
    }
};

} // namespace bs

#endif // BILGESHARD_STREAMER_H
