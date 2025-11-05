#pragma once
#include <iostream>
#include <cstring>
#include <chrono>
#include <vector>
#include <numeric>
#include <algorithm>
#include <iomanip>
#include <stdexcept>

class KVCacheMerger {
private:
    const int num_layers_;
    const int block_size_;
    const int kv_dimension_;
    const int tp_;

    struct Dims {
        // Per-segment columns per shard (length K)
        std::vector<int> seg_cols_per_shard;
        int total_shard   = 0; // sum(seg_cols_per_shard)
        int total_merged  = 0; // total_shard * tp_
    } dims_;

public:
    // // Legacy constructor (kept for backward compatibility) — defaults to FGSA 8:1:2
    // // Sum is forced to equal kv_dimension_ to avoid integer rounding drift.
    // KVCacheMerger(int num_layers = 61, int block_size = 128, int kv_dimension = 704, int tp = 1)
    //     : num_layers_(num_layers), block_size_(block_size), kv_dimension_(kv_dimension), tp_(tp) {
    //     int L0 = (kv_dimension_ * 8) / 11;
    //     int L1 = (kv_dimension_ * 1) / 11;
    //     int L2 = kv_dimension_ - L0 - L1; // force sum == kv_dimension_
    //     std::vector<int> merged = { L0, L1, L2 };
    //     normalize_and_set_segments_(merged);
    // }

    // New constructor: pass k merged segment lengths (sum must equal kv_dimension_)
    // Example: KVCacheMerger(H, B, W, tp, {512, 64, 128})
    KVCacheMerger(int num_layers, int block_size, int kv_dimension, int tp,
                  const std::vector<int>& seg_merged_lengths)
        : num_layers_(num_layers), block_size_(block_size), kv_dimension_(kv_dimension), tp_(tp) {
        if (seg_merged_lengths.empty()) {
            throw std::invalid_argument("seg_merged_lengths must not be empty");
        }
        normalize_and_set_segments_(seg_merged_lengths);
    }

    // Get TP value
    int get_tp() const { return tp_; }

    // Merge shards for a single block.
    // src layout (one block, tp shards concatenated):
    //   [ tp0.seg0 | tp0.seg1 | ... | tp0.seg{K-1} | tp1.seg0 | ... | tp{tp-1}.seg{K-1} ]
    // Each seg_i block for a shard is row-major (H,B,cols_i_per_shard).
    //
    // dst layout (one block, segment-major):
    //   [ seg0(H,B,cols0*tp) | seg1(H,B,cols1*tp) | ... | seg{K-1}(H,B,colsk*tp) ]
    // Within each segment row, concatenate tp shards in order.
    void merge_shards(const short* src, short* dst) const {
        // No split: copy entire block
        if (tp_ == 1) {
            std::memcpy(dst, src,
                        static_cast<size_t>(num_layers_) *
                        static_cast<size_t>(block_size_) *
                        static_cast<size_t>(kv_dimension_) * sizeof(short));
            return;
        }

        const int H = num_layers_;
        const int B = block_size_;
        const int K = static_cast<int>(dims_.seg_cols_per_shard.size());

        // Derived sizes
        const std::vector<int>& seg_cols = dims_.seg_cols_per_shard; // per-shard cols for each segment
        std::vector<size_t> seg_layer_elems(K), seg_block_elems(K);
        std::vector<size_t> full_seg_elems(K), seg_dst_base(K), seg_layer_merged_elems(K);

        // Totals (sanity)
        int total_shard_cols = std::accumulate(seg_cols.begin(), seg_cols.end(), 0);
        // const int Wsh = total_shard_cols;          // per-shard total width
        const int W   = total_shard_cols * tp_;    // merged total width
        if (W != kv_dimension_) {
            throw std::runtime_error("merge_shards: computed merged width W != kv_dimension_");
        }

        // Per-shard strides
        for (int i = 0; i < K; ++i) {
            seg_layer_elems[i] = static_cast<size_t>(B) * static_cast<size_t>(seg_cols[i]); // per shard
            seg_block_elems[i] = static_cast<size_t>(H) * seg_layer_elems[i];               // per shard
        }

        // dst segment-major layout bases and strides
        size_t acc_dst = 0;
        for (int i = 0; i < K; ++i) {
            const size_t merged_cols_i = static_cast<size_t>(seg_cols[i]) * static_cast<size_t>(tp_);
            full_seg_elems[i]         = static_cast<size_t>(H) * static_cast<size_t>(B) * merged_cols_i;
            seg_layer_merged_elems[i] = static_cast<size_t>(B) * merged_cols_i;
            seg_dst_base[i]           = acc_dst;
            acc_dst += full_seg_elems[i];
        }

        // Compute per-shard base pointers for this block
        // src is one block: shard i starts at src + i * (sum_j seg_block_elems[j])
        const size_t shard_block_elems =
            std::accumulate(seg_block_elems.begin(), seg_block_elems.end(), static_cast<size_t>(0));

        const int TP_MAX = 64;
        if (tp_ > TP_MAX) throw std::runtime_error("merge_shards: tp_ too large for stack pointers");
        const short* shard_base_ptrs[TP_MAX];
        for (int shard = 0; shard < tp_; ++shard) {
            shard_base_ptrs[shard] = src + static_cast<size_t>(shard) * shard_block_elems;
        }

        // Precompute per-segment src block offsets (within a shard)
        std::vector<size_t> src_seg_block_off(K);
        {
            size_t acc = 0;
            for (int i = 0; i < K; ++i) {
                src_seg_block_off[i] = acc; // start of seg i within shard's block
                acc += seg_block_elems[i];
            }
        }

        // Merge: segment -> shard -> layer -> row; pointer increments in innermost loop
        for (int seg = 0; seg < K; ++seg) {
            const int    cols_r           = seg_cols[seg];            // per-shard columns for this segment
            const size_t src_layer_stride = seg_layer_elems[seg];     // per-layer elems (per shard, this segment)
            const size_t src_seg_block    = src_seg_block_off[seg];
            const size_t dst_layer_stride = seg_layer_merged_elems[seg];
            const size_t dst_row_stride   = static_cast<size_t>(cols_r) * static_cast<size_t>(tp_);

            for (int shard = 0; shard < tp_; ++shard) {
                const short* src_seg_block_base = shard_base_ptrs[shard] + src_seg_block;

                for (int h = 0; h < H; ++h) {
                    const short* src_layer_base = src_seg_block_base + static_cast<size_t>(h) * src_layer_stride;
                    short* dst_layer_base = dst + seg_dst_base[seg] + static_cast<size_t>(h) * dst_layer_stride;

                    // Row 0 base for this shard's columns in merged segment
                    short* dst_row_ptr = dst_layer_base + static_cast<size_t>(shard) * static_cast<size_t>(cols_r);
                    const short* src_row_ptr = src_layer_base;

                    for (int b = 0; b < B; ++b) {
                        std::memcpy(dst_row_ptr, src_row_ptr, static_cast<size_t>(cols_r) * sizeof(short));
                        src_row_ptr += cols_r;         // next source row (row-major)
                        dst_row_ptr += dst_row_stride; // next destination row (row-major, width cols_r*tp)
                    }
                }
            }
        }
    }

    // Initialize source memory with simple sequential pattern for verification
    // Layout respected: for each shard -> for each layer -> for each token row -> contiguous total_shard columns
    void initialize_simple_pattern(short* src) const {
        const int elements_per_shard = num_layers_ * block_size_ * dims_.total_shard;

        short counter = 1;
        for (int shard = 0; shard < tp_; ++shard) {
            for (int layer = 0; layer < num_layers_; ++layer) {
                for (int token = 0; token < block_size_; ++token) {
                    const int base_idx = shard * elements_per_shard +
                                         layer * block_size_ * dims_.total_shard +
                                         token * dims_.total_shard;
                    for (int i = 0; i < dims_.total_shard; ++i) {
                        src[base_idx + i] = counter++;
                    }
                }
            }
        }
    }

    // Verify merged results for a single token (token_index) across all layers
    // This version matches the segment-major dst layout and supports K segments.
    bool verify_results_single_block(const short* src, const short* dst, int token_index = 0) const {
        if (tp_ == 1) return true;

        const int H = num_layers_;
        const int B = block_size_;
        const int K = static_cast<int>(dims_.seg_cols_per_shard.size());
        const std::vector<int>& seg_cols = dims_.seg_cols_per_shard;

        // Build strides/bases
        std::vector<size_t> seg_layer_elems(K), seg_block_elems(K);
        std::vector<size_t> full_seg_elems(K), seg_dst_base(K), seg_layer_merged_elems(K);
        for (int i = 0; i < K; ++i) {
            seg_layer_elems[i] = static_cast<size_t>(B) * static_cast<size_t>(seg_cols[i]); // per shard
            seg_block_elems[i] = static_cast<size_t>(H) * seg_layer_elems[i];
            const size_t merged_cols_i = static_cast<size_t>(seg_cols[i]) * static_cast<size_t>(tp_);
            full_seg_elems[i]         = static_cast<size_t>(H) * static_cast<size_t>(B) * merged_cols_i;
            seg_layer_merged_elems[i] = static_cast<size_t>(B) * merged_cols_i;
            seg_dst_base[i]           = (i == 0) ? 0 : (seg_dst_base[i-1] + full_seg_elems[i-1]);
        }
        const size_t shard_block_elems =
            std::accumulate(seg_block_elems.begin(), seg_block_elems.end(), static_cast<size_t>(0));

        // const int elements_per_shard = num_layers_ * block_size_ * dims_.total_shard;

        std::cout << "\n=== Detailed Verification (Single Token) ===\n";
        std::cout << "Config: H=" << H << " B=" << B << " W=" << kv_dimension_ << " tp=" << tp_ << " K=" << K << "\n";
        std::cout << "Per-shard seg cols: [";
        for (int i = 0; i < K; ++i) std::cout << seg_cols[i] << (i+1<K ? ", " : "");
        std::cout << "]\n";
        std::cout << "Verify token_index=" << token_index << " across all layers\n";

        bool all_ok = true;

        for (int h = 0; h < H; ++h) {
            // Print and verify each segment row for this layer/token
            std::cout << "\nLayer " << h << ":\n";
            for (int seg = 0; seg < K; ++seg) {
                const int cols_r = seg_cols[seg];
                // dst address for this layer/token/segment (segment-major)
                const size_t dst_layer_base = seg_dst_base[seg] + static_cast<size_t>(h) * seg_layer_merged_elems[seg];
                const size_t dst_row_offset = static_cast<size_t>(token_index) * static_cast<size_t>(cols_r) * static_cast<size_t>(tp_);
                const short* dst_row = dst + dst_layer_base + dst_row_offset;

                std::cout << "  seg" << seg << " row: ";
                for (int shard = 0; shard < tp_; ++shard) {
                    const short* dst_row_shard = dst_row + static_cast<size_t>(shard) * static_cast<size_t>(cols_r);
                    for (int i = 0; i < std::min(cols_r, 16); ++i) { // print first <=16 cols per shard
                        std::cout << std::setw(4) << dst_row_shard[i] << " ";
                    }
                    if (cols_r > 16) std::cout << "... ";
                }
                std::cout << "\n";

                // Verify against src shards
                for (int shard = 0; shard < tp_; ++shard) {
                    // src shard base (one block)
                    const size_t src_shard_base = static_cast<size_t>(shard) * shard_block_elems;
                    // Offset of this segment within shard block
                    size_t src_seg_block_off = 0;
                    for (int s = 0; s < seg; ++s) src_seg_block_off += seg_block_elems[s];
                    // Offset for this layer within segment block
                    const size_t src_layer_off = static_cast<size_t>(h) * seg_layer_elems[seg];
                    // Row (token) offset within layer
                    const size_t src_row_off = static_cast<size_t>(token_index) * static_cast<size_t>(cols_r);
                    const short* src_row = src + src_shard_base + src_seg_block_off + src_layer_off + src_row_off;

                    const short* dst_row_shard = dst_row + static_cast<size_t>(shard) * static_cast<size_t>(cols_r);
                    for (int i = 0; i < cols_r; ++i) {
                        short expected = src_row[i];
                        short actual   = dst_row_shard[i];
                        if (expected != actual) {
                            std::cout << "ERROR: layer=" << h << " seg=" << seg << " shard=" << shard
                                      << " col=" << i << " expected=" << expected
                                      << " actual=" << actual << "\n";
                            all_ok = false;
                            // continue checking to list all mismatches
                        }
                    }
                }
            }
        }

        if (all_ok) {
            std::cout << "\n✓ All values verified correctly!\n";
        } else {
            std::cout << "\n✗ Some values are incorrect!\n";
        }
        return all_ok;
    }

    // Get total memory size in bytes
    size_t get_total_memory_size() const {
        return static_cast<size_t>(num_layers_) *
               static_cast<size_t>(block_size_) *
               static_cast<size_t>(dims_.total_shard) *
               static_cast<size_t>(tp_) * sizeof(short);
    }

    // Print configuration info
    void print_config() const {
        std::cout << "Configuration: [H=" << num_layers_ << ", B=" << block_size_
                  << ", W=" << kv_dimension_ << "]\n";
        std::cout << "TP: " << tp_ << "\n";
        std::cout << "Segments (per shard cols): [";
        for (size_t i = 0; i < dims_.seg_cols_per_shard.size(); ++i) {
            std::cout << dims_.seg_cols_per_shard[i] << (i + 1 < dims_.seg_cols_per_shard.size() ? ", " : "");
        }
        std::cout << "]\n";
        std::cout << "Per-shard total: " << dims_.total_shard
                  << " | Merged total: " << dims_.total_merged << "\n";
        std::cout << "Total memory: " << get_total_memory_size() / (1024.0 * 1024.0) << " MB\n";
    }

private:
    void normalize_and_set_segments_(const std::vector<int>& seg_merged_lengths) {
        long long sum = 0;
        for (int L : seg_merged_lengths) {
            if (L <= 0) throw std::invalid_argument("segment length must be positive");
            sum += L;
        }
        if (sum != kv_dimension_) {
            throw std::invalid_argument("sum(seg_merged_lengths) must equal kv_dimension");
        }
        dims_.seg_cols_per_shard.clear();
        dims_.seg_cols_per_shard.reserve(seg_merged_lengths.size());
        dims_.total_shard = 0;
        dims_.total_merged = 0;

        for (int L : seg_merged_lengths) {
            if (L % tp_ != 0) {
                throw std::invalid_argument("each segment merged length must be divisible by tp");
            }
            const int per_shard = L / tp_;
            dims_.seg_cols_per_shard.push_back(per_shard);
            dims_.total_shard  += per_shard;
            dims_.total_merged += per_shard * tp_;
        }
        // Final safety
        if (dims_.total_merged != kv_dimension_) {
            throw std::runtime_error("internal error: total_merged != kv_dimension");
        }
    }
};