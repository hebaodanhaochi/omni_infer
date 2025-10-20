#include "fast_concat.h"
#include <cstring>
#include <algorithm>

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

// 方法1: 直接内存重排（性能最优）
void FastInplaceConcat::direct_rearrange(float *data)
{
    const int tensor_size = this->tensor_size();
    const int row_size = this->row_size();

    // 从后往前处理，避免覆盖未处理的数据
    for (int h = height_ - 1; h >= 0; --h) {
        for (int w = width_ - 1; w >= 0; --w) {
            int src_pos = h * row_size + w * channels_;
            int dst_pos = h * row_size * 4 + w * channels_ * 4;

            // 如果源位置和目标位置不同，需要移动
            if (src_pos != dst_pos) {
                // 移动第一个tensor（A）到正确位置
                memmove(data + dst_pos, data + src_pos, channels_ * sizeof(float));
            }

            // 直接复制其他tensor到正确位置
            memcpy(data + dst_pos + channels_,
                data + 2 * tensor_size + src_pos,  // Tensor C -> 位置2
                channels_ * sizeof(float));

            memcpy(data + dst_pos + 2 * channels_,
                data + tensor_size + src_pos,  // Tensor B -> 位置3
                channels_ * sizeof(float));

            memcpy(data + dst_pos + 3 * channels_,
                data + 3 * tensor_size + src_pos,  // Tensor D -> 位置4
                channels_ * sizeof(float));
        }
    }
}

void FastInplaceConcat::direct_rearrange_parallel(float *data, int num_threads)
{
    const int tensor_size = this->tensor_size();
    const int row_size = this->row_size();

    omp_set_num_threads(num_threads);

// 并行处理不同的行
#pragma omp parallel for schedule(static)
    for (int h = 0; h < height_; ++h) {
        // 为每个线程创建临时缓冲区（避免竞争）
        const int buffer_size = channels_ * 3;  // 存储B,C,D三个tensor的数据
        float temp_buffer[buffer_size];

        for (int w = 0; w < width_; ++w) {
            int src_pos = h * row_size + w * channels_;
            int dst_pos = h * row_size * 4 + w * channels_ * 4;

            // 先保存B,C,D的数据到临时缓冲区
            memcpy(temp_buffer, data + tensor_size + src_pos, channels_ * 3 * sizeof(float));

            // 移动A到正确位置（如果需要）
            if (src_pos != dst_pos) {
                memmove(data + dst_pos, data + src_pos, channels_ * sizeof(float));
            }

            // 从临时缓冲区复制B,C,D到正确位置
            memcpy(data + dst_pos + channels_,
                temp_buffer + channels_ * 2,  // C在临时缓冲区的位置
                channels_ * sizeof(float));

            memcpy(data + dst_pos + 2 * channels_,
                temp_buffer,  // B在临时缓冲区的位置
                channels_ * sizeof(float));

            memcpy(data + dst_pos + 3 * channels_,
                temp_buffer + channels_,  // D在临时缓冲区的位置
                channels_ * sizeof(float));
        }
    }
}

// 方法2: 优化的块交换（减少内存操作）
void FastInplaceConcat::block_swap_optimized(float *data)
{
    const int tensor_size = this->tensor_size();
    const int row_size = this->row_size();

    // 使用更大的块进行处理
    const int block_channels = std::min(256, channels_);  // 优化块大小

    for (int h = 0; h < height_; ++h) {
        for (int w = 0; w < width_; ++w) {
            int base_src = h * row_size + w * channels_;
            int base_dst = h * row_size * 4 + w * channels_ * 4;

            float temp[block_channels];

            // 分块处理
            for (int c = 0; c < channels_; c += block_channels) {
                int current_block = std::min(block_channels, channels_ - c);

                // 保存A
                memcpy(temp, data + base_src + c, current_block * sizeof(float));

                // C -> 位置2
                memcpy(data + base_dst + c + channels_,
                    data + 2 * tensor_size + base_src + c,
                    current_block * sizeof(float));

                // B -> 位置3
                memcpy(data + base_dst + c + 2 * channels_,
                    data + tensor_size + base_src + c,
                    current_block * sizeof(float));

                // D -> 位置4
                memcpy(data + base_dst + c + 3 * channels_,
                    data + 3 * tensor_size + base_src + c,
                    current_block * sizeof(float));

                // A -> 位置1
                memcpy(data + base_dst + c, temp, current_block * sizeof(float));
            }
        }
    }
}

void FastInplaceConcat::block_swap_optimized_parallel(float *data, int num_threads)
{
    const int tensor_size = this->tensor_size();
    const int row_size = this->row_size();
    const int block_channels = std::min(256, channels_);

    omp_set_num_threads(num_threads);

#pragma omp parallel for schedule(static) collapse(2)
    for (int h = 0; h < height_; ++h) {
        for (int w = 0; w < width_; ++w) {
            float temp[block_channels];
            int base_src = h * row_size + w * channels_;
            int base_dst = h * row_size * 4 + w * channels_ * 4;

            for (int c = 0; c < channels_; c += block_channels) {
                int current_block = std::min(block_channels, channels_ - c);

                memcpy(temp, data + base_src + c, current_block * sizeof(float));
                memcpy(data + base_dst + c + channels_,
                    data + 2 * tensor_size + base_src + c,
                    current_block * sizeof(float));
                memcpy(data + base_dst + c + 2 * channels_,
                    data + tensor_size + base_src + c,
                    current_block * sizeof(float));
                memcpy(data + base_dst + c + 3 * channels_,
                    data + 3 * tensor_size + base_src + c,
                    current_block * sizeof(float));
                memcpy(data + base_dst + c, temp, current_block * sizeof(float));
            }
        }
    }
}

// 辅助函数：计算目标位置
int get_target_position(int pos, int h, int w, int c)
{
    int tensor_size = h * w * c;
    int tensor_idx = pos / tensor_size;
    int pos_in_tensor = pos % tensor_size;

    // 重映射规则：A->A, B->C, C->D, D->B
    int new_tensor_idx;
    switch (tensor_idx) {
        case 0:
            new_tensor_idx = 0;
            break;  // A -> A
        case 1:
            new_tensor_idx = 2;
            break;  // B -> C
        case 2:
            new_tensor_idx = 3;
            break;  // C -> D
        case 3:
            new_tensor_idx = 1;
            break;  // D -> B
        default:
            new_tensor_idx = tensor_idx;
    }

    return new_tensor_idx * tensor_size + pos_in_tensor;
}

// 方法3: 循环交换（最节省内存，但可能稍慢）
void FastInplaceConcat::cyclic_swap(float *data)
{
    const int tensor_size = this->tensor_size();

    // 使用循环交换算法，只需要O(1)额外空间
    for (int i = 0; i < tensor_size; ++i) {
        float temp = data[i];
        int current = i;
        int next = get_target_position(current, height_, width_, channels_);

        while (next != i) {
            data[current] = data[next];
            current = next;
            next = get_target_position(current, height_, width_, channels_);
        }
        data[current] = temp;
    }
}

void FastInplaceConcat::benchmark(float *data, const std::vector<int> &thread_configs, int num_runs)
{
    std::cout << "=== High Performance In-Place Concatenation Benchmark ===" << std::endl;
    std::cout << "Input: 4 tensors of shape [" << height_ << ", " << width_ << ", " << channels_ << "]" << std::endl;
    std::cout << "Output: 1 tensor of shape [" << height_ << ", " << width_ << ", " << 4 * channels_ << "]"
              << std::endl;
    std::cout << "Total elements: " << total_size() << " floats" << std::endl;
    std::cout << std::endl;

    // 备份原始数据
    std::vector<float> backup_data(data, data + total_size());

    // 测试三种方法
    std::vector<std::pair<std::string, std::function<void(float *)>>> methods = {
        {"Direct Rearrange", [this](float *d) { direct_rearrange(d); }},
        {"Block Swap Optimized", [this](float *d) { block_swap_optimized(d); }},
        {"Cyclic Swap", [this](float *d) { cyclic_swap(d); }}};

    std::vector<std::pair<std::string, std::function<void(float *, int)>>> parallel_methods = {
        {"Direct Rearrange Parallel", [this](float *d, int t) { direct_rearrange_parallel(d, t); }},
        {"Block Swap Optimized Parallel", [this](float *d, int t) { block_swap_optimized_parallel(d, t); }}};

    // 单线程测试
    std::cout << "=== Single Thread Performance ===" << std::endl;
    for (const auto &[name, func] : methods) {
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < num_runs; ++i) {
            std::copy(backup_data.begin(), backup_data.end(), data);
            func(data);
        }
        auto end = std::chrono::high_resolution_clock::now();
        auto time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / num_runs;

        std::cout << name << ": " << time << " μs" << std::endl;
    }

    // 多线程测试
    std::cout << "\n=== Multi-thread Performance ===" << std::endl;
    for (int threads : thread_configs) {
        std::cout << "\n--- " << threads << " Threads ---" << std::endl;

        for (const auto &[name, func] : parallel_methods) {
            auto start = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < num_runs; ++i) {
                std::copy(backup_data.begin(), backup_data.end(), data);
                func(data, threads);
            }
            auto end = std::chrono::high_resolution_clock::now();
            auto time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / num_runs;

            std::cout << name << ": " << time << " μs" << std::endl;
        }
    }

    // 验证结果
    std::copy(backup_data.begin(), backup_data.end(), data);
    direct_rearrange(data);

    bool valid = true;
    // 简化验证
    for (int i = 0; i < std::min(1000, total_size()); i += 100) {
        int expected_val = (i / tensor_size()) + 1;  // 根据原始位置计算期望值
        if (std::abs(data[i] - expected_val) > 1e-6) {
            valid = false;
            break;
        }
    }

    if (valid) {
        std::cout << "\n✓ Result validation passed" << std::endl;
    } else {
        std::cout << "\n✗ Result validation failed" << std::endl;
    }
}