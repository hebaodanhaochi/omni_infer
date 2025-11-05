#include "sve_concat.h"
#include <cstring>
#include <algorithm>

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>

// SVE优化的行交换函数 - 一次处理整行数据
void SVEInplaceConcat::vectorized_row_swap(float *rowB, float *rowC, float *rowD, int width)
{
    const int sve_vl = svcntw();  // SVE向量长度

    // 一次性处理整个宽度维度，减少外层循环
    for (int w = 0; w < width; ++w) {
        float *b_ptr = rowB + w * channels_;
        float *c_ptr = rowC + w * channels_;
        float *d_ptr = rowD + w * channels_;

        // 使用SVE一次性交换整个通道块
        int i = 0;

        // 处理完整的SVE向量块
        for (; i + sve_vl <= channels_; i += sve_vl) {
            svbool_t pg = svptrue_b32();

            // 加载B和C的数据
            svfloat32_t b_vec = svld1(pg, b_ptr + i);
            svfloat32_t c_vec = svld1(pg, c_ptr + i);

            // B <- C, C <- B (交换B和C)
            svst1(pg, b_ptr + i, c_vec);
            svst1(pg, c_ptr + i, b_vec);

            // 现在B包含原C的数据，与D交换
            svfloat32_t new_b_vec = svld1(pg, b_ptr + i);
            svfloat32_t d_vec = svld1(pg, d_ptr + i);

            // B <- D, D <- new_B (原C)
            svst1(pg, b_ptr + i, d_vec);
            svst1(pg, d_ptr + i, new_b_vec);
        }

        // 处理剩余元素
        if (i < channels_) {
            svbool_t pg = svwhilelt_b32(i, channels_);

            svfloat32_t b_vec = svld1(pg, b_ptr + i);
            svfloat32_t c_vec = svld1(pg, c_ptr + i);
            svfloat32_t d_vec = svld1(pg, d_ptr + i);

            // 交换: B->temp, B<-C, C<-temp
            svfloat32_t temp = b_vec;
            svst1(pg, b_ptr + i, c_vec);
            svst1(pg, c_ptr + i, temp);

            // 再次交换: B->temp, B<-D, D<-temp
            temp = svld1(pg, b_ptr + i);
            svst1(pg, b_ptr + i, d_vec);
            svst1(pg, d_ptr + i, temp);
        }
    }
}

#else
// 基础优化版本 - 使用memcpy和缓存优化
void SVEInplaceConcat::vectorized_row_swap(float *rowB, float *rowC, float *rowD, int width)
{
    // 使用较大的缓冲区减少内存操作次数
    const int optimal_block_size = 256;  // 根据缓存大小调整

    for (int w = 0; w < width; ++w) {
        float *b_ptr = rowB + w * channels_;
        float *c_ptr = rowC + w * channels_;
        float *d_ptr = rowD + w * channels_;

        // 如果通道数较大，使用块处理
        if (channels_ > optimal_block_size) {
            float temp[optimal_block_size];

            int i = 0;
            for (; i + optimal_block_size <= channels_; i += optimal_block_size) {
                // 交换B和C
                memcpy(temp, b_ptr + i, optimal_block_size * sizeof(float));
                memcpy(b_ptr + i, c_ptr + i, optimal_block_size * sizeof(float));
                memcpy(c_ptr + i, temp, optimal_block_size * sizeof(float));

                // 交换新的B(原C)和D
                memcpy(temp, b_ptr + i, optimal_block_size * sizeof(float));
                memcpy(b_ptr + i, d_ptr + i, optimal_block_size * sizeof(float));
                memcpy(d_ptr + i, temp, optimal_block_size * sizeof(float));
            }

            // 处理剩余部分
            for (; i < channels_; ++i) {
                float temp = b_ptr[i];
                b_ptr[i] = c_ptr[i];
                c_ptr[i] = temp;

                temp = b_ptr[i];
                b_ptr[i] = d_ptr[i];
                d_ptr[i] = temp;
            }
        } else {
            // 通道数较小，直接交换
            for (int i = 0; i < channels_; ++i) {
                float temp = b_ptr[i];
                b_ptr[i] = c_ptr[i];
                c_ptr[i] = temp;

                temp = b_ptr[i];
                b_ptr[i] = d_ptr[i];
                d_ptr[i] = temp;
            }
        }
    }
}
#endif

void SVEInplaceConcat::process_row_swap(float *data, int h)
{
    const int row_size = width_ * channels_;
    const int tensor_size = height_ * row_size;

    float *rowB = data + tensor_size + h * row_size;      // 第二个tensor的第h行
    float *rowC = data + 2 * tensor_size + h * row_size;  // 第三个tensor的第h行
    float *rowD = data + 3 * tensor_size + h * row_size;  // 第四个tensor的第h行

    vectorized_row_swap(rowB, rowC, rowD, width_);
}

void SVEInplaceConcat::process_row_swap_parallel(float *data, int h)
{
    const int row_size = width_ * channels_;
    const int tensor_size = height_ * row_size;

    float *rowB = data + tensor_size + h * row_size;
    float *rowC = data + 2 * tensor_size + h * row_size;
    float *rowD = data + 3 * tensor_size + h * row_size;

    vectorized_row_swap(rowB, rowC, rowD, width_);
}

void SVEInplaceConcat::concatenate_inplace(float *data)
{
#if defined(__ARM_FEATURE_SVE)
    std::cout << "Using SVE optimized row processing" << std::endl;
#else
    std::cout << "Using basic row processing" << std::endl;
#endif

    // 按行处理，提高缓存局部性
    for (int h = 0; h < height_; ++h) {
        process_row_swap(data, h);
    }
}

void SVEInplaceConcat::concatenate_inplace_parallel(float *data, int num_threads)
{
    omp_set_num_threads(num_threads);

    // 并行处理不同的行
#pragma omp parallel for schedule(static)
    for (int h = 0; h < height_; ++h) {
        process_row_swap_parallel(data, h);
    }
}

void SVEInplaceConcat::benchmark(float *data, const std::vector<int> &thread_configs, int num_runs)
{
    std::cout << "=== Optimized Row-based Concatenation Benchmark ===" << std::endl;
    std::cout << "Input: 4 tensors of shape [" << height_ << ", " << width_ << ", " << channels_ << "]" << std::endl;
    std::cout << "Output: 1 tensor of shape [" << height_ << ", " << width_ << ", " << 4 * channels_ << "]"
              << std::endl;
    std::cout << "Total elements: " << total_size() << " floats" << std::endl;

#if defined(__ARM_FEATURE_SVE)
    std::cout << "SVE vector length: " << svcntw() << " floats" << std::endl;
#else
    std::cout << "Using basic optimization" << std::endl;
#endif

    std::cout << "Processing strategy: Row-based with vectorized channel swapping" << std::endl;
    std::cout << "OpenMP max threads: " << omp_get_max_threads() << std::endl;
    std::cout << std::endl;

    // 备份原始数据
    std::vector<float> backup_data(data, data + total_size());

    // 测试单线程
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < num_runs; ++i) {
        std::copy(backup_data.begin(), backup_data.end(), data);
        concatenate_inplace(data);
    }
    auto end = std::chrono::high_resolution_clock::now();
    auto single_thread_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / num_runs;

    std::cout << "Single-thread: " << single_thread_time << " μs (baseline)" << std::endl;

    // 测试多线程配置
    for (int threads : thread_configs) {
        start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < num_runs; ++i) {
            std::copy(backup_data.begin(), backup_data.end(), data);
            concatenate_inplace_parallel(data, threads);
        }
        end = std::chrono::high_resolution_clock::now();
        auto parallel_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / num_runs;

        double speedup = static_cast<double>(single_thread_time) / parallel_time;
        double efficiency = (speedup / threads) * 100;

        std::cout << threads << " threads: " << parallel_time << " μs (" << speedup << "x speedup, " << efficiency
                  << "% efficiency)" << std::endl;
    }

    // 验证结果
    std::copy(backup_data.begin(), backup_data.end(), data);
    concatenate_inplace(data);

    bool valid = true;
    // 验证关键位置
    for (int h = 0; h < std::min(5, height_) && valid; ++h) {
        for (int w = 0; w < std::min(5, width_) && valid; ++w) {
            for (int c = 0; c < std::min(5, channels_) && valid; ++c) {
                int base_offset = h * width_ * channels_ * 4 + w * channels_ * 4;

                // 检查第一个tensor
                int src_offset1 = h * width_ * channels_ + w * channels_ + c;
                if (std::abs(data[base_offset + c] - backup_data[src_offset1]) > 1e-6f) {
                    valid = false;
                    break;
                }

                // 检查第三个tensor现在在第二个位置
                int src_offset3 = 2 * tensor_size() + h * width_ * channels_ + w * channels_ + c;
                if (std::abs(data[base_offset + channels_ + c] - backup_data[src_offset3]) > 1e-6f) {
                    valid = false;
                    break;
                }
            }
        }
    }

    if (valid) {
        std::cout << "\n✓ Result validation passed" << std::endl;
    } else {
        std::cout << "\n✗ Result validation failed" << std::endl;
    }

    std::cout << "==================================================" << std::endl;
}