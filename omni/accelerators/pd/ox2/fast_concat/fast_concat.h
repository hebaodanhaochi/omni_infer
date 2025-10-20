#ifndef FAST_CONCAT_H
#define FAST_CONCAT_H

#include <vector>
#include <iostream>
#include <chrono>
#include <thread>
#include <omp.h>

class FastInplaceConcat {
private:
    int height_, width_, channels_;

public:
    FastInplaceConcat(int h, int w, int c) : height_(h), width_(w), channels_(c)
    {}

    // 方法1: 直接内存重排（最快）
    void direct_rearrange(float *data);
    void direct_rearrange_parallel(float *data, int num_threads);

    // 方法2: 块交换优化
    void block_swap_optimized(float *data);
    void block_swap_optimized_parallel(float *data, int num_threads);

    // 方法3: 循环交换（最节省内存）
    void cyclic_swap(float *data);
    void cyclic_swap_parallel(float *data, int num_threads);

    void benchmark(float *data, const std::vector<int> &thread_configs, int num_runs = 10);

private:
    int tensor_size() const
    {
        return height_ * width_ * channels_;
    }
    int total_size() const
    {
        return 4 * tensor_size();
    }
    int row_size() const
    {
        return width_ * channels_;
    }
};

#endif