#ifndef SVE_CONCAT_H
#define SVE_CONCAT_H

#include <vector>
#include <iostream>
#include <chrono>
#include <thread>
#include <omp.h>

class SVEInplaceConcat {
private:
    int height_, width_, channels_;

public:
    SVEInplaceConcat(int h, int w, int c) : height_(h), width_(w), channels_(c)
    {}

    void concatenate_inplace(float *data);
    void concatenate_inplace_parallel(float *data, int num_threads);
    void benchmark(float *data, const std::vector<int> &thread_configs, int num_runs = 10);

private:
    // 新的优化策略：按行处理，减少函数调用
    void process_row_swap(float *data, int h);
    void process_row_swap_parallel(float *data, int h);

    // 向量化交换函数（处理整行数据）
    void vectorized_row_swap(float *rowB, float *rowC, float *rowD, int width);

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