#include "fast_concat.h"
#include <vector>
#include <random>
#include <algorithm>

int main()
{
    // 张量形状 [61, 128, 176]
    const int H = 61, W = 128, C = 176;
    const int num_tensors = 4;
    const int total_elements = H * W * C * num_tensors;

    std::cout << "Optimized In-Place Tensor Concatenation Test" << std::endl;
    std::cout << "===========================================" << std::endl;
    std::cout << "Max available threads: " << omp_get_max_threads() << std::endl;

    // 分配连续内存
    std::vector<float> continuous_data(total_elements);

    // 用不同的值填充4个tensor
    int tensor_size = H * W * C;
    for (int i = 0; i < num_tensors; ++i) {
        float base_value = static_cast<float>(i + 1) * 10.0f;
        std::fill(
            continuous_data.begin() + i * tensor_size, continuous_data.begin() + (i + 1) * tensor_size, base_value);
    }

    // 创建拼接器
    FastInplaceConcat concat(H, W, C);

    // 测试不同的线程数
    std::vector<int> thread_configs = {1, 2, 4, 8, 16, 32};

    // 运行性能测试
    concat.benchmark(continuous_data.data(), thread_configs, 100);

    return 0;
}