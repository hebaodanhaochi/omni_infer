#ifndef TENSOR_CONCAT_H
#define TENSOR_CONCAT_H

#include <vector>
#include <memory>
#include <chrono>
#include <iostream>
#include <cmath>
#include <cstring>
#include <span>
#include <ranges>
#include <algorithm>

// ARM NEON头文件
#ifdef __ARM_NEON
#include <arm_neon.h>
#define HAS_NEON 1
#else
#define HAS_NEON 0
#pragma message("NEON not available, using standard implementation")
#endif

// ARM SVE头文件
#ifdef __ARM_FEATURE_SVE
#include <arm_sve.h>
#define HAS_SVE 1
#else
#define HAS_SVE 0
#pragma message("SVE not available, using standard implementation")
#endif

class ARMTensorConcat {
private:
    size_t batch_, height_, width_, channels_;
    
public:
    ARMTensorConcat(size_t b, size_t h, size_t w, size_t c) 
        : batch_(b), height_(h), width_(w), channels_(c) {}
    
    // 基础版本：使用memcpy
    void concatenate_basic(const std::vector<float*>& src_tensors, float* dst);
    
    // NEON SIMD优化版本
    void concatenate_neon(const std::vector<float*>& src_tensors, float* dst);
    
    // SVE SIMD优化版本
    void concatenate_sve(const std::vector<float*>& src_tensors, float* dst);
    
    // 多线程优化版本
    void concatenate_parallel(const std::vector<float*>& src_tensors, float* dst, int num_threads = 4);
    
    // 多线程+SVE版本
    void concatenate_parallel_sve(const std::vector<float*>& src_tensors, float* dst, int num_threads = 4);
    
    // C++20版本：使用span和ranges
    void concatenate_cpp20(std::span<const float*> src_tensors, std::span<float> dst);
    
    // 验证结果正确性
    bool verify_result(const std::vector<float*>& src_tensors, const float* dst);
    
    // 性能测试
    void benchmark(const std::vector<float*>& src_tensors, float* dst, int num_runs = 10);

private:
    // NEON辅助函数
    void neon_memcpy(const float* src, float* dst, size_t size);
    
    // SVE辅助函数
    void sve_memcpy(const float* src, float* dst, size_t size);
    
    // 标准memcpy版本
    void standard_memcpy(const float* src, float* dst, size_t size);
    
    // C++20版本的内存拷贝
    void cpp20_memcpy(std::span<const float> src, std::span<float> dst);
    
    // 处理单个位置的数据拼接（NEON版本）
    void concatenate_at_position(const std::vector<float*>& src_tensors, 
                                float* dst, 
                                size_t b, size_t h, size_t w);
    
    // 处理单个位置的数据拼接（SVE版本）
    void concatenate_at_position_sve(const std::vector<float*>& src_tensors, 
                                    float* dst, 
                                    size_t b, size_t h, size_t w);
};

// 内存分配器类
class TensorAllocator {
public:
    static std::unique_ptr<float[]> allocate_tensor(size_t total_elements);
    static void fill_tensor(std::span<float> tensor, float value);
    static void fill_tensor_random(std::span<float> tensor);
    
    template<typename T>
    static auto make_span(std::unique_ptr<T[]>& ptr, size_t size) {
        return std::span<T>(ptr.get(), size);
    }
};

// SVE工具函数
class SVEUtils {
public:
    // 获取SVE向量长度（以float为单位）
    static size_t get_sve_vector_length();
    
    // 检查SVE可用性
    static bool is_sve_supported();
    
    // SVE优化的fill函数
    static void sve_fill(float* data, size_t size, float value);
};

#endif