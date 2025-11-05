#include "tensor_concat.h"
#include <random>
#include <omp.h>
#include <numeric>

// SVE工具函数实现
size_t SVEUtils::get_sve_vector_length() {
#if HAS_SVE
    return svcntw();  // 返回以32位字为单位的SVE向量长度
#else
    return 4;  // 回退到NEON的128位（4个float）
#endif
}

bool SVEUtils::is_sve_supported() {
#if HAS_SVE
    return true;
#else
    return false;
#endif
}

void SVEUtils::sve_fill(float* data, size_t size, float value) {
#if HAS_SVE
    size_t sve_len = svcntw();
    size_t i = 0;
    
    // 创建SVE填充向量
    svbool_t pg = svwhilelt_b32(i, size);
    svfloat32_t fill_vec = svdup_f32(value);
    
    for (; i + sve_len <= size; i += sve_len) {
        pg = svwhilelt_b32(i, size);
        svst1_f32(pg, data + i, fill_vec);
    }
    
    // 处理剩余元素
    for (; i < size; ++i) {
        data[i] = value;
    }
#else
    std::fill(data, data + size, value);
#endif
}

// NEON内存拷贝
void ARMTensorConcat::neon_memcpy(const float* src, float* dst, size_t size) {
#if HAS_NEON
    size_t i = 0;
    
    // 每次处理4个float（128位NEON寄存器）
    for (; i + 3 < size; i += 4) {
        float32x4_t data = vld1q_f32(src + i);
        vst1q_f32(dst + i, data);
    }
    
    // 处理剩余元素
    for (; i < size; ++i) {
        dst[i] = src[i];
    }
#else
    standard_memcpy(src, dst, size);
#endif
}

// SVE内存拷贝
void ARMTensorConcat::sve_memcpy(const float* src, float* dst, size_t size) {
#if HAS_SVE
    size_t sve_len = svcntw();
    size_t i = 0;
    
    // SVE向量化拷贝
    for (; i + sve_len <= size; i += sve_len) {
        svbool_t pg = svwhilelt_b32(i, size);
        svfloat32_t data = svld1_f32(pg, src + i);
        svst1_f32(pg, dst + i, data);
    }
    
    // 处理剩余元素
    for (; i < size; ++i) {
        dst[i] = src[i];
    }
#else
    standard_memcpy(src, dst, size);
#endif
}

inline void ARMTensorConcat::standard_memcpy(const float* src, float* dst, size_t size) {
    std::memcpy(dst, src, size * sizeof(float));
}

void ARMTensorConcat::cpp20_memcpy(std::span<const float> src, std::span<float> dst) {
    if (src.size() != dst.size()) {
        throw std::invalid_argument("Source and destination spans must have same size");
    }
    std::ranges::copy(src, dst.begin());
}

// 基础memcpy版本
void ARMTensorConcat::concatenate_basic(const std::vector<float*>& src_tensors, float* dst) {
    const size_t dst_channels = channels_ * src_tensors.size();
    const size_t elements_per_position = channels_;
    
    for (size_t b = 0; b < batch_; ++b) {
        for (size_t h = 0; h < height_; ++h) {
            for (size_t w = 0; w < width_; ++w) {
                float* dst_ptr = dst + 
                               (b * height_ * width_ * dst_channels) +
                               (h * width_ * dst_channels) +
                               (w * dst_channels);
                
                for (size_t t = 0; t < src_tensors.size(); ++t) {
                    const float* src_ptr = src_tensors[t] + 
                                         (b * height_ * width_ * channels_) +
                                         (h * width_ * channels_) +
                                         (w * channels_);
                    
                    standard_memcpy(src_ptr, dst_ptr, elements_per_position);
                    dst_ptr += channels_;
                }
            }
        }
    }
}

// NEON SIMD优化版本
void ARMTensorConcat::concatenate_neon(const std::vector<float*>& src_tensors, float* dst) {
    const size_t dst_channels = channels_ * src_tensors.size();
    const size_t elements_per_position = channels_;
    
    for (size_t b = 0; b < batch_; ++b) {
        for (size_t h = 0; h < height_; ++h) {
            for (size_t w = 0; w < width_; ++w) {
                float* dst_ptr = dst + 
                               (b * height_ * width_ * dst_channels) +
                               (h * width_ * dst_channels) +
                               (w * dst_channels);
                
                for (size_t t = 0; t < src_tensors.size(); ++t) {
                    const float* src_ptr = src_tensors[t] + 
                                         (b * height_ * width_ * channels_) +
                                         (h * width_ * channels_) +
                                         (w * channels_);
                    
                    neon_memcpy(src_ptr, dst_ptr, elements_per_position);
                    dst_ptr += channels_;
                }
            }
        }
    }
}

// SVE SIMD优化版本
void ARMTensorConcat::concatenate_sve(const std::vector<float*>& src_tensors, float* dst) {
    const size_t dst_channels = channels_ * src_tensors.size();
    const size_t elements_per_position = channels_;
    
    for (size_t b = 0; b < batch_; ++b) {
        for (size_t h = 0; h < height_; ++h) {
            for (size_t w = 0; w < width_; ++w) {
                float* dst_ptr = dst + 
                               (b * height_ * width_ * dst_channels) +
                               (h * width_ * dst_channels) +
                               (w * dst_channels);
                
                for (size_t t = 0; t < src_tensors.size(); ++t) {
                    const float* src_ptr = src_tensors[t] + 
                                         (b * height_ * width_ * channels_) +
                                         (h * width_ * channels_) +
                                         (w * channels_);
                    
                    sve_memcpy(src_ptr, dst_ptr, elements_per_position);
                    dst_ptr += channels_;
                }
            }
        }
    }
}

// C++20版本
void ARMTensorConcat::concatenate_cpp20(std::span<const float*> src_tensors, std::span<float> dst) {
    const size_t dst_channels = channels_ * src_tensors.size();
    const size_t elements_per_position = channels_;
    const size_t dst_position_stride = dst_channels;
    
    auto batch_indices = std::views::iota(size_t(0), batch_);
    auto height_indices = std::views::iota(size_t(0), height_);
    auto width_indices = std::views::iota(size_t(0), width_);
    
    for (size_t b : batch_indices) {
        for (size_t h : height_indices) {
            for (size_t w : width_indices) {
                const size_t dst_offset = b * height_ * width_ * dst_channels +
                                        h * width_ * dst_channels +
                                        w * dst_channels;
                
                auto dst_position = dst.subspan(dst_offset, dst_position_stride);
                
                for (size_t t = 0; t < src_tensors.size(); ++t) {
                    const size_t src_offset = b * height_ * width_ * channels_ +
                                            h * width_ * channels_ +
                                            w * channels_;
                    
                    const float* src_ptr = src_tensors[t] + src_offset;
                    auto src_span = std::span<const float>(src_ptr, elements_per_position);
                    auto dst_span = dst_position.subspan(t * channels_, channels_);
                    
                    cpp20_memcpy(src_span, dst_span);
                }
            }
        }
    }
}

// NEON版本的单个位置处理
void ARMTensorConcat::concatenate_at_position(const std::vector<float*>& src_tensors, 
                                             float* dst, 
                                             size_t b, size_t h, size_t w) {
    const size_t dst_channels = channels_ * src_tensors.size();
    float* dst_ptr = dst + 
                   (b * height_ * width_ * dst_channels) +
                   (h * width_ * dst_channels) +
                   (w * dst_channels);
    
    for (size_t t = 0; t < src_tensors.size(); ++t) {
        const float* src_ptr = src_tensors[t] + 
                             (b * height_ * width_ * channels_) +
                             (h * width_ * channels_) +
                             (w * channels_);
        
        neon_memcpy(src_ptr, dst_ptr, channels_);
        // standard_memcpy(src_ptr, dst_ptr, channels_);
        dst_ptr += channels_;
    }
}

// SVE版本的单个位置处理
void ARMTensorConcat::concatenate_at_position_sve(const std::vector<float*>& src_tensors, 
                                                 float* dst, 
                                                 size_t b, size_t h, size_t w) {
    const size_t dst_channels = channels_ * src_tensors.size();
    float* dst_ptr = dst + 
                   (b * height_ * width_ * dst_channels) +
                   (h * width_ * dst_channels) +
                   (w * dst_channels);
    
    for (size_t t = 0; t < src_tensors.size(); ++t) {
        const float* src_ptr = src_tensors[t] + 
                             (b * height_ * width_ * channels_) +
                             (h * width_ * channels_) +
                             (w * channels_);
        
        sve_memcpy(src_ptr, dst_ptr, channels_);
        dst_ptr += channels_;
    }
}

// 多线程NEON版本
void ARMTensorConcat::concatenate_parallel(const std::vector<float*>& src_tensors, float* dst, int num_threads) {
    // omp_set_num_threads(num_threads);
    
    #pragma omp parallel for collapse(3) schedule(static)
    for (size_t b = 0; b < batch_; ++b) {
        for (size_t h = 0; h < height_; ++h) {
            for (size_t w = 0; w < width_; ++w) {
                concatenate_at_position(src_tensors, dst, b, h, w);
            }
        }
    }
}

// 多线程SVE版本
void ARMTensorConcat::concatenate_parallel_sve(const std::vector<float*>& src_tensors, float* dst, int num_threads) {
    // omp_set_num_threads(num_threads);
    
    #pragma omp parallel for collapse(3) schedule(static)
    for (size_t b = 0; b < batch_; ++b) {
        for (size_t h = 0; h < height_; ++h) {
            for (size_t w = 0; w < width_; ++w) {
                concatenate_at_position_sve(src_tensors, dst, b, h, w);
            }
        }
    }
}

// 验证结果正确性
bool ARMTensorConcat::verify_result(const std::vector<float*>& src_tensors, const float* dst) {
    const size_t dst_channels = channels_ * src_tensors.size();
    bool success = true;
    const size_t check_points = 10;
    auto indices = std::views::iota(size_t(0), check_points);
    
    for (size_t i : indices) {
        size_t b = i % batch_;
        size_t h = (i / batch_) % height_;
        size_t w = (i / (batch_ * height_)) % width_;
        size_t t = i % src_tensors.size();
        size_t c = i % channels_;
        
        const float* dst_ptr = dst + 
                             (b * height_ * width_ * dst_channels) +
                             (h * width_ * dst_channels) +
                             (w * dst_channels);
        
        const float* src_ptr = src_tensors[t] + 
                             (b * height_ * width_ * channels_) +
                             (h * width_ * channels_) +
                             (w * channels_);
        
        float expected = src_ptr[c];
        float actual = dst_ptr[t * channels_ + c];
        
        if (std::abs(expected - actual) > 1e-6f) {
            std::cout << "Mismatch at [" << b << "," << h << "," << w 
                      << "," << t * channels_ + c << "]: " 
                      << expected << " vs " << actual << std::endl;
            success = false;
        }
    }
    
    return success;
}

// 性能测试
void ARMTensorConcat::benchmark(const std::vector<float*>& src_tensors, float* dst, int num_runs) {
    std::cout << "=== Tensor Concatenation Benchmark (NEON vs SVE) ===" << std::endl;
    
    // 显示架构信息
    std::cout << "Architecture: ";
#if HAS_SVE
    size_t sve_len = SVEUtils::get_sve_vector_length();
    std::cout << "ARM64 with SVE (vector length: " << sve_len << " floats)" << std::endl;
#elif HAS_NEON
    std::cout << "ARM64 with NEON" << std::endl;
#else
    std::cout << "Generic" << std::endl;
#endif
    
    std::cout << "Input shape: [" << batch_ << ", " << height_ << ", " << width_ << ", " << channels_ << "] x " << src_tensors.size() << std::endl;
    std::cout << "Output shape: [" << batch_ << ", " << height_ << ", " << width_ << ", " << channels_ * src_tensors.size() << "]" << std::endl;
    
    size_t total_elements = batch_ * height_ * width_ * channels_ * src_tensors.size();
    std::cout << "Total elements: " << total_elements << " floats (" 
              << total_elements * sizeof(float) / (1024.0 * 1024.0) << " MB)" << std::endl;
    
    // 预热运行
    concatenate_basic(src_tensors, dst);
    
    // 测试基础版本
    auto start = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < num_runs; ++i) {
        concatenate_basic(src_tensors, dst);
    }
    auto end = std::chrono::high_resolution_clock::now();
    auto basic_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / num_runs;
    
    std::vector<std::pair<std::string, long>> results;
    results.emplace_back("Basic (memcpy)", basic_time);

    if (verify_result(src_tensors, dst)) {
        std::cout << "✓ All results are correct!" << std::endl;
    } else {
        std::cout << "✗ Result verification failed!" << std::endl;
    }
    
    // 测试NEON版本
    if (HAS_NEON) {
        start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < num_runs; ++i) {
            concatenate_neon(src_tensors, dst);
        }
        end = std::chrono::high_resolution_clock::now();
        auto neon_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / num_runs;
        results.emplace_back("NEON SIMD", neon_time);
    }

    if (verify_result(src_tensors, dst)) {
        std::cout << "✓ All results are correct!" << std::endl;
    } else {
        std::cout << "✗ Result verification failed!" << std::endl;
    }
    
    // 测试SVE版本
    if (HAS_SVE) {
        start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < num_runs; ++i) {
            concatenate_sve(src_tensors, dst);
        }
        end = std::chrono::high_resolution_clock::now();
        auto sve_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / num_runs;
        results.emplace_back("SVE SIMD", sve_time);
    }

    if (verify_result(src_tensors, dst)) {
        std::cout << "✓ All results are correct!" << std::endl;
    } else {
        std::cout << "✗ Result verification failed!" << std::endl;
    }
    
    // 测试C++20版本
    // auto src_span = std::span<const float*>(src_tensors.data(), src_tensors.size());
    // auto dst_span = std::span<float>(dst, total_elements);
    
    // start = std::chrono::high_resolution_clock::now();
    // for (int i = 0; i < num_runs; ++i) {
    //     concatenate_cpp20(src_span, dst_span);
    // }
    // end = std::chrono::high_resolution_clock::now();
    // auto cpp20_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / num_runs;
    // results.emplace_back("C++20 (ranges)", cpp20_time);
    

    // 测试多线程版本
    int available_threads = omp_get_max_threads();
    std::vector<int> thread_configs = {2, 4, 8, 16, 32, 48};
    
    for (int threads : thread_configs) {
        if (threads > available_threads) continue;
        omp_set_num_threads(threads);
        
        // NEON多线程
        start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < num_runs; ++i) {
            concatenate_parallel(src_tensors, dst, threads);
        }
        end = std::chrono::high_resolution_clock::now();
        auto parallel_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / num_runs;
        results.emplace_back("Parallel NEON (" + std::to_string(threads) + " threads)", parallel_time);
        
        // SVE多线程（如果支持）
        if (HAS_SVE) {
            start = std::chrono::high_resolution_clock::now();
            for (int i = 0; i < num_runs; ++i) {
                concatenate_parallel_sve(src_tensors, dst, threads);
            }
            end = std::chrono::high_resolution_clock::now();
            auto parallel_sve_time = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / num_runs;
            results.emplace_back("Parallel SVE (" + std::to_string(threads) + " threads)", parallel_sve_time);
        }
    }
    
    // 输出性能结果
    std::cout << "\nPerformance Results (average of " << num_runs << " runs):" << std::endl;
    std::cout << "============================================" << std::endl;
    
    for (const auto& [name, time] : results) {
        double speedup = static_cast<double>(basic_time) / time;
        std::cout << name << ": " << time << " μs (" << speedup << "x speedup)" << std::endl;
    }
    
    // 验证结果
    std::cout << "\nVerifying results..." << std::endl;
    if (verify_result(src_tensors, dst)) {
        std::cout << "✓ All results are correct!" << std::endl;
    } else {
        std::cout << "✗ Result verification failed!" << std::endl;
    }
    
    // 显示SVE信息
    if (HAS_SVE) {
        std::cout << "\nSVE Information:" << std::endl;
        std::cout << "Vector length: " << SVEUtils::get_sve_vector_length() << " floats" << std::endl;
        std::cout << "Vector size: " << SVEUtils::get_sve_vector_length() * sizeof(float) << " bytes" << std::endl;
    }
    
    std::cout << "============================================" << std::endl;
}

// 内存分配器实现
std::unique_ptr<float[]> TensorAllocator::allocate_tensor(size_t total_elements) {
    return std::make_unique<float[]>(total_elements);
}

void TensorAllocator::fill_tensor(std::span<float> tensor, float value) {
#if HAS_SVE
    SVEUtils::sve_fill(tensor.data(), tensor.size(), value);
#else
    std::ranges::fill(tensor, value);
#endif
}

void TensorAllocator::fill_tensor_random(std::span<float> tensor) {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    
    std::ranges::generate(tensor, [&]() { return dis(gen); });
}