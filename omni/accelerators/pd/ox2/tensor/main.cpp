#include "tensor_concat.h"
#include <vector>
#include <memory>

int main() {
    std::cout << "Tensor Concatenation Performance Test (NEON vs SVE)" << std::endl;
    std::cout << "============================================" << std::endl;
    
    // 显示SVE支持信息
    if (SVEUtils::is_sve_supported()) {
        std::cout << "✓ SVE is supported on this platform" << std::endl;
        std::cout << "SVE vector length: " << SVEUtils::get_sve_vector_length() << " floats" << std::endl;
    } else {
        std::cout << "✗ SVE is not supported, using NEON" << std::endl;
    }
    
    // 定义张量形状 [4, 61, 128, 176]
    const size_t B = 1, H = 61, W = 128, C = 88;
    const size_t num_tensors = 4;
    const size_t src_tensor_size = B * H * W * C;
    const size_t dst_tensor_size = B * H * W * (C * num_tensors);
    
    std::cout << "Initializing " << num_tensors << " source tensors..." << std::endl;
    
    // 创建源张量
    std::vector<std::unique_ptr<float[]>> src_tensors;
    std::vector<float*> src_ptrs;
    
    for (size_t i = 0; i < num_tensors; ++i) {
        auto tensor = TensorAllocator::allocate_tensor(src_tensor_size);
        auto tensor_span = TensorAllocator::make_span(tensor, src_tensor_size);
        TensorAllocator::fill_tensor(tensor_span, static_cast<float>(i + 1));
        src_tensors.push_back(std::move(tensor));
        src_ptrs.push_back(src_tensors.back().get());
    }
    
    // 分配目标内存
    auto dst_tensor = TensorAllocator::allocate_tensor(dst_tensor_size);
    std::cout << "Allocated destination tensor: " << dst_tensor_size << " elements" << std::endl;
    
    // 创建拼接器并运行性能测试
    ARMTensorConcat concat(B, H, W, C);
    concat.benchmark(src_ptrs, dst_tensor.get(), 1000);
    
    return 0;
}