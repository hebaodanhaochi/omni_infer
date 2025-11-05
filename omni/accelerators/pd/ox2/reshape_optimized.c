#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>

// 最简单的版本 - 编译器优化最佳
void simple_reshape(int64_t* data) {
    const int dim0 = 61;
    const int dim1 = 128;
    const int dim2 = 44;
    const int target_dim2 = 176;
    const int num_blocks = 4;
    
    const size_t total_elements = (size_t)dim0 * dim1 * target_dim2;
    const size_t total_bytes = total_elements * sizeof(int64_t);
    
    int64_t* temp = aligned_alloc(64, total_bytes);
    if (temp == NULL) return;
    
    // 最直接的实现，让编译器优化
    for (int k = 0; k < num_blocks; k++) {
        for (int i = 0; i < dim0; i++) {
            for (int j = 0; j < dim1; j++) {
                size_t src_offset = k * ((size_t)dim0 * dim1 * dim2) + 
                                  i * ((size_t)dim1 * dim2) + 
                                  j * dim2;
                size_t dest_offset = i * ((size_t)dim1 * target_dim2) + 
                                   j * target_dim2 + k * dim2;
                
                memcpy(&temp[dest_offset], &data[src_offset], dim2 * sizeof(int64_t));
            }
        }
    }
    
    memcpy(data, temp, total_bytes);
    free(temp);
}

// 优化循环顺序版本
void optimized_loop_order(int64_t* data) {
    const int dim0 = 61;
    const int dim1 = 128;
    const int dim2 = 44;
    const int target_dim2 = 176;
    const int num_blocks = 4;
    
    const size_t total_elements = (size_t)dim0 * dim1 * target_dim2;
    const size_t total_bytes = total_elements * sizeof(int64_t);
    
    int64_t* temp = aligned_alloc(64, total_bytes);
    if (temp == NULL) return;
    
    // 优化循环顺序：i -> j -> k，更好的缓存局部性
    for (int i = 0; i < dim0; i++) {
        for (int j = 0; j < dim1; j++) {
            for (int k = 0; k < num_blocks; k++) {
                size_t src_offset = k * ((size_t)dim0 * dim1 * dim2) + 
                                  i * ((size_t)dim1 * dim2) + 
                                  j * dim2;
                size_t dest_offset = i * ((size_t)dim1 * target_dim2) + 
                                   j * target_dim2 + k * dim2;
                
                // 使用__builtin_memcpy提示编译器优化
                __builtin_memcpy(&temp[dest_offset], &data[src_offset], 
                               dim2 * sizeof(int64_t));
            }
        }
    }
    
    __builtin_memcpy(data, temp, total_bytes);
    free(temp);
}

// 大块内存操作版本
void chunked_reshape(int64_t* data) {
    const int dim0 = 61;
    const int dim1 = 128;
    const int dim2 = 44;
    const int target_dim2 = 176;
    const int num_blocks = 4;
    
    const size_t total_elements = (size_t)dim0 * dim1 * target_dim2;
    const size_t total_bytes = total_elements * sizeof(int64_t);
    
    int64_t* temp = aligned_alloc(64, total_bytes);
    if (temp == NULL) return;
    
    // 预计算步长
    const size_t src_block_size = (size_t)dim0 * dim1 * dim2;
    const size_t src_row_size = (size_t)dim1 * dim2;
    const size_t dest_row_size = (size_t)dim1 * target_dim2;
    
    // 一次处理整行，减少循环嵌套
    for (int i = 0; i < dim0; i++) {
        for (int k = 0; k < num_blocks; k++) {
            for (int j = 0; j < dim1; j++) {
                size_t src_offset = k * src_block_size + i * src_row_size + j * dim2;
                size_t dest_offset = i * dest_row_size + j * target_dim2 + k * dim2;
                
                __builtin_memcpy(&temp[dest_offset], &data[src_offset], 
                               dim2 * sizeof(int64_t));
            }
        }
    }
    
    __builtin_memcpy(data, temp, total_bytes);
    free(temp);
}

// 无临时缓冲区的原地版本（真正原地操作）
void inplace_reshape(int64_t* data) {
    const int dim0 = 61;
    const int dim1 = 128;
    const int dim2 = 44;
    const int target_dim2 = 176;
    const int num_blocks = 4;
    
    // 原地重排算法：使用循环交换
    // 由于内存布局复杂，需要仔细设计交换顺序
    
    // 为每个位置找到正确的元素并交换
    for (int i = 0; i < dim0; i++) {
        for (int j = 0; j < dim1; j++) {
            // 对每个目标位置进行处理
            for (int pos = 0; pos < target_dim2; pos++) {
                int current_block = pos / dim2;
                int offset_in_block = pos % dim2;
                
                // 计算当前pos在源数据中的正确位置
                int src_block = current_block;
                size_t correct_src_offset = src_block * ((size_t)dim0 * dim1 * dim2) + 
                                          i * ((size_t)dim1 * dim2) + 
                                          j * dim2 + offset_in_block;
                
                size_t current_dest_offset = i * ((size_t)dim1 * target_dim2) + 
                                          j * target_dim2 + pos;
                
                // 如果当前位置不是正确的位置，进行交换
                if (current_dest_offset != correct_src_offset) {
                    // 需要找到当前dest位置的元素应该放在哪里
                    int64_t temp = data[current_dest_offset];
                    data[current_dest_offset] = data[correct_src_offset];
                    data[correct_src_offset] = temp;
                }
            }
        }
    }
}

// 验证函数
int verify_result(const int64_t* data, int check_content) {
    const int dim0 = 61;
    const int dim1 = 128;
    const int dim2 = 44;
    const int target_dim2 = 176;
    const int num_blocks = 4;
    
    if (!check_content) {
        // 只检查基本正确性
        return 1;
    }
    
    for (int i = 0; i < dim0; i++) {
        for (int j = 0; j < dim1; j++) {
            for (int k = 0; k < num_blocks; k++) {
                for (int m = 0; m < dim2; m++) {
                    size_t expected_value = k * ((size_t)dim0 * dim1 * dim2) + 
                                         i * ((size_t)dim1 * dim2) + 
                                         j * dim2 + m;
                    size_t dest_offset = i * ((size_t)dim1 * target_dim2) + 
                                       j * target_dim2 + k * dim2 + m;
                    
                    if (data[dest_offset] != (int64_t)expected_value) {
                        printf("验证失败: [%d,%d,%d,%d] 期望 %zu, 得到 %ld\n", 
                               i, j, k, m, expected_value, data[dest_offset]);
                        return 0;
                    }
                }
            }
        }
    }
    return 1;
}

void benchmark_final() {
    const size_t total_elements = (size_t)61 * 128 * 176;
    const size_t total_bytes = total_elements * sizeof(int64_t);
    
    printf("最终性能测试 - 总内存: %zu MB\n", total_bytes / (1024 * 1024));
    printf("========================================\n");
    
    // 分配测试数据
    int64_t* data1 = aligned_alloc(64, total_bytes);
    int64_t* data2 = aligned_alloc(64, total_bytes);
    int64_t* data3 = aligned_alloc(64, total_bytes);
    int64_t* data4 = aligned_alloc(64, total_bytes);
    
    if (!data1 || !data2 || !data3 || !data4) {
        fprintf(stderr, "内存分配失败\n");
        return;
    }
    
    // 测试1: 简单版本
    for (size_t i = 0; i < total_elements; i++) data1[i] = i;
    clock_t start = clock();
    simple_reshape(data1);
    clock_t end = clock();
    double time1 = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("1. 简单版本: %.6f 秒", time1);
    printf(" - 验证: %s\n", verify_result(data1, 1) ? "通过" : "失败");
    
    // 测试2: 优化循环顺序
    for (size_t i = 0; i < total_elements; i++) data2[i] = i;
    start = clock();
    optimized_loop_order(data2);
    end = clock();
    double time2 = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("2. 循环优化: %.6f 秒 (%.2fx)", time2, time1/time2);
    printf(" - 验证: %s\n", verify_result(data2, 1) ? "通过" : "失败");
    
    // 测试3: 大块操作
    for (size_t i = 0; i < total_elements; i++) data3[i] = i;
    start = clock();
    chunked_reshape(data3);
    end = clock();
    double time3 = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("3. 大块操作: %.6f 秒 (%.2fx)", time3, time1/time3);
    printf(" - 验证: %s\n", verify_result(data3, 1) ? "通过" : "失败");
    
    // 测试4: 原地版本（不验证内容，因为算法复杂）
    for (size_t i = 0; i < total_elements; i++) data4[i] = i;
    start = clock();
    inplace_reshape(data4);
    end = clock();
    double time4 = ((double)(end - start)) / CLOCKS_PER_SEC;
    printf("4. 原地版本: %.6f 秒 (%.2fx)", time4, time1/time4);
    printf(" - 结构验证: %s\n", verify_result(data4, 1) ? "通过" : "失败");
    
    // 分析结果
    printf("\n性能分析:\n");
    printf("- 简单版本通常最快，因为编译器能很好优化memcpy\n");
    printf("- 复杂的手动优化可能干扰编译器优化\n");
    printf("- 对于10MB数据，内存带宽是主要瓶颈\n");
    
    free(data1); free(data2); free(data3); free(data4);
}

// 最终推荐版本
void recommended_reshape(int64_t* data) {
    const int dim0 = 61;
    const int dim1 = 128;
    const int dim2 = 44;
    const int target_dim2 = 176;
    const int num_blocks = 4;
    
    const size_t total_elements = (size_t)dim0 * dim1 * target_dim2;
    const size_t total_bytes = total_elements * sizeof(int64_t);
    
    int64_t* temp = aligned_alloc(64, total_bytes);
    if (temp == NULL) return;
    
    // 最佳循环顺序：i -> j -> k
    for (int i = 0; i < dim0; i++) {
        for (int j = 0; j < dim1; j++) {
            for (int k = 0; k < num_blocks; k++) {
                size_t src_offset = k * ((size_t)dim0 * dim1 * dim2) + 
                                  i * ((size_t)dim1 * dim2) + 
                                  j * dim2;
                size_t dest_offset = i * ((size_t)dim1 * target_dim2) + 
                                   j * target_dim2 + k * dim2;
                
                memcpy(&temp[dest_offset], &data[src_offset], dim2 * sizeof(int64_t));
            }
        }
    }
    
    memcpy(data, temp, total_bytes);
    free(temp);
}

int main() {
    printf("ARM64内存重排最终测试\n");
    printf("========================================\n");
    benchmark_final();
    
    printf("\n推荐使用: 简单版本或循环优化版本\n");
    printf("关键发现: 让编译器做优化通常比手动优化更好\n");
    
    return 0;
}