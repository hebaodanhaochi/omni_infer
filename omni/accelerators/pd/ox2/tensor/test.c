#include <arm_sve.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <string.h>

// 32位版本 - float32
void sve_copy_f32(float* dst, const float* src, size_t size) {
    size_t vl = svcntw();  // 获取float32的向量长度
    size_t i = 0;
    
    // 主循环：使用全真谓词避免条件计算
    for (; i + vl <= size; i += vl) {
        svbool_t pg = svptrue_b32();
        svfloat32_t data = svld1(pg, src + i);
        svst1(pg, dst + i, data);
    }
    
    // 处理尾部数据
    if (i < size) {
        svbool_t pg = svwhilelt_b32(i, size);
        svfloat32_t data = svld1(pg, src + i);
        svst1(pg, dst + i, data);
    }
}

// 64位版本 - float64
void sve_copy_f64(double* dst, const double* src, size_t size) {
    size_t vl = svcntd();  // 获取float64的向量长度
    size_t i = 0;
    
    for (; i + vl <= size; i += vl) {
        svbool_t pg = svptrue_b64();
        svfloat64_t data = svld1(pg, src + i);
        svst1(pg, dst + i, data);
    }
    
    if (i < size) {
        svbool_t pg = svwhilelt_b64(i, size);
        svfloat64_t data = svld1(pg, src + i);
        svst1(pg, dst + i, data);
    }
}

// 32位版本 - int32_t
void sve_copy_i32(int32_t* dst, const int32_t* src, size_t size) {
    size_t vl = svcntw();
    size_t i = 0;
    
    for (; i + vl <= size; i += vl) {
        svbool_t pg = svptrue_b32();
        svint32_t data = svld1(pg, src + i);
        svst1(pg, dst + i, data);
    }
    
    if (i < size) {
        svbool_t pg = svwhilelt_b32(i, size);
        svint32_t data = svld1(pg, src + i);
        svst1(pg, dst + i, data);
    }
}

// 64位版本 - int64_t
void sve_copy_i64(int64_t* dst, const int64_t* src, size_t size) {
    size_t vl = svcntd();
    size_t i = 0;
    
    for (; i + vl <= size; i += vl) {
        svbool_t pg = svptrue_b64();
        svint64_t data = svld1(pg, src + i);
        svst1(pg, dst + i, data);
    }
    
    if (i < size) {
        svbool_t pg = svwhilelt_b64(i, size);
        svint64_t data = svld1(pg, src + i);
        svst1(pg, dst + i, data);
    }
}

// 优化的32位版本：将64位数据视为32位处理
void sve_copy_int64_as_32(int64_t* dst, const int64_t* src, size_t size) {
    // 将64位数据视为32位数据对
    size_t size_32 = size * 2;
    uint32_t* dst_32 = (uint32_t*)dst;
    const uint32_t* src_32 = (const uint32_t*)src;
    
    size_t vl = svcntw();
    size_t i = 0;
    
    for (; i + vl <= size_32; i += vl) {
        svbool_t pg = svptrue_b32();
        svuint32_t data = svld1(pg, src_32 + i);
        svst1(pg, dst_32 + i, data);
    }
    
    if (i < size_32) {
        svbool_t pg = svwhilelt_b32(i, size_32);
        svuint32_t data = svld1(pg, src_32 + i);
        svst1(pg, dst_32 + i, data);
    }
}

// 标准memcpy作为基准
void standard_memcpy(void* dst, const void* src, size_t size) {
    memcpy(dst, src, size);
}

// NEON优化版本作为对比
// void neon_copy_f32(float* dst, const float* src, size_t size) {
//     size_t i = 0;
    
//     // 每次处理4个float32（128位NEON寄存器）
//     for (; i + 4 <= size; i += 4) {
//         svfloat32x4_t data = svld1q_f32(src + i);
//         svst1q_f32(dst + i, data);
//     }
    
//     // 处理剩余元素
//     for (; i < size; i++) {
//         dst[i] = src[i];
//     }
// }

// 验证函数
int verify_copy_32(const float* dst, const float* src, size_t size) {
    for (size_t i = 0; i < size; i++) {
        if (dst[i] != src[i]) {
            printf("验证失败 at [%zu]: %f != %f\n", i, dst[i], src[i]);
            return 0;
        }
    }
    return 1;
}

int verify_copy_64(const double* dst, const double* src, size_t size) {
    for (size_t i = 0; i < size; i++) {
        if (dst[i] != src[i]) {
            printf("验证失败 at [%zu]: %f != %f\n", i, dst[i], src[i]);
            return 0;
        }
    }
    return 1;
}

int verify_copy_int64(const int64_t* dst, const int64_t* src, size_t size) {
    for (size_t i = 0; i < size; i++) {
        if (dst[i] != src[i]) {
            printf("验证失败 at [%zu]: %ld != %ld\n", i, dst[i], src[i]);
            return 0;
        }
    }
    return 1;
}

// 性能测试函数
void benchmark_sve_copy() {
    printf("=== SVE内存复制性能测试 ===\n");
    printf("鲲鹏920 SVE向量长度: %ld位\n", svcntb() * 8);
    printf("float32向量长度: %ld元素\n", svcntw());
    printf("float64向量长度: %ld元素\n", svcntd());
    printf("int32向量长度: %ld元素\n", svcntw());
    printf("int64向量长度: %ld元素\n\n", svcntd());
    
    const size_t test_size = 1000000;  // 100万个元素
    const int warmup_runs = 5;
    const int test_runs = 10;
    
    // 分配测试内存（64字节对齐）
    float* src_f32 = aligned_alloc(64, test_size * sizeof(float));
    float* dst_f32 = aligned_alloc(64, test_size * sizeof(float));
    double* src_f64 = aligned_alloc(64, test_size * sizeof(double));
    double* dst_f64 = aligned_alloc(64, test_size * sizeof(double));
    int32_t* src_i32 = aligned_alloc(64, test_size * sizeof(int32_t));
    int32_t* dst_i32 = aligned_alloc(64, test_size * sizeof(int32_t));
    int64_t* src_i64 = aligned_alloc(64, test_size * sizeof(int64_t));
    int64_t* dst_i64 = aligned_alloc(64, test_size * sizeof(int64_t));
    
    if (!src_f32 || !dst_f32 || !src_f64 || !dst_f64 || 
        !src_i32 || !dst_i32 || !src_i64 || !dst_i64) {
        printf("内存分配失败！\n");
        return;
    }
    
    // 初始化测试数据
    for (size_t i = 0; i < test_size; i++) {
        src_f32[i] = i * 1.0f;
        src_f64[i] = i * 1.0;
        src_i32[i] = i;
        src_i64[i] = i;
    }
    
    printf("测试数据大小: %.2f MB\n", 
           (test_size * sizeof(float) * 4) / (1024.0 * 1024.0));
    printf("预热次数: %d, 测试次数: %d\n\n", warmup_runs, test_runs);
    
    // 测试float32性能
    printf("1. float32 性能测试:\n");
    double total_time = 0;
    
    // 预热
    for (int i = 0; i < warmup_runs; i++) {
        sve_copy_f32(dst_f32, src_f32, test_size);
    }
    
    // 正式测试
    for (int i = 0; i < test_runs; i++) {
        clock_t start = clock();
        sve_copy_f32(dst_f32, src_f32, test_size);
        clock_t end = clock();
        total_time += ((double)(end - start)) / CLOCKS_PER_SEC;
    }
    
    double avg_time_f32 = total_time / test_runs;
    printf("   SVE float32: %.6f 秒\n", avg_time_f32);
    printf("   验证: %s\n", verify_copy_32(dst_f32, src_f32, test_size) ? "通过" : "失败");
    
    // 测试float64性能
    printf("\n2. float64 性能测试:\n");
    total_time = 0;
    
    for (int i = 0; i < warmup_runs; i++) {
        sve_copy_f64(dst_f64, src_f64, test_size);
    }
    
    for (int i = 0; i < test_runs; i++) {
        clock_t start = clock();
        sve_copy_f64(dst_f64, src_f64, test_size);
        clock_t end = clock();
        total_time += ((double)(end - start)) / CLOCKS_PER_SEC;
    }
    
    double avg_time_f64 = total_time / test_runs;
    printf("   SVE float64: %.6f 秒 (相对于float32: %.2fx)\n", 
           avg_time_f64, avg_time_f64 / avg_time_f32);
    printf("   验证: %s\n", verify_copy_64(dst_f64, src_f64, test_size) ? "通过" : "失败");
    
    // 测试int32性能
    printf("\n3. int32_t 性能测试:\n");
    total_time = 0;
    
    for (int i = 0; i < warmup_runs; i++) {
        sve_copy_i32(dst_i32, src_i32, test_size);
    }
    
    for (int i = 0; i < test_runs; i++) {
        clock_t start = clock();
        sve_copy_i32(dst_i32, src_i32, test_size);
        clock_t end = clock();
        total_time += ((double)(end - start)) / CLOCKS_PER_SEC;
    }
    
    double avg_time_i32 = total_time / test_runs;
    printf("   SVE int32_t: %.6f 秒 (相对于float32: %.2fx)\n", 
           avg_time_i32, avg_time_i32 / avg_time_f32);
    printf("   验证: %s\n", verify_copy_int64((int64_t*)dst_i32, (int64_t*)src_i32, test_size) ? "通过" : "失败");
    
    // 测试int64性能
    printf("\n4. int64_t 性能测试:\n");
    total_time = 0;
    
    for (int i = 0; i < warmup_runs; i++) {
        sve_copy_i64(dst_i64, src_i64, test_size);
    }
    
    for (int i = 0; i < test_runs; i++) {
        clock_t start = clock();
        sve_copy_i64(dst_i64, src_i64, test_size);
        clock_t end = clock();
        total_time += ((double)(end - start)) / CLOCKS_PER_SEC;
    }
    
    double avg_time_i64 = total_time / test_runs;
    printf("   SVE int64_t: %.6f 秒 (相对于float32: %.2fx)\n", 
           avg_time_i64, avg_time_i64 / avg_time_f32);
    printf("   验证: %s\n", verify_copy_int64(dst_i64, src_i64, test_size) ? "通过" : "失败");
    
    // 测试优化的int64作为32位处理
    printf("\n5. int64_t作为32位处理 性能测试:\n");
    total_time = 0;
    
    for (int i = 0; i < warmup_runs; i++) {
        sve_copy_int64_as_32(dst_i64, src_i64, test_size);
    }
    
    for (int i = 0; i < test_runs; i++) {
        clock_t start = clock();
        sve_copy_int64_as_32(dst_i64, src_i64, test_size);
        clock_t end = clock();
        total_time += ((double)(end - start)) / CLOCKS_PER_SEC;
    }
    
    double avg_time_i64_as_32 = total_time / test_runs;
    printf("   SVE int64_as_32: %.6f 秒 (相对于原生int64: %.2fx)\n", 
           avg_time_i64_as_32, avg_time_i64 / avg_time_i64_as_32);
    printf("   验证: %s\n", verify_copy_int64(dst_i64, src_i64, test_size) ? "通过" : "失败");
    
    // 测试标准memcpy
    printf("\n6. 标准memcpy 性能测试:\n");
    total_time = 0;
    
    for (int i = 0; i < warmup_runs; i++) {
        standard_memcpy(dst_f32, src_f32, test_size * sizeof(float));
    }
    
    for (int i = 0; i < test_runs; i++) {
        clock_t start = clock();
        standard_memcpy(dst_f32, src_f32, test_size * sizeof(float));
        clock_t end = clock();
        total_time += ((double)(end - start)) / CLOCKS_PER_SEC;
    }
    
    double avg_time_memcpy = total_time / test_runs;
    printf("   标准memcpy: %.6f 秒 (相对于SVE float32: %.2fx)\n", 
           avg_time_memcpy, avg_time_memcpy / avg_time_f32);
    printf("   验证: %s\n", verify_copy_32(dst_f32, src_f32, test_size) ? "通过" : "失败");
    
    // 性能总结
    printf("\n=== 性能总结 ===\n");
    printf("最快的方法: ");
    double min_time = avg_time_f32;
    const char* fastest = "SVE float32";
    
    if (avg_time_f64 < min_time) { min_time = avg_time_f64; fastest = "SVE float64"; }
    if (avg_time_i32 < min_time) { min_time = avg_time_i32; fastest = "SVE int32"; }
    if (avg_time_i64 < min_time) { min_time = avg_time_i64; fastest = "SVE int64"; }
    if (avg_time_i64_as_32 < min_time) { min_time = avg_time_i64_as_32; fastest = "SVE int64_as_32"; }
    if (avg_time_memcpy < min_time) { min_time = avg_time_memcpy; fastest = "memcpy"; }
    
    printf("%s (%.6f 秒)\n", fastest, min_time);
    printf("推荐使用: SVE float32 或 int32_t 版本\n");
    
    // 释放内存
    free(src_f32); free(dst_f32);
    free(src_f64); free(dst_f64);
    free(src_i32); free(dst_i32);
    free(src_i64); free(dst_i64);
}

int main() {
    printf("鲲鹏920 SVE内存复制性能测试\n");
    printf("============================\n");
    
    // 检查SVE支持
    if (svcntb() == 0) {
        printf("错误: 当前CPU不支持SVE！\n");
        return -1;
    }
    
    benchmark_sve_copy();
    
    return 0;
}