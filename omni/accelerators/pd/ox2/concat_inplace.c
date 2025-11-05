// concat_inplace.c
// In-place concat: input shape [4, 61, 128, 176] (int8), output shape [61, 128, 704].
// Platform: AArch64 (ARM64) with NEON. Multithread via pthreads.
// Build: gcc -O3 -march=armv8-a+simd -pthread concat_inplace.c -o concat

#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <unistd.h>   // sysconf
#include <sched.h>

#include <arm_neon.h>

#ifndef LIKELY
#define LIKELY(x)   __builtin_expect(!!(x),1)
#endif
#ifndef UNLIKELY
#define UNLIKELY(x) __builtin_expect(!!(x),0)
#endif

// Problem constants
enum {
    C = 4,
    H = 61,
    W = 128,
    D = 176,            // per-channel depth
    D_OUT = C * D       // 704
};

// One row (for fixed h,w) has 4 segments of 176 bytes that need to be
// packed contiguously in-place into 704 bytes at the row's destination.
static inline void concat_row_inplace_neon(int8_t* base_row)
{
    // Original segments:
    // seg0 = base_row + 0 * (H*W*D) ??? No. We pass per-row base for C-major.
    // For a single row (fixed h,w), the memory spans C segments laid out with stride ROW_STRIDE.
    // In the calling code we set base_row such that:
    // seg0 = base_row + 0 * ROW_STRIDE
    // seg1 = base_row + 1 * ROW_STRIDE
    // seg2 = base_row + 2 * ROW_STRIDE
    // seg3 = base_row + 3 * ROW_STRIDE
    // where each segment length is D bytes (176).

    // But to make it generic inside this function, we assume the caller laid out
    // source addresses seg[i] and destination contiguous space starts at base_row_out.
    // For simplicity here, we will compute pointers based on passed base_row that points to seg0,
    // and we also pass row_stride between segments via compile-time D (176) and will compute
    // final contiguous write as in-place from the back.

    // However, for true in-place, the destination for the row is at the address of seg3 + (D - D)
    // only if the overall layout packs rows consecutively for output. To simplify, we will implement
    // a generic back-to-front copy from:
    // dst_end = base_row + (C * D)   // end of contiguous area
    // src for k-th segment from back: base_row + k * ROW_STRIDE, copied into
    // dst_end - remaining_len

    // The caller provides: base_row points to seg0, row_stride bytes between segments.
    // We'll overload this function to accept row_stride via a parameter instead of hard-coding.
}

// Efficient back-to-front copy of 176 bytes from src to dst (overlapping allowed) using NEON.
// Precondition: dst >= src and ranges may overlap; we copy descending addresses.
// Copy size here is known small (176), but we write a generic descending copy.
// We vectorize with 32B then 16B then 8/4/2/1.
static inline void memmove_desc_neon(int8_t* dst_end_exclusive, const int8_t* src_end_exclusive, size_t n)
{
    // dst_end_exclusive: points just past the last byte to write
    // src_end_exclusive: points just past the last byte to read
    // copy direction: backward
    // n bytes total
    size_t remaining = n;

    // Use 32-byte chunks with NEON (two q registers)
    while (remaining >= 32) {
        dst_end_exclusive -= 32;
        src_end_exclusive -= 32;
        uint8x16_t q0 = vld1q_u8((const uint8_t*)(src_end_exclusive));
        uint8x16_t q1 = vld1q_u8((const uint8_t*)(src_end_exclusive + 16));
        vst1q_u8((uint8_t*)(dst_end_exclusive), q0);
        vst1q_u8((uint8_t*)(dst_end_exclusive + 16), q1);
        remaining -= 32;
    }
    if (remaining >= 16) {
        dst_end_exclusive -= 16;
        src_end_exclusive -= 16;
        uint8x16_t q = vld1q_u8((const uint8_t*)(src_end_exclusive));
        vst1q_u8((uint8_t*)(dst_end_exclusive), q);
        remaining -= 16;
    }
    if (remaining >= 8) {
        dst_end_exclusive -= 8;
        src_end_exclusive -= 8;
        uint64_t v;
        memcpy(&v, src_end_exclusive, 8);
        memcpy(dst_end_exclusive, &v, 8);
        remaining -= 8;
    }
    if (remaining >= 4) {
        dst_end_exclusive -= 4;
        src_end_exclusive -= 4;
        uint32_t v;
        memcpy(&v, src_end_exclusive, 4);
        memcpy(dst_end_exclusive, &v, 4);
        remaining -= 4;
    }
    if (remaining >= 2) {
        dst_end_exclusive -= 2;
        src_end_exclusive -= 2;
        uint16_t v;
        memcpy(&v, src_end_exclusive, 2);
        memcpy(dst_end_exclusive, &v, 2);
        remaining -= 2;
    }
    if (remaining) {
        dst_end_exclusive -= 1;
        src_end_exclusive -= 1;
        *dst_end_exclusive = *src_end_exclusive;
    }
}

// Process one (h,w) row: gather 4 segments spaced by row_stride, pack into contiguous [0..704)
// at destination equal to the last segment's end minus D_OUT, performing backward copy to avoid overlap.
static inline void concat_one_row(int8_t* base_seg0, size_t row_stride)
{
    // Source segments:
    const int8_t* s0 = base_seg0 + 0 * row_stride;
    const int8_t* s1 = base_seg0 + 1 * row_stride;
    const int8_t* s2 = base_seg0 + 2 * row_stride;
    const int8_t* s3 = base_seg0 + 3 * row_stride;

    // Destination contiguous block for this row after concat must be placed so that it ends
    // at the end of s3 segment (so we don't overwrite data we still need).
    // Hence dst_base = (s3 + D) - D_OUT.
    int8_t* dst_base = (int8_t*)(s3 + D) - D_OUT;

    // Copy order: s3 -> at dst_base + 3*D (no move if already there), then s2, s1, s0, all backward safe.
    // Use backward memmove for each block to handle overlap robustly.
    // We implement using end-exclusive pointers to copy backward.
    // s3 to dst3
    {
        int8_t* dst3 = dst_base + 3 * D;
        if (dst3 != s3) {
            memmove_desc_neon(dst3 + D, s3 + D, D);
        }
    }
    // s2 to dst2
    {
        int8_t* dst2 = dst_base + 2 * D;
        if (dst2 != s2) {
            memmove_desc_neon(dst2 + D, s2 + D, D);
        }
    }
    // s1 to dst1
    {
        int8_t* dst1 = dst_base + 1 * D;
        if (dst1 != s1) {
            memmove_desc_neon(dst1 + D, s1 + D, D);
        }
    }
    // s0 to dst0
    {
        int8_t* dst0 = dst_base + 0 * D;
        if (dst0 != s0) {
            memmove_desc_neon(dst0 + D, s0 + D, D);
        }
    }
}

// Thread worker
typedef struct {
    int8_t* base;         // pointer to beginning of the whole buffer
    size_t row_stride;    // stride between channel segments for the same (h,w)
    size_t hw_stride;     // stride between consecutive (h,w) rows within a channel (== D)
    int hw_start;         // inclusive
    int hw_end;           // exclusive
} worker_arg_t;

static void* worker_func(void* argp)
{
    worker_arg_t* arg = (worker_arg_t*)argp;
    int8_t* base = arg->base;
    size_t row_stride = arg->row_stride;
    // Each (h,w) index maps to base_seg0 = base + 0*row_stride + hw_idx*D
    // Because within each channel, consecutive (h,w) rows are separated by D bytes (depth).
    for (int hw = arg->hw_start; hw < arg->hw_end; ++hw) {
        int8_t* base_seg0 = base + hw * D;  // seg0 for channel 0 at this (h,w)
        concat_one_row(base_seg0, row_stride);
    }
    return NULL;
}

// Public API: in-place concat.
// Buffer layout assumption: contiguous in memory as [C=4][H=61][W=128][D=176], last dim contiguous.
void concat_inplace_int8_arm64(int8_t* data, int num_threads)
{
    const int HW = H * W;                 // 7808 rows
    const size_t hw_stride = D;           // stride between consecutive (h,w) inside a channel
    const size_t channel_stride = (size_t)H * W * D;  // bytes per channel
    const size_t row_stride = channel_stride;         // distance between segk and seg(k+1)

    if (num_threads <= 0) {
        long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
        if (nprocs <= 0) nprocs = 1;
        num_threads = (int)nprocs;
    }
    if (num_threads > HW) num_threads = HW;

    // Partition HW rows among threads
    pthread_t* tids = (pthread_t*)alloca(sizeof(pthread_t) * (size_t)num_threads);
    worker_arg_t* args = (worker_arg_t*)alloca(sizeof(worker_arg_t) * (size_t)num_threads);

    int base_rows = HW / num_threads;
    int extra = HW % num_threads;
    int cur = 0;
    for (int t = 0; t < num_threads; ++t) {
        int take = base_rows + (t < extra ? 1 : 0);
        args[t].base = data;
        args[t].row_stride = row_stride;
        args[t].hw_stride = hw_stride;
        args[t].hw_start = cur;
        args[t].hw_end = cur + take;
        cur += take;
        pthread_create(&tids[t], NULL, worker_func, &args[t]);
    }
    for (int t = 0; t < num_threads; ++t) {
        pthread_join(tids[t], NULL);
    }
}

// Optional: simple test harness (can be removed in production)
#ifdef TEST_MAIN
#include <assert.h>

static void ref_concat(int8_t* data)
{
    // Make a copy to temp (for reference check only).
    size_t total = (size_t)C * H * W * D;
    int8_t* tmp = (int8_t*)malloc(total);
    memcpy(tmp, data, total);

    // Produce expected output into data (not in-place in ref).
    for (int h = 0; h < H; ++h) {
        for (int w = 0; w < W; ++w) {
            // destination row at channel-merged layout begins at:
            // We emulate what our in-place does: place contiguous block ending at end of c3 segment.
            size_t hw = (size_t)h * W + w;
            int8_t* s0 = tmp + 0 * (size_t)H * W * D + hw * D;
            int8_t* s1 = tmp + 1 * (size_t)H * W * D + hw * D;
            int8_t* s2 = tmp + 2 * (size_t)H * W * D + hw * D;
            int8_t* s3 = tmp + 3 * (size_t)H * W * D + hw * D;
            int8_t* dst_base = s3 + D - D_OUT;
            memcpy(dst_base + 0*D, s0, D);
            memcpy(dst_base + 1*D, s1, D);
            memcpy(dst_base + 2*D, s2, D);
            memcpy(dst_base + 3*D, s3, D);
        }
    }
    free(tmp);
}

#include <time.h>
static inline long long timespec_to_us(const struct timespec* ts) {
    return (long long)ts->tv_sec * 1000000LL + ts->tv_nsec / 1000;
}
int main()
{
    size_t total = (size_t)C * H * W * D;
    int8_t* buf = (int8_t*)aligned_alloc(64, (total + 63) & ~63ULL);
    for (size_t i = 0; i < total; ++i) buf[i] = (int8_t)(i & 0x7F);

    // Keep a golden copy
    int8_t* gold = (int8_t*)malloc(total);
    memcpy(gold, buf, total);
    struct timespec t0, t1;

    t0 = t1;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    ref_concat(gold);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    long long us0 = timespec_to_us(&t0);
    long long us1 = timespec_to_us(&t1);
    long long elapsed_us = us1 - us0;
    printf("ref_concat elapsed: %lld us\n", elapsed_us);

    for(int i = 0; i < 6; i++){
        clock_gettime(CLOCK_MONOTONIC, &t0);
        concat_inplace_int8_arm64(buf, 1 << i);
        clock_gettime(CLOCK_MONOTONIC, &t1);

        us0 = timespec_to_us(&t0);
        us1 = timespec_to_us(&t1);
        elapsed_us = us1 - us0;
        printf("Thread: %d, concat_inplace_int16_arm64 elapsed: %lld us\n", 1 << i, elapsed_us);
    }

    // Verify matches
    int ok = memcmp(buf, gold, total) == 0;
    printf("OK = %d\n", ok);
    free(buf);
    free(gold);
    return ok ? 0 : 1;
}
#endif