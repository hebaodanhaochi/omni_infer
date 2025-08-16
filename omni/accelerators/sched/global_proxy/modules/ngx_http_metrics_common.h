// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#ifndef _NGX_HTTP_METRICS_COMMON_H_INCLUDED_
#define _NGX_HTTP_METRICS_COMMON_H_INCLUDED_

#include <ngx_config.h>
#include <ngx_core.h>

// TTFT histogram bucket count
typedef enum {
    NGX_HTTP_TTFT_BUCKET_1S = 0,
    NGX_HTTP_TTFT_BUCKET_2S,
    NGX_HTTP_TTFT_BUCKET_4S,
    NGX_HTTP_TTFT_BUCKET_6S,
    NGX_HTTP_TTFT_BUCKET_8S,
    NGX_HTTP_TTFT_BUCKET_10S,
    NGX_HTTP_TTFT_BUCKET_20S,
    NGX_HTTP_TTFT_BUCKET_40S,
    NGX_HTTP_TTFT_BUCKET_60S,
    NGX_HTTP_TTFT_BUCKET_INF,
    NGX_HTTP_TTFT_BUCKETS_COUNT
} ngx_http_ttft_bucket_e;

// TPOT histogram bucket count
typedef enum {
    NGX_HTTP_TPOT_BUCKET_1MS = 0,
    NGX_HTTP_TPOT_BUCKET_2MS,
    NGX_HTTP_TPOT_BUCKET_4MS,
    NGX_HTTP_TPOT_BUCKET_6MS,
    NGX_HTTP_TPOT_BUCKET_8MS,
    NGX_HTTP_TPOT_BUCKET_10MS,
    NGX_HTTP_TPOT_BUCKET_20MS,
    NGX_HTTP_TPOT_BUCKET_40MS,
    NGX_HTTP_TPOT_BUCKET_60MS,
    NGX_HTTP_TPOT_BUCKET_INF,
    NGX_HTTP_TPOT_BUCKETS_COUNT
} ngx_http_tpot_bucket_e;

typedef struct {
    ngx_atomic_t success_count;
    ngx_atomic_t failure_count;
    
    // TTFT histogram buckets: 1,2,4,6,8,10,20,40,60,+Inf (seconds)
    ngx_atomic_t ttft_buckets[NGX_HTTP_TTFT_BUCKETS_COUNT];
    ngx_atomic_t ttft_sum;      // Sum of all TTFT values (in milliseconds)
    ngx_atomic_t ttft_count;    // Total count of TTFT measurements
    
    // TPOT histogram buckets: 1,2,4,6,8,10,20,40,60,+Inf (milliseconds)
    ngx_atomic_t tpot_buckets[NGX_HTTP_TPOT_BUCKETS_COUNT];
    ngx_atomic_t tpot_sum;      // Sum of all TPOT values (in milliseconds)
    ngx_atomic_t tpot_count;    // Total count of TPOT measurements
} ngx_http_metrics_data_t;

#define NGX_HTTP_METRICS_SHM_NAME "gp_metrics_shm_zone"

// TTFT histogram bucket thresholds in milliseconds (for internal use, exported as seconds: 1,2,4,6,8,10,20,40,60 seconds)
static const ngx_uint_t ngx_http_metrics_ttft_buckets[NGX_HTTP_TTFT_BUCKETS_COUNT] = {1000, 2000, 4000, 6000, 8000, 10000, 20000, 40000, 60000};

// TPOT histogram bucket thresholds in milliseconds
static const ngx_uint_t ngx_http_metrics_tpot_buckets[NGX_HTTP_TPOT_BUCKETS_COUNT] = {1, 2, 4, 6, 8, 10, 20, 40, 60};

// Helper function to record TTFT histogram value (will be exported in seconds)
static ngx_inline void
ngx_http_metrics_record_ttft_histogram(ngx_atomic_t *buckets, ngx_atomic_t *sum, ngx_atomic_t *count, ngx_uint_t value_ms)
{
    ngx_uint_t i;
    
    // Record in appropriate bucket
    for (i = 0; i < NGX_HTTP_TTFT_BUCKETS_COUNT - 1; i++) {
        if (value_ms <= ngx_http_metrics_ttft_buckets[i]) {
            ngx_atomic_fetch_add(&buckets[i], 1);
            break;
        }
    }
    
    // If not in any bucket, it goes to the +Inf bucket (last one)
    if (i == NGX_HTTP_TTFT_BUCKETS_COUNT - 1) {
        ngx_atomic_fetch_add(&buckets[i], 1);
    }
    
    // Update sum (keep in milliseconds) and count
    ngx_atomic_fetch_add(sum, value_ms);
    ngx_atomic_fetch_add(count, 1);
}

// Helper function to record TPOT histogram value (already in milliseconds)
static ngx_inline void
ngx_http_metrics_record_tpot_histogram(ngx_atomic_t *buckets, ngx_atomic_t *sum, ngx_atomic_t *count, ngx_uint_t value_ms)
{
    ngx_uint_t i;
    
    // Record in appropriate bucket
    for (i = 0; i < NGX_HTTP_TPOT_BUCKETS_COUNT - 1; i++) {
        if (value_ms <= ngx_http_metrics_tpot_buckets[i]) {
            ngx_atomic_fetch_add(&buckets[i], 1);
            break;
        }
    }
    
    // If not in any bucket, it goes to the +Inf bucket (last one)
    if (i == NGX_HTTP_TPOT_BUCKETS_COUNT - 1) {
        ngx_atomic_fetch_add(&buckets[i], 1);
    }
    
    // Update sum (keep in milliseconds) and count
    ngx_atomic_fetch_add(sum, value_ms);
    ngx_atomic_fetch_add(count, 1);
}

#endif /* _NGX_HTTP_METRICS_COMMON_H_INCLUDED_ */
