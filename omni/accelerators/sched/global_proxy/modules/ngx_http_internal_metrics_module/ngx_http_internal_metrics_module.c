// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include <ngx_config.h>
#include <ngx_core.h>
#include <ngx_http.h>

#include "../ngx_http_metrics_common.h"

#define NGX_HTTP_INTERNAL_METRICS_URI "/internal/metrics"

static const char *ngx_http_internal_metrics_format = 
    "# HELP gp:requests_success_total Total number of successful global proxy requests\n"
    "# TYPE gp:requests_success_total counter\n"
    "gp:requests_success_total %uA\n"
    "# HELP gp:requests_failure_total Total number of failed global proxy requests\n"
    "# TYPE gp:requests_failure_total counter\n"
    "gp:requests_failure_total %uA\n"
    "# HELP gp:ttft_seconds Time to first token histogram\n"
    "# TYPE gp:ttft_seconds histogram\n"
    "%s"
    "gp:ttft_seconds_sum %.6f\n"
    "gp:ttft_seconds_count %uA\n"
    "# HELP gp:tpot_milliseconds Time per output token histogram\n"
    "# TYPE gp:tpot_milliseconds histogram\n"
    "%s"
    "gp:tpot_milliseconds_sum %uA\n"
    "gp:tpot_milliseconds_count %uA\n";

typedef struct {
    ngx_slab_pool_t *shpool;
    ngx_http_metrics_data_t *metrics;
} ngx_http_internal_metrics_loc_conf_t;

static ngx_int_t ngx_http_internal_metrics_handler(ngx_http_request_t *r);
static void *ngx_http_internal_metrics_create_loc_conf(ngx_conf_t *cf);
static char *ngx_http_internal_metrics_merge_loc_conf(ngx_conf_t *cf, void *parent, void *child);
static ngx_int_t ngx_http_internal_metrics_init(ngx_conf_t *cf);
static ngx_str_t ngx_http_internal_metrics_generate_ttft_histogram_buckets(ngx_http_request_t *r, 
                                                                           const char *metric_name,
                                                                           ngx_atomic_t *buckets);
static ngx_str_t ngx_http_internal_metrics_generate_tpot_histogram_buckets(ngx_http_request_t *r, 
                                                                           const char *metric_name,
                                                                           ngx_atomic_t *buckets);

static ngx_command_t ngx_http_internal_metrics_commands[] = {
    ngx_null_command
};

static ngx_http_module_t ngx_http_internal_metrics_module_ctx = {
    NULL,                                        /* preconfiguration */
    ngx_http_internal_metrics_init,              /* postconfiguration */

    NULL,                                        /* create main configuration */
    NULL,                                        /* init main configuration */

    NULL,                                        /* create server configuration */
    NULL,                                        /* merge server configuration */

    ngx_http_internal_metrics_create_loc_conf,   /* create location configuration */
    ngx_http_internal_metrics_merge_loc_conf     /* merge location configuration */
};

ngx_module_t ngx_http_internal_metrics_module = {
    NGX_MODULE_V1,
    &ngx_http_internal_metrics_module_ctx,       /* module context */
    ngx_http_internal_metrics_commands,          /* module directives */
    NGX_HTTP_MODULE,                             /* module type */
    NULL,                                        /* init master */
    NULL,                                        /* init module */
    NULL,                                        /* init process */
    NULL,                                        /* init thread */
    NULL,                                        /* exit thread */
    NULL,                                        /* exit process */
    NULL,                                        /* exit master */
    NGX_MODULE_V1_PADDING
};

static ngx_int_t ngx_http_internal_metrics_handler(ngx_http_request_t *r)
{
    ngx_buf_t    *b;
    ngx_chain_t   out;
    ngx_str_t     metrics_response;
    ngx_str_t     ttft_buckets_str, tpot_buckets_str;
    ngx_shm_zone_t *shm_zone;
    ngx_http_metrics_data_t *metrics = NULL;
    ngx_atomic_t success_count = 0, failure_count = 0;
    ngx_atomic_t ttft_sum = 0, ttft_count = 0, tpot_sum = 0, tpot_count = 0;
    ngx_uint_t i;
    
    ngx_log_debug2(NGX_LOG_DEBUG_HTTP, r->connection->log, 0, 
                   "internal metrics: checking URI '%V' (len=%uz)", &r->uri, r->uri.len);
    
    // Only handle requests to /internal/metrics
    if (r->uri.len != sizeof(NGX_HTTP_INTERNAL_METRICS_URI) - 1 ||
        ngx_strncmp(r->uri.data, NGX_HTTP_INTERNAL_METRICS_URI, sizeof(NGX_HTTP_INTERNAL_METRICS_URI) - 1) != 0) {
        ngx_log_debug1(NGX_LOG_DEBUG_HTTP, r->connection->log, 0, 
                       "internal metrics: declining URI '%V'", &r->uri);
        return NGX_DECLINED;
    }
    
    if (!(r->method & (NGX_HTTP_GET|NGX_HTTP_HEAD))) {
        ngx_log_error(NGX_LOG_ERR, r->connection->log, 0, 
                      "internal metrics: method not allowed for URI '%V', method: %ui", &r->uri, r->method);
        return NGX_HTTP_NOT_ALLOWED;
    }

    ngx_log_debug0(NGX_LOG_DEBUG_HTTP, r->connection->log, 0, "internal metrics handler");

    // Find the shared memory zone for global proxy metrics
    ngx_list_part_t *part = &ngx_cycle->shared_memory.part;
    shm_zone = part->elts;
    
    ngx_log_debug0(NGX_LOG_DEBUG_HTTP, r->connection->log, 0, 
                   "internal metrics: searching for shared memory zone");
    
    for (i = 0; /* void */; i++) {
        if (i >= part->nelts) {
            if (part->next == NULL) {
                break;
            }
            part = part->next;
            shm_zone = part->elts;
            i = 0;
        }
        
        ngx_log_debug2(NGX_LOG_DEBUG_HTTP, r->connection->log, 0,
                       "internal metrics: checking shm zone '%V' (len=%uz)", 
                       &shm_zone[i].shm.name, shm_zone[i].shm.name.len);
        
        if (shm_zone[i].shm.name.len == sizeof(NGX_HTTP_METRICS_SHM_NAME) - 1 &&
            ngx_strncmp(shm_zone[i].shm.name.data, NGX_HTTP_METRICS_SHM_NAME, 
                       sizeof(NGX_HTTP_METRICS_SHM_NAME) - 1) == 0) {

            ngx_log_debug0(NGX_LOG_DEBUG_HTTP, r->connection->log, 0, 
                           "internal metrics: found matching shared memory zone");

            // Found the global proxy metrics zone, get metrics from shared memory
            if (shm_zone[i].data) {
                ngx_slab_pool_t *shpool = (ngx_slab_pool_t *) shm_zone[i].shm.addr;
                if (shpool && shpool->data) {
                    metrics = (ngx_http_metrics_data_t *) shpool->data;
                    success_count = metrics->success_count;
                    failure_count = metrics->failure_count;
                    ttft_sum = metrics->ttft_sum;
                    ttft_count = metrics->ttft_count;
                    tpot_sum = metrics->tpot_sum;
                    tpot_count = metrics->tpot_count;
                    
                    ngx_log_debug0(NGX_LOG_DEBUG_HTTP, r->connection->log, 0, 
                                   "internal metrics: successfully loaded metrics from shared memory");
                } else {
                    ngx_log_debug0(NGX_LOG_DEBUG_HTTP, r->connection->log, 0, 
                                   "internal metrics: shared memory pool or data is null");
                }
            } else {
                ngx_log_debug0(NGX_LOG_DEBUG_HTTP, r->connection->log, 0, 
                               "internal metrics: shared memory zone data is null");
            }
            break;
        }
    }
    
    if (metrics == NULL) {
        ngx_log_debug0(NGX_LOG_DEBUG_HTTP, r->connection->log, 0, 
                       "internal metrics: no metrics data found, using default values");
    }

    // Generate histogram bucket strings
    ttft_buckets_str = ngx_http_internal_metrics_generate_ttft_histogram_buckets(r, "gp:ttft_seconds", 
                                                                                 metrics ? metrics->ttft_buckets : NULL);
    if (ttft_buckets_str.data == NULL) {
        ttft_buckets_str.data = (u_char *)"";
        ttft_buckets_str.len = 0;
    }
    
    tpot_buckets_str = ngx_http_internal_metrics_generate_tpot_histogram_buckets(r, "gp:tpot_milliseconds",
                                                                                 metrics ? metrics->tpot_buckets : NULL);
    if (tpot_buckets_str.data == NULL) {
        tpot_buckets_str.data = (u_char *)"";
        tpot_buckets_str.len = 0;
    }

    // Generate Prometheus-style metrics response
    ngx_log_debug6(NGX_LOG_DEBUG_HTTP, r->connection->log, 0,
                   "internal metrics: format args - success:%uA, failure:%uA, ttft_sum:%uA, ttft_count:%uA, tpot_sum:%uA, tpot_count:%uA",
                   success_count, failure_count, ttft_sum, ttft_count, tpot_sum, tpot_count);
    
    ngx_log_debug2(NGX_LOG_DEBUG_HTTP, r->connection->log, 0,
                   "internal metrics: histogram strings - ttft_len:%uz, tpot_len:%uz",
                   ttft_buckets_str.len, tpot_buckets_str.len);
    
    // Calculate response length manually for better reliability
    size_t static_content_len = ngx_strlen(ngx_http_internal_metrics_format) - 8; // subtract format specifiers %s %uA
    size_t numbers_len = 6 * 20; // 6 numbers, max 20 chars each (very conservative)
    size_t histograms_len = ttft_buckets_str.len + tpot_buckets_str.len;
    
    metrics_response.len = static_content_len + numbers_len + histograms_len + 100; // extra buffer for safety

    ngx_log_debug4(NGX_LOG_DEBUG_HTTP, r->connection->log, 0,
                   "internal metrics: length calculation - static:%uz, numbers:%uz, histograms:%uz, total:%uz",
                   static_content_len, numbers_len, histograms_len, metrics_response.len);

    if (metrics_response.len == 0) {
        ngx_log_error(NGX_LOG_ERR, r->connection->log, 0, 
                      "internal metrics: generated response length is zero");
        return NGX_HTTP_INTERNAL_SERVER_ERROR;
    }

    metrics_response.data = ngx_pnalloc(r->pool, metrics_response.len);
    if (metrics_response.data == NULL) {
        ngx_log_error(NGX_LOG_ERR, r->connection->log, 0, 
                      "internal metrics: failed to allocate %uz bytes for response data", metrics_response.len);
        return NGX_HTTP_INTERNAL_SERVER_ERROR;
    }

    // Generate the actual response content
    u_char *end = ngx_snprintf(metrics_response.data, metrics_response.len,
        ngx_http_internal_metrics_format,
        success_count, failure_count,
        ttft_buckets_str.data,
        ttft_sum/1000.0, ttft_count,
        tpot_buckets_str.data,
        tpot_sum, tpot_count);
    
    // Update the actual length used
    metrics_response.len = end - metrics_response.data;
    
    ngx_log_debug1(NGX_LOG_DEBUG_HTTP, r->connection->log, 0,
                   "internal metrics: actual response length: %uz", metrics_response.len);

    r->headers_out.status = NGX_HTTP_OK;
    r->headers_out.content_length_n = metrics_response.len;
    
    // Set content type to text/plain for Prometheus compatibility
    ngx_str_set(&r->headers_out.content_type, "text/plain; charset=utf-8");
    r->headers_out.content_type_lowcase = NULL;

    if (r->method == NGX_HTTP_HEAD) {
        return ngx_http_send_header(r);
    }

    b = ngx_pcalloc(r->pool, sizeof(ngx_buf_t));
    if (b == NULL) {
        ngx_log_error(NGX_LOG_ERR, r->connection->log, 0, 
                      "internal metrics: failed to allocate buffer");
        return NGX_HTTP_INTERNAL_SERVER_ERROR;
    }

    b->pos = metrics_response.data;
    b->last = metrics_response.data + metrics_response.len;
    b->memory = 1;
    b->last_buf = 1;

    out.buf = b;
    out.next = NULL;

    ngx_int_t rc = ngx_http_send_header(r);
    if (rc == NGX_ERROR || rc > NGX_OK || r->header_only) {
        ngx_log_error(NGX_LOG_ERR, r->connection->log, 0, 
                      "internal metrics: failed to send header, rc: %i", rc);
        return rc;
    }

    return ngx_http_output_filter(r, &out);
}

static void *ngx_http_internal_metrics_create_loc_conf(ngx_conf_t *cf)
{
    ngx_http_internal_metrics_loc_conf_t *conf;

    conf = ngx_pcalloc(cf->pool, sizeof(ngx_http_internal_metrics_loc_conf_t));
    if (conf == NULL) {
        return NULL;
    }

    conf->shpool = NULL;
    conf->metrics = NULL;

    return conf;
}

static char *ngx_http_internal_metrics_merge_loc_conf(ngx_conf_t *cf, void *parent, void *child)
{
    ngx_http_internal_metrics_loc_conf_t *prev = parent;
    ngx_http_internal_metrics_loc_conf_t *conf = child;

    if (conf->shpool == NULL) {
        conf->shpool = prev->shpool;
    }
    
    if (conf->metrics == NULL) {
        conf->metrics = prev->metrics;
    }

    return NGX_CONF_OK;
}

static ngx_int_t ngx_http_internal_metrics_init(ngx_conf_t *cf)
{
    ngx_http_handler_pt        *h;
    ngx_http_core_main_conf_t  *cmcf;

    cmcf = ngx_http_conf_get_module_main_conf(cf, ngx_http_core_module);

    h = ngx_array_push(&cmcf->phases[NGX_HTTP_CONTENT_PHASE].handlers);
    if (h == NULL) {
        return NGX_ERROR;
    }

    *h = ngx_http_internal_metrics_handler;

    return NGX_OK;
}

static ngx_str_t ngx_http_internal_metrics_generate_ttft_histogram_buckets(ngx_http_request_t *r, 
                                                                           const char *metric_name,
                                                                           ngx_atomic_t *buckets)
{
    ngx_str_t result;
    u_char *p;
    size_t len = 0;
    ngx_uint_t i;
    ngx_atomic_t bucket_value;
    
    // Calculate required length for TTFT buckets (in seconds) manually
    size_t metric_name_len = ngx_strlen(metric_name);
    for (i = 0; i < NGX_HTTP_TTFT_BUCKETS_COUNT; i++) {
        if (i < NGX_HTTP_TTFT_BUCKETS_COUNT - 1) {
            // Format: metric_name_bucket{le="N"} value\n
            len += metric_name_len + 20 + 20 + 10; // name + "_bucket{le=\"\"} " + value + "\n" + buffer
        } else {
            // Format: metric_name_bucket{le="+Inf"} value\n  
            len += metric_name_len + 25 + 20 + 10; // name + "_bucket{le=\"+Inf\"} " + value + "\n" + buffer
        }
    }
    
    ngx_log_debug2(NGX_LOG_DEBUG_HTTP, r->connection->log, 0,
                   "internal metrics: TTFT histogram calculated length: %uz for %ui buckets", len, NGX_HTTP_TTFT_BUCKETS_COUNT);
    
    result.data = ngx_pnalloc(r->pool, len);
    if (result.data == NULL) {
        ngx_log_error(NGX_LOG_ERR, r->connection->log, 0, 
                      "internal metrics: failed to allocate %uz bytes for TTFT histogram buckets", len);
        result.len = 0;
        return result;
    }
    
    p = result.data;
    for (i = 0; i < NGX_HTTP_TTFT_BUCKETS_COUNT; i++) {
        bucket_value = buckets ? buckets[i] : 0;
        if (i < NGX_HTTP_TTFT_BUCKETS_COUNT - 1) {
            p = ngx_snprintf(p, len - (p - result.data), 
                           "%s_bucket{le=\"%ui\"} %uA\n", 
                           metric_name, ngx_http_metrics_ttft_buckets[i] / 1000, bucket_value);
        } else {
            p = ngx_snprintf(p, len - (p - result.data), 
                           "%s_bucket{le=\"+Inf\"} %uA\n", 
                           metric_name, bucket_value);
        }
    }
    
    // Update with actual length used
    result.len = p - result.data;
    
    ngx_log_debug2(NGX_LOG_DEBUG_HTTP, r->connection->log, 0,
                   "internal metrics: TTFT histogram actual length: %uz (allocated: %uz)", result.len, len);
    
    return result;
}

static ngx_str_t ngx_http_internal_metrics_generate_tpot_histogram_buckets(ngx_http_request_t *r, 
                                                                           const char *metric_name,
                                                                           ngx_atomic_t *buckets)
{
    ngx_str_t result;
    u_char *p;
    size_t len = 0;
    ngx_uint_t i;
    ngx_atomic_t bucket_value;
    
    // Calculate required length for TPOT buckets (in milliseconds) manually
    size_t metric_name_len = ngx_strlen(metric_name);
    for (i = 0; i < NGX_HTTP_TPOT_BUCKETS_COUNT; i++) {
        if (i < NGX_HTTP_TPOT_BUCKETS_COUNT - 1) {
            // Format: metric_name_bucket{le="N"} value\n
            len += metric_name_len + 20 + 20 + 10; // name + "_bucket{le=\"\"} " + value + "\n" + buffer
        } else {
            // Format: metric_name_bucket{le="+Inf"} value\n  
            len += metric_name_len + 25 + 20 + 10; // name + "_bucket{le=\"+Inf\"} " + value + "\n" + buffer
        }
    }
    
    ngx_log_debug2(NGX_LOG_DEBUG_HTTP, r->connection->log, 0,
                   "internal metrics: TPOT histogram calculated length: %uz for %ui buckets", len, NGX_HTTP_TPOT_BUCKETS_COUNT);
    
    result.data = ngx_pnalloc(r->pool, len);
    if (result.data == NULL) {
        ngx_log_error(NGX_LOG_ERR, r->connection->log, 0, 
                      "internal metrics: failed to allocate %uz bytes for TPOT histogram buckets", len);
        result.len = 0;
        return result;
    }
    
    p = result.data;
    for (i = 0; i < NGX_HTTP_TPOT_BUCKETS_COUNT; i++) {
        bucket_value = buckets ? buckets[i] : 0;
        if (i < NGX_HTTP_TPOT_BUCKETS_COUNT - 1) {
            p = ngx_snprintf(p, len - (p - result.data), 
                           "%s_bucket{le=\"%ui\"} %uA\n", 
                           metric_name, ngx_http_metrics_tpot_buckets[i], bucket_value);
        } else {
            p = ngx_snprintf(p, len - (p - result.data), 
                           "%s_bucket{le=\"+Inf\"} %uA\n", 
                           metric_name, bucket_value);
        }
    }
    
    // Update with actual length used
    result.len = p - result.data;
    
    ngx_log_debug2(NGX_LOG_DEBUG_HTTP, r->connection->log, 0,
                   "internal metrics: TPOT histogram actual length: %uz (allocated: %uz)", result.len, len);
    
    return result;
}
