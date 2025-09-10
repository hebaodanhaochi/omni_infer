// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "tensor.h"
#include <acl/acl.h>
#include <cstring>
#include <iostream>

// Static function pointers for memory operations
static memcpy_fun_t memcpy_ptr = aclrtMemcpy;
static memset_fun_t memset_ptr = aclrtMemset;
static malloc_fun_t malloc_ptr = aclrtMalloc;

// Unit test function for memory copy
aclError ut_mem_fun(void *dst, size_t destMax, const void *src, size_t count,
                    aclrtMemcpyKind kind) {
    if (dst == nullptr || src == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    memcpy(dst, src, count);
    return ACL_ERROR_NONE;
}

// Unit test function for memory set
aclError ut_memset_fun(void *ptr, size_t size, int32_t value, size_t count) {
    if (ptr == nullptr || size < count) {
        return ACL_ERROR_INVALID_PARAM;
    }
    memset(ptr, value, count);
    return ACL_ERROR_NONE;
}

// Unit test function for memory allocation
aclError ut_malloc_fun(void **ptr, size_t size, aclrtMemMallocPolicy policy) {
    *ptr = malloc(size);
    if (*ptr == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_ERROR_NONE;
}

// Get the current memcpy function pointer
memcpy_fun_t get_memcpy_fun() { return memcpy_ptr; }
// Set the memcpy function pointer
void set_memcpy_fun(memcpy_fun_t fun) { memcpy_ptr = fun; }

// Set the unit test memcpy function
void set_ut_memcpy_fun() { memcpy_ptr = ut_mem_fun; }
// Unset the unit test memcpy function
void unset_ut_memcpy_fun() { memcpy_ptr = aclrtMemcpy; }

// Get the current memset function pointer
memset_fun_t get_memset_fun() { return memset_ptr; }
// Set the memset function pointer
void set_memset_fun(memset_fun_t fun) { memset_ptr = fun; }
// Set the unit test memset function
void set_ut_memset_fun() { memset_ptr = ut_memset_fun; }
// Unset the unit test memset function
void unset_ut_memset_fun() { memset_ptr = aclrtMemset; }

// Get the current malloc function pointer
malloc_fun_t get_malloc_fun() { return malloc_ptr; }
// Set the malloc function pointer
void set_malloc_fun(malloc_fun_t fun) { malloc_ptr = fun; }
// Set the unit test malloc function
void set_ut_malloc_fun() { malloc_ptr = ut_malloc_fun; }
// Unset the unit test malloc function
void unset_ut_malloc_fun() { malloc_ptr = aclrtMalloc; }

// Copy tensor data from device to host
aclError Tensor::to_host(void *host_ptr) const {
    size_t tensor_size = get_total_size();
    if (host_ptr == nullptr || data_ptr_ == nullptr) {
        throw std::runtime_error(
            "Invalid pointers: npu_ptr or host_ptr is null");
    }

    aclError ret = (*memcpy_ptr)(host_ptr, tensor_size, data_ptr_, tensor_size,
                                 ACL_MEMCPY_DEVICE_TO_HOST);
    if (ret != ACL_ERROR_NONE) {
        throw std::runtime_error("aclrtMemcpy failed, error code: " +
                                 std::to_string(ret));
    }
    return ret;
}

// Copy tensor data from host to device
aclError Tensor::to_device(void *host_ptr) const {
    size_t tensor_size = get_total_size();
    if (host_ptr == nullptr || data_ptr_ == nullptr) {
        throw std::runtime_error(
            "Invalid pointers: npu_ptr or host_ptr is null");
    }
    aclError ret = (*memcpy_ptr)(data_ptr_, tensor_size, host_ptr, tensor_size,
                                 ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_ERROR_NONE) {
        throw std::runtime_error("aclrtMemcpy failed, error code: " +
                                 std::to_string(ret));
    }
    return ret;
}

// Asynchronously copy tensor data from device to host with stream
aclError Tensor::to_host(void *host_ptr, aclrtStream stream) const {
    size_t tensor_size = get_total_size();
    if (host_ptr == nullptr || data_ptr_ == nullptr) {
        throw std::runtime_error(
            "Invalid pointers: npu_ptr or host_ptr is null");
    }

    aclError ret =
        aclrtMemcpyAsync(host_ptr, tensor_size, data_ptr_, tensor_size,
                         ACL_MEMCPY_DEVICE_TO_HOST, stream);
    if (ret != ACL_ERROR_NONE) {
        throw std::runtime_error("aclrtMemcpy failed, error code: " +
                                 std::to_string(ret));
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_ERROR_NONE) {
        throw std::runtime_error(
            "aclrtMemcpy aclrtSynchronizeStream failed, error code: " +
            std::to_string(ret));
    }
    return ret;
}

// Asynchronously copy tensor data from host to device with stream
aclError Tensor::to_device(void *host_ptr, aclrtStream stream) const {
    size_t tensor_size = get_total_size();
    if (host_ptr == nullptr || data_ptr_ == nullptr) {
        throw std::runtime_error(
            "Invalid pointers: npu_ptr or host_ptr is null");
    }
    aclError ret =
        aclrtMemcpyAsync(data_ptr_, tensor_size, host_ptr, tensor_size,
                         ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (ret != ACL_ERROR_NONE) {
        throw std::runtime_error("aclrtMemcpy failed, error code: " +
                                 std::to_string(ret));
    }
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_ERROR_NONE) {
        throw std::runtime_error(
            "aclrtMemcpy aclrtSynchronizeStream failed, error code: " +
            std::to_string(ret));
    }
    return ret;
}