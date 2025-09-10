// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#pragma once

#ifndef TENSOR_H
#define TENSOR_H

#include <acl/acl.h>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

typedef aclError (*memcpy_fun_t)(void *dst, size_t destMax, const void *src,
                                 size_t count, aclrtMemcpyKind kind);
typedef aclError (*memset_fun_t)(void *ptr, size_t size, int32_t value,
                                 size_t count);
typedef aclError (*malloc_fun_t)(void **ptr, size_t size,
                                 aclrtMemMallocPolicy policy);

/**
 * @brief Gets the memory copy function pointer
 * @return The memcpy function pointer
 */
memcpy_fun_t get_memcpy_fun();

/**
 * @brief Sets the memory copy function
 * @param fun The memcpy function to set
 */
void set_memcpy_fun(memcpy_fun_t fun);

/**
 * @brief Sets the memory copy function for unit testing
 */
void set_ut_memcpy_fun();

/**
 * @brief Unsets the memory copy function for unit testing
 */
void unset_ut_memcpy_fun();

/**
 * @brief Gets the memory set function pointer
 * @return The memset function pointer
 */
memset_fun_t get_memset_fun();

/**
 * @brief Sets the memory set function
 * @param fun The memset function to set
 */
void set_memset_fun(memset_fun_t fun);

/**
 * @brief Sets the memory set function for unit testing
 */
void set_ut_memset_fun();

/**
 * @brief Unsets the memory set function for unit testing
 */
void unset_ut_memset_fun();

/**
 * @brief Gets the memory allocation function pointer
 * @return The malloc function pointer
 */
malloc_fun_t get_malloc_fun();

/**
 * @brief Sets the memory allocation function
 * @param fun The malloc function to set
 */
void set_malloc_fun(malloc_fun_t fun);

/**
 * @brief Sets the memory allocation function for unit testing
 */
void set_ut_malloc_fun();

/**
 * @brief Unsets the memory allocation function for unit testing
 */
void unset_ut_malloc_fun();

class Tensor {
  public:
    // Constructor
    Tensor() {
        length_ = 0;
        data_ptr_ = nullptr;
        element_size_ = 0;
    }

    // Constructor for Pybind
    Tensor(uint64_t data_ptr, size_t length, size_t element_size,
           const std::string &name) {
        data_ptr_ = (void *)(data_ptr);
        length_ = length;
        name_ = name;
        element_size_ = element_size;
    }

    // Constructor with dtype for Pybind
    Tensor(uint64_t data_ptr, size_t length, size_t element_size,
           const std::string &dtype, const std::string &name) {
        data_ptr_ = (void *)(data_ptr);
        length_ = length;
        name_ = name;
        element_size_ = element_size;
        dtype_ = dtype;
    }

    // Constructor for unit testing
    Tensor(void *data_ptr, size_t length, size_t element_size,
           const std::string &name) {
        data_ptr_ = data_ptr;
        length_ = length;
        name_ = name;
        element_size_ = element_size;
    }

    // Constructor for unit testing, specifically handling nullptr
    Tensor(std::nullptr_t, size_t length, size_t element_size,
           const std::string &name) {
        data_ptr_ = nullptr;
        length_ = length;
        name_ = name;
        element_size_ = element_size;
    }

    // Destructor
    ~Tensor() {} // Pointer is not destroyed here

    /**
     * @brief Gets the data type of the tensor
     * @return The data type as a string
     */
    std::string get_dtype() const { return dtype_; }

    /**
     * @brief Gets the length of the tensor
     * @return The number of elements in the tensor
     */
    size_t get_length() const { return length_; }

    /**
     * @brief Gets the size of each element in bytes
     * @return The element size
     */
    size_t get_element_size() const { return element_size_; }

    /**
     * @brief Gets the pointer to the tensor's data
     * @return The data pointer
     */
    void *get_data_ptr() const { return data_ptr_; }

    /**
     * @brief Gets the total size of the tensor in bytes
     * @return The total size (length * element_size)
     */
    size_t get_total_size() const { return length_ * element_size_; }

    /**
     * @brief Copies tensor data to host memory
     * @param host_ptr Destination host memory pointer
     * @return aclError status code
     */
    aclError to_host(void *host_ptr) const;

    /**
     * @brief Copies tensor data to device memory
     * @param host_ptr Source host memory pointer
     * @return aclError status code
     */
    aclError to_device(void *host_ptr) const;

    /**
     * @brief Copies tensor data to host memory using a stream
     * @param host_ptr Destination host memory pointer
     * @param stream The ACL runtime stream
     * @return aclError status code
     */
    aclError to_host(void *host_ptr, aclrtStream stream) const;

    /**
     * @brief Copies tensor data to device memory using a stream
     * @param host_ptr Source host memory pointer
     * @param stream The ACL runtime stream
     * @return aclError status code
     */
    aclError to_device(void *host_ptr, aclrtStream stream) const;

    /**
     * @brief Sets all tensor data to zero
     */
    void set_zero() {
        aclError ret =
            get_memset_fun()(data_ptr_, get_total_size(), 0, get_total_size());
        if (ret != ACL_ERROR_NONE) {
            throw std::runtime_error("aclrtMemset failed, error code: " +
                                     std::to_string(ret));
        }
    }

    /**
     * @brief Releases the tensor's device memory
     */
    void release() {
        aclError ret = aclrtFree(data_ptr_);
        if (ret != ACL_ERROR_NONE) {
            throw std::runtime_error("aclrtFree failed, error code: " +
                                     std::to_string(ret));
        }
    }

  private:
    void *data_ptr_;      // Memory address of the tensor
    size_t length_;       // Number of weight parameters
    size_t element_size_; // Size of a single parameter in bytes
    std::string name_;    // Name of the tensor
    std::string dtype_;   // Data type of the tensor
};

#endif // TENSOR_H