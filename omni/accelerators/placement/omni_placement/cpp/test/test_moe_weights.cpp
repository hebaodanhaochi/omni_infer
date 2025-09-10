// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "moe_weights.h"
#include <atomic>
#include <gtest/gtest.h>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

// Test fixture for MoEWeights
class MoEWeightsTest : public ::testing::Test {
  protected:
    MoEWeights *moeweights;
    size_t num_experts = 64;

    void SetUp() override { moeweights = new MoEWeights(num_experts); }
    void TearDown() override {}
};

// Test case: Basic initialization
TEST_F(MoEWeightsTest, Constructor_BasicInitialization) {
    size_t num_experts = 8;
    MoEWeights weights(num_experts);

    EXPECT_EQ(weights.getNumExperts(), num_experts);
    EXPECT_EQ(weights.getShmPtr(), nullptr);
    EXPECT_FALSE(weights.isShmInitialized());
}

// Test case: Constructor with zero experts
TEST_F(MoEWeightsTest, Constructor_ZeroExperts) {
    MoEWeights weights(0);

    EXPECT_EQ(weights.getNumExperts(), 0);
    EXPECT_EQ(weights.getShmPtr(), nullptr);
    EXPECT_FALSE(weights.isShmInitialized());
}

// Test case: Constructor with maximum size_t value
TEST_F(MoEWeightsTest, Constructor_MaxSizeT) {
    MoEWeights weights(std::numeric_limits<size_t>::max());
    EXPECT_EQ(weights.getNumExperts(), std::numeric_limits<size_t>::max());
    EXPECT_EQ(weights.getShmPtr(), nullptr);
    EXPECT_FALSE(weights.isShmInitialized());
}

// Test case: Concurrent creation of MoEWeights objects
TEST_F(MoEWeightsTest, Constructor_ConcurrentCreation) {
    const int num_threads = 10;
    std::vector<std::thread> threads;
    std::vector<std::unique_ptr<MoEWeights>> weights_vec(num_threads);
    std::atomic<bool> error_occurred(false);

    // Create multiple threads to construct MoEWeights simultaneously
    for (int i = 0; i < num_threads; ++i) {
        threads.emplace_back([&, i]() {
            try {
                weights_vec[i] =
                    std::make_unique<MoEWeights>(i + 1, num_threads);
            } catch (...) {
                error_occurred = true;
            }
        });
    }

    // Wait for all threads to complete
    for (auto &thread : threads) {
        thread.join();
    }

    // Verify results
    EXPECT_FALSE(error_occurred);
    for (int i = 0; i < num_threads; ++i) {
        ASSERT_NE(weights_vec[i], nullptr);
        EXPECT_EQ(weights_vec[i]->getNumExperts(), static_cast<size_t>(i + 1));
        EXPECT_EQ(weights_vec[i]->getShmPtr(), nullptr);
        EXPECT_FALSE(weights_vec[i]->isShmInitialized());
    }
}

// Test fixture for shared memory initialization tests
class MoEWeightsShmInitTest : public ::testing::Test {
  protected:
    void SetUp() override {
        aclInit(NULL); // Initialize ACL
        aclrtContext context;
        aclrtCreateContext(&context, 0);
        aclrtSetCurrentContext(context);
    }
    void TearDown() override {}
};

// Test case: Create new shared memory
TEST_F(MoEWeightsShmInitTest, CreateNewSharedMemory) {
    MoEWeights weights(10);
    size_t shm_size = 1024; // Set shared memory size
    weights.unittest_for_init_shared_memory(shm_size);
    void *ptr = weights.getShmPtr();

    size_t data_length = 16; // Length of data to copy
    char data_to_copy[data_length] = "TestData12345678"; // Data to copy
    char buffer[data_length] = {0}; // Buffer for reading data

    // Verify that the returned pointer is not null
    ASSERT_NE(ptr, nullptr);

    // Copy data to the end of shared memory
    memcpy(static_cast<char *>(ptr) + shm_size - data_length, data_to_copy,
           data_length);

    // Read data from the end of shared memory
    memcpy(buffer, static_cast<char *>(ptr) + shm_size - data_length,
           data_length);

    // Verify that the read data matches the written data
    EXPECT_EQ(std::memcmp(data_to_copy, buffer, data_length), 0);

    std::string shm_name = weights.getShmName();
    // Verify that the shared memory file exists
    int fd = shm_open(shm_name.c_str(), O_RDONLY, 0666);
    ASSERT_GE(fd, 0);
    close(fd);

    // Clean up shared memory
    munmap(ptr, shm_size + sizeof(CountData));
    shm_unlink(shm_name.c_str());
}

// Test case: Multiple writes to shared memory and verify consistency
TEST_F(MoEWeightsShmInitTest, MultipleWritesToSharedMemory) {
    MoEWeights weights(10);
    size_t shm_size = 4096;  // Shared memory size
    size_t data_length = 16; // Length of each data write
    char data1[data_length] = "TestData12345678";
    char data2[data_length] = "AnotherTest12345";
    char buffer[data_length] = {0};

    // Initialize shared memory
    weights.unittest_for_init_shared_memory(shm_size);
    void *ptr = weights.getShmPtr();
    ASSERT_NE(ptr, nullptr);

    // First data write
    memcpy(ptr, data1, data_length);

    // Second data write
    memcpy(static_cast<char *>(ptr) + data_length, data2, data_length);

    // Verify first data write
    memcpy(buffer, ptr, data_length);
    EXPECT_EQ(std::memcmp(data1, buffer, data_length), 0);

    // Verify second data write
    memcpy(buffer, static_cast<char *>(ptr) + data_length, data_length);
    EXPECT_EQ(std::memcmp(data2, buffer, data_length), 0);

    // Clean up shared memory
    munmap(ptr, shm_size);
    shm_unlink(weights.getShmName().c_str());
}

// Test case: Create maximum shared memory
TEST_F(MoEWeightsShmInitTest, CreateMaxSharedMemory) {
    MoEWeights weights(10);
    // Additional 8-bit space for counting causes misalignment
    size_t shm_size = 163644440576; // Set shared memory size
    weights.unittest_for_init_shared_memory(shm_size);

    void *ptr = weights.getShmPtr();
    size_t data_length = 14336;             // Length of data to copy
    char data_to_copy[data_length];         // Data to copy
    memset(data_to_copy, 'A', data_length); // Fill data
    char buffer[data_length] = {0};         // Buffer for reading data

    // Verify that the returned pointer is not null
    ASSERT_NE(ptr, nullptr);

    // Copy data to the end of shared memory
    memcpy(static_cast<char *>(ptr) + shm_size - data_length, data_to_copy,
           data_length);

    // Read data from the end of shared memory
    memcpy(buffer, static_cast<char *>(ptr) + shm_size - data_length,
           data_length);

    // Verify that the read data matches the written data
    EXPECT_EQ(std::memcmp(data_to_copy, buffer, data_length), 0);

    std::string shm_name = weights.getShmName();
    // Verify that the shared memory file exists
    int fd = shm_open(shm_name.c_str(), O_RDONLY, 0666);
    ASSERT_GE(fd, 0);
    close(fd);

    // Clean up shared memory
    munmap(ptr, shm_size + sizeof(CountData));
    shm_unlink(shm_name.c_str());
}

// Test fixture for MoEWeights initialization tests
class MoEWeightsInitTest : public ::testing::Test {
  protected:
    void SetUp() override {
        aclInit(NULL); // Initialize ACL
        aclrtContext context;
        aclrtCreateContext(&context, 0);
        aclrtSetCurrentContext(context);
        moe = std::make_unique<MoEWeights>(4);
    }

    // Helper function to create Tensor
    Tensor create_tensor(size_t length, float value, const std::string &name) {
        size_t element_size = sizeof(float);
        std::vector<float> device_data;
        device_data.resize(length, value); // Fill with specified value

        void *data_ptr = nullptr;
        size_t size = length * element_size;
        EXPECT_EQ(ACL_ERROR_NONE,
                  aclrtMalloc(&data_ptr, size, ACL_MEM_MALLOC_HUGE_FIRST));

        Tensor tensor((uint64_t)(data_ptr), length, element_size, name);
        EXPECT_EQ(ACL_ERROR_NONE, tensor.to_device(device_data.data()));
        return tensor;
    }

    // Helper function to verify shm_ptr
    void verify_shm_ptr(const MoEWeights &moe,
                        const std::vector<std::vector<int>> &expert_ids,
                        std::string &error_message) {
        void *shm_ptr = moe.getShmPtr();
        ASSERT_NE(shm_ptr, nullptr) << "shm_ptr is null";

        char *shm_data = static_cast<char *>(shm_ptr);
        bool all_equal = true;
        error_message.clear();
        size_t expert_size = moe.getNpuWeights()[0][0].get_total_size();

        for (size_t layer_idx = 0; layer_idx < moe.getNumLayers();
             ++layer_idx) {
            for (size_t expert_idx = 0;
                 expert_idx < expert_ids[layer_idx].size(); ++expert_idx) {
                // Calculate offset for current expert in shared memory
                char *shm_ptr_current =
                    shm_data + (layer_idx * moe.getNumExperts() +
                                expert_ids[layer_idx][expert_idx]) *
                                   expert_size;

                // Allocate temporary buffer and extract expert data
                auto ptr = std::make_unique<char[]>(expert_size);
                char *raw_ptr = ptr.get();
                ExpertWeights expert_weights =
                    moe.getNpuWeights()[layer_idx][expert_idx];
                expert_weights.to_host(raw_ptr);

                // Compare memory contents
                bool is_equal =
                    std::equal(raw_ptr, raw_ptr + expert_size, shm_ptr_current);
                if (!is_equal) {
                    all_equal = false;
                    error_message +=
                        "Mismatch at layer " + std::to_string(layer_idx) +
                        ", expert " + std::to_string(expert_idx) + " (id: " +
                        std::to_string(expert_ids[layer_idx][expert_idx]) +
                        ")\n";
                }
            }
        }
        EXPECT_TRUE(all_equal)
            << "Shared memory contents verification failed:\n"
            << error_message;
    }
    std::unique_ptr<MoEWeights> moe;
};

// Test case: Normal initialization
TEST_F(MoEWeightsInitTest, NormalInitialization) {
    // Layer 0: experts 0, 1; Layer 1: experts 2, 3
    std::vector<std::vector<std::vector<Tensor>>> npu_weights = {
        {{create_tensor(2, 0, "w1"), create_tensor(3, 0, "w2")},
         {create_tensor(2, 1, "w3"), create_tensor(3, 1, "w4")}},
        {{create_tensor(2, 2, "w5"), create_tensor(3, 2, "w6")},
         {create_tensor(2, 3, "w7"), create_tensor(3, 3, "w8")}}};
    std::vector<std::vector<int>> expert_ids = {{0, 1}, {2, 3}};

    moe->init_weights(npu_weights, expert_ids, true);

    EXPECT_EQ(moe->getNumLayers(), 2);
    EXPECT_TRUE(moe->isShmInitialized());
    EXPECT_EQ(moe->getNpuWeights().size(), 2);
    EXPECT_EQ(moe->getNpuWeights()[0].size(), 2);
    EXPECT_EQ(moe->getNpuWeights()[0][0].get_expert_id(), 0);
    EXPECT_EQ(moe->getNpuWeights()[0][0].get_total_size(), 20); // (2*4 + 3*4)
}

// Test case: Empty input
TEST_F(MoEWeightsInitTest, EmptyInput) {
    std::vector<std::vector<std::vector<Tensor>>> npu_weights;
    std::vector<std::vector<int>> expert_ids;

    EXPECT_THROW(moe->init_weights(npu_weights, expert_ids, true),
                 std::runtime_error);
}

// Test case: Zero-length tensor
TEST_F(MoEWeightsInitTest, ZeroLengthTensor) {
    std::vector<std::vector<std::vector<Tensor>>> npu_weights = {{{Tensor()}}};
    std::vector<std::vector<int>> expert_ids = {{0}};

    EXPECT_THROW(moe->init_weights(npu_weights, expert_ids, true),
                 std::runtime_error);
}

// Test case: Mismatched dimensions
TEST_F(MoEWeightsInitTest, MismatchedDimensions) {
    std::vector<std::vector<std::vector<Tensor>>> npu_weights = {
        {{create_tensor(2, 0, "w1")}}};
    std::vector<std::vector<int>> expert_ids = {{0, 1}};

    EXPECT_THROW(moe->init_weights(npu_weights, expert_ids, true),
                 std::out_of_range);
}

// Test case: Empty expert IDs
TEST_F(MoEWeightsInitTest, EmptyExpertIds) {
    std::vector<std::vector<std::vector<Tensor>>> npu_weights = {
        {{create_tensor(2, 0, "w1")}}};
    std::vector<std::vector<int>> expert_ids = {{}};

    EXPECT_THROW(moe->init_weights(npu_weights, expert_ids, true),
                 std::out_of_range);
}

// Test case: Multiple weights per expert
TEST_F(MoEWeightsInitTest, MultipleWeightsPerExpert) {
    std::vector<std::vector<std::vector<Tensor>>> npu_weights = {
        {{create_tensor(2, 0, "w1"), create_tensor(3, 0, "w2"),
          create_tensor(1, 0, "w3")},
         {create_tensor(2, 1, "w4"), create_tensor(3, 1, "w5"),
          create_tensor(1, 1, "w6")}}};
    std::vector<std::vector<int>> expert_ids = {{0, 1}};

    moe->init_weights(npu_weights, expert_ids, true);

    EXPECT_EQ(moe->getNpuWeights()[0][0].get_total_size(),
              24); // 2*4 + 3*4 + 1*4
}

// Test case: Multiple weights for last rank with multiple world size
TEST_F(MoEWeightsInitTest, LastRankForMultiWorldSize) {
    std::vector<std::vector<std::vector<Tensor>>> npu_weights = {
        {{create_tensor(2, 0, "w1"), create_tensor(3, 0, "w2"),
          create_tensor(1, 0, "w3")},
         {create_tensor(2, 1, "w4"), create_tensor(3, 1, "w5"),
          create_tensor(1, 1, "w6")}}};
    MoEWeights cur_moe(64, 4);
    std::vector<std::vector<int>> expert_ids = {{62, 63}};

    cur_moe.init_weights(npu_weights, expert_ids, true);

    EXPECT_EQ(cur_moe.getNpuWeights()[0][0].get_total_size(),
              24); // 2*4 + 3*4 + 1*4
}

// Test case: Multiple weights with shared memory verification
TEST_F(MoEWeightsInitTest, MultipleWeightsWithShm) {
    std::vector<std::vector<std::vector<Tensor>>> npu_weights = {
        {{create_tensor(2, 0, "w1"), create_tensor(3, 0, "w2"),
          create_tensor(1, 0, "w3")},
         {create_tensor(2, 1, "w4"), create_tensor(3, 1, "w5"),
          create_tensor(1, 1, "w6")}}};
    std::vector<std::vector<int>> expert_ids = {{0, 1}};
    moe->init_weights(npu_weights, expert_ids, true);
    size_t expert_size = moe->getNpuWeights()[0][0].get_total_size();
    EXPECT_EQ(expert_size, 24);

    // Verify shared memory contents
    std::string error_message;
    verify_shm_ptr(*moe, expert_ids, error_message);

    // Verify shared memory size alignment to 64 bytes
    EXPECT_EQ(moe->getShmSize() + sizeof(CountData) -
                  moe->getNumLayers() * moe->getNumExperts() * expert_size,
              64);
}

// Test case: Multiple threads writing to shared memory at the same location
TEST_F(MoEWeightsInitTest, MultipleThreadsWriteToShmWithSamePlace) {
    const int num_threads = 10;
    std::vector<std::thread> threads;
    std::vector<std::unique_ptr<MoEWeights>> weights_vec(num_threads);
    std::atomic<bool> error_occurred(false);

    // Create multiple threads to construct MoEWeights and call init_weights
    for (int i = 0; i < num_threads; ++i) {
        threads.emplace_back([&, i]() {
            try {
                aclInit(NULL); // Initialize ACL
                aclrtContext context;
                aclrtCreateContext(&context, 0);
                aclrtSetCurrentContext(context);
                weights_vec[i] = std::make_unique<MoEWeights>(2);
                std::vector<std::vector<std::vector<Tensor>>> npu_weights = {
                    {{create_tensor(2, 0, "w1"), create_tensor(3, 0, "w2"),
                      create_tensor(1, 0, "w3")},
                     {create_tensor(2, 1, "w4"), create_tensor(3, 1, "w5"),
                      create_tensor(1, 1, "w6")}}};
                std::vector<std::vector<int>> expert_ids = {{0, 1}};
                weights_vec[i]->init_weights(npu_weights, expert_ids, true);
                std::string error_message;
                verify_shm_ptr(*weights_vec[i], expert_ids, error_message);
            } catch (...) {
                error_occurred = true;
            }
        });
    }

    // Wait for all threads to complete
    for (auto &thread : threads) {
        thread.join();
    }

    // Verify results
    EXPECT_FALSE(error_occurred);
}

// Test case: Multiple threads writing to different shared memory locations
TEST_F(MoEWeightsInitTest, MultipleThreadsWriteToShmWithDiffPlace) {
    const int num_threads = 10;
    std::vector<std::thread> threads;
    std::vector<std::unique_ptr<MoEWeights>> weights_vec(num_threads);
    std::atomic<bool> error_occurred(false);

    // Create multiple threads to construct MoEWeights and call init_weights
    for (int i = 0; i < num_threads; ++i) {
        threads.emplace_back([&, i]() {
            try {
                aclInit(NULL); // Initialize ACL
                aclrtContext context;
                aclrtCreateContext(&context, 0);
                aclrtSetCurrentContext(context);
                weights_vec[i] = std::make_unique<MoEWeights>(2 * num_threads);
                std::vector<std::vector<std::vector<Tensor>>> npu_weights = {
                    {{create_tensor(2, 0, "w1"), create_tensor(3, 0, "w2"),
                      create_tensor(1, 0, "w3")},
                     {create_tensor(2, 1, "w4"), create_tensor(3, 1, "w5"),
                      create_tensor(1, 1, "w6")}}};
                std::vector<std::vector<int>> expert_ids = {{2 * i, 2 * i + 1}};
                weights_vec[i]->init_weights(npu_weights, expert_ids, true);
                std::string error_message;
                verify_shm_ptr(*weights_vec[i], expert_ids, error_message);
            } catch (...) {
                error_occurred = true;
            }
        });
    }

    // Wait for all threads to complete
    for (auto &thread : threads) {
        thread.join();
    }

    // Verify results
    EXPECT_FALSE(error_occurred);
}

// Test case: Verify all threads complete writing to shared memory
TEST_F(MoEWeightsInitTest, VerifyAllThreadsCompleteWrite) {
    const int num_threads = 10;
    std::vector<std::thread> threads;
    std::vector<std::unique_ptr<MoEWeights>> weights_vec(num_threads);
    std::atomic<bool> error_occurred(false);
    std::atomic<int> completed_threads(
        0); // Counter to verify thread completion

    for (int i = 0; i < num_threads; ++i) {
        threads.emplace_back([&, i]() {
            try {
                aclInit(NULL);
                aclrtContext context;
                aclrtCreateContext(&context, 0);
                aclrtSetCurrentContext(context);
                weights_vec[i] = std::make_unique<MoEWeights>(2 * num_threads);
                std::vector<std::vector<std::vector<Tensor>>> npu_weights = {
                    {{create_tensor(2, 0, "w1"), create_tensor(3, 0, "w2"),
                      create_tensor(1, 0, "w3")},
                     {create_tensor(2, 1, "w4"), create_tensor(3, 1, "w5"),
                      create_tensor(1, 1, "w6")}}};
                std::vector<std::vector<int>> expert_ids = {{2 * i, 2 * i + 1}};
                weights_vec[i]->init_weights(npu_weights, expert_ids, true);
                std::string error_message;
                verify_shm_ptr(*weights_vec[i], expert_ids, error_message);
                completed_threads.fetch_add(
                    1); // Increment counter after completion
            } catch (...) {
                error_occurred = true;
            }
        });
    }

    // Wait for all threads to complete
    for (auto &thread : threads) {
        thread.join();
    }

    // Verify all threads completed writing
    EXPECT_FALSE(error_occurred);
    EXPECT_EQ(completed_threads.load(),
              num_threads); // Check if all threads completed writing

    // Further verify shared memory contents
    for (int i = 0; i < num_threads; ++i) {
        std::vector<std::vector<int>> expected_expert_ids = {
            {2 * i, 2 * i + 1}};
        std::string error_message;
        verify_shm_ptr(*weights_vec[i], expected_expert_ids, error_message);
    }
}

// Test case: All processes complete initialization, returns true
TEST_F(MoEWeightsInitTest, AllProcessesInitCompleteReturnsTrue) {
    const int num_threads = 10;
    std::vector<std::thread> threads;
    std::vector<std::unique_ptr<MoEWeights>> weights_vec(num_threads);
    std::atomic<bool> error_occurred(false);

    for (int i = 0; i < num_threads; ++i) {
        threads.emplace_back([&, i]() {
            try {
                aclInit(NULL);
                aclrtContext context;
                aclrtCreateContext(&context, 0);
                aclrtSetCurrentContext(context);
                weights_vec[i] =
                    std::make_unique<MoEWeights>(2 * num_threads, num_threads);
                std::vector<std::vector<std::vector<Tensor>>> npu_weights = {
                    {{create_tensor(2, 0, "w1"), create_tensor(3, 0, "w2"),
                      create_tensor(1, 0, "w3")},
                     {create_tensor(2, 1, "w4"), create_tensor(3, 1, "w5"),
                      create_tensor(1, 1, "w6")}}};
                std::vector<std::vector<int>> expert_ids = {{2 * i, 2 * i + 1}};
                weights_vec[i]->init_weights(npu_weights, expert_ids, true);
                std::string error_message;
                verify_shm_ptr(*weights_vec[i], expert_ids, error_message);
            } catch (...) {
                error_occurred = true;
            }
        });
    }

    // Wait for all threads to complete
    for (auto &thread : threads) {
        thread.join();
    }

    // Verify all threads completed writing
    EXPECT_FALSE(error_occurred);

    // Check if all threads completed initialization
    for (int i = 0; i < num_threads; ++i) {
        EXPECT_TRUE(weights_vec[i]->isShmInitialized());
    }
}

// Test case: One process does not initialize, returns false
TEST_F(MoEWeightsInitTest, OneProcessesNotInitReturnsFalse) {
    const int num_threads = 10;
    std::vector<std::thread> threads;
    std::vector<std::unique_ptr<MoEWeights>> weights_vec(num_threads);
    std::atomic<bool> error_occurred(false);

    for (int i = 0; i < num_threads; ++i) {
        threads.emplace_back([&, i]() {
            try {
                aclInit(NULL);
                aclrtContext context;
                aclrtCreateContext(&context, 0);
                aclrtSetCurrentContext(context);
                weights_vec[i] =
                    std::make_unique<MoEWeights>(2 * num_threads, num_threads);
                std::vector<std::vector<std::vector<Tensor>>> npu_weights = {
                    {{create_tensor(2, 0, "w1"), create_tensor(3, 0, "w2"),
                      create_tensor(1, 0, "w3")},
                     {create_tensor(2, 1, "w4"), create_tensor(3, 1, "w5"),
                      create_tensor(1, 1, "w6")}}};
                std::vector<std::vector<int>> expert_ids = {{2 * i, 2 * i + 1}};
                if (i != num_threads - 1) {
                    weights_vec[i]->init_weights(npu_weights, expert_ids, true);
                    std::string error_message;
                    verify_shm_ptr(*weights_vec[i], expert_ids, error_message);
                }
            } catch (...) {
                error_occurred = true;
            }
        });
    }

    // Wait for all threads to complete
    for (auto &thread : threads) {
        thread.join();
    }

    // Verify all threads completed without errors
    EXPECT_FALSE(error_occurred);

    // Check if initialization status is false due to one uninitialized thread
    for (int i = 0; i < num_threads; ++i) {
        EXPECT_FALSE(weights_vec[i]->isShmInitialized());
    }
}

// Test fixture for MoEWeights replacement tests
class MoEWeightsReplacementTest : public ::testing::Test {
  protected:
    std::vector<std::unique_ptr<MoEWeights>> weights_vec;
    const size_t num_threads_ = 10;
    void SetUp() override {
        aclInit(NULL); // Initialize ACL
        aclrtContext context;
        aclrtCreateContext(&context, 0);
        aclrtSetCurrentContext(context);

        // Create N threads, each creating a two-layer, two-expert unit test
        // Each layer has 2N experts
        weights_vec.resize(num_threads_);
        std::atomic<bool> error_occurred(false);

        // Thread initialization
        std::vector<std::thread> threads;
        for (size_t i = 0; i < num_threads_; ++i) {
            threads.emplace_back([&, i]() {
                try {
                    aclInit(NULL);
                    aclrtContext context;
                    aclrtCreateContext(&context, 0);
                    aclrtSetCurrentContext(context);
                    weights_vec[i] = std::make_unique<MoEWeights>(
                        2 * num_threads_, num_threads_);
                    std::vector<std::vector<std::vector<Tensor>>> npu_weights =
                        construct_npu_weights(i);
                    std::vector<std::vector<int>> expert_ids =
                        construct_expert_ids(i);
                    weights_vec[i]->init_weights(npu_weights, expert_ids, true);
                } catch (...) {
                    error_occurred = true;
                }
            });
        }

        // Wait for all threads to complete
        for (auto &thread : threads) {
            thread.join();
        }

        // Verify all threads completed writing
        EXPECT_FALSE(error_occurred);

        // Check if all threads completed initialization
        for (size_t i = 0; i < num_threads_; ++i) {
            EXPECT_TRUE(weights_vec[i]->isShmInitialized());
        }
    }

    // Helper function to create Tensor
    Tensor create_tensor(size_t length, float value, const std::string &name) {
        size_t element_size = sizeof(float);
        std::vector<float> device_data;
        device_data.resize(length, value); // Fill with specified value

        void *data_ptr = nullptr;
        size_t size = length * element_size;
        EXPECT_EQ(ACL_ERROR_NONE,
                  aclrtMalloc(&data_ptr, size, ACL_MEM_MALLOC_HUGE_FIRST));

        Tensor tensor((uint64_t)(data_ptr), length, element_size, name);
        EXPECT_EQ(ACL_ERROR_NONE, tensor.to_device(device_data.data()));
        return tensor;
    }

    // Construct npu_weights for unit testing (two layers, two experts per
    // layer)
    std::vector<std::vector<std::vector<Tensor>>>
    construct_npu_weights(int rank_id) {
        std::vector<std::vector<Tensor>> npu_weight = {
            {create_tensor(2, 2 * rank_id, "w1"),
             create_tensor(3, 2 * rank_id, "w2"),
             create_tensor(1, 2 * rank_id, "w3")},
            {create_tensor(2, 2 * rank_id + 1, "w4"),
             create_tensor(3, 2 * rank_id + 1, "w5"),
             create_tensor(1, 2 * rank_id + 1, "w6")}};
        std::vector<std::vector<std::vector<Tensor>>> npu_weights(2,
                                                                  npu_weight);
        return npu_weights;
    }

    // Construct expert IDs for unit testing (two layers, two experts per layer)
    std::vector<std::vector<int>> construct_expert_ids(int rank_id) {
        std::vector<int> expert_ids_per_layer = {2 * rank_id, 2 * rank_id + 1};
        std::vector<std::vector<int>> expert_ids(2, expert_ids_per_layer);
        return expert_ids;
    }

    // Helper function to verify replacement
    void verify_replacement(ExpertWeights *expert_weights, float expert_id) {
        size_t expert_size = expert_weights->get_total_size();
        // Allocate temporary buffer and extract expert data
        auto ptr = std::make_unique<char[]>(expert_size);
        char *raw_ptr = ptr.get();
        expert_weights->to_host(raw_ptr);

        // Golden value
        size_t float_size = expert_size / (sizeof(float) / sizeof(char));
        float *float_ptr = new float[float_size];
        std::fill(float_ptr, float_ptr + float_size, expert_id);
        char *golden_ptr = reinterpret_cast<char *>(float_ptr);

        // Compare memory contents
        EXPECT_EQ(memcmp(golden_ptr, raw_ptr, expert_size), 0);
        delete[] float_ptr;
    }
};

// Test case: Normal replacement
TEST_F(MoEWeightsReplacementTest, NormalReplacement) {
    size_t source_expert_id = 1;
    size_t layer_idx = 0;
    size_t dst_expert_idx = 0;
    size_t thread_idx = 0;
    weights_vec[thread_idx]->replacement(
        layer_idx, source_expert_id,
        dst_expert_idx); // Replace global expert 1 weights to layer 0, expert 0
    ExpertWeights result =
        weights_vec[thread_idx]->getNpuWeights()[layer_idx][dst_expert_idx];
    verify_replacement(&result, 1);
}

// Test case: Replace to different layer and expert
TEST_F(MoEWeightsReplacementTest, ReplaceToDifferentLayerAndExpert) {
    size_t source_expert_id = 2;
    size_t layer_idx = 1;
    size_t dst_expert_idx = 1;
    size_t thread_idx = 0;
    weights_vec[thread_idx]->replacement(layer_idx, source_expert_id,
                                         dst_expert_idx);
    ExpertWeights result =
        weights_vec[thread_idx]->getNpuWeights()[layer_idx][dst_expert_idx];
    verify_replacement(&result, source_expert_id);
}

// Test case: Boundary case with maximum layer and expert
TEST_F(MoEWeightsReplacementTest, BoundaryMaxLayerAndExpert) {
    size_t thread_idx = 0;
    size_t source_expert_id = weights_vec[thread_idx]->getNumExperts() - 1;
    size_t layer_idx = weights_vec[thread_idx]->getNumLayers() - 1;
    size_t dst_expert_idx = 1; // Each thread has only two experts
    weights_vec[thread_idx]->replacement(layer_idx, source_expert_id,
                                         dst_expert_idx);
    ExpertWeights result =
        weights_vec[thread_idx]->getNpuWeights()[layer_idx][dst_expert_idx];
    verify_replacement(&result, source_expert_id);
}

// Test case: Boundary case with minimum indices
TEST_F(MoEWeightsReplacementTest, BoundaryMinIndices) {
    size_t source_expert_id = 0;
    size_t layer_idx = 0;
    size_t dst_expert_idx = 0;
    size_t thread_idx = 0;
    weights_vec[thread_idx]->replacement(layer_idx, source_expert_id,
                                         dst_expert_idx);
    ExpertWeights result =
        weights_vec[thread_idx]->getNpuWeights()[layer_idx][dst_expert_idx];
    verify_replacement(&result, source_expert_id);
}

// Test case: Invalid layer index
TEST_F(MoEWeightsReplacementTest, InvalidLayerIndex) {
    size_t thread_idx = 0;
    size_t source_expert_id = 1;
    size_t layer_idx = weights_vec[thread_idx]->getNumLayers(); // Out of range
    size_t dst_expert_idx = 0;
    EXPECT_THROW(weights_vec[thread_idx]->replacement(
                     layer_idx, source_expert_id, dst_expert_idx),
                 std::runtime_error);
}

// Test case: Invalid source expert ID
TEST_F(MoEWeightsReplacementTest, InvalidSourceExpertId) {
    size_t thread_idx = 0;
    size_t source_expert_id =
        weights_vec[thread_idx]->getNumExperts(); // Out of range
    size_t layer_idx = 0;
    size_t dst_expert_idx = 0;
    EXPECT_THROW(weights_vec[thread_idx]->replacement(
                     layer_idx, source_expert_id, dst_expert_idx),
                 std::runtime_error);
}

// Test case: Invalid destination expert index
TEST_F(MoEWeightsReplacementTest, InvalidDestExpertIdx) {
    size_t source_expert_id = 1;
    size_t layer_idx = 0;
    size_t dst_expert_idx = 2; // Out of range 0~1
    size_t thread_idx = 0;
    EXPECT_THROW(weights_vec[thread_idx]->replacement(
                     layer_idx, source_expert_id, dst_expert_idx),
                 std::runtime_error);
}

// Test case: Concurrent replacement to different targets
TEST_F(MoEWeightsReplacementTest, ConcurrentReplacementDifferentTargets) {
    std::vector<std::thread> threads;
    for (size_t i = 0; i < num_threads_; ++i) {
        threads.emplace_back([this, i]() {
            aclInit(NULL);
            aclrtContext context;
            aclrtCreateContext(&context, 0);
            aclrtSetCurrentContext(context);
            weights_vec[i]->replacement(
                0, i, 0); // Each thread replaces to its own layer 0, expert 0
        });
    }
    for (auto &t : threads)
        t.join();

    for (size_t i = 0; i < num_threads_; ++i) {
        ExpertWeights result = weights_vec[i]->getNpuWeights()[0][0];
        verify_replacement(&result, i);
    }
}

// Test case: Concurrent replacement of same source to different targets
TEST_F(MoEWeightsReplacementTest, ConcurrentReplacementSameSource) {
    std::vector<std::thread> threads;
    size_t target_layer = 1;
    size_t target_expert = 1;
    size_t source_expert_id = 5; // 0~2N-1
    for (size_t i = 0; i < num_threads_; ++i) {
        threads.emplace_back(
            [this, i, target_layer, source_expert_id, target_expert]() {
                aclInit(NULL);
                aclrtContext context;
                aclrtCreateContext(&context, 0);
                aclrtSetCurrentContext(context);
                weights_vec[i]->replacement(
                    target_layer, source_expert_id,
                    target_expert); // All threads replace to the same instance
            });
    }
    for (auto &t : threads)
        t.join();

    for (size_t i = 0; i < num_threads_; ++i) {
        ExpertWeights result =
            weights_vec[i]->getNpuWeights()[target_layer][target_expert];
        verify_replacement(&result, source_expert_id);
    }
}

// Test case: High-concurrency stress test
TEST_F(MoEWeightsReplacementTest, ConcurrentStressTest) {
    const size_t iterations = 100;
    std::vector<std::thread> threads;
    for (size_t i = 0; i < num_threads_; ++i) {
        threads.emplace_back([this, i, iterations]() {
            aclInit(NULL);
            aclrtContext context;
            aclrtCreateContext(&context, 0);
            aclrtSetCurrentContext(context);
            for (size_t j = 0; j < iterations; ++j) {
                weights_vec[i]->replacement(0, i, 0);
            }
        });
    }
    for (auto &t : threads)
        t.join();

    for (size_t i = 0; i < num_threads_; ++i) {
        ExpertWeights result = weights_vec[i]->getNpuWeights()[0][0];
        verify_replacement(&result, i);
    }
}

// Test case: Boundary thread index concurrency
TEST_F(MoEWeightsReplacementTest, BoundaryThread) {
    size_t thread_idx = num_threads_ - 1;
    size_t source_expert_id = weights_vec[thread_idx]->getNumExperts() - 1;
    size_t layer_idx = 1;
    size_t dst_expert_idx = 1; // Out of range 0~1
    weights_vec[thread_idx]->replacement(layer_idx, source_expert_id,
                                         dst_expert_idx);
    ExpertWeights result =
        weights_vec[thread_idx]->getNpuWeights()[layer_idx][dst_expert_idx];
    verify_replacement(&result, weights_vec[thread_idx]->getNumExperts() - 1);
}

// Test case: Concurrent boundary indices
TEST_F(MoEWeightsReplacementTest, ConcurrentBoundaryIndices) {
    std::vector<std::thread> threads;
    for (size_t i = 0; i < num_threads_; ++i) {
        threads.emplace_back([this, i]() {
            aclInit(NULL);
            aclrtContext context;
            aclrtCreateContext(&context, 0);
            aclrtSetCurrentContext(context);
            size_t layer = (i % 2); // Alternate between layer 0 and 1
            weights_vec[i]->replacement(layer,
                                        weights_vec[i]->getNumExperts() - 1, 1);
        });
    }
    for (auto &t : threads)
        t.join();

    for (size_t i = 0; i < num_threads_; ++i) {
        size_t layer = (i % 2);
        ExpertWeights result = weights_vec[i]->getNpuWeights()[layer][1];
        verify_replacement(&result, weights_vec[i]->getNumExperts() - 1);
    }
}

// Test case: Concurrent invalid index handling
TEST_F(MoEWeightsReplacementTest, ConcurrentInvalidIndex) {
    std::vector<std::thread> threads;
    std::atomic<bool> exception_caught(false);
    for (size_t i = 0; i < num_threads_; ++i) {
        threads.emplace_back([this, i, &exception_caught]() {
            aclInit(NULL);
            aclrtContext context;
            aclrtCreateContext(&context, 0);
            aclrtSetCurrentContext(context);
            try {
                weights_vec[i]->replacement(weights_vec[i]->getNumLayers(),
                                            i % weights_vec[i]->getNumExperts(),
                                            0); // Invalid layer_idx
            } catch (const std::runtime_error &) {
                exception_caught = true;
            }
        });
    }
    for (auto &t : threads)
        t.join();

    EXPECT_TRUE(exception_caught);
}