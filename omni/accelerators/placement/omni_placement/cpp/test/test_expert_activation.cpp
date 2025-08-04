// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "config.h"
#include "distribution.h"
#include "expert_activation.h"
#include <acl/acl.h>
#include <chrono>
#include <dirent.h> // Include for POSIX directory operations
#include <fstream>
#include <gtest/gtest.h>
#include <thread>

// Test fixture for ExpertActivation
class ExpertActivationTest : public ::testing::Test {
  protected:
    void SetUp() override { ea = std::make_unique<ExpertActivation>(); }

    std::unique_ptr<ExpertActivation> ea;
};

// Test 1: Verify activation updates accumulate correctly
TEST_F(ExpertActivationTest, SumsActivations) {
    ea->update(1);
    ea->update(2);
    EXPECT_EQ(ea->getTotalValue(), 3); // 1 + 2
}

// Test 2: Verify activation array updates correctly
TEST_F(ExpertActivationTest, AddsToArray) {
    ea->update(1);
    ea->update(2);
    EXPECT_EQ(ea->getTotalValue(), 3); // 1 + 2
}

// Test 3: Verify oldest activation is overwritten when capacity is reached
TEST_F(ExpertActivationTest, EjectsOldestWhenMaxReached) {
    for (int i = 1; i <= 20; ++i) { // length_ = 20
        ea->update(1);
    }
    ea->update(2);
    EXPECT_EQ(ea->getTotalValue(), 21); // 20 * 1 + 2
}

// Test 4: Verify total count correctness
TEST_F(ExpertActivationTest, TotalCountCorrect) {
    ea->update(1);
    ea->update(2);
    ea->update(3);
    EXPECT_EQ(ea->getTotalValue(), 6); // 1 + 2 + 3
    ea->update(4);
    EXPECT_EQ(ea->getTotalValue(), 10); // 1 + 2 + 3 + 4
}

// Test 5: Verify total count when exceeding capacity
TEST_F(ExpertActivationTest, TotalCountExceedCapacityCorrect) {
    for (int i = 0; i < 20; ++i) {
        ea->update(1);
    }
    ea->update(2);
    ea->update(3);
    EXPECT_EQ(ea->getTotalValue(), 23); // 20 * 1 + 2 + 3
}

// Test 6: Verify empty state
TEST_F(ExpertActivationTest, EmptyState) { EXPECT_EQ(ea->getTotalValue(), 0); }

// Test fixture for ClusterActivation
class ClusterActivationTest : public ::testing::Test {
  protected:
    int old_activation_quiesce;
    Tensor npu_count;

    void SetUp() override {
        old_activation_quiesce = global_omni_config.activation_quiesce;
        global_omni_config.activation_quiesce = 0;
        set_ut_memcpy_fun();
        set_ut_memset_fun();
        set_ut_malloc_fun();
    }

    void TearDown() override {
        global_omni_config.activation_quiesce = old_activation_quiesce;
        unset_ut_memcpy_fun();
        unset_ut_memset_fun();
        unset_ut_malloc_fun();
        if (npu_count.get_data_ptr()) {
            free(npu_count.get_data_ptr());
        }
    }

    Tensor CreateTensor(size_t num_layers, size_t num_experts,
                        std::string name = "test_tensor") {
        size_t element_size = sizeof(int64_t);
        size_t size = num_layers * num_experts * element_size;
        size_t length = num_layers * num_experts;
        void *data_ptr = malloc(size);
        memset(data_ptr, 0, size);
        return Tensor(data_ptr, length, element_size, name);
    }
};

// Test case: Default constructor
TEST_F(ClusterActivationTest, DefaultConstructor) {
    // TODO: Reserved interface for ClusterActivation class unit tests
}