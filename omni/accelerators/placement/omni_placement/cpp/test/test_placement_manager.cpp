// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "expert_activation.h"
#include "placement_manager.h"

#include <cstdint>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "hccl/hccl.h"
#include "hccl/hccl_types.h"

#include <fstream>
#include <memory>
#include <thread>

extern uint32_t g_mock_rank;
extern uint32_t g_mock_world_size;

class MockMoEWeights : public MoEWeights {
  public:
    MockMoEWeights(size_t num_experts) : MoEWeights(num_experts) {}
    MOCK_METHOD0(is_shm_weights_ok, bool());
    MOCK_METHOD3(placement, void(int, int, int));
    MOCK_METHOD0(isHbmInitialized, bool());
    MOCK_METHOD0(isShmInitialized, bool());
    MOCK_METHOD0(get_expert_size, size_t());
    MOCK_METHOD7(replacement, void(Distribution *, size_t, size_t, size_t,
                                   size_t, size_t, void *));
};

class MockPlacementOptimizer {
  public:
    MOCK_METHOD0(optimize, std::vector<ChangeInstruction>());
};

// This helper function is only used within this file, which is fine.
void CreatePatternFile(const std::string &filename, int ws, int nl, int ne,
                       const std::vector<std::string> &patterns) {
    std::ofstream pattern_file(filename);
    if (!pattern_file.is_open()) {
        throw std::runtime_error("Failed to create test pattern file: " +
                                 filename);
    }
    pattern_file << ws << " " << nl << " " << ne << std::endl;
    for (const auto &line : patterns) {
        pattern_file << line << std::endl;
    }
    pattern_file.close();
}

class PlacementTest : public ::testing::Test {
  protected:
    void SetUp() override {
        // These calls are safe because test_distribution.cpp has already mocked
        // them.
        aclInit(NULL);
        aclrtSetDevice(0);
        aclrtContext context;
        aclrtCreateContext(&context, 0);
        aclrtSetCurrentContext(context);

        // Set the desired rank and world_size for this specific test case.
        rank = 0;
        world_size = 2;

        g_mock_rank = rank;
        g_mock_world_size = world_size;

        num_layers = 1;
        num_expert = 4;
        num_device_per_host = 2;
        max_redundant_per_expert = 2;

        int num_experts_per_rank = num_expert / world_size;
        int redundant_slots_per_rank = 1;
        int num_deploy_experts_per_rank =
            num_experts_per_rank + redundant_slots_per_rank;
        num_deploy_experts = num_deploy_experts_per_rank * world_size;

        experts_per_layer = num_expert;
        pattern_filename = "./temp_placement_pattern_for_manager.txt";

        CreatePatternFile(pattern_filename, world_size, num_layers, num_expert,
                          {"1 1 0 0", "0 0 1 1"});

        size_t length = num_layers * experts_per_layer;
        size_t element_size = sizeof(int64_t);
        size_t size = length * element_size;
        ASSERT_EQ(aclrtMalloc(&t_data_ptr, size, ACL_MEM_MALLOC_HUGE_FIRST),
                  ACL_ERROR_NONE);
        t = Tensor(t_data_ptr, length, element_size, "activation_tensor");

        size_t selector_len =
            num_layers * max_redundant_per_expert * num_expert;
        ASSERT_EQ(aclrtMalloc(&selector_ptr_hbm, selector_len * sizeof(int32_t),
                              ACL_MEM_MALLOC_HUGE_FIRST),
                  ACL_ERROR_NONE);

        size_t redundant_nums_len = num_layers * num_expert;
        ASSERT_EQ(aclrtMalloc(&redundant_nums_ptr_hbm,
                              redundant_nums_len * sizeof(int32_t),
                              ACL_MEM_MALLOC_HUGE_FIRST),
                  ACL_ERROR_NONE);

        activations_ =
            new ClusterActivation(t, 1000, num_layers, experts_per_layer, 10,
                                  world_size, world_size, rank);

        placement_mapping_ = new PlacementMapping(
            pattern_filename, rank, num_device_per_host,
            max_redundant_per_expert, num_deploy_experts, 0, {},
            (size_t)selector_ptr_hbm, false, (size_t)redundant_nums_ptr_hbm);

        memset(dummy_root_info, 0, HCCL_ROOT_INFO_BYTES);
    }

    void TearDown() override {
        delete activations_;
        delete placement_mapping_;
        remove(pattern_filename.c_str());
        // Calls like aclrtFree will be handled by the mock functions.
        aclrtFree(t_data_ptr);
        aclrtFree(selector_ptr_hbm);
        aclrtFree(redundant_nums_ptr_hbm);
        aclrtResetDevice(0);
        aclFinalize();
    }

    int rank, world_size, num_layers, num_expert, num_device_per_host,
        num_deploy_experts, experts_per_layer, max_redundant_per_expert;
    std::string pattern_filename;
    void *t_data_ptr = nullptr;
    Tensor t;
    void *selector_ptr_hbm = nullptr;
    void *redundant_nums_ptr_hbm = nullptr;
    ClusterActivation *activations_ = nullptr;
    PlacementMapping *placement_mapping_ = nullptr;
    char dummy_root_info[HCCL_ROOT_INFO_BYTES];
};

TEST_F(PlacementTest, ConstructorNormalCase) {
    // This constructor calls HCCL functions, which are now provided by the mock
    // versions in test_distribution.cpp.
    Placement placement(rank, world_size, world_size, num_device_per_host,
                        activations_, placement_mapping_, dummy_root_info,
                        false);
    aclrtStream stream;
    aclrtCreateStream(&stream);

    placement.get_distribution()->set_stream(stream);

    // Verify the logic is correct.
    EXPECT_EQ(placement.get_rank(), rank);
    EXPECT_EQ(placement.get_world_size(), world_size);
}