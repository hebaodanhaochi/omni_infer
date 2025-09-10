// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "placement_mapping.h"
#include "tensor.h"
#include <cstdint>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <unordered_set>
#include <vector>

// Test fixture after fusion, supporting simple placement patterns
class PlacementMappingTest : public ::testing::Test {
  protected:
    // Test parameters (simple mode, fused from test_placement_mapping.cpp)
    const int rank_ = 0;
    const int world_size_ = 2;
    const int num_layers_ = 1;
    const int num_experts_ = 4;
    const int num_deploy_experts_per_rank_ = 3; // 2 experts + 1 redundant slot
    const int num_deploy_experts_ = num_deploy_experts_per_rank_ * world_size_;
    const int num_devices_per_host_ = 2;
    const int max_redundant_per_expert_ = 2;
    const std::string pattern_filename_ =
        "./test_data/test_placement_pattern_simple.txt";

    PlacementMapping *pm_ = nullptr;
    void *selector_ptr_hbm_ = nullptr;

    void SetUp() override {
        aclInit(nullptr);
        aclrtContext context;
        aclrtCreateContext(&context, 0);
        aclrtSetCurrentContext(context);

        std::ofstream pattern_file(pattern_filename_);
        pattern_file << world_size_ << " " << num_layers_ << " " << num_experts_
                     << std::endl;
        pattern_file << "1 1 0 0" << std::endl; // Rank 0: experts 0, 1
        pattern_file << "0 0 1 1" << std::endl; // Rank 1: experts 2, 3
        pattern_file.close();

        size_t selector_len = num_layers_ * num_experts_;
        aclrtMalloc(&selector_ptr_hbm_, selector_len * sizeof(int32_t),
                    ACL_MEM_MALLOC_HUGE_FIRST);

        pm_ = new PlacementMapping(
            pattern_filename_, rank_, num_devices_per_host_,
            max_redundant_per_expert_, num_deploy_experts_, 0, {},
            (size_t)selector_ptr_hbm_);
    }

    void TearDown() override {
        delete pm_;
        aclrtFree(selector_ptr_hbm_);
        remove(pattern_filename_.c_str());
        aclrtResetDevice(0);
        aclFinalize();
    }
};

// Test constructor and basic getters (fused from test_placement_mapping.cpp)
TEST_F(PlacementMappingTest, ConstructorAndBasicGetters) {
    ASSERT_NE(pm_, nullptr);
    EXPECT_EQ(pm_->get_rank(), rank_);
    EXPECT_EQ(pm_->get_world_size(), world_size_);
    EXPECT_EQ(pm_->get_num_layers(), num_layers_);
    EXPECT_EQ(pm_->get_num_experts(), num_experts_);
    EXPECT_EQ(pm_->get_num_deploy_experts(), num_deploy_experts_);
    EXPECT_EQ(pm_->get_num_devices_per_host(), num_devices_per_host_);
}

// Test get_position_expert_id (fused from test_placement_mapping.cpp)
TEST_F(PlacementMappingTest, GetPositionExpertId) {
    // Rank 0 (positions 0,1,2): experts 0,1,-1
    // Rank 1 (positions 3,4,5): experts 2,3,-1
    EXPECT_EQ(pm_->get_position_expert_id(0, 0), 0);
    EXPECT_EQ(pm_->get_position_expert_id(0, 1), 1);
    EXPECT_EQ(pm_->get_position_expert_id(0, 2), -1);
    EXPECT_EQ(pm_->get_position_expert_id(0, 3), 2);
    EXPECT_EQ(pm_->get_position_expert_id(0, 4), 3);
    EXPECT_EQ(pm_->get_position_expert_id(0, 5), -1);
}

// Test mapping completeness (fused from test_placement_mapping.cpp)
TEST_F(PlacementMappingTest, MappingCompleteness) {
    std::unordered_set<int32_t> seen_experts;
    for (int pos = 0; pos < num_deploy_experts_; ++pos) {
        int32_t expert_id = pm_->get_position_expert_id(0, pos);
        if (expert_id != -1) {
            seen_experts.insert(expert_id);
        }
    }
    EXPECT_EQ(seen_experts.size(), num_experts_)
        << "Not all experts were found in the mapping.";
}

// Test get_redundant_count (fused from test_placement_mapping.cpp)
TEST_F(PlacementMappingTest, GetRedundantCount) {
    for (int expert_id = 0; expert_id < num_experts_; ++expert_id) {
        EXPECT_EQ(pm_->get_redundant_count(0, expert_id), 1);
    }
}

// Test invalid input handling (fused from test_placement_mapping.cpp)
TEST_F(PlacementMappingTest, InvalidInputHandling) {
    EXPECT_THROW(pm_->get_position_expert_id(-1, 0), std::out_of_range);
    EXPECT_THROW(pm_->get_position_expert_id(num_layers_, 0),
                 std::out_of_range);
    EXPECT_THROW(pm_->get_position_expert_id(0, -1), std::out_of_range);
    EXPECT_THROW(pm_->get_position_expert_id(0, num_deploy_experts_),
                 std::out_of_range);

    EXPECT_THROW(pm_->get_redundant_count(-1, 0), std::out_of_range);
    EXPECT_THROW(pm_->get_redundant_count(num_layers_, 0), std::out_of_range);
    EXPECT_THROW(pm_->get_redundant_count(0, -1), std::out_of_range);
    EXPECT_THROW(pm_->get_redundant_count(0, num_experts_), std::out_of_range);
}

// Test update_selector (fused from test_placement_mapping.cpp)
TEST_F(PlacementMappingTest, UpdateSelector) {
    std::vector<bool> all_layers_update(num_layers_, true);
    pm_->update_selector(all_layers_update);

    size_t selector_len = num_layers_ * num_experts_;
    std::vector<int32_t> selector_host(selector_len);
    aclrtMemcpy(selector_host.data(), selector_len * sizeof(int32_t),
                pm_->get_selector().get_data_ptr(),
                selector_len * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);

    EXPECT_EQ(selector_host[0], 0); // Expert 0 -> Pos 0
    EXPECT_EQ(selector_host[1], 1); // Expert 1 -> Pos 1
    EXPECT_EQ(selector_host[2], 3); // Expert 2 -> Pos 3
    EXPECT_EQ(selector_host[3], 4); // Expert 3 -> Pos 4
}

// Test init_selector (updated to verify values after update_selector, not all
// zeros)
TEST_F(PlacementMappingTest, InitSelector) {
    // Assume selector_ptr is allocated
    pm_->init_selector((size_t)selector_ptr_hbm_);
    auto selector = pm_->get_selector();
    EXPECT_EQ(selector.get_length(), num_layers_ * num_experts_);
    // Verify actual values (since init_selector calls update_selector)
    std::vector<int32_t> selector_host(num_layers_ * num_experts_);
    aclrtMemcpy(selector_host.data(), selector_host.size() * sizeof(int32_t),
                selector.get_data_ptr(), selector_host.size() * sizeof(int32_t),
                ACL_MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(selector_host[0], 0); // Expert 0 -> Pos 0
    EXPECT_EQ(selector_host[1], 1); // Expert 1 -> Pos 1
    EXPECT_EQ(selector_host[2], 3); // Expert 2 -> Pos 3
    EXPECT_EQ(selector_host[3], 4); // Expert 3 -> Pos 4
}

// update_selector_layer
TEST_F(PlacementMappingTest, UpdateSelectorLayer) {
    std::vector<int> finish_table(num_experts_, 0);
    std::vector<std::vector<int32_t>> same_host_candidates(num_experts_);
    std::vector<std::vector<int32_t>> distant_candidates(num_experts_);
    pm_->update_selector_layer(0, finish_table, same_host_candidates,
                               distant_candidates);

    // Verify finish_table update (e.g., for experts with redundancy=1, should
    // be true)
    EXPECT_FALSE(finish_table[0]); // Expert 0
    EXPECT_FALSE(finish_table[1]);
}

// checkPositionIsConsistency
TEST_F(PlacementMappingTest, CheckPositionIsConsistency) {
    EXPECT_TRUE(pm_->checkPositionIsConsistency(0, 0, 0));  // Correct
    EXPECT_FALSE(pm_->checkPositionIsConsistency(0, 0, 1)); // Incorrect
}

// checkUpdateIsValied
TEST_F(PlacementMappingTest, CheckUpdateIsValied) {
    EXPECT_TRUE(pm_->checkUpdateIsValied(0, 0, 1));  // Increase redundancy
    EXPECT_TRUE(pm_->checkUpdateIsValied(0, 0, -2)); // Decrease redundancy
    EXPECT_THROW(pm_->checkUpdateIsValied(0, -1, 1),
                 std::runtime_error); // Invalid expert_id
}

// complex placement pattern (fused from test_placement_mapping.cpp's complex
// fixture)
class PlacementMappingComplexTest : public PlacementMappingTest {
  protected:
    const std::string pattern_filename_ =
        "./test_data/test_placement_pattern_complex.txt";

    void SetUp() override {
        aclInit(nullptr);
        aclrtContext context;
        aclrtCreateContext(&context, 0);
        aclrtSetCurrentContext(context);

        std::ofstream pattern_file(pattern_filename_);
        pattern_file << world_size_ << " " << num_layers_ << " " << num_experts_
                     << std::endl;
        pattern_file << "1 1 1 0" << std::endl; // Layer 0 Rank 0
        pattern_file << "0 1 1 1" << std::endl; // Layer 0 Rank 1
        pattern_file.close();

        size_t selector_len = num_layers_ * num_experts_;
        aclrtMalloc(&selector_ptr_hbm_, selector_len * sizeof(int32_t),
                    ACL_MEM_MALLOC_HUGE_FIRST);

        pm_ = new PlacementMapping(
            pattern_filename_, rank_, num_devices_per_host_,
            max_redundant_per_expert_, num_deploy_experts_, 0, {},
            (size_t)selector_ptr_hbm_);
    }

    void TearDown() override {
        delete pm_;
        aclrtFree(selector_ptr_hbm_);
        remove(pattern_filename_.c_str()); // Delete the complex pattern file
        aclrtResetDevice(0);
        aclFinalize();
    }
};

TEST_F(PlacementMappingComplexTest, GetRedundantCountComplex) {
    EXPECT_EQ(pm_->get_redundant_count(0, 0), 1);
    EXPECT_EQ(pm_->get_redundant_count(0, 1), 2);
    EXPECT_EQ(pm_->get_redundant_count(0, 2), 2);
    EXPECT_EQ(pm_->get_redundant_count(0, 3), 1);
}

// New fixture for redundancy tests (based on
// test_expert_mapping_per_redundancy.cpp)
class PlacementMappingRedundancyTest : public ::testing::Test {
  protected:
    const int rank_ = 0;
    const int world_size_ = 2;
    const int num_layers_ = 2;
    const int num_experts_ = 4;
    const int num_deploy_experts_per_rank_ = 4; // Support redundant slots
    const int num_deploy_experts_ = num_deploy_experts_per_rank_ * world_size_;
    const int num_devices_per_host_ = 8;
    const int max_redundant_per_expert_ = 2;
    const std::string pattern_filename_ =
        "./test_data/test_placement_pattern_redundancy.txt";

    PlacementMapping *pm_ = nullptr;
    void *selector_ptr_hbm_ = nullptr;

    void SetUp() override {
        aclInit(nullptr);
        aclrtContext context;
        aclrtCreateContext(&context, 0);
        aclrtSetCurrentContext(context);

        std::ofstream pattern_file(pattern_filename_);
        pattern_file << world_size_ << " " << num_layers_ << " " << num_experts_
                     << std::endl;
        // Rank 0 Layer 0: 1 0 1 1 (experts 0,2,3)
        pattern_file << "1 0 1 1" << std::endl;
        // Rank 0 Layer 1: 0 1 1 1 (experts 1,2,3)
        pattern_file << "0 1 1 1" << std::endl;
        // Rank 1 Layer 0: 0 1 1 1 (experts 1,2,3)
        pattern_file << "0 1 1 1" << std::endl;
        // Rank 1 Layer 1: 1 0 1 1 (experts 0,2,3)
        pattern_file << "1 0 1 1" << std::endl;
        pattern_file.close();

        size_t selector_len = num_layers_ * num_experts_;
        aclrtMalloc(&selector_ptr_hbm_, selector_len * sizeof(int32_t),
                    ACL_MEM_MALLOC_HUGE_FIRST);

        pm_ = new PlacementMapping(
            pattern_filename_, rank_, num_devices_per_host_,
            max_redundant_per_expert_, num_deploy_experts_, 0, {},
            (size_t)selector_ptr_hbm_);
    }

    void TearDown() override {
        delete pm_;
        aclrtFree(selector_ptr_hbm_);
        remove(pattern_filename_.c_str());
        aclrtResetDevice(0);
        aclFinalize();
    }
};

// Test redundancy mapping construction (fused from
// test_expert_mapping_per_redundancy.cpp and updated for current interface)
TEST_F(PlacementMappingRedundancyTest,
       ConstructPerRedundancyEpidMappingToPosition) {
    // Verify pos_to_ep (internal mapping)
    auto mapping = pm_->get_global_deployed_position_to_logistics_id_mapping();
    EXPECT_EQ(mapping.size(), num_layers_ * num_deploy_experts_);

    // Layer 0 verification
    EXPECT_EQ(pm_->get_position_expert_id(0, 0), 0);
    EXPECT_EQ(pm_->get_position_expert_id(0, 1), 2);
    EXPECT_EQ(pm_->get_position_expert_id(0, 2), 3);
    EXPECT_EQ(pm_->get_position_expert_id(0, 3), -1);
    EXPECT_EQ(pm_->get_position_expert_id(0, 4), 1);
    EXPECT_EQ(pm_->get_position_expert_id(0, 5), 2);
    EXPECT_EQ(pm_->get_position_expert_id(0, 6), 3);
    EXPECT_EQ(pm_->get_position_expert_id(0, 7), -1);

    // Layer 1 verification
    EXPECT_EQ(pm_->get_position_expert_id(1, 0), 1);
    EXPECT_EQ(pm_->get_position_expert_id(1, 1), 2);
    EXPECT_EQ(pm_->get_position_expert_id(1, 2), 3);
    EXPECT_EQ(pm_->get_position_expert_id(1, 3), -1);
    EXPECT_EQ(pm_->get_position_expert_id(1, 4), 0);
    EXPECT_EQ(pm_->get_position_expert_id(1, 5), 2);
    EXPECT_EQ(pm_->get_position_expert_id(1, 6), 3);
    EXPECT_EQ(pm_->get_position_expert_id(1, 7), -1);

    // Verify redundancy counts
    EXPECT_EQ(pm_->get_redundant_count(0, 0), 1);
    EXPECT_EQ(pm_->get_redundant_count(0, 1), 1);
    EXPECT_EQ(pm_->get_redundant_count(0, 2), 2);
    EXPECT_EQ(pm_->get_redundant_count(0, 3), 2);

    EXPECT_EQ(pm_->get_redundant_count(1, 0), 1);
    EXPECT_EQ(pm_->get_redundant_count(1, 1), 1);
    EXPECT_EQ(pm_->get_redundant_count(1, 2), 2);
    EXPECT_EQ(pm_->get_redundant_count(1, 3), 2);
}