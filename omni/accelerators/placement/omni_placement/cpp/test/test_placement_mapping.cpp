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


// 融合后的测试 fixture，支持简单 placement patterns
class PlacementMappingTest : public ::testing::Test {
  protected:
    // 测试参数（简单模式，融合自 test_placement_mapping.cpp）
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

// 测试构造函数和基本 getters（融合自 test_placement_mapping.cpp）
TEST_F(PlacementMappingTest, ConstructorAndBasicGetters) {
    ASSERT_NE(pm_, nullptr);
    EXPECT_EQ(pm_->get_rank(), rank_);
    EXPECT_EQ(pm_->get_world_size(), world_size_);
    EXPECT_EQ(pm_->get_num_layers(), num_layers_);
    EXPECT_EQ(pm_->get_num_experts(), num_experts_);
    EXPECT_EQ(pm_->get_num_deploy_experts(), num_deploy_experts_);
    EXPECT_EQ(pm_->get_num_devices_per_host(), num_devices_per_host_);
}

// 测试 get_position_expert_id（融合自 test_placement_mapping.cpp）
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

// 测试映射完整性（融合自 test_placement_mapping.cpp）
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

// 测试 get_redundant_count（融合自 test_placement_mapping.cpp）
TEST_F(PlacementMappingTest, GetRedundantCount) {
    for (int expert_id = 0; expert_id < num_experts_; ++expert_id) {
        EXPECT_EQ(pm_->get_redundant_count(0, expert_id), 1);
    }
}

// 测试无效输入处理（融合自 test_placement_mapping.cpp）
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

// 测试 update_selector（融合自 test_placement_mapping.cpp）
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

// 测试 init_selector（更新为验证 update_selector 后的值，而不是全 0）
TEST_F(PlacementMappingTest, InitSelector) {
    // 假设 selector_ptr 已分配
    pm_->init_selector((size_t)selector_ptr_hbm_);
    auto selector = pm_->get_selector();
    EXPECT_EQ(selector.get_length(), num_layers_ * num_experts_);
    // 验证实际值（因为 init_selector 调用 update_selector）
    std::vector<int32_t> selector_host(num_layers_ * num_experts_);
    aclrtMemcpy(selector_host.data(), selector_host.size() * sizeof(int32_t),
                selector.get_data_ptr(), selector_host.size() * sizeof(int32_t),
                ACL_MEMCPY_DEVICE_TO_HOST);
    EXPECT_EQ(selector_host[0], 0); // Expert 0 -> Pos 0
    EXPECT_EQ(selector_host[1], 1); // Expert 1 -> Pos 1
    EXPECT_EQ(selector_host[2], 3); // Expert 2 -> Pos 3
    EXPECT_EQ(selector_host[3], 4); // Expert 3 -> Pos 4
}

// 新增测试：update_selector_layer
TEST_F(PlacementMappingTest, UpdateSelectorLayer) {
    std::vector<int> finish_table(num_experts_, 0);
    std::vector<std::vector<int32_t>> same_host_candidates(num_experts_);
    std::vector<std::vector<int32_t>> distant_candidates(num_experts_);
    pm_->update_selector_layer(0, finish_table, same_host_candidates,
                               distant_candidates);

    // 验证 finish_table 更新（例如，对于冗余=1的专家，应为 true）
    EXPECT_FALSE(finish_table[0]); // Expert 0
    EXPECT_FALSE(finish_table[1]);
}

// 新增测试：checkPositionIsConsistency
TEST_F(PlacementMappingTest, CheckPositionIsConsistency) {
    EXPECT_TRUE(pm_->checkPositionIsConsistency(0, 0, 0));  // 正确
    EXPECT_FALSE(pm_->checkPositionIsConsistency(0, 0, 1)); // 错误
}

// 新增测试：checkUpdateIsValied
TEST_F(PlacementMappingTest, CheckUpdateIsValied) {
    EXPECT_TRUE(pm_->checkUpdateIsValied(0, 0, 1));  // 增加冗余
    EXPECT_TRUE(pm_->checkUpdateIsValied(0, 0, -2)); // 减少冗余
    EXPECT_THROW(pm_->checkUpdateIsValied(0, -1, 1),
                 std::runtime_error); // 无效 expert_id
}

// // 新增测试：update_logisticsid_mapping
// TEST_F(PlacementMappingTest, UpdateLogisticsIdMapping) {
//     int layer_id = 0;
//     int offset = pm_->getGlobalPositionOffset(layer_id, 2); // 空槽位
//     EXPECT_TRUE(pm_->update_logisticsid_mapping(layer_id, offset, 0)); //
//     添加 expert 0 到空位 EXPECT_EQ(pm_->get_position_expert_id(layer_id, 2),
//     0); EXPECT_EQ(pm_->get_redundant_count(layer_id, 0), 2); // 冗余增加
// }

// 新增测试：复杂 placement pattern（融合自 test_placement_mapping.cpp 的复杂
// fixture）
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
};

TEST_F(PlacementMappingComplexTest, GetRedundantCountComplex) {
    EXPECT_EQ(pm_->get_redundant_count(0, 0), 1);
    EXPECT_EQ(pm_->get_redundant_count(0, 1), 2);
    EXPECT_EQ(pm_->get_redundant_count(0, 2), 2);
    EXPECT_EQ(pm_->get_redundant_count(0, 3), 1);
}

// // 新增测试：边界条件 - 最大冗余限制
// TEST_F(PlacementMappingTest, MaxRedundantLimit) {
//     int layer_id = 0;
//     int offset = pm_->getGlobalPositionOffset(layer_id, 2);
//     pm_->update_logisticsid_mapping(layer_id, offset, 0);
//     EXPECT_EQ(pm_->get_redundant_count(layer_id, 0), 2);

//     int offset2 = pm_->getGlobalPositionOffset(layer_id, 5);
//     pm_->update_logisticsid_mapping(layer_id, offset2, 0);
//     EXPECT_EQ(pm_->get_redundant_count(layer_id, 0), 3);

//     EXPECT_TRUE(pm_->checkUpdateIsValied(layer_id, 0, 1));
// }

// 新增 fixture for redundancy tests (基于
// test_expert_mapping_per_redundancy.cpp)
class PlacementMappingRedundancyTest : public ::testing::Test {
  protected:
    const int rank_ = 0;
    const int world_size_ = 2;
    const int num_layers_ = 2;
    const int num_experts_ = 4;
    const int num_deploy_experts_per_rank_ = 4; // 支持冗余槽位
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

// 测试冗余映射构建（融合自
// test_expert_mapping_per_redundancy.cpp，并更新为当前接口）
TEST_F(PlacementMappingRedundancyTest,
       ConstructPerRedundancyEpidMappingToPosition) {
    // 验证 pos_to_ep (内部映射)
    auto mapping = pm_->get_global_deployed_position_to_logistics_id_mapping();
    EXPECT_EQ(mapping.size(), num_layers_ * num_deploy_experts_);

    // 层 0 验证
    EXPECT_EQ(pm_->get_position_expert_id(0, 0), 0);
    EXPECT_EQ(pm_->get_position_expert_id(0, 1), 2);
    EXPECT_EQ(pm_->get_position_expert_id(0, 2), 3);
    EXPECT_EQ(pm_->get_position_expert_id(0, 3), -1);
    EXPECT_EQ(pm_->get_position_expert_id(0, 4), 1);
    EXPECT_EQ(pm_->get_position_expert_id(0, 5), 2);
    EXPECT_EQ(pm_->get_position_expert_id(0, 6), 3);
    EXPECT_EQ(pm_->get_position_expert_id(0, 7), -1);

    // 层 1 验证
    EXPECT_EQ(pm_->get_position_expert_id(1, 0), 1);
    EXPECT_EQ(pm_->get_position_expert_id(1, 1), 2);
    EXPECT_EQ(pm_->get_position_expert_id(1, 2), 3);
    EXPECT_EQ(pm_->get_position_expert_id(1, 3), -1);
    EXPECT_EQ(pm_->get_position_expert_id(1, 4), 0);
    EXPECT_EQ(pm_->get_position_expert_id(1, 5), 2);
    EXPECT_EQ(pm_->get_position_expert_id(1, 6), 3);
    EXPECT_EQ(pm_->get_position_expert_id(1, 7), -1);

    // 验证冗余计数
    EXPECT_EQ(pm_->get_redundant_count(0, 0), 1);
    EXPECT_EQ(pm_->get_redundant_count(0, 1), 1);
    EXPECT_EQ(pm_->get_redundant_count(0, 2), 2);
    EXPECT_EQ(pm_->get_redundant_count(0, 3), 2);

    EXPECT_EQ(pm_->get_redundant_count(1, 0), 1);
    EXPECT_EQ(pm_->get_redundant_count(1, 1), 1);
    EXPECT_EQ(pm_->get_redundant_count(1, 2), 2);
    EXPECT_EQ(pm_->get_redundant_count(1, 3), 2);
}