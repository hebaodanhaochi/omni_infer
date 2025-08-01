// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "dynamic_eplb_greedy.h"
#include <algorithm>
#include <gtest/gtest.h>
#include <numeric>
#include <stdexcept>
#include <vector>

// 基础 Fixture 类，包含公共逻辑
class BaseGreedyExpertLoadBalancerTest : public ::testing::Test {
  protected:
    GreedyExpertLoadBalancer *balancer_ = nullptr;

    virtual void SetUp() override = 0; // 由子类实现
    void TearDown() override { delete balancer_; }

    // 辅助函数：生成 placement 和 activations 数据
    virtual std::vector<int> GenerateSimplePlacement() = 0;
    std::vector<int64_t> GenerateBalancedActivations(int num_deploy_experts) {
        std::vector<int64_t> activations(num_layers_ * num_deploy_experts, 0);
        for (int layer = 0; layer < num_layers_; ++layer) {
            int offset = layer * num_deploy_experts;
            for (int i = 0; i < num_deploy_experts; ++i) {
                int pos = offset + i;
                activations[pos] = 50;
            }
        }
        return activations;
    }

    std::vector<int64_t> GenerateImbalancedActivations(int num_deploy_experts) {
        std::vector<int64_t> activations(num_layers_ * num_deploy_experts, 0);
        for (int layer = 0; layer < num_layers_; ++layer) {
            int offset = layer * num_deploy_experts;
            activations[offset + 0] = 1000; // Expert 0 (hot)
            for (int i = 1; i < num_deploy_experts; ++i) {
                activations[offset + i] = 50;
            }
        }
        return activations;
    }

    // 测试参数，由子类设置
    int rank_;
    int world_size_;
    int num_layers_;
    int num_experts_;
    int num_deploy_experts_per_rank_;
    int num_deploy_experts_;
    int expert_redundant_limit_;
};

// Fixture 类：num_deploy_experts_per_rank_ = 3
class GreedyExpertLoadBalancerTestWithRedundantSlot
    : public BaseGreedyExpertLoadBalancerTest {
  protected:
    void SetUp() override {
        rank_ = 1;
        world_size_ = 2;
        num_layers_ = 2;
        num_experts_ = 4;
        num_deploy_experts_per_rank_ = 3; // 2 experts + 1 redundant slot
        num_deploy_experts_ = num_deploy_experts_per_rank_ * world_size_;
        expert_redundant_limit_ = 2;

        balancer_ = new GreedyExpertLoadBalancer(
            num_layers_, world_size_, num_experts_, num_deploy_experts_,
            expert_redundant_limit_, rank_);
    }

    std::vector<int> GenerateSimplePlacement() override {
        // Rank 0: pos 0 (expert 0), pos 1 (expert 1), pos 2 (empty, -1)
        // Rank 1: pos 3 (expert 2), pos 4 (expert 3), pos 5 (empty, -1)
        std::vector<int> placement(num_layers_ * num_deploy_experts_, -1);
        for (int layer = 0; layer < num_layers_; ++layer) {
            int offset = layer * num_deploy_experts_;
            placement[offset + 0] = 0; // Rank 0, expert 0
            placement[offset + 1] = 1; // Rank 0, expert 1
            placement[offset + 3] = 2; // Rank 1, expert 2
            placement[offset + 4] = 3; // Rank 1, expert 3
        }
        return placement;
    }
};

// Fixture 类：num_deploy_experts_per_rank_ = 2
class GreedyExpertLoadBalancerTestNoRedundantSlot
    : public BaseGreedyExpertLoadBalancerTest {
  protected:
    void SetUp() override {
        rank_ = 1;
        world_size_ = 2;
        num_layers_ = 2;
        num_experts_ = 4;
        num_deploy_experts_per_rank_ = 2; // 2 experts, no redundant slot
        num_deploy_experts_ = num_deploy_experts_per_rank_ * world_size_;
        expert_redundant_limit_ = 2;

        balancer_ = new GreedyExpertLoadBalancer(
            num_layers_, world_size_, num_experts_, num_deploy_experts_,
            expert_redundant_limit_, rank_);
    }

    std::vector<int> GenerateSimplePlacement() override {
        // Rank 0: pos 0 (expert 0), pos 1 (expert 1)
        // Rank 1: pos 2 (expert 2), pos 3 (expert 3)
        std::vector<int> placement(num_layers_ * num_deploy_experts_, -1);
        for (int layer = 0; layer < num_layers_; ++layer) {
            int offset = layer * num_deploy_experts_;
            placement[offset + 0] = 0; // Rank 0, expert 0
            placement[offset + 1] = 1; // Rank 0, expert 1
            placement[offset + 2] = 2; // Rank 1, expert 2
            placement[offset + 3] = 3; // Rank 1, expert 3
        }
        return placement;
    }
};

// 测试用例：均衡负载（带冗余槽位）
TEST_F(GreedyExpertLoadBalancerTestWithRedundantSlot, OptimizeBalancedLoad) {
    auto placement = GenerateSimplePlacement();
    auto activations = GenerateBalancedActivations(num_deploy_experts_);
    auto instructions =
        balancer_->optimize_and_generate_instructions(placement, activations);
    EXPECT_TRUE(instructions.empty())
        << "No instructions should be generated for balanced load.";
}

// 测试用例：不均衡负载（带冗余槽位，ADD 指令）
TEST_F(GreedyExpertLoadBalancerTestWithRedundantSlot,
       OptimizeImbalancedLoadAdd) {
    auto placement = GenerateSimplePlacement();
    auto activations = GenerateImbalancedActivations(num_deploy_experts_);
    auto instructions =
        balancer_->optimize_and_generate_instructions(placement, activations);

    ASSERT_EQ(instructions.size(), 2); // 每层一个指令
    for (const auto &instr : instructions) {
        EXPECT_EQ(instr.type, OperationType::ADD);
        EXPECT_EQ(instr.source_expert_id, 0);  // Hot expert
        EXPECT_EQ(instr.target_expert_id, -1); // 目标为空槽位
        EXPECT_TRUE(instr.target_global_position == 2 ||
                    instr.target_global_position == 5 ||
                    instr.target_global_position == 8 ||
                    instr.target_global_position == 11); // 空槽位
    }
}

// 测试用例：均衡负载（无冗余槽位）
TEST_F(GreedyExpertLoadBalancerTestNoRedundantSlot, OptimizeBalancedLoad) {
    auto placement = GenerateSimplePlacement();
    auto activations = GenerateBalancedActivations(num_deploy_experts_);
    auto instructions =
        balancer_->optimize_and_generate_instructions(placement, activations);
    EXPECT_TRUE(instructions.empty())
        << "No instructions should be generated for balanced load.";
}

// 测试用例：SWAP 指令（无冗余槽位）
TEST_F(GreedyExpertLoadBalancerTestNoRedundantSlot, OptimizeSwap) {
    std::vector<int> placement = GenerateSimplePlacement();
    std::vector<int64_t> activations(num_layers_ * num_deploy_experts_, 0);
    for (int layer = 0; layer < num_layers_; ++layer) {
        int offset = layer * num_deploy_experts_;
        activations[offset + 0] = 1000; // Expert 0
        activations[offset + 1] = 150;  // Expert 1
        activations[offset + 2] = 50;   // Expert 2
        activations[offset + 3] = 50;   // Expert 3
    }
    auto instructions =
        balancer_->optimize_and_generate_instructions(placement, activations);

    EXPECT_FALSE(instructions.empty());
    bool found_swap = false;
    for (const auto &instr : instructions) {
        if (instr.type == OperationType::SWAP) {
            found_swap = true;
            EXPECT_EQ(instr.source_expert_id, 0); // Hot expert
            EXPECT_TRUE(instr.target_expert_id == 2 ||
                        instr.target_expert_id == 3); // Cold expert
        }
    }
    EXPECT_TRUE(found_swap) << "Expected at least one SWAP instruction.";
}

// 测试用例：不均衡负载（带冗余槽位，ADD2 指令）
TEST_F(GreedyExpertLoadBalancerTestWithRedundantSlot,
       OptimizeImbalancedLoadADD2) {
    std::vector<int> placement(num_layers_ * num_deploy_experts_, -1);
    for (int layer = 0; layer < num_layers_; ++layer) {
        int offset = layer * num_deploy_experts_;
        placement[offset + 0] = 0;  // Rank 0, expert 0
        placement[offset + 1] = 1;  // Rank 0, expert 1
        placement[offset + 2] = 0;  // Rank 0, expert 0 (redundant)
        placement[offset + 3] = 2;  // Rank 1, expert 2
        placement[offset + 4] = 3;  // Rank 1, expert 3
        placement[offset + 5] = -1; // Rank 1, empty slot
    }
    auto activations = GenerateImbalancedActivations(num_deploy_experts_);
    auto instructions =
        balancer_->optimize_and_generate_instructions(placement, activations);

    // 预期：每个层生成两个指令
    // 第一个指令：REMOVE，移除 Rank 0 上 expert 0 的冗余（position 2）
    // 第二个指令：ADD，将 expert 0 添加到 Rank 1 的空槽位（position 5）
    ASSERT_EQ(instructions.size(), 4); // 两个层，每个层两个指令

    // 按层验证指令
    for (int layer = 0; layer < num_layers_; ++layer) {
        // 找到当前层的指令
        std::vector<ChangeInstruction> layer_instructions;
        for (const auto &instr : instructions) {
            if (instr.layer_idx == layer) {
                layer_instructions.push_back(instr);
            }
        }
        ASSERT_EQ(layer_instructions.size(), 2)
            << "Layer " << layer << " should have exactly two instructions.";

        // 验证第一个指令：REMOVE
        EXPECT_EQ(layer_instructions[0].type, OperationType::REMOVE);
        EXPECT_EQ(layer_instructions[0].target_expert_id, 0)
            << "Layer " << layer
            << " first instruction should remove expert 0.";
        EXPECT_EQ(layer_instructions[0].target_global_position, 2)
            << "Layer " << layer
            << " first instruction should target position 2.";

        // 验证第二个指令：ADD
        EXPECT_EQ(layer_instructions[1].type, OperationType::ADD);
        EXPECT_EQ(layer_instructions[1].source_expert_id, 0)
            << "Layer " << layer << " second instruction should add expert 0.";
        EXPECT_EQ(layer_instructions[1].target_expert_id, -1)
            << "Layer " << layer
            << " second instruction should target an empty slot.";
        EXPECT_EQ(layer_instructions[1].target_global_position, 5)
            << "Layer " << layer
            << " second instruction should target position 5.";
    }
}

// int main(int argc, char **argv) {
//     ::testing::InitGoogleTest(&argc, argv);
//     return RUN_ALL_TESTS();
// }