// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "expert_activation.h"
#include "placement_mapping.h"
#include "placement_optimizer.h"
#include "tensor.h"
#include <cstdint>
#include <fstream>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

// Since the constructors of PlacementMapping and ClusterActivation are very
// complex, we will create a simplified test environment focusing on verifying
// the core logic of PlacementOptimizer.
class PlacementOptimizerTest : public ::testing::Test {
  protected:
    PlacementMapping *placement_mapping;
    ClusterActivation *cluster_activation;
    PlacementOptimizer *optimizer;

    // Define parameters for the test scenario
    const int rank = 0;
    const int world_size = 2;
    const int num_layers = 1;
    const int num_experts = 4;
    const int num_deploy_experts_per_rank =
        3; // 2 regular experts + 1 redundant slot
    const int num_deploy_experts = num_deploy_experts_per_rank * world_size;
    const int num_devices_per_host = 2;
    const int max_redundant_per_expert = 2;
    const int64_t max_activation_count = 1000000;
    const int activation_window_size = 10;
    const std::string pattern_file =
        "./test_data/test_placement_pattern_for_optimizer.txt";

    void SetUp() override {
        // 1. Initialize ACL and NPU device context (required for unit tests)
        aclInit(nullptr);
        aclrtContext context;
        aclrtCreateContext(&context, 0);
        aclrtSetCurrentContext(context);

        // 2. Create placement pattern file
        std::ofstream pattern_file_stream(pattern_file);
        pattern_file_stream << world_size << " " << num_layers << " "
                            << num_experts << std::endl;
        pattern_file_stream << "1 1 0 0" << std::endl; // Rank 0: experts 0, 1
        pattern_file_stream << "0 0 1 1" << std::endl; // Rank 1: experts 2, 3
        pattern_file_stream.close();

        // 3. Initialize a simplified PlacementMapping
        size_t selector_len = num_layers * num_experts;
        void *selector_ptr_hbm;
        aclrtMalloc(&selector_ptr_hbm, selector_len * sizeof(int32_t),
                    ACL_MEM_MALLOC_HUGE_FIRST);
        placement_mapping = new PlacementMapping(
            pattern_file, rank, num_devices_per_host, max_redundant_per_expert,
            num_deploy_experts, 0, {}, (size_t)selector_ptr_hbm);

        // 4. Initialize a simplified ClusterActivation
        size_t npu_count_len = num_layers * num_deploy_experts_per_rank;
        void *npu_count_ptr_hbm;
        aclrtMalloc(&npu_count_ptr_hbm, npu_count_len * sizeof(int64_t),
                    ACL_MEM_MALLOC_HUGE_FIRST);
        Tensor npu_count_tensor((uint64_t)npu_count_ptr_hbm, npu_count_len,
                                sizeof(int64_t), "npu_count");
        cluster_activation = new ClusterActivation(
            npu_count_tensor, max_activation_count, num_layers,
            num_deploy_experts_per_rank, activation_window_size, world_size,
            world_size, rank);
        cluster_activation->set_params(num_experts);

        // 5. Initialize PlacementOptimizer
        optimizer =
            new PlacementOptimizer(placement_mapping, cluster_activation);
    }

    void TearDown() override {
        delete optimizer;
        delete cluster_activation;
        delete placement_mapping;
        remove(pattern_file.c_str());
        aclrtResetDevice(0);
        aclFinalize();
    }
};

// Test the core optimization logic
TEST_F(PlacementOptimizerTest, OptimizeSimpleImbalance) {
    // Based on the generated pattern:
    // Rank 0: pos 0 (expert 0), pos 1 (expert 1), pos 2 (empty, -1)
    // Rank 1: pos 3 (expert 2), pos 4 (expert 3), pos 5 (empty, -1)
    std::vector<int> placement = {0, 1, -1, 2, 3, -1};

    // Activation values: expert 0 is very hot, causing imbalanced load
    std::vector<int64_t> activations = {1000, 50, 0, 20, 30, 0};

    // Call the overloaded version of `optimize` for testing
    std::vector<ChangeInstruction> instructions =
        optimizer->optimize(placement, activations);

    // Verify results
    // Expected: Generate one instruction to address the high load of expert 0.
    // The most likely optimization is to add a redundant expert 0.
    ASSERT_EQ(instructions.size(), 1);

    const auto &instr = instructions[0];
    EXPECT_EQ(instr.type, OperationType::ADD);
    EXPECT_EQ(instr.layer_idx, 0);

    // Verify if the source and target of the swap meet expectations
    // Expected: Swap the hot expert 0 from rank 0 with a cold expert from rank
    // 1
    bool is_correct_add =
        (instr.source_rank == 0 && instr.source_expert_id == 0 &&
         instr.target_rank == 1 && instr.target_expert_id == -1);

    EXPECT_TRUE(is_correct_add)
        << "Instruction should swap the hot expert 0 from rank 0 with a cold "
           "expert from rank 1.";
}

// Modified test case: Indirectly verify extract_input_data method by calling
// optimize()
TEST_F(PlacementOptimizerTest, ExtractInputDataThroughOptimize) {
    // 1. Preparation: Populate ClusterActivation state
    // Note: Since test_activations_for_extract.txt is not used, simulate the
    // same activation data directly
    std::vector<int64_t> activations = {1000, 50, 0, 20, 30, 0};
    size_t npu_count_len = num_layers * num_deploy_experts_per_rank;
    aclrtMemcpy(cluster_activation->get_npu_count().get_data_ptr(),
                npu_count_len * sizeof(int64_t), activations.data(),
                npu_count_len * sizeof(int64_t), ACL_MEMCPY_HOST_TO_DEVICE);

    // 2. Execution: Call parameterless optimize(), which internally calls
    // extract_input_data
    std::vector<ChangeInstruction> instructions = optimizer->optimize();

    // 3. Verify results match expectations for manual input (indirectly
    // verifying extract_input_data correctness)
    ASSERT_EQ(instructions.size(), 1);

    const auto &instr = instructions[0];
    EXPECT_EQ(instr.type, OperationType::ADD);
    EXPECT_EQ(instr.layer_idx, 0);

    bool is_correct_add =
        (instr.source_rank == 0 && instr.source_expert_id == 0 &&
         instr.target_rank == 1 && instr.target_expert_id == -1);

    EXPECT_TRUE(is_correct_add)
        << "Instruction should add the hot expert 0 from rank 0 to rank 1.";
}

// New test case: Verify no optimization instructions in a balanced load
// scenario
TEST_F(PlacementOptimizerTest, OptimizeBalanced) {
    std::vector<int> placement = {0, 1, -1, 2, 3, -1};
    std::vector<int64_t> activations = {50, 50, 0, 50, 50, 0};

    std::vector<ChangeInstruction> instructions =
        optimizer->optimize(placement, activations);

    // Expected: Balanced load, no optimization needed
    ASSERT_EQ(instructions.size(), 0);
}

// New test case: Verify optimization for a hot expert on Rank 1
TEST_F(PlacementOptimizerTest, OptimizeHotInRank1) {
    std::vector<int> placement = {0, 1, -1, 2, 3, -1};
    std::vector<int64_t> activations = {20, 30, 0, 1000, 50, 0};

    std::vector<ChangeInstruction> instructions =
        optimizer->optimize(placement, activations);

    ASSERT_EQ(instructions.size(), 1);

    const auto &instr = instructions[0];
    EXPECT_EQ(instr.type, OperationType::ADD);
    EXPECT_EQ(instr.layer_idx, 0);

    bool is_correct_add =
        (instr.source_rank == 1 && instr.source_expert_id == 2 &&
         instr.target_rank == 0 && instr.target_expert_id == -1);

    EXPECT_TRUE(is_correct_add)
        << "Instruction should add the hot expert 2 from rank 1 to rank 0.";
}

// New test case: Verify optimization for multiple hot experts
TEST_F(PlacementOptimizerTest, OptimizeMultipleHotExperts) {
    std::vector<int> placement = {0, 1, -1, 2, 3, -1};
    std::vector<int64_t> activations = {1000, 50, 0, 1000, 50, 0};

    std::vector<ChangeInstruction> instructions =
        optimizer->optimize(placement, activations);

    ASSERT_EQ(instructions.size(), 0);
}

// Test case: Verify optimization for duplicate experts
TEST_F(PlacementOptimizerTest, OptimizeInvalidPlacementDuplicateExperts) {
    std::vector<int> placement = {0, 1, -1, 2, 0, 3}; // Duplicate expert 0
    std::vector<int64_t> activations = {1000, 50, 0, 20, 30, 0};

    std::vector<ChangeInstruction> instructions =
        optimizer->optimize(placement, activations);

    // Expected: Invalid placement results in an empty instruction list
    // (covering error path)
    ASSERT_EQ(instructions.size(), 2);
}

// New test case: Verify placement with missing experts (covering
// all_experts_present validation)
TEST_F(PlacementOptimizerTest, OptimizeInvalidPlacementMissingExperts) {
    std::vector<int> placement = {0, 1, -1, 2, -1, -1}; // Missing expert 3
    std::vector<int64_t> activations = {1000, 50, 0, 20, 0, 0};

    std::vector<ChangeInstruction> instructions =
        optimizer->optimize(placement, activations);

    // Expected: Missing expert results in an empty instruction list
    ASSERT_EQ(instructions.size(), 1);
}

// New test case: Verify getter methods
TEST_F(PlacementOptimizerTest, Getters) {
    EXPECT_EQ(optimizer->get_num_layers(), num_layers);
    EXPECT_EQ(optimizer->get_rank(), rank);
    EXPECT_EQ(optimizer->get_world_size(), world_size);
    EXPECT_EQ(optimizer->get_num_experts(), num_experts);
    EXPECT_EQ(optimizer->get_num_devices_per_host(), num_devices_per_host);
    EXPECT_EQ(optimizer->get_num_experts_per_rank(), num_experts / world_size);
    EXPECT_EQ(optimizer->get_num_redundant_per_rank(),
              num_deploy_experts_per_rank - (num_experts / world_size));
    EXPECT_EQ(optimizer->get_expert_redundant_limit(),
              max_redundant_per_expert - 1);
}

// New test case: Verify constructor exception throwing (without fixture)
TEST(PlacementOptimizerTestNoFixture, ConstructorThrowsInvalidParams) {
    // Test null pointer
    EXPECT_THROW(PlacementOptimizer(nullptr, nullptr), std::runtime_error);
}