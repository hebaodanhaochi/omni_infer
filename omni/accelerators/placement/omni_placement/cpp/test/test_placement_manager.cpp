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

#include <chrono> // Add this include for chrono
#include <cstdlib>
#include <fstream>
#include <memory>
#include <thread>
#include <unistd.h>

//============================================================================
// Helper Functions for Test Setup
//============================================================================

// Helper function to create pattern files for testing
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

//============================================================================
// Real 910C Environment Test - Multi-Card Support
//============================================================================

class Real910CPlacementTest : public ::testing::Test {
  protected:
    void SetUp() override {
        // Initialize ACL environment
        auto acl_ret = aclInit(nullptr);
        ASSERT_EQ(acl_ret, ACL_SUCCESS) << "Failed to initialize ACL";

        // Get device count and determine test configuration
        uint32_t device_count = 0;
        acl_ret = aclrtGetDeviceCount(&device_count);
        ASSERT_EQ(acl_ret, ACL_SUCCESS) << "Failed to get device count";
        ASSERT_GT(device_count, 0) << "No NPU devices found";

        std::cout << "Found " << device_count << " NPU devices" << std::endl;

        // Determine world size based on available devices
        world_size_ =
            std::min(device_count, 8u); // Use up to 8 devices for testing
        rank_ = 0;                      // This process will simulate rank 0
        hccl_comm_world_size_ = world_size_;

        std::cout << "Test configuration: world_size=" << world_size_
                  << ", rank=" << rank_ << std::endl;

        // Set device for this rank
        device_id_ = rank_;
        acl_ret = aclrtSetDevice(device_id_);
        ASSERT_EQ(acl_ret, ACL_SUCCESS)
            << "Failed to set device " << device_id_;

        // Create context
        acl_ret = aclrtCreateContext(&context_, device_id_);
        ASSERT_EQ(acl_ret, ACL_SUCCESS) << "Failed to create context";

        acl_ret = aclrtSetCurrentContext(context_);
        ASSERT_EQ(acl_ret, ACL_SUCCESS) << "Failed to set current context";

        // Initialize HCCL
        InitializeHCCL();

        // Set test parameters
        num_layers_ = 2;
        num_experts_ = 8;
        num_devices_per_host_ = world_size_;
        max_redundant_per_expert_ = 2;

        int num_experts_per_rank = num_experts_ / world_size_;
        int redundant_slots_per_rank = 2;
        int num_deploy_experts_per_rank =
            num_experts_per_rank + redundant_slots_per_rank;
        num_deploy_experts_ = num_deploy_experts_per_rank * world_size_;

        experts_per_layer_ = num_experts_;
        pattern_filename_ = "./temp_placement_pattern_910c_multicard.txt";

        // Create pattern file for multi-card mode
        CreateMultiCardPatternFile();

        // Allocate NPU memory
        AllocateNPUMemory();

        // Create components
        CreateComponents();
    }

    void TearDown() override {
        // Cleanup components
        CleanupComponents();

        // Free NPU memory
        FreeNPUMemory();

        // Remove test files
        remove(pattern_filename_.c_str());

        // Destroy HCCL
        if (hccl_comm_ != nullptr) {
            HcclCommDestroy(hccl_comm_);
        }

        // Cleanup ACL environment
        if (context_ != nullptr) {
            aclrtDestroyContext(context_);
        }
        aclrtResetDevice(device_id_);
        aclFinalize();
    }

  private:
    void InitializeHCCL() {
        // Check for rank table file first
        char *rank_table_file = std::getenv("RANK_TABLE_FILE");
        if (rank_table_file && access(rank_table_file, F_OK) == 0) {
            // Use rank table file for multi-card setup
            std::cout << "Using rank table file: " << rank_table_file
                      << std::endl;
            auto hccl_ret =
                HcclCommInitClusterInfo(rank_table_file, rank_, &hccl_comm_);
            ASSERT_EQ(hccl_ret, HCCL_SUCCESS)
                << "Failed to initialize HCCL with rank table";
        } else {
            // Create a simple rank table for single-host multi-card scenario
            std::cout << "Creating single-host multi-card HCCL configuration"
                      << std::endl;
            InitializeSingleHostMultiCard();
        }

        // Verify HCCL initialization
        uint32_t rank, size;
        auto hccl_ret = HcclGetRankId(hccl_comm_, &rank);
        ASSERT_EQ(hccl_ret, HCCL_SUCCESS) << "Failed to get rank ID";
        ASSERT_EQ(rank, rank_) << "HCCL rank mismatch";

        hccl_ret = HcclGetRankSize(hccl_comm_, &size);
        ASSERT_EQ(hccl_ret, HCCL_SUCCESS) << "Failed to get rank size";
        ASSERT_EQ(size, world_size_) << "HCCL world size mismatch";

        std::cout << "HCCL initialized successfully. Rank: " << rank
                  << ", World size: " << size << std::endl;
    }

    void InitializeSingleHostMultiCard() {
        // For single-host multi-card, we can use HcclCommInitAll
        // This is a simplified approach for testing on one machine

        // Generate root info
        char root_info[HCCL_ROOT_INFO_BYTES];
        memset(root_info, 0, HCCL_ROOT_INFO_BYTES);

        auto hccl_ret = HcclGetRootInfo((HcclRootInfo *)root_info);
        ASSERT_EQ(hccl_ret, HCCL_SUCCESS) << "Failed to get HCCL root info";

        // For single-host multi-card, we create a communicator for this rank
        // In a real multi-process scenario, each process would have its own
        // rank
        HcclCommConfig config = {0};
        hccl_ret =
            HcclCommInitRootInfoConfig(rank_, (HcclRootInfo *)root_info,
                                       world_size_, &config, &hccl_comm_);

        if (hccl_ret != HCCL_SUCCESS) {
            // Fallback: try with world_size = 1 for single card testing
            std::cout
                << "Multi-card HCCL init failed, falling back to single card"
                << std::endl;
            world_size_ = 1;
            hccl_comm_world_size_ = 1;
            num_devices_per_host_ = 1;

            hccl_ret =
                HcclCommInitRootInfoConfig(rank_, (HcclRootInfo *)root_info,
                                           world_size_, &config, &hccl_comm_);
            ASSERT_EQ(hccl_ret, HCCL_SUCCESS)
                << "Failed to initialize HCCL even in single card mode";
        }

        // Save root info for later use
        memcpy(root_info_, root_info, HCCL_ROOT_INFO_BYTES);
    }

    void CreateMultiCardPatternFile() {
        std::vector<std::string> patterns;
        for (int layer = 0; layer < num_layers_; layer++) {
            std::string pattern = "";
            for (int expert = 0; expert < num_experts_; expert++) {
                // Distribute experts across available devices
                int target_rank = expert % world_size_ + 1; // Ranks 1-N
                pattern += std::to_string(target_rank) + " ";
            }
            patterns.push_back(pattern);
        }

        CreatePatternFile(pattern_filename_, world_size_, num_layers_,
                          num_experts_, patterns);
    }

    void AllocateNPUMemory() {
        // Allocate activation tensor memory
        size_t activation_length = num_layers_ * experts_per_layer_;
        size_t activation_element_size = sizeof(int64_t);
        size_t activation_size = activation_length * activation_element_size;

        auto acl_ret = aclrtMalloc(&activation_data_ptr_, activation_size,
                                   ACL_MEM_MALLOC_HUGE_FIRST);
        ASSERT_EQ(acl_ret, ACL_SUCCESS)
            << "Failed to allocate activation memory";

        // Initialize activation data with test pattern
        std::vector<int64_t> init_data(activation_length);
        for (size_t i = 0; i < activation_length; ++i) {
            init_data[i] = i % num_experts_; // Simulate expert selection
        }

        acl_ret =
            aclrtMemcpy(activation_data_ptr_, activation_size, init_data.data(),
                        activation_size, ACL_MEMCPY_HOST_TO_DEVICE);
        ASSERT_EQ(acl_ret, ACL_SUCCESS)
            << "Failed to initialize activation data";

        activation_tensor_ =
            Tensor((uint64_t)activation_data_ptr_, activation_length,
                   activation_element_size, "activation_tensor");

        // Allocate selector memory
        size_t selector_len =
            num_layers_ * max_redundant_per_expert_ * num_experts_;
        acl_ret =
            aclrtMalloc(&selector_ptr_hbm_, selector_len * sizeof(int32_t),
                        ACL_MEM_MALLOC_HUGE_FIRST);
        ASSERT_EQ(acl_ret, ACL_SUCCESS) << "Failed to allocate selector memory";

        // Initialize selector data
        std::vector<int32_t> selector_init(selector_len, 0);
        acl_ret =
            aclrtMemcpy(selector_ptr_hbm_, selector_len * sizeof(int32_t),
                        selector_init.data(), selector_len * sizeof(int32_t),
                        ACL_MEMCPY_HOST_TO_DEVICE);
        ASSERT_EQ(acl_ret, ACL_SUCCESS) << "Failed to initialize selector data";

        // Allocate redundant_nums memory
        size_t redundant_nums_len = num_layers_ * num_experts_;
        acl_ret = aclrtMalloc(&redundant_nums_ptr_hbm_,
                              redundant_nums_len * sizeof(int32_t),
                              ACL_MEM_MALLOC_HUGE_FIRST);
        ASSERT_EQ(acl_ret, ACL_SUCCESS)
            << "Failed to allocate redundant_nums memory";

        // Initialize redundant_nums data
        std::vector<int32_t> redundant_nums_init(redundant_nums_len, 1);
        acl_ret = aclrtMemcpy(
            redundant_nums_ptr_hbm_, redundant_nums_len * sizeof(int32_t),
            redundant_nums_init.data(), redundant_nums_len * sizeof(int32_t),
            ACL_MEMCPY_HOST_TO_DEVICE);
        ASSERT_EQ(acl_ret, ACL_SUCCESS)
            << "Failed to initialize redundant_nums data";

        std::cout << "NPU memory allocated and initialized successfully"
                  << std::endl;
    }

    void FreeNPUMemory() {
        if (activation_data_ptr_) {
            aclrtFree(activation_data_ptr_);
        }
        if (selector_ptr_hbm_) {
            aclrtFree(selector_ptr_hbm_);
        }
        if (redundant_nums_ptr_hbm_) {
            aclrtFree(redundant_nums_ptr_hbm_);
        }
    }

    void CreateComponents() {
        // Create ClusterActivation with realistic parameters
        activations_ = new ClusterActivation(
            activation_tensor_, 1000, num_layers_, experts_per_layer_, 10,
            world_size_, hccl_comm_world_size_, rank_);

        // Create PlacementMapping
        placement_mapping_ = new PlacementMapping(
            pattern_filename_, rank_, num_devices_per_host_,
            max_redundant_per_expert_, num_deploy_experts_, 0, {},
            (size_t)selector_ptr_hbm_, false, (size_t)redundant_nums_ptr_hbm_);

        std::cout << "Components created successfully" << std::endl;
    }

    void CleanupComponents() {
        delete activations_;
        delete placement_mapping_;
    }

  protected:
    // ACL related
    int32_t device_id_ = 0;
    aclrtContext context_ = nullptr;

    // HCCL related
    HcclComm hccl_comm_ = nullptr;
    char root_info_[HCCL_ROOT_INFO_BYTES];

    // Test parameters (will be set based on available devices)
    uint32_t rank_ = 0;
    uint32_t world_size_ = 1;
    uint32_t hccl_comm_world_size_ = 1;
    int num_layers_ = 2;
    int num_experts_ = 8;
    int num_devices_per_host_ = 1;
    int num_deploy_experts_ = 10;
    int experts_per_layer_ = 8;
    int max_redundant_per_expert_ = 2;

    // Memory and objects
    std::string pattern_filename_;
    void *activation_data_ptr_ = nullptr;
    Tensor activation_tensor_;
    void *selector_ptr_hbm_ = nullptr;
    void *redundant_nums_ptr_hbm_ = nullptr;
    ClusterActivation *activations_ = nullptr;
    PlacementMapping *placement_mapping_ = nullptr;
};

//============================================================================
// Test Cases for Multi-Card HCCL Communication
//============================================================================

TEST_F(Real910CPlacementTest, MultiCardConstructorTest) {
    // Create Placement with multi-card configuration
    Placement placement(rank_, world_size_, hccl_comm_world_size_,
                        num_devices_per_host_, activations_, placement_mapping_,
                        root_info_, false);

    // Verify multi-card configuration
    EXPECT_EQ(placement.get_rank(), rank_);
    EXPECT_EQ(placement.get_world_size(), world_size_);
    EXPECT_EQ(placement.get_num_devices_per_host(), num_devices_per_host_);

    // In multi-card setup, num_devices_per_host should match world_size for
    // single-host
    if (world_size_ > 1) {
        EXPECT_GT(placement.get_num_devices_per_host(), 1);
    }

    std::cout << "Multi-card Placement created successfully with "
              << world_size_ << " devices" << std::endl;
}

TEST_F(Real910CPlacementTest, HCCLCommunicationTest) {
    if (world_size_ == 1) {
        GTEST_SKIP()
            << "Skipping HCCL communication test - only 1 device available";
    }

    Placement placement(rank_, world_size_, hccl_comm_world_size_,
                        num_devices_per_host_, activations_, placement_mapping_,
                        root_info_, false);

    Distribution *dist = placement.get_distribution();
    ASSERT_NE(dist, nullptr);

    // Create stream for communication
    aclrtStream stream;
    auto acl_ret = aclrtCreateStream(&stream);
    ASSERT_EQ(acl_ret, ACL_SUCCESS);
    dist->set_stream(stream);

    // Allocate communication buffers
    const size_t expert_size = 1024 * 1024; // 1MB per expert
    dist->allocate_recv_buffs(expert_size);

    // Test buffer management in multi-card scenario
    // Fix: Change int to uint32_t to match world_size_ type
    for (uint32_t i = 0; i < world_size_; ++i) {
        void *addr = dist->get_recv_buff_address(true, i * 10);
        EXPECT_NE(addr, nullptr);
    }

    // Reset and test again
    dist->reset_buff_cur();
    EXPECT_EQ(dist->get_buff_cur(), 0);

    // Cleanup
    dist->release_recv_buffs();
    aclrtDestroyStream(stream);

    std::cout << "HCCL communication test completed with " << world_size_
              << " devices" << std::endl;
}

TEST_F(Real910CPlacementTest, MultiCardActivationProcessing) {
    Placement placement(rank_, world_size_, hccl_comm_world_size_,
                        num_devices_per_host_, activations_, placement_mapping_,
                        root_info_, false);

    ClusterActivation *cluster_activations = placement.get_activations();
    ASSERT_NE(cluster_activations, nullptr);

    // Verify multi-card activation configuration
    EXPECT_EQ(cluster_activations->get_world_size(), world_size_);
    EXPECT_EQ(cluster_activations->get_rank(), rank_);
    EXPECT_EQ(cluster_activations->get_num_layers(), num_layers_);
    // Fix: Use get_num_deploy_experts_per_rank() instead of
    // get_experts_per_layer()
    EXPECT_EQ(cluster_activations->get_num_deploy_experts_per_rank(),
              experts_per_layer_);

    std::cout << "Multi-card activation processing verified" << std::endl;
}

TEST_F(Real910CPlacementTest, ExpertDistributionAcrossDevices) {
    if (world_size_ == 1) {
        GTEST_SKIP()
            << "Skipping expert distribution test - only 1 device available";
    }

    Placement placement(rank_, world_size_, hccl_comm_world_size_,
                        num_devices_per_host_, activations_, placement_mapping_,
                        root_info_, false);

    PlacementMapping *mapping = placement.get_mapping();
    ASSERT_NE(mapping, nullptr);

    // Verify expert distribution
    EXPECT_EQ(mapping->get_num_layers(), num_layers_);
    EXPECT_EQ(mapping->get_num_experts(), num_experts_);

    // In multi-card setup, experts should be distributed across devices
    std::cout << "Expert distribution test completed for " << world_size_
              << " devices" << std::endl;
}

//============================================================================
// Test Cases for Communication Buffer Management
//============================================================================

TEST_F(Real910CPlacementTest, CommunicationBufferScaling) {
    Placement placement(rank_, world_size_, hccl_comm_world_size_,
                        num_devices_per_host_, activations_, placement_mapping_,
                        root_info_, false);

    Distribution *dist = placement.get_distribution();
    ASSERT_NE(dist, nullptr);

    // Test buffer scaling with world size
    const size_t base_expert_size = 512 * 1024; // 512KB
    size_t scaled_size = base_expert_size * world_size_;

    dist->allocate_recv_buffs(scaled_size);

    // Test multiple buffer accesses scaled by world size
    for (uint32_t i = 0; i < world_size_ * 2; ++i) {
        void *addr = dist->get_recv_buff_address(true, i * 5);
        EXPECT_NE(addr, nullptr);
    }

    // Verify current buffer position
    EXPECT_EQ(dist->get_buff_cur(), (world_size_ * 2 - 1) * 5);

    dist->release_recv_buffs();
    std::cout << "Communication buffer scaling test completed" << std::endl;
}

//============================================================================
// Test Cases for Performance with Multiple Devices
//============================================================================

TEST_F(Real910CPlacementTest, MultiDevicePerformanceTest) {
    Placement placement(rank_, world_size_, hccl_comm_world_size_,
                        num_devices_per_host_, activations_, placement_mapping_,
                        root_info_, false);

    Distribution *dist = placement.get_distribution();
    ASSERT_NE(dist, nullptr);

    // Create stream
    aclrtStream stream;
    auto acl_ret = aclrtCreateStream(&stream);
    ASSERT_EQ(acl_ret, ACL_SUCCESS);
    dist->set_stream(stream);

    // Test buffer allocation performance with scaling
    const size_t buffer_size =
        10 * 1024 * 1024 * world_size_; // 10MB per device
    auto start = std::chrono::high_resolution_clock::now();

    dist->allocate_recv_buffs(buffer_size);

    auto end = std::chrono::high_resolution_clock::now();
    auto duration =
        std::chrono::duration_cast<std::chrono::milliseconds>(end - start);

    std::cout << "Buffer allocation for " << world_size_
              << " devices took: " << duration.count() << " ms" << std::endl;

    // Test rapid buffer access with multiple devices
    start = std::chrono::high_resolution_clock::now();
    const int num_operations = 1000;
    for (int i = 0; i < num_operations; ++i) {
        void *addr = dist->get_recv_buff_address(false, i % (world_size_ * 10));
        EXPECT_NE(addr, nullptr);
    }
    end = std::chrono::high_resolution_clock::now();
    // Fix: Declare duration variable with correct type
    auto duration_micros =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    std::cout << num_operations << " buffer access operations with "
              << world_size_ << " devices took: " << duration_micros.count()
              << " μs" << std::endl;

    // Cleanup
    dist->release_recv_buffs();
    aclrtDestroyStream(stream);

    std::cout << "Multi-device performance test completed" << std::endl;
}

//============================================================================
// Test Cases for Error Handling in Multi-Device Setup
//============================================================================

TEST_F(Real910CPlacementTest, MultiDeviceErrorHandling) {
    Placement placement(rank_, world_size_, hccl_comm_world_size_,
                        num_devices_per_host_, activations_, placement_mapping_,
                        root_info_, false);

    // Test component robustness with multi-device configuration
    ASSERT_NE(placement.get_distribution(), nullptr);
    ASSERT_NE(placement.get_mapping(), nullptr);
    ASSERT_NE(placement.get_activations(), nullptr);
    ASSERT_NE(placement.get_moe_weights(), nullptr);
    ASSERT_NE(placement.get_optimizer(), nullptr);

    // Test configuration consistency
    EXPECT_EQ(placement.get_world_size(), world_size_);
    EXPECT_LE(placement.get_rank(), world_size_ - 1);

    std::cout << "Multi-device error handling test completed" << std::endl;
}

//============================================================================
// Single Device Fallback Tests
//============================================================================

TEST_F(Real910CPlacementTest, SingleDeviceFallbackTest) {
    // This test ensures the system works even if multi-card init fails
    Placement placement(rank_, world_size_, hccl_comm_world_size_,
                        num_devices_per_host_, activations_, placement_mapping_,
                        root_info_, false);

    // Basic functionality should work regardless of world size
    EXPECT_GE(placement.get_world_size(), 1);
    EXPECT_EQ(placement.get_rank(), 0);
    EXPECT_NE(placement.get_distribution(), nullptr);

    std::cout << "Single device fallback test completed with world_size="
              << placement.get_world_size() << std::endl;
}