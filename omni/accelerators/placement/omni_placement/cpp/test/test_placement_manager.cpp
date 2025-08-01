// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "expert_activation.h"
#include "placement_manager.h"
#include <acl/acl.h>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <thread>
#include <vector>


// Mock classes for dependencies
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

// 读取 .txt 文件并恢复三维数组
int32_t *load3DArrayFromFile(const std::string &filename,
                             std::vector<int64_t> &shape) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "无法打开文件：" << filename << std::endl;
        return nullptr; // 返回空指针表示失败
    }

    // 读取 shape
    shape.resize(3);
    file >> shape[0] >> shape[1] >> shape[2];

    // 计算总元素数量
    int totalSize = shape[0] * shape[1] * shape[2];
    if (totalSize <= 0) {
        std::cerr << "无效的数组维度：" << shape[0] << "x" << shape[1] << "x"
                  << shape[2] << std::endl;
        file.close();
        return nullptr;
    }

    // 分配连续内存
    int32_t *data = new int32_t[totalSize];
    if (!data) {
        std::cerr << "内存分配失败！" << std::endl;
        file.close();
        return nullptr;
    }

    // 读取所有数据到连续内存
    for (int i = 0; i < totalSize; ++i) {
        if (!(file >> data[i])) {
            std::cerr << "数据读取失败，文件中的数据量不足！" << std::endl;
            delete[] data;
            file.close();
            return nullptr;
        }
    }

    // 检查是否有多余数据
    int extra;
    if (file >> extra) {
        std::cerr << "警告：文件中包含多余数据！" << std::endl;
    }

    file.close();
    return data;
}

// 释放模拟数据
void free3DArray(int32_t *array) {
    if (array) {
        delete[] array;
    }
}

// Test fixture for Placement class
class PlacementTest : public ::testing::Test {
  protected:
    void SetUp() override {
        aclInit(NULL);
        aclrtSetDevice(0);
        aclrtContext context;
        aclrtCreateContext(&context, 0);
        aclrtSetCurrentContext(context);

        world_size = 16;
        experts_per_layer = 17;
        num_layers = 58;
        num_devices = 16;
        num_expert = 256;
        num_device_per_host = 8;
        num_deploy_experts = 272;

        // 新增：定义 max_redundant_per_expert 和 max_num_deployed_expert
        max_redundant_per_expert = 2; // 每个专家最大冗余 2
        max_num_deployed_expert = num_deploy_experts; // 272

        // 修正 Tensor 长度为 num_layers * experts_per_layer
        size_t length = num_layers * experts_per_layer; // 58 * 17 = 986
        size_t element_size = sizeof(int64_t);
        size_t size = length * element_size;
        std::string name = "int8_tensor";

        expert_mapping_shape = {num_layers, num_expert};
        placement_pattern_shape = {world_size, num_layers, num_expert};
        std::string filename = "./test_data/placement_pattern_3d.txt";
        placement_pattern_ptr =
            load3DArrayFromFile(filename, placement_pattern_shape);
        ASSERT_NE(placement_pattern_ptr, nullptr)
            << "Failed to load placement pattern from " << filename;

        void *data_ptr = nullptr;
        if (aclrtMalloc(&data_ptr, size, ACL_MEM_MALLOC_HUGE_FIRST) !=
            ACL_ERROR_NONE) {
            FAIL() << "Failed to allocate memory for Tensor";
        }
        t = Tensor(data_ptr, length, element_size, name);

        try {
            activations_ =
                new ClusterActivation(t, 1000, num_layers, experts_per_layer,
                                      10, world_size, world_size, 0);
        } catch (const std::exception &e) {
            FAIL() << "Failed to create ClusterActivation: " << e.what();
        }

        moe_weight_ = new MockMoEWeights(num_expert);
        optimizer_ = new MockPlacementOptimizer();

        // 默认期望值
        ON_CALL(*moe_weight_, isHbmInitialized())
            .WillByDefault(testing::Return(true));
        ON_CALL(*moe_weight_, isShmInitialized())
            .WillByDefault(testing::Return(true));
        ON_CALL(*moe_weight_, get_expert_size())
            .WillByDefault(testing::Return(1024));
        ON_CALL(*moe_weight_, is_shm_weights_ok())
            .WillByDefault(testing::Return(true));

        // 新增：为 selector 分配设备内存
        selector_length = num_layers * num_expert;
        selector_size = selector_length * sizeof(int32_t);
        ACLCHECK(aclrtMalloc(&selector_data_ptr, selector_size,
                             ACL_MEM_MALLOC_HUGE_FIRST));
    }

    void TearDown() override {
        if (activations_) {
            delete activations_;
            activations_ = nullptr;
        }
        if (moe_weight_) {
            delete moe_weight_;
            moe_weight_ = nullptr;
        }
        if (optimizer_) {
            delete optimizer_;
            optimizer_ = nullptr;
        }
        if (placement_pattern_ptr) {
            free3DArray(placement_pattern_ptr);
            placement_pattern_ptr = nullptr;
        }
        if (t.get_data_ptr()) {
            aclrtFree(t.get_data_ptr());
        }
        // 新增：释放 selector 内存
        if (selector_data_ptr) {
            aclrtFree(selector_data_ptr);
        }
        aclrtResetDevice(0);
        aclFinalize();
    }

    int world_size;
    int experts_per_layer;
    int num_layers;
    int num_devices;
    int num_expert;
    int num_device_per_host;
    int num_deploy_experts;
    int max_redundant_per_expert; // 新增
    int max_num_deployed_expert;  // 新增
    Tensor t;
    std::vector<int64_t> expert_mapping_shape;
    std::vector<int64_t> placement_pattern_shape;
    int32_t *placement_pattern_ptr = nullptr;
    ClusterActivation *activations_ = nullptr;
    MockMoEWeights *moe_weight_ = nullptr;
    MockPlacementOptimizer *optimizer_ = nullptr;
    void *selector_data_ptr = nullptr; // 新增
    size_t selector_length;
    size_t selector_size;
};

// 测试 Placement 构造函数（普通情况）
TEST_F(PlacementTest, ConstructorNormalCase) {
    Placement placement(0, world_size, num_device_per_host, activations_,
                        reinterpret_cast<size_t>(selector_data_ptr),
                        expert_mapping_shape, 3,
                        reinterpret_cast<size_t>(placement_pattern_ptr),
                        placement_pattern_shape, 3, max_redundant_per_expert,
                        max_num_deployed_expert);

    EXPECT_EQ(placement.get_rank(), 0);
    EXPECT_EQ(placement.get_world_size(), world_size);
    EXPECT_EQ(placement.get_num_devices_per_host(), num_device_per_host);
    EXPECT_EQ(placement.get_num_layers(), num_layers);
    EXPECT_EQ(placement.get_num_experts(), num_expert);
    EXPECT_EQ(placement.get_num_deploy_experts(), num_deploy_experts);
    EXPECT_EQ(placement.get_num_deploy_experts_per_rank(),
              num_deploy_experts / world_size);
}

// 测试边界情况：world_size = 1
TEST_F(PlacementTest, ConstructorSingleRank) {
    int world_size_1 = 1;
    Placement placement(0, world_size_1, num_device_per_host, activations_,
                        reinterpret_cast<size_t>(selector_data_ptr),
                        expert_mapping_shape, 3,
                        reinterpret_cast<size_t>(placement_pattern_ptr),
                        placement_pattern_shape, 3, max_redundant_per_expert,
                        max_num_deployed_expert);
    EXPECT_EQ(placement.get_world_size(), world_size_1);
    EXPECT_EQ(placement.get_num_deploy_experts_per_rank(),
              num_deploy_experts / world_size_1);
}

// 测试边缘情况：num_devices_per_host = 0（无效）
TEST_F(PlacementTest, ConstructorInvalidDevicesPerHost) {
    int num_devices_per_host_0 = 0;
    EXPECT_THROW(Placement(0, world_size, num_devices_per_host_0, activations_,
                           reinterpret_cast<size_t>(selector_data_ptr),
                           expert_mapping_shape, 3,
                           reinterpret_cast<size_t>(placement_pattern_ptr),
                           placement_pattern_shape, 3, max_redundant_per_expert,
                           max_num_deployed_expert),
                 std::exception);
}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);

    aclInit(NULL);
    aclrtContext context;
    aclrtCreateContext(&context, 0);
    aclrtSetCurrentContext(context);
    int result = RUN_ALL_TESTS();
    aclrtDestroyContext(context);
    aclFinalize();
    return result;
}