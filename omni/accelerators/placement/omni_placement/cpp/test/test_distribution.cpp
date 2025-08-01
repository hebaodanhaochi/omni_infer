// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "distribution.h"
#include <atomic>
#include <gtest/gtest.h>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

class DistributionTest : public ::testing::Test {
  protected:
    void SetUp() override{};
    void TearDown() override {}
};

// 测试默认构造函数
TEST_F(DistributionTest, DefaultConstructor) {
    // TODO: distribution.cpp UT 预留接口
}