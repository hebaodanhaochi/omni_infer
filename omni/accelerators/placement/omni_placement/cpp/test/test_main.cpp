// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "acl/acl.h"
#include "gtest/gtest.h"
#include <iostream>

// Define a custom test environment for global ACL initialization and
// de-initialization.
class AclTestEnvironment : public ::testing::Environment {
  public:
    ~AclTestEnvironment() override = default;

    // This is called once before all the tests are run.
    void SetUp() override {
        std::cout << "========== [ACL Global SetUp] Initializing ACL Runtime "
                     "=========="
                  << std::endl;

        // Initialize ACL.
        aclError ret = aclInit(nullptr);
        if (ret != ACL_ERROR_NONE) {
            // Use a GTest assertion macro to abort all tests and report an
            // error if initialization fails.
            FAIL() << "ACL initialization failed (aclInit). Error code: "
                   << ret;
            return;
        }
        std::cout << "========== [ACL Global SetUp] aclInit successful."
                  << std::endl;

        // Set the default compute device.
        ret = aclrtSetDevice(0);
        if (ret != ACL_ERROR_NONE) {
            FAIL() << "Failed to set device 0 (aclrtSetDevice). Error code: "
                   << ret;
        }
        std::cout << "========== [ACL Global SetUp] Device 0 set successfully."
                  << std::endl;
    }

    // This is called once after all the tests are finished.
    void TearDown() override {
        std::cout << "========== [ACL Global TearDown] Finalizing ACL Runtime "
                     "=========="
                  << std::endl;

        // Reset the device.
        aclError ret = aclrtResetDevice(0);
        if (ret != ACL_ERROR_NONE) {
            // In TearDown, we just print the error and don't force the test to
            // fail.
            std::cerr << "Warning: Failed to reset device 0 "
                         "(aclrtResetDevice). Error code: "
                      << ret << std::endl;
        }

        // Finalize ACL.
        ret = aclFinalize();
        if (ret != ACL_ERROR_NONE) {
            std::cerr << "Warning: ACL finalization failed (aclFinalize). "
                         "Error code: "
                      << ret << std::endl;
        }
        std::cout << "========== [ACL Global TearDown] ACL finalized."
                  << std::endl;
    }
};

int main(int argc, char **argv) {
    std::cout << "Running main() from custom test_main.cpp" << std::endl;

    // Initialize Google Test.
    ::testing::InitGoogleTest(&argc, argv);

    // Add our custom global environment. Google Test will manage the lifecycle
    // of this object. This step must be done before RUN_ALL_TESTS().
    ::testing::AddGlobalTestEnvironment(new AclTestEnvironment);

    // Run all tests.
    return RUN_ALL_TESTS();
}