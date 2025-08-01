// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include <gtest/gtest.h>
#include <thread>
#include <chrono>
#include <dirent.h> // Include for POSIX directory operations
#include <fstream>
#include <acl/acl.h>
#include "config.h"
#include "expert_activation.h"
#include "distribution.h"

// Test fixture for ExpertActivation
class ExpertActivationTest : public ::testing::Test {
protected:
    void SetUp() override {
        ea = std::make_unique<ExpertActivation>();
    }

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
TEST_F(ExpertActivationTest, EmptyState) {
    EXPECT_EQ(ea->getTotalValue(), 0);
}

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

    Tensor CreateTensor(size_t num_layers, size_t num_experts, std::string name = "test_tensor") {
        size_t element_size = sizeof(int64_t);
        size_t size = num_layers * num_experts * element_size;
        size_t length = num_layers * num_experts;
        void* data_ptr = malloc(size);
        memset(data_ptr, 0, size);
        return Tensor(data_ptr, length, element_size, name);
    }
};

// // Test: Normal constructor case
// TEST_F(ClusterActivationTest, ConstructorNormalCase) {
//     size_t num_layers = 58;
//     size_t num_deploy_experts = 272;
//     int activation_window_size = 4;
//     size_t world_size = 2;
//     int rank = 0;

//     npu_count = CreateTensor(num_layers, num_deploy_experts / world_size, "int8_tensor");

//     ASSERT_NO_THROW({
//         ClusterActivation ca(npu_count, 1000, num_layers,
//                             num_deploy_experts / world_size, activation_window_size, world_size, world_size, rank);
//         EXPECT_EQ(ca.get_num_layers(), num_layers);
//         EXPECT_EQ(ca.get_num_deploy_experts_per_rank(), num_deploy_experts / world_size);
//     });
// }

// // Test: Invalid npu_count length
// TEST_F(ClusterActivationTest, ConstructorInvalidNpuCountLength) {
//     size_t num_layers = 58;
//     size_t num_deploy_experts = 272;
//     int activation_window_size = 4;
//     size_t world_size = 2;
//     int rank = 0;

//     size_t element_size = sizeof(int64_t);
//     size_t wrong_length = num_layers * num_deploy_experts + 1;
//     size_t size = wrong_length * element_size;
//     void* data_ptr = malloc(size);
//     npu_count = Tensor(data_ptr, wrong_length, element_size, "wrong_tensor");

//     EXPECT_THROW({
//         ClusterActivation ca(npu_count, 1000, num_layers, num_deploy_experts,
//                             activation_window_size, world_size, world_size, rank);
//     }, std::runtime_error);
// }

// // Test: Minimum values
// TEST_F(ClusterActivationTest, ConstructorMinimumValues) {
//     size_t num_layers = 1;
//     size_t num_deploy_experts = 1;
//     int activation_window_size = 1;
//     size_t world_size = 1;
//     int rank = 0;

//     npu_count = CreateTensor(num_layers, num_deploy_experts);

//     ASSERT_NO_THROW({
//         ClusterActivation ca(npu_count, 1000, num_layers, num_deploy_experts,
//                             activation_window_size, world_size, world_size, rank);
//         EXPECT_EQ(ca.get_num_layers(), 1);
//         EXPECT_EQ(ca.get_num_deploy_experts(), 1);
//     });
// }

// // Test: Rank and world_size boundary
// TEST_F(ClusterActivationTest, ConstructorRankWorldSizeBoundary) {
//     size_t num_layers = 58;
//     size_t num_deploy_experts = 272;
//     int activation_window_size = 4;
//     size_t world_size = 2;
//     int rank = 1;

//     npu_count = CreateTensor(num_layers, num_deploy_experts / world_size);

//     ASSERT_NO_THROW({
//         ClusterActivation ca(npu_count, 1000, num_layers, num_deploy_experts / world_size,
//                             activation_window_size, world_size, world_size, rank);
//         EXPECT_EQ(ca.get_num_layers(), num_layers);
//         EXPECT_EQ(ca.get_num_deploy_experts_per_rank(), num_deploy_experts / world_size);
//     });
// }

// // Test: Invalid element size
// TEST_F(ClusterActivationTest, InvalidElementSize) {
//     size_t num_layers = 58;
//     size_t num_deploy_experts = 272;
//     int activation_window_size = 4;
//     size_t world_size = 2;
//     int rank = 1;

//     size_t element_size = sizeof(char);
//     size_t size = num_layers * num_deploy_experts * element_size;
//     size_t length = num_layers * num_deploy_experts;
//     void* data_ptr = malloc(size);
//     memset(data_ptr, 0, size);
//     npu_count = Tensor(data_ptr, length, element_size, "test_tensor");

//     EXPECT_THROW({
//         ClusterActivation ca(npu_count, 1000, num_layers, num_deploy_experts,
//                             activation_window_size, world_size, world_size, rank);
//     }, std::invalid_argument);
// }

// // Test fixture for ClusterActivation dump functionality
// class ClusterActivationDumpTest : public ::testing::Test {
// protected:
//     std::string dump_dir = "./test_dump_dir";
//     int old_activation_quiesce;
//     Tensor npu_count;

//     void SetUp() override {
//         set_ut_memcpy_fun();
//         set_ut_memset_fun();
//         set_ut_malloc_fun();
//         remove_dir(dump_dir);
//         old_activation_quiesce = config.activation_quiesce;
//         config.activation_quiesce = 0;
//     }

//     void TearDown() override {
//         remove_dir(dump_dir);
//         config.activation_quiesce = old_activation_quiesce;
//         unset_ut_memcpy_fun();
//         unset_ut_memset_fun();
//         unset_ut_malloc_fun();
//         if (npu_count.get_data_ptr()) {
//             free(npu_count.get_data_ptr());
//         }
//     }

//     void remove_dir(const std::string& dir) {
//         DIR* dp = opendir(dir.c_str());
//         if (dp != nullptr) {
//             dirent* ep;
//             while ((ep = readdir(dp))) {
//                 std::string filename = std::string(ep->d_name);
//                 if (filename != "." && filename != "..") {
//                     std::string file_path = dir + "/" + filename;
//                     unlink(file_path.c_str());
//                 }
//             }
//             closedir(dp);
//             rmdir(dir.c_str());
//         }
//     }

//     Tensor createTensor(size_t num_layers, size_t num_experts, std::string name = "test_tensor") {
//         size_t element_size = sizeof(int64_t);
//         size_t size = num_layers * num_experts * element_size;
//         size_t length = num_layers * num_experts;
//         void* data_ptr = malloc(size);
//         memset(data_ptr, 0, size);
//         return Tensor(data_ptr, length, element_size, name);
//     }
// };

// // Test 1: Verify basic file creation and contents
// TEST_F(ClusterActivationDumpTest, BasicDump) {
//     size_t num_layers = 1;
//     size_t num_deploy_experts = 1;
//     size_t world_size = 1;
//     size_t rank = 0;

//     npu_count = createTensor(num_layers, num_deploy_experts);
//     ClusterActivation ca(npu_count, 1000, num_layers, num_deploy_experts, 1, world_size, world_size, rank);
//     ca.stop_thread();
//     ca.setDumpDir(dump_dir);

//     int64_t* delta_counts = static_cast<int64_t*>(ca.get_total_count_ptr());
//     delta_counts[0] = 5;
//     ca.updateDeltaActivationCount();

//     size_t dump_count = 1;
//     ca.dumpActivationCounts(dump_count);

//     std::string filename = dump_dir + "/activation_counts_recordstep_" + std::to_string(dump_count) + "_rank_" + std::to_string(ca.get_rank()) + ".txt";
//     FILE* file = fopen(filename.c_str(), "r");
//     ASSERT_TRUE(file != nullptr) << "File not created: " << filename;
//     fclose(file);

//     std::ifstream inFile(filename);
//     std::string line;
//     std::getline(inFile, line);
//     EXPECT_EQ(line, "5\t") << "Expected '5\\t' but got '" << line << "'";
// }

// // Test 2: Verify file creation for multiple layers and experts
// TEST_F(ClusterActivationDumpTest, MultipleLayersExperts) {
//     size_t num_layers = 3;
//     size_t num_deploy_experts = 2;
//     size_t world_size = 1;
//     size_t rank = 0;

//     npu_count = createTensor(num_layers, num_deploy_experts);
//     ClusterActivation ca(npu_count, 1000, num_layers, num_deploy_experts, 1, world_size, world_size, rank);
//     ca.stop_thread();
//     ca.setDumpDir(dump_dir);

//     int64_t* delta_counts = static_cast<int64_t*>(ca.get_total_count_ptr());
//     for (size_t i = 0; i < num_layers * num_deploy_experts; ++i) {
//         delta_counts[i] = i + 1;
//     }
//     ca.updateDeltaActivationCount();

//     size_t dump_count = 1;
//     ca.dumpActivationCounts(dump_count);

//     std::string filename = dump_dir + "/activation_counts_recordstep_" + std::to_string(dump_count) + "_rank_" + std::to_string(ca.get_rank()) + ".txt";
//     FILE* file = fopen(filename.c_str(), "r");
//     ASSERT_TRUE(file != nullptr);
//     fclose(file);

//     std::ifstream inFile(filename);
//     std::string expected_content = "1\t2\t\n3\t4\t\n5\t6\t\n";
//     std::string actual_content((std::istreambuf_iterator<char>(inFile)), std::istreambuf_iterator<char>());
//     EXPECT_EQ(actual_content, expected_content);
// }

// // Test 3: Verify file overwrite for same dump count
// TEST_F(ClusterActivationDumpTest, OverwriteDumpFile) {
//     size_t num_layers = 1;
//     size_t num_deploy_experts = 1;
//     size_t world_size = 1;
//     size_t rank = 0;

//     npu_count = createTensor(num_layers, num_deploy_experts);
//     ClusterActivation ca(npu_count, 1000, num_layers, num_deploy_experts, 1, world_size, world_size, rank);
//     ca.stop_thread();
//     ca.setDumpDir(dump_dir);

//     int64_t* delta_counts = static_cast<int64_t*>(ca.get_total_count_ptr());
//     delta_counts[0] = 5;
//     ca.updateDeltaActivationCount();

//     size_t dump_count = 1;
//     ca.dumpActivationCounts(dump_count);

//     delta_counts[0] = 10;
//     ca.updateDeltaActivationCount();
//     ca.dumpActivationCounts(dump_count);

//     std::string filename = dump_dir + "/activation_counts_recordstep_" + std::to_string(dump_count) + "_rank_" + std::to_string(ca.get_rank()) + ".txt";
//     FILE* file = fopen(filename.c_str(), "r");
//     ASSERT_TRUE(file != nullptr);
//     fclose(file);

//     std::ifstream inFile(filename);
//     std::string line;
//     std::getline(inFile, line);
//     EXPECT_EQ(line, "10\t");
// }

// // Test 4: Verify directory creation
// TEST_F(ClusterActivationDumpTest, DirectoryCreation) {
//     size_t num_layers = 1;
//     size_t num_deploy_experts = 1;
//     size_t world_size = 1;
//     size_t rank = 0;

//     std::string non_existing_dump_dir = "./non_existing_dir";
//     npu_count = createTensor(num_layers, num_deploy_experts);
//     ClusterActivation ca(npu_count, 1000, num_layers, num_deploy_experts, 1, world_size, world_size, rank);
//     ca.stop_thread();
//     ca.setDumpDir(non_existing_dump_dir);

//     int64_t* delta_counts = static_cast<int64_t*>(ca.get_total_count_ptr());
//     delta_counts[0] = 5;
//     ca.updateDeltaActivationCount();

//     size_t dump_count = 1;
//     ca.dumpActivationCounts(dump_count);

//     std::string filename = non_existing_dump_dir + "/activation_counts_recordstep_" + std::to_string(dump_count) + "_rank_" + std::to_string(ca.get_rank()) + ".txt";
//     FILE* file = fopen(filename.c_str(), "r");
//     ASSERT_TRUE(file != nullptr);
//     fclose(file);

//     std::ifstream inFile(filename);
//     std::string line;
//     std::getline(inFile, line);
//     EXPECT_EQ(line, "5\t");
// }

// // Test 5: Verify invalid directory handling
// TEST_F(ClusterActivationDumpTest, InvalidDirectory) {
//     size_t num_layers = 1;
//     size_t num_deploy_experts = 1;
//     size_t world_size = 1;
//     size_t rank = 0;

//     std::string invalid_dump_dir = "./invalid_dir/invalid_subdir";
//     npu_count = createTensor(num_layers, num_deploy_experts);
//     ClusterActivation ca(npu_count, 1000, num_layers, num_deploy_experts, 1, world_size, world_size, rank);
//     ca.stop_thread();
//     ca.setDumpDir(invalid_dump_dir);

//     int64_t* delta_counts = static_cast<int64_t*>(ca.get_total_count_ptr());
//     delta_counts[0] = 5;
//     ca.updateDeltaActivationCount();

//     size_t dump_count = 1;
//     EXPECT_NO_THROW({
//         ca.dumpActivationCounts(dump_count);
//     });

//     std::string filename = invalid_dump_dir + "/activation_counts_recordstep_" + std::to_string(dump_count) + "_rank_" + std::to_string(ca.get_rank()) + ".txt";
//     FILE* file = fopen(filename.c_str(), "r");
//     EXPECT_TRUE(file == nullptr);
//     if (file != nullptr) {
//         fclose(file);
//     }
// }

// // Test 6: Verify behavior when dump directory is removed during dump
// TEST_F(ClusterActivationDumpTest, DumpDirRemovedDuringDump) {
//     size_t num_layers = 1;
//     size_t num_deploy_experts = 1;
//     size_t world_size = 1;
//     size_t rank = 0;

//     npu_count = createTensor(num_layers, num_deploy_experts);
//     ClusterActivation ca(npu_count, 1000, num_layers, num_deploy_experts, 1, world_size, world_size, rank);
//     ca.stop_thread();
//     ca.setDumpDir(dump_dir);

//     int64_t* delta_counts = static_cast<int64_t*>(ca.get_total_count_ptr());
//     delta_counts[0] = 5;
//     ca.updateDeltaActivationCount();

//     size_t dump_count = 1;

//     std::thread remove_thread([&](){
//         remove_dir(dump_dir);
//     });

//     remove_thread.join();

//     EXPECT_NO_THROW({
//         ca.dumpActivationCounts(dump_count);
//     });

//     std::string filename = dump_dir + "/activation_counts_recordstep_" + std::to_string(dump_count) + "_rank_" + std::to_string(ca.get_rank()) + ".txt";
//     FILE* file = fopen(filename.c_str(), "r");
//     EXPECT_TRUE(file == nullptr);
//     if (file != nullptr) {
//         fclose(file);
//     }
// }

// // Test 7: Verify multi-threaded dump
// TEST_F(ClusterActivationDumpTest, MultiThreadedDump) {
//     size_t num_layers = 3;
//     size_t num_deploy_experts = 4;
//     const size_t world_size = 4;
//     const size_t num_threads = world_size;

//     std::vector<std::thread> threads;
//     std::vector<ClusterActivation*> cas(world_size);
//     std::vector<int64_t*> delta_counts(world_size);

//     for (size_t rank = 0; rank < world_size; ++rank) {
//         npu_count = createTensor(num_layers, num_deploy_experts);
//         cas[rank] = new ClusterActivation(npu_count, 1000, num_layers, num_deploy_experts, 1, world_size, world_size, rank);
//         cas[rank]->stop_thread();
//         cas[rank]->setDumpDir(dump_dir);
//         delta_counts[rank] = static_cast<int64_t*>(cas[rank]->get_total_count_ptr());
//         for (size_t i = 0; i < num_layers * num_deploy_experts; ++i) {
//             delta_counts[rank][i] = rank + 1;
//         }
//         cas[rank]->updateDeltaActivationCount();
//     }

//     size_t dump_count = 1;

//     for (size_t rank = 0; rank < num_threads; ++rank) {
//         threads.emplace_back([&, rank] {
//             cas[rank]->dumpActivationCounts(dump_count);
//         });
//     }

//     for (auto& th : threads) {
//         th.join();
//     }

//     for (size_t rank = 0; rank < world_size; ++rank) {
//         std::string filename = dump_dir + "/activation_counts_recordstep_" + std::to_string(dump_count) + "_rank_" + std::to_string(rank) + ".txt";
//         FILE* file = fopen(filename.c_str(), "r");
//         ASSERT_TRUE(file != nullptr);
//         fclose(file);

//         std::ifstream inFile(filename);
//         std::string expected_content = std::to_string(rank + 1) + "\t" + std::to_string(rank + 1) + "\t" + std::to_string(rank + 1) + "\t" + std::to_string(rank + 1) + "\t\n" +
//                                        std::to_string(rank + 1) + "\t" + std::to_string(rank + 1) + "\t" + std::to_string(rank + 1) + "\t" + std::to_string(rank + 1) + "\t\n" +
//                                        std::to_string(rank + 1) + "\t" + std::to_string(rank + 1) + "\t" + std::to_string(rank + 1) + "\t" + std::to_string(rank + 1) + "\t\n";
//         std::string actual_content((std::istreambuf_iterator<char>(inFile)), std::istreambuf_iterator<char>());
//         EXPECT_EQ(actual_content, expected_content);
//     }

//     for (size_t rank = 0; rank < world_size; ++rank) {
//         delete cas[rank];
//     }
// }

// int main(int argc, char **argv) {
//     testing::InitGoogleTest(&argc, argv);
//     return RUN_ALL_TESTS();
// }