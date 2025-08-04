// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#pragma once

#ifndef PLACEMENT_H
#define PLACEMENT_H

#include "expert_activation.h"
#include "moe_weights.h"
#include "placement_mapping.h"
#include "placement_optimizer.h"
#include <assert.h>
#include <atomic>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <iostream>
#include <mutex>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

class Placement {
  private:
    MoEWeights *moe_weight_;         // Pointer to MoE weights
    int rank_;                       // Global device ID
    int world_size_;                 // Total number of global devices
    int hccl_comm_world_size_;       // HCCL communication world size
    int num_devices_per_host_;       // Number of devices per host
    ClusterActivation *activations_; // Pointer to cluster activations
    PlacementMapping *mapping_;      // Pointer to placement mapping
    PlacementOptimizer *optimizer_;  // Pointer to placement optimizer
    int num_layers_;                 // Number of layers
    int num_experts_;                // Number of logical experts, e.g., 256
    int num_deploy_experts_; // Number of physically deployed experts, e.g., 256
                             // + 16 (redundant)
    int num_deploy_experts_per_rank_; // Number of physically deployed experts
                                      // per rank, e.g., 17 + 1 (redundant)
    std::thread worker_thread_;       // Main worker thread
    std::thread init_thread_;         // Initialization thread
    std::atomic<bool> should_stop_{false}; // Flag to stop threads
    std::atomic<bool> should_stop_init_{
        false}; // Flag to stop initialization thread
    std::atomic<bool> should_pause_{false}; // Flag to pause threads
    mutable std::mutex mtx_;                // Mutex for thread safety
    std::atomic<bool> sub_thread_is_changing_{
        false}; // Flag to indicate if sub-thread is changing
    Distribution *dist_ptr_ =
        nullptr; // Distributed communication variable for weights
    std::vector<bool> is_layer_update; // Flags to track layer updates
    bool enable_dynamic_ = false;      // Flag to enable dynamic placement

  public:
    Placement()
        : moe_weight_(nullptr), rank_(0), world_size_(0),
          num_devices_per_host_(0), activations_(nullptr), mapping_(nullptr),
          optimizer_(nullptr), num_layers_(0), num_experts_(0),
          num_deploy_experts_(0), num_deploy_experts_per_rank_(0) {}

    mutable size_t dump_count_ = 0; // Counter for dump operations
    void dump_count_addone() const {
        dump_count_ = dump_count_ + 1;
    } // Increment dump counter

    Placement(int rank, int world_size, int hccl_comm_world_size,
              int num_devices_per_host, ClusterActivation *activation,
              PlacementMapping *placement_mapping, char *root_info,
              bool enable_dynamic);

    Placement(int rank, int world_size, int num_devices_per_host,
              ClusterActivation *activation, size_t expert_mapping_ptr,
              std::vector<int64_t> shape, int dtype,
              size_t placement_pattern_ptr,
              std::vector<int64_t> placement_shape, int placement_dtype);

    // Overloaded constructor for unit testing
    Placement(int rank, int world_size, int num_devices_per_host,
              ClusterActivation *activations,
              size_t expert_mapping_ptr, // Used as selector_ptr
              std::vector<int64_t> expert_shape, int expert_dtype,
              size_t placement_pattern_ptr,
              std::vector<int64_t> placement_shape, int placement_dtype,
              int max_redundant_per_expert, int max_num_deployed_expert,
              MoEWeights *custom_moe_weights = nullptr);

    ~Placement();

    bool get_subthread_is_changing() const {
        return sub_thread_is_changing_;
    } // Get sub-thread changing status

    void initialize_components(
        char *root_info); // Initialize components with root info
    void initialize_components(
        size_t expert_mapping_ptr, std::vector<int64_t> shape, int dtype,
        size_t placement_pattern_ptr, std::vector<int64_t> placement_shape,
        int placement_dtype); // Initialize components with mapping and pattern
    // Overloaded initialize_components for new constructor
    void initialize_components(size_t selector_ptr,
                               std::vector<int64_t> placement_shape,
                               int placement_dtype,
                               size_t placement_pattern_ptr,
                               int max_redundant_per_expert,
                               int max_num_deployed_expert,
                               MoEWeights *custom_moe_weights);
    void check_shm_weights(); // Check shared memory weights
    void placement_manager(
        aclrtContext currentContext); // Manage placement operations
    void replace_redundant_experts(
        int layer_id); // Replace redundant experts for a given layer

    // Thread control related operations
    void start_thread(); // Start worker thread
    void stop_thread();  // Stop worker thread
    void reset_layer_update() {
        for (size_t idx = 0; idx < is_layer_update.size(); ++idx) {
            is_layer_update[idx] = false;
        }
    } // Reset layer update flags
    std::vector<bool> get_layer_update() const {
        return is_layer_update;
    } // Get layer update flags
    ClusterActivation *get_activations() const {
        return activations_;
    } // Get cluster activations
    PlacementMapping *get_mapping() const {
        return mapping_;
    } // Get placement mapping
    PlacementOptimizer *get_optimizer() const {
        return optimizer_;
    } // Get placement optimizer

    int get_num_layers() const { return num_layers_; } // Get number of layers
    int get_rank() const { return rank_; }             // Get rank
    int get_world_size() const { return world_size_; } // Get world size
    int get_num_experts() const {
        return num_experts_;
    } // Get number of experts
    int get_num_deploy_experts() const {
        return num_deploy_experts_;
    } // Get number of deployed experts
    int get_num_deploy_experts_per_rank() const {
        return num_deploy_experts_per_rank_;
    } // Get number of deployed experts per rank
    int get_num_devices_per_host() const {
        return num_devices_per_host_;
    } // Get number of devices per host
    bool is_redundant_share_expert_rank() const {
        return rank_ >= world_size_;
    } // Check if rank is for redundant shared experts

    std::thread &get_worker_thread() {
        return worker_thread_;
    } // Return reference to worker thread (std::thread is non-copyable)
    std::thread &get_init_thread() {
        return init_thread_;
    } // Return reference to initialization thread (std::thread is non-copyable)
    bool get_should_stop() const {
        return should_stop_.load();
    } // Get stop flag value (std::atomic requires load())
    MoEWeights *get_moe_weights() const {
        return moe_weight_;
    } // Get MoE weights
    std::unique_lock<std::mutex> acquire_lock() const {
        return std::unique_lock<std::mutex>(mtx_);
    }
    Distribution *get_distribution() const { return dist_ptr_; }
    void placement_handle_instrucions(
        std::vector<ChangeInstruction> changeInstructions_this_rank);
    void placement_handle_one_batch(
        std::vector<ChangeInstruction> changeInstructions);
    bool check_instructions(std::vector<ChangeInstruction> insts);
    void reorder_instructions(std::vector<ChangeInstruction> in,
                              std::vector<ChangeInstruction> &out);
    void merge_instructions(std::vector<ChangeInstruction> &in);
    bool is_mergeful_and_merged(std::vector<std::vector<int>> &rank_used,
                                int layer_1, int layer_2);
    std::atomic<bool> buf_ready_flag_{false};
};

#endif // PLACEMENT_H