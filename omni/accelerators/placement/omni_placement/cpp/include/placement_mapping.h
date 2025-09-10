// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#pragma once

#ifndef PLACEMENT_MAPPING_H
#define PLACEMENT_MAPPING_H

#include "distribution.h"
#include "tensor.h"
#include <acl/acl.h>
#include <cmath>
#include <map>
#include <memory> // For std::unique_ptr
#include <stdexcept>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <vector>

/**
 * @class PlacementMapping
 * @brief Manages the mapping and placement of expert models across distributed
 * computing devices
 *
 * This class handles the distribution and redundancy of expert models in a
 * multi-device environment for large language model inference, with support for
 * redundancy and remapping.
 */
class PlacementMapping {
  protected:
    int rank_;        // Global device ID in the distributed system
    int world_size_;  // Total number of devices in the distributed system
    int num_experts_; // Number of logical experts (e.g., 256)
    int num_deploy_experts_; // Number of physically deployed experts, including
                             // redundant ones (e.g., 256 + 16)
    int num_devices_per_host_;   // Number of devices on each host/node
    int num_layers_;             // Number of model layers that have experts
    int num_experts_per_device_; // Number of experts assigned to each device
                                 // (without redundancy)
    int num_deploy_experts_per_device_;  // Number of experts assigned to each
                                         // device (with redundancy)
    Tensor selector_;                    // Tensor for expert selection
    std::vector<int32_t> selector_host_; // Host-side representation of selector
    int32_t *placement_pattern_;       // DRAM pointer to placement pattern data
    int placement_pattern_dtype_;      // Data type of placement pattern tensor
    int32_t max_redundant_per_rank_;   // Number of redundant experts per rank
    int32_t max_redundant_per_expert_; // Maximum number of redundant instances
                                       // per expert
    std::vector<std::vector<std::vector<int>>>
        placement_pattern_vector_; // C++ representation of placement pattern

    std::vector<int32_t> pos_to_ep_;

    aclrtStream stream_; // 用于mapping同步更新的Stream
    std::vector<int32_t> expert_id_deployed_nums_host_;
    Tensor expert_id_deployed_nums_;

    bool enable_rank_round_robin_ = false;

  private:
    /**
     * @brief Converts tensor data to a 3D vector of integers
     * @return 3D vector containing placement pattern data
     */
    std::vector<std::vector<std::vector<int>>>
    torch_tensor_to_3d_vector_int32();

    /**
     * @brief Loads placement pattern from a binary file
     * @param filename Path to the binary file
     * @return 3D vector containing the loaded placement pattern
     */
    std::vector<std::vector<std::vector<int>>>
    load_placement_pattern_from_file(const char *filename);

    /**
     * @brief Initializes the placement pattern
     * @param placement_pattern_filename Path to the placement pattern file
     * @param placement_pattern_ptr Pointer to placement pattern data in memory
     * @param placement_shape Shape of the placement pattern tensor
     */
    void init_placement_pattern(const std::string &placement_pattern_filename,
                                size_t placement_pattern_ptr,
                                std::vector<int64_t> placement_shape);

  public:
    /**
     * @brief Constructor for PlacementMapping
     * @param placement_pattern_filename Path to the binary file containing
     * placement pattern (used if placement_pattern_ptr is empty)
     * @param rank Current device's rank in the distributed system
     * @param num_devices_per_host Number of devices per host/node
     * @param max_redundant_per_expert Maximum number of redundant instances per
     * expert
     * @param max_num_deployed_expert Number of deployed experts per layer
     * @param placement_pattern_ptr Pointer to placement pattern data in memory
     * (can be nullptr if using file)
     * @param pattern_shape Shape of the placement pattern tensor (used if
     * placement_pattern_ptr is not nullptr)
     * @param selector_ptr Mapping of expert ID to its global position
     */
    PlacementMapping(const std::string &placement_pattern_filename, int rank,
                     int num_devices_per_host, int max_redundant_per_expert,
                     int max_num_deployed_expert, size_t placement_pattern_ptr,
                     std::vector<int64_t> pattern_shape, size_t selector_ptr,
                     bool enable_rank_round_robin,
                     size_t num_redundant_per_expert_ptr);

    /**
     * @brief Destructor for PlacementMapping
     */
    virtual ~PlacementMapping();

    // Getter methods for class properties
    int get_rank() { return rank_; } // Get the rank of the current device
    int get_world_size() {
        return world_size_;
    } // Get the total number of devices
    int get_num_layers() { return num_layers_; } // Get the number of layers
    int get_num_experts() {
        return num_experts_;
    } // Get the number of logical experts
    int get_num_deploy_experts() {
        return num_deploy_experts_;
    } // Get the number of deployed experts
    int get_num_devices_per_host() {
        return num_devices_per_host_;
    } // Get the number of devices per host

    /**
     * @brief Gets the number of redundant instances for a specific expert
     * @param layer_id The layer ID
     * @param expert_id The expert ID
     * @return Number of redundant instances
     */
    int32_t get_redundant_count(int32_t layer_id, int32_t expert_id);

    /**
     * @brief Gets the expert ID at a specific position
     * @param layer_id The layer ID
     * @param position_id The position ID
     * @return The expert ID
     */
    int32_t get_position_expert_id(int32_t layer_id, int32_t position_id);

    /**
     * @brief Initializes the mapping of deployed positions to logical expert
     * IDs
     */
    void init_DeployedPositionToLogisticsIdMapping();

    /**
     * @brief Releases the mapping of deployed positions to logical expert IDs
     */
    void release_DeployedPositionToLogisticsIdMapping();

    /**
     * @brief Updates the global deployed position to logical expert ID mapping
     * @param global_synchronize_mapping_info Information for synchronized
     * mapping update
     * @param num_info Number of information elements
     * @param is_layer_update Flags indicating layer updates
     * @return True if update is successful, false otherwise
     */
    bool checkUpdateIsValied(size_t layer_id, int expert_id, int ops);

    /**
     * @brief Gets the global position offset for a given layer and position
     * @param layer_id The layer ID
     * @param global_position_id_this_layer The global position ID in the layer
     * @return The global position offset
     */
    int getGlobalPositionOffset(int layer_id,
                                int global_position_id_this_layer);

    /**
     * @brief Gets the maximum number of redundant experts per rank
     * @return The maximum number of redundant experts per rank
     */
    int get_num_redundant_per_rank() { return max_redundant_per_rank_; }
    bool checkPositionIsConsistency(size_t layer_id, size_t global_position,
                                    int expert_id);

    /**
     * @brief Gets the global deployed position to logical expert ID mapping
     * @return The mapping vector
     */
    std::vector<int32_t>
    get_global_deployed_position_to_logistics_id_mapping() const {
        return pos_to_ep_;
    }

    int32_t get_expert_id(int layer_id, int global_position_id_this_layer) {
        size_t global_offset =
            getGlobalPositionOffset(layer_id, global_position_id_this_layer);
        return pos_to_ep_[global_offset];
    }

    /**
     * @brief Gets the maximum number of redundant instances per expert
     * @return The maximum number of redundant instances per expert
     */
    int get_max_redundant_per_expert() const {
        return max_redundant_per_expert_;
    }

    /**
     * @brief Updates the selector with layer update flags
     * @param is_layer_update Flags indicating layer updates
     */
    void update_selector(std::vector<bool> is_layer_update);

    /**
     * @brief Updates the selector for a specific layer
     * @param layer_id The layer ID
     * @param finish_table Table of finished operations
     * @param same_host_candidates Candidates on the same host
     * @param distant_candidates Candidates on distant hosts
     */
    void update_selector_layer(
        int layer_id, std::vector<int> finish_table,
        std::vector<std::vector<int32_t>> same_host_candidates,
        std::vector<std::vector<int32_t>> distant_candidates);

    /**
     * @brief Gets the selector tensor
     * @return The selector tensor
     */
    Tensor get_selector() { return selector_; }

    /**
     * @brief Sets the rank of the current device
     * @param rank The rank to set
     */
    void set_rank(int rank) { rank_ = rank; }

    /**
     * @brief Initializes the selector
     * @param selector_ptr Pointer to selector data
     */
    void init_selector(size_t selector_ptr);
    void update_pos_to_ep(int layer_id, int position_offset, int expert_id);
};

#endif // PLACEMENT_MAPPING_H