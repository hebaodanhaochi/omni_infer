// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "placement_optimizer.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>

// Constructor for PlacementOptimizer
PlacementOptimizer::PlacementOptimizer(PlacementMapping *placement_mapping,
                                       ClusterActivation *clusterActivation)
    : placement_mapping_(placement_mapping),
      clusterActivation_(clusterActivation),
      num_layers_(placement_mapping ? placement_mapping->get_num_layers() : 0),
      rank_(placement_mapping ? placement_mapping->get_rank() : 0),
      world_size_(placement_mapping ? placement_mapping->get_world_size() : 0),
      num_experts_(placement_mapping ? placement_mapping->get_num_experts()
                                     : 0),
      num_devices_per_host_(placement_mapping
                                ? placement_mapping->get_num_devices_per_host()
                                : 0),
      num_redundant_per_rank_(
          placement_mapping ? placement_mapping->get_num_redundant_per_rank()
                            : 0),
      expert_redundant_limit_(
          placement_mapping
              ? placement_mapping->get_max_redundant_per_expert() - 1
              : 0),
      load_balancer_(nullptr), greedy_load_balancer_(nullptr) {
    if (!placement_mapping_ || !clusterActivation_) {
        throw std::runtime_error(
            "Invalid initialization parameters: placement_mapping or "
            "clusterActivation is null");
    }
    if (num_layers_ <= 0 || world_size_ <= 0 || num_experts_ <= 0) {
        throw std::runtime_error("Invalid initialization parameters: number of "
                                 "layers, ranks, or experts is invalid");
    }
    if (expert_redundant_limit_ < 0) {
        throw std::runtime_error("Invalid expert redundancy limit: "
                                 "max_redundant_count must be at least 1");
    }

    if (num_experts_ % world_size_ != 0) {
        throw std::runtime_error(
            "Number of experts " + std::to_string(num_experts_) +
            " is not divisible by world size " + std::to_string(world_size_));
    }
    num_experts_per_rank_ = num_experts_ / world_size_;
    if (num_experts_per_rank_ <= 0) {
        throw std::runtime_error("Invalid number of experts per rank");
    }

    load_balancer_ = new ExpertLoadBalancer(
        num_layers_, world_size_, num_experts_per_rank_,
        num_redundant_per_rank_, expert_redundant_limit_, rank_);

    greedy_load_balancer_ = new GreedyExpertLoadBalancer(
        num_layers_, world_size_, num_experts_,
        placement_mapping ? placement_mapping->get_num_deploy_experts() : 0,
        expert_redundant_limit_, rank_);
}

// Destructor for PlacementOptimizer
PlacementOptimizer::~PlacementOptimizer() {
    delete load_balancer_;
    delete greedy_load_balancer_;
}

// Validates if all experts are present in the placement vector
bool PlacementOptimizer::validate_all_experts_present(
    const std::vector<int> &placement, int num_experts) {
    std::vector<int> expert_counts(num_experts, 0);
    for (int expert_id : placement) {
        if (expert_id != -1) {
            if (expert_id < 0 || expert_id >= num_experts) {
                return false;
            }
            expert_counts[expert_id]++;
        }
    }
    return std::all_of(expert_counts.begin(), expert_counts.end(),
                       [](int count) { return count >= 1; });
}

// Extracts input data for placement and activations
void PlacementOptimizer::extract_input_data(std::vector<int> &placement,
                                            std::vector<int64_t> &activations) {
    int max_slots_per_rank = num_experts_per_rank_ + num_redundant_per_rank_;
    int expected_size = num_layers_ * world_size_ * max_slots_per_rank;

    auto global_mapping =
        placement_mapping_
            ->get_global_deployed_position_to_logistics_id_mapping();
    if (static_cast<int>(global_mapping.size()) != expected_size) {
        throw std::runtime_error(
            "globalDeployedPositionToLogisticsIdMappingHost_ size " +
            std::to_string(global_mapping.size()) +
            " does not match expected size " + std::to_string(expected_size));
    }

    placement = global_mapping;
    activations.assign(expected_size, 0);

    clusterActivation_->updateShiftWindows(placement_mapping_);

    for (int layer_id = 0; layer_id < num_layers_; ++layer_id) {
        int layer_offset = layer_id * world_size_ * max_slots_per_rank;
        for (int rank = 0; rank < world_size_; ++rank) {
            for (int pos = 0; pos < max_slots_per_rank; ++pos) {
                int idx = layer_offset + rank * max_slots_per_rank + pos;
                int physical_pos = rank * max_slots_per_rank + pos;
                activations[idx] = clusterActivation_->getExpertActivationCount(
                    layer_id, physical_pos);
            }
        }
    }

    if (!validate_all_experts_present(placement, num_experts_)) {
        std::cerr << "Warning: Input placement is missing some experts or "
                     "contains invalid IDs"
                  << std::endl;
    }
}

// Constructs rearrange_g vector for a specific rank
void PlacementOptimizer::construct_rearrange_g_for_rank(
    std::vector<int> &rearrange_g, const std::vector<int> &current_f,
    const std::vector<int> &g, int rank, int max_slots_per_rank,
    int num_experts) {
    std::vector<int> count_f(num_experts, 0);
    std::vector<int> count_g(num_experts, 0);
    int start_idx = rank * max_slots_per_rank;
    for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
        if (current_f[i] != -1)
            count_f[current_f[i]]++;
        if (g[i] != -1)
            count_g[g[i]]++;
    }

    std::vector<int> intersection_count(num_experts, 0);
    std::vector<int> placed_intersection(num_experts, 0);
    for (int expert = 0; expert < num_experts; ++expert) {
        intersection_count[expert] = std::min(count_f[expert], count_g[expert]);
    }

    for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
        int expert = current_f[i];
        if (expert != -1 &&
            placed_intersection[expert] < intersection_count[expert]) {
            rearrange_g[i] = expert;
            placed_intersection[expert]++;
        }
    }

    std::vector<int> remaining_experts;
    for (int expert = 0; expert < num_experts; ++expert) {
        int extra = count_g[expert] - count_f[expert];
        if (extra > 0) {
            for (int k = 0; k < extra; ++k) {
                remaining_experts.push_back(expert);
            }
        }
    }

    size_t expert_idx = 0;
    for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
        if (rearrange_g[i] == -1 && expert_idx < remaining_experts.size()) {
            rearrange_g[i] = remaining_experts[expert_idx++];
        }
    }
}

// Validates equivalence between two placement vectors for a rank
bool PlacementOptimizer::validate_equivalence(
    const std::vector<int> &placement1, const std::vector<int> &placement2,
    int rank, int max_slots_per_rank, int num_experts) {
    std::vector<int> count1(num_experts, 0);
    std::vector<int> count2(num_experts, 0);
    int start_idx = rank * max_slots_per_rank;
    for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
        if (placement1[i] != -1)
            count1[placement1[i]]++;
        if (placement2[i] != -1)
            count2[placement2[i]]++;
    }
    return count1 == count2;
}

// Selects source rank and position for an optimized expert
bool PlacementOptimizer::select_source_for_expert(
    int optimized_expert, int layer_idx, const std::vector<int> &current_f,
    int num_ranks, int max_slots_per_rank, std::vector<int> &rank_comm,
    int &source_rank, int &source_pos) {
    std::vector<std::pair<int, int>> candidates;
    for (int r = 0; r < num_ranks; ++r) {
        int pos = -1;
        int start_idx = r * max_slots_per_rank;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (current_f[i] == optimized_expert) {
                pos = i;
                break;
            }
        }
        if (pos != -1) {
            candidates.emplace_back(rank_comm[r], r);
        }
    }
    if (candidates.empty()) {
        std::cerr << "Error: Could not find position for expert "
                  << optimized_expert << " in layer " << layer_idx << std::endl;
        return false;
    }
    std::stable_sort(
        candidates.begin(), candidates.end(),
        [](const auto &a, const auto &b) { return a.first < b.first; });
    source_rank = candidates[0].second;
    for (int i = source_rank * max_slots_per_rank;
         i < (source_rank + 1) * max_slots_per_rank; ++i) {
        if (current_f[i] == optimized_expert) {
            source_pos = i;
            return true;
        }
    }
    return false;
}

// Generates instructions for a single round of placement changes
void PlacementOptimizer::generate_round_instructions(
    std::vector<ChangeInstruction> &instructions,
    std::vector<int> &tmp_placement, const std::vector<int> &current_f,
    const std::vector<int> &rearrange_g, int layer_idx, int round,
    int num_ranks, int max_slots_per_rank, int num_experts,
    std::vector<int> &rank_comm) {
    for (int rank = 0; rank < num_ranks; ++rank) {
        int target_global_position = rank * max_slots_per_rank + round;
        int current_expert = current_f[target_global_position];
        int optimized_expert = rearrange_g[target_global_position];

        if (current_expert != optimized_expert) {
            if (optimized_expert != -1) {
                ChangeInstruction instr;
                instr.layer_idx = layer_idx;
                instr.type = OperationType::ADD;
                instr.source_expert_id = optimized_expert;
                instr.target_expert_id = current_expert;
                instr.target_rank = rank;
                instr.target_global_position = target_global_position;
                instr.round = round + 1;

                int source_rank, source_pos;
                if (!select_source_for_expert(optimized_expert, layer_idx,
                                              current_f, num_ranks,
                                              max_slots_per_rank, rank_comm,
                                              source_rank, source_pos)) {
                    instructions.clear();
                    tmp_placement.clear();
                    return;
                }

                instr.source_rank = source_rank;
                instr.source_global_position = source_pos;
                rank_comm[rank]++;
                rank_comm[source_rank]++;

                instructions.push_back(instr);
                tmp_placement[target_global_position] = optimized_expert;
            } else {
                ChangeInstruction instr;
                instr.layer_idx = layer_idx;
                instr.type = OperationType::REMOVE;
                instr.source_rank = -1;
                instr.source_expert_id = -1;
                instr.source_global_position = -1;
                instr.target_rank = rank;
                instr.target_expert_id = current_expert;
                instr.target_global_position = target_global_position;
                instr.round = round + 1;

                instructions.push_back(instr);
                tmp_placement[target_global_position] = -1;
            }
        } else {
            tmp_placement[target_global_position] = current_expert;
        }
    }
}

// Generates layer instructions for placement optimization
std::pair<std::vector<ChangeInstruction>, std::vector<int>>
PlacementOptimizer::generate_layer_instructions(std::vector<int> &current_f,
                                                const std::vector<int> &g,
                                                int layer_idx, int num_ranks,
                                                int max_slots_per_rank,
                                                int num_experts) {
    std::vector<ChangeInstruction> instructions;
    std::vector<int> tmp_placement(num_ranks * max_slots_per_rank, -1);
    std::vector<int> rearrange_g(num_ranks * max_slots_per_rank, -1);

    // Construct rearrange_g for all ranks
    for (int rank = 0; rank < num_ranks; ++rank) {
        construct_rearrange_g_for_rank(rearrange_g, current_f, g, rank,
                                       max_slots_per_rank, num_experts);
    }

    // Validate rearrange_g
    if (!validate_all_experts_present(rearrange_g, num_experts)) {
        std::cerr << "Error: rearrange_g is missing some experts in layer "
                  << layer_idx << std::endl;
        return {{}, {}};
    }

    // Validate equivalence of rearrange_g with g for each rank
    for (int rank = 0; rank < num_ranks; ++rank) {
        if (!validate_equivalence(g, rearrange_g, rank, max_slots_per_rank,
                                  num_experts)) {
            std::cerr << "Error: rearrange_g is not equivalent to g (different "
                         "counts) for rank "
                      << rank << " in layer " << layer_idx << std::endl;
            return {{}, {}};
        }
    }

    // Generate instructions for each round
    std::vector<int> rank_comm(num_ranks, 0);
    for (int round = 0; round < max_slots_per_rank; ++round) {
        generate_round_instructions(instructions, tmp_placement, current_f,
                                    rearrange_g, layer_idx, round, num_ranks,
                                    max_slots_per_rank, num_experts, rank_comm);
        if (instructions.empty() && tmp_placement.empty()) {
            return {{}, {}};
        }
    }

    // Validate tmp_placement
    for (int rank = 0; rank < num_ranks; ++rank) {
        if (!validate_equivalence(g, tmp_placement, rank, max_slots_per_rank,
                                  num_experts)) {
            std::cerr << "Error: tmp_placement is not equivalent to g "
                         "(different counts) for rank "
                      << rank << " in layer " << layer_idx << std::endl;
            return {{}, {}};
        }
    }

    if (!validate_all_experts_present(tmp_placement, num_experts)) {
        std::cerr << "Error: tmp_placement is missing some experts in layer "
                  << layer_idx << std::endl;
        return {{}, {}};
    }

    return {instructions, tmp_placement};
}

// Applies instructions to current placement for a layer
std::vector<int> PlacementOptimizer::apply_layer_instructions(
    const std::vector<int> &current_placement,
    const std::vector<ChangeInstruction> &instructions) {
    std::vector<int> new_placement = current_placement;
    for (const auto &instr : instructions) {
        if (instr.type == OperationType::SWAP) {
            int source_idx = instr.source_global_position;
            int target_idx = instr.target_global_position;
            std::swap(new_placement[source_idx], new_placement[target_idx]);
        } else if (instr.type == OperationType::ADD) {
            int target_idx = instr.target_global_position;
            new_placement[target_idx] = instr.source_expert_id;
        } else if (instr.type == OperationType::REMOVE) {
            int target_idx = instr.target_global_position;
            new_placement[target_idx] = -1;
        }
    }
    return new_placement;
}

// Processes greedy instructions for all layers
std::vector<ChangeInstruction> PlacementOptimizer::process_greedy_instructions(
    const std::vector<ChangeInstruction> &greedy_instructions,
    const std::vector<int> &placement, int max_slots_per_rank,
    int num_experts) {
    std::vector<ChangeInstruction> final_instructions;
    std::vector<std::vector<ChangeInstruction>> instructions_per_layer(
        num_layers_);

    // Group instructions by layer
    for (const auto &instr : greedy_instructions) {
        if (instr.layer_idx < 0 || instr.layer_idx >= num_layers_)
            continue;
        instructions_per_layer[instr.layer_idx].push_back(instr);
    }

    // Process each layer
    for (int layer_idx = 0; layer_idx < num_layers_; ++layer_idx) {
        int layer_offset = layer_idx * world_size_ * max_slots_per_rank;
        std::vector<int> f(placement.begin() + layer_offset,
                           placement.begin() + layer_offset +
                               world_size_ * max_slots_per_rank);

        std::vector<int> current_placement = f;
        std::vector<int> g = apply_layer_instructions(
            current_placement, instructions_per_layer[layer_idx]);
        std::vector<int> tmp_f = f;

        auto [layer_instructions, tmp_placement] = generate_layer_instructions(
            tmp_f, g, layer_idx, world_size_, max_slots_per_rank, num_experts);

        final_instructions.insert(final_instructions.end(),
                                  layer_instructions.begin(),
                                  layer_instructions.end());
    }

    return final_instructions;
}

std::vector<ChangeInstruction> PlacementOptimizer::optimize() {
    std::vector<int> placement;
    std::vector<int64_t> activations;
    extract_input_data(placement, activations);

    // Get optimized placement from load_balancer
    std::vector<int> optimized_placement =
        load_balancer_->optimize_placement(placement, activations);

    // Generate instructions from input placement to optimized placement
    int max_slots_per_rank = num_experts_per_rank_ + num_redundant_per_rank_;
    std::vector<ChangeInstruction> all_instructions;

    for (int layer_idx = 0; layer_idx < num_layers_; ++layer_idx) {
        int layer_offset = layer_idx * world_size_ * max_slots_per_rank;

        // Extract current and target placements for this layer
        std::vector<int> current_f(placement.begin() + layer_offset,
                                   placement.begin() + layer_offset +
                                       world_size_ * max_slots_per_rank);
        std::vector<int> g(optimized_placement.begin() + layer_offset,
                           optimized_placement.begin() + layer_offset +
                               world_size_ * max_slots_per_rank);

        // Generate instructions for this layer
        auto [layer_instructions, tmp_placement] =
            generate_layer_instructions(current_f, g, layer_idx, world_size_,
                                        max_slots_per_rank, num_experts_);

        // Add instructions directly without batch processing
        all_instructions.insert(all_instructions.end(),
                                layer_instructions.begin(),
                                layer_instructions.end());
    }
    //     std::vector<ChangeInstruction> greedy_instructions =
    //         greedy_load_balancer_->optimize_and_generate_instructions(placement,
    //                                                                   activations);
    //     int num_experts = world_size_ * num_experts_per_rank_;
    //     return process_greedy_instructions(greedy_instructions, placement,
    //                                        max_slots_per_rank, num_experts);
    return all_instructions;
}

// Optimizes placement with provided placement and activations
std::vector<ChangeInstruction>
PlacementOptimizer::optimize(std::vector<int> placement,
                             std::vector<int64_t> activations) {
    int max_slots_per_rank = num_experts_per_rank_ + num_redundant_per_rank_;
    int num_experts = world_size_ * num_experts_per_rank_;
    std::vector<ChangeInstruction> greedy_instructions =
        greedy_load_balancer_->optimize_and_generate_instructions(placement,
                                                                  activations);
    return process_greedy_instructions(greedy_instructions, placement,
                                       max_slots_per_rank, num_experts);
}