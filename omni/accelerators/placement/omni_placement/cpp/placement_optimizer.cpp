// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#include "placement_optimizer.h"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>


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
            "无效的初始化参数：placement_mapping 或 clusterActivation 为空");
    }
    if (num_layers_ <= 0 || world_size_ <= 0 || num_experts_ <= 0) {
        throw std::runtime_error("无效的初始化参数：层数、秩数或专家数不合法");
    }
    if (expert_redundant_limit_ < 0) {
        throw std::runtime_error(
            "专家冗余上限不合法：max_redundant_count 必须大于或等于 1");
    }

    if (num_experts_ % world_size_ != 0) {
        throw std::runtime_error("专家数 " + std::to_string(num_experts_) +
                                 " 不能被秩数 " + std::to_string(world_size_) +
                                 " 整除");
    }
    num_experts_per_rank_ = num_experts_ / world_size_;
    if (num_experts_per_rank_ <= 0) {
        throw std::runtime_error("每秩专家数不合法");
    }

    load_balancer_ = new ExpertLoadBalancer(
        num_layers_, world_size_, num_experts_per_rank_,
        num_redundant_per_rank_, expert_redundant_limit_, rank_);

    greedy_load_balancer_ = new GreedyExpertLoadBalancer(
        num_layers_, world_size_, num_experts_,
        placement_mapping ? placement_mapping->get_num_deploy_experts() : 0,
        expert_redundant_limit_, rank_);
}

PlacementOptimizer::~PlacementOptimizer() {
    delete load_balancer_;
    delete greedy_load_balancer_;
}

void PlacementOptimizer::extract_input_data(std::vector<int> &placement,
                                            std::vector<int64_t> &activations) {
    int max_slots_per_rank = num_experts_per_rank_ + num_redundant_per_rank_;
    int expected_size = num_layers_ * world_size_ * max_slots_per_rank;

    auto global_mapping =
        placement_mapping_
            ->get_global_deployed_position_to_logistics_id_mapping();
    if (static_cast<int>(global_mapping.size()) != expected_size) {
        throw std::runtime_error(
            "globalDeployedPositionToLogisticsIdMappingHost_ 大小 " +
            std::to_string(global_mapping.size()) + " 与预期大小 " +
            std::to_string(expected_size) + " 不匹配");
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

    // 调试：验证输入 placement
    auto validate_all_experts_present = [&](const std::vector<int> &placement) {
        std::vector<int> expert_counts(num_experts_, 0);
        for (int i = 0; i < placement.size(); ++i) {
            int expert_id = placement[i];
            if (expert_id != -1) {
                if (expert_id < 0 || expert_id >= num_experts_) {
                    return false;
                }
                expert_counts[expert_id]++;
            }
        }
        return std::all_of(expert_counts.begin(), expert_counts.end(),
                           [](int count) { return count >= 1; });
    };

    if (!validate_all_experts_present(placement)) {
        std::cerr << "警告：输入 placement 缺少某些专家或包含无效 ID"
                  << std::endl;
    }
}

std::pair<std::vector<ChangeInstruction>, std::vector<int>>
PlacementOptimizer::generate_layer_instructions(std::vector<int> &current_f,
                                                const std::vector<int> &g,
                                                int layer_idx, int num_ranks,
                                                int max_slots_per_rank,
                                                int num_experts) {
    std::vector<ChangeInstruction> instructions;
    std::vector<int> tmp_placement(num_ranks * max_slots_per_rank, -1);
    std::vector<int> rearrange_g(num_ranks * max_slots_per_rank, -1);

    // 第一步：构造 rearrange_g（支持重复专家 ID）
    for (int rank = 0; rank < num_ranks; ++rank) {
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
            intersection_count[expert] =
                std::min(count_f[expert], count_g[expert]);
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

    // 验证 rearrange_g 的有效性
    auto validate_all_experts_present = [&](const std::vector<int> &placement) {
        std::vector<int> expert_counts(num_experts, 0);
        for (int i = 0; i < placement.size(); ++i) {
            int expert_id = placement[i];
            if (expert_id != -1) {
                if (expert_id < 0 || expert_id >= num_experts) {
                    return false;
                }
                expert_counts[expert_id]++;
            }
        }
        return std::all_of(expert_counts.begin(), expert_counts.end(),
                           [](int count) { return count >= 1; });
    };

    if (!validate_all_experts_present(rearrange_g)) {
        std::cerr << "错误：rearrange_g 缺少某些专家，层 " << layer_idx
                  << std::endl;
        return {{}, {}};
    }

    // 等价性检查：使用 vector 计数比较
    for (int rank = 0; rank < num_ranks; ++rank) {
        std::vector<int> count_g_vec(num_experts, 0);
        std::vector<int> count_rearrange_g(num_experts, 0);
        int start_idx = rank * max_slots_per_rank;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (g[i] != -1)
                count_g_vec[g[i]]++;
            if (rearrange_g[i] != -1)
                count_rearrange_g[rearrange_g[i]]++;
        }
        if (count_g_vec != count_rearrange_g) {
            std::cerr << "错误：rearrange_g 在 rank " << rank
                      << " 与 g 不等价（计数不同），层 " << layer_idx
                      << std::endl;
            return {{}, {}};
        }
    }

    // 第二步：生成 max_slots_per_rank 轮指令
    std::vector<int> rank_comm(num_ranks, 0);
    for (int round = 0; round < max_slots_per_rank; ++round) {
        for (int rank = 0; rank < num_ranks; ++rank) {
            int target_global_position = rank * max_slots_per_rank + round;
            int current_expert = current_f[target_global_position];
            int target_expert = rearrange_g[target_global_position];

            if (current_expert != target_expert) {
                if (target_expert != -1) {
                    ChangeInstruction instr;
                    instr.layer_idx = layer_idx;
                    instr.type = OperationType::ADD;
                    instr.source_expert_id = target_expert;
                    instr.target_expert_id = current_expert;
                    instr.target_rank = rank;
                    instr.target_global_position = target_global_position;
                    instr.round = round + 1;

                    std::vector<std::pair<int, int>> candidates;
                    for (int r = 0; r < num_ranks; ++r) {
                        int pos = -1;
                        int start_idx = r * max_slots_per_rank;
                        for (int i = start_idx;
                             i < start_idx + max_slots_per_rank; ++i) {
                            if (current_f[i] == target_expert) {
                                pos = i;
                                break;
                            }
                        }
                        if (pos != -1) {
                            candidates.emplace_back(rank_comm[r], r);
                        }
                    }
                    if (candidates.empty()) {
                        std::cerr << "错误：无法找到专家 " << target_expert
                                  << " 的位置，层 " << layer_idx << std::endl;
                        return {{}, {}};
                    }
                    std::stable_sort(candidates.begin(), candidates.end(),
                                     [](const auto &a, const auto &b) {
                                         return a.first < b.first;
                                     });
                    int source_rank = candidates[0].second;
                    int source_pos = -1;
                    for (int i = source_rank * max_slots_per_rank;
                         i < (source_rank + 1) * max_slots_per_rank; ++i) {
                        if (current_f[i] == target_expert) {
                            source_pos = i;
                            break;
                        }
                    }
                    instr.source_rank = source_rank;
                    instr.source_global_position = source_pos;
                    rank_comm[rank]++;
                    rank_comm[source_rank]++;

                    instructions.push_back(instr);
                    tmp_placement[target_global_position] = target_expert;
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

    // 验证 tmp_placement 的等价性和有效性
    for (int rank = 0; rank < num_ranks; ++rank) {
        std::vector<int> count_g_vec(num_experts, 0);
        std::vector<int> count_tmp(num_experts, 0);
        int start_idx = rank * max_slots_per_rank;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (g[i] != -1)
                count_g_vec[g[i]]++;
            if (tmp_placement[i] != -1)
                count_tmp[tmp_placement[i]]++;
        }
        if (count_g_vec != count_tmp) {
            std::cerr << "错误：tmp_placement 在 rank " << rank
                      << " 与 g 不等价（计数不同），层 " << layer_idx
                      << std::endl;
            return {{}, {}};
        }
    }

    if (!validate_all_experts_present(tmp_placement)) {
        std::cerr << "错误：tmp_placement 缺少某些专家，层 " << layer_idx
                  << std::endl;
        return {{}, {}};
    }

    return {instructions, tmp_placement};
}

std::vector<ChangeInstruction> PlacementOptimizer::process_greedy_instructions(
    const std::vector<ChangeInstruction> &greedy_instructions,
    const std::vector<int> &placement, int max_slots_per_rank,
    int num_experts) {
    std::vector<ChangeInstruction> final_instructions;

    std::vector<std::vector<ChangeInstruction>> instructions_per_layer(
        num_layers_);
    for (const auto &instr : greedy_instructions) {
        if (instr.layer_idx < 0 || instr.layer_idx >= num_layers_)
            continue;
        instructions_per_layer[instr.layer_idx].push_back(instr);
    }

    for (int layer_idx = 0; layer_idx < num_layers_; ++layer_idx) {
        int layer_offset = layer_idx * world_size_ * max_slots_per_rank;
        std::vector<int> f(placement.begin() + layer_offset,
                           placement.begin() + layer_offset +
                               world_size_ * max_slots_per_rank);

        std::vector<int> current_placement = f;

        for (const auto &instr : instructions_per_layer[layer_idx]) {
            if (instr.type == OperationType::SWAP) {
                int source_idx = instr.source_global_position;
                int target_idx = instr.target_global_position;
                std::swap(current_placement[source_idx],
                          current_placement[target_idx]);
            } else if (instr.type == OperationType::ADD) {
                int target_idx = instr.target_global_position;
                current_placement[target_idx] = instr.source_expert_id;
            } else if (instr.type == OperationType::REMOVE) {
                int target_idx = instr.target_global_position;
                current_placement[target_idx] = -1;
            }
        }

        std::vector<int> g = current_placement;
        std::vector<int> tmp_f = f;
        auto [layer_instructions, tmp_placement] = generate_layer_instructions(
            tmp_f, g, layer_idx, world_size_, max_slots_per_rank, num_experts);

        std::vector<int> rank_batch(world_size_, 0);
        for (auto &instr : layer_instructions) {
            if (instr.type == OperationType::ADD) {
                rank_batch[instr.source_rank]++;
                rank_batch[instr.target_rank]++;
                int max_count =
                    std::max({rank_batch[instr.source_rank] - 1,
                              rank_batch[instr.target_rank] - 1, 0});
                instr.batch = max_count / 4;
            } else if (instr.type == OperationType::REMOVE) {
                int max_count = std::max(rank_batch[instr.target_rank] - 1, 0);
                instr.batch = max_count / 4;
            }
        }

        std::vector<std::pair<ChangeInstruction, size_t>> indexed_instructions;
        for (size_t i = 0; i < layer_instructions.size(); ++i) {
            indexed_instructions.emplace_back(layer_instructions[i], i);
        }
        std::stable_sort(indexed_instructions.begin(),
                         indexed_instructions.end(),
                         [](const auto &a, const auto &b) {
                             return a.first.batch < b.first.batch;
                         });
        std::vector<ChangeInstruction> sorted_instructions;
        for (const auto &[instr, idx] : indexed_instructions) {
            sorted_instructions.push_back(instr);
        }
        layer_instructions = sorted_instructions;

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

    std::vector<ChangeInstruction> greedy_instructions =
        greedy_load_balancer_->optimize_and_generate_instructions(placement,
                                                                  activations);
    int max_slots_per_rank = num_experts_per_rank_ + num_redundant_per_rank_;
    int num_experts = world_size_ * num_experts_per_rank_;
    return process_greedy_instructions(greedy_instructions, placement,
                                       max_slots_per_rank, num_experts);
}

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