// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#define ENABLE_DEBUG 0
#include "expert_load_balancer.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>

using namespace std;

// Constructor: Initialize optimizer parameters with validation
ExpertLoadBalancer::ExpertLoadBalancer(int num_layers, int num_ranks,
                                       int num_experts_per_rank,
                                       int num_redundant_per_rank,
                                       int expert_redundant_limit, int rank)
    : num_layers_(num_layers), num_ranks_(num_ranks),
      num_experts_per_rank_(num_experts_per_rank),
      num_redundant_per_rank_(num_redundant_per_rank),
      expert_redundant_limit_(expert_redundant_limit), rank_(rank) {
    if (num_layers <= 0 || num_ranks <= 0 || num_experts_per_rank <= 0 ||
        num_redundant_per_rank < 0 || expert_redundant_limit < 0) {
        throw runtime_error("Invalid initialization parameters");
    }
}

// Get expert sets for each rank
vector<set<int>>
ExpertLoadBalancer::compute_rank_sets(const vector<int> &placement,
                                      int num_ranks, int max_slots_per_rank) {
    vector<set<int>> rank_sets(num_ranks);
    for (int r = 0; r < num_ranks; ++r) {
        int start_idx = r * max_slots_per_rank;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (placement[i] != -1) {
                rank_sets[r].insert(placement[i]);
            }
        }
    }
    return rank_sets;
}

// Find position of a specific expert in a rank
int ExpertLoadBalancer::find_position_with_expert(const vector<int> &placement,
                                                  int r, int k,
                                                  int max_slots_per_rank) {
    int start_idx = r * max_slots_per_rank;
    for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
        if (placement[i] == k)
            return i;
    }
    return -1;
}

// Find an empty position in a rank
int ExpertLoadBalancer::find_empty_position(const vector<int> &placement, int r,
                                            int max_slots_per_rank) {
    int start_idx = r * max_slots_per_rank;
    for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
        if (placement[i] == -1)
            return i;
    }
    return -1;
}

// Compute expert counts across ranks
unordered_map<int, int> ExpertLoadBalancer::compute_expert_counts(
    const vector<int> &placement, int num_ranks, int max_slots_per_rank) {
    unordered_map<int, int> expert_counts;
    for (int r = 0; r < num_ranks; ++r) {
        int start_idx = r * max_slots_per_rank;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (placement[i] != -1) {
                expert_counts[placement[i]]++;
            }
        }
    }
    return expert_counts;
}

// Validate input vector sizes
bool ExpertLoadBalancer::validate_input_size(const vector<int> &placement,
                                             const vector<int64_t> &activations,
                                             int num_layers, int num_ranks,
                                             int max_slots_per_rank) {
    int64_t expected_size = num_layers * num_ranks * max_slots_per_rank;
    if (placement.size() != expected_size ||
        activations.size() != expected_size) {
        cerr << "Error: Input vector sizes (placement: " << placement.size()
             << ", activations: " << activations.size()
             << ") does not match expected size (" << expected_size << ")"
             << endl;
        return false;
    }
    return true;
}

bool ExpertLoadBalancer::validate_unique_expert_ids(
    const vector<int> &placement, int layer_idx, int num_ranks,
    int max_slots_per_rank) {
    for (int r = 0; r < num_ranks; ++r) {
        set<int> expert_ids;
        int rank_offset = r * max_slots_per_rank; // 移除 layer_offset
        for (int i = 0; i < max_slots_per_rank; ++i) {
            int expert_id = placement[rank_offset + i];
            if (expert_id != -1) {
                if (expert_ids.count(expert_id)) {
                    cerr << "Error: Duplicate expert ID " << expert_id
                         << " in layer " << layer_idx << ", rank " << r << endl;
                    return false;
                }
                expert_ids.insert(expert_id);
            }
        }
    }
    return true;
}

bool ExpertLoadBalancer::validate_all_experts_present(
    const vector<int> &placement, int layer_idx, int num_ranks,
    int max_slots_per_rank, int num_experts) {
    set<int> present_experts;
    for (int r = 0; r < num_ranks; ++r) {
        int rank_offset = r * max_slots_per_rank; // 移除 layer_offset
        for (int i = 0; i < max_slots_per_rank; ++i) {
            if (placement[rank_offset + i] != -1) {
                present_experts.insert(placement[rank_offset + i]);
            }
        }
    }
    if (present_experts.size() != num_experts) {
        cerr << "Error: Layer " << layer_idx
             << " does not contain all logical experts (expected "
             << num_experts << ", actual " << present_experts.size() << ")"
             << endl;
        return false;
    }
    return true;
}

// Extract ExpertInformation for a single layer
vector<ExpertInformation> ExpertLoadBalancer::extract_layer_expert_info(
    const vector<int> &placement, const vector<int64_t> &activations,
    int layer_idx, int num_ranks, int max_slots_per_rank, int num_experts,
    int expert_redundant_limit) {
    vector<ExpertInformation> experts;

    vector<int> layer_placement(
        placement.begin() + layer_idx * num_ranks * max_slots_per_rank,
        placement.begin() + (layer_idx + 1) * num_ranks * max_slots_per_rank);
    unordered_map<int, int> expert_counts =
        compute_expert_counts(layer_placement, num_ranks, max_slots_per_rank);
    int layer_offset = layer_idx * num_ranks * max_slots_per_rank;

    for (int r = 0; r < num_ranks; ++r) {
        int rank_offset = layer_offset + r * max_slots_per_rank;
        for (int i = 0; i < max_slots_per_rank; ++i) {
            int idx = rank_offset + i;
            int expert_id = placement[idx];
            if (expert_id == -1)
                continue;
            if (expert_id < 0 || expert_id >= num_experts) {
                cerr << "Warning: Invalid expert ID " << expert_id
                     << " in layer " << layer_idx << ", rank " << r
                     << ", position " << i << endl;
                continue;
            }

            ExpertInformation info;
            info.layer_idx = layer_idx;
            info.rank_id = r;
            info.expert_id = expert_id;
            info.activations = activations[idx];
            info.global_position = idx;
            info.total_count = expert_counts[expert_id];
            experts.push_back(info);
        }
    }

    return experts;
}

// Extract ExpertInformation for all layers
vector<vector<ExpertInformation>> ExpertLoadBalancer::extract_expert_info(
    const vector<int> &placement, const vector<int64_t> &activations,
    int num_layers, int num_ranks, int num_experts_per_rank,
    int num_redundant_per_rank, int expert_redundant_limit) {
    int max_slots_per_rank = num_experts_per_rank + num_redundant_per_rank;
    int num_experts = num_ranks * num_experts_per_rank;

    if (!validate_input_size(placement, activations, num_layers, num_ranks,
                             max_slots_per_rank)) {
        return {};
    }

    vector<vector<ExpertInformation>> layer_experts(num_layers);
    for (int layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
        vector<int> layer_placement(
            placement.begin() + layer_idx * num_ranks * max_slots_per_rank,
            placement.begin() +
                (layer_idx + 1) * num_ranks * max_slots_per_rank);
        if (!validate_unique_expert_ids(layer_placement, layer_idx, num_ranks,
                                        max_slots_per_rank)) {
            return {};
        }
        if (!validate_all_experts_present(layer_placement, layer_idx, num_ranks,
                                          max_slots_per_rank, num_experts)) {
            return {};
        }
        layer_experts[layer_idx] = extract_layer_expert_info(
            placement, activations, layer_idx, num_ranks, max_slots_per_rank,
            num_experts, expert_redundant_limit);
    }
    return layer_experts;
}

// Compute total activations per expert per layer
vector<int64_t> ExpertLoadBalancer::compute_expert_total_activations(
    const vector<vector<ExpertInformation>> &layer_experts, int num_layers,
    int num_ranks, int num_experts_per_rank) {
    int num_experts = num_ranks * num_experts_per_rank;
    vector<int64_t> total_activations(num_layers * num_experts, 0);

    for (int layer_idx = 0; layer_idx < num_layers; ++layer_idx) {
        unordered_map<int, int64_t> expert_activations;
        for (const auto &info : layer_experts[layer_idx]) {
            if (info.expert_id < 0 || info.expert_id >= num_experts)
                continue;
            expert_activations[info.expert_id] += info.activations;
        }

        int layer_offset = layer_idx * num_experts;
        for (int expert_id = 0; expert_id < num_experts; ++expert_id) {
            total_activations[layer_offset + expert_id] =
                expert_activations[expert_id];
        }
    }
    return total_activations;
}

double ExpertLoadBalancer::compute_placement_ratio(
    const vector<int> &placement, const vector<int64_t> &expert_activations,
    int layer_idx, int num_ranks, int max_slots_per_rank, int num_experts) {
    // 验证输入大小（单层）
    if (placement.size() != num_ranks * max_slots_per_rank ||
        expert_activations.size() != num_ranks * max_slots_per_rank) {
        throw std::runtime_error(
            "Invalid input size for compute_placement_ratio in layer " +
            std::to_string(layer_idx));
    }

    vector<double> rank_activations(num_ranks, 0.0);
    unordered_map<int, int64_t> expert_total_activations;
    unordered_map<int, int> expert_deployments;

    // 计算每个专家的总激活值和部署次数
    for (int rank = 0; rank < num_ranks; ++rank) {
        int rank_offset = rank * max_slots_per_rank;
        for (int slot_idx = 0; slot_idx < max_slots_per_rank; ++slot_idx) {
            int idx = rank_offset + slot_idx;
            int expert_id = placement[idx];
            if (expert_id != -1 && expert_id >= 0 && expert_id < num_experts) {
                expert_total_activations[expert_id] += expert_activations[idx];
                expert_deployments[expert_id]++;
            }
        }
    }

    // 计算每个 rank 的负载
    for (int rank = 0; rank < num_ranks; ++rank) {
        int rank_offset = rank * max_slots_per_rank;
        for (int slot_idx = 0; slot_idx < max_slots_per_rank; ++slot_idx) {
            int idx = rank_offset + slot_idx;
            int expert_id = placement[idx];
            if (expert_id != -1 && expert_total_activations.count(expert_id)) {
                int num_deployments = expert_deployments[expert_id];
                if (num_deployments > 0) {
                    rank_activations[rank] +=
                        static_cast<double>(
                            expert_total_activations[expert_id]) /
                        num_deployments;
                }
            }
        }
    }

    // 计算最大和平均激活值
    double max_activation = 0.0;
    double total_activation = 0.0;
    for (int rank = 0; rank < num_ranks; ++rank) {
        max_activation = std::max(max_activation, rank_activations[rank]);
        total_activation += rank_activations[rank];
    }
    double avg_activation = total_activation / num_ranks;

    // 处理零激活情况
    if (avg_activation == 0) {
        std::cerr << "Warning: Average activation is zero in layer "
                  << layer_idx << std::endl;
        return (max_activation == 0) ? 1.0
                                     : std::numeric_limits<double>::infinity();
    }
    return max_activation / avg_activation;
}

// Compute expert loads
unordered_map<int, double> ExpertLoadBalancer::compute_expert_loads(
    const vector<ExpertInformation> &experts, int num_experts) {
    unordered_map<int, double> expert_loads;
    for (const auto &info : experts) {
        if (info.expert_id < 0 || info.expert_id >= num_experts)
            continue;
        expert_loads[info.expert_id] += static_cast<double>(info.activations);
    }
    return expert_loads;
}

// Allocate expert deployments
vector<int> ExpertLoadBalancer::allocate_expert_deployments(
    const unordered_map<int, double> &expert_loads, int num_experts,
    int budget_limit, int expert_redundant_limit) {
    vector<int> deployments(num_experts, 1);
    int remaining_budget = budget_limit;
    int max_deployments_per_expert = 1 + expert_redundant_limit;

    if (remaining_budget > 0) {
        auto cmp = [](const pair<double, int> &a, const pair<double, int> &b) {
            if (a.first != b.first)
                return a.first > b.first;
            return a.second > b.second;
        };
        priority_queue<pair<double, int>, vector<pair<double, int>>,
                       decltype(cmp)>
            heap(cmp);

        for (int expert_id = 0; expert_id < num_experts; ++expert_id) {
            double load = expert_loads.count(expert_id)
                              ? expert_loads.at(expert_id)
                              : 0.0;
            double priority =
                load == 0.0 ? 0.0 : -load / deployments[expert_id];
            if (deployments[expert_id] < max_deployments_per_expert) {
                heap.push({priority, expert_id});
            }
        }

        int deployments_added = 0;
        while (deployments_added < remaining_budget && !heap.empty()) {
            auto p = heap.top();
            int expert_id = p.second;
            heap.pop();
            if (deployments[expert_id] < max_deployments_per_expert) {
                deployments[expert_id]++;
                deployments_added++;
                double load = expert_loads.count(expert_id)
                                  ? expert_loads.at(expert_id)
                                  : 0.0;
                double new_priority =
                    load == 0.0 ? 0.0 : -load / deployments[expert_id];
                if (deployments[expert_id] < max_deployments_per_expert) {
                    heap.push({new_priority, expert_id});
                }
            }
        }
    }
    return deployments;
}

// Distribute experts to ranks
pair<double, vector<int>> ExpertLoadBalancer::distribute_experts_to_ranks(
    const unordered_map<int, double> &expert_loads,
    const vector<int> &deployments, int num_ranks, int num_experts,
    int max_slots_per_rank, int current_experts_per_rank, int layer_idx) {
    vector<pair<double, int>> expert_instances;
    for (int expert_id = 0; expert_id < num_experts; ++expert_id) {
        double load =
            (expert_loads.count(expert_id) && deployments[expert_id] > 0)
                ? expert_loads.at(expert_id) / deployments[expert_id]
                : 0.0;
        for (int j = 0; j < deployments[expert_id]; ++j) {
            expert_instances.emplace_back(load, expert_id);
        }
    }
    stable_sort(expert_instances.begin(), expert_instances.end(),
                [](const auto &a, const auto &b) {
                    if (a.first != b.first)
                        return a.first > b.first;
                    return a.second < b.second;
                });

    vector<int> target_placement(num_ranks * max_slots_per_rank, -1);
    vector<int> rank_expert_counts(num_ranks, 0);
    vector<double> rank_loads(num_ranks, 0.0);

    int start_rank = 0;
    for (const auto &p : expert_instances) {
        double load = p.first;
        int expert_id = p.second;

        vector<pair<double, int>> candidate_ranks;
        for (int i = 0; i < num_ranks; ++i) {
            int r = start_rank + i;
            bool can_place = true;
            int start_idx = r * max_slots_per_rank;
            for (int j = start_idx; j < start_idx + max_slots_per_rank; ++j) {
                if (target_placement[j] == expert_id) {
                    can_place = false;
                    break;
                }
            }
            if (can_place && rank_expert_counts[r] < current_experts_per_rank) {
                candidate_ranks.emplace_back(rank_loads[r], r);
            }
        }

        if (candidate_ranks.empty()) {
            cerr << "Error: Cannot allocate position for expert " << expert_id
                 << " in layer " << layer_idx << endl;
            return {0.0, {}};
        }

        stable_sort(candidate_ranks.begin(), candidate_ranks.end(),
                    [](const auto &a, const auto &b) {
                        return a.first < b.first ||
                               (a.first == b.first && a.second < b.second);
                    });

        int best_rank = candidate_ranks[0].second;
        vector<int> available_positions;
        int start_idx = best_rank * max_slots_per_rank;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (target_placement[i] == -1) {
                available_positions.push_back(i);
            }
        }
        if (available_positions.empty()) {
            cerr << "Error: No available position in rank " << best_rank
                 << " in layer " << layer_idx << endl;
            return {0.0, {}};
        }

        stable_sort(available_positions.begin(), available_positions.end());
        int pos = available_positions[0];
        target_placement[pos] = expert_id;
        rank_expert_counts[best_rank]++;
        rank_loads[best_rank] += load;
    }

    for (int r = 0; r < num_ranks; ++r) {
        set<int> rank_experts;
        int start_idx = r * max_slots_per_rank;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (target_placement[i] != -1) {
                if (rank_experts.count(target_placement[i])) {
                    cerr << "Error: Layer " << layer_idx << " rank " << r
                         << " contains duplicate expert ID "
                         << target_placement[i] << endl;
                    return {0.0, {}};
                }
                rank_experts.insert(target_placement[i]);
            }
        }
    }

    // Host-level rank reordering (mimicking Python's new_placement_matrix
    // logic)
    const int num_ranks_per_host = 16;
    int num_hosts = (num_ranks + num_ranks_per_host - 1) / num_ranks_per_host;
    vector<int> new_placement(num_ranks * max_slots_per_rank, -1);
    vector<int> host_cur_rank(num_hosts, 0);

    for (int r = 0; r < num_ranks; ++r) {
        int host_id = r % num_hosts;
        int new_rank = host_id * num_ranks_per_host + host_cur_rank[host_id];
        if (new_rank >= num_ranks) {
            cerr << "Error: Invalid new rank " << new_rank << " for host "
                 << host_id << " in layer " << layer_idx << endl;
            return {0.0, {}};
        }
        int old_start_idx = r * max_slots_per_rank;
        int new_start_idx = new_rank * max_slots_per_rank;
        for (int i = 0; i < max_slots_per_rank; ++i) {
            new_placement[new_start_idx + i] =
                target_placement[old_start_idx + i];
        }
        host_cur_rank[host_id]++;
    }

    // Compute max load
    double max_load = 0.0;
    for (double load : rank_loads) {
        max_load = max(max_load, load);
    }

    return {max_load, new_placement};
}

// Generate placement for a single layer
vector<int> ExpertLoadBalancer::generate_layer_placement(
    const vector<vector<ExpertInformation>> &layer_experts, int layer_idx,
    int num_ranks, int num_experts_per_rank, int num_redundant_per_rank,
    int expert_redundant_limit, int budget_limit) {
    int max_slots_per_rank = num_experts_per_rank + num_redundant_per_rank;
    int num_experts = num_ranks * num_experts_per_rank;
    int current_experts_per_rank =
        num_experts_per_rank + (budget_limit / num_ranks);

    auto expert_loads =
        compute_expert_loads(layer_experts[layer_idx], num_experts);
    auto deployments = allocate_expert_deployments(
        expert_loads, num_experts, budget_limit, expert_redundant_limit);

    auto [max_load, target_placement] = distribute_experts_to_ranks(
        expert_loads, deployments, num_ranks, num_experts, max_slots_per_rank,
        current_experts_per_rank, layer_idx);
    if (target_placement.empty()) {
        return {};
    }

    if (!validate_all_experts_present(target_placement, 0, num_ranks,
                                      max_slots_per_rank, num_experts)) {
        return {};
    }

    return target_placement;
}

// Simulate placement ratio based on physical placement and expert loads
double ExpertLoadBalancer::simulate_placement_ratio(
    const vector<int> &placement,
    const unordered_map<int, double> &expert_loads, int layer_idx,
    int num_ranks, int max_slots_per_rank, int num_experts) {
    // 验证输入大小
    if (placement.size() != num_ranks * max_slots_per_rank) {
        throw runtime_error(
            "Invalid placement size for simulate_placement_ratio in layer " +
            to_string(layer_idx));
    }

    vector<double> rank_activations(num_ranks, 0.0);
    unordered_map<int, int> expert_deployments;

    // 计算每个专家的部署次数
    for (int rank = 0; rank < num_ranks; ++rank) {
        int rank_offset = rank * max_slots_per_rank;
        for (int slot_idx = 0; slot_idx < max_slots_per_rank; ++slot_idx) {
            int idx = rank_offset + slot_idx;
            int expert_id = placement[idx];
            if (expert_id != -1 && expert_id >= 0 && expert_id < num_experts) {
                expert_deployments[expert_id]++;
            }
        }
    }

    // 计算每个 rank 的负载
    for (int rank = 0; rank < num_ranks; ++rank) {
        int rank_offset = rank * max_slots_per_rank;
        for (int slot_idx = 0; slot_idx < max_slots_per_rank; ++slot_idx) {
            int idx = rank_offset + slot_idx;
            int expert_id = placement[idx];
            if (expert_id != -1 && expert_loads.count(expert_id)) {
                int num_deployments = expert_deployments[expert_id];
                if (num_deployments > 0) {
                    rank_activations[rank] +=
                        expert_loads.at(expert_id) / num_deployments;
                }
            }
        }
    }

    // 计算最大和平均激活值
    double max_activation = 0.0;
    double total_activation = 0.0;
    for (int rank = 0; rank < num_ranks; ++rank) {
        max_activation = max(max_activation, rank_activations[rank]);
        total_activation += rank_activations[rank];
    }
    double avg_activation = total_activation / num_ranks;

    // 处理零激活情况
    if (avg_activation == 0) {
        cerr << "Warning: Average activation is zero in layer " << layer_idx
             << endl;
        return (max_activation == 0) ? 1.0 : numeric_limits<double>::infinity();
    }
    return max_activation / avg_activation;
}

// Select best placement for a layer
vector<int> ExpertLoadBalancer::select_best_layer_placement(
    const vector<vector<ExpertInformation>> &layer_experts,
    const vector<int> &input_placement,
    const vector<int64_t> &input_activations, int layer_idx, int num_ranks,
    int num_experts_per_rank, int num_redundant_per_rank,
    int expert_redundant_limit) {
    int max_slots_per_rank = num_experts_per_rank + num_redundant_per_rank;
    int num_experts = num_ranks * num_experts_per_rank;

    // 提取单层输入 placement 和 activations
    int layer_offset = layer_idx * num_ranks * max_slots_per_rank;
    const vector<int> input_layer_placement(
        input_placement.begin() + layer_offset,
        input_placement.begin() + layer_offset +
            num_ranks * max_slots_per_rank);
    const vector<int64_t> input_layer_activations(
        input_activations.begin() + layer_offset,
        input_activations.begin() + layer_offset +
            num_ranks * max_slots_per_rank);

    // 计算专家负载，用于候选放置的比率计算
    auto expert_loads =
        compute_expert_loads(layer_experts[layer_idx], num_experts);

    // 计算初始放置的比率
    const double input_ratio = compute_placement_ratio(
        input_layer_placement, input_layer_activations, layer_idx, num_ranks,
        max_slots_per_rank, num_experts);

    // 如果 input_ratio 小于 1.1，直接返回 input_layer_placement
    if (input_ratio < 1.1) {
        return input_layer_placement;
    }

    // 收集候选放置及其比率（除了 input_placement）
    vector<tuple<double, vector<int>, int>> placement_ratios;
    for (int budget = 0; budget <= num_ranks * num_redundant_per_rank;
         budget += num_ranks) {
        auto layer_placement = generate_layer_placement(
            layer_experts, layer_idx, num_ranks, num_experts_per_rank,
            num_redundant_per_rank, expert_redundant_limit, budget);
        if (layer_placement.empty()) {
            continue;
        }
        double ratio = simulate_placement_ratio(
            layer_placement, expert_loads, layer_idx, num_ranks,
            max_slots_per_rank, num_experts);
        placement_ratios.emplace_back(ratio, layer_placement, budget);
    }

    // 如果没有候选放置，返回 input_layer_placement
    if (placement_ratios.empty()) {
        return input_layer_placement;
    }

    // 按比率排序（仅对非 input_placement 的候选排序）
    stable_sort(
        placement_ratios.begin(), placement_ratios.end(),
        [](const auto &a, const auto &b) { return get<0>(a) < get<0>(b); });

    // 获取最小的候选比率
    double min_candidate_ratio = get<0>(placement_ratios[0]);

    // 如果最小的候选比率小于 input_ratio - 0.05，接受该候选放置
    if (min_candidate_ratio < input_ratio - 0.05) {
        return get<1>(placement_ratios[0]);
    }

    // 否则返回 input_layer_placement
    return input_layer_placement;
}

// 打印 Placement
void ExpertLoadBalancer::print_placement(const vector<int> &placement,
                                         int layer_idx, const string &label) {
    cout << label << " for layer " << layer_idx << ": ";
    for (int x : placement) {
        cout << x << " ";
    }
    cout << endl;
}

// 打印指令
void ExpertLoadBalancer::print_instruction(const ChangeInstruction &instr) {
    cout << "  Instruction: Type=" << static_cast<int>(instr.type)
         << ", Source=(rank=" << instr.source_rank
         << ", id=" << instr.source_expert_id
         << ", pos=" << instr.source_global_position << ")"
         << ", Target=(rank=" << instr.target_rank
         << ", id=" << instr.target_expert_id
         << ", pos=" << instr.target_global_position << ")" << endl;
}

// 打印激活值
void ExpertLoadBalancer::print_activations(const vector<int64_t> &activations,
                                           int layer_idx) {
    cout << "Input Activations for layer " << layer_idx << ": ";
    for (int64_t x : activations) {
        cout << x << " ";
    }
    cout << endl;
}

std::pair<std::vector<ChangeInstruction>, std::vector<int>>
ExpertLoadBalancer::generate_layer_instructions(std::vector<int> &current_f,
                                                const std::vector<int> &g,
                                                int layer_idx, int num_ranks,
                                                int max_slots_per_rank,
                                                int num_experts) {
    std::vector<ChangeInstruction> instructions;
    std::vector<int> tmp_placement(num_ranks * max_slots_per_rank, -1);
    std::vector<int> rearrange_g(num_ranks * max_slots_per_rank, -1);

    // 第一步：构造 rearrange_g
    for (int rank = 0; rank < num_ranks; ++rank) {
        // 计算 S_f[rank] 和 S_g[rank]
        std::set<int> S_f, S_g;
        int start_idx = rank * max_slots_per_rank;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (current_f[i] != -1)
                S_f.insert(current_f[i]);
            if (g[i] != -1)
                S_g.insert(g[i]);
        }

        // 计算交集
        std::set<int> intersection;
        std::set_intersection(
            S_f.begin(), S_f.end(), S_g.begin(), S_g.end(),
            std::inserter(intersection, intersection.begin()));

        // 按照 current_f 的物理位置填充交集中的专家
        std::vector<int> positions;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (current_f[i] != -1 && intersection.count(current_f[i])) {
                rearrange_g[i] = current_f[i];
                positions.push_back(i);
            }
        }

        // 填充 S_g[rank] 中不在 S_f[rank] 的专家，按 g 的顺序
        std::vector<int> remaining_experts;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (g[i] != -1 && !S_f.count(g[i])) {
                remaining_experts.push_back(g[i]);
            }
        }

        // 将剩余专家填充到空位置
        size_t expert_idx = 0;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (rearrange_g[i] == -1 && expert_idx < remaining_experts.size()) {
                rearrange_g[i] = remaining_experts[expert_idx++];
            }
        }
    }

    // 验证 rearrange_g 的有效性
    if (!validate_unique_expert_ids(rearrange_g, layer_idx, num_ranks,
                                    max_slots_per_rank)) {
        std::cerr << "错误：rearrange_g 包含重复的专家 ID，层 " << layer_idx
                  << std::endl;
        return {{}, {}};
    }
    if (!validate_all_experts_present(rearrange_g, layer_idx, num_ranks,
                                      max_slots_per_rank, num_experts)) {
        std::cerr << "错误：rearrange_g 缺少某些专家，层 " << layer_idx
                  << std::endl;
        return {{}, {}};
    }

    // 验证 rearrange_g 与 g 的等价性
    for (int rank = 0; rank < num_ranks; ++rank) {
        std::set<int> S_rearrange_g, S_g;
        int start_idx = rank * max_slots_per_rank;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (rearrange_g[i] != -1)
                S_rearrange_g.insert(rearrange_g[i]);
            if (g[i] != -1)
                S_g.insert(g[i]);
        }
        if (S_rearrange_g != S_g) {
            std::cerr << "错误：rearrange_g 在 rank " << rank
                      << " 与 g 不等价，层 " << layer_idx << std::endl;
            return {{}, {}};
        }
    }

    // 第二步：生成 max_slots_per_rank 轮指令
    std::vector<int> rank_comm(num_ranks, 0); // 记录每个 rank 的通信次数
    for (int round = 0; round < max_slots_per_rank; ++round) {
        for (int rank = 0; rank < num_ranks; ++rank) {
            int target_global_position = rank * max_slots_per_rank + round;
            int current_expert = current_f[target_global_position];
            int target_expert = rearrange_g[target_global_position];

            if (current_expert != target_expert) {
                if (target_expert != -1) {
                    // 生成 ADD 指令
                    ChangeInstruction instr;
                    instr.layer_idx = layer_idx;
                    instr.type = OperationType::ADD;
                    instr.source_expert_id = target_expert;
                    instr.target_expert_id = current_expert;
                    instr.target_rank = rank;
                    instr.target_global_position = target_global_position;
                    instr.round = round + 1;

                    // 找到 source_rank 和 source_global_position
                    std::vector<std::pair<int, int>>
                        candidates; // {rank_comm, rank}
                    for (int r = 0; r < num_ranks; ++r) {
                        int pos = find_position_with_expert(
                            current_f, r, target_expert, max_slots_per_rank);
                        if (pos != -1) {
                            candidates.emplace_back(rank_comm[r], r);
                        }
                    }
                    if (candidates.empty()) {
                        std::cerr << "错误：无法找到专家 " << target_expert
                                  << " 的位置，层 " << layer_idx << std::endl;
                        return {{}, {}};
                    }
                    // 使用 stable_sort 按 rank_comm 排序
                    stable_sort(candidates.begin(), candidates.end(),
                                [](const auto &a, const auto &b) {
                                    return a.first < b.first;
                                });
                    int source_rank = candidates[0].second;
                    int source_pos = find_position_with_expert(
                        current_f, source_rank, target_expert,
                        max_slots_per_rank);
                    instr.source_rank = source_rank;
                    instr.source_global_position = source_pos;
                    rank_comm[rank]++;
                    rank_comm[source_rank]++;

                    instructions.push_back(instr);
                    tmp_placement[target_global_position] = target_expert;
                } else {
                    // 生成 REMOVE 指令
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
                // 相等，直接更新 tmp_placement
                tmp_placement[target_global_position] = current_expert;
            }
        }
    }

    // 验证 tmp_placement 与 g 的等价性
    for (int rank = 0; rank < num_ranks; ++rank) {
        std::set<int> S_tmp_placement, S_g;
        int start_idx = rank * max_slots_per_rank;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (tmp_placement[i] != -1)
                S_tmp_placement.insert(tmp_placement[i]);
            if (g[i] != -1)
                S_g.insert(g[i]);
        }
        if (S_tmp_placement != S_g) {
            std::cerr << "错误：tmp_placement 在 rank " << rank
                      << " 与 g 不等价，层 " << layer_idx << std::endl;
            return {{}, {}};
        }
    }

    // 验证 tmp_placement 的有效性
    if (!validate_unique_expert_ids(tmp_placement, layer_idx, num_ranks,
                                    max_slots_per_rank)) {
        std::cerr << "错误：tmp_placement 包含重复的专家 ID，层 " << layer_idx
                  << std::endl;
        return {{}, {}};
    }
    if (!validate_all_experts_present(tmp_placement, layer_idx, num_ranks,
                                      max_slots_per_rank, num_experts)) {
        std::cerr << "错误：tmp_placement 缺少某些专家，层 " << layer_idx
                  << std::endl;
        return {{}, {}};
    }

    return {instructions, tmp_placement};
}

// 更新主优化函数
vector<ChangeInstruction>
ExpertLoadBalancer::optimize_and_generate_instructions(
    const vector<int> &input_placement,
    const vector<int64_t> &input_activations) {
    vector<ChangeInstruction> all_instructions;
    vector<LayerDebugInfo> layer_debug_info;

    auto layer_experts =
        extract_expert_info(input_placement, input_activations, num_layers_,
                            num_ranks_, num_experts_per_rank_,
                            num_redundant_per_rank_, expert_redundant_limit_);
    if (layer_experts.empty()) {
        cerr << "Error: Failed to extract expert information" << endl;
        return {};
    }

    int max_slots_per_rank = num_experts_per_rank_ + num_redundant_per_rank_;
    int num_experts = num_ranks_ * num_experts_per_rank_;

    for (int layer_idx = 0; layer_idx < num_layers_; ++layer_idx) {
        int layer_offset = layer_idx * num_ranks_ * max_slots_per_rank;
        vector<int> f(input_placement.begin() + layer_offset,
                      input_placement.begin() + layer_offset +
                          num_ranks_ * max_slots_per_rank);
        vector<int64_t> layer_activations(
            input_activations.begin() + layer_offset,
            input_activations.begin() + layer_offset +
                num_ranks_ * max_slots_per_rank);

        if (!validate_unique_expert_ids(f, layer_idx, num_ranks_,
                                        max_slots_per_rank)) {
            cerr << "Error: Initial placement for layer " << layer_idx
                 << " contains duplicate expert IDs" << endl;
            return {};
        }
        if (!validate_all_experts_present(f, layer_idx, num_ranks_,
                                          max_slots_per_rank, num_experts)) {
            cerr << "Error: Initial placement for layer " << layer_idx
                 << " missing some experts" << endl;
            return {};
        }

        // 收集候选 placement 及其比率
        vector<tuple<double, vector<int>, int>> placement_ratios;
        auto expert_loads =
            compute_expert_loads(layer_experts[layer_idx], num_experts);
        vector<int> input_layer_placement(f);
        vector<int64_t> input_layer_activations(layer_activations);
        const double input_ratio = compute_placement_ratio(
            input_layer_placement, input_layer_activations, layer_idx,
            num_ranks_, max_slots_per_rank, num_experts);
        placement_ratios.emplace_back(input_ratio, input_layer_placement, -1);

        for (int budget = 0; budget <= num_ranks_ * num_redundant_per_rank_;
             budget += num_ranks_) {
            auto layer_placement = generate_layer_placement(
                layer_experts, layer_idx, num_ranks_, num_experts_per_rank_,
                num_redundant_per_rank_, expert_redundant_limit_, budget);
            if (layer_placement.empty()) {
                continue;
            }
            double ratio = simulate_placement_ratio(
                layer_placement, expert_loads, layer_idx, num_ranks_,
                max_slots_per_rank, num_experts);
            placement_ratios.emplace_back(ratio, layer_placement, budget);
        }

        vector<int> g = select_best_layer_placement(
            layer_experts, input_placement, input_activations, layer_idx,
            num_ranks_, num_experts_per_rank_, num_redundant_per_rank_,
            expert_redundant_limit_);
        if (g.empty()) {
            cerr << "Error: Failed to generate optimized placement for layer "
                 << layer_idx << endl;
            return {};
        }

        vector<int> current_f = f;
        auto [layer_instructions, tmp_placement] =
            generate_layer_instructions(current_f, g, layer_idx, num_ranks_,
                                        max_slots_per_rank, num_experts);

        // 为指令分配 batch 值并收集 batch 信息
        vector<int> rank_batch(num_ranks_, 0);
        for (auto &instr : layer_instructions) {
            if (instr.type == OperationType::ADD) {
                rank_batch[instr.source_rank]++;
                rank_batch[instr.target_rank]++;
                int max_count = max({rank_batch[instr.source_rank] - 1,
                                     rank_batch[instr.target_rank] - 1, 0});
                instr.batch = max_count / 4;
            } else if (instr.type == OperationType::REMOVE) {
                int max_count = max(rank_batch[instr.target_rank] - 1, 0);
                instr.batch = max_count / 4;
            }
        }

        // 按照 batch 从小到大重新排序 layer_instructions，batch
        // 相同保持原有顺序
        vector<pair<ChangeInstruction, size_t>> indexed_instructions;
        for (size_t i = 0; i < layer_instructions.size(); ++i) {
            indexed_instructions.emplace_back(layer_instructions[i], i);
        }
        stable_sort(indexed_instructions.begin(), indexed_instructions.end(),
                    [](const auto &a, const auto &b) {
                        return a.first.batch < b.first.batch;
                    });
        vector<ChangeInstruction> sorted_instructions;
        for (const auto &[instr, idx] : indexed_instructions) {
            sorted_instructions.push_back(instr);
        }
        layer_instructions = sorted_instructions;

        // 根据排序后的 layer_instructions 生成 info.instruction_batches
        vector<int> instruction_batches;
        for (const auto &instr : layer_instructions) {
            instruction_batches.push_back(instr.batch);
        }

        all_instructions.insert(all_instructions.end(),
                                layer_instructions.begin(),
                                layer_instructions.end());

        // 收集调试信息
        LayerDebugInfo info;
        info.layer_idx = layer_idx;
        info.input_placement = f;
        info.input_activations = layer_activations;
        info.initial_placement = f;
        info.optimized_placement = g;
        info.output_placement = tmp_placement;
        info.instructions = layer_instructions;
        info.instruction_batches = instruction_batches;
        info.candidate_placements = placement_ratios;
        layer_debug_info.push_back(info);
    }
    if (rank_ == 0) {
        print_debug_info(layer_debug_info, ENABLE_DEBUG);
    }
    return all_instructions;
}

// 更新调试信息打印函数
void ExpertLoadBalancer::print_debug_info(
    const vector<LayerDebugInfo> &layer_info, bool enable_debug) {
    if (!enable_debug)
        return;

    cout << "=== Debug Information ===" << endl;
    cout << "=== Step 1: Extract expert information ===" << endl;

    cout << "\n=== Step 2: Generate optimized placement and instructions per "
            "layer ==="
         << endl;
    for (const auto &info : layer_info) {
        int layer_idx = info.layer_idx;
        cout << "\nProcessing layer " << layer_idx << endl;

        print_placement(info.input_placement, layer_idx, "Input Placement");
        print_activations(info.input_activations, layer_idx);

        cout << "Verifying initial placement for layer " << layer_idx << endl;

        print_placement(info.initial_placement, layer_idx,
                        "Layer " + to_string(layer_idx) +
                            " initial placement (f)");
        print_placement(info.optimized_placement, layer_idx,
                        "Layer " + to_string(layer_idx) +
                            " optimized placement (g)");

        cout << "\nCandidate Placements for layer " << layer_idx << ":" << endl;
        if (info.candidate_placements.empty()) {
            cout << "  No candidate placements generated." << endl;
        } else {
            for (size_t i = 0; i < info.candidate_placements.size(); ++i) {
                const auto &[ratio, placement, budget] =
                    info.candidate_placements[i];
                cout << "  Candidate " << i + 1 << " (Budget: "
                     << (budget == -1 ? "Input" : to_string(budget))
                     << ", Ratio: " << fixed << setprecision(6) << ratio
                     << "): ";
                for (int x : placement) {
                    cout << x << " ";
                }
                cout << endl;
            }
        }

        cout << "\nLayer " << layer_idx << " Instructions:" << endl;
        if (info.instructions.empty()) {
            cout << "  No instructions needed." << endl;
        } else {
            for (size_t i = 0; i < info.instructions.size(); ++i) {
                const auto &instr = info.instructions[i];
                cout << "  Instruction: Round=" << instr.round
                     << ", Batch=" << info.instruction_batches[i]
                     << ", Type=" << static_cast<int>(instr.type)
                     << ", Source=(rank=" << instr.source_rank
                     << ", id=" << instr.source_expert_id
                     << ", pos=" << instr.source_global_position << ")"
                     << ", Target=(rank=" << instr.target_rank
                     << ", id=" << instr.target_expert_id
                     << ", pos=" << instr.target_global_position << ")" << endl;
            }
        }

        print_placement(info.output_placement, layer_idx, "Output Placement");
    }
}