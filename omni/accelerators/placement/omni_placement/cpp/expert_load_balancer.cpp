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
                                       int expert_redundant_limit, int rank,
                                       double input_ratio_threshold,
                                       double improvement_threshold)
    : num_layers_(num_layers), num_ranks_(num_ranks),
      num_experts_per_rank_(num_experts_per_rank),
      num_redundant_per_rank_(num_redundant_per_rank),
      expert_redundant_limit_(expert_redundant_limit), rank_(rank),
      input_ratio_threshold_(input_ratio_threshold),
      improvement_threshold_(improvement_threshold) {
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
        int rank_offset = r * max_slots_per_rank; // Remove layer_offset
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
        int rank_offset = r * max_slots_per_rank; // Remove layer_offset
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
    // Validate input size (single layer)
    if (placement.size() != num_ranks * max_slots_per_rank ||
        expert_activations.size() != num_ranks * max_slots_per_rank) {
        throw std::runtime_error(
            "Invalid input size for compute_placement_ratio in layer " +
            std::to_string(layer_idx));
    }

    vector<double> rank_activations(num_ranks, 0.0);
    unordered_map<int, int64_t> expert_total_activations;
    unordered_map<int, int> expert_deployments;

    // Compute total activations and deployment count for each expert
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

    // Compute load for each rank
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

    // Compute max and average activation values
    double max_activation = 0.0;
    double total_activation = 0.0;
    for (int rank = 0; rank < num_ranks; ++rank) {
        max_activation = std::max(max_activation, rank_activations[rank]);
        total_activation += rank_activations[rank];
    }
    double avg_activation = total_activation / num_ranks;

    // Handle zero activation case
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
    // Validate input size
    if (placement.size() != num_ranks * max_slots_per_rank) {
        throw runtime_error(
            "Invalid placement size for simulate_placement_ratio in layer " +
            to_string(layer_idx));
    }

    vector<double> rank_activations(num_ranks, 0.0);
    unordered_map<int, int> expert_deployments;

    // Compute deployment count for each expert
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

    // Compute load for each rank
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

    // Compute max and average activation values
    double max_activation = 0.0;
    double total_activation = 0.0;
    for (int rank = 0; rank < num_ranks; ++rank) {
        max_activation = max(max_activation, rank_activations[rank]);
        total_activation += rank_activations[rank];
    }
    double avg_activation = total_activation / num_ranks;

    // Handle zero activation case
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

    // Extract single layer input placement and activations
    int layer_offset = layer_idx * num_ranks * max_slots_per_rank;
    const vector<int> input_layer_placement(
        input_placement.begin() + layer_offset,
        input_placement.begin() + layer_offset +
            num_ranks * max_slots_per_rank);
    const vector<int64_t> input_layer_activations(
        input_activations.begin() + layer_offset,
        input_activations.begin() + layer_offset +
            num_ranks * max_slots_per_rank);

    // Compute expert loads for ratio calculation of candidate placements
    auto expert_loads =
        compute_expert_loads(layer_experts[layer_idx], num_experts);

    // Compute ratio for initial placement
    const double input_ratio = compute_placement_ratio(
        input_layer_placement, input_layer_activations, layer_idx, num_ranks,
        max_slots_per_rank, num_experts);

    // If input_ratio is less than threshold, directly return
    // input_layer_placement
    if (input_ratio < input_ratio_threshold_) {
        return input_layer_placement;
    }

    // Collect candidate placements and their ratios (excluding input_placement)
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

    // If no candidate placements, return input_layer_placement
    if (placement_ratios.empty()) {
        return input_layer_placement;
    }

    // Sort by ratio (only sort candidates, not input_placement)
    stable_sort(
        placement_ratios.begin(), placement_ratios.end(),
        [](const auto &a, const auto &b) { return get<0>(a) < get<0>(b); });

    // Get minimum candidate ratio
    double min_candidate_ratio = get<0>(placement_ratios[0]);

    // If minimum candidate ratio is less than input_ratio -
    // improvement_threshold_, accept the candidate placement
    if (min_candidate_ratio < input_ratio - improvement_threshold_) {
        return get<1>(placement_ratios[0]);
    }

    // Otherwise return input_layer_placement
    return input_layer_placement;
}

// Print Placement
void ExpertLoadBalancer::print_placement(const vector<int> &placement,
                                         int layer_idx, const string &label) {
    cout << label << " for layer " << layer_idx << ": ";
    for (int x : placement) {
        cout << x << " ";
    }
    cout << endl;
}

// Print instruction
void ExpertLoadBalancer::print_instruction(const ChangeInstruction &instr) {
    cout << "  Instruction: Type=" << static_cast<int>(instr.type)
         << ", Source=(rank=" << instr.source_rank
         << ", id=" << instr.source_expert_id
         << ", pos=" << instr.source_global_position << ")"
         << ", Target=(rank=" << instr.target_rank
         << ", id=" << instr.target_expert_id
         << ", pos=" << instr.target_global_position << ")" << endl;
}

// Print activations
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

    // Step 1: Construct rearrange_g
    for (int rank = 0; rank < num_ranks; ++rank) {
        // Compute S_f[rank] and S_g[rank]
        std::set<int> S_f, S_g;
        int start_idx = rank * max_slots_per_rank;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (current_f[i] != -1)
                S_f.insert(current_f[i]);
            if (g[i] != -1)
                S_g.insert(g[i]);
        }

        // Compute intersection
        std::set<int> intersection;
        std::set_intersection(
            S_f.begin(), S_f.end(), S_g.begin(), S_g.end(),
            std::inserter(intersection, intersection.begin()));

        // Fill experts in intersection according to physical positions in
        // current_f
        std::vector<int> positions;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (current_f[i] != -1 && intersection.count(current_f[i])) {
                rearrange_g[i] = current_f[i];
                positions.push_back(i);
            }
        }

        // Fill experts in S_g[rank] that are not in S_f[rank], following g's
        // order
        std::vector<int> remaining_experts;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (g[i] != -1 && !S_f.count(g[i])) {
                remaining_experts.push_back(g[i]);
            }
        }

        // Fill remaining experts into empty positions
        size_t expert_idx = 0;
        for (int i = start_idx; i < start_idx + max_slots_per_rank; ++i) {
            if (rearrange_g[i] == -1 && expert_idx < remaining_experts.size()) {
                rearrange_g[i] = remaining_experts[expert_idx++];
            }
        }
    }

    // Validate rearrange_g validity
    if (!validate_unique_expert_ids(rearrange_g, layer_idx, num_ranks,
                                    max_slots_per_rank)) {
        std::cerr
            << "Error: rearrange_g contains duplicate expert IDs in layer "
            << layer_idx << std::endl;
        return {{}, {}};
    }
    if (!validate_all_experts_present(rearrange_g, layer_idx, num_ranks,
                                      max_slots_per_rank, num_experts)) {
        std::cerr << "Error: rearrange_g is missing some experts in layer "
                  << layer_idx << std::endl;
        return {{}, {}};
    }

    // Validate equivalence between rearrange_g and g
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
            std::cerr << "Error: rearrange_g is not equivalent to g at rank "
                      << rank << " in layer " << layer_idx << std::endl;
            return {{}, {}};
        }
    }

    // Step 2: Generate max_slots_per_rank rounds of instructions
    std::vector<int> rank_comm(num_ranks,
                               0); // Record communication count for each rank
    for (int round = 0; round < max_slots_per_rank; ++round) {
        for (int rank = 0; rank < num_ranks; ++rank) {
            int target_global_position = rank * max_slots_per_rank + round;
            int current_expert = current_f[target_global_position];
            int target_expert = rearrange_g[target_global_position];

            if (current_expert != target_expert) {
                if (target_expert != -1) {
                    // Generate ADD instruction
                    ChangeInstruction instr;
                    instr.layer_idx = layer_idx;
                    instr.type = OperationType::ADD;
                    instr.source_expert_id = target_expert;
                    instr.target_expert_id = current_expert;
                    instr.target_rank = rank;
                    instr.target_global_position = target_global_position;
                    instr.round = round + 1;

                    // Find source_rank and source_global_position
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
                        std::cerr << "Error: Cannot find position for expert "
                                  << target_expert << " in layer " << layer_idx
                                  << std::endl;
                        return {{}, {}};
                    }
                    // Use stable_sort to sort by rank_comm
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
                    // Generate REMOVE instruction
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
                // Equal, directly update tmp_placement
                tmp_placement[target_global_position] = current_expert;
            }
        }
    }

    // Validate equivalence between tmp_placement and g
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
            std::cerr << "Error: tmp_placement is not equivalent to g at rank "
                      << rank << " in layer " << layer_idx << std::endl;
            return {{}, {}};
        }
    }

    // Validate tmp_placement validity
    if (!validate_unique_expert_ids(tmp_placement, layer_idx, num_ranks,
                                    max_slots_per_rank)) {
        std::cerr
            << "Error: tmp_placement contains duplicate expert IDs in layer "
            << layer_idx << std::endl;
        return {{}, {}};
    }
    if (!validate_all_experts_present(tmp_placement, layer_idx, num_ranks,
                                      max_slots_per_rank, num_experts)) {
        std::cerr << "Error: tmp_placement is missing some experts in layer "
                  << layer_idx << std::endl;
        return {{}, {}};
    }

    return {instructions, tmp_placement};
}

vector<int> ExpertLoadBalancer::optimize_placement(
    const vector<int> &input_placement,
    const vector<int64_t> &input_activations) {

    auto layer_experts =
        extract_expert_info(input_placement, input_activations, num_layers_,
                            num_ranks_, num_experts_per_rank_,
                            num_redundant_per_rank_, expert_redundant_limit_);
    if (layer_experts.empty()) {
        cerr << "Error: Failed to extract expert information" << endl;
        return input_placement;
    }

    int max_slots_per_rank = num_experts_per_rank_ + num_redundant_per_rank_;
    vector<int> optimized_placement;

    for (int layer_idx = 0; layer_idx < num_layers_; ++layer_idx) {
        vector<int> best_layer_placement = select_best_layer_placement(
            layer_experts, input_placement, input_activations, layer_idx,
            num_ranks_, num_experts_per_rank_, num_redundant_per_rank_,
            expert_redundant_limit_);

        if (best_layer_placement.empty()) {
            cerr << "Error: Failed to generate optimized placement for layer "
                 << layer_idx << endl;
            // Use input placement for this layer
            int layer_offset = layer_idx * num_ranks_ * max_slots_per_rank;
            best_layer_placement.assign(input_placement.begin() + layer_offset,
                                        input_placement.begin() + layer_offset +
                                            num_ranks_ * max_slots_per_rank);
        }

        optimized_placement.insert(optimized_placement.end(),
                                   best_layer_placement.begin(),
                                   best_layer_placement.end());
    }

    return optimized_placement;
}

// // DEPRECATED: Keep for backward compatibility
// vector<ChangeInstruction>
// ExpertLoadBalancer::optimize_and_generate_instructions(
//     const vector<int> &input_placement,
//     const vector<int64_t> &input_activations) {
//     // This function is deprecated - instruction generation is now handled by
//     PlacementOptimizer cerr << "Warning: optimize_and_generate_instructions
//     is deprecated. "
//          << "Use optimize_placement instead and generate instructions in
//          PlacementOptimizer." << endl;
//     return {};
// }

// Update main optimization function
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

        // Collect candidate placements and their ratios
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

        // Assign batch values to instructions and collect batch information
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

        // Re-sort layer_instructions by batch in ascending order, maintaining
        // original order for same batch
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

        // Generate info.instruction_batches based on sorted layer_instructions
        vector<int> instruction_batches;
        for (const auto &instr : layer_instructions) {
            instruction_batches.push_back(instr.batch);
        }

        all_instructions.insert(all_instructions.end(),
                                layer_instructions.begin(),
                                layer_instructions.end());

        // Collect debug information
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

// Update debug information printing function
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