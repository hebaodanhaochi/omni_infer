// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#pragma once

#ifndef EXPERT_LOAD_BALANCER_H
#define EXPERT_LOAD_BALANCER_H

#include <chrono>
#include <cstdint>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>


enum class OperationType {
    SWAP = 0,
    ADD = 1,
    REMOVE = 2,
    EMPTY = 3,
};

struct ChangeInstruction {
    int layer_idx;              // Layer index
    OperationType type;         // Operation type: SWAP, ADD, REMOVE
    int source_rank;            // Source rank
    int source_expert_id;       // Source expert ID
    int source_global_position; // Source global position
    int target_rank;            // Target rank
    int target_expert_id;       // Target expert ID (typically -1 for ADD)
    int target_global_position; // Target global position
    int prior;                  // Instruction priority
    int round = 1; // Generation round per layer: from 1 to max_slots_per_rank
    int batch = 0; // Transfer batch
    int layer_idx; // 层索引
    OperationType type;         // 操作类型：SWAP、ADD、REMOVE
    int source_rank;            // 源 rank
    int source_expert_id;       // 源专家 ID
    int source_global_position; // 源全局位置
    int target_rank;            // 目标 rank
    int target_expert_id;       // 目标专家 ID
    int target_global_position; // 目标全局位置
    int prior;                  // 指令优先级
    bool operator<(const ChangeInstruction &other) const {
        return prior < other.prior;
    }
    void print() const {
        std::cout << "ChangeInstruction {"
                  << "  layer: " << layer_idx << ", "
                  << "  batch: " << batch << ", "
                  << "  round: " << round << ", "
                  << "  type: " << (int)type << ", "
                  << "  source_rank: " << source_rank << ", "
                  << "  source_expert_id: " << source_expert_id << ", "
                  << "  source_global_position: " << source_global_position
                  << ", "
                  << "  target_rank: " << target_rank << ", "
                  << "  target_expert_id: " << target_expert_id << ", "
                  << "  target_global_position: " << target_global_position
                  << "}\n";
    }
};

struct ExpertInformation {
    int layer_idx;       // Layer index
    int rank_id;         // Device rank identifier
    int expert_id;       // Expert identifier
    int64_t activations; // Activation count
    int global_position; // Global position
    int total_count;     // Total occurrences of this expert in the layer
};

// 每层的调试信息结构体
struct LayerDebugInfo {
    int layer_idx;
    std::vector<int> input_placement;            // 输入 Placement
    std::vector<int64_t> input_activations;      // 输入激活值
    std::vector<int> initial_placement;          // 初始 Placement (f)
    std::vector<int> optimized_placement;        // 优化 Placement (g)
    std::vector<int> output_placement;           // 输出 Placement
    std::vector<ChangeInstruction> instructions; // 指令列表
    std::vector<int> instruction_batches;        // 每条指令的 batch 值
    std::vector<std::tuple<double, std::vector<int>, int>>
        candidate_placements; // (ratio, placement, budget)
};

class ExpertLoadBalancer {
  public:
    // 构造函数，初始化优化器参数
    ExpertLoadBalancer(int num_layers, int num_ranks, int num_experts_per_rank,
                       int num_redundant_per_rank, int expert_redundant_limit,
                       int rank = 0);

    // 主优化函数，返回优化指令
    std::vector<ChangeInstruction> optimize_and_generate_instructions(
        const std::vector<int> &input_placement,
        const std::vector<int64_t> &input_activations);

    // Getter 方法：基本属性
    int get_num_layers() const { return num_layers_; }
    int get_num_ranks() const { return num_ranks_; }
    int get_num_experts_per_rank() const { return num_experts_per_rank_; }
    int get_num_redundant_per_rank() const { return num_redundant_per_rank_; }
    int get_expert_redundant_limit() const { return expert_redundant_limit_; }
    int get_num_experts() const { return num_ranks_ * num_experts_per_rank_; }
    int get_max_slots_per_rank() const {
        return num_experts_per_rank_ + num_redundant_per_rank_;
    }

    // Getter 方法：私有函数的公共接口
    std::vector<std::set<int>>
    get_compute_rank_sets(const std::vector<int> &placement, int num_ranks,
                          int max_slots_per_rank) {
        return compute_rank_sets(placement, num_ranks, max_slots_per_rank);
    }
    int get_find_position_with_expert(const std::vector<int> &placement, int r,
                                      int k, int max_slots_per_rank) {
        return find_position_with_expert(placement, r, k, max_slots_per_rank);
    }
    int get_find_empty_position(const std::vector<int> &placement, int r,
                                int max_slots_per_rank) {
        return find_empty_position(placement, r, max_slots_per_rank);
    }
    std::unordered_map<int, int>
    get_compute_expert_counts(const std::vector<int> &placement, int num_ranks,
                              int max_slots_per_rank) {
        return compute_expert_counts(placement, num_ranks, max_slots_per_rank);
    }
    bool get_validate_input_size(const std::vector<int> &placement,
                                 const std::vector<int64_t> &activations,
                                 int num_layers, int num_ranks,
                                 int max_slots_per_rank) {
        return validate_input_size(placement, activations, num_layers,
                                   num_ranks, max_slots_per_rank);
    }
    bool get_validate_unique_expert_ids(const std::vector<int> &placement,
                                        int layer_idx, int num_ranks,
                                        int max_slots_per_rank) {
        return validate_unique_expert_ids(placement, layer_idx, num_ranks,
                                          max_slots_per_rank);
    }
    bool get_validate_all_experts_present(const std::vector<int> &placement,
                                          int layer_idx, int num_ranks,
                                          int max_slots_per_rank,
                                          int num_experts) {
        return validate_all_experts_present(placement, layer_idx, num_ranks,
                                            max_slots_per_rank, num_experts);
    }
    std::unordered_map<int, double>
    get_compute_expert_loads(const std::vector<ExpertInformation> &experts,
                             int num_experts) {
        return compute_expert_loads(experts, num_experts);
    }
    std::vector<int> get_allocate_expert_deployments(
        const std::unordered_map<int, double> &expert_loads, int num_experts,
        int budget_limit, int expert_redundant_limit) {
        return allocate_expert_deployments(
            expert_loads, num_experts, budget_limit, expert_redundant_limit);
    }
    std::vector<int64_t> get_compute_expert_total_activations(
        const std::vector<std::vector<ExpertInformation>> &layer_experts,
        int num_layers, int num_ranks, int num_experts_per_rank) {
        return compute_expert_total_activations(
            layer_experts, num_layers, num_ranks, num_experts_per_rank);
    }
    double
    get_compute_placement_ratio(const std::vector<int> &placement,
                                const std::vector<int64_t> &expert_activations,
                                int layer_idx, int num_ranks,
                                int max_slots_per_rank, int num_experts) {
        return compute_placement_ratio(placement, expert_activations, layer_idx,
                                       num_ranks, max_slots_per_rank,
                                       num_experts);
    }
    double get_simulate_placement_ratio(
        const std::vector<int> &placement,
        const std::unordered_map<int, double> &expert_loads, int layer_idx,
        int num_ranks, int max_slots_per_rank, int num_experts) {
        return simulate_placement_ratio(placement, expert_loads, layer_idx,
                                        num_ranks, max_slots_per_rank,
                                        num_experts);
    }
    std::vector<int> get_generate_layer_placement(
        const std::vector<std::vector<ExpertInformation>> &layer_experts,
        int layer_idx, int num_ranks, int num_experts_per_rank,
        int num_redundant_per_rank, int expert_redundant_limit,
        int budget_limit) {
        return generate_layer_placement(
            layer_experts, layer_idx, num_ranks, num_experts_per_rank,
            num_redundant_per_rank, expert_redundant_limit, budget_limit);
    }
    std::vector<int> get_select_best_layer_placement(
        const std::vector<std::vector<ExpertInformation>> &layer_experts,
        const std::vector<int> &input_placement,
        const std::vector<int64_t> &input_activations, int layer_idx,
        int num_ranks, int num_experts_per_rank, int num_redundant_per_rank,
        int expert_redundant_limit) {
        return select_best_layer_placement(
            layer_experts, input_placement, input_activations, layer_idx,
            num_ranks, num_experts_per_rank, num_redundant_per_rank,
            expert_redundant_limit);
    }
    std::vector<ExpertInformation> get_extract_layer_expert_info(
        const std::vector<int> &placement,
        const std::vector<int64_t> &activations, int layer_idx, int num_ranks,
        int max_slots_per_rank, int num_experts, int expert_redundant_limit) {
        return extract_layer_expert_info(placement, activations, layer_idx,
                                         num_ranks, max_slots_per_rank,
                                         num_experts, expert_redundant_limit);
    }
    std::vector<std::vector<ExpertInformation>> get_extract_expert_info(
        const std::vector<int> &placement,
        const std::vector<int64_t> &activations, int num_layers, int num_ranks,
        int num_experts_per_rank, int num_redundant_per_rank,
        int expert_redundant_limit) {
        return extract_expert_info(
            placement, activations, num_layers, num_ranks, num_experts_per_rank,
            num_redundant_per_rank, expert_redundant_limit);
    }
    std::pair<double, std::vector<int>> get_distribute_experts_to_ranks(
        const std::unordered_map<int, double> &expert_loads,
        const std::vector<int> &deployments, int num_ranks, int num_experts,
        int max_slots_per_rank, int current_experts_per_rank, int layer_idx) {
        return distribute_experts_to_ranks(expert_loads, deployments, num_ranks,
                                           num_experts, max_slots_per_rank,
                                           current_experts_per_rank, layer_idx);
    }

    // 修改：生成每层的指令并返回 tmp_placement
    std::pair<std::vector<ChangeInstruction>, std::vector<int>>
    get_generate_layer_instructions(std::vector<int> &current_f,
                                    const std::vector<int> &g, int layer_idx,
                                    int num_ranks, int max_slots_per_rank,
                                    int num_experts) {
        return generate_layer_instructions(current_f, g, layer_idx, num_ranks,
                                           max_slots_per_rank, num_experts);
    }

    void print_debug_info(const std::vector<LayerDebugInfo> &layer_info,
                          bool enable_debug = true);

  private:
    // 数据成员
    int rank_;
    int num_layers_;
    int num_ranks_;
    int num_experts_per_rank_;
    int num_redundant_per_rank_;
    int expert_redundant_limit_;

    // 私有成员函数（保留必要函数，移除不需要的函数）
    std::vector<std::set<int>>
    compute_rank_sets(const std::vector<int> &placement, int num_ranks,
                      int max_slots_per_rank);
    int find_position_with_expert(const std::vector<int> &placement, int r,
                                  int k, int max_slots_per_rank);
    int find_empty_position(const std::vector<int> &placement, int r,
                            int max_slots_per_rank);
    std::unordered_map<int, int>
    compute_expert_counts(const std::vector<int> &placement, int num_ranks,
                          int max_slots_per_rank);
    bool validate_input_size(const std::vector<int> &placement,
                             const std::vector<int64_t> &activations,
                             int num_layers, int num_ranks,
                             int max_slots_per_rank);
    bool validate_unique_expert_ids(const std::vector<int> &placement,
                                    int layer_idx, int num_ranks,
                                    int max_slots_per_rank);
    bool validate_all_experts_present(const std::vector<int> &placement,
                                      int layer_idx, int num_ranks,
                                      int max_slots_per_rank, int num_experts);
    std::vector<ExpertInformation> extract_layer_expert_info(
        const std::vector<int> &placement,
        const std::vector<int64_t> &activations, int layer_idx, int num_ranks,
        int max_slots_per_rank, int num_experts, int expert_redundant_limit);
    std::vector<std::vector<ExpertInformation>>
    extract_expert_info(const std::vector<int> &placement,
                        const std::vector<int64_t> &activations, int num_layers,
                        int num_ranks, int num_experts_per_rank,
                        int num_redundant_per_rank, int expert_redundant_limit);
    std::vector<int64_t> compute_expert_total_activations(
        const std::vector<std::vector<ExpertInformation>> &layer_experts,
        int num_layers, int num_ranks, int num_experts_per_rank);

    double
    compute_placement_ratio(const std::vector<int> &placement,
                            const std::vector<int64_t> &expert_activations,
                            int layer_idx, int num_ranks,
                            int max_slots_per_rank, int num_experts);

    double simulate_placement_ratio(
        const std::vector<int> &placement,
        const std::unordered_map<int, double> &expert_loads, int layer_idx,
        int num_ranks, int max_slots_per_rank, int num_experts);

    std::unordered_map<int, double>
    compute_expert_loads(const std::vector<ExpertInformation> &experts,
                         int num_experts);
    std::vector<int> allocate_expert_deployments(
        const std::unordered_map<int, double> &expert_loads, int num_experts,
        int budget_limit, int expert_redundant_limit);
    std::pair<double, std::vector<int>> distribute_experts_to_ranks(
        const std::unordered_map<int, double> &expert_loads,
        const std::vector<int> &deployments, int num_ranks, int num_experts,
        int max_slots_per_rank, int current_experts_per_rank, int layer_idx);
    std::vector<int> generate_layer_placement(
        const std::vector<std::vector<ExpertInformation>> &layer_experts,
        int layer_idx, int num_ranks, int num_experts_per_rank,
        int num_redundant_per_rank, int expert_redundant_limit,
        int budget_limit);
    std::vector<int> select_best_layer_placement(
        const std::vector<std::vector<ExpertInformation>> &layer_experts,
        const std::vector<int> &input_placement,
        const std::vector<int64_t> &input_activations, int layer_idx,
        int num_ranks, int num_experts_per_rank, int num_redundant_per_rank,
        int expert_redundant_limit);

    std::pair<std::vector<ChangeInstruction>, std::vector<int>>
    generate_layer_instructions(std::vector<int> &current_f,
                                const std::vector<int> &g, int layer_idx,
                                int num_ranks, int max_slots_per_rank,
                                int num_experts);

    void print_placement(const std::vector<int> &placement, int layer_idx,
                         const std::string &label);
    void print_instruction(const ChangeInstruction &instr);
    void print_activations(const std::vector<int64_t> &activations,
                           int layer_idx);
};

#endif // EXPERT_LOAD_BALANCER_H