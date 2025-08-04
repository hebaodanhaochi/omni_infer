// SPDX-License-Identifier: MIT
// Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#ifndef PLACEMENT_OPTIMIZER_H
#define PLACEMENT_OPTIMIZER_H

#include "dynamic_eplb_greedy.h"
#include "expert_activation.h"
#include "expert_load_balancer.h" // 恢复包含 ExpertLoadBalancer 头文件
#include "placement_mapping.h"
#include <stdexcept>
#include <string>
#include <vector>


class PlacementOptimizer {
  private:
    PlacementMapping *placement_mapping_;            ///< 放置映射数据的指针
    ClusterActivation *clusterActivation_;           ///< 集群激活数据的指针
    ExpertLoadBalancer *load_balancer_;              ///< 负载均衡器实例
    GreedyExpertLoadBalancer *greedy_load_balancer_; ///< 贪婪负载均衡器实例
    int num_layers_;                                 ///< 模型中的层数
    int rank_;                                       ///< 当前进程的秩
    int world_size_;                                 ///< 进程总数（世界大小）
    int num_experts_;                                ///< 模型中的逻辑专家总数
    int num_devices_per_host_;                       ///< 每个主机的设备数
    int num_experts_per_rank_;                       ///< 每个秩的专家数
    int num_redundant_per_rank_;                     ///< 每个秩的冗余专家数
    int expert_redundant_limit_;                     ///< 专家冗余上限

    void extract_input_data(std::vector<int> &placement,
                            std::vector<int64_t> &activations);

    // 生成单层指令的函数
    std::pair<std::vector<ChangeInstruction>, std::vector<int>>
    generate_layer_instructions(std::vector<int> &current_f,
                                const std::vector<int> &g, int layer_idx,
                                int num_ranks, int max_slots_per_rank,
                                int num_experts);

    // 处理贪婪指令并生成最终指令的函数
    std::vector<ChangeInstruction> process_greedy_instructions(
        const std::vector<ChangeInstruction> &greedy_instructions,
        const std::vector<int> &placement, int max_slots_per_rank,
        int num_experts);

  public:
    PlacementOptimizer(PlacementMapping *placement_mapping,
                       ClusterActivation *clusterActivation);
    ~PlacementOptimizer();

    std::vector<ChangeInstruction> optimize();
    std::vector<ChangeInstruction> optimize(std::vector<int> placement,
                                            std::vector<int64_t> activations);

    int get_num_layers() const { return num_layers_; }
    int get_rank() const { return rank_; }
    int get_world_size() const { return world_size_; }
    int get_num_experts() const { return num_experts_; }
    int get_num_devices_per_host() const { return num_devices_per_host_; }
    int get_num_experts_per_rank() const { return num_experts_per_rank_; }
    int get_num_redundant_per_rank() const { return num_redundant_per_rank_; }
    int get_expert_redundant_limit() const { return expert_redundant_limit_; }
};

#endif // PLACEMENT_OPTIMIZER_H