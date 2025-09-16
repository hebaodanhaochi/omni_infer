import numpy as np
import logging
import torch
from typing import List, Dict, Tuple, Optional

class ExpertScheduler:
    def __init__(self, total_experts: int = 256, expert_capacity: int = 16):

        # total_experts: 系统中专家总数 (默认256)
        # expert_capacity: 每个token可激活的专家数量 (默认16)

        self.total_experts = total_experts
        self.expert_capacity = expert_capacity
        
        # 初始化专家状态: 0=正常, 1=失效
        self.expert_status = np.zeros(total_experts, dtype=np.int8)
        
        # 初始化专家权重（双份）
        self.primary_weights = [self._init_expert_weights() for _ in range(total_experts)]
        self.backup_weights = [self._init_expert_weights() for _ in range(total_experts)]
        
        # 专家迁移映射: {失效专家: 迁移目标专家}
        self.migration_map = {}
        
        # EP+DP并行相关配置
        self.ep_size = 1  # 专家并行组大小
        self.dp_size = 1  # 数据并行组大小
        self.rank = 0     # 当前设备在并行组中的排名
        
        logging.info(f"专家调度器初始化完成，共{total_experts}位专家")

    def set_parallel_config(self, ep_size: int, dp_size: int, rank: int):

        # 设置EP+DP并行配置:
        #     ep_size: 专家并行组大小
        #     dp_size: 数据并行组大小
        #     rank: 当前设备在并行组中的排名

        self.ep_size = ep_size
        self.dp_size = dp_size
        self.rank = rank
        logging.info(f"设置EP+DP并行配置: EP={ep_size}, DP={dp_size}, Rank={rank}")

    def _init_expert_weights(self) -> np.ndarray:
        """初始化专家的随机权重（模拟）"""
        return np.random.randn(1024, 1024).astype(np.float32)

    def simulate_failures(self, num_failures: int = 16):

        # num_failures: 失效专家数量 (默认16)

        if num_failures <= 0 or num_failures > self.total_experts:
            raise ValueError(f"无效的失效数量: {num_failures}")
        
        # 确定失效专家（最后N位）
        failed_experts = list(range(self.total_experts - num_failures, self.total_experts))
        logging.warning(f"模拟专家失效: {failed_experts}")
        
        # 标记专家为失效状态
        for expert_idx in failed_experts:
            self.expert_status[expert_idx] = 1
        
        # 迁移失效专家的权重
        self._migrate_failed_weights(failed_experts)
        
        return failed_experts

    def _migrate_failed_weights(self, failed_experts: List[int]):

        # failed_experts: 失效专家索引列表

        # 确定迁移目标: 第224-239号专家
        migration_targets = list(range(224, 224 + len(failed_experts)))
        
        if len(migration_targets) < len(failed_experts):
            raise RuntimeError("迁移目标位置不足")
        
        logging.info(f"正在迁移{len(failed_experts)}位失效专家的权重至目标位置: {migration_targets}")
        
        # 执行迁移
        for failed_expert, target_expert in zip(failed_experts, migration_targets):
            # 迁移主权重
            self.primary_weights[target_expert] = self.primary_weights[failed_expert].copy()
            
            # 迁移备份权重
            self.backup_weights[target_expert] = self.backup_weights[failed_expert].copy()
            
            # 记录迁移映射关系
            self.migration_map[failed_expert] = target_expert
            
            logging.debug(f"专家权重迁移: {failed_expert} -> {target_expert}")

    def get_expert_weights(self, expert_idx: int) -> Tuple[np.ndarray, np.ndarray]:

        # expert_idx: 请求的专家索引

        # 检查此专家是否为迁移目标
        if expert_idx in self.migration_map.values():
            # 是迁移目标 - 返回其当前权重
            return self.primary_weights[expert_idx], self.backup_weights[expert_idx]
        
        # 检查此专家是否已失效
        if self.expert_status[expert_idx] == 1:
            # 专家已失效但未迁移？这不应该发生
            raise RuntimeError(f"专家{expert_idx}已失效但无迁移目标")
        
        # 正常情况 - 返回专家自身的权重
        return self.primary_weights[expert_idx], self.backup_weights[expert_idx]
    
    def create_ep_mask(self) -> torch.Tensor:

        # 创建EP并行掩码，用于表示掉卡前后的专家映射关系
        # 返回:形状为[256, 256]的掩码张量，其中:mask[i, j] = 1 表示掉卡前的专家i映射到掉卡后的专家j

        mask = torch.zeros(256, 256, dtype=torch.float32)
        
        # 正常专家的映射（0-223）
        for i in range(224):
            mask[i, i] = 1.0
        
        # 失效专家的映射（240-255映射到224-239）
        for i in range(240, 256):
            mask[i, i - 16] = 1.0
        
        # 在EP并行场景下，当前设备只负责部分专家
        local_expert_start = self.rank * (256 // self.ep_size)
        local_expert_end = (self.rank + 1) * (256 // self.ep_size)
        
        # 创建本地掩码，只包含当前设备负责的专家
        local_mask = mask[local_expert_start:local_expert_end, :]
        
        logging.info(f"创建EP掩码: 设备{self.rank}负责专家{local_expert_start}-{local_expert_end}")
        return local_mask

    def dispatch_with_mask(self, inputs: torch.Tensor, 
                          gate_indices: torch.Tensor,
                          mask: Optional[torch.Tensor] = None) -> torch.Tensor:

        # inputs: 输入张量 [batch_size, seq_len, hidden_size]
        # gate_indices: 门控选择的专家索引 [batch_size, seq_len, expert_capacity]
        # mask: EP并行掩码（可选）

        if mask is None:
            mask = self.create_ep_mask()
        
        batch_size, seq_len, hidden_size = inputs.shape
        
        # 展平输入以便处理
        flat_inputs = inputs.view(-1, hidden_size)  # [total_tokens, hidden_size]
        
        # 调整门控索引以匹配展平后的输入
        flat_gate_indices = gate_indices.view(-1, self.expert_capacity)  # [total_tokens, expert_capacity]
        
        # 初始化专家输入缓冲区
        num_local_experts = mask.shape[0]
        max_tokens_per_expert = max(1, flat_inputs.size(0) // num_local_experts)
        expert_inputs = torch.zeros(num_local_experts, max_tokens_per_expert, hidden_size, 
                                   dtype=inputs.dtype, device=inputs.device)
        
        # 使用掩码处理专家分配
        for token_idx in range(flat_inputs.size(0)):
            token_input = flat_inputs[token_idx]
            
            # 获取当前token分配的所有专家
            token_experts = flat_gate_indices[token_idx]
            
            for expert_idx in token_experts:
                # 应用掩码映射专家索引
                mapped_expert_idx = torch.argmax(mask[expert_idx % num_local_experts]).item()
                
                # 获取专家对应的token位置
                token_pos = torch.sum(expert_inputs[mapped_expert_idx].sum(dim=1) != 0).item()
                
                if token_pos < max_tokens_per_expert:
                    expert_inputs[mapped_expert_idx, token_pos] = token_input
        
        return expert_inputs

    def combine_with_mask(self, expert_outputs: torch.Tensor,
                         gate_indices: torch.Tensor,
                         mask: Optional[torch.Tensor] = None) -> torch.Tensor:

        # expert_outputs: 专家输出张量 [num_experts, tokens_per_expert, hidden_size]
        # gate_indices: 门控选择的专家索引 [batch_size, seq_len, expert_capacity]
        # mask: EP并行掩码（可选）

        if mask is None:
            mask = self.create_ep_mask()
        
        batch_size, seq_len, _ = gate_indices.shape
        hidden_size = expert_outputs.shape[-1]
        
        # 初始化输出张量
        combined_output = torch.zeros(batch_size * seq_len, hidden_size, 
                                     dtype=expert_outputs.dtype, device=expert_outputs.device)
        
        # 展平门控索引以便处理
        flat_gate_indices = gate_indices.view(-1, self.expert_capacity)  # [total_tokens, expert_capacity]
        
        # 使用掩码处理专家输出合并
        for token_idx in range(flat_gate_indices.size(0)):
            token_experts = flat_gate_indices[token_idx]
            
            # 初始化当前token的输出
            token_output = torch.zeros(hidden_size, device=expert_outputs.device)
            expert_count = 0
            
            for expert_idx in token_experts:
                # 应用掩码映射专家索引
                mapped_expert_idx = torch.argmax(mask[expert_idx % mask.shape[0]]).item()
                
                # 获取专家对应的输出位置
                expert_tokens = expert_outputs[mapped_expert_idx]
                
                # 找到第一个非零输出（表示分配给该专家的token）
                for token_pos in range(expert_tokens.shape[0]):
                    if torch.any(expert_tokens[token_pos] != 0):
                        token_output += expert_tokens[token_pos]
                        expert_count += 1
                        # 移除已使用的输出以支持多个token
                        expert_tokens[token_pos] = 0
                        break
            
            # 平均专家输出
            if expert_count > 0:
                combined_output[token_idx] = token_output / expert_count
        
        # 恢复原始形状
        return combined_output.view(batch_size, seq_len, hidden_size)

    def get_system_status(self) -> Dict:
        # 获取专家系统当前状态
        active = np.sum(self.expert_status == 0)
        failed = np.sum(self.expert_status == 1)
        
        return {
            "total_experts": self.total_experts,
            "active_experts": active,
            "failed_experts": failed,
            "migration_mappings": self.migration_map,
            "migration_targets": list(self.migration_map.values()),
            "last_16_status": self.expert_status[-16:].tolist(),
            "ep_size": self.ep_size,
            "dp_size": self.dp_size,
            "rank": self.rank
        }