import torch

from omni import ModelEngine

# 初始化引擎（配置EP+DP并行）
engine = ModelEngine(
    "moe_model.om", 
    config_path="configs/parallel_config.yaml"
)

# 获取专家系统状态
status = engine.get_expert_system_status()
print(f"并行配置: EP={status['ep_size']}, DP={status['dp_size']}, Rank={status['rank']}")
print(f"活跃专家数量: {status['active_experts']}/{status['total_experts']}")

# 在DP组内广播输入数据（简化示例）
input_data = torch.randn(32, 128, 1024)  # [batch, seq, hidden]
if dp_rank == 0:  # DP组内主节点
    broadcast_data = input_data
else:
    broadcast_data = torch.empty_like(input_data)
    
# DP组内广播
dist.broadcast(broadcast_data, src=0, group=dp_group)

# 执行推理（每个设备处理部分专家）
output = engine.infer(broadcast_data)

# 在DP组内收集结果（AllReduce）
dist.all_reduce(output, op=dist.ReduceOp.SUM, group=dp_group)
output /= dp_size  # 平均结果

# 最终输出（每个设备获得完整结果）
print(f"输出形状: {output.shape}")