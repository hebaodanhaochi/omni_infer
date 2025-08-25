# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from dataclasses import dataclass, field, fields
import json
import os

from vllm.logger import logger
from omni.models.config_loader.features import apply_eager_mode_config

default_config_path = ".\omni\models\config"

@dataclass
class TaskConfig:
    model: str = "deepseek_v3"
    hardware_platform: str = "ascend_a3"
    is_pd_disaggregation: bool = True
    is_prefill_node: bool = True # decode_node when it's False
    quant_type: str = "w8a8"
    enable_omni_placement: bool = True
    decode_gear_list: list[int] = field(default_factory = lambda: [1])
    enable_chunked_prefill: bool = False
    enable_graph_mode: bool = True


@dataclass
class ModelParallelConfig:
    dense_mlp_tp_size: int = 1
    o_proj_tp_size: int = 1
    
    redundancy_shared_expert_num: int = 0

 
@dataclass
class ModelOperatorOptConfig:
    enable_kv_rmsnorm_rope_cache: bool = True
    prefill_moe_all_to_all: bool = True
    moe_multi_stream_tune: bool = False
    best_ep: bool = False
    merge_qkv: bool = False
    two_stage_comm: bool = False
    gmm_nz: bool = False
    unquant_bmm_nz: bool = False
    decode_moe_dispatch_combine: bool = True
    enable_moe_expert_parallel: bool = True
    enable_super_kernel: bool = False
    enable_prefill_micro_batch: bool = False
    enable_mlaprolog: bool = False
    opt_w2_scale_cast: bool = False
    control_accept_rate: float = -1 # <0 or >1 不控制, >=0 and <=1 控制MTP开启时接受率为该值，几乎必然导致输出结果异常，仅保证只投机1个token时满足这一数值

    enable_prefetch: bool = True # 是否开启预取
    expert_gate_up_prefetch: int = 50 # 默认预取大小为 50Mb；如果是权重是BF16型，设置为 30Mb
    expert_down_prefetch: int = 28 # 当权重是w8a8且ep_size > 64 时，默认预取大小为 28Mb，否则为0
    attn_prefetch: int = 96 # 默认预取大小为 96Mb

    enable_round_pipeline_comm: bool = False
    enable_pipeline_comm: bool = False
    prefill_enable_long_seq: bool = False
    prefill_enable_mla_alltoall: bool = False
    prefill_enable_mla_alltoall_local: bool = False
    fa_quant: bool = False

    def __post_init__(self):
        # Check the dependencies of use_prefetch and prefetch_Mb
        if not self.enable_prefetch:
            self.expert_gate_up_prefetch = 0
            self.expert_down_prefetch = 0
            self.attn_prefetch = 0
   

@dataclass 
class ModelExtraConfig:
    parall_config: ModelParallelConfig = field(default_factory = ModelParallelConfig)
    operator_opt_config: ModelOperatorOptConfig = field(default_factory = ModelOperatorOptConfig)
    task_config: TaskConfig = field(default_factory = TaskConfig)


def filter_dict_by_dataclass(dataclass_type, data_dict):
    valid_keys = {f.name for f in fields(dataclass_type)}
    return {k: v for k, v in data_dict.items() if k in valid_keys}


def _load_best_practice_config():
    best_practice_configs_path = os.path.join(default_config_path,'best_practice_configs.json')
    
    try:
        with open(best_practice_configs_path, 'r') as f:
            configs = json.load(f)

        config_map = {
            (c["model"], c["hardware"], c["precision"], c["pd_disaggregation"]):
            (c["prefill_config_file"], c["decode_config_file"])
            for c in configs
        }

    except FileNotFoundError:
        logger.warning(f"[WARNING] Config file not found: {best_practice_configs_path}, using default configuration.")
    except json.JSONDecodeError as e:
        raise RuntimeError(f"[ERROR] Invalid JSON format in config file: {e}")
    except KeyError as e:
        raise RuntimeError(f"[ERROR] Missing required key in config data: {e}")
    except TypeError as e:
        raise RuntimeError(f"[ERROR] Config structure mismatch or incorrect field types: {e}")
    except Exception as e:
        raise RuntimeError(f"[ERROR] Unexpected error while loading model extra config: {e}")

    return config_map


def _get_best_practice_config(task_config):
    config_map = _load_best_practice_config()
    best_practice_model_config_path = config_map.get((task_config.model,
             task_config.hardware_platform, task_config.quant_type, task_config.is_pd_disaggregation))
    
    if task_config.is_prefill_node:
        best_practice_model_config_path = best_practice_model_config_path[0]
    else:  
        best_practice_model_config_path = best_practice_model_config_path[1]

    best_practice_model_config_path = os.path.join(default_config_path, best_practice_model_config_path)

    try:
        with open(best_practice_model_config_path, 'r') as f:
            config_data = json.load(f)
        
    except FileNotFoundError:
        logger.warning(f"[WARNING] Config file not found: {best_practice_model_config_path}, using default configuration.")
    except json.JSONDecodeError as e:
        raise RuntimeError(f"[ERROR] Invalid JSON format in config file: {e}")
    except KeyError as e:
        raise RuntimeError(f"[ERROR] Missing required key in config data: {e}")
    except TypeError as e:
        raise RuntimeError(f"[ERROR] Config structure mismatch or incorrect field types: {e}")
    except Exception as e:
        raise RuntimeError(f"[ERROR] Unexpected error while loading model extra config: {e}")
    
    return config_data


def _init_model_extra_config(task_config) -> ModelExtraConfig:
    config_data = _get_best_practice_config(task_config)

    parall_config = ModelParallelConfig(**config_data['model_parallel_config'])
    operator_opt_config = ModelOperatorOptConfig(**filter_dict_by_dataclass(ModelOperatorOptConfig, config_data['operator_optimizition_config']))
    
    model_config = ModelExtraConfig(
            parall_config=parall_config,
            operator_opt_config=operator_opt_config,
            task_config=task_config)

    return model_config


model_extra_config = ModelExtraConfig()

def _validate_config():
    global model_extra_config
    if not model_extra_config.task_config.enable_graph_mode:
        apply_eager_mode_config(model_extra_config.operator_opt_config)
        logger.warning(
            f"[WARNING] Eager mode disables all these optimization configurations by default."
        )


def update_task_config(**kwargs):
    global model_extra_config
    task_config = model_extra_config.task_config
    if task_config is not None and kwargs:
        for key, value in kwargs.items():
            if hasattr(task_config, key):
                setattr(task_config, key, value)
                logger.info(f"{key} loads from vllm framework dynamically: {value}")
    model_extra_config = _init_model_extra_config(task_config)
    _validate_config()
    





