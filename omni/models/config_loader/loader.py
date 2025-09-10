# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from dataclasses import dataclass, field, fields
import json
import os

from vllm.logger import logger
import omni.adaptors.vllm.envs as envs
from omni.models.config_loader.features import apply_eager_mode_config

default_config_path = os.path.normpath(os.path.join(os.path.abspath(__file__), '../../config'))

@dataclass
class TaskConfig:
    model_type: str = "deepseek_v3"
    hardware_platform: str = "A3"
    is_pd_disaggregation: bool = True
    is_prefill_node: bool = True # decode_node when it's False
    quant_type: str = "w8a8"
    prefill_pod_num: int = 1
    decode_pod_num: int = 1
    enable_omni_placement: bool = False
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
    use_super_kernel: bool = False
    enable_prefill_micro_batch: bool = False
    use_mlaprolog: bool = False
    opt_w2_scale_cast: bool = False
    control_accept_rate: float = -1 # <0 or >1 不控制, >=0 and <=1 控制MTP开启时接受率为该值，几乎必然导致输出结果异常，仅保证只投机1个token时满足这一数值
    omni_placement_config_path:str = None

    use_prefetch: bool = True # 是否开启预取
    expert_gate_up_prefetch: int = 50 # 默认预取大小为 50Mb；如果是权重是BF16型，设置为 30Mb
    expert_down_prefetch: int = 28 # 当权重是w8a8且ep_size > 64 时，默认预取大小为 28Mb，否则为0
    attn_prefetch: int = 96 # 默认预取大小为 96Mb

    enable_round_pipeline_comm: bool = False
    enable_pipeline_comm: bool = False
    prefill_enable_long_seq: bool = False
    prefill_enable_mla_alltoall: bool = False
    prefill_enable_mla_alltoall_local: bool = False
    fa_quant: bool = False
    c8_calib_path: str = None # 计算faquant的scale采集的kv_cache的calib地址，在test_config_prefill.json赋值
    experts_pruning: bool = False
    use_tnd_pa: bool = False  # 稠密模型使用新CANN包FIA算子，以TND+PA格式计算attention
   

@dataclass 
class ModelExtraConfig:
    parall_config: ModelParallelConfig = field(default_factory = ModelParallelConfig)
    operator_opt_config: ModelOperatorOptConfig = field(default_factory = ModelOperatorOptConfig)
    task_config: TaskConfig = field(default_factory = TaskConfig)

    def __post_init__(self):
        # Check the dependencies of use_omni_placement and omni_placement_config_path
        if self.task_config.enable_omni_placement and not self.operator_opt_config.omni_placement_config_path:
            raise ValueError(
                "When enable_omni_placement=True, omni_placement_config_path must be provided!"
            )

        # Check the dependencies of use_prefetch and prefetch_Mb
        if not self.operator_opt_config.use_prefetch:
            self.operator_opt_config.expert_gate_up_prefetch = 0
            self.operator_opt_config.expert_down_prefetch = 0
            self.operator_opt_config.attn_prefetch = 0
            logger.warning(f"[WARNING] When enable_prefetch is false, prefetch_Mb must be set to 0.")
        
        if self.task_config.hardware_platform=="ascend_a3" and \
            not self.operator_opt_config.prefill_moe_all_to_all:
            raise ValueError(f"When hardware_platform is ascend_a3, prefill_moe_all_to_all must be set to false.")

        if self.task_config.is_pd_disaggregation and \
            (self.task_config.decode_pod_num == 0 or self.task_config.prefill_pod_num == 0):
            raise ValueError(f"When is_pd_disaggregation is True, decode_pod_num and prefill_pod_num must be greater than 0.")


def filter_dict_by_dataclass(dataclass_type, data_dict):
    valid_keys = {f.name for f in fields(dataclass_type)}
    return {k: v for k, v in data_dict.items() if k in valid_keys}


def parse_model_config(model_config):
    
    # Fixed parameter key list (parameters to check)
    FIXED_KEYS = [
    "hidden_size",
    "num_attention_heads",
    "max_position_embeddings",
    "vocab_size",
    "intermediate_size",
    "n_routed_experts",
    "n_shared_experts",
    "moe_intermediate_size"
    ]
    
    extracted_params = {}
    
    vars_model_config = vars(model_config)
    for key in FIXED_KEYS:
        if key in vars_model_config:
            extracted_params[key] = vars_model_config[key]
        else:
            extracted_params[key] = None

    matches = []
    match_model_configs_path = os.path.join(default_config_path,'match_model_configs.json')

    match_model_configs_data = _loader_configs_data(match_model_configs_path)

    for model_name, model_params in match_model_configs_data.items():
        # Check if all extracted_params match model parameters
        is_match = True
        for key, value in extracted_params.items():
            # If model doesn't have this parameter or parameter values don't match
            if key not in model_params or model_params[key] != value:
                is_match = False
                break
        
        if is_match:
            matches.append(model_name)

    # Check matching results
    if len(matches) == 0:
        raise RuntimeError(f"[ERROR] No matching model found: {extracted_params}")
    elif len(matches) > 1:
        raise RuntimeError(f"[ERROR] Multiple matching models found: {matches}")
    
    if model_config.quantization_config:
        weights_type = model_config.quantization_config["config_groups"]["group_0"]["weights"]["num_bits"]
        input_activations_type = model_config.quantization_config["config_groups"]["group_0"]["input_activations"]["num_bits"]
        quant_type = f"w{weights_type}a{input_activations_type}"
    else:
        quant_type = "bf16"

    return matches[0], quant_type


def _loader_configs_data(file_path):
    try:
        with open(file_path, 'r') as f:
            configs_data = json.load(f)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"[ERROR] Invalid JSON format in config file: {e}")
    except KeyError as e:
        raise RuntimeError(f"[ERROR] Missing required key in config data: {e}")
    except TypeError as e:
        raise RuntimeError(f"[ERROR] Config structure mismatch or incorrect field types: {e}")
    except Exception as e:
        raise RuntimeError(f"[ERROR] Unexpected error while loading model extra config: {e}")

    return configs_data


def _load_best_practice_config():
    best_practice_configs_path = os.path.join(default_config_path,'best_practice_configs.json')
    
    if not os.path.exists(best_practice_configs_path):
        raise RuntimeError(f"[ERROR] Best practice configs file not found: {best_practice_configs_path}")
    
    configs_data = _loader_configs_data(best_practice_configs_path)
    
    config_map = {
        (c["model"], c["hardware"], c["precision"], c["pd_disaggregation"], c["prefill_pod_num"], c["decode_pod_num"]):
        (c["prefill_config_file"], c["decode_config_file"])
        for c in configs_data
    }

    return config_map


def _get_best_practice_config(task_config):
    config_map = _load_best_practice_config()

    best_practice_model_config_path = config_map.get((task_config.model_type,
        task_config.hardware_platform, task_config.quant_type, task_config.is_pd_disaggregation,
        task_config.prefill_pod_num, task_config.decode_pod_num), None)
    
    if best_practice_model_config_path:
        if task_config.is_prefill_node:
            best_practice_model_config_path = best_practice_model_config_path[0]
        else:  
            best_practice_model_config_path = best_practice_model_config_path[1]

        best_practice_model_config_path = os.path.join(default_config_path, best_practice_model_config_path)

        if not os.path.exists(best_practice_model_config_path):
            raise RuntimeError(f"[ERROR] Task {task_config.model_type}_{task_config.hardware_platform} requires configuration file {best_practice_model_config_path}, but not found.")
        else:
            logger.info(
                f"The task about {task_config.model_type}_{task_config.hardware_platform} load configuration file from {best_practice_model_config_path}")
            config_data = _loader_configs_data(best_practice_model_config_path)

    else:
        config_data = None
        logger.info(
            f"The task about {task_config.model_type}_{task_config.hardware_platform} does not require configuration file, using default configuration.")
    
    return config_data


def _init_model_extra_config(task_config) -> ModelExtraConfig:
    model_extra_cfg_path = envs.MODEL_EXTRA_CFG_PATH

    config_data = _get_best_practice_config(task_config)

    if config_data:

        parall_config = ModelParallelConfig(**filter_dict_by_dataclass(ModelParallelConfig,config_data['model_parallel_config']))
        operator_opt_config = ModelOperatorOptConfig(**filter_dict_by_dataclass(ModelOperatorOptConfig, config_data['operator_optimizition_config']))

        setattr(model_extra_config, 'task_config', task_config)
        setattr(model_extra_config, 'parall_config', parall_config)
        setattr(model_extra_config, 'operator_opt_config', operator_opt_config)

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
                logger.info(f"{key} loads from vllm config: {value}")
    task_config.model_type, task_config.quant_type = parse_model_config(kwargs['model_config'])
    _init_model_extra_config(task_config)
    _validate_config()
    





