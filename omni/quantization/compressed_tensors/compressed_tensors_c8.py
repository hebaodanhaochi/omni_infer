# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch

from typing import Any, Optional
from vllm.distributed import get_tensor_model_parallel_world_size, get_tensor_model_parallel_rank
from compressed_tensors.quantization import QuantizationStrategy
SUPPORTED_KV_QUANT_STRATEGY = [QuantizationStrategy.TENSOR, QuantizationStrategy.CHANNEL]

from vllm.model_executor.layers.quantization.kv_cache import BaseKVCacheMethod
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

class AscendCompressedTensorsKVCacheMethod(BaseKVCacheMethod):
    """
    Supports loading kv-cache scaling factors from compressed-tensors
    checkpoints.
    """

    def __init__(self, quant_config: CompressedTensorsConfig):
        self.validate_kv_cache_scheme(quant_config.kv_cache_scheme)
        super().__init__(quant_config)

    @staticmethod
    def validate_kv_cache_scheme(kv_cache_scheme: Optional[dict[str, Any]]):
        """
        Validator for the kv cache scheme. Useful for controlling the
        kv cache quantization schemes, that are being supported in vLLM
        :param kv_cache_scheme: the compressed-tensors kv cache scheme
        """

        if kv_cache_scheme is None:
            raise ValueError("When enable_quant_cache, " 
                "kv_cache_scheme must not be null in config.json")

        type_ = kv_cache_scheme.get("type")
        num_bits = kv_cache_scheme.get("num_bits")

        if type_ != "int" and num_bits != 8:
            raise NotImplementedError(
                "Currently supported kv cache quantization is "
                "num_bits=8, type=int, however "
                f"received num_bits={num_bits}, type={type_}")

        strategy = kv_cache_scheme.get("strategy")
        if strategy not in SUPPORTED_KV_QUANT_STRATEGY:
            raise NotImplementedError(
                f"Only support {SUPPORTED_KV_QUANT_STRATEGY} scaling factor "
                f"for compressed-tensors KV cache, found strategy: {strategy}")

        is_symmetric = kv_cache_scheme.get("symmetric")
        if not is_symmetric:
            raise NotImplementedError(
                "Only support symmetric scaling factor "
                "for compressed-tensors KV cache. "
                f"However found symmetric: {is_symmetric}")

    def create_weights(self, layer: torch.nn.Module, total_num_kv_heads: int, head_size: int):
        """
        Create "weight" (aka k_scale and v_scale)
        for an attention layer.
        """
        if self.quant_config.kv_cache_scheme is not None:
            if self.quant_config.kv_cache_scheme.get("strategy") == QuantizationStrategy.TENSOR:
                layer.k_scale = torch.nn.Parameter(torch.ones(1, dtype=torch.get_default_dtype(), device='npu'),
                                                requires_grad=False)
                layer.v_scale = torch.nn.Parameter(torch.ones(1, dtype=torch.get_default_dtype(), device='npu'),
                                                requires_grad=False)
            else:
                self.total_num_kv_heads = total_num_kv_heads
                scale_num = total_num_kv_heads * head_size
                layer.k_scale = torch.nn.Parameter(torch.ones(scale_num, dtype=torch.get_default_dtype(), device='npu'),
                                                requires_grad=False)
                layer.v_scale = torch.nn.Parameter(torch.ones(scale_num, dtype=torch.get_default_dtype(), device='npu'),
                                                requires_grad=False)


    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.quant_config.kv_cache_scheme is not None:
            scale_num = layer.k_scale.shape[0]
            tp_size = get_tensor_model_parallel_world_size()
            tp_rank = get_tensor_model_parallel_rank()

            slice_size = scale_num // min(self.total_num_kv_heads, tp_size)
            num_kv_head_replicas = tp_size // self.total_num_kv_heads if tp_size >= self.total_num_kv_heads else 1
            local_index = tp_rank // num_kv_head_replicas
            slice_start = local_index * slice_size
            slice_end = slice_start + slice_size

            if self.quant_config.kv_cache_scheme.get("strategy") == QuantizationStrategy.CHANNEL:
                layer.k_scale = torch.nn.Parameter(layer.k_scale[slice_start:slice_end].view(1, -1),
                                                requires_grad=False)
                layer.v_scale = torch.nn.Parameter(layer.v_scale[slice_start:slice_end].view(1, -1),
                                                requires_grad=False)
            else:
                layer.k_scale = torch.nn.Parameter(layer.k_scale.expand(1, slice_size), requires_grad=False)
                layer.v_scale = torch.nn.Parameter(layer.v_scale.expand(1, slice_size), requires_grad=False)

            layer.k_scale_reciprocal = torch.nn.Parameter(1/layer.k_scale.to(torch.float32),
                                                        requires_grad=False)
            layer.v_scale_reciprocal = torch.nn.Parameter(1/layer.v_scale.to(torch.float32),
                                                        requires_grad=False)

