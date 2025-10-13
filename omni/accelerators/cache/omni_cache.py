from dataclasses import dataclass
import math
import os
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Optional, List
import threading
import numpy as np
import torch
from vllm.distributed.parallel_state import get_tp_group, get_dp_group, get_world_group
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils import cdiv
from vllm.v1.kv_cache_interface import KVCacheConfig, AttentionSpec
from vllm.v1.utils import bind_kv_cache
from omni.adaptors.vllm.worker.npu_model_runner import NPUModelRunner
from vllm.model_executor.models.utils import extract_layer_index
from omni.models.common.layers.attention.backend.attention import AscendAttentionState
from omni.models.common.config.model_config import model_extra_config
import time
import ctypes
from omni.accelerators.cache.kv_mem_pool import KVCacheMemoryPool

logger = init_logger("vllm.v1.omni")

SIZE_BYTES_PER_LAYER = 16 * 1024 * 1024 * 1024  # 16 GB
NUM_DIE_PER_MACH = 16                           # assume A3
NZ_DIM = 16                                     # nz dim


# Load ACL library and define structures (should be done at module level)
try:
    libascendcl = ctypes.CDLL('/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/lib64/libascendcl.so')
    
    # Define enums and structures
    ACL_MEM_LOCATION_TYPE_HOST = 0
    ACL_MEM_LOCATION_TYPE_DEVICE = 1

    class aclrtMemLocation(ctypes.Structure):
        _fields_ = [
            ('id', ctypes.c_uint32),
            ('type', ctypes.c_uint32)
        ]

    class aclrtMemcpyBatchAttr(ctypes.Structure):
        _fields_ = [
            ('dstLoc', aclrtMemLocation),
            ('srcLoc', aclrtMemLocation),
            ('rsv', ctypes.c_uint8 * 16)
        ]

    # Set function prototype
    aclrtMemcpyBatch = libascendcl.aclrtMemcpyBatch
    aclrtMemcpyBatch.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.POINTER(aclrtMemcpyBatchAttr),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t)
    ]
    aclrtMemcpyBatch.restype = ctypes.c_int
    
    ACL_BATCH_COPY_AVAILABLE = True
    logger.info("ACL batch copy library loaded successfully")
except Exception as e:
    logger.warning(f"ACL batch copy not available: {e}")
    ACL_BATCH_COPY_AVAILABLE = False

class BaseOmniCache(ABC):
    MEMMAP_PATH = '/dev/hugepages/omni_cache'

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        runner: NPUModelRunner
    ):
        self.tp_rank = get_tp_group().rank
        self.tp_local_rank = get_tp_group().local_rank
        self.tp_world_size = get_tp_group().world_size
        self.dp_local_rank = get_dp_group().local_rank
        self.dp_world_size = get_dp_group().world_size
        self.dp_rank = get_dp_group().rank
        self.dp_world_size_local = NUM_DIE_PER_MACH
        self.device = runner.device

        attn_spec: AttentionSpec = kv_cache_config.kv_cache_groups[0].kv_cache_spec
        self.num_layers = len(kv_cache_config.kv_cache_groups[0].layer_names)
        self.block_size = attn_spec.block_size
        self.num_kv_heads = attn_spec.num_kv_heads
        if model_extra_config.operator_opt_config.enable_fgsa:
            self.head_size_ratio = [512, 64, 128]
            self.head_size = attn_spec.head_size - 1
            if self.head_size != 512 + 64 + 128:
                raise ValueError(f"When enabling fgsa, head_size should be 705, but got {attn_spec.head_size}.")
        else:
            self.head_size_ratio = [512, 64]
            self.head_size = attn_spec.head_size
        self.head_size_ratio = [head_size_tmp // self.tp_world_size for head_size_tmp in self.head_size_ratio]
        self.dtype = attn_spec.dtype

        if self.num_kv_heads != 1:
            raise ValueError(f"Currently only support MLA models, where num_kv_heads must be 1, but got {self.num_kv_heads}.")

        # Calculate shape and number of blocks
        self.shape, self.num_blocks = self.calc_cache_shape()

        logger.warning(f"**BaseOmniCache**: {self.shape=}, {self.tp_world_size=}")
        self.host_cache = self.initialize_shared_memory()

        # block_len_dtype: how many elements of `dtype` in one block
        # dp_offset: how many blocks to start from for current rank.
        self.block_len_dtype, self.dp_offset = self.calculate_kv_xsfer_params()
        self.device_cache = self.initialize_device_cache(kv_cache_config, runner)

    @abstractmethod
    def calc_cache_shape(self) -> Tuple[Tuple[int, ...], int]:
        pass

    @abstractmethod
    def calculate_kv_xsfer_params(self) -> Tuple[int, int]:
        pass

    @abstractmethod
    def initialize_device_cache(
        self,
        kv_cache_config: KVCacheConfig,
        runner: NPUModelRunner
    ):
        pass

    def initialize_shared_memory(self) -> torch.Tensor:
        total_numel = math.prod(self.shape)
        itemsize = self.dtype.itemsize

        return KVCacheMemoryPool(BaseOmniCache.MEMMAP_PATH, total_numel * itemsize, self.shape, self.dp_local_rank)

    def __getitem__(self, index: int):
        return self.host_cache

    @abstractmethod
    def synchronize_h2d(self) -> None:
        pass

    @abstractmethod
    def synchronize_d2h(self, key_states: torch.Tensor, value_states: torch.Tensor, slot_mapping: torch.Tensor, layer_idx: int, kv_event: torch.npu.Event) -> None:
        pass


class PrefillOmniCache(BaseOmniCache):
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        runner: NPUModelRunner,
        max_num_batched_tokens: int,
        max_num_seqs: int,
        max_model_len: int,
    ):
        super().__init__(kv_cache_config, runner)
        self.max_num_batched_tokens = max_num_batched_tokens
        self.max_num_seqs = max_num_seqs
        self.max_model_len = max_model_len
        self.arange_cpu = torch.arange(max_model_len, device='cpu', dtype=torch.int64)
        self.arange = self.arange_cpu.to(device=self.device)

        # buffer for offloading current batch's KV
        # self.batch_buffer_cpu = torch.empty(
        #     max_num_batched_tokens,
        #     self.num_nz_heads,
        #     NZ_DIM,
        #     dtype=self.dtype,
        #     device='cpu',
        #     pin_memory=True,
        # )
        
        total_slices = sum(self.head_size_ratio)
        self.batch_buffer_cpu = [
            torch.empty(
                max_num_batched_tokens * 2,
                self.num_nz_heads * self.head_size_ratio[0] // total_slices,
                NZ_DIM,
                dtype=self.dtype,
                device='cpu',
                pin_memory=True,
            ),
            torch.empty(
                max_num_batched_tokens * 2,
                self.num_nz_heads * self.head_size_ratio[1] // total_slices,
                NZ_DIM,
                dtype=self.dtype,
                device='cpu',
                pin_memory=True,
            ),
        ]
        if model_extra_config.operator_opt_config.enable_fgsa:
            self.batch_buffer_cpu.append(torch.empty(
                        max_num_batched_tokens * 2,
                        self.num_nz_heads* self.head_size_ratio[2] // total_slices,
                        NZ_DIM,
                        dtype=self.dtype,
                        device='cpu',
                        pin_memory=True,
                    ))
            logger.warning(f"**PrefillOmniCache**: CPU buffer shape is {self.batch_buffer_cpu[0].shape}, " \
                        f"{self.batch_buffer_cpu[1].shape}, {self.batch_buffer_cpu[2].shape}")
        else:
            logger.warning(f"**PrefillOmniCache**: CPU buffer shape is {self.batch_buffer_cpu[0].shape}, " \
                        f"{self.batch_buffer_cpu[1].shape}")

        self.batch_slots_cpu = torch.zeros(
            max_num_batched_tokens * 2,
            dtype=torch.int64,
            device="cpu",
            pin_memory=True,
        )
        self.d2h_stream = torch.npu.Stream(device=self.device)
        self.copy_thread = None
        self.copy_lock = threading.Lock()

        # buffer for prefix/chunk
        # layout: TND, where T is max possible total KV tokens for a batch
        self.prefix_buffer_npu = torch.empty(
            max_num_seqs * max_model_len,
            self.num_kv_heads,
            self.head_size,
            dtype=self.dtype,
            device=self.device,
        )
        self.h2d_stream = torch.npu.Stream(device=self.device)
        self.h2d_event = torch.npu.Event(blocking=False, enable_timing=False)

    def calc_cache_shape(self) -> Tuple[Tuple[int, ...], int]:
        self.tp_node_id = self.tp_rank // NUM_DIE_PER_MACH
        self.tp_nnodes = divide_or_raise(self.tp_world_size, NUM_DIE_PER_MACH)

        # For prefill, each node only needs to store a segment of KV cache.
        # For example, if head_size = 576, and TP is across 2 nodes, then
        # node0 stores [0, 288) and node1 stores [288, 576).
        self.local_head_size = divide_or_raise(self.head_size, self.tp_nnodes)
        shape, num_blocks = PrefillOmniCache.calc_cache_shape_for_prefill(
            num_layers=self.num_layers,
            block_size=self.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.local_head_size,
            dtype=self.dtype,
        )
        total_num_nz_heads = shape[-1]                              # e.g., 36
        rank_num_nz_heads = total_num_nz_heads // NUM_DIE_PER_MACH  # 2
        remainder = total_num_nz_heads % NUM_DIE_PER_MACH           # 4

        # [3, 3, 3, 3, 2, 2, ...]
        get_rank_heads = lambda rank: rank_num_nz_heads + 1 if rank < remainder else rank_num_nz_heads
        starts = [0]
        for i in range(NUM_DIE_PER_MACH):
            starts.append(starts[-1] + get_rank_heads(i))
        assert starts[-1] == total_num_nz_heads, f"{total_num_nz_heads=}, while {starts=}."

        # how many nz heads the current rank is responsible to copy
        self.nz_heads_slc = slice(starts[self.tp_local_rank], starts[self.tp_local_rank+1])
        self.num_nz_heads = self.nz_heads_slc.stop - self.nz_heads_slc.start

        return shape, num_blocks

    @staticmethod
    def calc_cache_shape_for_prefill(
        num_layers: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        dtype: torch.dtype,
    ) -> Tuple[Tuple[int, ...], int]:
        itemize = dtype.itemsize
        numel_per_layer = divide_or_raise(SIZE_BYTES_PER_LAYER, itemize)
        numel_per_block = block_size * num_kv_heads * head_size
        num_blocks_prefill = numel_per_layer // numel_per_block  # floor division

        p_shape = (
            num_blocks_prefill,
            num_layers,
            block_size,
            # num_kv_heads * divide_or_raise(head_size, NZ_DIM),  # 36 (44) if TP16 for DSV3 (DSV3.2)
            # NZ_DIM,
            head_size
        )

        return p_shape, num_blocks_prefill

    def calculate_kv_xsfer_params(self) -> Tuple[int, int]:
        block_len_dtype = math.prod(self.shape[1:])
        dp_offset = 0
        return block_len_dtype, dp_offset

    def initialize_device_cache(
        self,
        kv_cache_config: KVCacheConfig,
        runner: NPUModelRunner
    ) -> Optional[Tuple[torch.Tensor]]:
        if not model_extra_config.operator_opt_config.enable_fgsa:
            return None

        # For DSV3.2, create a volatile KV cache and block_table on device
        max_num_blocks_per_req = cdiv(runner.max_model_len, self.block_size)
        num_blocks = runner.max_num_reqs * max_num_blocks_per_req
        volatile_table = torch.arange(
            1, 1 + num_blocks,
            dtype=torch.int32,
            device=runner.device).view(runner.max_num_reqs, max_num_blocks_per_req)

        kv_cache_spec: AttentionSpec = kv_cache_config.kv_cache_groups[0].kv_cache_spec
        kv_cache_shape = runner.attn_backends[0].get_kv_cache_shape(
            num_blocks + 4,  # avoid overflowing
            kv_cache_spec.block_size,
            kv_cache_spec.num_kv_heads,
            kv_cache_spec.head_size
        )
        volatile_cache = runner.attn_backends[0].init_kv_cache_each_layer(
            kv_cache_shape,
            runner.dtype,
            runner.device,
            runner.model_config,
            runner.enable_torchair_graph_mode
        )

        if not isinstance(volatile_cache, tuple):
            raise RuntimeError(f"The KV cache should be a tuple, but got {type(volatile_cache)}.")
        if not all([isinstance(t, torch.Tensor) for t in volatile_cache]):
            raise RuntimeError("Error! All elements in volatile cache should be tensors.")
        if len(volatile_cache) != 4:
            raise RuntimeError(f"There should be 4 tensors in KV cache, but got {len(volatile_cache)}.")

        bytes_mb = sum([t.nbytes for t in volatile_cache]) / 1024**2
        logger.warning(f"**PrefillOmniCache**: {num_blocks} blocks are allocated for volatile KV cache which consumes {bytes_mb:.2f} MB.")

        self.volatile_table = volatile_table
        return volatile_cache

    def get_prefill_prefix_copy_meta(
        self,
        block_size,
        kv_lens: np.ndarray,
        query_lens_list: list[int],
        block_tables: np.ndarray,
        attn_state: AscendAttentionState,
    ) -> Optional["PrefixCopyMeta"]:
        if attn_state != AscendAttentionState.ChunkedPrefill:
            return None

        bsz = block_tables.shape[0]
        all_segs, q_slots, q_slot_start = [], [], 0
        last_block_idx, remainder = (kv_lens-1) // block_size, kv_lens % block_size
        assert np.all(remainder == 0), f"For APC, remainder should be zeros, but {kv_lens=}."

        for i in range(bsz):
            m = last_block_idx[i]

            if m < 0:
                segs = []
            elif m == 0:
                single_block = block_tables[i, 0].item()
                segs = [[single_block, single_block+1]]
            else:
                bt = block_tables[i, :m+1]
                # bt[idx] - bt[idx-1] != 1
                split_idx = np.where(np.diff(bt, n=1, axis=0) != 1)[0] + 1
                start_idx = np.r_[0, split_idx]
                end_idx = np.r_[split_idx - 1, m]

                # consecutive blocks [start_blocks[j], start_blocks[j]+1, ..., end_blocks[j]-1] are occupied
                start_blocks = bt[start_idx]
                end_blocks = bt[end_idx] + 1  # exclusive
                segs = np.stack([start_blocks, end_blocks], axis=1).tolist()  # (N_seg, 2)

            all_segs.append(segs)
            q_slot_start += kv_lens[i]
            q_slots.append(self.arange_cpu[:query_lens_list[i]] + q_slot_start)
            q_slot_start += query_lens_list[i]

        q_slots = torch.cat(q_slots).to(device=self.device, non_blocking=True)
        prefix_meta = PrefixCopyMeta(consecutive_blocks=all_segs,
                                     query_lens=query_lens_list,
                                     query_slots=q_slots)
        return prefix_meta

    def get_volatile_metadata(
        self,
        query_lens_list: list[int],
        seq_lens_list: list[int],
        graph_pad_size: int,
        pad_slot_id: int,
        orig_slot_mapping: torch.Tensor,
    ):
        self.batch_slots_cpu[:orig_slot_mapping.numel()].copy_(orig_slot_mapping, non_blocking=True)
        if not model_extra_config.operator_opt_config.enable_fgsa:
            return None, None

        max_num_blocks_per_req = self.volatile_table.shape[1]
        slot_mapping = []
        for i, (q_len, seq_len) in enumerate(zip(query_lens_list, seq_lens_list)):
            start = (i * max_num_blocks_per_req + 1) * self.block_size
            slot_mapping.append(self.arange[seq_len-q_len:seq_len] + start)
        if graph_pad_size > 0:
            padding = torch.full((graph_pad_size,),
                                 fill_value=pad_slot_id,
                                 dtype=self.arange.dtype,
                                 device=self.arange.device)
            slot_mapping.append(padding)
        slot_mapping = torch.cat(slot_mapping, dim=0)

        if slot_mapping.shape != orig_slot_mapping.shape:
            raise RuntimeError(f"Slot mapping shape mismatch! {slot_mapping.shape=}, {orig_slot_mapping.shape=}.")
        return self.volatile_table, slot_mapping

    def synchronize_h2d(
        self,
        prefix_meta: "PrefixCopyMeta",
        layer_idx: int,
    ) -> None:
        """When prefix is hit, load the relevant KV from CPU to device buffer.
        key_states: (Tq, N, Dk)
        values_states: (Tq, N, Dv)
        """
        if prefix_meta is None or layer_idx >= self.num_layers:
            return
        # device = self.prefix_buffer_npu.device
        copy_start = 0
        with torch.npu.stream(self.h2d_stream):
            # kv_states = torch.cat([key_states, value_states], dim=-1)
            for i, (block_ranges, q_len) in enumerate(zip(prefix_meta.consecutive_blocks, prefix_meta.query_lens)):
                for start_block, end_block in block_ranges:
                    copy_len = (end_block - start_block) * self.block_size
                    cpy_dst = self.prefix_buffer_npu[copy_start:copy_start+copy_len]
                    cpy_src = self.host_cache[start_block:end_block, layer_idx].pin_memory()
                    cpy_dst.copy_(cpy_src.view_as(cpy_dst), non_blocking=True)
                    copy_start += copy_len
                copy_start += q_len
            self.h2d_event.record(self.h2d_stream)

    # def synchronize_d2h(
    #     self,
    #     kv_states: List[torch.Tensor],
    #     layer_idx: int,
    #     kv_event: torch.npu.Event,
    # ) -> None:
    #     if self.copy_thread and self.copy_thread.is_alive():
    #         # wait for the buffer->host operation called last time (i.e., in the last layer)
    #         self.copy_thread.join()
    #     if model_extra_config.operator_opt_config.enable_fgsa:
    #         kv_a, k_pe, k_indexer = kv_states
    #     else:
    #         kv_a, k_pe = kv_states
    #     # if self.tp_local_rank == 0:
    #     #     dump_root = "/data/yyx/d2h_dump"
    #     #     os.makedirs(dump_root, exist_ok=True)      # 确保目录存在
    #     #     for name, t in zip(("kv_a", "k_pe"), (kv_a, k_pe)):
    #     #         torch.save(t.cpu(), f"{dump_root}/p_node_tensor_layer_{layer_idx}_{name}.pt")
    #     num_tokens = kv_a.shape[0]

    #     total_head_slices = sum(self.head_size_ratio)
    #     if model_extra_config.operator_opt_config.enable_fgsa:
    #         self.local_head_size_kvi = [self.local_head_size * self.head_size_ratio[0] // total_head_slices,
    #                                     self.local_head_size * self.head_size_ratio[1] // total_head_slices,
    #                                     self.local_head_size * self.head_size_ratio[2] // total_head_slices]
    #         slices = [list(range(self.tp_local_rank*self.head_size_ratio[0],(self.tp_local_rank+1)*self.head_size_ratio[0])),
    #                   list(range(self.tp_local_rank*self.head_size_ratio[1],(self.tp_local_rank+1)*self.head_size_ratio[1])),
    #                   list(range(self.tp_local_rank*self.head_size_ratio[2],(self.tp_local_rank+1)*self.head_size_ratio[2]))]
    #     else:
    #         self.local_head_size_kvi = [self.local_head_size * self.head_size_ratio[0] // total_head_slices,
    #                                     self.local_head_size * self.head_size_ratio[1] // total_head_slices]
    #         slices = [list(range(self.tp_local_rank*self.head_size_ratio[0],(self.tp_local_rank+1)*self.head_size_ratio[0])),
    #                   list(range(self.tp_local_rank*self.head_size_ratio[1],(self.tp_local_rank+1)*self.head_size_ratio[1]))]

    #     d2h_event = torch.npu.Event(blocking=False, enable_timing=False)
    #     with torch.npu.stream(self.d2h_stream):
    #         self.d2h_stream.wait_event(kv_event)  # wait for main stream to compute key_states and value_states
    #         kv_a = (
    #             kv_a[..., self.tp_node_id*self.local_head_size_kvi[0] : (self.tp_node_id+1)*self.local_head_size_kvi[0]] # (T, 36, 16) for DSV3 and (T, 44, 16) for DSV3.2
    #         )
    #         self.batch_buffer_cpu[0][:num_tokens,:,self.tp_local_rank].copy_(kv_a[..., slices[0]].squeeze(1), non_blocking=True)
    #         k_pe = (
    #             k_pe[..., self.tp_node_id*self.local_head_size_kvi[1] : (self.tp_node_id+1)*self.local_head_size_kvi[1]]
    #              # (T, 36, 16) for DSV3 and (T, 44, 16) for DSV3.2
    #         )
    #         self.batch_buffer_cpu[1][:num_tokens,:,self.tp_local_rank].copy_(k_pe[..., slices[1]].squeeze(1), non_blocking=True)
    #         if model_extra_config.operator_opt_config.enable_fgsa:
    #             k_indexer = (
    #                 k_indexer[..., self.tp_node_id*self.local_head_size_kvi[2] : (self.tp_node_id+1)*self.local_head_size_kvi[2]]
    #                 # (T, 36, 16) for DSV3 and (T, 44, 16) for DSV3.2
    #             )
    #             self.batch_buffer_cpu[2][:num_tokens,:,self.tp_local_rank].copy_(k_indexer[..., slices[2]].squeeze(1), non_blocking=True)
    #         d2h_event.record(self.d2h_stream)
    #     # need to keep it, but why?
    #     kv_states[0].record_stream(self.d2h_stream)

    #     # if self.tp_local_rank == 0:
    #     #     dump_root = "/data/yyx/d2h_dump1"
    #     #     os.makedirs(dump_root, exist_ok=True)      # 确保目录存在
    #     #     for name, t in zip(("kv_a", "k_pe"), (kv_a, k_pe)):
    #     #         torch.save(t.cpu(), f"{dump_root}/p_node_tensor_layer_{layer_idx}_{name}.pt")

    #     self.copy_thread = threading.Thread(
    #         target=self._update_host_cache_thread,
    #         args=(num_tokens, layer_idx, slices, d2h_event),
    #         daemon=False,
    #     )
    #     self.copy_thread.start()

    # def _update_host_cache_thread(self, num_tokens, layer_idx, slices, event):
    #     torch.npu.set_device(self.device)  # On Ascend, the device context is thread-local.
    #     event.synchronize()  # block current thread until event finishes
    #     with self.copy_lock:
    #         block_ids = self.batch_slots_cpu[:num_tokens:self.block_size] // self.block_size
    #         blocks = [self.host_cache.get_block(i) for i in block_ids]

    #         for i, block in enumerate(blocks):
    #             for j, kv_x in enumerate(block):
    #                 end = ( i + 1 ) * self.block_size
    #                 end = end if end < num_tokens else num_tokens
    #                 kv_x[layer_idx, : end-i*self.block_size, slices[j]] = self.batch_buffer_cpu[j][i * self.block_size: end, : , self.tp_local_rank]

    # modified by gpt to improve efficiency
    def synchronize_d2h(
        self,
        kv_states: List[torch.Tensor],
        layer_idx: int,
        kv_event: torch.npu.Event,
    ) -> None:
        # 保持与原逻辑一致：上一层的落盘线程若未结束，先等待，避免复用缓冲时数据竞争
        if self.copy_thread and self.copy_thread.is_alive():
            self.copy_thread.join()

        if model_extra_config.operator_opt_config.enable_fgsa:
            kv_a, k_pe, k_indexer = kv_states
        else:
            kv_a, k_pe = kv_states

        num_tokens = kv_a.shape[0]

        # 根据 head_size_ratio 计算各段的本地列数
        total_head_slices = sum(self.head_size_ratio)
        if model_extra_config.operator_opt_config.enable_fgsa:
            self.local_head_size_kvi = [
                self.local_head_size * self.head_size_ratio[0] // total_head_slices,
                self.local_head_size * self.head_size_ratio[1] // total_head_slices,
                self.local_head_size * self.head_size_ratio[2] // total_head_slices,
            ]
            # 用连续切片区间而不是 list 索引，避免高级索引导致的 gather 和碎片访问
            slice_ranges = [
                (self.tp_local_rank * self.head_size_ratio[0], (self.tp_local_rank + 1) * self.head_size_ratio[0]),
                (self.tp_local_rank * self.head_size_ratio[1], (self.tp_local_rank + 1) * self.head_size_ratio[1]),
                (self.tp_local_rank * self.head_size_ratio[2], (self.tp_local_rank + 1) * self.head_size_ratio[2]),
            ]
        else:
            self.local_head_size_kvi = [
                self.local_head_size * self.head_size_ratio[0] // total_head_slices,
                self.local_head_size * self.head_size_ratio[1] // total_head_slices,
            ]
            slice_ranges = [
                (self.tp_local_rank * self.head_size_ratio[0], (self.tp_local_rank + 1) * self.head_size_ratio[0]),
                (self.tp_local_rank * self.head_size_ratio[1], (self.tp_local_rank + 1) * self.head_size_ratio[1]),
            ]

        d2h_event = torch.npu.Event(blocking=False, enable_timing=False)
        with torch.npu.stream(self.d2h_stream):
            # 等待计算流完成本层计算
            self.d2h_stream.wait_event(kv_event)

            # 段0（kv_a）：先按 node 连续切片，再按 local_rank 连续切片，保证源是 contiguous，有利于 DMA
            node0_s = self.tp_node_id * self.local_head_size_kvi[0]
            node0_e = (self.tp_node_id + 1) * self.local_head_size_kvi[0]
            col0_s, col0_e = slice_ranges[0]
            kv_a_slice = kv_a[..., node0_s:node0_e][..., col0_s:col0_e].contiguous()
            self.batch_buffer_cpu[0][:num_tokens, :, self.tp_local_rank].copy_(kv_a_slice.squeeze(1), non_blocking=True)

            # 段1（k_pe）
            node1_s = self.tp_node_id * self.local_head_size_kvi[1]
            node1_e = (self.tp_node_id + 1) * self.local_head_size_kvi[1]
            col1_s, col1_e = slice_ranges[1]
            k_pe_slice = k_pe[..., node1_s:node1_e][..., col1_s:col1_e].contiguous()
            self.batch_buffer_cpu[1][:num_tokens, :, self.tp_local_rank].copy_(k_pe_slice.squeeze(1), non_blocking=True)

            # 段2（k_indexer）可选
            if model_extra_config.operator_opt_config.enable_fgsa:
                node2_s = self.tp_node_id * self.local_head_size_kvi[2]
                node2_e = (self.tp_node_id + 1) * self.local_head_size_kvi[2]
                col2_s, col2_e = slice_ranges[2]
                k_indexer_slice = k_indexer[..., node2_s:node2_e][..., col2_s:col2_e].contiguous()
                self.batch_buffer_cpu[2][:num_tokens, :, self.tp_local_rank].copy_(k_indexer_slice.squeeze(1), non_blocking=True)

            # 记录 D2H 结束事件（异步）
            d2h_event.record(self.d2h_stream)

        # 需要保留，避免张量被提前释放
        kv_states[0].record_stream(self.d2h_stream)

        # 启动落盘线程：仅把连续切片区间传过去，避免在子线程里再构造 list 索引
        self.copy_thread = threading.Thread(
            target=self._update_host_cache_thread,
            args=(num_tokens, layer_idx, slice_ranges, d2h_event),
            daemon=False,
        )
        self.copy_thread.start()


    def _update_host_cache_thread(self, num_tokens, layer_idx, slice_ranges, event):
        # Ascend: 线程本地设备上下文
        torch.npu.set_device(self.device)
        # 等待 D2H 完成
        event.synchronize()

        with self.copy_lock:
            block_ids = self.batch_slots_cpu[:num_tokens:self.block_size] // self.block_size
            blocks = [self.host_cache.get_block(i) for i in block_ids]

            for i, block in enumerate(blocks):
                # 计算当前块的行范围 [row0, row1)
                row0 = i * self.block_size
                row1 = num_tokens if (i + 1) * self.block_size > num_tokens else (i + 1) * self.block_size
                rows = row1 - row0

                # 逐段写入, 目标也是连续列切片 [col_s:col_e]，避免 list 索引导致的 CPU 端散射
                for j, kv_x in enumerate(block):
                    col_s, col_e = slice_ranges[j]
                    # 目标：kv_x[layer_idx, :rows, col_s:col_e]
                    # 源：self.batch_buffer_cpu[j][row0:row1, :, self.tp_local_rank]（连续行块）
                    kv_x[layer_idx, :rows, col_s:col_e] = self.batch_buffer_cpu[j][row0:row1, :, self.tp_local_rank]

class DecodeOmniCache(BaseOmniCache):
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        runner: NPUModelRunner
    ):
        super().__init__(kv_cache_config, runner)
        self.decode_h2d_stream = torch.npu.Stream(device=self.device)

        self.layer_indices = {
            layer_name: extract_layer_index(layer_name)
            for layer_name in self.device_cache.keys()
        }
        if self.device_cache:
            first_key_name = next(iter(self.device_cache))
            self.device = self.device_cache[first_key_name][0].device

        self.enable_fgsa = model_extra_config.operator_opt_config.enable_fgsa

        dp_rank = self.dp_local_rank

        # local_block_ids = [list(range(blocks_per_rank)), list(range(blocks_per_rank))]
        # blocks_per_rank = self.host_cache.shape[1]
        blocks_per_rank = self.host_cache.num_blocks

        self.block_table = torch.arange(blocks_per_rank, dtype=torch.long, device=self.device)
        # self.buffer = self.host_cache[dp_rank, :blocks_per_rank].to(self.device, non_blocking=True)
        self._copy_stream = getattr(self, "_copy_stream", torch.npu.Stream())

    def calc_cache_shape(self) -> Tuple[Tuple[int, ...], int]:
        return DecodeOmniCache.calc_cache_shape_for_decode(
            num_layers=self.num_layers,
            block_size=self.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            dtype=self.dtype,
        )

    @staticmethod
    def calc_cache_shape_for_decode(
        num_layers: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        dtype: torch.dtype,
    ) -> Tuple[Tuple[int, ...], int]:
        itemize = dtype.itemsize
        numel_per_layer = divide_or_raise(SIZE_BYTES_PER_LAYER, itemize)
        numel_per_block = block_size * num_kv_heads * head_size
        # For decode, each DP rank has an independent KV cache manager for block allocation.
        # Thus, we should divide num_blocks by the number of managers on each node.
        num_blocks_decode = (numel_per_layer // numel_per_block) // NUM_DIE_PER_MACH

        # Here we 'reshape' the cache to (num_dies, num_blocks_per_die, ...) for efficient addressing.
        d_shape = (
            NUM_DIE_PER_MACH,
            num_blocks_decode,
            num_layers,
            block_size,
            # num_kv_heads * divide_or_raise(head_size, NZ_DIM),
            # NZ_DIM,
            head_size
        )

        return d_shape, num_blocks_decode

    def calculate_kv_xsfer_params(self) -> Tuple[int, int]:
        block_len_dtype = math.prod(self.shape[2:])
        dp_offset = self.dp_local_rank * self.num_blocks
        return block_len_dtype, dp_offset

    def initialize_device_cache(
        self,
        kv_cache_config: KVCacheConfig,
        runner: NPUModelRunner
    ) -> Optional[Dict[str, Tuple[torch.Tensor]]]:
        kv_caches = {}
        for i, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
            kv_cache_spec = kv_cache_group.kv_cache_spec
            for layer_name in kv_cache_group.layer_names:
                tensor_config = kv_cache_config.tensors[layer_name]
                if tensor_config.size % kv_cache_spec.page_size_bytes != 0:
                    raise RuntimeError("tensor_config.size must be divisible by kv_cache_spec.page_size_bytes")
                num_blocks = tensor_config.size // kv_cache_spec.page_size_bytes
                if isinstance(kv_cache_spec, AttentionSpec):
                    kv_cache_shape = runner.attn_backends[i].get_kv_cache_shape(
                        num_blocks,
                        kv_cache_spec.block_size,
                        kv_cache_spec.num_kv_heads,
                        kv_cache_spec.head_size
                    )
                    kv_caches[layer_name] = runner.attn_backends[i].init_kv_cache_each_layer(
                        kv_cache_shape,
                        runner.dtype,
                        runner.device,
                        runner.model_config,
                        runner.enable_torchair_graph_mode
                    )
                else:
                    raise ValueError("Unknown KV cache spec type.")
        return kv_caches

    # @staticmethod
    def combine_after_pull(self, tensor: torch.Tensor, tp_nnodes: int):
        if tp_nnodes == 1:
            if not self.enable_fgsa:
                tensor = tensor.transpose(-2, -3).contiguous()
            return tensor

        num_block, num_layer, block_size, nz_heads, nz_dim = tensor.shape
        tensor = tensor.view(num_block,
                             tp_nnodes,
                             num_layer,
                             block_size,
                             divide_or_raise(nz_heads, tp_nnodes),
                             nz_dim)
        if self.enable_fgsa:
            tensor = tensor.permute(0, 2, 3, 1, 4, 5).reshape(
                num_block, num_layer, block_size, nz_heads, nz_dim,
            )
        else:
            tensor = tensor.permute(0, 2, 1, 4, 3, 5).reshape(
                num_block, num_layer, nz_heads, block_size, nz_dim,
            )
        return tensor


    def synchronize_h2d(self, local_block_ids: List[List[int]], tp_nnodes: int = 1) -> None:
        layer_indices = self.device_cache.keys()
        npu_blocks = []
        device_id = None
        for block_id in local_block_ids[0]:
            layers = []
            for layer_name in layer_indices:
                if device_id is None:
                    device_id = self.device_cache[layer_name][0][block_id].device.index
                if model_extra_config.operator_opt_config.enable_fgsa:
                    layers.append(
                        (
                            self.device_cache[layer_name][0][block_id],
                            self.device_cache[layer_name][1][block_id],
                            self.device_cache[layer_name][2][block_id],
                        ) 
                    )
                else:
                    layers.append(
                        (
                            self.device_cache[layer_name][0][block_id],
                            self.device_cache[layer_name][1][block_id]
                        ) 
                    )
            npu_blocks.append(layers)
        for idx_blc in range((len(local_block_ids[1]) + 10 - 1) // 10):
            if (idx_blc + 1) * 10 > len(local_block_ids[1]):
                end_idx = len(local_block_ids[1])
            else:
                end_idx = (idx_blc + 1) * 10
            self.host_cache.batch_layer_copy_to_npu(local_block_ids[1][idx_blc*10:end_idx], 
                                                    npu_blocks[idx_blc*10:end_idx], len(layers), device_id)


    def synchronize_d2h(self, key_states: torch.Tensor, value_states: torch.Tensor, slot_mapping: torch.Tensor, layer_idx: int, kv_event: torch.npu.Event) -> None:
        raise NotImplementedError


def divide_or_raise(a: int, b: int):
    if a % b != 0:
        raise ValueError(f"Error! Number 'a' {a} is not divisible by number 'b' {b}.")
    return a // b


def create_omni_cache(
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    runner: NPUModelRunner
) -> BaseOmniCache:
    """
    Factory function to create the appropriate BaseOmniCache instance based on the is_prefill flag.

    Args:
        kv_cache_config: Configuration for the KV cache
        vllm_config: The VllmConfig object
        runner: NPU model runner instance

    Returns:
        PrefillOmniCache or DecodeOmniCache instance based on the is_prefill flag
    """
    is_prefill = vllm_config.kv_transfer_config.kv_role != "kv_consumer"
    if is_prefill:
        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        max_model_len = vllm_config.scheduler_config.max_model_len
        omni_cache = PrefillOmniCache(kv_cache_config, runner, max_num_batched_tokens=max_num_batched_tokens, max_num_seqs=max_num_seqs, max_model_len=max_model_len)
        runner.kv_caches = None
        for layer_name in kv_cache_config.kv_cache_groups[0].layer_names:
            vllm_config.compilation_config.static_forward_context[layer_name].kv_cache = [None]
    else:
        omni_cache = DecodeOmniCache(kv_cache_config, runner)
        assert omni_cache.device_cache is not None
        bind_kv_cache(
            omni_cache.device_cache,
            vllm_config.compilation_config.static_forward_context,
            runner.kv_caches,
        )
    return omni_cache


@dataclass
class PrefixCopyMeta:
    consecutive_blocks: list[list[Tuple[int, int]]]
    """The starts and ends of consecutive full blocks."""

    query_lens: list[int]
    """Number of tokens per sample in current batch."""

    query_slots: torch.Tensor
    """The positions to store the KV of current tokens."""

    num_actual_tokens: int = None
    """Total number of tokens in current batch."""

    num_copy_blocks: int = None
    """Total number of blocks in KV cache to copy."""

    last_block_id: Optional[int] = None
    """The last block which might be partially filled. In APC, it must be None."""

    last_block_len: Optional[int] = None
    """Number of tokens filled in the last block."""

    def __post_init__(self):
        if len(self.consecutive_blocks) != len(self.query_lens):
            raise RuntimeError(f"Lengths mismatch! {len(self.consecutive_blocks)=}, while {len(self.query_lens)=}.")
        self.num_actual_tokens = sum(self.query_lens)
        flatten = [pair[1] - pair[0] for segs in self.consecutive_blocks for pair in segs]
        total_copy_ops = len(flatten)
        total_copy_blocks = sum(flatten)

        if get_world_group() == 0:
            logger.warning(f"!!! Totally {total_copy_ops} copy operations with {total_copy_blocks} blocks will be executed. ***")

        self.num_copy_blocks = total_copy_blocks
