import torch
import torch_npu
import mmap
import os
from typing import List, Tuple
import ctypes
import time
from omni.accelerators.cache.ascend_acl import *

from omni.models.common.config.model_config import model_extra_config
from vllm.distributed.parallel_state import get_tp_group, get_dp_group, get_world_group

from vllm.logger import init_logger
logger = init_logger("vllm.v1.omni")

class KVCacheMemoryPool:
    """
    A CPU memory pool for KV cache blocks using hugepage shared memory.
    Simulates vLLM's KV cache block pool with BF16 data type.
    Uses mmap for shared memory access between processes.
    """
    
    def __init__(self, hugepage_path: str, mmap_size: int, shape, rank: int = 0):
        """
        Initialize KV cache memory pool with mmap'd hugepage shared memory.
        
        Args:
            hugepage_path: Path to hugepage shared memory file (e.g., '/dev/hugepages/huge_shm')
            mmap_size: Size of memory mapping in bytes
        """
        self.mmap_size = mmap_size
        self.dtype = torch.bfloat16
        self.element_size = 2  # bfloat16 = 2 bytes
        self.tp_world_size = get_tp_group().world_size

        if model_extra_config.operator_opt_config.enable_fgsa:
            self.head_size_ratio = [512, 64, 128]
        else:
            self.head_size_ratio = [512, 64]
        self.head_size_ratio = [head_size_tmp // self.tp_world_size for head_size_tmp in self.head_size_ratio]
        self.head_total_slices = sum(self.head_size_ratio)

        num_ranks = 1
        # for prefill side
        if len(shape) == 4:
            num_blocks = shape[0]
            shape = shape[1:]
        # for decode side
        elif len(shape) == 5:
            num_ranks = shape[0]
            num_blocks = shape[1]
            shape = shape[2:]
        else:
            raise ValueError("Unsupported shape for ram cache")

        if len(shape) != 3:
            raise ValueError("Unsupported shape for ram cache")
        
        # KV cache tensor shapes per block: [layers, block_size, dimension]
        if model_extra_config.operator_opt_config.enable_fgsa:
            self.shapes = [
                (*shape[:-1], shape[-1] * self.head_size_ratio[0] // self.head_total_slices),  # Nope tensor: [layers, block_size, nope_dim]
                (*shape[:-1], shape[-1] * self.head_size_ratio[1] // self.head_total_slices),  # PE tensor: [layers, block_size, pe_dim]  
                (*shape[:-1], shape[-1] * self.head_size_ratio[2] // self.head_total_slices)   # Indexer tensor: [layers, block_size, indexer_dim]
            ]
        else:
            self.shapes = [
                (*shape[:-1], shape[-1] * self.head_size_ratio[0] // self.head_total_slices),  # Nope tensor: [layers, block_size, nope_dim]
                (*shape[:-1], shape[-1] * self.head_size_ratio[1] // self.head_total_slices)  # PE tensor: [layers, block_size, pe_dim]  
            ]
        
        # Calculate sizes and offsets
        self.sizes = []  # Number of elements per tensor
        self.offsets = []  # Byte offsets within block
        self.layer_sizes = []
        current_offset = 0
        
        for shape in self.shapes:
            layer_elements = shape[1] * shape[2]
            num_elements = shape[0] * layer_elements
            
            self.layer_sizes.append(layer_elements)
            self.sizes.append(num_elements)
            self.offsets.append(current_offset)
            current_offset += num_elements * self.element_size
        
        self.block_size_bytes = current_offset
        self.num_blocks = mmap_size // self.block_size_bytes // num_ranks
        self.size_total = self.num_blocks * self.block_size_bytes
        
        self.num_ranks = num_ranks

        if self.num_blocks == 0:
            raise ValueError(f"mmap_size {mmap_size} too small for block size {self.block_size_bytes}")
        
        # Map hugepage shared memory using mmap
        self._map_hugepage_memory(hugepage_path, mmap_size, rank)
        
        print(f"KV Cache Pool: {self.num_blocks} blocks, {self.block_size_bytes} bytes/block")
    
    def _map_hugepage_memory(self, hugepage_path: str, mmap_size: int, rank: int = 0) -> None:
        """Map hugepage shared memory file using mmap for shared access"""
        if not os.path.exists(hugepage_path):
            raise FileNotFoundError(f"Hugepage file not found: {hugepage_path}")
        
        # Open hugepage file and create memory mapping
        self.fd = os.open(hugepage_path, os.O_RDWR)
        self.mmap_obj = mmap.mmap(self.fd, mmap_size, access=mmap.ACCESS_WRITE)
        
        offset_bytes = rank * self.size_total
        buf_view = memoryview(self.mmap_obj)[offset_bytes:]

        # Create tensor from mmap buffer (shared between processes)
        try:
            map_len = self.mmap_obj.size()
        except Exception:
            map_len = len(self.mmap_obj)

        if self.num_ranks == 1:
            self.shared_tensor = torch.frombuffer(
                self.mmap_obj, 
                dtype=self.dtype, 
                count=self.size_total // self.element_size
            )
        else:
            self.shared_tensor = torch.frombuffer(
                buf_view, 
                dtype=self.dtype, 
                count=self.size_total // self.element_size
            )
        
    def get_block(self, block_idx: int) -> List[torch.Tensor]:
        """Get key, value, metadata tensors for specified block"""
        if block_idx >= self.num_blocks:
            raise IndexError(f"Block {block_idx} >= {self.num_blocks}")
        
        start_elem = block_idx * (self.block_size_bytes // self.element_size)
        block_memory = self.shared_tensor[start_elem:start_elem + self.block_size_bytes // self.element_size]

        tensors = []
        for i, shape in enumerate(self.shapes):
            offset_elems = self.offsets[i] // self.element_size
            tensor_memory = block_memory[offset_elems:offset_elems + self.sizes[i]]
            
            tensors.append(tensor_memory.view(shape).contiguous())
        
        return tensors
    
    ## under development -- not used currently
    # def obtain_host_cache_metadata(self, block_ids: List[int], npu_blocks, layer_num, device_id):
    #     cpu_blocks = [self.get_block(block_id) for block_id in block_ids]
    #     batch_count = len(cpu_blocks) * len(self.head_size_ratio) * layer_num
    #     host_mem = (ctypes.c_void_p * batch_count)()
    #     host_sizes = (ctypes.c_size_t * batch_count)()

    #     for i in range(len(cpu_blocks)):
    #         for l in range(layer_num):
    #             for j in range(len(self.head_size_ratio)):
    #                 offset = i * layer_num * len(self.head_size_ratio) + l * len(self.head_size_ratio) + j
    #                 host_mem[offset] = ctypes.c_void_p(cpu_blocks[i][j][l].data_ptr())
    #                 host_sizes[offset] = self.layer_sizes[j] * 2
    #                 metadata = {
    #                     "data_ptr": host_mem[offset],
    #                     "device_id": device_id,
    #                     "nbytes": host_sizes[offset] // 2,
    #                     "dtype": 'torch.bf16',
    #                     "size": torch.Size([62, 128, 512]),
    #                     "stride": 1,
    #                     "storage_offset": 0,
    #                 }
    #                 res2 = torch_npu._C._construct_npu_tensor_from_meta_data(metadata)
    
    def batch_layer_copy_to_npu(self, block_ids: List[int], npu_blocks, layer_num, device_id):
        start_time = time.time()
        cpu_blocks = [self.get_block(block_id) for block_id in block_ids]

        batch_count = len(cpu_blocks) * len(self.head_size_ratio) * layer_num
        device_mem = (ctypes.c_void_p * batch_count)()
        device_max = (ctypes.c_size_t * batch_count)()
        host_mem = (ctypes.c_void_p * batch_count)()
        host_sizes = (ctypes.c_size_t * batch_count)()
        fails = (ctypes.c_size_t * 1)()
        
        attrs = (aclrtMemcpyBatchAttr * 1)()
        attrsIndex = (ctypes.c_size_t * 1)()

        layers = len(npu_blocks[0])
        print(f"Layers count: {layers}")

        for i in range(len(cpu_blocks)):
            for l in range(layers):
                for j in range(len(self.head_size_ratio)):
                    offset = i * layer_num * len(self.head_size_ratio) + l * len(self.head_size_ratio) + j
                    device_mem[offset] = ctypes.c_void_p(npu_blocks[i][l][j].data_ptr())
                    device_max[offset] = self.layer_sizes[j] * 2
                    
                    host_mem[offset] = ctypes.c_void_p(cpu_blocks[i][j][l].data_ptr())
                    host_sizes[offset] = self.layer_sizes[j] * 2
                # dump_root = "/data/yyx/h2d_dump"
                # os.makedirs(dump_root, exist_ok=True)      # 确保目录存在
                # kv_a, k_pe = (
                #     cpu_blocks[i][0][l].clone(),
                #     cpu_blocks[i][1][l].clone(),
                # )
                # for name, t in zip(("kv_a", "k_pe"), (kv_a, k_pe)):
                #     torch.save(t.cpu(), f"{dump_root}/d_node_tensor_layer_{l}_{name}.pt")

        fails[0] = ctypes.c_size_t(-1).value
        
        attrs[0].dstLoc.id = device_id
        attrs[0].dstLoc.type = ACL_MEM_LOCATION_TYPE_DEVICE
        attrs[0].srcLoc.id = 0
        attrs[0].srcLoc.type = ACL_MEM_LOCATION_TYPE_HOST
        
        attrsIndex[0] = 0
        
        rc = aclrtMemcpyBatch(
            device_mem,
            device_max,
            host_mem,
            host_sizes,
            batch_count,
            attrs,
            attrsIndex,
            1,
            fails
        )

        if rc != 0:
            raise ValueError("Batch copy failed")

        duration = time.time() - start_time
        print(f"Batch {batch_count} copy {(self.block_size_bytes * len(block_ids)) >> 20} MB takes {duration * 1000}ms")
    
    def batch_copy_to_npu(self, block_ids: List[int], npu_blocks: List[List[torch.Tensor]]):   
        start_time = time.time()
        
        cpu_blocks = [self.get_block(block_id) for block_id in block_ids]
        
        batch_count = len(cpu_blocks) * len(self.head_size_ratio)
        device_mem = (ctypes.c_void_p * batch_count)()
        device_max = (ctypes.c_size_t * batch_count)()
        host_mem = (ctypes.c_void_p * batch_count)()
        host_sizes = (ctypes.c_size_t * batch_count)()
        fails = (ctypes.c_size_t * 1)()
        
        attrs = (aclrtMemcpyBatchAttr * 1)()
        attrsIndex = (ctypes.c_size_t * 1)()
    
        for i in range(len(cpu_blocks)):
            for j in range(len(self.head_size_ratio)):
                device_mem[i * len(self.head_size_ratio) + j] = ctypes.c_void_p(npu_blocks[i][j].data_ptr())
                device_max[i * len(self.head_size_ratio) + j] = self.sizes[j] * 2
                
                host_mem[i * len(self.head_size_ratio) + j] = ctypes.c_void_p(cpu_blocks[i][j].data_ptr())
                host_sizes[i * len(self.head_size_ratio) + j] = self.sizes[j] * 2
                
        fails[0] = ctypes.c_size_t(-1).value
        
        attrs[0].dstLoc.id = 0
        attrs[0].dstLoc.type = ACL_MEM_LOCATION_TYPE_DEVICE
        attrs[0].srcLoc.id = 0
        attrs[0].srcLoc.type = ACL_MEM_LOCATION_TYPE_HOST
        
        attrsIndex[0] = 0
        
        rc = aclrtMemcpyBatch(
            device_mem,
            device_max,
            host_mem,
            host_sizes,
            batch_count,
            attrs,
            attrsIndex,
            1,
            fails
        )

        if rc != 0:
            raise("Batch copy failed")

        duration = time.time() - start_time
        print(f"Batch copy {(self.block_size_bytes * len(block_ids)) >> 20}MB takes {duration * 1000}ms")
    
    def set_block(self, block_idx: int, tensors: List[torch.Tensor]) -> None:
        """Set key, value, metadata tensors for specified block"""
        if model_extra_config.operator_opt_config.enable_fgsa:
            if len(tensors) != 3:
                raise ValueError("Expected 3 tensors: key, value, metadata")
        else:
            if len(tensors) != 2:
                raise ValueError("Expected 2 tensors: key, value")
        
        for i, tensor in enumerate(tensors):
            if tensor.shape != self.shapes[i]:
                raise ValueError(f"Tensor {i} shape mismatch: {tensor.shape} vs {self.shapes[i]}")
            if tensor.dtype != self.dtype:
                raise ValueError(f"Tensor {i} dtype mismatch: {tensor.dtype} vs {self.dtype}")
        
        start_elem = block_idx * (self.block_size_bytes // self.element_size)
        block_memory = self.shared_tensor[start_elem:start_elem + self.block_size_bytes // self.element_size]
        
        for i, tensor in enumerate(tensors):
            offset_elems = self.offsets[i] // self.element_size
            # Copy tensor data directly to shared memory
            block_memory[offset_elems:offset_elems + self.sizes[i]] = tensor.flatten()
    
    def get_tensor(self, block_idx: int, tensor_idx: int) -> torch.Tensor:
        """Directly access a specific tensor from a block"""
        if block_idx >= self.num_blocks or tensor_idx >= 3:
            raise IndexError(f"Invalid block={block_idx}, tensor={tensor_idx}")
        
        start_elem = block_idx * (self.block_size_bytes // self.element_size) + self.offsets[tensor_idx] // self.element_size
        return self.shared_tensor[start_elem:start_elem + self.sizes[tensor_idx]].view(self.shapes[tensor_idx])
    
    def __getitem__(self, block_idx: int) -> List[torch.Tensor]:
        """pool[block_idx] returns [key, value, metadata] tensors"""
        return self.get_block(block_idx)
    
    def __setitem__(self, block_idx: int, tensors: List[torch.Tensor]) -> None:
        """pool[block_idx] = [key_tensor, value_tensor, metadata_tensor]"""
        self.set_block(block_idx, tensors)
    
    def close(self) -> None:
        """Close mmap and file descriptor"""
        if hasattr(self, 'mmap_obj'):
            self.mmap_obj.close()
        if hasattr(self, 'fd'):
            os.close(self.fd)
    
    def __del__(self):
        """Ensure resources are cleaned up"""
        self.close()
    
    def info(self) -> None:
        """Print memory pool configuration"""
        print(f"\n=== KV Cache Memory Pool ===")
        print(f"Data type: {self.dtype}")
        print(f"Blocks: {self.num_blocks}")
        print(f"Block size: {self.block_size_bytes} bytes")
        print(f"Total memory: {self.mmap_size} bytes")
        print(f"Tensor shapes per block:")
        print(f"  Nope KV: {self.shapes[0]} (layers, block_size, nope_dim=512)")
        print(f"  PE KV: {self.shapes[1]} (layers, block_size, pe_dim=64)")
        if model_extra_config.operator_opt_config.enable_fgsa:
            print(f"  Indexer: {self.shapes[2]} (layers, block_size, indexer_dim=128)")