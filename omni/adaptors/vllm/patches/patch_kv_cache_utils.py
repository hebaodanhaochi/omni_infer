from collections import defaultdict

from vllm.distributed.kv_events import (KVCacheEvent)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import (BlockHashType, KVCacheBlock)

logger = init_logger(__name__)

class FreeKVCacheBlockEfficientList:
    """
     A specialized queue implementation for managing available/free KVCacheBlock instances
    in a memory-efficient manner. The queue maintains blocks in ascending order based on
    their block_id and provides O(1) access to the smallest available block.
    """
    def __init__(self, blocks: list[KVCacheBlock]) -> None:
        self.num_free_blocks = len(blocks)
        self.free_list = [True] * self.num_free_blocks
        self.total_blocks = len(blocks) 
        self.blocks = blocks
        self.min_index = 0
        
    def popleft(self) -> KVCacheBlock:
        """Pop the min_index free block and reduce num_free_blocks by 1.
           update min_index after pop
        Returns:
            The first free block.
        """
        if self.num_free_blocks <= 0:
            raise ValueError("No free blocks available")
        block = self.blocks[self.min_index]
        if not self.free_list[self.min_index]:
            raise AssertionError('min index block is not free when pop')
        self.free_list[self.min_index] = False
        if self.num_free_blocks > 1:
            for i in range(self.min_index+1, self.total_blocks):
                if self.free_list[i]:
                    self.min_index = i
                    break
        else: 
            self.min_index = self.total_blocks
        self.num_free_blocks -= 1
        return block
        
    def remove(self, block: KVCacheBlock) -> None:
        """Remove a block in the free list and reduce num_free_blocks by 1.
        
        Args:
            block: The block to remove.
        """
        block_id = block.block_id
        if not self.free_list[block_id]:
            raise AssertionError(f'block_id {block_id} not in free list when remove')
        self.free_list[block_id] = False
        if block_id == self.min_index:
            if self.num_free_blocks > 1:
                for i in range(self.min_index+1, self.total_blocks):
                    if self.free_list[i]:
                        self.min_index = i
                        break
            else:
                self.min_index = self.total_blocks
        self.num_free_blocks -= 1
        
    def append(self, block: KVCacheBlock) -> None:
        """Put a block back into the free list and increase
        num_free_blocks by 1.
        update min_index if block_id < self.min_index
        Args:
            block: The block to append.
        """
        block_id = block.block_id
        if self.free_list[block_id]:
            raise AssertionError(f'block_id {block_id} in free list when append')
        self.free_list[block_id] = True
        if block_id < self.min_index:
            self.min_index = block_id
        self.num_free_blocks += 1
    
    def get_all_free_blocks(self) -> list[KVCacheBlock]:
        """Get all free blocks in the free list. Mainly used for testing.
        
        Returns:
            A list of free blocks.
        """
        return [b for b in self.blocks if self.free_list[b.block_id]]
    
def __pool_block__init__(
    self,
    num_gpu_blocks: int,
    enable_caching: bool,
    enable_kv_cache_events: bool = False,
):
    self.num_gpu_blocks = num_gpu_blocks
    self.enable_caching = enable_caching
    # All kv-cache blocks.
    self.blocks: list[KVCacheBlock] = [
        KVCacheBlock(idx) for idx in range(num_gpu_blocks)
    ]
    # Free block queue that constructs and manipulates a doubly linked
    # list of free blocks (including eviction candidates when caching is
    # enabled).
    self.free_block_queue = FreeKVCacheBlockEfficientList(self.blocks)
    logger.info('init block pool with FreeKVCacheBlockEfficientList')
    
    self.cached_block_hash_to_block: dict[BlockHashType, dict[
        int, KVCacheBlock]] = defaultdict(dict)
    
    # To represent a placeholder block with block_id = 0.
    # The ref_cnt of null_block is not maintained, needs special care to
    # avoid freeing it.	
    self.null_block = self.free_block_queue.popleft()
    
    self.enable_kv_cache_events = enable_kv_cache_events
    self.kv_event_queue: list[KVCacheEvent] = []

from vllm.v1.core.block_pool import BlockPool
logger.info('replace FreeKVCacheBlockQueue with FreeKVCacheBlockEfficientList')
BlockPool.__init__ = __pool_block__init__
