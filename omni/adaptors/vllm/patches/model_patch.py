# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
import os
from omni.adaptors.vllm.patches.pangu_patch import patch_pangu

def patch_vllm_distributed():
    from vllm import distributed
    from omni.adaptors.vllm.distributed.parallel_state import (
        initialize_model_parallel,
        GroupCoordinator
    )

    distributed.parallel_state.GroupCoordinator = GroupCoordinator
    distributed.initialize_model_parallel = initialize_model_parallel
    distributed.parallel_state.initialize_model_parallel = initialize_model_parallel
    print("++++++++++++++++++++++++patch_vllm_distributed++++++++++++++++++++++++++")
 
def patch_rope():
    from vllm.model_executor.layers import rotary_embedding
 
    from omni.models.common.layers.rotary_embedding import get_rope
    rotary_embedding.get_rope = get_rope
    print("+++++++++++++++++++++++patch_rope+++++++++++++++++++++++++++")
 
def patch_embedding():
    from vllm.model_executor.layers import vocab_parallel_embedding
    from omni.models.common.layers.vocab_parallel_embedding import VocabParallelEmbedding, ParallelLMHead
    vocab_parallel_embedding.VocabParallelEmbedding = VocabParallelEmbedding
    vocab_parallel_embedding.ParallelLMHead = ParallelLMHead
    vocab_parallel_embedding.VocabParallelEmbedding.forward = VocabParallelEmbedding.forward_vocab

def patch_sampler():
    from omni.models.common.layers.sampler import AscendSampler
    from vllm.model_executor.layers import sampler
    sampler.Sampler = AscendSampler
    from vllm.model_executor.layers import rejection_sampler
    from omni.models.common.layers.sampler import RejectionSampler, _multinomial
    rejection_sampler.RejectionSampler = RejectionSampler
    rejection_sampler._multinomial = _multinomial
    print("++++++++++++++++++++++patch_sampler++++++++++++++++++++++++++++")

def patch_compilation():
    from omni.adaptors.vllm.compilation.decorators import _support_torch_compile
    from vllm.compilation import decorators
    decorators._support_torch_compile = _support_torch_compile
    print("+++++++++++++++++++++++patch_compilation+++++++++++++++++++++++++++")

def patch_linear():
    from vllm.model_executor.layers import linear
    from omni.models.common.layers.linear import AscendUnquantizedLinearMethod
    linear.UnquantizedLinearMethod = AscendUnquantizedLinearMethod

def patch_engine_core_proc():
    if os.getenv("OMNI_PD_HYBRID", "0") == "0":
        return

    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.engine.core import DPEngineCoreProc

    def custom_run_busy_loop(self):
        """Core busy loop of the EngineCore for data parallel case."""
        from vllm.logger import logger

        while True:
            self._process_input_queue()

            phase = self._get_global_phase_hint()

            local_unfinished_reqs = self.scheduler.has_unfinished_requests()

            if phase == "prefill":
                has_prefill_local = self.scheduler.has_prefill_requests()
                if has_prefill_local:
                    self._process_engine_step()
                else:
                    self.execute_dummy_batch("prefill")
            else:
                if local_unfinished_reqs:
                    self._process_engine_step()
                else:
                    if self.scheduler.has_finished_requests():
                        self._process_engine_step()
                    else:
                        self.execute_dummy_batch("decode")

            local_unfinished_reqs = self.scheduler.has_unfinished_requests() or self.scheduler.has_finished_requests()

            if not self.enable_sleep_mode:
                # disable all-reduce operation, a workaround for manual api-server scale-out
                continue

            # 3) All-reduce operation to determine global unfinished reqs.
            self.engines_running = self._has_global_unfinished_reqs(
                local_unfinished_reqs)

            if not self.engines_running:
                if self.dp_rank == 0:
                    # Notify client that we are pausing the loop.
                    logger.debug("Wave %d finished, pausing engine loop.",
                                 self.current_wave)
                    self.output_queue.put_nowait(
                        EngineCoreOutputs(wave_complete=self.current_wave))
                self.current_wave += 1
    DPEngineCoreProc.run_busy_loop = custom_run_busy_loop

_patch_done = False

def patch_all():
    global _patch_done
    if _patch_done:
        return
    patch_vllm_distributed()
    patch_rope()
    patch_embedding()
    patch_sampler()
    patch_compilation()
    patch_pangu()
    patch_linear()
    patch_engine_core_proc()
    _patch_done = True

patch_all() 
