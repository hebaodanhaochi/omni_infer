import torch
from typing import Any

from vllm.v1.outputs import SamplerOutput
from vllm.v1.sample.rejection_sampler import RejectionSampler as RejectionSamplerV1
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

class SimpleValidator(RejectionSamplerV1):
 
    def __init__(self, main_sampler, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.previous_frequency_penalties = []
        self.previous_repetition_penalties = [] 
        self.previous_presence_penalties = []
        self.main_sampler = main_sampler
        self.minus_one = None

    def forward(self,
                metadata: SpecDecodeMetadata,
                draft_probs: Any,
                logits: torch.Tensor,
                input_ids: torch.Tensor,
                sampling_metadata,
    ) -> SamplerOutput:
        num_logprobs = sampling_metadata.max_num_logprobs
        if num_logprobs is not None:
            raise ("Logprobs gathered is not supported in current version")
        if self.minus_one is None:
            # prepare const on npu
            self.minus_one = -torch.ones(1, 1, device=input_ids.device, dtype=input_ids.dtype)

        batch_size = len(metadata.num_draft_tokens)
        output_token_ids = torch.ones(
            (batch_size, metadata.max_spec_len + 1),
            dtype=input_ids.dtype,
            device=input_ids.device,
        ) * self.minus_one[0]

        key_tokens = input_ids[metadata.logits_indices]

        output = self.main_sampler.apply_sampling_params(
            logits, sampling_metadata, metadata, key_tokens
        )
        if isinstance(output, tuple):
            probs, idx = output
            all_sampled_tokens = self.main_sampler.do_sample(probs, idx, sampling_metadata, metadata)
        else:
            # ALL GREEDY
            all_sampled_tokens = output.argmax(dim=-1)

        indices = metadata.bonus_logits_indices - metadata.cu_num_draft_tokens
        indices[1:] += metadata.cu_num_draft_tokens[:-1]
        last_accepted_index = indices.clone()
        valid_flag = torch.ones(batch_size, dtype=bool, device=input_ids.device)
        accepted_num = torch.zeros_like(last_accepted_index)
        for i in range(metadata.max_spec_len + 1):
            sampled_token_ids = all_sampled_tokens[indices % key_tokens.numel()]
            if i == 0:
                forward_tokens = sampled_token_ids
            else:
                valid_flag = output_token_ids[:, i - 1] == key_tokens[indices % key_tokens.numel()]
                valid_flag &= indices <= metadata.bonus_logits_indices
                sampled_token_ids = torch.where(valid_flag, sampled_token_ids, self.minus_one[0])
                forward_tokens = torch.where(valid_flag, sampled_token_ids, forward_tokens)
                accepted_num += valid_flag

            output_token_ids[:, i] = sampled_token_ids
            indices += 1
        last_accepted_index += accepted_num

        self.main_sampler.revert_rejected_tokens(accepted_num, key_tokens, metadata)

        sampler_output = SamplerOutput(
            sampled_token_ids = output_token_ids,
            logprobs_tensors = None
        )

        return sampler_output, forward_tokens, last_accepted_index, accepted_num
