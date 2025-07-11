class AscendDeepseekAttention_MLA(nn.Module):
    def forward_normal(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            kv_cache: torch.Tensor,
            attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        if self.q_lora_rank is not None:
            if self.merge_qkv:
                qkv = self.qkv_a_proj(hidden_states)[0]
                qkv = tensor_model_parallel_all_gather(qkv, dim=0)
                q, latent_cache = torch.split(qkv, [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1)
            else:
                q = self.q_a_proj(hidden_states)[0]
                latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
                q = tensor_model_parallel_all_gather(q, dim=0)
                latent_cache = tensor_model_parallel_all_gather(latent_cache, dim=0)
            q = self.q_a_layernorm(q)
            q = self.q_b_proj(q)[0].view(-1, self.num_local_heads, self.qk_head_dim)
        else:
            q = self.q_proj(hidden_states)[0].view(-1, self.num_local_heads, self.qk_head_dim)
            latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
            q = tensor_model_parallel_all_gather(q, dim=0)
            latent_cache = tensor_model_parallel_all_gather(latent_cache, dim=0)

        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q = None
        q_pe = q_pe.unsqueeze(2)
        cos, sin = self.rotary_emb.get_cos_sin(positions)
        q_pe = torch_npu.npu_interleave_rope(q_pe, cos, sin)
        q_pe = q_pe.squeeze(2)

        if isinstance(kv_cache, Dict):
            kv_cache = kv_cache.get("kv_cache")
        if kv_cache is not None and isinstance(kv_cache, Tuple) and kv_cache[0].numel() > 0:
            _, _, k_pe, kv_a = torch_npu.npu_kv_rmsnorm_rope_cache(
                latent_cache.view(-1, 1, 1, self.kv_lora_rank + self.qk_rope_head_dim),
                self.kv_a_layernorm.weight,
                cos.view(-1, 1, 1, self.qk_rope_head_dim),
                sin.view(-1, 1, 1, self.qk_rope_head_dim),
                attn_metadata.slot_mapping,
                kv_cache[1],
                kv_cache[0],
                epsilon=self.kv_a_layernorm.variance_epsilon,
                cache_mode="PA_NZ",
                is_output_kv=True)
        else:
            latent_cache = latent_cache.view(-1, latent_cache.size(-1))
            kv_a, _ = torch.split(latent_cache, [self.kv_lora_rank, self.qk_rope_head_dim], dim = -1)
            latent_cache = latent_cache.unsqueeze(1)
            kv_a = self.kv_a_layernorm(kv_a)
            k_pe = latent_cache[:, :, self.kv_lora_rank:]
            k_pe = k_pe.unsqueeze(2)
            k_pe = torch_npu.npu_interleave_rope(k_pe, cos, sin)
            k_pe = k_pe.squeeze(2)

        prefill_metadata = attn_metadata.prefill if attn_metadata is not None else None
        attn_output = torch.empty(q_nope.shape[0],
                                  self.num_local_heads,
                                  self.v_head_dim,
                                  device=q_nope.device,
                                  dtype=q_nope.dtype)

        if prefill_metadata is not None:
            computed_tokens =0
            for iter, (actual_seq_qlen, actual_seq_kvlen) in enumerate(zip(
                    prefill_metadata.seq_qlen_group,
                    prefill_metadata.seq_kvlen_group)
            ):
                prefill_q = torch.concat(
                    (q_nope[computed_tokens:computed_tokens + actual_seq_qlen[-1]],
                    q_pe[computed_tokens:computed_tokens + actual_seq_qlen[-1]]), dim=-1)
                if prefill_metadata.kv_index_list and kv_cache is not None and isinstance(kv_cache, Tuple) and \
                        kv_cache[0].numel() > 0:
                    block_num, block_size, head_size, _ = kv_cache[0].shape
                    kv_cache_a = (kv_cache[0]
                                .view(block_num, 1, self.kv_lora_rank // KVCACHE_NZ_DIM, block_size, KVCACHE_NZ_DIM))
                    kv_cache_pe = (kv_cache[1]
                                .view(block_num, 1, self.qk_rope_head_dim // KVCACHE_NZ_DIM, block_size, KVCACHE_NZ_DIM))
                    kv_cache_a = kv_cache_a.transpose(1, 3)
                    kv_cache_pe = kv_cache_pe.transpose(1,3)   
                    kv_a = kv_cache_a.reshape(-1, kv_cache[0].shape[-1]) \
                        .index_select(0, prefill_metadata.kv_index_list[iter]).contiguous()
                    k_pe = kv_cache_pe.reshape(-1, kv_cache[1].shape[-1]) \
                        .index_select(0, prefill_metadata.kv_index_list[iter]).contiguous()
                prefill_kv_a = kv_a[:actual_seq_kvlen[-1]]
                prefill_k_pe = k_pe[:actual_seq_kvlen[-1]]
                is_prefill = (attn_metadata is None or attn_metadata.prefill is not None)
                if not is_prefill:
                    self.kv_b_proj.weight = torch.nn.Parameter(torch.cat((self.W_UK.permute(2,0,1), self.W_UV.transpose(0,1)), dim=-1) \
                                                                    .view(self.kv_lora_rank,-1).T, requires_grad=False)
                    kv = self.kv_b_proj.forward(prefill_kv_a)[0]
                    self.kv_b_proj.weight = None
                else:
                    kv = self.kv_b_proj.forward(prefill_kv_a)[0]
                kv = kv.view(-1, self.num_local_heads, self.qk_nope_head_dim + self.v_head_dim)
                k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
                kv = None
                prefill_k = torch.cat(
                    [k_nope, prefill_k_pe.view(-1, 1, self.qk_rope_head_dim).repeat(1, self.num_local_heads, 1)], dim=-1)
                k_nope, prefill_k_pe = None, None

                if prefill_metadata.max_query_len > 1:
                    attn_mask = ~torch.tril(torch.ones((2048, 2048), dtype=torch.bool, device="npu"))
                    #attn_mask = (self.attn_prefill.impl.SHARE_MASK_TRIL_SPARSE)
                else:
                    attn_mask = None
                v = torch.nn.functional.pad(v, [0, self.qk_rope_head_dim], value=0)
                attn_output[computed_tokens:computed_tokens + actual_seq_qlen[-1]] = \
                    torch_npu.npu_fusion_attention(
                        prefill_q,
                        prefill_k,
                        v,
                        head_num = self.num_local_heads,
                        input_layout="TND",
                        scale=self.scaling,
                        sparse_mode=3,
                        atten_mask=attn_mask,
                        actual_seq_qlen=actual_seq_qlen,
                        actual_seq_kvlen=actual_seq_kvlen)[0][..., :self.v_head_dim]
                computed_tokens += actual_seq_qlen[-1]
                prefill_q, prefill_k, v = None, None, None

            q_nope, q_pe = None, None
        else:
            attn_output.fill_(0)
    
        if model_extra_config.operator_opt_config.prefill_enable_mla_alltoall and prefill_metadata is not None:
            attn_output = attn_output.reshape(-1)
            all_to_all_attn_output = torch.empty(
                [sum(prefill_metadata.seq_lens) * self.num_local_heads * self.qk_nope_head_dim], dtype=attn_output.dtype,
                device="npu")
            dist.all_to_all_single(all_to_all_attn_output,
                                   attn_output)
            attn_output = all_to_all_attn_output.view(get_tensor_model_parallel_world_size(),
                                                      sum(prefill_metadata.seq_lens) // get_tensor_model_parallel_world_size(),
                                                      self.num_local_heads * self.qk_nope_head_dim).transpose(0,
                                                                                                              1).contiguous()
            output, _ = self.o_proj.forward(
                attn_output.reshape(sum(prefill_metadata.seq_lens) // get_tensor_model_parallel_world_size(),-1))
        else:
            attn_output = attn_output.view(-1, self.num_local_heads * self.v_head_dim)
            output = self.o_proj.forward(attn_output)[0]

        attn_output = None
        return output