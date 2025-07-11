from omni.models.common.config.model_config import model_extra_config
class AscendDeepseekAttention_MLA(nn.Module):

    def __init__(
            self,
            config: PretrainedConfig,
            hidden_size: int,
            num_heads: int,
            qk_nope_head_dim: int,
            qk_rope_head_dim: int,
            v_head_dim: int,
            q_lora_rank: int,
            kv_lora_rank: int,
            rope_theta: float = 10000,
            rope_scaling: Optional[Dict[str, Any]] = None,
            max_position_embeddings: int = 8192,
            cache_config: Optional[CacheConfig] = None, # type: ignore
            quant_config: Optional[QuantizationConfig] = None,
            prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.num_heads = num_heads
        self.tp_size = get_tensor_model_parallel_world_size()
        self.num_local_heads = num_heads // self.tp_size
        self.scaling = self.qk_head_dim ** -0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.kv_scale = None
        # FA is fully quantized, KVCache is not quantized, and the function is not enabled.
        self.use_faquant = False

        self.merge_qkv = True if model_extra_config.operator_opt_config.merge_qkv else False
        if self.q_lora_rank is not None:
            if self.merge_qkv:
                self.qkv_a_proj = MergedReplicatedLinear(self.hidden_size,
                                                         [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                                                         bias=False,
                                                         quant_config=quant_config,
                                                         prefix=f"{prefix}.qkv_a_proj")
            else:
                self.q_a_proj = ReplicatedLinear(self.hidden_size,
                                                 self.q_lora_rank,
                                                 bias=False,
                                                 quant_config=quant_config,
                                                 prefix=f"{prefix}.q_a_proj")
                self.kv_a_proj_with_mqa = ReplicatedLinear(
                    self.hidden_size,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.kv_a_proj_with_mqa")
            self.q_a_layernorm = RMSNorm(self.q_lora_rank,
                                         eps=config.rms_norm_eps)
            
            self.norm_res = {}
            for batch_size in model_extra_config.operator_opt_config.decode_gear_list:
                self.norm_res[batch-size] = torch.zeros([batch_size * self.tp_size, self.q_lora_rank], dtype=torch.bfloat16, device='npu')

            self.q_b_proj = ColumnParallelLinear(self.q_lora_rank,
                                                 self.num_heads *
                                                 self.qk_head_dim,
                                                 bias=False,
                                                 quant_config=quant_config,
                                                 prefix=f"{prefix}.q_b_proj")
        else:
            self.q_proj = ColumnParallelLinear(self.hidden_size,
                                               self.num_heads *
                                               self.qk_head_dim,
                                               bias=False,
                                               quant_config=quant_config,
                                               prefix=f"{prefix}.q_proj")
            self.kv_a_proj_with_mqa = ReplicatedLinear(
                self.hidden_size,
                self.kv_lora_rank + self.qk_rope_head_dim,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.kv_a_proj_with_mqa")

        self.kv_a_layernorm = RMSNorm(self.kv_lora_rank,
                                      eps=config.rms_norm_eps)
        self.kv_b_proj = ColumnParallelLinear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.kv_b_proj")
        if model_extra_config.operator_opt_config.prefill_enable_mla_alltoall_local:
            self.o_proj = RowParallelLinearCross(self.num_heads * self.v_head_dim,
                                                 self.hidden_size, bias=False, quant_config=quant_config,
                                                 prefix=f"{prefix}.o_proj")
        elif model_extra_config.operator_opt_config.prefill_enable_mla_alltoall:
            self.o_proj = ReplicatedLinear(self.num_heads * self.v_head_dim,
                                            hidden_size,
                                            bias=False,
                                            quant_config=quant_config,
                                            prefix=f"{prefix}.o_proj")
        else:
            self.o_proj = RowParallelLinearWithReduceScatter(self.num_heads * self.v_head_dim,
                                            self.hidden_size,
                                            bias=False,
                                            quant_config=quant_config,
                                            prefix=f"{prefix}.o_proj")

        rope_scaling["rope_type"] = 'deepseek_yarn'
        self.rotary_emb = get_rope(qk_rope_head_dim,
                                   rotary_dim=qk_rope_head_dim,
                                   max_position=max_position_embeddings,
                                   base=rope_theta,
                                   rope_scaling=rope_scaling,
                                   is_neox_style=False)

        if rope_scaling:
            mscale_all_dim = rope_scaling.get("mscale_all_dim", False)
            scaling_factor = rope_scaling["factor"]
            mscale = yarn_get_mscale(scaling_factor, float(mscale_all_dim))
            self.scaling = self.scaling * mscale * mscale

        self.attn_prefill = Attention(
            num_heads=self.num_local_heads,
            head_size=self.qk_head_dim,
            scale=self.scaling,
            num_kv_heads=self.num_local_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn")
        kv_b_proj_weight = self.kv_b_proj.weight.T
        kv_b_proj_weight = kv_b_proj_weight.view(
            self.kv_lora_rank,
            self.num_local_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        )
        self.W_UK = self.W_UK.permute(1,2,0)
        self.W_UV = self.W_UV.transpose(0,1)
        self.is_init = False
        self.is_quant = False if quant_config is None else True
        self.eps = config.rms_norm_eps

    def forward(self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            kv_cache: torch.Tensor,
            attn_metadata: AttentionMetadata,
            rotary_emb_cos: Optional[torch.Tensor] = None,
            rotary_emb_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not self.is_init and not model_extra_config.operator_opt_config.pd_seperate_prefill:
            self.W_UK = torch.nn.Parameter(self.W_UK.contiguous, requires_grad=False)
            self.W_UV = torch.nn.Parameter(self.W_UV.contiguous, requires_grad=False)
            self.empty_out = torch.empty(1, dtype=torch.bfloat16)
            self.is_init = True

        is_prefill = (attn_metadata is None or attn_metadata.prefill is not None)
        if is_prefill:
            if model_extra_config.operator_opt_config.pd_seperate_prefill:
                return self.forward_prefill_pd_seperate(positions, hidden_states, kv_cache, attn_metadata, rotary_emb_cos, rotary_emb_sin)
            else:
                return self.forward_normal(positions, hidden_states, kv_cache, attn_metadata)
        elif model_extra_config.operator_opt_config.enable_kv_rmsnorm_rope_cache:
            return self.forward_absorb_kv_rmsnorm_rope_cache(positions, hidden_states, kv_cache, attn_metadata)
        else:
            return self.forward_absorb(positions, hidden_states, kv_cache, attn_metadata)
        
    def forward_prefill_pd_seperate(self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            kv_cache: torch.Tensor,
            attn_metadata: AttentionMetadata,
            rotary_emb_cos: Optional[torch.Tensor] = None,
            rotary_emb_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if model_extra_config.operator_opt_config.prefill_mla_multi_stream:
            kv_stream = torch.npu.Stream()
            kv_stream2 = torch.npu.Stream()
            curr_stream = torch.npu.current_stream()

        if self.q_lora_rank is not None:
            if self.merge_qkv:
                qkv = self.qkv_a_proj(hidden_states)[0]
                qkv = all_gather_world(qkv, idx=0, dim=0)
                q, latent_cache = torch.split(qkv, [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim], dim=-1)
                q = self.q_a_layernorm(q)
            else:
                h_quant, h_scale = torch_npu.npu_dynamic_quant(hidden_states)
                hidden_states = {'x_int8': h_quant, 'pertoken_scale': h_scale}
                latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]

                if model_extra_config.operator_opt_config.prefill_mla_multi_stream:
                    kv_stream2.wait_stream(curr_stream)
                    with torch.npu.stream(kv_stream2):
                        latent_cache = all_gather_world(latent_cache, idx=0, dim=0)
                else:
                    latent_cache = all_gather_world(latent_cache, idx=0, dim=0)

                q = self.q_a_proj(hidden_states)[0]
                q = self.q_a_layernorm(q)
                q_quant, q_scale = torch_npu.npu_dynamic_quant(q)
                q_scale = all_gather_world(q_scale, idx=1, dim=0)
                q_quant = all_gather_world(q_quant, idx=1, dim=0)
                q = {'x_int8': q_quant, 'pertoken_scale': q_scale}

            q = self.q_b_proj(q)[0].view(-1, self.num_local_heads, self.qk_head_dim)
        else:
            q = self.q_b_proj(hidden_states)[0].view(-1, self.num_local_heads, self.qk_head_dim)
            latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
            q = all_gather_world(q, idx=0, dim=0)
            latent_cache = all_gather_world(latent_cache, idx=0, dim=0)

        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_pe = q_pe.unsqueeze(2)
        if rotary_emb_cos is None or rotary_emb_sin is None:
            cos, sin = self.rotary_emb.get_cos_sin(positions)
        else:
            cos, sin = rotary_emb_cos, rotary_emb_sin
        q_pe = torch_npu.npu_interleave_rope(q_pe, cos, sin)
        q_pe = q_pe.unsqueeze(2)
        q = torch.cat([q_nope, q_pe], dim=-1)

        if attn_metadata is not None:
            if model_extra_config.operator_opt_config.prefill_mla_multi_stream:
                kv_stream.wait_stream(kv_stream2)
                with torch.npu.stream(kv_stream):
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
                        latent_cache = latent_cache.view(-1, latent_cache(-1))
                        kv_a, k_pe = torch.split(latent_cache, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
                        kv_a = self.kv_a_layernorm(kv_a)
                        k_pe = k_pe.unsqueeze(1)
                        k_pe = k_pe.unsqueeze(2)
                        k_pe = torch_npu.npu_interleave_rope(k_pe, cos, sin)
                        k_pe = k_pe.squeeze(1)
            else:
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
                    latent_cache = latent_cache.view(-1, latent_cache(-1))
                    kv_a, k_pe = torch.split(latent_cache, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
                    kv_a = self.kv_a_layernorm(kv_a)
                    k_pe = k_pe.unsqueeze(1)
                    k_pe = k_pe.unsqueeze(2)
                    k_pe = torch_npu.npu_interleave_rope(k_pe, cos, sin)
                    k_pe = k_pe.squeeze(1)

            prefill_metadata = attn_metadata.prefill
            if len(prefill_metadata.seq_qlen_group) == 1:
                actual_seq_qlen = prefill_metadata.seq_qlen_group[0] if prefill_metadata is not None else [q.shape[0]]
                actual_seq_kvlen = prefill_metadata.seq_kvlen_group[0] if prefill_metadata is not None else [q.shape[0]]

                if model_extra_config.operator_opt_config.prefill_mla_multi_stream:
                    with torch.npu.stream(kv_stream):
                        kv = self.kv_b_proj.forward(kv_a)[0]
                        kv = kv.view(-1, self.num_local_heads, self.qk_nope_head_dim + self.v_head_dim)
                        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
                        k = torch.cat([k_nope, k_pe.view(-1, 1, self.qk_rope_head_dim).repeat(1, self.num_local_heads, 1)], dim=-1)
                else:
                    kv = self.kv_b_proj.forward(kv_a)[0]
                    kv = kv.view(-1, self.num_local_heads, self.qk_nope_head_dim + self.v_head_dim)
                    k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
                    k = torch.cat([k_nope, k_pe.view(-1, 1, self.qk_rope_head_dim).repeat(1, self.num_local_heads, 1)], dim=-1)

                if model_extra_config.operator_opt_config.prefill_mla_multi_stream:
                    torch.npu.current_stream().wait_stream(kv_stream)
                    kv_stream.wait_stream(torch.npu.current_stream())
                    torch.npuy.current_stream().wait_stream(kv_stream2)
                    kv_stream2.wait_stream(torch.npu.current_stream())

                if prefill_metadata.max_query_len > 1:
                    attn_mask = ~torch.tril(
                    torch.ones((2048, 2048), dtype=torch.bool, device='npu')
                )
                else:
                    attn_mask = None

                if q.shape[0] != actual_seq_qlen[-1]:
                    actual_seq_qlen.append(q.shape[0])
                if k.shape[0] != actual_seq_kvlen[-1]:
                    actual_seq_kvlen.append(k.shape[0])

                attn_output = torch_npu.npu_fused_infer_attention_score(
                    q, k, v,
                    num_heads=self.num_local_heads,
                    input_layout='TND',
                    scale=self.scaling,
                    sparse_mode=3,
                    atten_mask=attn_mask,
                    actual_seq_lenghts=actual_seq_qlen,
                    actual_seq_lengths_kv=actual_seq_kvlen)[0].view(-1, self.num_local_heads, self.v_head_dim)
                    
                q, k, v = None, None, None
                kv, k_nope = None, None
            else:
                attn_output = torch.empty(q.shape[0],
                                            self.num_local_heads,
                                            self.v_head_dim,
                                            device=q_nope.device,
                                            dtype=q_nope.dtype)
                computed_tokens = 0
                for iter, (actual_seq_qlen, actual_seq_kvlen) in enumerate(zip(
                    prefill_metadata.seq_qlen_group,
                    prefill_metadata.seq_kvlen_group)
                ):
                    prefill_q = q[computed_tokens:computed_tokens + actual_seq_qlen[-1]]
                    if prefill_metadata.kv_index_list and kv_cache is not None and isinstance(kv_cache, Tuple) and \
                        kv_cache[0].numel() > 0:

                        block_num, block_size, head_size, _ = kv_cache[0].shape
                        kv_cache_a = (kv_cache[0].view(block_num, 1, self.kv_lora_rank // KVCACHE_NZ_DIM, block_size, KVCACHE_NZ_DIM))
                        kv_cache_pe = (kv_cache[1].view(block_num, 1, self.qk_rope_head_dim // KVCACHE_NZ_DIM, block_size, KVCACHE_NZ_DIM))
                        kv_a = kv_cache_a.reshape(-1, kv_cache[0].shape[0].shape[-1]) \
                            .index_select(0, prefill_metadata.kv_index_list[iter]).contigupus()
                        k_pe = kv_cache_pe.reshape(-1, kv_cache[0].shape[0].shape[-1]) \
                            .index_select(0, prefill_metadata.kv_index_list[iter]).contigupus()
                    prefill_kv_a = kv_a[:actual_seq_kvlen[-1]]
                    prefill_k_pe = k_pe[:actual_seq_kvlen[-1]]

                    kv = self.kv_b_proj.forward(prefill_kv_a)[0]
                    kv = kv.view(-1, self.num_local_heads, self.qk_nope_head_dim + self.v_head_dim)
                    k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
                    prefill_k = torch.cat(
                        [k_nope, prefill_k_pe.view(-1, 1, self.qk_nope_head_dim). repeat(1, self.num_local_heads, 1)],
                        dim=-1)
                    
                    if prefill_metadata.max_query_len > 1:
                        attn_mask = ~torch.tril(torch.ones((2048, 2048), dtype=torch.bool, device='npu'))
                        # attn_mask = (self.attn_prefill.impl.SHARE_MASK_TRIL_SPARSE)
                    else:
                        attn_mask = None

                    prefill_v = v
                    attn_output[computed_tokens:computed_tokens + actual_seq_qlen[-1]] = \
                        torch_npu.npu_fused_infer_attention_score(
                            prefill_q,
                            prefill_k,
                            prefill_v,
                            num_heads=self.num_local_heads,
                            input_layout='TND',
                            scale=self.scaling,
                            sparse_mode=3,
                            atten_mask=attn_mask,
                            actual_seq_lenghts=actual_seq_qlen,
                            actual_seq_lengths_kv=actual_seq_kvlen)[0].view(-1, self.num_local_heads, self.v_head_dim)

                    computed_tokens += actual_seq_qlen[-1]
                    prefill_q, prefill_k, prefill_v = None, None, None
                    kv, k_nope = None, None
                    q_nope, q_pe = None, None

            if model_extra_config.operator_opt_config.prefill_enable_mla_alltoall_local:
                attn_output = attn_output.reshape(attn_output.shape[0], -1)
                attn_output = attn_output.reshape(self.tp_size // get_npu_device_count(), get_npu_device_count(),
                                                attn_output.shape[0] // self.tp_size, -1)\
                                                .transpose(0, 1).reshape(attn_output.shape[0], -1)
                attn_output = all_to_all_local(attn_output, idx=0)
                output, _ = self.o_proj.forward(attn_output)
                output = reduce_scatter_cross(output, idx=0)
            elif model_extra_config.operator_opt_config.prefill_enable_mla_alltoall:
                attn_output = attn_output.reshape(-1)
                all_to_all_attn_output = torch.empty([sum(prefill_metadata.seq_lens) * self.num_local_heads * self.qk_nope_head_dim],
                                                    dtype=attn_output.dtype, device='npu')
                dist.all_to_all_single(all_to_all_attn_output, attn_output)
                attn_output = all_to_all_attn_output.view(self.tp_size, sum(prefill_metadata.seq_lens) // self.tp_size,
                                                        self.num_local_heads * self.qk_nope_head_dim)\
                                                        .transpose(0,1).contiguous()
                output, _ = self.o_proj.forward(attn_output.reshape(sum(prefill_metadata.seq_lens) // self.tp_size, -1))
            else:
                attn_output = attn_output.view(-1, self.num_local_heads * self.v_head_dim)
                output = self.o_proj.forward(attn_output)[0]
        else:
            attn_output = torch.zeros(q.shape[0], self.num_local_heads, self.v_head_dim, device=q_nope.device, dtype=q_nope.dtype)
            attn_output = attn_output.view(-1, self.num_local_heads * self.v_head_dim)
            output = self.o_proj.forward(attn_output)[0]

        attn_output = None
        return output 
    

class DeepseekV3Model(nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(self,
                 config: PretrainedConfig,
                 cache_config: Optional[CacheConfig] = None,
                 quant_config: Optional[QuantizationConfig] = None,
                 prefix: str = "",
                 ):
        super().__init__()

        rope_theta = getattr(config, "rope_theta", 10000)
        rope_scaling = getattr(config, "rope_scaling", None)
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)

        qk_rope_head_dim = config.qk_rope_head_dim
        rope_scaling['rope_type'] = 'deepseek_yarn'
        self.rotary_emb = get_rope(qk_rope_head_dim,
                                   rotary_dim=qk_rope_head_dim,
                                   max_position=max_position_embeddings,
                                   base=rope_theta,
                                   rope_scaling=rope_scaling,
                                   is_neox_style=False)

        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        if get_pp_group().is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                # parallel_lmhead=(model_extra_config.parall_config.dp_size > 1),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: DeepseekDecoderLayer(
                config,
                prefix,
                cache_config=cache_config,
                quant_config=quant_config,
            ),
            prefix=f"{prefix}.layers")

        if get_pp_group().is_last_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
        self.make_empty_intermediate_tensors = (
            make_empty_intermediate_tensors_factory(
                ["hidden_states", "residual"], config.hidden_size))

        self.enable_dp_attention = get_data_parallel_world_size() > 1
        if self.enable_dp_attention:
            self.dp_rank = get_data_parallel_rank()
            self.dp_size = get_data_parallel_world_size()
            self.dp_group = get_dp_group().device_group

        self.is_init = False
        self.first_k_dense_replace = config.first_k_dense_replace
        self.num_hidden_layers = config.num_hidden_layers

    CACHED_LOCAL_NUM_TOKENS = None
    CACHED_GLOBAL_NUM_TOKENS = None
 

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids, reduce=1)

    def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            kv_caches: List[torch.Tensor],
            attn_metadata: AttentionMetadata,
            intermediate_tensors: Optional[IntermediateTensors],
    ) -> Union[torch.Tensor, IntermediateTensors]:
        # adapt dp allgather batchinfo

        if get_pp_group().is_first_rank:
            hidden_states = self.get_input_embeddings(input_ids)
            residual = None
        else:
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        if model_extra_config.operator_opt_config.jump_decode and hidden_states.shape[0] == 1:
            if not get_pp_group.is_last_trank:
                return IntermediateTensors({
                    "hidden_states": hidden_states,
                    "residual": residual
                })
            hidden_states = tensor_model_parallel_all_gather(hidden_states, dim=0)
            return hidden_states
        
        if model_extra_config.operatpr_opt_config.enable_prefetch and not self.is_init:
            prefetch_start_layer = self.start_layer if self.start_layer > self.first_k_dense_replace else self.first_k_dense_replace
            prefetch_end_layer = self.end_layer if self.end_layer < self.num_hidden_layers - 1 else self.num_hidden_layers
            for layer_id in range(prefetch_start_layer, prefetch_end_layer):
                self.layers[layer_id].mlp.attn_prefetch = self.layers[layer_id + 1].self_attn
            self.is_init = True

        rotary_emb_cos, rotary_emb_sim = self.rotary_emb.get_cos_sin(positions)

        for i in range(self.start_layer, self.end_layer):
            layer = self.layers[i]
            layer_id = i - self.first_k_dense_replace
            if model_extra_config.operator_opt_config.enable_prefetch and i < self.end_layer - 1 and kv_caches is not None:
                kv_prefetch = kv_caches[i + 1 -self.start_layer]
            else:
                kv_prefetch = None
            hidden_states, residual = layer(positions, hidden_states,
                                            kv_caches[i - self.start_layer] if kv_caches is not None else None,
                                            attn_metadata, residual, layer_id,
                                            rotary_emb_cos, rotary_emb_sin,
                                            kv_prefetch)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({
                "hidden_states": hidden_states,
                "residual": residual
            })

        hidden_states, _ = self.norm(hidden_states, residual)

        hidden_states = tensor_model_parallel_all_gather(hidden_states, dim=0)

        return hidden_states

class DeepseekV3ForCausalLM(nn.Module, GraphCompileConfiguration):

    packed_modules_mapping = {
        "gate_up_proj": ["gate_proj", "up_proj"],
        "experts":
        ["experts.0.gate_proj", "experts.0.up_proj", "experts.0.down_proj"]
    }
    
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        self.config = vllm_config.model_config.hf_config
        self.quant_config = vllm_config.quant_config
        self.model = DeepseekV3Model(self.config,
                                     vllm_config.cache_config,
                                     self.quant_config,
                                     prefix="model")
        self.lm_head = ParallelLMHead(self.config.vocab_size,
                                      self.config.hidden_size,
                                      quant_config=self.quant_config,
									  parallel_lmhead=(model_extra_config.parall_config.dp_size > 1))
        self.logits_processor = LogitsProcessor(self.config.vocab_size,
                                                logits_as_input=True)
        self.sampler = Sampler()
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors)
        
        self.ep_shift_list = None
        if model_extra_config.operator_opt_config.ep_workload_balance == 1:
            import os
            current_file_path = os.path.abspath(__file__)
            current_dir = os.path.dirname(current_file_path)
            mappiung_file_name = current_dir + r'/global_exployment.npy'
            ep_shift_npy = np.load(mapping_file_name)
            self.ep_shift_list = ep_shift_npy.tolist()

        self.return_hidden_states = True

    def get_input_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings(input_ids)

    def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            kv_caches: List[torch.Tensor] = None,
            attn_metadata: AttentionMetadata = None,
            prefill_padding_or_selected_indices: Optional[torch.Tensor] = None,
            intermediate_tensors: Optional[IntermediateTensors] = None,
            inputs_embeds = None
    ) -> Optional[torch.Tensor]:
        hidden_states = self.model(input_ids, positions, kv_caches,
                                   attn_metadata, intermediate_tensors)
        if attn_metadata is None:
            logits = self.logits_processor._get_logits(hidden_states[-1:, ...], self.lm_head, None)
        else:
            logits = self.compute_lmhead(self.lm_head, hidden_states, prefill_padding_or_selected_indices)

        if self.return_hidden_states:
            return hidden_states, logits
        else:
            return logits

    def compute_lmhead(
            self,
            lm_head: VocabParallelEmbedding,
            hidden_states: torch.Tensor,
            prefill_padding_or_selected_indices: Optional[torch.Tensor] = None,
            embedding_bias: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if prefill_padding_or_selected_indices is not None:
            hidden_states = _prune_hidden_states(hidden_states, prefill_padding_or_selected_indices)

        # Get the logits for the next tokens.
        if model_extra_config.parall_config.dp_size > 1:
            logits = self.logits_processor._get_logits_decode(hidden_states, lm_head, embedding_bias)
        else:
            logits = self.logits_processor._get_logits(hidden_states, lm_head, embedding_bias)
        return logits

    def compute_logits(
            self,
            hidden_states: torch.Tensor,
            sampling_metadata: SamplingMetadata,
    ) -> Optional[torch.Tensor]:
        logits = self.logits_processor(self.lm_head, hidden_states,
                                       sampling_metadata)

        return logits

    def sample(
            self,
            logits: Optional[torch.Tensor],
            sampling_metadata: SamplingMetadata,
    ) -> Optional[SamplerOutput]:
        next_tokens = self.sampler(logits, sampling_metadata)
        return next_tokens

    def make_empty_intermediate_tensors(
            self, batch_size: int, dtype: torch.dtype,
            device: torch.device) -> IntermediateTensors:
        return IntermediateTensors({
            "hidden_states":
                torch.zeros((batch_size, self.config.hidden_size),
                            dtype=dtype,
                            device=device),
            "residual":
                torch.zeros((batch_size, self.config.hidden_size),
                            dtype=dtype,
                            device=device),
        })

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        if model_extra_config.operator_opt_config.merge_qkv:
            stacked_params_mapping = [
                # (param_name, shard_name, shard_id)
                ("gate_up_proj", "gate_proj", 0),
                ("gate_up_proj", "up_proj", 1),
                ("qkv_a_proj", "q_a_proj", 0),
                ("qkv_a_proj", "kv_a_proj_with_mqa", 1),
            ]
        else:
            stacked_params_mapping = [
                # (param_name, shard_name, shard_id)
                ("gate_up_proj", "gate_proj", 0),
                ("gate_up_proj", "up_proj", 1),
            ]

        # Params for weights, fp8 weight scales, fp8 activation scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.n_routed_experts)

        params_dict = dict(self.named_parameters())
        loaded_params: Set[str] = set()
        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue

            if self.config.architectures[0] == 'DeepseekV3ForCausalLM' and self.config.num_nextn_predict_layers > 0:
                layer_idx = self.config.num_hidden_layers
                if name.startswith(f"model.layers.{layer_idx}"):
                    continue

            for (param_name, weight_name, shard_id) in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if (("mlp.experts." in name) and name not in params_dict):
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue

                if is_pp_missing_parameter(name, self):
                    continue
                if name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)

                    if is_pp_missing_parameter(name, self):
                        continue
                    if name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(param,
                                  loaded_weight,
                                  name,
                                  self.ep_shift_list,
                                  shard_id=shard_id,
                                  expert_id=expert_id)
                    break
                else:
                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue

                    if is_pp_missing_parameter(name, self):
                        continue
                    if name not in params_dict:
                        continue
                    param = params_dict[name]
                    weight_loader = getattr(param, "weight_loader",
                                            default_weight_loader)
                    weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


    def mark_static_for_graph(self, input_ids, positions, attn_metadata, kv_caches):
        super().mark_static_for_graph(input_ids, positions)
        if attn_metadata.decode.cos is not None:
            torch._dynamo.mark_static(attn_metadata.decode.cos)
        if attn_metadata.decode.sin is not None:
            torch._dynamo.mark_static(attn_metadata.decode.sin)
        if attn_metadata.decode.mc2_mask is not None:
            torch._dynamo.mark_static(attn_metadata.decode.mc2_mask)
        if attn_metadata.decode.best_topk is not None:
            torch._dynamo.mark_static(attn_metadata.decode.best_topk)
        if attn_metadata.decode.block_table is not None:
            torch._dynamo.mark_static(attn_metadata.decode.block_table)
        if attn_metadata.decode.seq_lens is not None:
            torch._dynamo.mark_static(attn_metadata.decode.seq_lens)
        if attn_metadata.decode.slot_mapping is not None:
            torch._dynamo.mark_static(attn_metadata.decode.slot_mapping)
        if not self.input_marked:
            torch._dynamo.mark_static(input_ids)
            torch._dynamo.mark_static(positions)
            for i in range(len(kv_caches)):
                if kv_caches[i][0] is not None:
                    torch._dynamo.mark_static(kv_caches[i][0])
                if kv_caches[i][1] is not None:
                    torch._dynamo.mark_static(kv_caches[i][1])