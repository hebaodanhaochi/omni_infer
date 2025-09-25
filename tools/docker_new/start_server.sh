#!/usr/bin/env bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

set -x

export http_proxy=${HTTP_PROXY}
export https_proxy=${HTTP_PROXY}

source /usr/local/Ascend/latest/bin/setenv.bash
source /etc/profile
source ~/.bashrc

pip install -U hf_xet # 安装高版本hf_xet 1.1.10解决 hf模型下载问题

# 清理内存
python -c "import torch; torch.npu.empty_cache()"

exec python3 -m vllm.entrypoints.openai.api_server \
    --host 0.0.0.0 \
    --port 8301 \
    --data-parallel-size 1 \
    --tensor-parallel-size 1 \
    --dtype bfloat16 \
    --max-model-len 4096 \
    --trust-remote-code \
    --gpu-memory-utilization 0.9 \
    --enforce-eager \
    --block-size 128 \
    --served-model-name qwen \
    --distributed-executor-backend mp \
    --max-num-batched-tokens 20000 \
    --max-num-seqs 128 \
    "$@"