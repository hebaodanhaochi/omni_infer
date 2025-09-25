#!/usr/bin/env bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

docker build -f Dockerfile.base \
    --build-arg HTTP_PROXY="http://p_llmdevops:4A_dq%21R_@10.170.22.41:8080/" \
    --build-arg PIP_INDEX_URL="https://mirrors.huaweicloud.com/repository/pypi/simple" \
    --build-arg PIP_TRUSTED_HOST="mirrors.huaweicloud.com" \
    -t test-infer-base:0.1 .

IMAGE=test-infer-apiserver:0.1
docker build -f Dockerfile.omniinfer \
    --build-arg HTTP_PROXY="http://p_llmdevops:4A_dq%21R_@10.170.22.41:8080/" \
    --build-arg PIP_INDEX_URL="https://mirrors.huaweicloud.com/repository/pypi/simple" \
    --build-arg PIP_TRUSTED_HOST="mirrors.huaweicloud.com" \
    -t ${IMAGE} .

docker run --name ${NAME} -it --shm-size=500g \
    --net=host --privileged=true \
    --device=/dev/davinci_manager \
    --device=/dev/hisi_hdc \
    --device=/dev/devmm_svm \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -e PORT=8304 \
    -e HTTP_PROXY="http://p_llmdevops:4A_dq%21R_@proxyhk.huawei.com:8080/" \
    ${IMAGE} \
    --model Qwen/Qwen2.5-0.5B # 指定模型

# curl -X POST http://127.0.0.1:8301/v1/completions -H "Content-Type:application/json" -d '{"model": "qwen","temperature":0,"max_tokens":50,"prompt": "how are you?"}'