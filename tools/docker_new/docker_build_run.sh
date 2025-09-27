#!/usr/bin/env bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
set -exo pipefail

## build base image: CANN pytorch torch_npu 
BASE_IMAGE=test-infer-base:0.1
docker build -f Dockerfile.base \
    --build-arg HTTP_PROXY="http://p_llmdevops:4A_dq%21R_@10.170.22.41:8080/" \
    --build-arg PIP_INDEX_URL="https://mirrors.huaweicloud.com/repository/pypi/simple" \
    --build-arg PIP_TRUSTED_HOST="mirrors.huaweicloud.com" \
    --build-context host=/ \
    -t ${BASE_IMAGE} .

## build develop image:
# docker build -f Dockerfile.omniinfer --target develop_image -t test-infer-dev:0.1 .
## step into dev container:
# docker run --rm -it -u root test-infer-dev:0.1

## build user image with apiserver:
IMAGE=test-infer-apiserver:0.1
docker build -f Dockerfile.omniinfer \
    --build-arg HTTP_PROXY="http://p_llmdevops:4A_dq%21R_@10.170.22.41:8080/" \
    --build-arg PIP_INDEX_URL="https://mirrors.huaweicloud.com/repository/pypi/simple" \
    --build-arg PIP_TRUSTED_HOST="mirrors.huaweicloud.com" \
    --build-arg BASE_IMAGE=${BASE_IMAGE} \
    --target omininfer_openai \
    -t ${IMAGE} .

## start apiserver and download model
docker run --rm -it --shm-size=500g \
    --net=host --privileged=true \
    --device=/dev/davinci_manager \
    --device=/dev/hisi_hdc \
    --device=/dev/devmm_svm \
    -e PORT=8301 \
    -e ASCEND_RT_VISIBLE_DEVICES=1 \
    -e HTTP_PROXY="http://p_llmdevops:4A_dq%21R_@proxyhk.huawei.com:8080/" \
    ${IMAGE} \
    --model Qwen/Qwen2.5-0.5B # <- specify model here

# curl -X POST http://127.0.0.1:8301/v1/completions -H "Content-Type:application/json" -d '{"temperature":0,"max_tokens":50,"prompt": "how are you?"}'