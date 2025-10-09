#!/usr/bin/env bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
set -exo pipefail

BASE_DIR=$(
    cd "$(dirname "$0")"
    pwd
)

# 代码下载需要网络代理
export http_proxy=${HTTP_PROXY}
export https_proxy=${HTTP_PROXY}
branch="release_v${OMNI_VERSION_NUM}"
# 需要预先准备 omniinfer 代码，可根据CI流程优化，在容器中下载会导致构建时间过长
git config --global http.sslVerify false
git clone -b "${branch}" https://gitee.com/omniai/omniinfer.git
cd omniinfer/infer_engines
git clone https://github.com/vllm-project/vllm.git

# 构建 whl 包
cd ${BASE_DIR}/omniinfer
chmod +x build/build.sh
chmod +x infer_engines/bash_install_code.sh

version_num=$(echo "${OMNI_VERSION_NUM}" | awk -F '.' '{print $2 $3}')
if [ "${version_num}" -ge 50 ]; then
    bash -xe build/build.sh --cache 1
else
    bash -xe build/build.sh
    cd ${BASE_DIR}/omniinfer/tools/quant/python
    python setup.py bdist_wheel
fi

pip cache purge