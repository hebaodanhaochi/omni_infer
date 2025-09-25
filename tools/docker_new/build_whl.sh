#!/usr/bin/env bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

BASE_DIR=$(
    cd "$(dirname "$0")"
    pwd
)

# 在 L1 镜像的基础上，准备好环境
export http_proxy=${HTTP_PROXY}
export https_proxy=${HTTP_PROXY}
source /etc/profile
source ~/.bashrc
set -exo pipefail # 后续语句执行失败时立即退出

# 需要预先准备 omniinfer 代码，可根据CI流程优化，在容器中下载会导致构建时间过长
git config --global http.sslVerify false
git clone https://gitee.com/omniai/omniinfer.git
cd omniinfer/infer_engines
git clone https://github.com/vllm-project/vllm.git


pip config set global.index-url ${PIP_INDEX_URL}
pip config set global.trusted-host ${PIP_TRUSTED_HOST}
pip install regex pybind11 pyproject_hooks setuptools-scm build numpy
yum install -y gcc make cmake zlib-devel pcre-devel openssl-devel wget tar rpm-build etcd libuuid-devel python3-devel


# 构建 L2 whl 包
cd ${BASE_DIR}/omniinfer
chmod +x build/build.sh
chmod +x infer_engines/bash_install_code.sh

if [ "${OMNI_VERSION_NUM}" -ge 50 ]; then 
    bash -x build/build.sh --cache 1
else
    bash -x build/build.sh
fi

pip cache purge