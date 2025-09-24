#!/bin/bash

docker build \
    --build-arg HTTP_PROXY="http://l00574756:xxx.@10.170.22.41:8080/" \
    --build-arg PIP_INDEX_URL="https://mirrors.huaweicloud.com/repository/pypi/simple" \
    --build-arg PIP_TRUSTED_HOST="mirrors.huaweicloud.com" \
    -t test-infer-ljk:0.3 .