# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#!/bin/bash

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P) || exit

if [ $# -ne 2 ]; then
    echo "error: IP and port parameter is required"
    echo "example: $0 127.0.0.1 8080"
    exit 1
fi

IP_ADDRESS=$1
PORT=$2

if ! [[ $IP_ADDRESS =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "error: invalid ip '$IP_ADDRESS'"
    exit 1
fi

IFS='.' read -r -a ip_parts <<< "$IP_ADDRESS"
for part in "${ip_parts[@]}"; do
    if (( part < 0 || part > 255 )); then
        echo "error: invalid ip '$IP_ADDRESS'"
        exit 1
    fi
done

if ! [[ $PORT =~ ^[0-9]+$ ]]; then
    echo "error: invalid port '$PORT'"
    exit 1
fi

if (( PORT < 1 || PORT > 65535 )); then
    echo "error: invalid port '$PORT'"
    exit 1
fi

IP_PORT=${IP_ADDRESS}:${PORT}

cd $SCRIPT_DIR
cp ./start_config_template.json ./start_config.json
sed -i "s/127\.0\.0\.1:8080/${IP_PORT}/g" ./start_config.json

# before test, execute: pip install scikit-learn chardet langdetect openpyxl jieba opencc
export PYTHONPATH=$(pwd):$PYTHONPATH
python opendatas/eval_task_schedule_131.py

sleep 3

# parse test result
python get_score.py
