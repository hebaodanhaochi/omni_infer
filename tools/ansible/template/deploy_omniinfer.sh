#!/usr/bin/env bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

set -o pipefail

BASE_DIR=$(
    cd "$(dirname "$0")"
    pwd
)

cd ${BASE_DIR}

ansible-playbook -i used_for_3p1d_238_104.yml v5template-0.4.0.yml --skip-tags fetch_log
# ansible-playbook -i used_for_3p1d_238_104.yml v5template-0.4.0.yml --tags clean_up
# ansible-playbook -i used_for_3p1d_238_104.yml v5template-0.4.0.yml --tags fetch_log
# ansible-playbook -i used_for_3p1d_238_104.yml v5template-0.4.0.yml --tags run_server


curl http://7.150.13.47:7000/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"赵女士买了一些水果和小食品准备去看望一个朋友，谁知，这些水果和小食品被他的儿子们偷吃了，但她不知道是哪个儿子。，为此，赵女士非常生气，就盘问4个儿子谁偷吃了水果和小食品。老大说道：“是老二吃的。”老二说道：“是老四偷吃的。”老三说道：“反正我没有偷吃。”老四说道：“老二在说谎。”这4个儿子中只有一个人说了实话，其他的3个都在撒谎。那么，到底是谁偷吃了这些水果和小食品？"}],"model":"qwen","temperature":0.7, "top_p": 0.9, "repetition_penalty": 1.1,"max_tokens":2100}'