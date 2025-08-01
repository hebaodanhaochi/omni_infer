# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

#!/bin/bash

# 默认参数值
parallel_num=1
input_tokens_len=()
output_tokens_len=()
save_file_prefix=128_128_1
test_num=1


# 显示帮助信息
show_help() {
    echo "Usage: $0 [OPTIONS] [FILES...]"
    echo "Options:"
    echo "  -p, --parallel parallel     设置并发数 (默认: 1)"
    echo "  -i, --input input_tokens_len      输入tokens长度"
    echo "  -o, --output output_tokens_len        输出tokens长度"
    echo "  -s, --save save_file_prefix     设置输出结果csv前缀 (输出到当前目录)"
    echo "  -n, --num test_num        测试次数"
    echo "  -h, --help          显示帮助信息"
    echo
    echo "示例:"
    echo "  $0 -n project --output build/ file1.txt file2.txt"
    echo "  $0 --name=test -vf input/*.txt"
    exit 0
}

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            show_help
            ;;
        -p|--parallel)
            if [ -n "$2" ]; then
                parallel_num=$2
                shift 2
            else
                echo "错误: -p|--parallel 需要参数值" >&2
                exit 1
            fi
            ;;
        -n|--num)
            if [ -n "$2" ]; then
                test_num=$2
                shift 2
            else
                echo "错误: -n|--num 需要参数值" >&2
                exit 1
            fi
            ;;
        -s|--save)
            if [ -n "$2" ]; then
                save_file_prefix="$2"
                shift 2
            else
                echo "错误: -s|--save 需要参数值" >&2
                exit 1
            fi
            ;;
        -i|--input)
            # 处理多个值的参数
            shift  # 跳过当前参数
            # 收集所有后续非选项参数作为值
            while [[ $# -gt 0 && ! "$1" =~ ^- ]]; do
                echo $1
                input_tokens_len+=("$1")
                shift
            done
            
            # 检查是否提供了至少一个值
            if [ ${#input_tokens_len[@]} -eq 0 ]; then
                echo "错误: -i|--input 需要至少一个值" >&2
                exit 1
            fi
            ;;
        -o|--output)
            # 处理多个值的参数
            shift  # 跳过当前参数
            # 收集所有后续非选项参数作为值
            while [[ $# -gt 0 && ! "$1" =~ ^- ]]; do
                output_tokens_len+=("$1")
                shift
            done
            
            # 检查是否提供了至少一个值
            if [ ${#output_tokens_len[@]} -eq 0 ]; then
                echo "错误: -o|--output 需要至少一个值" >&2
                exit 1
            fi
            ;;
        -*)
            echo "错误: 未知选项 $1" >&2
            exit 1
            ;;
    esac
done


save_file_name=${save_file_prefix}"bs_result.csv"

if [ ${#input_tokens_len[@]} -eq 0 ]; then
    input_tokens_len=128
fi
if [ ${#output_tokens_len[@]} -eq 0 ]; then
    output_tokens_len=128
fi
# 打印配置信息
echo "配置信息:"
echo "  输入tokens长度: ${input_tokens_len[*]}"
echo "  输出tokens长度: ${output_tokens_len[*]}"
echo "  并发数目: $parallel_num"
echo "  测试次数: $test_num"
echo "  存储文件: $save_file_name"

DP=16
# 初始化端口列表
ports=""
base_port=80
for (( i=0; i<1; i++ )); do
    current_port=$((base_port + i))
    if [ -z "$ports" ]; then
        ports="$current_port"
    else
        ports="$ports,$current_port"
    fi
done


echo $test_num
echo $parallel_num
echo ${input_tokens_len[*]}
echo ${output_tokens_len[*]}
echo $save_file_name

exit 0

python ./benchmark_parallel.py \
--backend openai \
--host 7.150.10.2 \
--port 11055 \
--tokenizer /data/models/DeepSeek-R1-w8a8-fusion \
--served-model-name deepseek \
--epochs $test_num \
--parallel-num $parallel_num \
--prompt-tokens ${input_tokens_len[*]} \
--output-tokens ${output_tokens_len[*]} \
--benchmark-csv $save_file_name \
--dataset-type random

