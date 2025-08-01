# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

# -*- coding: utf-8 -*-
import json
import os
import random
import time


# 目标目录下找到已经跑完的子集(没有tmp)

# 打印没有跑的子集

# 检查有没有tmp_前缀文件如果有读取后判断 如果有将结果替换到data
# 如果没有直接推理 结果写入，列表跑空后修改文件名称为去掉tmp
import log
import copy

def is_retry(s):
    if '获取prompt' in s or '获取' == s or '' == s :
        return True
    else:
        return False


def exclude_run_subsets(datasets_path, output_path):
    res = []
    path_a = datasets_path
    path_b = output_path
    # 获取路径下所有文件和文件夹的名称
    files_a = set(os.listdir(path_a))
    files_b = set(os.listdir(path_b))

    # 计算 /a/ 中有但 /b/ 中没有的文件
    difference = files_a - files_b

    for file in difference:
        res.append(file)
    res.sort()
    return res

def run_infer_one(run_path, dataset_name, subset_name, model, start_no, end_no, url ,body):
    body= copy.deepcopy(body)
    tmp_file_name = f'{run_path}/tmp_{str(start_no)}_{str(end_no)}_{subset_name}'
    with open(f'opendatas/datasets/{dataset_name}/predictions/Customize/{subset_name}', 'r', encoding='utf-8') as f:
        data = json.loads(f.read())

    # 如果有tmp结果合并到data
    if os.path.exists(tmp_file_name):
        with open(tmp_file_name, 'r', encoding='utf-8') as f:
            tmp_data = json.loads(f.read())
            merged_dict = {**data, **tmp_data}
            data = merged_dict
    log.exe_logger.info(f'<-----开始子集 start={start_no} datasets/{dataset_name}/predictions/Customize/{subset_name}')
    need_retry = set()

    if not start_no:
        start_no = 0
    if not end_no:
        end_no = len(data)
    for d in data:
        if start_no <= int(d) < end_no:
            if is_retry(data[d]['prediction']):
                need_retry.add(d)
        else:
            data[d]['prediction']="out_of_scope"

    while len(need_retry) != 0:
        log.summary_logger.info(f'<----子集:tmp_{str(start_no)}_{str(end_no)}{subset_name} 剩余数量{len(need_retry)}')
        tmp_id = need_retry.pop()
        prompt = data[tmp_id]['origin_prompt']
        body["messages"][0]["content"]=prompt
        start_time = time.time()
        reasoning_content, answer, finish_reason = model._call(url,body)
        end_time = time.time()
        # 计算时延
        elapsed_time = end_time - start_time
        exec_times = 1
        if 'exec_times' in data[tmp_id]:
            exec_times = int(data[tmp_id]['exec_times']) + 1
            log.exe_logger.info(
                f"case id :{tmp_id},exec_times: {exec_times}")
        retry_times = {"exec_times": exec_times}
        data[tmp_id].update(retry_times)
        if finish_reason == 'length':
            answer = f'内容截断：{answer if answer else reasoning_content}'
            log.exe_logger.error(f"数据集{dataset_name}思考过程截断，id={tmp_id}")
        if answer:
            data[tmp_id]['prediction'] = answer
            log.exe_logger.info(f"-第{tmp_id}条处理结束-请求时延：{elapsed_time}--[prompt]:" +
                  prompt.replace('\n', '') + "\n    [answer]" + answer.replace("\n", ""))
            with open(tmp_file_name, 'w', encoding='utf-8') as f:
                f.write(json.dumps(data, ensure_ascii=False))
        else:
            log.exe_logger.error(f"fail generte context from model, case id :{tmp_id},answer is {answer}, reasoning_content is {reasoning_content}")
            need_retry.add(tmp_id)

    if not os.path.exists(tmp_file_name):
        with open(tmp_file_name, 'w', encoding='utf-8') as f:
            f.write(json.dumps(data, ensure_ascii=False))
    # 重新排序
    with open(tmp_file_name, 'r', encoding='utf-8') as f:
        sort_data = json.loads(f.read())
    sorted_dict = {k: sort_data[k] for k in sorted(sort_data.keys(), key=lambda x: int(x))}

    with open(tmp_file_name, 'w', encoding='utf-8') as f:
        f.write(json.dumps(sorted_dict, ensure_ascii=False))
    log.summary_logger.info(f'数据集{dataset_name}推理结果生成完成：tmp_{str(start_no)}_{str(end_no)}{subset_name}')
    return f'success :tmp_{str(start_no)}_{str(end_no)}{subset_name}'