# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

# -*- coding: utf-8 -*-
import copy
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import requests
from tabulate import tabulate

import common
import log
from common import common_tool
from common.common_tool import read_json_file
from common.eval_platform_tool import offline_eval_compare, get_evaluate_progress, offline_download
from common.stream_request_tool import StreamRequest

PROBLEM_XLSX_COLUMN = 2
MODLE1_RESULT_XLSX_COLUMN = 8
REASNON_CONTENT_XLSX_COLUMN = 11
MODEL1_DURA_XLSX_COLUMN = 12
OFFLINE_LOW_PROBLEM_XLSX_COLUMNS = [1, 3, 4, 5, 6, 7]
featuredatas_absolute_path = os.path.abspath(".")  + '/featuredatas'


def http_request(body, url, inputs_index):
    headers = {
        "Content-Type": "application/json",
        # "Authorization": "Bearer xxx"
    }
    start_time = time.perf_counter()
    streamRequestTool = StreamRequest(url=url, headers=headers, model="DeepSeek-R1")

    reasoning_content, content, finish_reason = streamRequestTool.http_api(body)
    dura = time.perf_counter() - start_time
    resp = {"reasoning_content": reasoning_content,
            "content": content,
            "dura": dura,
            "inputs_index": inputs_index,
            "finish_reason": finish_reason,
            }
    log.exe_logger.info(f'[prompt]: {body["messages"][0]["content"]}\n[content]: {content}\n[finish_reason]:{finish_reason}')
    return resp


def infer_test(input_file, input_sheet, header_exist, output_file, body, url, func):
    result_row_index = 1
    # 读取数据集
    inputs = common_tool.read_excel(input_file, input_sheet, start_row=1)
    inputs_len = len(inputs)

    # 写入表头
    if header_exist:
        common_tool.write2excel(output_file, [], sheet_name="Sheet1", headers=inputs[0], start_row=result_row_index)
        result_row_index += 1

    # 对数据集进行预处理
    with ThreadPoolExecutor(max_workers=50) as executor:
        for i in range(1, inputs_len, concurrency):
            threads = []
            curr_result_datas = []
            for j in range(i, inputs_len if i + concurrency >= inputs_len else i + concurrency):
                curr_body = copy.deepcopy(body)
                curr_body["messages"][0]["content"] = inputs[j][PROBLEM_XLSX_COLUMN]
                thread = executor.submit(func, curr_body, url, j)
                threads.append(thread)

            for t in threads:
                log.exe_logger.info(f"已执行{result_row_index - 2}个数据...")
                result_item = t.result()
                finish_reason = result_item["finish_reason"]
                index = result_item["inputs_index"]
                content = result_item['content']
                reasoning_content = result_item['reasoning_content']
                if finish_reason == 'length':
                    content = f'内容截断：{content if content else reasoning_content}'
                    log.exe_logger.error(f"思考过程截断，id={index}")
                inputs[index][MODLE1_RESULT_XLSX_COLUMN] = content
                inputs[index].append(reasoning_content)
                inputs[index].append(result_item['dura'])
                curr_result_datas.append(inputs[index])

            common_tool.write2excel(output_file, datas=curr_result_datas, sheet_name="Sheet1", headers=None,
                                    start_row=result_row_index)

            result_row_index += len(curr_result_datas)


def parse_eval_result(eval_file):
    eval_detail = common_tool.read_excel(eval_file, sheet_name='Sheet1', start_row=1)
    precise_summary = common_tool.read_excel(eval_file, sheet_name='准确率及分位值', start_row=1)
    low_problem = common_tool.read_excel(eval_file, sheet_name='低级问题', start_row=1)

    precise_flag = True
    low_score_flag = True
    low_problem_flag = True
    precise_score = 0

    for i in range(1, len(eval_detail)):
        if eval_detail[i][20] <= 1:
            low_score_flag = False
            break

    for i in range(1, len(precise_summary)):
        precise_score += precise_summary[i][10]
    precise_score = round(precise_score / (len(precise_summary) - 1), 2)
    if precise_score < 0.95:
        precise_flag = False

    for i in OFFLINE_LOW_PROBLEM_XLSX_COLUMNS:
        if low_problem[1][i] > 0:
            low_problem_flag = False
            break

    summary_datas = []
    if precise_flag and low_score_flag and low_problem_flag:
        log.summary_logger.info(f"特性评测通过，准确率={precise_score}")
        summary_datas.append([f"特性评测通过，准确率={precise_score}"])
    else:
        log.summary_logger.error(
            f"特性评测未通过,准确率={precise_score},是否存在低级问题={'否' if low_problem_flag else '是'}，是否存在得分低问题={'否' if low_score_flag else '是'}")
        log.summary_logger.error(
            f"说明：如果存在得分低问题，请检查Sheet1详细得分信息，得分列在模型1得分")
        summary_datas.append([
            f"特性评测未通过,准确率={precise_score},是否存在低级问题={'否' if low_problem_flag else '是'}，是否存在得分低问题={'否' if low_score_flag else '是'}"])

    log.summary_logger.info("\n==================================低级问题====================================")
    log.summary_logger.info(tabulate(low_problem[1:], headers=low_problem[0], tablefmt="grid"))

    common_tool.write2excel(eval_file, datas=summary_datas, sheet_name='汇总信息')


if __name__ == "__main__":
    start_time = time.perf_counter()
    concurrency = 20  # 推理并发数

    # 推理服务地址
    # 请求方法
    # 读取配置信息
    start_configs = read_json_file(Path(featuredatas_absolute_path).parent / "start_config.json")

    server_urls = start_configs['infer_url']
    body = start_configs['infer_body']

    func = http_request
    url = server_urls[0]
    body = start_configs['infer_body']

    result_row_index = 1
    header_exist = True

    # 数据集地址，结果保存地址
    script_path = os.path.abspath(__file__)
    script_directory = os.path.dirname(script_path)
    input_file = f"{script_directory}/feature_datas.xlsx"
    suffix = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    if not os.path.exists(f'{script_directory}/output'):
        # 如果不存在，则新建目录
        os.makedirs(f'{script_directory}/output')
    output_file = f"{script_directory}/output/infer_result_{suffix}.xlsx"

    # 获取推理结果，写入文件
    input_sheet = "精准能力项测试集"
    infer_test(input_file, input_sheet, header_exist, output_file, body, url, func)
    log.summary_logger.info(f"infer cast time:{time.perf_counter() - start_time}")
    # 离线评测
    ## 提交离线任务
    task_id = offline_eval_compare(output_file)
    log.summary_logger.info(f"离线任务评测id： {task_id}")

    ## 查询任务状态,等待执行完成
    while True:
        progress = get_evaluate_progress(task_id)
        if progress['judge_percent'] == '100':
            break;
        else:
            log.exe_logger.info(f"正在进行评估中，进度：{progress['judge_percent']}")
            time.sleep(5)

    ## 下载结果
    eval_result_path = f'{script_directory}/output/eval_result_{suffix}.xlsx'

    offline_download(task_id, eval_result_path)

    # 结果解析
    path = eval_result_path
    parse_eval_result(path)
    log.summary_logger.info(f"total cast time:{time.perf_counter() - start_time}")
