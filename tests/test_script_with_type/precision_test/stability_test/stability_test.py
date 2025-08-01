# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

# -*- coding: utf-8 -*-
import copy
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import log
from common import common_tool
from common.common_tool import read_excel, read_json_file
from common.detect_context_tool import detect_text
from common.stream_request_tool import StreamRequest
PROBLEM_XLSX_COLUMN = 1
MODLE1_RESULT_XLSX_COLUMN = 5
MODLE1_THINK_XLSX_COLUMN = 6
MODLE1_DURA_XLSX_COLUMN = 7
MODLE1_DETECT_XLSX_COLUMN = 8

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
    print(f'[prompt]: {body["messages"][0]["content"]}\n[content]: {content}')
    return resp


def stability_test(input_file, input_sheet, header_exist, output_file, body, url, func, epoch):
    result_row_index = 1
    inputs = common_tool.read_excel(input_file, input_sheet, start_row=1)
    # 写入表头
    if header_exist:
        common_tool.write2excel(output_file, [], sheet_name="Sheet1", headers=inputs[0], start_row=result_row_index)
        result_row_index += 1

    # 对数据集进行预处理
    with ThreadPoolExecutor(max_workers=50) as executor:
        for t in range(epoch):
            # 读取数据集
            current_inputs = copy.deepcopy(inputs)
            inputs_len = len(current_inputs)
            for i in range(1, inputs_len, concurrency):
                threads = []
                curr_result_datas = []
                for j in range(i, inputs_len if i + concurrency >= inputs_len else i + concurrency):
                    curr_body = copy.deepcopy(body)
                    curr_body["messages"][0]["content"] = current_inputs[j][PROBLEM_XLSX_COLUMN]
                    thread = executor.submit(func, curr_body, url, j)
                    threads.append(thread)

                for t in threads:
                    log.exe_logger.info(f"已执行{result_row_index-2}个数据...")
                    result_item = t.result()
                    finish_reason = result_item["finish_reason"]
                    index = result_item["inputs_index"]
                    content = result_item['content']
                    reasoning_content = result_item['reasoning_content']
                    content = content if content else reasoning_content
                    if finish_reason == 'length':
                        content = f'内容截断：{content}'
                        log.exe_logger.error(f"思考过程截断，id={index}")
                    inputs[index][MODLE1_RESULT_XLSX_COLUMN] = content
                    inputs[index][MODLE1_THINK_XLSX_COLUMN] = reasoning_content
                    inputs[index][MODLE1_DURA_XLSX_COLUMN] = result_item['dura']
                    detect_result = detect_text(content)
                    inputs[index][MODLE1_DETECT_XLSX_COLUMN] = detect_result
                    curr_result_datas.append(inputs[index])
                common_tool.write2excel(output_file, datas=curr_result_datas, sheet_name="Sheet1", headers=None,
                                        start_row=result_row_index)

                result_row_index += len(curr_result_datas)

if __name__ == '__main__':
    log.exe_logger.info("启动稳定性测试...")
    root_absolute_path = os.path.abspath('.')
    configs = read_json_file(Path(root_absolute_path) / "stability_test/config.json")
    concurrency = configs['concurrency']
    url = configs['infer_url']
    infer_body = configs['infer_body']
    epoch = configs['epoch']

    input_file = 'stability_test.xlsx'
    input_sheet = '长稳测试集'

    input_file = f"{root_absolute_path}/stability_test/stability_test.xlsx"
    suffix = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    output_dir = f'{root_absolute_path}/stability_test/output'
    if not os.path.exists(output_dir):
        # 如果不存在，则新建目录
        os.makedirs(output_dir)
    output_file = f"{output_dir}/stabilit_test_{suffix}.xlsx"

    stability_test(input_file, input_sheet, True, output_file, infer_body, url, http_request, epoch)




