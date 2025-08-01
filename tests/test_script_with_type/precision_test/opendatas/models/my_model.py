# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import json
import time

import requests

import log


def _call(url, body):
    model_url = url
    headers = {
        "Content-Type": "application/json",
    }
    model_answer = ""
    reasoning_content = ""
    finish_reason = ""
    # 发送GET请求，并设置stream=True
    try:
        with requests.post(model_url, json=body, headers=headers, verify=False, stream=True) as response:
            # 检查响应状态码
            if response.status_code != 200:
                log.exe_logger.error(response.content)
                raise Exception("Request failed with status code", response.status_code)
            # print(response.json())
            # 按行读取数据
            for line in response.iter_lines():
                # print(line)
                if line:
                    # 处理每一行数据
                    temp = line.decode('utf-8')
                    # print(temp)
                    try:
                        if finish_reason in ["length", "stop"]:
                            break
                        temp = json.loads(temp[5:])
                        delta = temp["choices"][0]["delta"]
                        if 'content' in delta.keys() and delta["content"] != None:
                            model_answer += delta['content']
                        elif 'reasoning_content' in delta.keys():
                            reasoning_content += delta["reasoning_content"]
                        if "finish_reason" in temp["choices"][0].keys():
                            finish_reason = temp["choices"][0]["finish_reason"]
                    except json.JSONDecodeError:
                        pass
            return reasoning_content, model_answer, finish_reason
    except Exception as e:
        log.exe_logger.error('request faile:', e)
        return reasoning_content, model_answer, finish_reason
