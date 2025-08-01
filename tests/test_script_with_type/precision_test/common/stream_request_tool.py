# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

# -*- coding: utf-8 -*-
import json

import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)


class StreamRequest(object):
    def __init__(self, url, headers=None, client=None, model=None):
        self.url = url
        self.headers = headers
        self.client = client
        self.model = model

    def http_api(self, data):
        reasoning_content = ""  # 定义完整思考过程
        content = ""  # 定义完整回复
        finish_reason = ""
        content_first_flag = False  # 判断是否结束思考过程并开始回复
        try:
            with requests.post(self.url, headers=self.headers, data=json.dumps(data), stream=True,
                               verify=False) as response:
                if response.status_code != 200:
                    print(response.content)
                    raise Exception("Request failed with status code", response.status_code)
                # 处理流式响应
                for chunk in response.iter_lines(chunk_size=None):
                    chunk = chunk.strip()
                    if not chunk:
                        continue
                    if finish_reason in ["length", "stop"]:
                        break
                    stem = "data: "
                    chunk = chunk[len(stem):]
                    if chunk == b"[DONE]":
                        continue
                    data = json.loads(chunk)
                    delta = data["choices"][0]["delta"]

                    if not content_first_flag and 'content' in delta.keys() and delta["content"]:
                        content_first_flag = True

                    if 'content' in delta.keys() and delta["content"] != None:
                        content += delta["content"]
                    elif 'reasoning_content' in delta.keys():
                        reasoning_content += delta["reasoning_content"]
                    finish_reason = data["choices"][0]["finish_reason"]
        except Exception as e:
            print("Faild request ", e)

        return reasoning_content, content, finish_reason

    def openai_client(self, **kwargs):
        reasoning_content = ""  # 定义完整思考过程
        content = ""  # 定义完整回复
        content_first_flag = False  # 判断是否结束思考过程并开始回复

        # 创建聊天完成请求
        stream = self.client.chat.completions.create(**kwargs)

        print("\n" + "=" * 30 + "思考过程" + "=" * 30 + "\n")
        for chunk in stream:
            delta = chunk.choices[0].delta
            if not getattr(delta, 'reasoning_content', None) and not getattr(delta, 'content', None):
                continue

            if not content_first_flag and getattr(delta, 'content', None):
                content_first_flag = True
                print("\n" + "=" * 30 + "正式回复" + "=" * 30 + "\n")

            if getattr(delta, 'reasoning_content', None):
                reasoning_content += delta.reasoning_content
                print(delta.reasoning_content, end="", flush=True)
            elif getattr(delta, 'content', None):
                content += delta.content
                print(delta.content, end="", flush=True)
        return reasoning_content, content
