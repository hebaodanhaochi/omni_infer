# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import re
import requests
import json
import argparse
import sys

def strip_blank_chars(input_txt):
    """
    去掉输入字符串中的空白符
    """
    res = re.sub(r"\s+","",input_txt)
    return res

def check_table_format(input_text):
    """
    检查输入的字符串是否为表格的分隔符
    """
    pattern1 = re.compile(r"\|s*+|-+\s*\|")
    pattern2 = re.compile(r"^\s*\|\s*\|\s*\|\s*")
    pattern3 = re.compile(r"^\s+$")
    pattern4 = re.compile(r"^-+$")
    pattern5 = re.compile(r"^\s*\|\s*$")
    pattern6 = re.compile(r"^_+$")
    pattern7 = re.compile(r"^\s*\|*\s*\?\s*\|*\s*$")
    pattern8 = re.compile(r"|:---:|:---:|")
    pattern9 = re.compile(r"|...|...|")
    pattern10 = re.compile(r"|*")
    if pattern1.search(input_text) is not None:
        return True
    elif pattern2.search(input_text) is not None:
        return True
    elif pattern3.search(input_text) is not None:
        return True
    elif pattern4.search(input_text) is not None:
        return True
    elif pattern5.search(input_text) is not None:
        return True
    elif pattern6.search(input_text) is not None:
        return True
    elif pattern7.search(input_text) is not None:
        return True
    elif pattern8.find(strip_blank_chars(input_text)) != -1:
        return True
    elif pattern9.find(strip_blank_chars(input_text)) != -1:
        return True
    elif pattern10.find(strip_blank_chars(input_text)) != -1:
        return True
    else:
        return Flase


def check_consecutive_duplicates(text, min_length=3, threshold=3, large_min_length=10, large_repeat=50):
    duplicates = []
    try:
        if not isinstance(text, str):
            raise TypeError("输入必须是字符串类型")
        if not text:
            return False, duplicates, 0, ''
        for length in range(min_length, len(text) // threshold + 1):
            for i in range(len(text) - length * threshold + 1):
                substr = text[i:i + length]
                expected = substr * threshold
                if text.startswith(expected, i):
                    actual_repeats = 0
                    while text.startswith(substr * (actual_repeats + 1), i):
                        actual_repeats += 1
                    if not check_table_format(substr):
                        repeat_type = '连续重复'
                        msg = f"子字符串:'{substr}' 连续重复了 {actual_repeats} 次"
                        print(msg)
                        duplicates = [(substr, actual_repeats, msg, repeat_type)]
                        return True, duplicates, actual_repeats, repeat_type

        text_length = len(text)
        for i in range(text_length - large_min_length + 1):
            substr = text[i:i + large_min_length]
            actual_repeats = text.count(substr)
            if len(strip_blank_chars(substr)) >= 10:
                if actual_repeats > large_repeat:
                    repeat_type = '非连续重复'
                    msg = f"子字符串:'{substr}' 非*连续重复了 {actual_repeats} 次"
                    duplicates = [(substr, actual_repeats, msg, repeat_type)]
                    print(msg)
                    return True, duplicates, actual_repeats, repeat_type

    except TypeError as e:
        print(f"类型错误: {e}")
        return False, [], 0, ''
    except Exception as e:
        print(f"处理文本时发生意外错误: {e}")
        return False, [], 0, ''

    if duplicates:
        for substr, repeats, msg, repeat_type in duplicates:
            return True, duplicates, repeats, repeat_type
    else:
        return False, [], 0, ''

def check_garble_code(text:str):
    if len(text) == 0:
        return False

    control_chars = re.findall(f'\x00-\x08\x0b\x0c\x0e-\x1f\x7f',text)
    if len(control_chars) > 0:
        return True
   
    if '\ufffd' in text:
        return True

    valid_pattren = re.complie(r'\u4e00-\u9fff_a-zA-Z0-9，。,./;:\'\"(){}[\]<>?！@#$%^&*+-= \t\n')
    valid_cahrs = valid_pattren.findall(text)
    total_length = len(text)
    if total_length == 0:
        return False
    valid_radio = len(valid_chars) / total_length
    if valid_radio < 0.7:
        return True

    return False

def _call(url,body):
    """
    发送请求    
    """
    model_url = url
    headers = {
        "Content-Type":"application/json"
    }
    model_answer = ""
    reasoning_content = ""
    finish_reason = ""
    try:
        with requests.post(model_url,json = body,headers = headers,verify = False,stream = True) as response:
            if response.status_code != 200:
                print(response.content)
                raise Exception("Request failed with status code",response.status_code)
           
            for line in response.iter_lines():
                if line:
                    temp = line.decode('utf-8')
               
                try:
                    if finish_reason in ["length","stop"]:
                        break
                    temp = json.loads(temp[5:])
                    delta = temp["choices"][0]["delta"]
                    if "content" in delta.keys() and delta["content"] != None:
                        model_answer += delta["content"]
                    elif "reasoning_content" in delta.keys():
                        reasoning_content += delta["reasoning_content"]
                    if "finish_reason" in temp["choices"][0].keys():
                        finish_reason = temp["choices"][0]["finish_reason"]
                except json.JSONDecodeError as e:
                    print(e)
        return reasoning_content,model_answer,finish_reason
    except Exception as e:
        print("request failed:", e)
        sys.exit(1)
        return reasoning_content,model_answer,finish_reason

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", type=str)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    body = {
        "messages":[
            {
                "role":"user",
                "content":"赵女士买了一些水果和小食品准备去看望一个朋友，谁知，这些水果和小食品被他们的儿子们偷吃了，但她不知道是哪个儿子，为此，赵女士非常生气，就盘问4个儿子谁偷吃了水果和小食品。老大说道：“是老二吃的”，老二说道：“是老四偷吃的”，老三说道：“反正我没有偷吃”，老四说道：“老二在说谎”。就这四个儿子中只有一个人说了实话，其他3个都在撒谎。那么，到底是是谁偷吃了这些水果和小食品？"
            }
        ],
        "model":"deepseek",
        "temperature":0,
        "max_tokens":2100
    }
    url = f"http://{args.ip}:{args.port}/v1/chat/completions"
    reasoning_content,answer,finish_reason = _call(url, body)

    # 判断内容截断, 检查内容重复, 答案乱码检查
    repeat, _, _, _ = check_consecutive_duplicates(answer)
    is_garble_code = check_garble_code(answer)

    if finish_reason == "length" or repeat or is_garble_code:
        res = 'BAD:'
        if finish_reason == "length":
            res = res + ",内容截断"
        if repeat:
            res = res + ",内容重复"
        if is_garble_code:
            res = res + ",内容乱码"
    else:
        res = "GOOD"

    print(res)

    if res == "GOOD":
        sys.exit(0)
    else:
        sys.exit(1)
