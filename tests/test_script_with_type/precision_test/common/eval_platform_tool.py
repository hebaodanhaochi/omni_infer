# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

# -*- coding: utf-8 -*-
import json
import os
import time
from datetime import datetime

import requests

import log

SERVER_URL = 'http://127.0.0.1:8080'
OEPN_SERVER_URL = 'http://127.0.0.1:8081'


def opedatas_create_task(llm_id, dataset, task_name):
    data = {'dataset': dataset,
            'llm_id': llm_id,
            'task_name': task_name}
    response = requests.post(f'{OEPN_SERVER_URL}/put_task', data=data, verify=False)
    task = response.json()
    if response.status_code != 200:
        log.exe_logger.error(f"opedatas_create_task fail, response.status_code:{response.status_code}")
        raise Exception("offline_upload fail, response.status_code", response.status_code)
    return task['task_id']


def opendatas_retry_eval(task_id):
    data = {'dataset': '',
            'llm_id': '',
            'task_name': '',
            'retry_id': task_id}
    response = requests.post(f'{OEPN_SERVER_URL}/put_task', data=data, verify=False)
    if response.status_code != 200:
        log.exe_logger.error(f"offline_upload fail, response.status_code:{response.status_code}")
        raise Exception("offline_upload fail, response.status_code", response.status_code)
    return response.status_code

def opendatas_stop_eval(task_id):
    data = {'task_id': str(task_id)}
    response = requests.post(f'{OEPN_SERVER_URL}/stop_task', data=data)
    if response.status_code != 200:
        log.exe_logger.error(f"offline_upload fail, response.status_code:{response.status_code}")
        raise Exception("offline_upload fail, response.status_code", response.status_code)
    return response.status_code


def opendatas_offline_upload(task_id, uploaded_folder):
    times = 0
    while times < 3:
        try:
            uploaded_files = os.listdir(uploaded_folder)
            files = []
            for uploaded_file in uploaded_files:
                if uploaded_file.endswith('.json'):
                    files.append(("files", (uploaded_file, open(f'{uploaded_folder}/{uploaded_file}', 'rb'))))

            response = requests.post(f'{OEPN_SERVER_URL}/upload_file', files=files,
                                     data={'task_id': task_id})
            if response.status_code != 200:
                log.exe_logger.error(f"offline_upload fail, response.status_code:{response.status_code}")
                raise Exception(f"offline_upload fail, response.status_code={response.status_code}")
            return True
        except Exception as e:
            log.exe_logger.error(f"offline_upload fail: {e}", exc_info=True)
        finally:
            for file in files:
                file[1][1].close()
        times += 1
        log.exe_logger.info(f"retry opendatas_offline_upload，times={times}")
        time.sleep(60)
    return False


def query_opendatas_task_info(task_id):
    record = requests.post(f'{OEPN_SERVER_URL}/task_list', verify=False)
    record_res = record.json()
    for record in record_res:
        if task_id == record['task_id']:
            return record
    return None


def query_opendatas_task_byname(task_name):
    record = requests.post(f'{OEPN_SERVER_URL}/task_list', verify=False)
    record_res = record.json()
    for record in record_res:
        if task_name == record['task_name']:
            return record
    return None


def opendatast_download_file(file_path_, save_path):
    # st.cache_data.clear()
    body = {'file_name': file_path_}
    with requests.post(url=f'{OEPN_SERVER_URL}/down_file', stream=True, data=body) as response:
        # 检查响应状态码
        if response.status_code == 200:
            # 获取文件总大小
            content_disposition = response.headers.get("Content-Disposition")
            total_size = int(response.headers.get("content-length", 0))

            # 打开本地文件以写入
            with open(save_path, "wb") as file:
                # 按块下载文件
                for chunk in response.iter_content(chunk_size=8192):  # 每次下载 8KB
                    if chunk:  # 过滤掉保持连接的新块
                        file.write(chunk)
                        # 可选：打印下载进度

            log.exe_logger.info(f"\n离线评测结果下载完成，保存为 {save_path}")
        else:
            log.exe_logger.error(f"下载失败，状态码：{response.status_code}")
            log.exe_logger.error("服务器返回的内容：")
            log.exe_logger.error(response.text)


def offline_download(task_id, parse_eval_result_path):
    try:
        records = requests.post(url=f'{SERVER_URL}/get_upload_records', verify=False).json()

        for record in records:
            if record['task_id'] == task_id:
                res_file_path = record['res_file_path']

        body = {"task_id": task_id, 'file_name': res_file_path}
        with requests.post(url=f'{SERVER_URL}/down_file', stream=True, params=body) as response:
            # 检查响应状态码
            if response.status_code == 200:
                # 获取文件总大小
                total_size = int(response.headers.get("content-length", 0))

                # 打开本地文件以写入
                with open(parse_eval_result_path, "wb") as file:
                    # 按块下载文件
                    for chunk in response.iter_content(chunk_size=8192):  # 每次下载 8KB
                        if chunk:  # 过滤掉保持连接的新块
                            file.write(chunk)
                            # 可选：打印下载进度

                log.exe_logger.error(f"\n离线评测结果下载完成，保存为 {parse_eval_result_path}")
            else:
                log.exe_logger.error(f"下载失败，状态码：{response.status_code}")
                log.exe_logger.error("服务器返回的内容：")
                log.exe_logger.error(response.text)
    except Exception as e:
        log.exe_logger.error(f"发生错误：{e}")


def get_evaluate_progress(task_id):
    params = {"task_id": task_id, "file_name": ''}
    percent_json = requests.post(url=f'{SERVER_URL}/get_evaluate_progress', params=params, verify=False).json()
    # {'infer_state': 'finish', 'judge_state': 'finish', 'infer_percent': '100', 'judge_percent': '100'}
    return percent_json


def offline_eval_compare(infer_path):
    current_time = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    params = {
        "task_id": current_time,
        "user_name": 'w00875255',
        "input_file_name": infer_path.split("/")[-1],
        "evaluate_params": json.dumps({
            "model_nums": '两个模型对比评测',
            "use_judge_model": "是",
            "special_template": '',
        }, ensure_ascii=False), }
    offline_eval_params(infer_path=infer_path, params=params)
    return current_time


def offline_eval_params(infer_path, params):
    with open(infer_path, "rb") as f:
        files = {"input_file": f}
        response = requests.post(f"{SERVER_URL}/run_nlp", params=params, files=files, verify=False)
    if response.status_code == 200:
        log.exe_logger.info("提交离线评测任务成功...")
