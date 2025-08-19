# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import argparse
import multiprocessing
import os
import time
from datetime import datetime
from pathlib import Path
from queue import Queue

import common.common_tool
from common.eval_platform_tool import opendatas_offline_upload, opendatast_download_file, \
    query_opendatas_task_info, opendatas_retry_eval, opedatas_create_task, opendatas_stop_eval
from common.offline_tool import merge_file, delete_tmp_files, parse_opencompass_result
from opendatas.utils.infer_tool import deal_datas
import log

# 数据集任务信息
DATASET_TASKS_INFO = [
    {"name": 'aime2024_gen', 'threads_per_file': 30,
     "dataset_version": 'aime2024_gen'},
    {"name": "gpqa_gen_diamond", 'threads_per_file': 198,
     "dataset_version": 'gpqa_gen'},
    {"name": "math_prm800k_500", 'threads_per_file': 50,
     "dataset_version": 'math_prm800k_500_llmverify_gen_6ff468'},
    {"name": "ceval_zero_shot_gen", 'threads_per_file': 1,
     "dataset_version": 'ceval_zero_shot_gen_llmverify_bd40ef'},
    {"name": "mmlu", 'threads_per_file': 3,
     "dataset_version": 'mmlu_gen'},
    {"name": "mmlu_pro", 'threads_per_file': 80,
     "dataset_version": 'mmlu_pro_gen'},
    {"name": "mmlu_pro_0shot", 'threads_per_file': 300,
     "dataset_version": 'mmlu_pro_0shot_cot_gen_08c1de'},
     {"name": "simpleqa", 'threads_per_file': 800,
     "dataset_version": 'simpleqa_gen'},
    {"name": "humaneval_gen", 'threads_per_file': 163,
     "dataset_version": 'humaneval_gen'},
    {"name": "gsm8k_gen", 'threads_per_file': 60,
     "dataset_version": 'gsm8k_gen'},
    {"name": "cluewsc", 'threads_per_file': 50,
     "dataset_version": 'FewCLUE_cluewsc_gen'},
    {"name": "livecodebench", 'threads_per_file': 50,
     "dataset_version": 'livecodebench_gen_a4f90b_20240801_20250101'},
    {"name": "arenahard", 'threads_per_file': 1,
     "dataset_version": 'ArenaHard'},  # 未适配完成

]
# 每日构建数据集
DAILY_BUILD_TASKS = ['aime2024_gen', 'cluewsc']
# 全量构建数据集
ALL_BUILD_TASKS = []
# 获取opendatas 路径
opendatas_absolute_path = os.path.abspath('.') + '/opendatas'


# 执行推理任务
def process_infer_task(servers_status_list, index, dataset_task, body, output_prefix):
    log.summary_logger.info(f"数据集：{dataset_task}，启动结果推理")
    out_folder = datetime.now().strftime('%Y-%m-%d-%H-%M')
    if output_prefix:
        out_folder = f'{output_prefix}_{out_folder}'

    for item in DATASET_TASKS_INFO:
        if dataset_task == item['name']:
            threads_per_file = item['threads_per_file']
            dataset_version = item['dataset_version']
            break
    deal_datas(threads_per_file, dataset_task, out_folder, [servers_status_list[index]['url']], body)
    swp_value = servers_status_list[index]
    swp_value['status'] = 'idle'
    servers_status_list[index] = swp_value
    log.summary_logger.info(f"数据集：{dataset_task}，已完成结果推理\n")

    # 推理结果文件合并
    merge_file(
        f'{opendatas_absolute_path}/datasets/{dataset_task}/predictions/Customize',
        f'{opendatas_absolute_path}/output/{dataset_task}/{out_folder}')

    # 创建任务
    auto_task_name = f'autotest_196_6'
    offline_task_id = opedatas_create_task('1', dataset_version, auto_task_name)
    log.exe_logger.info(f"数据集{dataset_task},offline_task_id = {offline_task_id}")
    opendatas_stop_eval(offline_task_id)
    # 任务创建完成后停止任务，重新上传评测
    while True:
        time.sleep(30)
        recode = query_opendatas_task_info(offline_task_id)
        if recode is None:
            log.exe_logger.info(f"数据集{dataset_task}评估失败，状态为 None")
            return
        state = recode['state']
        if state == 'stoped' or state == 'done':
            break
    # 上传评测结果
    log.exe_logger.info(f"数据集{dataset_task},offline_task_id = {offline_task_id},启动上传")
    opendatas_offline_upload(offline_task_id,
                             f'{opendatas_absolute_path}/output/{dataset_task}/{out_folder}/merge')

    # 进行评测
    opendatas_retry_eval(offline_task_id)

    # 等待任务执行完成
    while True:
        time.sleep(30)
        recode = query_opendatas_task_info(offline_task_id)
        if recode is None:
            log.exe_logger.error(f"数据集{dataset_task}评估失败，状态为 None")
            return
        state = recode['state']
        if state == 'done':
            break
        elif state == 'evaling':
            log.exe_logger.info(f'数据集{dataset_task}正在评估中...')
        else:
            log.exe_logger.error(f'数据集{dataset_task}评估失败，状态为 {state}')
            return

    # 下载评测结果
    download_file = recode['prompt_file_path']
    output_eval_result_name = download_file.split('/')[-1]
    output_eval_result = f'{opendatas_absolute_path}/output/{dataset_task}/{out_folder}/merge/{output_eval_result_name}.zip'
    opendatast_download_file(download_file, output_eval_result)
    log.summary_logger.info(f"数据集：{dataset_task}，已完成结果评测")

    # 删除生成的临时文件
    # 删除任务
    delete_tmp_files(f'{opendatas_absolute_path}/output/{dataset_task}/{out_folder}')

    # 解析评测结果
    parse_opencompass_result(output_eval_result, dataset_task, out_folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="开源数据集评测任务")
    parser.add_argument("-f", "--flag", type=str, default="", help="生成结果添加前缀，区分不同人测试结果")
    args = parser.parse_args()
    # 读取配置信息
    start_configs = common.common_tool.read_json_file(Path(opendatas_absolute_path).parent / "start_config.json")
    exe_dataset = start_configs['opendatas']

    server_urls = start_configs['infer_url']
    body = start_configs['infer_body']
    log.summary_logger.info("======================启动开源数据集评测=========================")
    log.summary_logger.info(f"测试数据集：{exe_dataset}")

    dataset_tasks = []
    for task in exe_dataset:
        for task_info in DATASET_TASKS_INFO:
            if task_info["name"] == task:
                dataset_tasks.append(task_info)

    manager = multiprocessing.Manager()
    servers_status_list = []
    for i in range(len(server_urls)):
        servers_status_list.append({
            'status': 'idle',
            'url': server_urls[i]
        })
    share_servers_status_list = manager.list(servers_status_list)
    ## 推理执行过程
    process_set = []
    infer_queue = Queue()
    for task in dataset_tasks:
        infer_queue.put(task["name"])
    while not infer_queue.empty():
        index = -1
        for i in range(len(share_servers_status_list)):
            if share_servers_status_list[i]['status'] == 'idle':
                index = i
                break
        if index == -1:
            time.sleep(1 * 5)
        else:
            # 提取新任务
            dataset_task = infer_queue.get()
            swp_value = share_servers_status_list[index]
            swp_value['status'] = 'used'
            share_servers_status_list[index] = swp_value
            process = multiprocessing.Process(target=process_infer_task, name=dataset_task,
                                              args=(share_servers_status_list, index, dataset_task, body, args.flag))
            # 启动子进程
            process_set.append(process)
            process.start()

    for p in process_set:
        p.join()

    # 手动清理 Manager
    manager.shutdown()
    log.summary_logger.info("===========================已全部完成=============================")
