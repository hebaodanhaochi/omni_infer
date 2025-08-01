# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

# -*- coding: utf-8 -*-
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from opendatas.models import my_model
from opendatas.utils.opencompass_utils import run_infer_one, exclude_run_subsets


def deal_datas(threads_per_file, dataset_name, out_folder, urls, body):
    """
        数据集推理结果获取

        参数:
        threads_per_file (int): 每个文件的线程数（文件较多时，建议使用1并发）
        dataset_name (str): 数据集名称，对应datasets中的一个文件名
        out_folder (str): 输出文件夹路径，根目录在ouput
        urls (list): 服务URL列表
        """
    output_folder_path = Path(f'opendatas/output/{dataset_name}/{out_folder}')
    output_folder_path.mkdir(parents=True, exist_ok=True)
    output_path = output_folder_path.resolve()
    dataset_folder = f'opendatas/datasets/{dataset_name}/predictions/Customize/'
    file_set = exclude_run_subsets(dataset_folder, output_path)
    threads = []
    urls_len = len(urls)

    with ThreadPoolExecutor(max_workers=100) as executor:
        for file_path in file_set:
            with open(f'opendatas/datasets/{dataset_name}/predictions/Customize/{file_path}', 'r', encoding='utf-8') as file:
                file_datas = json.loads(file.read())
                datas_len = len(file_datas)
                sub_datas_len = datas_len // threads_per_file
                for j in range(0, datas_len, sub_datas_len):
                    future = executor.submit(run_infer_one, output_path, dataset_name, file_path, my_model, j,
                                             j + sub_datas_len,
                                             urls[random.randint(0, urls_len - 1)],body)
                    threads.append(future)
        for result in threads:
            result.result()



