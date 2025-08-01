# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from pathlib import Path

from common.common_tool import read_json_file


def count_filesdata(dir):
    # 检查目录是否存在
    path = Path(dir)
    if not path.exists():
        print("目录不存在.")
        return

    files_count = 0
    # 遍历目录中的所有文件和子目录
    print(f"遍历的目录是{dir}")
    for item in path.iterdir():
        if item.is_file() and item.name.endswith('.json'):
            json_datas = read_json_file(item)
            data_len = len(json_datas)
            files_count += 1
            print(f"文件：{item.name}，数量个数：{data_len}")
    print(f"总文件数据：{files_count}")
