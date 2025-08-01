# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import json
import os
import random
import shutil
import zipfile
from pathlib import Path

import openpyxl
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

def shuffle_string(s):
    char_list = list(s)
    # 打乱列表中元素的顺序
    random.shuffle(char_list)
    # 将列表重新组合成字符串并返回
    return ''.join(char_list)


def read_json_file(file_path):
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            datas = json.load(file)
    except FileNotFoundError:
        print(f"The file {file_path} does not exist.")
    except json.JSONDecodeError:
        print(f"The file {file_path} is not a valid JSON file.")
    except Exception as e:
        print(f"An error occurred: {str(e)}")
    return datas


def str_to_json(s):
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        print(f"Failed to str_to_json: {s}")
        return None


def write2excel(output_path, datas, sheet_name, headers=None, start_row=1, start_col=1):
    '''

    :param output_path:
    :param datas: [[1,2,3],[4,5,6]]
    :param sheet_name:
    :param headers: 可以为空
    :param start_row:
    :param start_col:
    :return:
    '''
    if output_path and os.path.exists(output_path):
        wb = openpyxl.load_workbook(output_path)
    else:
        wb = openpyxl.Workbook()

    # 获取或创建工作表
    if sheet_name not in wb.sheetnames:
        ws = wb.create_sheet(sheet_name, 0)
    else:
        ws = wb[sheet_name]

    # 写入表头
    if headers:
        for col_idx, header in enumerate(headers, start=start_col):
            ws.cell(row=start_row, column=col_idx, value=header)

        start_row += 1
    # 写入数据
    for row_idx, row_data in enumerate(datas, start=start_row):
        for col_idx, cell_value in enumerate(row_data, start=start_col):
            if type(cell_value) == str:
                cell_value = ILLEGAL_CHARACTERS_RE.sub('', cell_value)
            ws.cell(row=row_idx, column=col_idx, value=cell_value)

    wb.save(output_path)
    wb.close()


def read_excel(input_path, sheet_name, start_row=1, end_row=0):
    '''
    :param input_path:
    :param sheet_name:
    :param start_row:
    :param end_row:
    :return: [[1,2,3],[4,5,6]]
    '''
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"文件 {input_path} 不存在！")
    wb = openpyxl.load_workbook(input_path, data_only=True)  # data_only=True 读取公式计算后的值
    ws = wb[sheet_name]

    datas=[]
    end_row = ws.max_row if end_row==0 else end_row
    for row_idx in range(start_row, end_row + 1):
        row_data = [cell.value for cell in ws[row_idx]]
        # 返回列表格式
        datas.append(row_data)
    wb.close()
    return datas

def get_excel_max_row(input_path, sheet_name):
    if not os.path.exists(input_path):
        return 0
    wb = openpyxl.load_workbook(input_path, data_only=True)  # data_only=True 读取公式计算后的值
    sheet  = wb[sheet_name]
    max_row = sheet.max_row
    wb.close()
    return max_row

def repeat_data(file):
    data = read_json_file(file)
    size = len(data)
    expend_data = {}
    for i in range(150):
        # print(i%30)
        expend_data[f"{i}"] = data[f'{i % size}']

    with open("data.json", "w", encoding="utf-8") as file:
        json.dump(expend_data, file, ensure_ascii=False, indent=4)

def list_files(directory):
    file_list = []  # 创建一个空列表，用于存储文件路径

    # 遍历指定目录下的所有内容
    for item in os.listdir(directory):
        # 获取完整路径
        full_path = os.path.join(directory, item)

        # 判断是否为文件夹
        if os.path.isdir(full_path):
            # 如果是文件夹，则递归调用自身，并将结果扩展到当前列表
            file_list.extend(list_files(full_path))
        else:
            # 如果是文件，则将文件路径添加到列表中
            file_list.append(full_path)

    return file_list  # 返回文件路径列表


def unzip_file(zip_path, extract_to):
    # 检查文件是否存在
    if not os.path.exists(zip_path):
        print(f"错误：ZIP 文件 {zip_path} 不存在！")
        return

    # 确保目标目录存在
    tmp_save='.'
    os.makedirs(tmp_save, exist_ok=True)

    # 打开 ZIP 文件并解压
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(tmp_save)

    unzip_dir = Path(zip_path).stem
    extract_to_file  = Path(extract_to) / unzip_dir
    if extract_to_file.exists():
        print(f"目标路径 {extract_to_file} 已存在，跳过移动操作。")
    else:
        shutil.move(unzip_dir, extract_to)
