# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import copy
import glob
import json
from pathlib import Path
import pandas as pd
import openpyxl
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE

import os

from common.common_tool import list_files, read_json_file, read_excel, write2excel, unzip_file, get_excel_max_row
from common.detect_context_tool import detect_text

def convert_opencompass_context_to_excel(folder_path, question_type=None, output_file=""):
    '''
    将opencompass生成结果转换为excel
    :param folder_path: 开源数据集结果地址
    :param question_type: 开源数据集题目类型，选择题填写：单选项；
    :return:
    '''
    input_workbook = openpyxl.Workbook()
    input_sheet = input_workbook.create_sheet("Sheet", 0)
    row_index = 2

    total_datas = []
    f_list = list_files(folder_path)
    for path in f_list:
        # if 'merge' in path:
        with open(path, 'r', encoding='utf-8') as file:
            datas = json.load(file)  # 解析JSON内容
            total_datas.append(datas)
    input_sheet.cell(row=1, column=1, value='题目类型')
    input_sheet.cell(row=1, column=2, value='问题')
    input_sheet.cell(row=1, column=3, value='参考回复')
    input_sheet.cell(row=1, column=4, value='正确性判定类型')
    input_sheet.cell(row=1, column=5, value='正确性校验内容')
    input_sheet.cell(row=1, column=6, value='模型1结果')
    for datas in total_datas:
        for k, v in datas.items():
            input_sheet.cell(row=row_index, column=1, value='ceval')
            origin_prompt = ILLEGAL_CHARACTERS_RE.sub('', v['origin_prompt'])
            input_sheet.cell(row=row_index, column=2, value=origin_prompt)
            input_sheet.cell(row=row_index, column=3, value=v['gold'])
            input_sheet.cell(row=row_index, column=4, value=question_type)
            input_sheet.cell(row=row_index, column=5, value=v['gold'])
            prediction = ILLEGAL_CHARACTERS_RE.sub('', v['prediction'])
            input_sheet.cell(row=row_index, column=6, value=prediction)
            row_index += 1
    input_workbook.save(output_file)
    input_workbook.close()


def merge_file(orignal_folder, result_path):
    merge_folder_path = Path(f'{result_path}/merge')
    if not merge_folder_path.exists():
        merge_folder_path.mkdir(parents=True, exist_ok=True)
    orignal_folder_list = os.listdir(orignal_folder)
    result_folder_list = os.listdir(result_path)
    for f_o in orignal_folder_list:
        deal_flag = False
        datas = {}
        for r_file in result_folder_list:
            if f_o in r_file:
                deal_flag = True
                with open(f'{result_path}/{r_file}', 'r', encoding='utf-8') as file:
                    sub_data = json.load(file)
                    for key, value in sub_data.items():
                        prediction = value['prediction']
                        if prediction != '获取prompt' and prediction != 'out_of_scope':
                            datas[key] = value
        if not deal_flag:
            print(f"文件结果不存在：{f_o}")
        with open(f'{result_path}/merge/{f_o}', "w", encoding="utf-8") as file:
            json.dump(datas, file, indent=4, ensure_ascii=False)


def delete_tmp_files(folder_path):
    pattern = os.path.join(folder_path, "tmp_*")
    # 使用 glob 查找所有匹配的文件
    tmp_files = glob.glob(pattern)

    # 遍历并删除文件
    for file_path in tmp_files:
        if os.path.isfile(file_path):  # 确保是文件而不是目录
            try:
                os.remove(file_path)
                print(f"Deleted: {file_path}")
            except Exception as e:
                print(f"Failed to delete {file_path}: {e}")


def simpe_check_result(file_path):
    datas = read_json_file(file_path)
    count = 0
    total_count = 0
    for k, v in datas.items():
        total_count += 1
        prediction = v['prediction'][-15:].replace('\n', '')
        if v['gold'] not in prediction:
            count += 1
            print(f'id={k},glod={v["gold"]},predict={prediction}')
            print("---" * 30)
    print(f"错误个数：{count}，{1 - count / total_count}")


def batch_detect_opencompass_context(folder_path, output_file_path=None):
    json_files = list_files(folder_path)
    detect_count = 1
    detect_result = []
    for file in json_files:
        if file.endswith('.json'):
            datas = read_json_file(file)
            for key in datas:
                text_res = detect_text(datas[key]['prediction'])
                if text_res:
                    item_result = {}
                    item_result['item'] = datas[key]['prediction']
                    item_result['detect'] = text_res
                    item_result['file'] = Path(file).name
                    print(f"文件{item_result['file']}，key={key},检测发现：{text_res}")
                    detect_count += 1
                    detect_result.append(item_result)
    with open(output_file_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps(detect_result, ensure_ascii=False))


def batch_detect_excel_context(input_file_path, sheet_name, context_index, output_file_path=None):
    '''
    批量检测乱码问题
    :param input_file_path: excel文件地址，
    :param sheet_name: 输入sheet名
    :param context_index: 生成内容的列号
    :param output_file_path: 输出文件地址
    :return:
    '''
    datas = read_excel(input_file_path, sheet_name)
    res_datas = copy.deepcopy(datas)
    for i in range(len(datas)):
        text_res = detect_text(datas[i][context_index])
        res_datas[i].append(text_res)

    write2excel(output_file_path, res_datas, "Sheet", headers=None, start_row=1, start_col=1)


def parse_opencompass_result(file_path, dataset, suffix):
    result_zip_folder_name = (Path(file_path).name).split('.')[0]
    results_path = f'{Path(file_path).parent}/{result_zip_folder_name}/predictions/Customize'
    unzip_file(file_path, Path(file_path).parent)

    ## 将推理目录数据转为excel
    json_files = list_files(results_path)
    detect_excep_count = 1
    analysis_headers = ['key', 'origin_prompt', 'prediction', 'gold', 'file', 'eval', 'detect_text', 'exec_times']
    analysis_file = f'{Path(file_path).parent}/analysis_{suffix}.xlsx'
    write2excel(analysis_file, [], "Sheet", headers=analysis_headers, start_row=1, start_col=1)
    for file in json_files:
        if file.endswith('.json'):
            detect_results = []
            file_name = Path(file).name
            results_file_path = Path(file).parent.parent.parent.joinpath(f'results/Customize/{file_name}')
            results_datas = read_json_file(results_file_path)
            predicts_datas = read_json_file(file)
            for key in predicts_datas:
                eval_result = extract_opencompass_results_bykey(results_datas, key, dataset)
                item_result = []
                item_result.append(key)
                item_result.append(predicts_datas[key]['origin_prompt'])
                item_result.append(predicts_datas[key]['prediction'])
                item_result.append(predicts_datas[key]['gold'])
                item_result.append(Path(file).name)
                item_result.append(eval_result)
                if not eval_result:
                    text_res = detect_text(predicts_datas[key]['prediction'])
                    item_result.append(text_res)
                    # print(f"文件{item_result['file']}，key={key},检测发现：{text_res}")
                    detect_excep_count += 1
                else:
                    item_result.append('')
                item_result.append(predicts_datas[key]['exec_times'])
                detect_results.append(item_result)
            max_row = get_excel_max_row(analysis_file, "Sheet")
            detect_results = sorted(detect_results, key=lambda x: int(x[0]))
            write2excel(analysis_file, detect_results, "Sheet", headers=None, start_row=max_row + 1,
                        start_col=1)
    cal_request_failed_rate(file_path, dataset, suffix)


def cal_request_failed_rate(file_path, dataset, suffix):
    analysis_file = f'{Path(file_path).parent}/analysis_{suffix}.xlsx'
    case_num = get_excel_max_row(analysis_file, "Sheet") - 1
    df = pd.read_excel(analysis_file)
    total_exec_times = df['exec_times'].sum()
    request_failed = total_exec_times - case_num
    print(f'dataset:{dataset}, failed_case_num:{request_failed}, request failed rate:{request_failed}/{case_num}')


def extract_opencompass_results_bykey(results_datas, key, dataset):
    '''每个数据集都有不同处理逻辑'''
    try:
        details = results_datas['details']
        if dataset in ['cluewsc']:
            return details[key]['predictions'] == details[key]['references']

        if dataset in ['gpqa_gen_diamond', 'aime2024_gen', 'gsm8k_gen']:
            return details[key]['correct'][0]

        if dataset in ['livecodebench']:
            return details[0][key][0] == 100

        if dataset in ['math_prm800k_500', 'ceval_zero_shot_gen']:
            for detail in details:
                if detail['example_abbr'].endswith(key):
                    return detail['prediction'][0] == 'A'
        if dataset in ['humaneval_gen']:
            for detail in details:
                if detail['example_abbr'].endswith(key):
                    return detail['passed'][0]
        if dataset in ['mmlu']:
            for detail in details:
                if detail['example_abbr'].endswith(key):
                    return detail['is_correct'][0]
    except Exception as e:
        print(f"extract_opencompass_results_bykey fail: {e}")
    return None
