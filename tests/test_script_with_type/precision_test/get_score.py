# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import os
import sys
import glob
import pandas as pd

BASE = [
    ['AIME2024', 79.8],
    ['GPQA_DIAMOND', 71.5],
    ['HUMANEVAL', 95.1],
    ['MMLU_PRO', 84.0],
    ['SIMPLEQA', 30.1]
]

RESULTS = [
    ['AIME2024', 0, False],
    ['GPQA_DIAMOND', 0, False],
    ['HUMANEVAL', 0, False],
    ['MMLU_PRO', 0, False],
    ['SIMPLEQA', 0, False]
]

MMLU_PRO_SUBSET_CNT = {
    'mmlu_pro_computer_science': 410,
    'mmlu_pro_chemistry': 1132,
    'mmlu_pro_philosophy': 499,
    'mmlu_pro_health': 818,
    'mmlu_pro_history': 381,
    'mmlu_pro_physics': 1299,
    'mmlu_pro_biology': 717,
    'mmlu_pro_law': 1101,
    'mmlu_pro_psychology': 798,
    'mmlu_pro_math': 1351,
    'mmlu_pro_other': 924,
    'mmlu_pro_engineering': 969,
    'mmlu_pro_economics': 844,
    'mmlu_pro_business': 789
}

dir_name = os.path.dirname(__file__)
res_dir = os.path.join(dir_name, 'opendatas/output')
aime2024_res_dir = os.path.join(res_dir, 'aime2024_gen')
gpqa_diamond_res_dir = os.path.join(res_dir, 'gpqa_gen_diamond')
humaneval_res_dir = os.path.join(res_dir, 'humaneval_gen')
mmlu_pro_res_dir = os.path.join(res_dir, 'mmlu_pro_0shot')
simpleqa_res_dir = os.path.join(res_dir, 'simpleqa')
result_file = os.path.join(dir_name, 'precision_res.csv')

if __name__ == '__main__':
    if not os.path.exists(res_dir):
        with open(result_file, 'w', encoding='utf-8') as f:
            info = [x[0] + ',' + str(x[1]) + ',' + str(x[-1]) + '\n' for x in RESULTS]
            info[-1] = info[-1][:-1]
            f.writelines(info)
            sys.exit(0)

    # parse AIME2024
    aime2024_res_dir = os.path.join(aime2024_res_dir, sorted(os.listdir(aime2024_res_dir))[-1])
    csv_files = glob.glob(aime2024_res_dir + '/**/*.csv', recursive=True)
    if len(csv_files) != 1:
        RESULTS[0][-1] = False
    else:
        csv_file = csv_files[0]
        with open(csv_file, 'r', encoding='utf-8') as f:
            df = pd.read_csv(csv_file, encoding='utf-8')
        RESULTS[0][1] = float(df.iloc[0]['Customize'])
        print(f'AIME2024 score is:', float(df.iloc[0]['Customize']))
        if abs(float(df.iloc[0]['Customize']) - BASE[0][-1]) < 3.0:
            RESULTS[0][-1] = True
        else:
            RESULTS[0][-1] = False

    # parse GPQA_DIAMOND
    gpqa_diamond_res_dir = os.path.join(gpqa_diamond_res_dir, sorted(os.listdir(gpqa_diamond_res_dir))[-1])
    csv_files = glob.glob(gpqa_diamond_res_dir + '/**/*.csv', recursive=True)
    if len(csv_files) != 1:
        RESULTS[1][-1] = False
    else:
        csv_file = csv_files[0]
        with open(csv_file, 'r', encoding='utf-8') as f:
            df = pd.read_csv(csv_file, encoding='utf-8')
        RESULTS[1][1] = float(df.iloc[0]['Customize'])
        print(f'GPQA_DIAMOND score is:', float(df.iloc[0]['Customize']))
        if abs(float(df.iloc[0]['Customize']) - BASE[1][-1]) < 3.0:
            RESULTS[1][-1] = True
        else:
            RESULTS[1][-1] = False

    # parse HUMANEVAL
    humaneval_res_dir = os.path.join(humaneval_res_dir, sorted(os.listdir(humaneval_res_dir))[-1])
    csv_files = glob.glob(humaneval_res_dir + '/**/*.csv', recursive=True)
    if len(csv_files) != 1:
        RESULTS[2][-1] = False
    else:
        csv_file = csv_files[0]
        with open(csv_file, 'r', encoding='utf-8') as f:
            df = pd.read_csv(csv_file, encoding='utf-8')
        RESULTS[2][1] = float(df.iloc[0]['Customize'])
        print(f'HUMANEVAL score is:', float(df.iloc[0]['Customize']))
        if abs(float(df.iloc[0]['Customize']) - BASE[2][-1]) < 3.0:
            RESULTS[2][-1] = True
        else:
            RESULTS[2][-1] = False

    # parse MMLU_PRO
    mmlu_pro_res_dir = os.path.join(mmlu_pro_res_dir, sorted(os.listdir(mmlu_pro_res_dir))[-1])
    csv_files = glob.glob(mmlu_pro_res_dir + '/**/*.csv', recursive=True)
    if len(csv_files) != 1:
        RESULTS[3][-1] = False
    else:
        csv_file = csv_files[0]
        with open(csv_file, 'r', encoding='utf-8') as f:
            df = pd.read_csv(csv_file, encoding='utf-8')
        mmlu_pro_subset_score = {}
        for i in range(0, 14):
            mmlu_pro_subset_score[df.iloc[i]['dataset']] = float(df.iloc[i]['Customize'])
        mmlu_pro_score = 0.0
        for k, v in mmlu_pro_subset_score.items():
            mmlu_pro_score = mmlu_pro_score + mmlu_pro_subset_score[k] * MMLU_PRO_SUBSET_CNT[k]
        mmlu_pro_score = mmlu_pro_score / sum([v for v in MMLU_PRO_SUBSET_CNT.values()])
        RESULTS[3][1] = mmlu_pro_score
        print(f'MMLU_PRO score is:', mmlu_pro_score)
        if abs(mmlu_pro_score - BASE[3][-1]) < 3.0:
            RESULTS[3][-1] = True
        else:
            RESULTS[3][-1] = False

    # parse SIMPLEQA
    simpleqa_res_dir = os.path.join(simpleqa_res_dir, sorted(os.listdir(simpleqa_res_dir))[-1])
    csv_files = glob.glob(simpleqa_res_dir + '/**/*.csv', recursive=True)
    if len(csv_files) != 1:
        RESULTS[4][-1] = False
    else:
        csv_file = csv_files[0]
        with open(csv_file, 'r', encoding='utf-8') as f:
            df = pd.read_csv(csv_file, encoding='utf-8')
        RESULTS[4][1] = float(df.iloc[1]['Customize']) * 100
        print(f'SIMPLEQA score is:', float(df.iloc[1]['Customize']) * 100)
        if abs(float(df.iloc[0]['Customize']) - BASE[4][-1]) < 3.0:
            RESULTS[4][-1] = True
        else:
            RESULTS[4][-1] = False

    with open(result_file, 'w', encoding='utf-8') as f:
        info = [x[0] + ',' + str(x[1]) + ',' + str(x[-1]) + '\n' for x in RESULTS]
        info[-1] = info[-1][:-1]
        f.writelines(info)
