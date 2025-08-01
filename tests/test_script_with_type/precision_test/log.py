# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

# -*- coding: utf-8 -*-
import logging
import multiprocessing
import os

# 获取当前脚本的完整路径
from logging.handlers import RotatingFileHandler

script_path = os.path.abspath(__file__)
# 获取当前脚本所在的目录
script_directory = os.path.dirname(script_path)
if not os.path.exists(f'{script_directory}/logs'):
    # 如果不存在，则新建目录
    os.makedirs(f'{script_directory}/logs')


exe_logger = logging.getLogger('exe_logger')
exe_logger.setLevel(logging.INFO)

# 创建处理器（handler）
console_handler = logging.StreamHandler()
file_handler = RotatingFileHandler(f'{script_directory}/logs/exe_logger_{multiprocessing.current_process().name}.log',
                                   maxBytes=5 * 1024 * 1024, backupCount=5, mode='a', encoding='utf-8')

# 设置处理器级别
console_handler.setLevel(logging.DEBUG)
file_handler.setLevel(logging.DEBUG)

# 创建格式化器（formatter）并将其添加到处理器
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
file_handler.setFormatter(formatter)

# 将处理器添加到记录器
exe_logger.addHandler(console_handler)
exe_logger.addHandler(file_handler)

summary_logger = logging.getLogger('summary_logger')
summary_logger.setLevel(logging.INFO)

# 创建处理器（handler）
summary_console_handler = logging.StreamHandler()
summary_file_handler = RotatingFileHandler(
    f'{script_directory}/logs/summary_logger_{multiprocessing.current_process().name}.log', maxBytes=5 * 1024 * 1024,
    backupCount=5, mode='a',
    encoding='utf-8')

# 设置处理器级别
summary_console_handler.setLevel(logging.DEBUG)
summary_file_handler.setLevel(logging.DEBUG)

# 创建格式化器（formatter）并将其添加到处理器
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
summary_console_handler.setFormatter(formatter)
summary_file_handler.setFormatter(formatter)

# 将处理器添加到记录器
summary_logger.addHandler(summary_console_handler)
summary_logger.addHandler(summary_file_handler)
