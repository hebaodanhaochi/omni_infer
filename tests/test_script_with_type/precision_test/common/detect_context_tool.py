# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

# -*- coding: utf-8 -*-
import re
import sys

import chardet
import jieba
from collections import Counter, defaultdict

import langdetect
from opencc import OpenCC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def is_abnormal_char(char):
    """
    判断字符是否为异常字符。
    异常字符定义：非汉字、字母、数字。
    """
    # 合法字符的正则表达式模式（包含汉字、字母、数字）
    pattern = re.compile(
        r'^[\u4e00-\u9fffA-Za-z0-9\s]+$'
    )
    return not pattern.match(char)


def detect_abnormal_sequences(text, sequntial_length=5):
    """
    统计连续5个异常字符的情况。
    :param text: 输入字符串
    :return: 异常情况的总数
    """
    abnormal_count = 0  # 当前连续异常字符计数
    total_abnormal = 0  # 总异常情况计数
    abnormal_strs = set()
    current_abnormal_str = []
    for char in text:
        if is_abnormal_char(char):
            abnormal_count += 1
            current_abnormal_str.append(char)
            # 当连续5个异常字符时，记录一次异常并重置计数器
            if abnormal_count == sequntial_length:
                total_abnormal += 1
                abnormal_count = 0  # 重置计数器，继续统计后续的连续异常字符
                abnormal_strs.add("".join(current_abnormal_str))
                current_abnormal_str = []
        else:
            abnormal_count = 0  # 遇到正常字符，重置计数器
            current_abnormal_str = []

    return abnormal_strs


def detect_duplicate_chunks(text, chunk_size=20, threshold=0.9, min_occurrences=5):
    """
    检测长文本中的重复内容块。
    :param text: 输入文本
    :param chunk_size: 每个块的大小（字符数）
    :param threshold: 相似度阈值（0-1）
    :return: 重复内容对列表，包含起始位置、相似度和内容
    """
    if len(text) <= 100:
        # 小文本不做重复检测
        return ""
    chunks = [text[i:i + chunk_size] for i in range(0, len(text), chunk_size)]
    n = len(chunks)
    duplicates = []

    # 使用TF-IDF向量化
    vectorizer = TfidfVectorizer(stop_words=None)
    tfidf_matrix = vectorizer.fit_transform(chunks)

    # 计算所有块之间的相似度矩阵
    similarity_matrix = cosine_similarity(tfidf_matrix)

    duplicates_value = {}
    for v in chunks:
        duplicates_value[v] = 0

    # 遍历所有块对，记录相似度超过阈值的对
    for i in range(n):
        for j in range(i + 1, n):
            if similarity_matrix[i][j] >= threshold:
                duplicates.append({
                    "start1": i * chunk_size,
                    "start2": j * chunk_size,
                    "similarity": similarity_matrix[i][j],
                    "chunk1": chunks[i],
                    "chunk2": chunks[j]
                })
                duplicates_value[chunks[i]] += 1

    resp_duplicates = []
    for key in duplicates_value:
        if duplicates_value[key] > min_occurrences:
            resp_duplicates.append(key)
    return resp_duplicates


def detect_word_language(word):
    try:
        lang = langdetect.detect(word)
        if lang == 'zh-cn' or lang == 'zh-tw':
            return "Chinese"
        elif lang == 'en':
            return "English"
        else:
            return "Other"
    except:
        return "Unknown"


def detect_language_ratio(text, min_ratio=0.1, max_ratio=0.3):
    text = re.sub(r"[0-9{}\[\]()/=.\\\-%*]", "", text)
    # 定义正则表达式匹配中文和英文
    zh_pattern = re.compile(r'[\u4e00-\u9fa5]')  # 汉字
    en_pattern = re.compile(r'[a-zA-Z]')  # 英文

    # 统计字符数量
    zh_count = len(zh_pattern.findall(text))
    en_count = len(en_pattern.findall(text))
    total = zh_count + en_count

    if total == 0:
        return {
            "status": "无效文本",
            "message": "文本中无中文或英文字符"
        }

    # 计算比例（中文占比）
    zh_ratio = zh_count / total
    en_ratio = en_count / total

    # 判断是否在阈值范围内
    if min_ratio <= zh_ratio <= max_ratio or min_ratio <= en_ratio <= max_ratio:
        print(text)
        return zh_ratio, en_ratio
    return 0, 0


def detect_simplified_traditional_mix(text):
    """检测简繁混杂：检查文本中同时存在简体和繁体字"""
    cc = OpenCC('t2s')  # 繁体转简体
    simplified = cc.convert(text)
    cc2 = OpenCC('s2t')  # 简体转繁体
    traditional = cc2.convert(text)
    # 若原文与简体/繁体转换后的文本均不同，则说明存在简繁混杂
    return simplified != text and traditional != text


def remove_str_symbol(text):
    # 使用正则表达式剔除 {} * $
    cleaned_text = re.sub(r"[{}\[\]()*]", "", text)
    return cleaned_text


def detect_truncate(text):
    # 检测是否存在截断
    if text.startswith("内容截断："):
        return True


def ends_with_ten_newlines(s):
    # 正则表达式模式匹配以10个换行符结尾的字符串
    pattern = r'\n{10}$'
    match = re.search(pattern, s)
    return bool(match)


def detect_text(text):
    if text is None or len(text) <= 10:
        return ""
    try:
        if ends_with_ten_newlines(text):
            return "内容换行截断"
        text = remove_str_symbol(text)
        result = ""
        # 1. 超长截断
        truncate_flag = detect_truncate(text)
        if truncate_flag:
            result = "内容存在截断、"

        # 2. 乱码检测
        garbled_strs = detect_abnormal_sequences(text)
        if len(garbled_strs) >= 3:
            return f"{result}乱码，乱码个数：{len(garbled_strs)}, 乱码内容：{garbled_strs}"

        # 3. 重复检测
        text = re.sub(r"[\n]", "", text)
        repeated_words = detect_duplicate_chunks(text)
        if len(repeated_words) > 5:
            return f"{result}重复：{repeated_words}"

        # 4. 繁体字检测
        if detect_simplified_traditional_mix(text):
            return f"{result}简繁混杂"
    except Exception as e:
        print(f"检测失败：{text},Exception is {e}")
        return "检测失败"
    return result


if __name__ == '__main__':
    text = ''''''
    de = detect_text(text)
    print(de)
