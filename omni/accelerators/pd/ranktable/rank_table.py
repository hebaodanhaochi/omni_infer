# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import enum
import json
import os
from copy import deepcopy
from datetime import datetime
import pytz

from omni.accelerators.pd.ranktable.device import ServerGroup, Server, Device

GLOBAL_RANK_TABLE_ENV = "GLOBAL_RANK_TABLE_FILE_PATH"


class GroupType(enum.Enum):
    PREFILL = "1"
    DECODE = "2"


GROUP_INDEX_TO_TYPE = {
    "1": GroupType.PREFILL,
    "2": GroupType.DECODE
}

GROUP_TYPE_TO_ROLE = {
    GroupType.PREFILL: "prefill",
    GroupType.DECODE: "decode"
}


class GlobalRankTable:
    def __init__(self):
        self.prefill_pod_num = int(os.getenv("PREFILL_POD_NUM", "1"))
        self.decode_pod_num = int(os.getenv("DECODE_POD_NUM", "1"))

        self._rank_table_info = self.get_ranktable_dict()
        self.group_dict = self.init_server_groups()

    @staticmethod
    def get_ranktable_dict():
        env_path = os.getenv(GLOBAL_RANK_TABLE_ENV, None)
        if env_path is None:
            raise ValueError(
                f"Env `{GLOBAL_RANK_TABLE_ENV}` is required for pd separate.")
        with open(env_path, 'r', encoding='utf-8') as f:
            rank_table = json.load(f)

        return rank_table

    @staticmethod
    def get_ranktable_dir():
        env_path = os.getenv(GLOBAL_RANK_TABLE_ENV, None)
        if env_path is None:
            raise ValueError(
                f"Env `{GLOBAL_RANK_TABLE_ENV}` is required for pd separate.")
        return os.path.dirname(env_path)

    def init_server_groups(self):
        # Obtain the original server_group_list information, merge device, and the sub-node not carries the IP.
        group_dict = {}
        cluster_id = 0
        for server_group in self._rank_table_info["server_group_list"]:
            group_id = int(server_group.get("group_id"))
            group_type = self.get_server_role(group_id)
            if group_type is None:
                raise ValueError("Unknown group id.")

            for server_info in server_group["server_list"]:
                for device_info in server_info["device"]:
                    device_info["cluster_id"] = cluster_id

                    cluster_id += 1
            group_dict.setdefault(group_id, ServerGroup(server_group))

        return group_dict

    def get_group_type_from_server(self, server: Server):
        for group_type, group in self.group_dict.items():
            if group.contains(server):
                return group_type
        raise ValueError(f"Server ip {server.server_ip} is not in the groups.")

    def get_server_role(self, group_id):
        if group_id < self.prefill_pod_num:
            return GROUP_TYPE_TO_ROLE[GroupType.PREFILL]
        if self.prefill_pod_num <= group_id < self.prefill_pod_num + self.decode_pod_num:
            return GROUP_TYPE_TO_ROLE[GroupType.DECODE]
        return None

    def find_group_by_local_info(self, local_info_group):
        for group in self.group_dict.values():
            if group == local_info_group:
                return group
        raise ValueError(f"Local info group {local_info_group} not found.")

    @property
    def prefill_group(self):
        group_id_start = 0
        group_id_end = self.prefill_pod_num
        prefill_group_list = [self.group_dict.get(i, None) for i in range(group_id_start, group_id_end)]
        return prefill_group_list

    @property
    def decode_group(self):
        group_id_start = self.prefill_pod_num
        group_id_end = self.prefill_pod_num + self.decode_pod_num
        decode_group_list = [self.group_dict.get(i, None) for i in range(group_id_start, group_id_end)]
        return decode_group_list
