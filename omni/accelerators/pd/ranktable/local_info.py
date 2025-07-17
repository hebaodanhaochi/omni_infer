# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

import json
import os
from copy import deepcopy

from omni.accelerators.pd.ranktable.device import Server, Device, ServerGroup

LOCAL_RANK_TABLE_ENV = "RANK_TABLE_FILE_PATH"


class LocalInfo(ServerGroup):

    def __init__(self):
        self._rank_table_info = self.get_ranktable_dict()
        super().__init__(self._rank_table_info)

    @staticmethod
    def get_ranktable_dict():
        env_path = os.getenv(LOCAL_RANK_TABLE_ENV, None)
        if env_path is None:
            raise ValueError(
                f"Env `{LOCAL_RANK_TABLE_ENV}` is required for pd separate.")

        with open(env_path, 'r', encoding='utf-8') as f:
            rank_table = json.load(f)

        return rank_table
