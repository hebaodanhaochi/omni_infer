# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.

from enum import Enum, unique

@unique
class AscendDeviceType(Enum):
    ASCEND_A2 = "ascend_a2"
    ASCEND_A3 = "ascend_a3"

    @classmethod
    def from_str(cls, name: str):
        name = name.lower().replace("-", "_")
        for member in cls.__members__.values():
            if name == member.value:
                return member
        raise ValueError(f"Invalid device type: {name}")
        
class AscendDeviceConfig:
    _CONFIG_MAP = {
        AscendDeviceType.ASCEND_A2: {
            "attn_prefetch_size": 90000000, 
        },
        AscendDeviceType.ASCEND_A3: {
            "attn_prefetch_size": 96*1024*1024,
        }
    }

    @classmethod
    def check_device_name_type(cls, device_name):
        device_type = None
        if isinstance(device_name, str):
            device_type = AscendDeviceType.from_str(device_name)
        elif isinstance(device_name, AscendDeviceType):
            device_type = device_name
        else:
            raise TypeError("device_input must be DeviceType or string")
        
        return device_type
        
    @classmethod
    def get_config(cls, device_name, field_name: str):
        device_type = cls.check_device_name_type(device_name)
        
        config = cls._CONFIG_MAP.get(device_type, {})
        if field_name not in config:
            raise KeyError(f"field '{field_name}' in device '{device_type}' does not exist.")
        return config[field_name]
    