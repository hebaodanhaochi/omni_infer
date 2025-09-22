"""
vLLM 故障监控服务器
提供一个轻量级HTTP服务器用于收集故障信息
"""


import logging
import threading
import time
import queue
import uvicorn

from datetime import datetime
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from vllm.logger import init_logger

from omni.adaptors.vllm.ha.common import (
    FaultStatics,
    FailureInfo,
    WorkerStatus,
)
from omni.adaptors.vllm.ha.ha_processor_for_dp import HAProcessor

logger = init_logger(__name__)

# 共享故障信息队列
FAULT_QUEUE = queue.Queue()
FAULT_STATICS = FaultStatics()
WORKER_STATUS = {}

# 高可用处理器实例
HA_PROCESSOR = None
# 全局变量， 存储engine对象引用
LLM_ENGINE = None
# 故障上报Server
SERVER_THREAD = None
PROCESSOR_THREAD = None

HA_MASTER_MSG = {}


def get_ha_msg():
    return HA_MASTER_MSG


def update_ha_msg(msg):
    HA_MASTER_MSG.update(msg)


def clear_ha_msg():
    HA_MASTER_MSG.clear()


# 创建FastAPI应用
app = FastAPI()


# 使用从共享模块导入的故障信息模型

@app.post('/failures')
async def report_failure(request: Request) -> JSONResponse:
    failure_data = await request.json()
    logger.info(f"receive worker failure report: {failure_data}")
    if failure_data is None or (failure_data is not None and not isinstance(failure_data, dict)):
        raise ValueError("failure_data should be dict")
    failure_info = FailureInfo.model_validate(failure_data)
    failure_info.timestamp = time.time()
    global FAULT_STATICS
    FAULT_STATICS.update_by_fault(failure_info)
    return JSONResponse({"status": "success"})


@app.post('/worker_status')
async def worker_status(request: Request) -> JSONResponse:
    status_data = await request.json()
    logger.info(f"receive worker status report: {status_data}")
    if status_data is None or (status_data is not None and not isinstance(status_data, dict)):
        raise ValueError("status_data should be dict")
    worker_info = WorkerStatus.model_validate(status_data)
    worker_info.timestamp = time.time()
    if worker_info.rank is None:
        raise ValueError("worker_info's rank should not be None")
    identity = str(worker_info.rank)
    WORKER_STATUS[identity] = worker_info
    return JSONResponse({"status": "success"})


@app.post('/report_worker_server_info')
async def report_worker_server_info(request: Request) -> JSONResponse:
    status_data = await request.json()
    logger.info(f"receive worker server info report: {status_data}")
    if status_data is None or (status_data is not None and not isinstance(status_data, dict)):
        raise ValueError("status_data should be dict")
    HA_PROCESSOR.worker_server_list.append(status_data["address"])
    return JSONResponse({"status": "success"})


@app.post('/health')
async def health() -> Response:
    """健康检查"""
    return Response(status_code=200)


def get_engine():
    """获取当前engine实例"""
    global LLM_ENGINE
    return LLM_ENGINE


def start_failure_server(port=4999):
    """启动故障监控服务器"""
    uvicorn.run(app, host="0.0.0.0", port=port)


def start_server(port=4999):
    """
    启动故障监控服务器的便捷函数

    Args:
        port (int, optional)；服务器端口，默认为4999
    """
    # 存储engine实列全局变量
    global HA_PROCESSOR, PROCESSOR_THREAD, FAULT_STATICS
    # 创建并启动高可用处理器
    HA_PROCESSOR = HAProcessor(FAULT_QUEUE, FAULT_STATICS, WORKER_STATUS)
    PROCESSOR_THREAD = HA_PROCESSOR.start()

    # 启动服务器线程
    global SERVER_THREAD
    SERVER_THREAD = threading.Thread(target=start_failure_server, args=(port,))
    SERVER_THREAD.daemon = True
    SERVER_THREAD.start()
    logger.info(f"success start ha server at port: {port}")