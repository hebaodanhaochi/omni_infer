"""
vLLM worker 服务器
提供一个轻量级HTTP服务器用于接收中心指令
"""


import logging
import threading
import time
import uvicorn
import requests
import os

from datetime import datetime
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from vllm.logger import init_logger

from tools.scripts.run_offline_multimodal import start_time

logger = init_logger(__name__)


use_ha: bool = os.environ.get("USE_HA", "0") == "1"
ha_server_ip = os.environ.get("HA_SERVER_IP", "")
ha_port: int = int(os.environ.get("HA_PORT", "4999"))

# actor
CLS = None
# 卡rank
RANK = None
# 接受指令server线程
SERVER_THREAD = None
# worker server 的访问地址
WORKER_ADDRESS = None

# 创建FastAPI应用
app = FastAPI()


@app.post('/update_ha_cmd')
async def update_ha_cmd(request: Request) -> JSONResponse:
    data = await request.json()
    logger.info(f"rank:{RANK} receive update_ha_cmd report: {data}")
    if data is None or (data is not None and not isinstance(data, dict)):
        raise ValueError("data should be dict")
    start_time = time.time()
    from omni.adaptors.vllm.ha import ha_monitor
    cmd = data.get("cmd")
    ha_monitor.HA_CMD = cmd
    ha_monitor.RUN_OPT = data.get("opt")
    ha_monitor.KEEP_RUN_EVENT.set()
    logger.info(f"local_rank={RANK}, finish update_ha_cmd to {cmd}, time_used: {time.time() - start_time}")
    return JSONResponse({"status": f"success, rank:{RANK}"})


@app.post('/stop_device')
async def stop_device(request: Request) -> JSONResponse:
    start_time = time.time()
    CLS.stop_device()
    logger.info(f"local_rank={RANK}, finish update_ha_cmd to {cmd}, time_used: {time.time() - start_time}")
    return JSONResponse({"status": f"stop_device, rank:{RANK}"})


def _start_worker_server(port):
    """启动故障监控服务器"""
    uvicorn.run(app, host="0.0.0.0", port=port)


def start_server(cls):
    global CLS
    CLS = cls
    rank = getattr(cls, "local_rank")

    # 通知刷新IP端口号
    from vllm import utils
    server_ip = utils.get_ip()

    # 启动服务线程
    port = ha_port + 1 + rank
    global RANK
    RANK = rank
    global SERVER_THREAD
    SERVER_THREAD = threading.Thread(target=_start_worker_server, args=(port,))
    SERVER_THREAD.daemon = True
    SERVER_THREAD.start()
    logger.info(f"success start ha cmd server at port: {port}")

    global WORKER_ADDRESS
    WORKER_ADDRESS = f"{server_ip}:{port}"

    try:
        # update cmd address
        if ha_server_ip and ha_port:
            url = f"http://{ha_server_ip}:{ha_port}/report_worker_server_info"
            response = requests.port(url, json={"address": WORKER_ADDRESS}, timeout=2)
            if response and response.ok:
                logger.info(f"success report_worker_server_info, res: {response.text}")
    except Exception as e:
        logger.exception("update cmd address error", str(e))