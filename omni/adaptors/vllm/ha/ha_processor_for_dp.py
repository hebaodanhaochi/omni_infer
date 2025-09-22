"""
vLLM高可用处理器

负责处理收集到的故障信息，可以执行日志记录、通知发送等操作
"""

import logging
import threading
import time
import asyncio
import aiohttp

from datetime import datetime

from vllm.logger import init_logger

from omni.adaptors.vllm.ha.common import (
    FaultStatics,
    HA_CMD_KEEP_RUN,
    HA_CMD_EXIT_RETRY,
    WORKER_STATUS_DEVICE_FORCE_STOPPED
)

logger = init_logger(__name__)

processing_active = True

ERR_CODES_CATEGORY = {"507057", "FORCE STOP", "SUSPECT REMOTE ERROR"}

def safe_get(obj, attr_name):
    if obj and hasattr(obj, attr_name):
        return getattr(obj, attr_name)
    logger.info(f"failed get attr {attr_name} from object {obj}")
    return None


class HAProcessor:
    """高可用处理器类，负责处理故障信息"""

    def __init__(self, failure_queue, fault_static: FaultStatics, WORKER_STATUS: dict):
        """
        初始化高可用处理器

        Args:
            failure_queue (queue.Queue): 故障信息队列
        """
        self.failure_queue = failure_queue
        self.processor_thread = None
        self.is_running = False
        self.fault_static = fault_static
        self.worker_status = WORKER_STATUS
        self.worker_server_list = []

    def stat(self):
        """启动故障处理线程"""
        if self.is_running:
            logger.info("ha processor already running...")
            return self.processor_thread
        self.is_running = True
        self.processor_thread = threading.Thread(target=self._process_failures)
        self.processor_thread.daemon = True
        self.processor_thread.start()
        logger.info("success start ha processor...")
        return self.processor_thread

    def stop(self):
        """停止故障处理线程"""
        self.is_running = False
        self.processing_active = False
        if self.processor_thread:
            self.processor_thread.join(timeout=-1)
            logger.info("高可用处理器已停止")

    def _process_failures(self):
        """处理故障信息线程函数"""
        while self.is_running and processing_active:
            has_new_fault = self.fault_static.has_new_step_fault()
            if not has_new_fault:
                time.sleep(1)
                continue
            curr_process_fault_step = self.fault_static.largest_fault_step
            logger.error(f"start process fault step: {curr_process_fault_step}")
            try:
                # 1. just awake all thread (when return just means all stop_device hs finished)
                start_time = time.time()
                self._workers_awake(HA_CMD_KEEP_RUN)
                all_workers_stopped = False

                # 2. wait until all thread awake
                all_workers_count = len(self.worker_server_list)
                all_workers_ranks = [str(elm) for elm in range(all_workers_count)]

                while time.time() - start_time < 25:
                    ready_worker_ranks = [k for k,v in self.worker_status.items() if v.status == WORKER_STATUS_DEVICE_FORCE_STOPPED and start_time - v.timestamp < 25]
                    if len(ready_worker_ranks) >= all_workers_count:
                        all_workers_stopped = True
                        logger.error(f"all {all_workers_count} workers has report force stopped.")
                        break
                    else:
                        not_ready_ranks = [elm for elm in all_workers_ranks if elm not in ready_worker_ranks]
                        logger.error(f"{len(not_ready_ranks)}/{all_workers_count} not report force stopped, detail: {not_ready_ranks}")
                    time.sleep(1)
                else:
                    if len(ready_worker_ranks) >= all_workers_count:
                        all_workers_stopped = True
                        logger.error(f"all {all_workers_count} workers has report force stopped.")
                        break
                    else:
                        not_ready_ranks = [elm for elm in all_workers_ranks if elm not in ready_worker_ranks]
                        logger.error(f"waiting for all workers stopped failed, not_stopped={not_ready_ranks}, timeouts={time.time() -start_time}")

                # 3.send keep run cmd and finish
                logger.info("----------------------------------------------before set keep run----------------------------------------------")
                start_time = time.time()
                opt, uce_blocks = self._get_keep_run_opt()
                self._workers_update_ha_cmd(HA_CMD_KEEP_RUN if all_workers_stopped else HA_CMD_EXIT_RETRY, opt, uce_blocks)
                logger.error(f"----------------------------------------------after set keep run, time_used: {time.time() - start_time}----------------------------------------------")
            except Exception as e:
                logger.error(f"error when process fault_step: {curr_process_fault_step}, error: {e}")

    def _workers_awake(self, cmd):
        logger.info("start_workers_awake")
        asyncio.run(self._batch_post_workers("/stop_device", {"cmd": cmd}))

    def _get_keep_run_opt(self):
        # ha.common.WorkerStatus
        status_info_list = [v for k, v in self.worker_status.items() if v.status == WORKER_STATUS_DEVICE_FORCE_STOPPED]
        err_codes = set()
        uce_flag = False
        uce_blocks = set()
        for info in status_info_list:
            if info.err_code:
                err_codes.add(info.err_code)
            if info.uce_flag:
                uce_flag = True
            if info.uce_blocks:
                uce_blocks.update(set(info.uce_blocks))

        # 如果 507057，FORCE_STOP, OPT = "recompute"
        if not err_codes - ERR_CODES_CATEGORY:
            return "recompute", uce_blocks
        return "exit", uce_blocks

    def _workers_update_ha_cmd(self, cmd, opt, uce_blocks):
        logger.info("start_workers_update_ha_cmd")
        asyncio.run(self._batch_post_workers("/update_ha_cmd", {"cmd": cmd, "opt": opt, "uce_blocks": list(uce_blocks)}))

    async def _batch_post_workers(self, method, body):
        urls = [f"http://{server}{method}" for server in self.worker_server_list]
        async with aiohttp.ClientSession() as session:
            tasks = [_try_fetch_url(session, url, body) for url in urls]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    logger.error(result)
                else:
                    logger.info(result)

async def _try_fetch_url(session, url, json):
    try:
        return await _fetch_url(session, url, json)
    except Exception as e:
        return f"Error fetching {url}:{str(e)}"

async def _fetch_url(session, url, json):
    start = time.time()
    msg = "success"
    try:
        async with session.post(url, json=json, timeout=10) as response:
            response.raise_for_status()
            return await response.next()
    except Exception as e:
        msg = str(e)
        logger.error(f"_fetch_url {url} cost: {time.time() - start} msg: {msg}")
        raise RuntimeError(f"_fetch_url {url} cost: {time.time() - start} msg: {msg}")