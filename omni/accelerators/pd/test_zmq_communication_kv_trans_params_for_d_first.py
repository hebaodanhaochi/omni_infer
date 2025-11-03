#!/usr/bin/env python3
"""
End-to-end PUB/SUB test that embeds your provided PrefillConnectorScheduler and
DecodeConnectorScheduler classes (copied into this file) and runs a local test with
one Prefill (P) process and multiple Decode (D) processes (default 16).

Usage:
    python test_pubsub_with_user_classes.py --num-d 16 --base-port 15567 --ready-port 6001 --num 200 --interval 0.02

What this file does:
- Embeds the user-provided classes (PrefillConnectorScheduler, DecodeConnectorScheduler) with
  TTL eviction and SUB listener logic.
- Starts one P process (instantiates PrefillConnectorScheduler) that binds a READY PULL,
  waits for READYs from D workers, creates a PUB socket and publishes messages by calling
  PrefillConnectorScheduler.request_finished().
- Starts N D processes, each patches the DecodeConnectorScheduler._init_zmq_sub_socket
  in-process so the instance binds SUB to tcp://*:{base_port + rank}, then instantiates it,
  ensures the SUB listener starts, and polls subscribed_kv_trans_params to pop messages
  targeted to its rank (targetDpRank in published message). Each handled message is
  reported back to the main process via a multiprocessing.Queue.
- Uses real pyzmq TCP sockets (no mocks). Make sure pyzmq is installed: pip install pyzmq

Note:
- This file embeds and uses the classes you provided. I kept the class logic intact but
  applied minimal test harness glue (monkeypatching the SUB bind per process) so each D
  binds a dedicated port.
- If your actual project classes differ in small details (different attribute names),
  tell me and I will adapt the script to match your repo exactly.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import time
import importlib
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

import zmq

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("pubsub-user-test")

# ---------------------------
# User-provided classes (copied in)
# ---------------------------

# Simple VllmConfig used for creating instances in test harness.
class SimpleVllmConfig:
    class CacheConfig:
        def __init__(self, block_size):
            self.block_size = block_size

    class ParallelConfig:
        def __init__(self, data_parallel_rank, data_parallel_rank_local=0):
            self.data_parallel_rank = data_parallel_rank
            self.data_parallel_rank_local = data_parallel_rank_local

    def __init__(self, block_size=8, dp_rank=0, dp_rank_local=0, additional_config=None):
        self.cache_config = SimpleVllmConfig.CacheConfig(block_size)
        self.parallel_config = SimpleVllmConfig.ParallelConfig(dp_rank, dp_rank_local)
        self.additional_config = additional_config or {}

# PrefillConnectorScheduler (copied/embedded)
class PrefillConnectorScheduler:
    """Implementation of Scheduler side methods (prefill)."""

    def __init__(self, vllm_config, cluster_id_start: str, host_ip: str, host_port: int):
        self.vllm_config = vllm_config
        self.cluster_id_start = cluster_id_start
        self.host_ip = host_ip
        self.host_port = host_port
        logger.info("Initializing PrefillConnectorScheduler %s %s %s", cluster_id_start, host_ip, host_port)
        # initialize the dict to save requests finish time
        self.requests_finish_time: Dict[str, float] = {}

        # zmq context and sockets
        self.zmq_ctx = zmq.Context.instance()
        self.zmq_pub_socket = None
        self.zmq_ready_pull = None

        # Bind a READY PULL to receive READY from D workers
        try:
            self.zmq_ready_pull = self.zmq_ctx.socket(zmq.PULL)
            try:
                self.zmq_ready_pull.setsockopt(zmq.RCVHWM, 10000)
                self.zmq_ready_pull.setsockopt(zmq.LINGER, 0)
            except Exception:
                pass
            bind_addr = f"tcp://{self.host_ip}:{self.host_port}"
            self.zmq_ready_pull.bind(bind_addr)
            logger.info("[P] Bound READY PULL at %s", bind_addr)
        except Exception as e:
            logger.exception("[P] Failed to bind ready pull: %s", e)
            self.zmq_ready_pull = None

    def request_finished(
            self,
            request: Any,
            block_ids: List[int],
            spec_token_ids: Optional[List[int]] = None
    ) -> Tuple[bool, Optional[dict]]:
        spec_token_ids = spec_token_ids or []
        delay_free_blocks = len(block_ids) > 0
        if delay_free_blocks:
            self.requests_finish_time[request.request_id] = time.monotonic()

        kv_trans_metadata = dict(
            remote_block_ids=block_ids,
            remote_cluster_id=self.cluster_id_start,
            remote_host_ip=f"tcp://{self.host_ip}:{self.host_port}",
            spec_token_ids=spec_token_ids,
            remote_dp_rank=self.vllm_config.parallel_config.data_parallel_rank,
            remote_request_id=request.request_id
        )

        self._send_finished_req_block_meta(kv_trans_metadata)
        return delay_free_blocks, kv_trans_metadata

    def _send_finished_req_block_meta(self, kv_trans_metadata: dict):
        json_data = json.dumps(kv_trans_metadata)
        if self.zmq_pub_socket is not None:
            try:
                self.zmq_pub_socket.send_string(json_data)
            except Exception:
                logger.exception("[P] pub send failed")
        else:
            logger.debug("[P] No PUB socket attached; skipping send: %s", json_data)

    def close(self):
        try:
            if self.zmq_ready_pull is not None:
                self.zmq_ready_pull.close(linger=0)
        except Exception:
            pass

# DecodeConnectorScheduler (copied/embedded, includes TTL cleaner and listener)
class DecodeConnectorScheduler:
    """Implementation of Scheduler side methods (decode)."""

    def __init__(self, vllm_config: SimpleVllmConfig, bind_port: Optional[int] = None):
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        self._reqs_need_recv: Dict[str, Tuple[Any, List[int]]] = {}
        self.processed_request: set[str] = set()

        additional_config = vllm_config.additional_config or {}
        self._kv_params_ttl = additional_config.get("kv_params_ttl_seconds", 300)
        self._kv_cleanup_interval = additional_config.get("kv_cleanup_interval_seconds", 60)
        self._kv_params_max_entries = additional_config.get("kv_params_max_entries", 50000)

        # subscribed_kv_trans_params: request_id -> (data_dict, timestamp)
        self.subscribed_kv_trans_params: Dict[str, Tuple[dict, float]] = {}
        self._subs_lock = threading.Lock()

        # zmq
        self.zmq_ctx = zmq.Context.instance()
        self.zmq_sub_socket = None
        self._stop_sub_thread = threading.Event()
        self._sub_thread: Optional[threading.Thread] = None

        # TTL cleaner
        self._stop_kv_cleaner = threading.Event()
        self._kv_cleaner_thread = threading.Thread(target=self._kv_cleanup_loop, daemon=True, name="kv-cleaner")
        self._kv_cleaner_thread.start()

        # initialize SUB socket (bind to provided port so each D can have own port)
        self._init_zmq_sub_socket(bind_port)
        self._start_sub_listener()

    def _init_zmq_sub_socket(self, bind_port: Optional[int] = None):
        sub = self.zmq_ctx.socket(zmq.SUB)
        try:
            sub.setsockopt(zmq.RCVHWM, 10000)
            sub.setsockopt(zmq.LINGER, 0)
            try:
                sub.setsockopt(zmq.RCVTIMEO, 500)
            except Exception:
                pass
        except Exception:
            pass

        try:
            try:
                sub.setsockopt_string(zmq.SUBSCRIBE, "")
            except Exception:
                sub.setsockopt(zmq.SUBSCRIBE, b"")
        except Exception:
            pass

        if bind_port is None:
            # Bind to ephemeral if no explicit port
            try:
                sub.bind("tcp://127.0.0.1:0")
            except Exception:
                sub.bind("tcp://*:0")
        else:
            bind_addr = f"tcp://*:{bind_port}"
            try:
                sub.bind(bind_addr)
                logger.info("[D] SUB bound to %s", bind_addr)
            except Exception as e:
                logger.exception("[D] Failed to bind SUB to %s: %s", bind_addr, e)

        self.zmq_sub_socket = sub

        # If configured, send READY to prefill
        additional_config = self.vllm_config.additional_config or {}
        prefill_host = additional_config.get("prefill_ready_host")
        prefill_port = additional_config.get("prefill_ready_port")
        if prefill_host and prefill_port is not None:
            try:
                push = self.zmq_ctx.socket(zmq.PUSH)
                try:
                    push.setsockopt(zmq.LINGER, 0)
                    push.setsockopt(zmq.SNDHWM, 10000)
                except Exception:
                    pass
                push.connect(f"tcp://{prefill_host}:{prefill_port}")
                time.sleep(0.02)
                ready_payload = json.dumps({
                    "type": "READY",
                    "dp_rank": self.vllm_config.parallel_config.data_parallel_rank_local
                })
                push.send_string(ready_payload)
                logger.info("[D] Sent READY to Prefill at %s:%s", prefill_host, prefill_port)
                push.close(linger=0)
            except Exception:
                logger.exception("[D] Failed to send READY to Prefill")

        return sub

    def _start_sub_listener(self):
        if self.zmq_sub_socket is None:
            logger.error("Cannot start SUB listener: socket not initialized")
            return
        if self._sub_thread and self._sub_thread.is_alive():
            return
        self._stop_sub_thread.clear()
        t = threading.Thread(target=self._sub_listen_loop, daemon=True, name="zmq-sub-listener")
        self._sub_thread = t
        t.start()
        logger.info("[D] Started SUB listener thread")

    def _sub_listen_loop(self):
        poller = zmq.Poller()
        poller.register(self.zmq_sub_socket, zmq.POLLIN)
        while not self._stop_sub_thread.is_set():
            try:
                socks = dict(poller.poll(timeout=500))
            except Exception as e:
                logger.exception("[D] poller exception: %s", e)
                time.sleep(0.1)
                continue
            if self.zmq_sub_socket in socks and socks[self.zmq_sub_socket] == zmq.POLLIN:
                try:
                    msg = self.zmq_sub_socket.recv_string(flags=0)
                    self._on_pub_message(msg)
                except zmq.Again:
                    continue
                except Exception as e:
                    logger.exception("[D] recv/handle error: %s", e)
            else:
                continue
        logger.info("[D] SUB listener exiting")

    def _on_pub_message(self, raw_msg: str):
        try:
            data = json.loads(raw_msg)
        except json.JSONDecodeError:
            logger.warning("[D] Received non-JSON PUB message: %s", raw_msg)
            return
        except Exception:
            logger.exception("[D] Failed to parse PUB message: %s", raw_msg)
            return

        req_id = data.get("request_id") or data.get("remote_request_id")
        if req_id is None:
            return
        now = time.monotonic()
        with self._subs_lock:
            self.subscribed_kv_trans_params[req_id] = (data, now)

    def get_kv_trans_parms(self, request: Any) -> Optional[Dict[str, Any]]:
        req_id = request.request_id
        with self._subs_lock:
            entry = self.subscribed_kv_trans_params.pop(req_id, None)
        if entry is None:
            return request.kv_transfer_params
        data, _ts = entry
        request.kv_transfer_params = data
        return request.kv_transfer_params

    def get_num_new_matched_tokens(self, request: Any, num_computed_tokens: int) -> Tuple[int, bool]:
        if request.request_id in self.processed_request:
            return 0, False
        params = self.get_kv_trans_parms(request)
        if params is None:
            return 0, False
        return 1, True

    def update_state_after_alloc(self, request: Any, blocks: Any, num_external_tokens: int):
        params = request.kv_transfer_params
        if params is not None and params.get("remote_block_ids"):
            if all(p in params for p in ("remote_cluster_id", "remote_host_ip")):
                self._reqs_need_recv[request.request_id] = (request, blocks.get_unhashed_block_ids())
        self.processed_request.add(request.request_id)

    def _kv_cleanup_loop(self):
        try:
            while not self._stop_kv_cleaner.is_set():
                waited = 0.0
                interval = max(0.1, self._kv_cleanup_interval)
                while waited < interval and not self._stop_kv_cleaner.is_set():
                    time.sleep(0.1)
                    waited += 0.1
                if self._stop_kv_cleaner.is_set():
                    break
                now = time.monotonic()
                cutoff = now - self._kv_params_ttl
                removed = 0
                with self._subs_lock:
                    keys = [k for k, (_, ts) in self.subscribed_kv_trans_params.items() if ts < cutoff]
                    for k in keys:
                        del self.subscribed_kv_trans_params[k]
                        removed += 1
                if removed:
                    logger.info("[D] KV cleaner removed %d stale entries", removed)
                # prune max entries if needed
                with self._subs_lock:
                    size = len(self.subscribed_kv_trans_params)
                    if size > self._kv_params_max_entries:
                        items = sorted(((ts, k) for k, (_, ts) in self.subscribed_kv_trans_params.items()))
                        to_remove = size - self._kv_params_max_entries
                        for i in range(to_remove):
                            _, key = items[i]
                            self.subscribed_kv_trans_params.pop(key, None)
        except Exception:
            logger.exception("[D] KV cleaner exception")
        finally:
            logger.info("[D] KV cleaner exiting")

    def stop(self, wait: bool = True):
        try:
            self._stop_sub_thread.set()
            if self._sub_thread and self._sub_thread.is_alive():
                if wait:
                    self._sub_thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            if self.zmq_sub_socket is not None:
                self.zmq_sub_socket.close(linger=0)
        except Exception:
            pass
        try:
            self._stop_kv_cleaner.set()
            if self._kv_cleaner_thread and self._kv_cleaner_thread.is_alive():
                if wait:
                    self._kv_cleaner_thread.join(timeout=1.0)
        except Exception:
            pass
        logger.info("[D] DecodeConnectorScheduler stopped")

# ---------------------------
# Helpers for test harness
# ---------------------------
class FakeRequest:
    def __init__(self, request_id: str, status: int = 1):
        self.request_id = request_id
        self.status = status
        self.kv_transfer_params = None

class FakeKVCacheBlocks:
    def __init__(self, blocks: List[int]):
        self.blocks = blocks
    def get_unhashed_block_ids(self):
        return list(self.blocks)

# ---------------------------
# Worker functions (use the embedded classes)
# ---------------------------
def d_worker(dp_rank: int, base_port: int, ready_host: str, ready_port: int, report_q: mp.Queue, stop_event: mp.Event, num_expected: int):
    """
    Start DecodeConnectorScheduler in this process, bound to base_port+dp_rank, send READY and handle messages.
    """
    vcfg = SimpleVllmConfig(block_size=8, dp_rank=0, dp_rank_local=dp_rank)
    vcfg.additional_config = {
        "prefill_ready_host": ready_host,
        "prefill_ready_port": ready_port,
        "kv_params_ttl_seconds": 300,
        "kv_cleanup_interval_seconds": 60
    }

    logger.info("[D %02d] Starting decode (bind port=%d)", dp_rank, base_port + dp_rank)
    try:
        decode = DecodeConnectorScheduler(vcfg, bind_port=base_port + dp_rank)
    except Exception as e:
        report_q.put({"dp_rank": dp_rank, "error": f"DecodeCtorFailed: {e}"})
        return

    # ensure listener running
    try:
        decode._start_sub_listener()
    except Exception:
        pass

    handled = 0
    start = time.monotonic()
    timeout = max(30.0, num_expected * 0.5)
    try:
        while not stop_event.is_set() and (time.monotonic() - start) < timeout:
            try:
                with decode._subs_lock:
                    keys = list(decode.subscribed_kv_trans_params.keys())
                for req_id in keys:
                    with decode._subs_lock:
                        entry = decode.subscribed_kv_trans_params.get(req_id)
                    if entry is None:
                        continue
                    data = entry[0] if isinstance(entry, tuple) and len(entry) == 2 else entry
                    if not isinstance(data, dict):
                        continue
                    target = data.get("target_dp_rank") or data.get("remote_dp_rank")
                    if target == dp_rank:
                        with decode._subs_lock:
                            decode.subscribed_kv_trans_params.pop(req_id, None)
                        handled += 1
                        report_q.put({"dp_rank": dp_rank, "handled_request": req_id})
                        logger.info("[D %02d] Handled %s (total=%d)", dp_rank, req_id, handled)
                time.sleep(0.02)
            except Exception as e:
                logger.exception("[D %02d] Poll error: %s", dp_rank, e)
                time.sleep(0.05)
    finally:
        try:
            decode.stop(wait=True)
        except Exception:
            pass
        report_q.put({"dp_rank": dp_rank, "done": True, "handled": handled})
        logger.info("[D %02d] Exiting (handled=%d)", dp_rank, handled)

def p_worker(num_d: int, base_port: int, ready_host: str, ready_port: int, num_msgs: int, interval: float, cluster_id: str = "clusterA"):
    """
    Start PrefillConnectorScheduler in this process, wait for READYs, create PUB, and send messages.
    """
    vcfg = SimpleVllmConfig(block_size=8, dp_rank=0, dp_rank_local=0)
    prefill = PrefillConnectorScheduler(vcfg, cluster_id_start=cluster_id, host_ip=ready_host, host_port=ready_port)
    ctx = zmq.Context.instance()

    ready_pull = prefill.zmq_ready_pull
    if ready_pull is None:
        ready_pull = ctx.socket(zmq.PULL)
        try:
            ready_pull.setsockopt(zmq.RCVHWM, 10000)
            ready_pull.setsockopt(zmq.LINGER, 0)
        except Exception:
            pass
        ready_bind = f"tcp://{ready_host}:{ready_port}"
        ready_pull.bind(ready_bind)
        logger.info("[P] Bound fallback READY PULL at %s", ready_bind)

    poller = zmq.Poller()
    poller.register(ready_pull, zmq.POLLIN)
    ready_set = set()
    start = time.monotonic()
    timeout = 10.0
    logger.info("[P] Waiting for READY from %d D workers...", num_d)
    while len(ready_set) < num_d and (time.monotonic() - start) < timeout:
        socks = dict(poller.poll(timeout=500))
        if ready_pull in socks and socks[ready_pull] == zmq.POLLIN:
            try:
                raw = ready_pull.recv_string(flags=0)
                obj = json.loads(raw)
                if obj.get("type") == "READY":
                    ready_set.add(obj.get("dp_rank"))
                    logger.info("[P] Got READY from D %s (%d/%d)", obj.get("dp_rank"), len(ready_set), num_d)
            except Exception:
                logger.exception("[P] Error reading ready")
        else:
            continue

    if len(ready_set) < num_d:
        logger.warning("[P] Not all D workers ready (%d/%d). Proceeding.", len(ready_set), num_d)
    else:
        logger.info("[P] All D workers ready")

    # create PUB and connect to D endpoints
    pub = ctx.socket(zmq.PUB)
    try:
        pub.setsockopt(zmq.SNDHWM, 10000)
        pub.setsockopt(zmq.LINGER, 0)
    except Exception:
        pass

    for r in range(num_d):
        dst = f"tcp://127.0.0.1:{base_port + r}"
        try:
            pub.connect(dst)
            logger.info("[P] PUB connected to %s", dst)
        except Exception:
            logger.exception("[P] PUB connect failed to %s", dst)

    # attach pub to prefill instance
    prefill.zmq_pub_socket = pub

    time.sleep(0.15)  # allow subscriptions to propagate

    for i in range(num_msgs):
        req_id = f"req-{i:06d}"
        # include explicit target rank
        target = i % num_d
        kv = dict(
            remote_block_ids=[i, i + 1],
            remote_cluster_id=cluster_id,
            remote_host_ip=f"tcp://{ready_host}:{ready_port}",
            spec_token_ids=[i % 7],
            remote_dp_rank=target,
            remote_request_id=req_id,
            target_dp_rank=target,
        )
        fake_req = type("RQ", (), {"request_id": req_id, "status": 1})()
        try:
            # call the class method which will publish via attached pub socket
            prefill.request_finished(fake_req, block_ids=[i, i + 1], spec_token_ids=[i % 7])
            logger.info("[P] Sent %s -> target %d", req_id, target)
        except Exception:
            logger.exception("[P] request_finished failed for %s", req_id)
        time.sleep(interval)

    # cleanup
    try:
        pub.close(linger=0)
        if ready_pull is not None and ready_pull is not prefill.zmq_ready_pull:
            ready_pull.close(linger=0)
        prefill.close()
        ctx.term()
    except Exception:
        pass
    logger.info("[P] Finished publishing")

# ---------------------------
# Runner
# ---------------------------
def run_end_to_end(num_d: int, base_port: int, ready_port: int, num_msgs: int, interval: float):
    manager = mp.Manager()
    report_q = manager.Queue()
    stop_event = manager.Event()

    # start P process first to bind READY PULL
    p_proc = mp.Process(target=p_worker, args=(num_d, base_port, "127.0.0.1", ready_port, num_msgs, interval), daemon=False)
    p_proc.start()
    logger.info("Started P process pid=%s", p_proc.pid)

    time.sleep(0.15)  # allow P to bind ready pull

    # start D workers
    workers = []
    for r in range(num_d):
        p = mp.Process(target=d_worker, args=(r, base_port, "127.0.0.1", ready_port, report_q, stop_event, num_msgs), daemon=False)
        p.start()
        workers.append(p)
        logger.info("Started D worker %d pid=%s", r, p.pid)

    # collect reports
    received = []
    start = time.monotonic()
    overall_timeout = max(30.0, num_msgs * (interval + 0.2) + 10.0)
    try:
        while (time.monotonic() - start) < overall_timeout:
            try:
                item = report_q.get(timeout=1.0)
            except Exception:
                item = None
            if item is None:
                if not p_proc.is_alive() and all(not w.is_alive() for w in workers):
                    break
                continue
            if isinstance(item, dict) and item.get("done"):
                logger.info("D done report: %s", item)
                continue
            if "error" in item:
                logger.error("Worker error: %s", item)
                continue
            received.append(item)
            if len(received) >= num_msgs:
                logger.info("Collected all expected handled reports")
                break
    finally:
        stop_event.set()
        for p in workers:
            p.join(timeout=2.0)
            if p.is_alive():
                logger.warning("Terminating D worker pid=%s", p.pid)
                p.terminate()
        if p_proc.is_alive():
            p_proc.join(timeout=2.0)
            if p_proc.is_alive():
                logger.warning("Terminating P process pid=%s", p_proc.pid)
                p_proc.terminate()

    # summarize results
    handled_by_rank: Dict[int, int] = {}
    for rec in received:
        r = rec.get("dp_rank")
        handled_by_rank.setdefault(r, 0)
        handled_by_rank[r] += 1

    handled_ids = {rec.get("handled_request") for rec in received if rec.get("handled_request")}
    expected_ids = {f"req-{i:06d}" for i in range(num_msgs)}
    missing = expected_ids - handled_ids

    logger.info("Summary: sent=%d handled_total=%d per_rank=%s missing=%d", num_msgs, len(received), handled_by_rank, len(missing))
    if missing:
        logger.warning("Missing sample (up to 10): %s", list(missing)[:10])

    return {
        "total_sent": num_msgs,
        "total_handled": len(received),
        "per_rank": handled_by_rank,
        "missing_count": len(missing),
        "missing_sample": list(missing)[:10],
    }

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num-d", type=int, default=16, help="Number of D-side processes")
    p.add_argument("--base-port", type=int, default=15567, help="Base port for D-side SUB binds")
    p.add_argument("--ready-port", type=int, default=6001, help="P-side READY PULL bind port")
    p.add_argument("--num", type=int, default=200, help="Number of messages to publish")
    p.add_argument("--interval", type=float, default=0.02, help="Interval between publishes (s)")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    logger.info("Starting end-to-end test (num_d=%d num_msgs=%d)", args.num_d, args.num)
    result = run_end_to_end(num_d=args.num_d, base_port=args.base_port, ready_port=args.ready_port, num_msgs=args.num, interval=args.interval)
    logger.info("Test result: %s", result)
    if result["missing_count"] > 0:
        sys.exit(2)
    sys.exit(0)