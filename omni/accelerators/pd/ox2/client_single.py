#!/usr/bin/python
import zmq
import msgpack
import time
import threading
import random
import numpy as np
from collections import deque
from typing import List, Dict, Optional
import uuid

class RouterDealerClient:
    def __init__(self, server_address="tcp://localhost:5555"):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.DEALER)
        
        client_id = f"client_{uuid.uuid4().hex[:8]}".encode('utf-8')
        self.socket.setsockopt(zmq.IDENTITY, client_id)
        
        self.socket.connect(server_address)
        print(f"Connected to server at {server_address} with ID: {client_id.decode()}")

    def send_request(self, request_id: str, src_id_list: List[int], dst_id_list: List[int]) -> bool:
        try:
            request_data = {
                'request_id': request_id,
                'table_id': 0,
                'src_block_ids': src_id_list,
                'dst_block_ids': dst_id_list,
                'cluster_id': 0
            }
            packed_data = msgpack.packb(request_data)
            self.socket.send(packed_data)
            # print(f"Sent request: {request_id} with {len(id_list)} IDs")
            return True
        except Exception as e:
            print(f"Error sending request {request_id}: {e}")
            return False

    def receive_response(self, timeout: int = 1000) -> Optional[List[Dict]]:
        try:
            # if self.socket.poll(timeout, zmq.POLLIN):
            #     response_data = self.socket.recv()
            #     response = msgpack.unpackb(response_data)
            #     return response
            frames = self.socket.recv_multipart()   # List[bytes]
            # 2. 每帧独立 msgpack 反序列化
            responses = [msgpack.unpackb(f) for f in frames]
            return responses
        except Exception as e:
            print(f"Error receiving response: {e}")
        return None

    def close(self):
        self.socket.close()
        self.context.term()
        print("Client closed")


def main():
    SERVER_ADDRESS = "tcp://localhost:5555"    
    client = RouterDealerClient(SERVER_ADDRESS)
        
    start = time.time()
    round = 1
    for i in range(round):
        # client.send_request(f"My-test-{i}", list(range(40)), list(range(40)))
        # client.send_request(f"My-test-{i}", [123], [11])
        client.send_request(f"My-test-{i}", [0], [11])

    count = 0
    while True:
        responses = client.receive_response()
        count = count + len(responses)
        if count >= round:
            break

    end = time.time()

    elapsed = end - start

    print(f"Elapsed: {elapsed * 1000}ms, per token:{elapsed * 1000 / 20}")

    # if response["success"]:
    #     print(f"Successfully received response for request {response['request_id']}")
    # else:
    #     print(f"Failed to receive response for request {response['request_id']}")
    client.close()
    # print()
       

if __name__ == "__main__":
    main()
