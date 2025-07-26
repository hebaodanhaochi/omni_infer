#!/bin/bash
# === Common Config (can be manually adjusted if needed) ===
# P0
P0_MASTER_IP="127.0.0.1"
P0_MASTER_PORT=8503
P0_BASE_API_PORT=9000
P0_ZMQ_PORT=5570
P0_ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# P1
P1_MASTER_IP="127.0.0.1"
P1_MASTER_PORT=8504
P1_BASE_API_PORT=9001
P1_ZMQ_PORT=5571
P1_ASCEND_RT_VISIBLE_DEVICES=8,9,10,11,12,13,14,15

# D0
D0_MASTER_IP="127.0.0.2"
D0_MASTER_PORT=8505
D0_BASE_API_PORT=9002
D0_ZMQ_PORT=5572
D0_ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

MODEL_PATH="/data/model/QwQ-32B"
CODE_PATH="/workspace/omniinfer"

# prefill ranktable path: {RANK_TABLE_PATH}/collect_files_p/
# decode ranktable path: {RANK_TABLE_PATH}/collect_files_d/
# global ranktable path: {RANK_TABLE_PATH}/global_ranktable_merge.json
RANK_TABLE_PATH="/tmp/ranktable_save_path/global"

# == Config used by default ===
TP=8
MAX_MODEL_LEN=40960
GPU_UTIL=0.9
MAX_NUM_SEQS=64

# === Parse Input Args ===
MODE=${1:-"2p1d"}
ROLE_ID=${2:-"p0"}

set -e

if [[ "$MODE" == "2p1d" ]]; then
  KV_PARALLEL_SIZE=3
else
  echo "Unsupported mode: $MODE"
  exit 1
fi


# === Role-specific Config ===
if [[ "$ROLE_ID" == "p0" ]]; then
  LOG_DIR="./apiserverlog/p0"
  MASTER_IP=${P0_MASTER_IP}
  ASCEND_RT_VISIBLE_DEVICES=${P0_ASCEND_RT_VISIBLE_DEVICES}
  LOCAL_RANK_TABLE_PATH="${RANK_TABLE_PATH}/collect_files_p"
  MASTER_PORT=${P0_MASTER_PORT}
  BASE_API_PORT=${P0_BASE_API_PORT}
  ZMQ_PORT=${P0_ZMQ_PORT}
  KV_RANK=0
  KV_ROLE="kv_producer"
  ROLE=prefill
elif [[ "$ROLE_ID" == "p1" ]]; then
  LOG_DIR="./apiserverlog/p1"
  MASTER_IP=${P1_MASTER_IP}
  ASCEND_RT_VISIBLE_DEVICES=${P1_ASCEND_RT_VISIBLE_DEVICES}
  LOCAL_RANK_TABLE_PATH="${RANK_TABLE_PATH}/collect_files_p"
  MASTER_PORT=${P1_MASTER_PORT}
  BASE_API_PORT=${P1_BASE_API_PORT}
  ZMQ_PORT=${P1_ZMQ_PORT}
  KV_RANK=1
  KV_ROLE="kv_producer"
  ROLE=prefill
elif [[ "$ROLE_ID" == "d0" ]]; then
  LOG_DIR="./apiserverlog/d0"
  MASTER_IP=${D0_MASTER_IP}
  ASCEND_RT_VISIBLE_DEVICES=${D0_ASCEND_RT_VISIBLE_DEVICES}
  LOCAL_RANK_TABLE_PATH="${RANK_TABLE_PATH}/collect_files_d"
  MASTER_PORT=${D0_MASTER_PORT}
  BASE_API_PORT=${D0_BASE_API_PORT}
  ZMQ_PORT=${D0_ZMQ_PORT}
  KV_RANK=2
  KV_ROLE="kv_consumer"
  ROLE=decode
  export HCCL_BUFFSIZE=2000
  export HCCL_OP_EXECUTION_MODE=AIV
  export VLLM_ENABLE_MC2=1
  
  export DUMP_GE_GRAPH=2   # 控制dump图的内容多少
  export DUMP_GRAPH_LEVEL=3    #控制dump图的个数
  export DECODE_DP_SIZE=1
  export MOE_DISPATCH_COMBINE=1
else
  echo "Invalid ROLE_ID: $ROLE_ID. Use 'p0', 'p1', or 'd0'."
  exit 1
fi

# === Environment Variables ===
export PYTHONPATH=/usr/local/Ascend:$PYTHONPATH
export VLLM_LLMDATADIST_ZMQ_PORT=${ZMQ_PORT}
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES}

export GLOBAL_RANK_TABLE_FILE_PATH=${RANK_TABLE_PATH}/global_ranktable_merge.json
DEVICE_ID_STR=$(echo "$ASCEND_RT_VISIBLE_DEVICES" | tr -d ',')
export RANK_TABLE_FILE_PATH=${LOCAL_RANK_TABLE_PATH}/local_ranktable_${MASTER_IP}_${DEVICE_ID_STR}.json

export LOCAL_DECODE_SERVER_IP_LIST=${D0_MASTER_IP}
export GLOBAL_DECODE_SERVER_IP_LIST=${D0_MASTER_IP}
export ROLE=${ROLE}
export HCCL_INTRA_ROCE_ENABLE=1
export HCCL_INTRA_PCIE_ENABLE=0
export HCCL_DETERMINISTIC=true
export CLOSE_MATMUL_K_SHIFT=1
export ASCEND_LAUNCH_BLOCKING=0

# Deployment mode
if [[ "$MODE" == "2p1d" ]]; then
  export PREFILL_POD_NUM=2
  export DECODE_POD_NUM=1
else
  echo "Unsupported mode: $MODE"
  exit 1
fi

export GLOO_SOCKET_IFNAME=enp23s0f3
export TP_SOCKET_IFNAME=enp23s0f3
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=fork
export VLLM_LOGGING_LEVEL=INFO
export OMNI_USE_QWEN=1
export OMNI_REUSE_PREFILLED_TOKENS=1
export OMNI_SKIP_DECODE_TOKENIZE=1

#check if the rank table file exists
if [[ ! -f "$RANK_TABLE_FILE_PATH" ]]; then
  echo "Rank table file not found: $RANK_TABLE_FILE_PATH"
  exit 1
fi

# === Launch API Server ===
if [[ "$ROLE_ID" == "p0" || "$ROLE_ID" == "p1" ]]; then
  python ${CODE_PATH}/tools/scripts/start_api_servers.py \
    --num-servers 1 \
    --model-path $MODEL_PATH \
    --master-ip $MASTER_IP \
    --master-port $MASTER_PORT \
    --base-api-port $BASE_API_PORT \
    --tp $TP \
    --served-model-name qwen \
    --max-model-len $MAX_MODEL_LEN \
    --log-dir $LOG_DIR \
    --no-enable-prefix-caching \
    --no-enable-chunked-prefill \
    --gpu-util $GPU_UTIL \
    --extra-args "--max-num-batched-tokens $MAX_MODEL_LEN --enforce-eager --disable-log-stats --max-num-seqs $MAX_NUM_SEQS" \
    --kv-transfer-config \
        "{
        \"kv_connector\": \"AscendHcclConnectorV1\",
        \"kv_buffer_device\": \"npu\",
        \"kv_role\": \"${KV_ROLE}\",
        \"kv_rank\": ${KV_RANK},
        \"engine_id\": 0,
        \"kv_parallel_size\": ${KV_PARALLEL_SIZE}
        }" &

elif [[ "$ROLE_ID" == "d0" ]]; then
  python ${CODE_PATH}/tools/scripts/start_api_servers.py \
    --num-servers 1 \
    --server-offset ${SERVER_OFFSET:-0} \
    --num-dp ${DECODE_DP_SIZE} \
    --model-path $MODEL_PATH \
    --master-ip $MASTER_IP \
    --master-port $MASTER_PORT \
    --base-api-port $BASE_API_PORT \
    --tp $TP \
    --served-model-name qwen \
    --max-model-len $MAX_MODEL_LEN \
    --log-dir $LOG_DIR \
    --no-enable-prefix-caching \
    --no-enable-chunked-prefill \
    --gpu-util $GPU_UTIL \
    --extra-args "--max-num-batched-tokens $MAX_MODEL_LEN" \
    --additional-config '{"enable_graph_mode": true, "decode_gear_list": [ 64 ]}' \
    --kv-transfer-config \
        "{
        \"kv_connector\": \"AscendHcclConnectorV1\",
        \"kv_buffer_device\": \"npu\",
        \"kv_role\": \"${KV_ROLE}\",
        \"kv_rank\": ${KV_RANK},
        \"engine_id\": 0,
        \"kv_parallel_size\": ${KV_PARALLEL_SIZE}
        }" &
fi
