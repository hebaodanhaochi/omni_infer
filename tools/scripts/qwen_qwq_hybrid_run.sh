MODEL=$1
IP=$2
TP=$3
NAME=$4
PORT=$5
export GLOO_SOCKET_IFNAME=enp23s0f3
export TP_SOCKET_IFNAME=enp23s0f3
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3
export VLLM_USE_V1=1
export VLLM_WORKER_MULTIPROC_METHOD=fork
export VLLM_ENABLE_MC2=0
export USING_LCCL_COM=0
export ASCEND_LAUNCH_BLOCKING=0
export OMNI_USE_QWEN=1

python start_api_servers.py \
        --num-servers 1 \
        --model-path ${MODEL} \
        --master-ip ${IP} \
        --tp ${TP} \
        --master-port 9000 \
        --served-model-name ${NAME} \
        --extra-args "--enforce-eager " \
        --gpu-util 0.6 \
        --base-api-port ${PORT} \
        --no-enable-prefix-caching \
        --additional-config '{"enable_hybrid_graph_mode": true}'
