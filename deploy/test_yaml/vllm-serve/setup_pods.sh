#!/bin/bash
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

kubectl apply -f ${BASE_DIR}/hf_token.yaml
kubectl apply -f ${BASE_DIR}/model_pv.yaml
kubectl apply -f ${BASE_DIR}/model_pvc.yaml
kubectl apply -f ${BASE_DIR}/deployment.yaml
kubectl apply -f ${BASE_DIR}/service.yaml

# 访问svc推理服务：
# $ kubectl get svc
# NAME                              TYPE        CLUSTER-IP      EXTERNAL-IP   PORT(S)  
# qwen2-5-0-5b                      ClusterIP   10.101.72.192   <none>        80/TCP 
# 
# 示例：
# curl -X POST http://10.101.72.192:80/v1/completions \
#   -H "Content-Type: application/json" \
#   -d '{
#         "model": "qwen",
#         "temperature": 0,
#         "max_tokens": 50,
#         "prompt": "how are you?",
#         "stream": true,
#         "stream_options": {
#           "include_usage": true,
#           "continuous_usage_stats": true
#         }
#       }'
