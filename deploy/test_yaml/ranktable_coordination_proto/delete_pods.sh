#!/bin/bash
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

kubectl delete job clean-ranktable-job --ignore-not-found=true

# 2. 创建PVC和ConfigMap，需要已经安装 NFS 服务器并配置共享目录exports访问权限

# 3. 部署Decode pods（它们会生成local ranktable）
kubectl delete -f ${BASE_DIR}/decode-deployment.yaml

# 4. 部署Prefill pods（它们会生成local ranktable和global ranktable）
kubectl delete -f ${BASE_DIR}/prefill-deployment.yaml

# 5. 部署Proxy pods (协调生成Global Ranktable)
kubectl delete -f ${BASE_DIR}/proxy-deployment.yaml

kubectl delete -f ${BASE_DIR}/shared-storage.yaml

kubectl apply -f ${BASE_DIR}/clean-ranktable-job.yaml
sleep 8
kubectl delete job clean-ranktable-job --ignore-not-found=true
