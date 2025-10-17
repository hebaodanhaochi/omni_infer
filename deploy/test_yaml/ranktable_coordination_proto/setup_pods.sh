#!/bin/bash
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. 创建PVC和ConfigMap，或已在每个 Kubernetes 节点上手动挂载了 NFS 共享目录
# kubectl apply -f ${BASE_DIR}/shared-storage.yaml

# 1. 清理共享存储中的旧ranktable文件
kubectl apply -f ${BASE_DIR}/clean-ranktable-job.yaml

# 2. 部署Decode pods（它们会生成local ranktable）
kubectl apply -f ${BASE_DIR}/decode-deployment.yaml

# 3. 启动Global Ranktable Generator Job
kubectl apply -f ${BASE_DIR}/global-ranktable-generator.yaml

# 4. 部署Prefill pods（它们会等待global ranktable）
kubectl apply -f ${BASE_DIR}/prefill-deployment.yaml

# 5. 部署global proxy
kubectl apply -f ${BASE_DIR}/proxy-deployment.yaml