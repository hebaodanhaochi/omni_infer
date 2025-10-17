#!/bin/bash
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. 清理旧的ranktable文件 (首先执行清理 Job)
kubectl apply -f ${BASE_DIR}/clean-ranktable-job.yaml
echo "Waiting for clean-ranktable-job to complete..."
# 等待 Job 完成
while true; do
    JOB_STATUS=$(kubectl get job clean-ranktable-job -o jsonpath='{.status.succeeded}')
    if [ "$JOB_STATUS" == "1" ]; then
        echo "Clean-ranktable-job completed successfully!"
        break
    fi
    # 检查是否有失败
    FAILED_STATUS=$(kubectl get job clean-ranktable-job -o jsonpath='{.status.failed}' 2>/dev/null || echo "0")
    if [ "$FAILED_STATUS" != "0" ]; then
        echo "Clean-ranktable-job failed!"
        kubectl logs job/clean-ranktable-job
        exit 1
    fi
    echo "Waiting for clean-ranktable-job to complete..."
    sleep 5
done

# 可选：删除已完成的清理 Job (避免重复运行时的冲突)
kubectl delete job clean-ranktable-job --ignore-not-found=true


# 2. 创建PVC和ConfigMap，或已在每个 Kubernetes 节点上手动挂载了 NFS 共享目录
# kubectl apply -f ${BASE_DIR}/shared-storage.yaml

# 3. 部署Decode pods（它们会生成local ranktable）
kubectl apply -f ${BASE_DIR}/decode-deployment.yaml

# 4. 部署Prefill pods（它们会生成local ranktable和global ranktable）
kubectl apply -f ${BASE_DIR}/prefill-deployment.yaml

# 5. 启动Global Ranktable Generator Job (在 P/D 生成本地 ranktable 后运行)
kubectl apply -f ${BASE_DIR}/global-ranktable-generator.yaml

# 6. 部署Proxy pods (等待全局 ranktable)
kubectl apply -f ${BASE_DIR}/proxy-deployment.yaml

echo "All deployments and jobs applied. Check their status with 'kubectl get pods,jobs'."
