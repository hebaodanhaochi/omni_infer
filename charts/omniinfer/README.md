# Omni-Infer Helm Chart

该 Helm Chart 用于在 Kubernetes 集群上部署 Omni-Infer，这是一个专为华为昇腾 NPU 平台定制的强大推理加速工具集，完全兼容业界主流的开源大模型推理框架（如 vLLM）。

## 前置条件

- Kubernetes 1.19+
- 华为昇腾 NPU 集群（CloudMatrix384 推理卡）
- 已安装 CANN 工具包和驱动（使用 `npu-smi info` 验证）
- 已准备好的模型文件
- 已配置 NPU 节点标签和资源限制

## 安装

### 1. 添加 Helm 仓库（可选）
```bash
helm repo add omniinfer https://gitee.com/omniai/omniinfer
helm repo update
```

### 2. 验证环境
确保 NPU 设备驱动已正确安装：
```bash
kubectl exec -it <任意npu节点上的pod> -- npu-smi info
```

### 3. 部署前准备
1. 确保 NPU 节点已正确标记：
```bash
kubectl label nodes <npu-node-name> accelerator=npu
```

2. 为 NPU 设备配置资源限制和容忍（如果尚未配置）：
```bash
kubectl apply -f - <<EOF
apiVersion: v1
kind: ConfigMap
metadata:
  name: npu-device-plugin-config
  namespace: kube-system
data:
  config: |
    version: v1
    sharing:
      timeSlicing:
      - deviceType: huawei.com/ascend910c
        policy: RoundRobin
        replicas: 2
EOF
```

### 4. 安装 chart
```bash
# 使用默认配置安装
helm install my-omniinfer /home/jahentao/Workspace/gitee/omniinfer/charts/omniinfer

# 或使用自定义配置安装
helm install my-omniinfer /home/jahentao/Workspace/gitee/omniinfer/charts/omniinfer \
  --set model.path="/data/models/my-model" \
  --set model.name="my-model-name" \
  --set image.tag="202506272026" \
  --set prefill.replicas=2 \
  --set decode.replicas=2
```

### 5. 验证安装
```bash
# 检查 Pod 状态
kubectl get pods -l app.kubernetes.io/instance=my-omniinfer

# 检查服务状态
kubectl get svc -l app.kubernetes.io/instance=my-omniinfer

# 查看日志
kubectl logs -l app.kubernetes.io/instance=my-omniinfer,component=prefill
kubectl logs -l app.kubernetes.io/instance=my-omniinfer,component=decode
kubectl logs -l app.kubernetes.io/instance=my-omniinfer,component=proxy
```

## 卸载

```bash
helm uninstall my-omniinfer
```

## 参数配置

### 通用参数
| 参数 | 描述 | 默认值 |
|------|------|--------|
| `global.imageRegistry` | 镜像仓库地址 | `""` |
| `global.imagePullSecrets` | 镜像拉取密钥 | `[]` |
| `global.storageClass` | 存储类名称 | `""` |
| `image.repository` | 镜像仓库名称 | `"swr.cn-southwest-2.myhuaweicloud.com/omni-ai/omniinfer"` |
| `image.tag` | 镜像标签 | `"202506272026"` |
| `image.pullPolicy` | 镜像拉取策略 | `"IfNotPresent"` |
| `model.path` | 模型文件路径 | `"/data/models"` |
| `model.name` | 模型名称 | `"default-model"` |

### Prefill 服务参数
| 参数 | 描述 | 默认值 |
|------|------|--------|
| `prefill.enabled` | 是否启用预填服务 | `true` |
| `prefill.replicas` | 预填服务副本数 | `1` |
| `prefill.resources` | 资源限制和请求 | `{"limits":{"huawei.com/ascend910c":1},"requests":{"huawei.com/ascend910c":1}}` |
| `prefill.service.type` | 服务类型 | `"ClusterIP"` |
| `prefill.service.port` | 服务端口 | `8300` |
| `prefill.env` | 环境变量配置 | 包含代理配置 |

### Decode 服务参数
| 参数 | 描述 | 默认值 |
|------|------|--------|
| `decode.enabled` | 是否启用解码服务 | `true` |
| `decode.replicas` | 解码服务副本数 | `1` |
| `decode.resources` | 资源限制和请求 | `{"limits":{"huawei.com/ascend910c":1},"requests":{"huawei.com/ascend910c":1}}` |
| `decode.service.type` | 服务类型 | `"ClusterIP"` |
| `decode.service.port` | 服务端口 | `8301` |
| `decode.env` | 环境变量配置 | 包含代理配置 |

### 全局代理参数
| 参数 | 描述 | 默认值 |
|------|------|--------|
| `proxy.enabled` | 是否启用全局代理 | `true` |
| `proxy.replicas` | 全局代理副本数 | `1` |
| `proxy.resources` | 资源限制和请求 | `{"limits":{"cpu":"2","memory":"4Gi"},"requests":{"cpu":"500m","memory":"1Gi"}}` |
| `proxy.service.type` | 服务类型 | `"LoadBalancer"` |
| `proxy.service.port` | 服务端口 | `7000` |

### 网络参数
| 参数 | 描述 | 默认值 |
|------|------|--------|
| `network.masterPort` | PD 通信端口 | `8080` |
| `network.apiPort` | API 服务端口 | `7000` |

### 节点选择和容忍配置
| 参数 | 描述 | 默认值 |
|------|------|--------|
| `nodeSelector` | 节点选择器 | `{"accelerator":"npu"}` |
| `tolerations` | 容忍配置 | `[{"key":"npu","operator":"Equal","value":"available","effect":"NoSchedule"}]` |

### 持久化配置
| 参数 | 描述 | 默认值 |
|------|------|--------|
| `persistence.enabled` | 是否启用持久化 | `true` |
| `persistence.size` | 持久卷大小 | `100Gi` |
| `persistence.accessMode` | 访问模式 | `ReadWriteMany` |
| `persistence.storageClassName` | 存储类名称 | `""` |

## 高级配置示例

### 1. 代理配置
如果需要通过代理服务器下载 Hugging Face 模型，可以使用以下配置：
```yaml
prefill:
  env:
    - name: VLLM_USE_V1
      value: "1"
    - name: VLLM_WORKER_MULTIPROC_METHOD
      value: "fork"
    - name: VLLM_ENABLE_MC2
      value: "0"
    - name: USING_LCCL_COM
      value: "0"
    - name: ASCEND_RT_VISIBLE_DEVICES
      value: "0"
    - name: http_proxy
      value: "http://your-proxy-server:port"
    - name: https_proxy
      value: "http://your-proxy-server:port"
    - name: HTTP_PROXY
      value: "http://your-proxy-server:port"
    - name: HTTPS_PROXY
      value: "http://your-proxy-server:port"
    - name: no_proxy
      value: "localhost,127.0.0.1,.cluster.local"
    - name: NO_PROXY
      value: "localhost,127.0.0.1,.cluster.local"

decode:
  env:
    - name: VLLM_USE_V1
      value: "1"
    - name: VLLM_WORKER_MULTIPROC_METHOD
      value: "fork"
    - name: VLLM_ENABLE_MC2
      value: "0"
    - name: USING_LCCL_COM
      value: "0"
    - name: ASCEND_RT_VISIBLE_DEVICES
      value: "0"
    - name: http_proxy
      value: "http://your-proxy-server:port"
    - name: https_proxy
      value: "http://your-proxy-server:port"
    - name: HTTP_PROXY
      value: "http://your-proxy-server:port"
    - name: HTTPS_PROXY
      value: "http://your-proxy-server:port"
    - name: no_proxy
      value: "localhost,127.0.0.1,.cluster.local"
    - name: NO_PROXY
      value: "localhost,127.0.0.1,.cluster.local"
```

### 2. PD 分离部署配置
```yaml
# values-pd-separation.yaml
prefill:
  enabled: true
  replicas: 2
  resources:
    limits:
      huawei.com/ascend910c: 1
    requests:
      huawei.com/ascend910c: 1

decode:
  enabled: true
  replicas: 1
  resources:
    limits:
      huawei.com/ascend910c: 1
    requests:
      huawei.com/ascend910c: 1

proxy:
  enabled: true
  replicas: 1
  service:
    type: LoadBalancer
    port: 7000
```

安装：
```bash
helm install my-omniinfer-pd /home/jahentao/Workspace/gitee/omniinfer/charts/omniinfer -f values-pd-separation.yaml
```

### 2. 性能优化配置
```yaml
# 性能调优参数
prefill:
  resources:
    limits:
      huawei.com/ascend910c: 1
      cpu: "8"
      memory: "32Gi"
    requests:
      huawei.com/ascend910c: 1
      cpu: "4"
      memory: "16Gi"

decode:
  resources:
    limits:
      huawei.com/ascend910c: 1
      cpu: "8"
      memory: "32Gi"
    requests:
      huawei.com/ascend910c: 1
      cpu: "4"
      memory: "16Gi"

# 增加 batch size
prefill:
  args:
    - "--host"
    - "0.0.0.0"
    - "--port"
    - "8300"
    - "--model"
    - "$(MODEL_PATH)"
    - "--tensor-parallel-size"
    - "1"
    - "--dtype"
    - "bfloat16"
    - "--max-model-len"
    - "4096"
    - "--trust_remote_code"
    - "--gpu_memory_utilization"
    - "0.9"
    - "--enforce-eager"
    - "--block_size"
    - "128"
    - "--served-model-name"
    - "$(MODEL_NAME)"
    - "--distributed-executor-backend"
    - "mp"
    - "--max-num-batched-tokens"
    - "40000"  # 增加批处理大小
    - "--max-num-seqs"
    - "256"    # 增加大序列数
```

## 测试和验证

### 1. API 测试
安装完成后，可以使用 curl 测试 API：
```bash
# 获取服务 IP
export PROXY_IP=$(kubectl get svc my-omniinfer-proxy -o jsonpath='{.status.loadBalancer.ingress[0].ip}')

# 发送测试请求
curl -X POST http://$PROXY_IP:7000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "default-model","temperature":0,"max_tokens":50,"prompt": "how are you?", "stream":true,"stream_options": {"include_usage": true,"continuous_usage_stats": true}}'
```

### 2. 健康检查
通过代理的健康端点检查服务状态：
```bash
curl http://$PROXY_IP:7000/health
```

## 故障排除

### 1. 检查 NPU 设备可用性
```bash
kubectl describe nodes | grep huawei.com/ascend910c
```

### 2. 检查 Pod 状态
```bash
kubectl get pods -l app.kubernetes.io/instance=my-omniinfer -o wide
```

### 3. 查看详细日志
```bash
kubectl logs -l app.kubernetes.io/instance=my-omniinfer,component=prefill -f
kubectl logs -l app.kubernetes.io/instance=my-omniinfer,component=decode -f
kubectl logs -l app.kubernetes.io/instance=my-omniinfer,component=proxy -f
```

更多信息请参考 [Omni-Infer 官方文档](https://gitee.com/omniai/omniinfer)