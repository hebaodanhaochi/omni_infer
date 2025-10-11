# OmniInfer Helm Chart

OmniInfer是一个专为华为昇腾NPU平台定制的强大推理加速工具集，完全兼容业界主流的开源大模型推理框架，旨在提供高性能、企业级推理能力。

## Chart 特性

- 支持PD（Prefill/Decode）分离架构
- 自动扩缩容支持
- 健康检查探针
- NPU资源调度和设备挂载
- 服务网格和负载均衡

## 安装

```bash
# 添加仓库
helm repo add omniinfer https://your-harbor-repo/omniinfer

# 安装 chart
helm install my-release deploy/k8s/charts/omniinfer
```

## 配置

### 基本配置参数

| 参数 | 描述 | 默认值 |
|------|------|--------|
| `image.repository` | 镜像仓库 | `swr.cn-southwest-2.myhuaweicloud.com/omni-ai/omniinfer` |
| `image.tag` | 镜像标签 | `202506272026` |
| `image.pullPolicy` | 镜像拉取策略 | `IfNotPresent` |

### 预填服务配置 (Prefill)

| 参数 | 描述 | 默认值 |
|------|------|--------|
| `prefill.enabled` | 启用预填服务 | `true` |
| `prefill.replicas` | 预填服务副本数 | `1` |
| `prefill.resources` | 预填服务资源限制 | 见下方 |
| `prefill.hostNetwork` | 使用主机网络 | `true` |

### 解码服务配置 (Decode)

| 参数 | 描述 | 默认值 |
|------|------|--------|
| `decode.enabled` | 启用解码服务 | `true` |
| `decode.replicas` | 解码服务副本数 | `1` |
| `decode.resources` | 解码服务资源限制 | 见下方 |
| `decode.hostNetwork` | 使用主机网络 | `true` |

### 代理服务配置 (Proxy)

| 参数 | 描述 | 默认值 |
|------|------|--------|
| `proxy.enabled` | 启用代理服务 | `true` |
| `proxy.replicas` | 代理服务副本数 | `1` |
| `proxy.service.type` | 代理服务类型 | `LoadBalancer` |
| `proxy.service.port` | 代理服务端口 | `7000` |

### 资源配置示例

```yaml
prefill:
  resources:
    limits:
      huawei.com/ascend910c: 1
    requests:
      huawei.com/ascend910c: 1

decode:
  resources:
    limits:
      huawei.com/ascend910c: 1
    requests:
      huawei.com/ascend910c: 1
```

### 自动缩放配置

Prefill、Decode和Proxy服务都支持自动缩放：

```yaml
prefill:
  autoscaling:
    enabled: true
    minReplicas: 1
    maxReplicas: 5
    targetCPUUtilizationPercentage: 80
    targetMemoryUtilizationPercentage: 80
```

### 持久化存储配置

```yaml
persistence:
  enabled: true
  size: 100Gi
  accessModes:
    - ReadOnlyMany
  storageClassName: ""
  existingClaim: ""
```

## 自定义示例

### 完整部署示例

```bash
helm install my-omniinfer deploy/k8s/charts/omniinfer \
  --set image.tag="latest" \
  --set prefill.replicas=2 \
  --set decode.replicas=2 \
  --set proxy.replicas=2
```

### 在values文件中自定义

创建一个 `custom-values.yaml` 文件：

```yaml
image:
  tag: "custom-20250924"

prefill:
  enabled: true
  replicas: 2
  resources:
    limits:
      huawei.com/ascend910c: 2
    requests:
      huawei.com/ascend910c: 2

decode:
  enabled: true
  replicas: 2
  resources:
    limits:
      huawei.com/ascend910c: 2
    requests:
      huawei.com/ascend910c: 2

proxy:
  enabled: true
  replicas: 2
  autoscaling:
    enabled: true
    minReplicas: 1
    maxReplicas: 3

persistence:
  enabled: true
  size: 200Gi
```

使用自定义values文件部署:

```bash
helm install my-release deploy/k8s/charts/omniinfer -f custom-values.yaml
```

## 服务访问

安装完成后，可以通过以下方式访问服务：

- API端口: 7000 (通过proxy服务)
- 预填服务端口: 8300
- 解码服务端口: 8301

## 升级

```bash
helm upgrade my-release deploy/k8s/charts/omniinfer
```

## 卸载

```bash
helm uninstall my-release
```