# OmniInfer Helm Chart

This Helm chart deploys the OmniInfer service based on vLLM with Huawei Ascend NPU support.

## Prerequisites

- Kubernetes 1.19+
- Helm 3.0+

## Parameters

### Image Configuration

| Name                      | Description                                    | Value                                    |
| ------------------------- | ---------------------------------------------- | ---------------------------------------- |
| `image.repository`        | Image repository                               | `registry-cbu.huawei.com/omniai_omniinfer/omni_infer-a2-arm` |
| `image.tag`               | Image tag                                      | `release_v0.5.0_20250924`                |
| `image.command`           | Container launch command                       | `["/bin/sh", "-c"]`                      |
| `image.args`              | Container launch arguments                     | See `values.yaml`                        |

### Service Configuration

| Name                      | Description                                    | Value |
| ------------------------- | ---------------------------------------------- | ----- |
| `containerPort`           | Container port                                 | `8888` |
| `servicePort`             | Service port                                   | `80`  |

### Resource Configuration

| Name                      | Description                                    | Value |
| ------------------------- | ---------------------------------------------- | ----- |
| `resources.requests.cpu`  | CPU request                                    | `"6"` |
| `resources.requests.memory` | Memory request                               | `"6G"` |
| `resources.requests.huawei.com/Ascend910` | Ascend910 NPU request          | `"1"` |
| `resources.limits.cpu`    | CPU limit                                      | `"10"` |
| `resources.limits.memory` | Memory limit                                   | `"20G"` |
| `resources.limits.huawei.com/Ascend910` | Ascend910 NPU limit              | `"1"` |

### Node Configuration

| Name                      | Description                                    | Value |
| ------------------------- | ---------------------------------------------- | ----- |
| `nodeSelector`            | Node selector for NPU support                  | See `values.yaml` |

### Environment Variables

| Name                      | Description                                    | Value |
| ------------------------- | ---------------------------------------------- | ----- |
| `env`                     | Environment variables                          | See `values.yaml` |

## Usage

### Install

```bash
helm install my-omniinfer /path/to/omniinfer-chart
```

### Uninstall

```bash
helm uninstall my-omniinfer
```

### Configuration

You can override default values using a `values.yaml` file:

```bash
helm install my-omniinfer -f values.yaml /path/to/omniinfer-chart
```

## Architecture

This chart deploys:
- A Deployment with the OmniInfer service
- A Service to expose the inference endpoint
- A Secret for Hugging Face token
- PersistentVolume and PersistentVolumeClaim for model storage
- Required hostPath volumes for NPU access