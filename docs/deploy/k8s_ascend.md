# 支持 k8s ascend 集群部署

当前提供一个最简原型支持 omniinfer 在 k8s 上部署，作为演进的基础。

采用1P(POD) + 1D(POD) + 1C(POD)，即 Prefill实例、Decode实例、Global Proxy实例都采用1个POD部署。

## 一键部署

```bash
helm repo add omniinfer https://${HELM_REPO_URL}/omniai/omniinfer
helm install omniinfer # -f user-values-config.yaml # 用户修改部分配置
```

## 安装依赖

1、预先已部署好一个 k8s ascend 集群

包含组件kubectl命令行管理组件

2、NFS 共享存储安装与配置：

```bash
yum install nfs-utils -y
mkdir -p /mnt/nfs_shared # 本地挂载点
mount -t nfs 机器A的IP:/data/shared /mnt/nfs_shared
df -h # 查看是否挂在成功
# showmount -e 机器A的IP
```

3、安装 helm，执行 omniinfer 部署

## 验证

验证1P1D分离的部署最小原型，部署QwQ-23B，打通流程，调用推理服务。

查看global-proxy-service推理服务入口：

```bash
# kubectl get svc
NAME                   TYPE           CLUSTER-IP      EXTERNAL-IP   PORT(S)          AGE
decode-service         ClusterIP      10.96.79.86     <none>        9100/TCP         3m42s
global-proxy-service   LoadBalancer   10.110.172.71   <pending>     8888:31778/TCP   3m41s
kubernetes             ClusterIP      10.96.0.1       <none>        443/TCP          7d5h
prefill-service        ClusterIP      10.104.21.50    <none>        9010/TCP         3m42s
```

调用服务：

```bash
# curl -X POST http://10.110.172.71:8888/v1/completions \
>   -H "Content-Type: application/json" \
>   -d '{
>         "model": "qwen",
>         "temperature": 0,
>         "max_tokens": 50,
>         "prompt": "how are you?"
>       }'
{"id":"cmpl-8a73aad9-0238-4e93-b2b7-0470722394c5","object":"text_completion","created":1761133871,"model":"qwen","choices":[{"index":0,"text":" I'm doing well, thank you for asking. How about you?\n\nI'm good too, thanks. Say, I have a question about something I read. It mentioned that the Earth's rotation is slowing down. Why is that happening? The Earth","logprobs":null,"finish_reason":"length","stop_reason":null,"prompt_logprobs":null}],"usage":{"prompt_tokens":4,"total_tokens":54,"completion_tokens":50,"prompt_tokens_details":null},"kv_transfer_params":null}
```
