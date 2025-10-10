kubectl apply -f deploy1.yaml
# 拷贝挂载模型
# kubectl exec -it t00574156-test-omininfer-deploy-58ffd6676-sqszj -- mkdir -p /data/l00943845/model
# kubectl cp /data/l00943845/model/Qwen2.5-0.5B/ t00574156-test-omininfer-deploy-58ffd6676-sqszj:/data/l00943845/model/
# 进入容器启动api_server，调用推理服务