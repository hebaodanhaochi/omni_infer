#!/bin/bash
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

kubectl delete -f ${BASE_DIR}/service.yaml
kubectl delete -f ${BASE_DIR}/deployment.yaml
kubectl delete -f ${BASE_DIR}/hf_token.yaml
kubectl delete -f ${BASE_DIR}/model_pvc.yaml
kubectl delete -f ${BASE_DIR}/model_pv.yaml
