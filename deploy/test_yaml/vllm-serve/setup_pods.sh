kubectl apply -f hf_token.yaml
kubectl apply -f model_pv.yaml
kubectl apply -f model_pvc.yaml
kubectl apply -f deployment.yaml
kubectl apply -f service.yaml