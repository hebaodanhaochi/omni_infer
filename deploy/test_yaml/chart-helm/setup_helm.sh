#!/bin/bash

# Install the OmniInfer Helm chart
helm install omniinfer ./chart-helm

# Or with custom values
# helm install omniinfer ./chart-helm -f values.yaml

# To upgrade the chart
# helm upgrade omniinfer ./chart-helm

# To uninstall
# helm uninstall omniinfer

# Check the status of your release
# helm status omniinfer

# To check deployed resources
# kubectl get pods,svc,pv,pvc -l app=qwen2-5-0-5b