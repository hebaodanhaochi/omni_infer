{{/*
Return the full image name in the format "repository:tag".
Usage: {{ include "omniinfer.image" (list .Values.image.repository .Values.image.tag) | quote }}
Parameters:
  - index 0: image repository (e.g. "registry-cbu.huawei.com/omniai_omniinfer/omni_infer-a3-arm")
  - index 1: image tag (e.g. "release_v0.5.0_20250924")
Defaults:
  - repository defaults to empty string
  - tag defaults to "latest"
*/}}
{{- define "omniinfer.image" -}}
{{- $repository := default "" (index . 0) -}}
{{- $tag := default "latest" (index . 1) -}}
{{- printf "%s:%s" $repository $tag -}}
{{- end -}}

{{/*
Return the replica count for a given role (e.g., "prefill" or "decode") from .Values.servingEngineSpec.modelSpec.
Usage:
  {{ include "omniinfer.replicaCountByRole" (dict "role" "prefill" "values" .Values) }}
*/}}
{{- define "omniinfer.replicaCountByRole" -}}
{{- $role := .role -}}
{{- $values := .values -}}
{{- $replicaCount := "0" -}}
{{- range $model := $values.servingEngineSpec.modelSpec -}}
  {{- if eq $model.role $role -}}
    {{- $replicaCount = printf "%.0f" $model.replicaCount -}}
    {{- break -}} {{/* 取第一个匹配项，通常每个 role 只应有一个 */}}
  {{- end -}}
{{- end -}}
{{- $replicaCount -}}
{{- end -}}

{{/*
Return the resources configuration for a given role (e.g., "prefill" or "decode") from .Values.servingEngineSpec.modelSpec.
Usage:
  {{ include "omniinfer.resourcesByRole" (dict "role" "prefill" "values" .Values) }}
*/}}
{{- define "omniinfer.resourcesByRole" -}}
{{- $role := .role -}}
{{- $values := .values -}}
{{- $resources := dict -}}
{{- range $model := $values.servingEngineSpec.modelSpec -}}
  {{- if eq $model.role $role -}}
    {{- $resources = $model.resources -}}
    {{- break -}} {{/* 取第一个匹配项 */}}
  {{- end -}}
{{- end -}}
{{- if $resources -}}
{{- toYaml $resources | nindent 10 -}}
{{- else -}}
{{- /* 如果没有找到匹配的role，返回空字典 */ -}}
{{- toYaml (dict) | nindent 10 -}}
{{- end -}}
{{- end -}}

{{/*
Create a default fully qualified app name.
We truncate at 63 chars because some Kubernetes name fields are limited to this (by the DNS naming spec).
If release name contains chart name it will be used as a full name.
*/}}
{{- define "omniinfer.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "omniinfer.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "omniinfer.labels" -}}
helm.sh/chart: {{ include "omniinfer.chart" . }}
{{ include "omniinfer.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "omniinfer.selectorLabels" -}}
app.kubernetes.io/name: {{ include "omniinfer.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
Create the name of the service account to use
*/}}
{{- define "omniinfer.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "omniinfer.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}