#!/bin/bash
set -e

PATCH_ROOT=../../omni/adaptors/vllm/patches/

cd ./vllm
git checkout tags/v0.9.0
git apply --whitespace=nowarn $PATCH_ROOT/scheduler_kv_cache_manager_partial_kv_transfer_v0.9.0.patch
git apply --whitespace=nowarn $PATCH_ROOT/patch_support_trans_prefilled_token_for_chat_v0.9.0.patch
git apply --whitespace=nowarn $PATCH_ROOT/patch_pull_kv_before_scheduler_v0.9.0.patch
