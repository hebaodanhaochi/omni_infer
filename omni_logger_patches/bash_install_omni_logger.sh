#!/bin/bash
set -ex

OMNI_LOGGER_PATCH_ROOT=./omni_logger_patches
git checkout ba12f46586d07d3d029cbcc8b4edad259b440a5b
# omni logger patch
cd ../
git apply --whitespace=nowarn $OMNI_LOGGER_PATCH_ROOT/omni_logger_llmdatadist_connector_v1.patch
git apply --whitespace=nowarn $OMNI_LOGGER_PATCH_ROOT/omni_logger_npu_model_runner.patch

cd -
# vllm omni logger patch
cd ../infer_engines/vllm
VLLM_OMNI_LOGGER_PATCH_ROOT=../../omni_logger_patches/vllm_omni_logger_patches
git apply --whitespace=nowarn $VLLM_OMNI_LOGGER_PATCH_ROOT/vllm_omni_logger_serving_chat_1.patch
git apply --whitespace=nowarn $VLLM_OMNI_LOGGER_PATCH_ROOT/vllm_omni_logger_serving_engine_2.patch
git apply --whitespace=nowarn $VLLM_OMNI_LOGGER_PATCH_ROOT/vllm_omni_logger_omni_logger_3.patch
git apply --whitespace=nowarn $VLLM_OMNI_LOGGER_PATCH_ROOT/vllm_omni_logger_interface_4.patch
git apply --whitespace=nowarn $VLLM_OMNI_LOGGER_PATCH_ROOT/vllm_omni_logger_output_5.patch
git apply --whitespace=nowarn $VLLM_OMNI_LOGGER_PATCH_ROOT/vllm_omni_logger_scheduler_6.patch
git apply --whitespace=nowarn $VLLM_OMNI_LOGGER_PATCH_ROOT/vllm_omni_logger_core_7.patch
git apply --whitespace=nowarn $VLLM_OMNI_LOGGER_PATCH_ROOT/vllm_omni_logger_core_client_8.patch
git apply --whitespace=nowarn $VLLM_OMNI_LOGGER_PATCH_ROOT/vllm_omni_logger_output_processor_9.patch
cd -
