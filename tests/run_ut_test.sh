#!/bin/bash

START_DIR=$PWD
SOURCE_ROOT="$(dirname "$(dirname "$(realpath "$0")")")"

# OmniPlacement build.sh to trigger unit test
bash "${SOURCE_ROOT}/omni/accelerators/placement/build.sh" "-ut"

python3 -m pytest -q tests