#!/bin/bash

START_DIR=$PWD
# Get the absolute path of the directory where the script is located
SOURCE_ROOT="$(dirname "$(realpath "$0")")"

# Function to safely change directory
safe_cd() {
    cd "$1" || { echo -e "\033[31mError: Failed to cd into $1\033[0m"; exit 1; }
}

# Function to check for required tools and install cmake if missing
check_dependencies() {
    echo "Checking for required dependencies..."
    for cmd in unzip make python3 pytest; do
        if ! command -v "$cmd" &> /dev/null; then
            echo -e "\033[31mError: $cmd is not installed. Please install it.\033[0m"
            exit 1
        fi
    done

    if command -v cmake &> /dev/null; then
        echo -e "\033[32mFound existing cmake installation.\033[0m"
    else
        echo -e "\033[33mWarning: cmake is not installed. Attempting to install with yum...\033[0m"
        yum install -y cmake || {
            echo -e "\033[31mError: Failed to install cmake using yum. Please install it manually.\033[0m"
            exit 1
        }
        echo -e "\032mcmake installed successfully.\033[0m"
    fi
}

# Function to find and source the Ascend CANN environment script
source_ascend_env() {
    echo "Attempting to source Ascend CANN environment script..."
    # 定义昇腾套件的基础路径
    local ASCEND_TOOLKIT_PATH="/usr/local/Ascend/ascend-toolkit"
    # 初始化环境变量脚本路径变量
    local CANN_ENV_SCRIPT=""

    # 检查基础路径是否存在且为目录
    if [ -d "$ASCEND_TOOLKIT_PATH" ]; then
        # 首先，检查预期的默认位置
        if [ -f "$ASCEND_TOOLKIT_PATH/set_env.sh" ]; then
            CANN_ENV_SCRIPT="$ASCEND_TOOLKIT_PATH/set_env.sh"
        else
            # 如果默认位置没有，则在所有子目录中搜索 set_env.sh
            echo "Default set_env.sh not found. Searching in subdirectories of $ASCEND_TOOLKIT_PATH..."
            # 使用 find 命令查找，并通过 -print -quit 来获取第一个找到的结果并立即退出，以提高效率
            CANN_ENV_SCRIPT=$(find "$ASCEND_TOOLKIT_PATH" -name "set_env.sh" -type f -print -quit)
        fi
    fi

    # 检查是否找到了有效的 set_env.sh 文件路径
    if [ -n "$CANN_ENV_SCRIPT" ] && [ -f "$CANN_ENV_SCRIPT" ]; then
        # 如果找到了，就加载它
        echo "Sourcing Ascend CANN environment script: $CANN_ENV_SCRIPT"
        source "$CANN_ENV_SCRIPT"
    else
        # 如果最终没有找到，则打印警告信息并继续执行
        echo -e "\033[33mWarning: Ascend CANN environment script 'set_env.sh' not found in '$ASCEND_TOOLKIT_PATH' or its subdirectories. NPU detection and related hardware tests may fail.\033[0m"
    fi
}

# Function to check for a functional NPU using npu-smi
check_npu_presence() {
    # Check if npu-smi command exists and runs successfully
    if command -v npu-smi &> /dev/null && npu-smi info &> /dev/null; then
        echo -e "\033[32mNPU detected. Hardware integration tests will be enabled.\033[0m"
        return 0 # Return success (true)
    else
        echo -e "\033[33mWarning: NPU not detected or npu-smi command failed. Skipping hardware tests.\033[0m"
        return 1 # Return failure (false)
    fi
}


# Function to install Google Test and Google Mock if not found
install_gtest() {
    # 1. Check for system packages (gtest-devel and gmock-devel)
    if rpm -q gtest-devel &> /dev/null && rpm -q gmock-devel &> /dev/null; then
        echo -e "\033[32mFound system-installed 'gtest-devel' and 'gmock-devel'. Skipping local installation.\033[0m"
        return 0
    fi

    # 2. Check for manual installation (libgtest.a and libgmock.a)
    if [ -f /usr/local/lib/libgtest.a ] && [ -f /usr/local/lib/libgmock.a ]; then
        echo -e "\033[32mFound manually installed Google Test and Google Mock in /usr/local. Skipping local installation.\033[0m"
        return 0
    fi

    # 3. Last Resort: Install from source
    local GOOGLE_TEST_VERSION="googletest-1.16.0"
    echo "No system-wide Google Test/Mock found. Installing ${GOOGLE_TEST_VERSION} locally."
    local DEST_DIR="${SOURCE_ROOT}/omni_placement/cpp/test"
    local GTEST_SRC_DIR="${DEST_DIR}/${GOOGLE_TEST_VERSION}"

    safe_cd "${DEST_DIR}"

    if [ ! -f "${GOOGLE_TEST_VERSION}.zip" ]; then
        echo -e "\033[31mError: ${GOOGLE_TEST_VERSION}.zip not found in $(pwd)\033[0m"
        echo -e "\033[33mPlease ensure the gtest source zip is present before running.\033[0m"
        exit 1
    fi

    if [ ! -d "$GTEST_SRC_DIR" ]; then
        unzip -q -n "${GOOGLE_TEST_VERSION}.zip" -d "${DEST_DIR}" || {
            echo -e "\033[31mError: Failed to unzip ${GOOGLE_TEST_VERSION}.zip\033[0m"
            exit 1
        }
    fi

    safe_cd "$GTEST_SRC_DIR"
    echo "Building Google Test in: $(pwd)"
    
    mkdir -p build && safe_cd build

    cmake -DCMAKE_INSTALL_PREFIX=/usr/local .. && make && make install || {
        echo -e "\033[31mError: Google Test build/install failed. Check build permissions.\033[0m"
        exit 1
    }
    echo -e "\033[32mGoogle Test installed to /usr/local successfully\033[0m"

    safe_cd "${SOURCE_ROOT}/omni_placement/cpp/test"
}

# Function to pip install omni_placement
pip_install_omni_placement_whl() {
    safe_cd "${SOURCE_ROOT}"
    pip install -e . || {
        echo -e "\033[31mError: Failed to pip install omni_placement\033[0m"
        exit 1
    }
    echo -e "\033[32momni_placement installed successfully\033[0m"
}

# Function to run C++ tests with conditional hardware test build
run_cpp_tests() {
    echo "--- Running C++ Tests ---"
    safe_cd "${SOURCE_ROOT}/omni_placement/cpp/test"

    install_gtest
    
    # Always start with a clean build directory
    echo "Recreating a clean build directory for C++ tests..."
    if [ -d "build" ]; then
        rm -rf build
    fi
    mkdir -p build && safe_cd build

    # Determine if we should build hardware tests
    local CMAKE_OPTIONS=""
    if check_npu_presence; then
        CMAKE_OPTIONS="-DBUILD_HARDWARE_TESTS=ON"
    fi

    echo "Configuring the project with cmake... Options: ${CMAKE_OPTIONS:-None}"
    cmake ${CMAKE_OPTIONS} .. || {
        echo -e "\033[31mError: cmake configuration failed\033[0m"
        exit 1
    }

    echo "Building the tests with make..."
    make || {
        echo -e "\033[31mError: Make failed for tests\033[0m"
        exit 1
    }

    echo "--- Executing Unit Tests (No Hardware Required) ---"
    ./unit_tests || {
        echo -e "\033[31mError: C++ unit_tests execution failed\033[0m"
        exit 1
    }
    echo -e "\033[32mC++ unit tests completed successfully\033[0m"

    # Conditionally execute hardware tests if they were built
    if [ -f "./hardware_tests" ]; then
        echo "--- Executing Hardware Integration Tests (NPU Required) ---"
        ./hardware_tests || {
            echo -e "\033[31mError: C++ hardware_tests execution failed\033[0m"
            exit 1
        }
        echo -e "\033[32mC++ hardware tests completed successfully\033[0m"
    fi
    
    safe_cd ..
}

# Function to run Python tests with fixed test list
run_pytest() {
    local TEST_LIST="tests/test_moe_weights.py tests/test_ada_router_optimizer.py"
    echo "--- Running Python Tests ---"
    echo "Test list: $TEST_LIST"
    safe_cd "${SOURCE_ROOT}"

    for test_file in $TEST_LIST; do
        if [ ! -f "$test_file" ]; then
            echo -e "\033[31mError: Test file $test_file not found\033[0m"
            exit 1
        fi
    done

    pytest $TEST_LIST || {
        echo -e "\033[31mError: pytest failed on $TEST_LIST\033[0m"
        exit 1
    }
    echo -e "\033[32mPython unit tests finished\033[0m"
}

# --- Main execution ---
echo "Starting build and test process..."

check_dependencies

# Find and source the Ascend environment script
source_ascend_env

# It's generally better to avoid sourcing .bashrc in scripts. 
# If specific environment variables are needed, they should be set explicitly.
# source ~/.bashrc

safe_cd "${SOURCE_ROOT}"

# Simplified execution flow
pip_install_omni_placement_whl
run_cpp_tests
run_pytest

# Return to the directory where the script was started
safe_cd "$START_DIR"
echo -e "\033[32mBuild and test process finished.\033[0m"