#!/bin/bash

START_DIR=$PWD
SOURCE_ROOT="$(dirname "$(dirname "$(realpath "$0")")")"

# Function to safely change directory
safe_cd() {
    cd "$1" || { echo -e "\033[31mError: Failed to cd into $1\033[0m"; exit 1; }
}

# Function to check for required tools and install cmake if missing
check_dependencies() {
    for cmd in unzip make python3 pytest; do
        if ! command -v "$cmd" &> /dev/null; then
            echo -e "\033[31mError: $cmd is not installed. Please install it.\033[0m"
            exit 1
        fi
    done
    if ! command -v cmake &> /dev/null; then
        echo -e "\033[33mWarning: cmake is not installed. Attempting to install cmake...\033[0m"
        yum install -y cmake || {
            echo -e "\033[31mError: Failed to install cmake using yum\033[0m"
            exit 1
        }
        echo -e "\033[32mcmake installed successfully\033[0m"
    fi
}

install_gtest() {
    local GOOGLE_TEST_VERSION="googletest-1.16.0"
    echo "Installing Google Test ${GOOGLE_TEST_VERSION}"
    local DEST="${SOURCE_ROOT}/omni/accelerators/placement/omni_planner/cpp/test/${GOOGLE_TEST_VERSION}"

    # 如果目录存在，先删除以强制重新安装
    if [ -d "$DEST" ]; then
        echo "Removing existing Google Test at $DEST to reinstall"
        rm -rf "$DEST"
    fi

    if [ ! -f "${GOOGLE_TEST_VERSION}.zip" ]; then
        echo -e "\033[31mError: ${GOOGLE_TEST_VERSION}.zip not found in $(pwd)\033[0m"
        exit 1
    fi

    unzip -n "${GOOGLE_TEST_VERSION}.zip" || {
        echo -e "\033[31mError: Failed to unzip ${GOOGLE_TEST_VERSION}.zip\033[0m"
        exit 1
    }

    safe_cd "$DEST"
    echo "Building Google Test in: $(pwd)"
    cmake -DCMAKE_INSTALL_PREFIX=/usr/local . && make && make install || {
        echo -e "\033[31mError: Google Test build/install failed. Check if sudo is allowed.\033[0m"
        exit 1
    }
    echo -e "\033[32mGoogle Test installed to /usr/local successfully\033[0m"

    safe_cd "${SOURCE_ROOT}/omni/accelerators/placement/omni_planner/cpp/test"
}

# Function to build the C++ library
setup_omni_planner_clib() {
    echo "Setting up omni_planner C++ library"
    safe_cd "${SOURCE_ROOT}/omni/accelerators/placement/omni_planner/cpp"

    python3 setup.py build_ext --inplace || {
        echo -e "\033[31mError: Failed to build extension\033[0m"
        exit 1
    }
    echo -e "\033[32mC++ library setup completed\033[0m"
}

# Function to pip install omni_planner
pip_install_omni_planner_whl() {
    safe_cd "${SOURCE_ROOT}/omni/accelerators/placement"
    pip install -e . || {
        echo -e "\033[31mError: Failed to pip install omni_planner\033[0m"
        exit 1
    }
    echo -e "\033[32momni_planner installed successfully\033[0m"
}

# Function to run C++ unit tests with optional clean parameter
run_cpp_unittest() {
    local clean_flag="$1"

    echo "Running C++ tests"
    safe_cd "${SOURCE_ROOT}/omni/accelerators/placement/omni_planner/cpp/test"

    install_gtest
    cmake .

    if [ "$clean_flag" = "clean" ]; then
        echo "Cleaning previous build..."
        make clean || {
            echo -e "\033[31mError: 'make clean' failed\033[0m"
            exit 1
        }
    fi

    make || {
        echo -e "\033[31mError: Make failed for tests\033[0m"
        exit 1
    }

    ./test_placement || {
        echo -e "\033[31mError: test_placement execution failed\033[0m"
        exit 1
    }
    echo -e "\033[32mC++ tests completed successfully\033[0m"
}

# Function to run Python tests with fixed test list
run_pytest() {
    local TEST_LIST="tests/test_moe_weights.py tests/test_ada_router_optimizer.py"
    echo "Running Python tests: $TEST_LIST"
    safe_cd "${SOURCE_ROOT}/omni/accelerators/placement"

    # Check if test files exist
    for test_file in $TEST_LIST; do
        if [ ! -f "$test_file" ]; then
            echo -e "\033[31mError: Test file $test_file not found\033[0m"
            exit 1
        fi
    done

    # Run specified tests
    pytest $TEST_LIST || {
        echo -e "\033[31mError: pytest failed on $TEST_LIST\033[0m"
        exit 1
    }
    echo -e "\033[32mPython unit tests finished\033[0m"
}

# Main execution
check_dependencies
source ~/.bashrc

# Change to placement directory
safe_cd "${SOURCE_ROOT}/omni/accelerators/placement"

if [ "$1" = "clean" ]; then
    setup_omni_planner_clib
    pip_install_omni_planner_whl
    run_cpp_unittest "clean"
    run_pytest
else
    setup_omni_planner_clib
    pip_install_omni_planner_whl
    run_cpp_unittest ""
    run_pytest
fi