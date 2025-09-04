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
        echo -e "\033[32mcmake installed successfully.\033[0m"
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

# Function to build the C++ library
setup_omni_placement_clib() {
    echo "Setting up omni_placement C++ library"
    safe_cd "${SOURCE_ROOT}/omni_placement/cpp"

    python3 setup.py build_ext --inplace || {
        echo -e "\033[31mError: Failed to build extension\033[0m"
        exit 1
    }
    echo -e "\033[32mC++ library setup completed\033[0m"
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

# Function to run C++ unit tests (now always performs a clean build)
run_cpp_unittest() {
    echo "Running C++ tests"
    safe_cd "${SOURCE_ROOT}/omni_placement/cpp/test"

    install_gtest
    
    # BEST PRACTICE: Always start with a clean build directory for predictable results.
    echo "Recreating a clean build directory for C++ tests..."
    if [ -d "build" ]; then
        rm -rf build
    fi
    mkdir -p build && safe_cd build

    echo "Configuring the project with cmake..."
    cmake .. || {
        echo -e "\033[31mError: cmake configuration failed\033[0m"
        exit 1
    }

    echo "Building the tests with make..."
    make || {
        echo -e "\033[31mError: Make failed for tests\033[0m"
        exit 1
    }

    echo "Executing the test binary..."
    ./test_placement || {
        echo -e "\033[31mError: test_placement execution failed\033[0m"
        exit 1
    }
    echo -e "\033[32mC++ tests completed successfully\033[0m"
    
    safe_cd ..
}

# Function to run Python tests with fixed test list
run_pytest() {
    local TEST_LIST="tests/test_moe_weights.py tests/test_ada_router_optimizer.py"
    echo "Running Python tests: $TEST_LIST"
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
# The 'clean' argument is no longer needed as the C++ build is always clean.
echo "Starting build and test process..."

check_dependencies
source ~/.bashrc

safe_cd "${SOURCE_ROOT}"

# Simplified execution flow
setup_omni_placement_clib
pip_install_omni_placement_whl
run_cpp_unittest
run_pytest

# Return to the directory where the script was started
safe_cd "$START_DIR"
echo -e "\033[32mBuild and test process finished.\033[0m"