cmake_minimum_required(VERSION 3.10)
project(ExpertActivationProject)

# --- 1. General Settings and Dependencies ---

# Find Google Test
find_package(GTest REQUIRED)
if(NOT GTest_FOUND)
    message(FATAL_ERROR "Google Test not found. Please install gtest and gmock.")
endif()

# Set C++ Standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Compiler Flags
add_compile_options(-Wall -g)

# Find Python (required by pybind11)
# We specify the executable to ensure consistency.
set(Python3_EXECUTABLE "/usr/bin/python")
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
if(NOT Python3_FOUND)
    message(FATAL_ERROR "Python3 not found")
endif()

# Define a CMake option to control hardware test builds
option(BUILD_HARDWARE_TESTS "Build tests that require NPU hardware and Ascend libraries" OFF)


# --- 2. Find Include Paths (without applying them globally) ---

# Find pybind11, but only store its path in a variable for later use.
set(PYBIND11_INCLUDE_DIRS_INTERNAL "")
find_package(pybind11 QUIET)
if(pybind11_FOUND)
    set(PYBIND11_INCLUDE_DIRS_INTERNAL ${pybind11_INCLUDE_DIRS})
    message(STATUS "Found pybind11 via find_package: ${pybind11_INCLUDE_DIRS}")
else()
    # Fallback logic to find pybind11 manually in site-packages
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import site; print(site.getsitepackages()[0])"
        OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    set(MANUAL_PYBIND11_PATH "${PYTHON_SITE_PACKAGES}/pybind11/include")

    if(EXISTS "${MANUAL_PYBIND11_PATH}/pybind11/pybind11.h")
        set(PYBIND11_INCLUDE_DIRS_INTERNAL ${MANUAL_PYBIND11_PATH})
        message(STATUS "Found pybind11 in site-packages: ${PYBIND11_INCLUDE_DIRS_INTERNAL}")
    else()
        message(FATAL_ERROR "Could not find pybind11 include directory.")
    endif()
endif()

# Find Ascend toolkit path.
set(ASCEND_TOOLKIT_PATH $ENV{ASCEND_TOOLKIT_HOME})
if(NOT ASCEND_TOOLKIT_PATH)
    set(ASCEND_POSSIBLE_PATHS
        "/usr/local/Ascend/latest/aarch64-linux"
        "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux"
        "/usr/local/Ascend/ascend-toolkit/latest/arm64-linux"
    )
    foreach(PATH ${ASCEND_POSSIBLE_PATHS})
        if(EXISTS "${PATH}/include/acl/acl.h")
            set(ASCEND_TOOLKIT_PATH ${PATH})
            break()
        endif()
    endforeach()
endif()

if(NOT EXISTS "${ASCEND_TOOLKIT_PATH}/include")
    message(WARNING "Ascend include directory not found. Hardware tests will likely fail to build.")
endif()


# --- 3. Define Unit Test Target (No Hardware Required) ---

# These source files use mocked ACL/HCCL functions and do not depend on real hardware.
set(UNIT_TEST_SOURCES
    test_distribution.cpp
    test_placement_manager.cpp
    test_expert_load_balancer.cpp
    test_dynamic_eplb_greedy.cpp
    # Corresponding implementation files
    ../distribution.cpp
    ../placement_manager.cpp
    ../expert_load_balancer.cpp
    ../dynamic_eplb_greedy.cpp
    # Other potential non-hardware-intensive dependencies
    ../placement_mapping.cpp
    ../expert_activation.cpp
    ../tensor.cpp
)

add_executable(unit_tests ${UNIT_TEST_SOURCES})

# Add all necessary include directories specifically for this target.
target_include_directories(unit_tests PRIVATE
    # For Python.h
    ${Python3_INCLUDE_DIRS}
    # For pybind11
    ${PYBIND11_INCLUDE_DIRS_INTERNAL}
    # For acl/acl.h, hccl/hccl.h, etc.
    ${ASCEND_TOOLKIT_PATH}/include
    # For project's own headers
    ${CMAKE_SOURCE_DIR}/../include
    ${CMAKE_SOURCE_DIR}/..
)

# Link libraries for unit tests (Note: no Ascend libs here).
target_link_libraries(unit_tests PRIVATE
    GTest::gtest
    GTest::gtest_main
    GTest::gmock
    GTest::gmock_main
    rt
    ${Python3_LIBRARIES}
)

message(STATUS "Configured 'unit_tests' target. Run with 'ctest -R unit_tests'.")


# --- 4. Define Hardware Integration Test Target (Requires NPU) ---

if(BUILD_HARDWARE_TESTS)
    message(STATUS "BUILD_HARDWARE_TESTS is ON. Configuring hardware integration tests.")

    # Find Ascend libraries only when needed.
    find_library(ASCEND_ASCENDCL_LIB ascendcl HINTS ${ASCEND_TOOLKIT_PATH}/lib64)
    find_library(ASCEND_HCCL_LIB hccl HINTS ${ASCEND_TOOLKIT_PATH}/lib64)
    if(NOT ASCEND_ASCENDCL_LIB OR NOT ASCEND_HCCL_LIB)
        message(FATAL_ERROR "Could not find Ascend libraries (ascendcl or hccl) in ${ASCEND_TOOLKIT_PATH}/lib64. "
                            "Hardware tests cannot be built.")
    endif()

    # These test files interact directly with hardware and require real Ascend libraries.
    set(HARDWARE_TEST_SOURCES
        test_tensor.cpp
        test_moe_weights.cpp
        test_placement_mapping.cpp
        test_placement_optimizer.cpp
        test_expert_activation.cpp
        # Include all implementation files to satisfy dependencies.
        ../distribution.cpp
        ../placement_manager.cpp
        ../placement_mapping.cpp
        ../dynamic_eplb_greedy.cpp
        ../placement_optimizer.cpp
        ../expert_activation.cpp
        ../tensor.cpp
        ../moe_weights.cpp
        ../expert_load_balancer.cpp
    )

    add_executable(hardware_tests ${HARDWARE_TEST_SOURCES})

    # Add all necessary include directories specifically for this target.
    target_include_directories(hardware_tests PRIVATE
        # For Python.h
        ${Python3_INCLUDE_DIRS}
        # For pybind11
        ${PYBIND11_INCLUDE_DIRS_INTERNAL}
        # For acl/acl.h, hccl/hccl.h, etc.
        ${ASCEND_TOOLKIT_PATH}/include
        # For project's own headers
        ${CMAKE_SOURCE_DIR}/../include
        ${CMAKE_SOURCE_DIR}/..
    )

    # Link libraries for hardware tests (including real Ascend libs).
    target_link_libraries(hardware_tests PRIVATE
        GTest::gtest
        GTest::gtest_main
        GTest::gmock
        GTest::gmock_main
        rt
        ${Python3_LIBRARIES}
        ${ASCEND_ASCENDCL_LIB}
        ${ASCEND_HCCL_LIB}
    )

    message(STATUS "Configured 'hardware_tests' target. Run with 'ctest -R hardware_tests'.")

else()
    message(STATUS "BUILD_HARDWARE_TESTS is OFF. Skipping hardware integration tests.")
endif()


# --- 5. Debug Information Output ---
message(STATUS "Python3 Executable: ${Python3_EXECUTABLE}")
message(STATUS "Python3 Include Dirs: ${Python3_INCLUDE_DIRS}")
message(STATUS "Python3 Libraries: ${Python3_LIBRARIES}")
message(STATUS "Pybind11 Include Dirs (Internal): ${PYBIND11_INCLUDE_DIRS_INTERNAL}")
message(STATUS "Ascend Toolkit Path: ${ASCEND_TOOLKIT_PATH}")