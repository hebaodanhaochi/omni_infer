cmake_minimum_required(VERSION 3.10)
project(ExpertActivationProject)

# --- 1. 通用设置和依赖项 ---

# 查找 Google Test
find_package(GTest REQUIRED)
if(NOT GTest_FOUND)
    message(FATAL_ERROR "Google Test not found. Please install gtest and gmock.")
endif()

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 编译器标志
add_compile_options(-Wall -g)

# 查找 Python (pybind11 可能需要)
set(Python3_EXECUTABLE "/usr/bin/python")
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
if(NOT Python3_FOUND)
    message(FATAL_ERROR "Python3 not found")
endif()

# 定义一个CMake选项来控制是否构建硬件测试
option(BUILD_HARDWARE_TESTS "Build tests that require NPU hardware and Ascend libraries" OFF)

# --- 2. 包含目录 (所有目标通用) ---

# 查找并包含 pybind11
find_package(pybind11 QUIET)
if(pybind11_FOUND)
    include_directories(${pybind11_INCLUDE_DIRS})
    message(STATUS "Found pybind11 via find_package: ${pybind11_INCLUDE_DIRS}")
else()
    # 手动查找 pybind11 的备用逻辑... (保持原样)
    if(NOT PYBIND11_INCLUDE_DIR)
        execute_process(
            COMMAND ${Python3_EXECUTABLE} -c "import site; print(site.getsitepackages()[0])"
            OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
            OUTPUT_STRIP_TRAILING_WHITESPACE
        )
        set(PYBIND11_INCLUDE_DIR "${PYTHON_SITE_PACKAGES}/pybind11/include")
    endif()
    if(EXISTS "${PYBIND11_INCLUDE_DIR}/pybind11/pybind11.h")
        include_directories(${PYBIND11_INCLUDE_DIR})
        message(STATUS "Found pybind11 in site-packages: ${PYBIND11_INCLUDE_DIR}")
    else()
        message(FATAL_ERROR "Could not find pybind11 include directory.")
    endif()
endif()

# 查找昇腾头文件路径 (所有目标都需要)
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

if(EXISTS "${ASCEND_TOOLKIT_PATH}/include")
    include_directories(${ASCEND_TOOLKIT_PATH}/include)
    message(STATUS "Found Ascend include directory: ${ASCEND_TOOLKIT_PATH}/include")
else()
    message(WARNING "Ascend include directory not found. Hardware tests will likely fail to build.")
endif()

# 添加项目自身的头文件路径
include_directories(
    ${CMAKE_SOURCE_DIR}/../include
    ${CMAKE_SOURCE_DIR}/..
)

# --- 3. 定义单元测试目标 (无需硬件) ---

# 这些源文件使用模拟的ACL/HCCL函数，不依赖真实硬件
set(UNIT_TEST_SOURCES
    test_distribution.cpp
    test_placement_manager.cpp
    # 纯算法测试也应在此处运行
    test_expert_load_balancer.cpp
    test_dynamic_eplb_greedy.cpp
    # 相关的实现文件
    ../distribution.cpp
    ../placement_manager.cpp
    ../expert_load_balancer.cpp
    ../dynamic_eplb_greedy.cpp
    # 其他可能被依赖的非硬件密集型实现
    ../placement_mapping.cpp
    ../expert_activation.cpp
    ../tensor.cpp
)

add_executable(unit_tests ${UNIT_TEST_SOURCES})

# 链接单元测试所需的库 (注意：此处没有昇腾库)
target_link_libraries(unit_tests PRIVATE
    GTest::gtest
    GTest::gtest_main
    GTest::gmock
    GTest::gmock_main
    rt
    ${Python3_LIBRARIES}
)

message(STATUS "Configured 'unit_tests' target. Run with 'ctest -R unit_tests'.")

# --- 4. 定义硬件集成测试目标 (需要NPU) ---

if(BUILD_HARDWARE_TESTS)
    message(STATUS "BUILD_HARDWARE_TESTS is ON. Configuring hardware integration tests.")

    # 仅在需要时查找昇腾库
    find_library(ASCEND_ASCENDCL_LIB ascendcl HINTS ${ASCEND_TOOLKIT_PATH}/lib64)
    find_library(ASCEND_HCCL_LIB hccl HINTS ${ASCEND_TOOLKIT_PATH}/lib64)
    if(NOT ASCEND_ASCENDCL_LIB OR NOT ASCEND_HCCL_LIB)
        message(FATAL_ERROR "Could not find Ascend libraries (ascendcl or hccl) in ${ASCEND_TOOLKIT_PATH}/lib64. "
                            "Hardware tests cannot be built.")
    endif()

    # 这些测试文件直接与硬件交互，需要真实的昇腾库
    set(HARDWARE_TEST_SOURCES
        test_tensor.cpp
        test_moe_weights.cpp
        test_placement_mapping.cpp
        test_placement_optimizer.cpp
        test_expert_activation.cpp
        # 包含所有实现文件，以确保所有依赖都得到满足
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

    # 链接硬件测试所需的库 (包括真实的昇腾库)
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

# --- 5. 调试信息输出 ---
message(STATUS "Python3 Executable: ${Python3_EXECUTABLE}")
message(STATUS "Python3 Include Dirs: ${Python3_INCLUDE_DIRS}")
message(STATUS "Python3 Libraries: ${Python3_LIBRARIES}")
message(STATUS "Pybind11 Include Dir: ${PYBIND11_INCLUDE_DIR}")
message(STATUS "Ascend Toolkit Path: ${ASCEND_TOOLKIT_PATH}")