cmake_minimum_required(VERSION 3.10)
project(ExpertActivationProject)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 编译器标志
add_compile_options(-Wall -g)

# 查找当前 Python 环境，明确指定路径
set(Python3_ROOT_DIR "/home/ma-user/anaconda3/envs/PyTorch-2.1.0")
set(Python3_EXECUTABLE "/usr/bin/python")
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
if(NOT Python3_FOUND)
    message(FATAL_ERROR "Python3 not found")
endif()

# 动态获取 Python 相关路径和库
set(PYTHON_INCLUDE_DIRS ${Python3_INCLUDE_DIRS})
set(PYTHON_LIBRARIES ${Python3_LIBRARIES})
set(PYTHON_LIBRARY_DIRS ${Python3_LIBRARY_DIRS})

# 支持 Ascend 的动态路径（通过环境变量或候选路径）
set(ASCEND_TOOLKIT_PATH $ENV{ASCEND_TOOLKIT_PATH})
if(NOT ASCEND_TOOLKIT_PATH)
    set(ASCEND_POSSIBLE_PATHS
        "/usr/local/Ascend/latest/aarch64-linux"
        "/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux"
        "/usr/local/Ascend/ascend-toolkit/latest/arm64-linux"
    )
    foreach(PATH ${ASCEND_POSSIBLE_PATHS})
        if(EXISTS "${PATH}/include/acl/acl.h")
            set(ASCEND_TOOLKIT_PATH ${PATH})
            message(STATUS "Found Ascend toolkit at: ${ASCEND_TOOLKIT_PATH}")
            break()
        endif()
    endforeach()
    if(NOT ASCEND_TOOLKIT_PATH)
        message(FATAL_ERROR "Could not find acl/acl.h in any of the paths: ${ASCEND_POSSIBLE_PATHS}. "
                            "Please set ASCEND_TOOLKIT_PATH environment variable or install the Ascend toolkit.")
    endif()
endif()

# 检查 Ascend 头文件
find_path(ASCEND_INCLUDE_DIR acl/acl.h HINTS ${ASCEND_TOOLKIT_PATH}/include)
if(NOT ASCEND_INCLUDE_DIR)
    message(FATAL_ERROR "Could not find acl/acl.h in ${ASCEND_TOOLKIT_PATH}/include. "
                        "Please verify Ascend toolkit installation or set ASCEND_TOOLKIT_PATH correctly.")
endif()

# 检查 Ascend 库
find_library(ASCEND_ASCENDCL_LIB ascendcl HINTS ${ASCEND_TOOLKIT_PATH}/lib64)
find_library(ASCEND_HCCL_LIB hccl HINTS ${ASCEND_TOOLKIT_PATH}/lib64)
if(NOT ASCEND_ASCENDCL_LIB OR NOT ASCEND_HCCL_LIB)
    message(FATAL_ERROR "Could not find Ascend libraries (ascendcl or hccl) in ${ASCEND_TOOLKIT_PATH}/lib64. "
                        "Please verify Ascend toolkit installation or set ASCEND_TOOLKIT_PATH correctly.")
endif()

# 包含目录
include_directories(
    /usr/local/include/gtest
    ${PYTHON_INCLUDE_DIRS}
    ${CMAKE_SOURCE_DIR}/../include
    ${CMAKE_SOURCE_DIR}/..
    ${ASCEND_INCLUDE_DIR}
)

# 查找 pybind11
find_package(pybind11 QUIET)
if(pybind11_FOUND)
    include_directories(${pybind11_INCLUDE_DIRS})
    message(STATUS "Found pybind11 via find_package: ${pybind11_INCLUDE_DIRS}")
else()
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
        set(PYBIND11_FALLBACK_DIR "/usr/local/lib/python3.11/site-packages/pybind11/include")
        if(EXISTS "${PYBIND11_FALLBACK_DIR}/pybind11/pybind11.h")
            set(PYBIND11_INCLUDE_DIR ${PYBIND11_FALLBACK_DIR})
            include_directories(${PYBIND11_INCLUDE_DIR})
            message(STATUS "Using fallback pybind11 path: ${PYBIND11_INCLUDE_DIR}")
        else()
            message(FATAL_ERROR "Could not find pybind11 include directory. Please install pybind11 with 'pip install pybind11' or specify -DPYBIND11_INCLUDE_DIR=/path/to/pybind11/include")
        endif()
    endif()
endif()

# 链接目录
link_directories(
    ${PYTHON_LIBRARY_DIRS}
    ${ASCEND_TOOLKIT_PATH}/lib64
)

# 链接的库
set(LIBS
    gtest
    gtest_main
    gmock
    gmock_main
    pthread
    rt
    ${Python3_LIBRARIES}
    ascendcl
    hccl
)

# 可执行文件
add_executable(test_placement
    test_dynamic_eplb_greedy.cpp
    test_placement_mapping.cpp
    test_tensor.cpp
    test_placement_optimizer.cpp
    test_expert_load_balancer.cpp
    test_moe_weights.cpp
    test_expert_activation.cpp
    test_distribution.cpp
    test_placement_manager.cpp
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

target_link_libraries(test_placement ${LIBS})

# 输出调试信息
message(STATUS "Python3 Root Dir: ${Python3_ROOT_DIR}")
message(STATUS "Python3 Executable: ${Python3_EXECUTABLE}")
message(STATUS "Python3 Include Dirs: ${PYTHON_INCLUDE_DIRS}")
message(STATUS "Python3 Libraries: ${PYTHON_LIBRARIES}")
message(STATUS "Pybind11 Include Dir: ${PYBIND11_INCLUDE_DIR}")
message(STATUS "Ascend Toolkit Path: ${ASCEND_TOOLKIT_PATH}")
message(STATUS "Ascend Include Dir: ${ASCEND_INCLUDE_DIR}")
message(STATUS "Ascend ascendcl Lib: ${ASCEND_ASCENDCL_LIB}")
message(STATUS "Ascend hccl Lib: ${ASCEND_HCCL_LIB}")