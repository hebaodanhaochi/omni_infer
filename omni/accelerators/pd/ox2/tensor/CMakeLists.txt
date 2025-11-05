cmake_minimum_required(VERSION 3.12)
project(ARM64TensorConcat)

# 使用C++20标准
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 启用OpenMP
find_package(OpenMP REQUIRED)

# 设置优化标志 - 添加SVE支持
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64" OR CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
    # 检查是否支持SVE
    execute_process(
        COMMAND grep -q "sve" /proc/cpuinfo
        RESULT_VARIABLE SVE_SUPPORTED
    )
    
    if(SVE_SUPPORTED EQUAL 0)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -mcpu=native -march=armv8.2-a+sve")
        message(STATUS "Building for ARM64 with SVE support")
    else()
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -mcpu=native")
        message(STATUS "Building for ARM64 with NEON support")
    endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native")
    message(STATUS "Building for x86_64 architecture")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")
    message(STATUS "Building for generic architecture")
endif()

# 添加可执行文件
add_executable(tensor_concat main.cpp tensor_concat.cpp)

# 链接OpenMP
target_link_libraries(tensor_concat OpenMP::OpenMP_CXX)

# 设置包含目录
target_include_directories(tensor_concat PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# 显式设置C++20特性
target_compile_features(tensor_concat PRIVATE cxx_std_20)