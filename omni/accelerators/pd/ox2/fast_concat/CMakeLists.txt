cmake_minimum_required(VERSION 3.12)
project(SVEConcat)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 简化编译标志，避免冲突
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -fopenmp")

# 检查GCC版本和SVE支持
execute_process(
    COMMAND gcc -dumpversion
    OUTPUT_VARIABLE GCC_VERSION
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

# 只有GCC 10+才尝试使用SVE
if(GCC_VERSION VERSION_GREATER_EQUAL 10.0)
    execute_process(
        COMMAND grep -q "sve" /proc/cpuinfo
        RESULT_VARIABLE SVE_SUPPORTED
    )
    
    if(SVE_SUPPORTED EQUAL 0)
        # 尝试添加SVE支持，但不强制
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv8.2-a+sve")
        message(STATUS "Attempting to enable SVE support with GCC ${GCC_VERSION}")
    else()
        message(STATUS "SVE not supported in CPU")
    endif()
else()
    message(STATUS "GCC version ${GCC_VERSION} may not fully support SVE")
endif()

find_package(OpenMP REQUIRED)

add_executable(fast_concat main.cpp fast_concat.cpp)
target_link_libraries(fast_concat OpenMP::OpenMP_CXX)

target_include_directories(fast_concat PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})