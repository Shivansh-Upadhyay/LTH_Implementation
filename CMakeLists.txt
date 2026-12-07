
cmake_minimum_required(VERSION 3.16)

project(LTH_Implementation
    VERSION 0.1.0
    LANGUAGES CXX
)

# C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Locate NNLib
set(NNLIB_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../NNLib"
    CACHE PATH "Path to the NNLib project"
)

if(NOT EXISTS "${NNLIB_ROOT}/CMakeLists.txt")
    message(FATAL_ERROR
        "NNLib not found at: ${NNLIB_ROOT}\n"
        "Configure with -DNNLIB_ROOT=/path/to/NNLib"
    )
endif()

# Include NNLib as a dependency
add_subdirectory(
    "${NNLIB_ROOT}"
    "${CMAKE_BINARY_DIR}/NNLib"
    EXCLUDE_FROM_ALL
)

# Main executable
add_executable(lth_i src/main.cpp)
target_include_directories(lth_i PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(lth_i PRIVATE nnlib::nnlib)

add_executable(lth_i_imp src/imp_main.cpp)
target_include_directories(lth_i_imp PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(lth_i_imp PRIVATE nnlib::nnlib)

add_executable(lth_i_reinit_control
    src/reinit_control_main.cpp
)

target_include_directories(lth_i_reinit_control
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(lth_i_reinit_control
    PRIVATE
        nnlib::nnlib
)

add_executable(test_core
    tests/test_core.cpp
)

target_include_directories(test_core
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(test_core
    PRIVATE
        nnlib::nnlib
)


add_executable(lth_i_sparse_benchmark
    src/sparse_benchmark.cpp
)

target_include_directories(lth_i_sparse_benchmark
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(lth_i_sparse_benchmark
    PRIVATE
        nnlib::nnlib
)


enable_testing()
add_test(NAME core_tests COMMAND test_core)

# Compiler warnings
if(MSVC)
    target_compile_options(lth_i PRIVATE /W4)
    target_compile_options(lth_i_imp PRIVATE /W4)
else()
    target_compile_options(lth_i PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_options(lth_i_imp PRIVATE -Wall -Wextra -Wpedantic)
endif()
