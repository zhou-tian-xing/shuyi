# shuyi_nnue: the pattern-codebook NNUE evaluator and its depth-first searcher.
#
# Every build of this tree writes *only* under its own binary directory, which is
# `build/shuyi_nnue` whether it is configured on its own or pulled in by the
# umbrella build.  Artifacts (models, corpora, logs) live in the repository's
# `runs/nnue`.
#
#   cmake -S shuyi_nnue -B build/shuyi_nnue -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/shuyi_nnue -j 8
#   ctest --test-dir build/shuyi_nnue --output-on-failure
#
# It is also added to the umbrella build through the SHUYI_BUILD_NNUE option.
cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(shuyi_nnue LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SHUYI_NNUE_TESTS "Build and register the NNUE tests" ON)
# Off by default for the same reason the engine keeps it off: on a small 9x9
# workload AVX-512 downclocking costs more than the wider vectors win.  The hot
# kernels carry their own AVX2/FMA target attributes and dispatch at runtime.
option(SHUYI_NNUE_NATIVE "Compile for the host CPU (-march=native / /arch:AVX2)" OFF)

set(SHUYI_NNUE_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(NOT TARGET shuyi_core)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../core ${CMAKE_CURRENT_BINARY_DIR}/shuyi_core)
endif()

if(MSVC)
    add_compile_options(/utf-8)
else()
    add_compile_options(-finput-charset=UTF-8)
endif()
if(SHUYI_NNUE_NATIVE)
    if(MSVC)
        add_compile_options(/arch:AVX2)
    else()
        add_compile_options(-march=native)
    endif()
endif()

# Everything lands in this tree's own binary directory: `build/shuyi_nnue` in the
# umbrella build, the -B directory when configured standalone.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

add_library(shuyi_nnue STATIC
    src/board.cpp
    src/features.cpp
    src/net.cpp
    src/search.cpp
    src/simd.cpp
)
target_include_directories(shuyi_nnue PUBLIC ${SHUYI_NNUE_INCLUDE})
target_link_libraries(shuyi_nnue PUBLIC shuyi_core)
if(MSVC)
    target_compile_options(shuyi_nnue PRIVATE /W4)
else()
    target_compile_options(shuyi_nnue PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(nnue_bench tools/nnue_bench.cpp)
target_link_libraries(nnue_bench PRIVATE shuyi_nnue)

add_executable(nnue_move tools/nnue_move.cpp)
target_link_libraries(nnue_move PRIVATE shuyi_nnue)

# The protocol front end: same line protocol as shuyi_engine.exe, so the arena,
# the leaderboard and the UI can rate this searcher in the same pool.
add_executable(shuyi_nnue_engine tools/nnue_engine.cpp)
target_link_libraries(shuyi_nnue_engine PRIVATE shuyi_nnue)

if(SHUYI_NNUE_TESTS)
    enable_testing()
    add_executable(shuyi_nnue_tests
        tests/test_main.cpp
        tests/test_pattern.cpp
        tests/test_board.cpp
        tests/test_features.cpp
        tests/test_net.cpp
        tests/test_search.cpp
    )
    target_link_libraries(shuyi_nnue_tests PRIVATE shuyi_nnue)
    target_compile_definitions(shuyi_nnue_tests PRIVATE
        SHUYI_NNUE_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME shuyi_nnue_tests COMMAND shuyi_nnue_tests)

    # Cross-language parity: Python writes a random model and the expected
    # outputs, the C++ tool recomputes them.  Skipped when Python is absent.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME shuyi_nnue_python
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/python/tests/test_parity.py
                    --nnue-move $<TARGET_FILE:nnue_move>
                    --workdir ${CMAKE_CURRENT_BINARY_DIR}/nnue_parity)
    # The encoding itself is testable without torch or numpy being new: keep it
    # separate so a missing heavy dependency never hides an encoding regression.
        add_test(NAME shuyi_nnue_patterns
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/python/tests/test_patterns.py)
        # Torch-only regressions: the global modulation must actually receive
        # gradients (old checkpoints stalled at zero), and the v7 value options
        # must keep their shapes/conditioning.
        add_test(NAME shuyi_nnue_model_options
                COMMAND ${Python3_EXECUTABLE}
                        ${CMAKE_CURRENT_SOURCE_DIR}/python/tests/test_model_options.py)
    endif()
endif()
