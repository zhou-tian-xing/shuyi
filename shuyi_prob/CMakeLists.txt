# shuyi_prob: a traditional depth-first engine with a probabilistic
# territory evaluator.
#
# This tree is a *separate* engine.  It does not link the MCTS engine, the NN
# evaluator or the UI: it links the rules and one source file from the NNUE tree
# (the board that `shuyi_nnue` already validates against `shuyi::Position`), and
# nothing else.  The only exception is `prob_match`, an optional developer tool
# that can compile the policy network's CPU forward pass so it can play against
# the network's raw policy argmax; without that file the engine and its tests
# still build.
#
#   cmake -S shuyi_prob -B build/shuyi_prob -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/shuyi_prob -j 8
#   ctest --test-dir build/shuyi_prob --output-on-failure
#
# The umbrella build adds it through SHUYI_BUILD_PROB.
cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(shuyi_prob LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(SHUYI_PROB_TESTS "Build and register the probability engine tests" ON)
option(SHUYI_PROB_TOOLS "Build the developer tools (bench, move, match)" ON)
option(SHUYI_PROB_MATCH "Also build prob_match, which needs engine/src/nn.cpp" ON)

if(MSVC)
    add_compile_options(/utf-8)
else()
    add_compile_options(-finput-charset=UTF-8)
endif()

if(NOT TARGET shuyi_core)
    add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../core ${CMAKE_CURRENT_BINARY_DIR}/shuyi_core)
endif()

set(SHUYI_PROB_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include)
set(SHUYI_PROB_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(SHUYI_NNUE_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../shuyi_nnue/include)
set(SHUYI_ENGINE_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../engine/include)

# The search board is `shuyi_nnue`'s, which is the rules implementation already
# tested against shuyi::Position.  Compiling the one translation unit here keeps
# this tree independent of the NNUE CMake project (its net, its tests and its
# training artefacts are not part of this engine) while still reusing the code.
add_library(shuyi_prob_rules STATIC ${CMAKE_CURRENT_SOURCE_DIR}/../shuyi_nnue/src/board.cpp)
target_include_directories(shuyi_prob_rules PUBLIC ${SHUYI_NNUE_INCLUDE})
target_link_libraries(shuyi_prob_rules PUBLIC shuyi_core)
if(MSVC)
    target_compile_options(shuyi_prob_rules PRIVATE /W4)
else()
    target_compile_options(shuyi_prob_rules PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_library(shuyi_prob STATIC
    src/eval.cpp
    src/synergy.cpp
    src/state.cpp
    src/search.cpp
    src/endgame.cpp
)
target_include_directories(shuyi_prob PUBLIC ${SHUYI_PROB_INCLUDE})
target_link_libraries(shuyi_prob PUBLIC shuyi_prob_rules)
if(MSVC)
    target_compile_options(shuyi_prob PRIVATE /W4)
else()
    target_compile_options(shuyi_prob PRIVATE -Wall -Wextra -Wpedantic)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

# The protocol front end.  It is the same search as the tools, with the line
# protocol of protocol/ENGINE_PROTOCOL.md in front of it, so the UI can use it
# as a separate process.  It publishes only the search's own numbers: best
# move, PV, nodes, depth and score.
add_executable(shuyi_prob_engine src/protocol_main.cpp)
find_package(Threads REQUIRED)
target_link_libraries(shuyi_prob_engine PRIVATE shuyi_prob Threads::Threads)
if(MINGW)
    # This exe is shipped by itself in the release package; do not depend on
    # MinGW runtime DLLs being on the user's PATH.
    target_link_options(shuyi_prob_engine PRIVATE -static)
endif()
if(MSVC)
    target_compile_options(shuyi_prob_engine PRIVATE /W4)
else()
    target_compile_options(shuyi_prob_engine PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(SHUYI_PROB_TOOLS)
    add_executable(prob_bench tools/prob_bench.cpp)
    target_link_libraries(prob_bench PRIVATE shuyi_prob)

    add_executable(prob_move tools/prob_move.cpp)
    target_link_libraries(prob_move PRIVATE shuyi_prob)

    if(SHUYI_PROB_MATCH AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../engine/src/nn.cpp")
        # The policy network's CPU forward pass, compiled here and nothing else
        # from engine/: no MCTS, no protocol, no config.
        add_library(shuyi_prob_nn STATIC ${CMAKE_CURRENT_SOURCE_DIR}/../engine/src/nn.cpp)
        target_include_directories(shuyi_prob_nn PUBLIC ${SHUYI_ENGINE_INCLUDE})
        target_link_libraries(shuyi_prob_nn PUBLIC shuyi_core)
        find_package(OpenMP QUIET)
        if(OpenMP_CXX_FOUND)
            target_link_libraries(shuyi_prob_nn PUBLIC OpenMP::OpenMP_CXX)
        endif()
        add_executable(prob_match tools/prob_match.cpp)
        target_link_libraries(prob_match PRIVATE shuyi_prob shuyi_prob_nn)
    endif()
endif()

if(SHUYI_PROB_TESTS)
    enable_testing()
    add_executable(shuyi_prob_tests
        tests/test_main.cpp
        tests/test_eval.cpp
        tests/test_synergy.cpp
        tests/test_search.cpp
        tests/test_endgame.cpp
    )
    target_link_libraries(shuyi_prob_tests PRIVATE shuyi_prob)
    target_compile_definitions(shuyi_prob_tests PRIVATE
        SHUYI_PROB_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME shuyi_prob_tests COMMAND shuyi_prob_tests)

    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME shuyi_prob_engine_protocol
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/tests/prob_engine_smoke.py
                    $<TARGET_FILE:shuyi_prob_engine>)
    endif()
endif()

install(TARGETS shuyi_prob_engine RUNTIME DESTINATION . COMPONENT prob)
install(FILES README.md DESTINATION . COMPONENT prob)
