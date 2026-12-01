# numerith_onnx: isolated ONNX score-network route.
#
# This tree is deliberately independent of the main engine's model format and
# search library.  It links core/ for the rules, and compiles the main engine's
# exact endgame solver and protocol JSON writer through small local bridges (so
# Ninja does not have to create object paths under the repository's non-ASCII
# directory).  onnxruntime.dll is loaded at *runtime* by hand, with no import
# library: a missing DLL is an error message, not a link failure.
#
#   cmake -S numerith_onnx -B numerith_onnx/build -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build numerith_onnx/build -j 8
#   ctest --test-dir numerith_onnx/build --output-on-failure
cmake_minimum_required(VERSION 3.20)
project(numerith_onnx LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

if(MSVC)
    add_compile_options(/utf-8)
else()
    add_compile_options(-finput-charset=UTF-8 -Wall -Wextra -Wpedantic)
    if(MINGW)
        # ORT's 1.22 C header spells the calling convention `_stdcall`, which
        # MSVC knows as a keyword but GCC/MinGW does not.  Map it for the C API
        # declarations; on x64 the convention is the same anyway.
        add_compile_definitions(_stdcall=__stdcall)
    endif()
endif()

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../core ${CMAKE_BINARY_DIR}/core)

set(NUMERITH_ONNX_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/runtime/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../core/include
    ${CMAKE_CURRENT_SOURCE_DIR}/../engine/include)

add_library(numerith_onnx_backend STATIC src/onnx_net.cpp)
target_include_directories(numerith_onnx_backend PUBLIC ${NUMERITH_ONNX_INCLUDES})
target_link_libraries(numerith_onnx_backend PUBLIC shuyi_core)
target_compile_definitions(numerith_onnx_backend PRIVATE
    NUMERITH_ONNX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(numerith_onnx_engine
    src/main.cpp
    src/protocol.cpp
    src/score_mcts.cpp
    src/protocol_json_bridge.cpp
    src/endgame_bridge.cpp
    src/engine_names.cpp
)
target_include_directories(numerith_onnx_engine PRIVATE ${NUMERITH_ONNX_INCLUDES})
target_link_libraries(numerith_onnx_engine PRIVATE numerith_onnx_backend shuyi_core)
target_compile_definitions(numerith_onnx_engine PRIVATE
    NUMERITH_ONNX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(MINGW)
    target_link_options(numerith_onnx_engine PRIVATE -static)
endif()

enable_testing()
add_executable(numerith_onnx_tests
    tests/test_onnx.cpp
    src/score_mcts.cpp
    src/endgame_bridge.cpp
)
target_include_directories(numerith_onnx_tests PRIVATE ${NUMERITH_ONNX_INCLUDES})
target_link_libraries(numerith_onnx_tests PRIVATE numerith_onnx_backend shuyi_core)
target_compile_definitions(numerith_onnx_tests PRIVATE
    NUMERITH_ONNX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
if(MINGW)
    target_link_options(numerith_onnx_tests PRIVATE -static)
endif()
add_test(NAME numerith_onnx_tests COMMAND numerith_onnx_tests)
set_tests_properties(numerith_onnx_tests PROPERTIES
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND AND TARGET numerith_onnx_engine)
    add_test(NAME numerith_onnx_protocol
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/protocol_smoke_onnx.py
                $<TARGET_FILE:numerith_onnx_engine>)
    set_tests_properties(numerith_onnx_protocol PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()
