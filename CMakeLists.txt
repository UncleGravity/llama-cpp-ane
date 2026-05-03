cmake_minimum_required(VERSION 3.16)

project(ane_backend LANGUAGES CXX OBJCXX)

if(NOT APPLE)
    message(FATAL_ERROR "ane_backend is macOS-only and uses AppleNeuralEngine.framework")
endif()

option(ANE_BUILD_EXAMPLES "Build standalone examples" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

set(_default_llama_cpp_dir "${CMAKE_CURRENT_LIST_DIR}/external/llama.cpp")
if(EXISTS "${_default_llama_cpp_dir}/ggml/include/ggml.h")
    set(LLAMA_CPP_DIR_DEFAULT "${_default_llama_cpp_dir}")
else()
    set(LLAMA_CPP_DIR_DEFAULT "")
endif()

set(LLAMA_CPP_DIR "${LLAMA_CPP_DIR_DEFAULT}"
    CACHE PATH "Path to a llama.cpp checkout")
set(LLAMA_CPP_BUILD_DIR "${LLAMA_CPP_DIR}/build-dl"
    CACHE PATH "Path to a llama.cpp build directory with shared ggml libraries")

if(NOT LLAMA_CPP_DIR)
    message(FATAL_ERROR
        "Set -DLLAMA_CPP_DIR=/path/to/llama.cpp, or clone llama.cpp into external/llama.cpp")
endif()

set(LLAMA_CPP_GGML_INCLUDE_DIR "${LLAMA_CPP_DIR}/ggml/include")
set(LLAMA_CPP_GGML_SRC_DIR "${LLAMA_CPP_DIR}/ggml/src")
set(LLAMA_CPP_BIN_DIR "${LLAMA_CPP_BUILD_DIR}/bin")

set(ANE_BACKEND_SOURCES
    src/ane_blob.mm
    src/ane_layout.cpp
    src/ane_mil.mm
    src/ane_runtime.mm
    src/ggml-ane.mm)

foreach(path
        "${LLAMA_CPP_GGML_INCLUDE_DIR}/ggml.h"
        "${LLAMA_CPP_GGML_SRC_DIR}/ggml-backend-impl.h"
        ${ANE_BACKEND_SOURCES})
    if(NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/${path}" AND NOT EXISTS "${path}")
        message(FATAL_ERROR "Required file not found: ${path}")
    endif()
endforeach()

find_library(GGML_BASE_LIBRARY
    NAMES ggml-base
    HINTS "${LLAMA_CPP_BIN_DIR}" "${LLAMA_CPP_BUILD_DIR}/lib" "${LLAMA_CPP_BUILD_DIR}/ggml/src"
    NO_DEFAULT_PATH)

if(NOT GGML_BASE_LIBRARY)
    message(FATAL_ERROR
        "Could not find libggml-base. Build llama.cpp with shared libraries first, "
        "then set -DLLAMA_CPP_BUILD_DIR=/path/to/build")
endif()

add_library(ggml-ane MODULE ${ANE_BACKEND_SOURCES})
target_compile_features(ggml-ane PRIVATE cxx_std_17)
target_compile_options(ggml-ane PRIVATE -fobjc-arc -Wall -Wextra)

target_include_directories(ggml-ane
    PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/include"
        "${CMAKE_CURRENT_LIST_DIR}/src"
        "${LLAMA_CPP_GGML_INCLUDE_DIR}"
        "${LLAMA_CPP_GGML_SRC_DIR}")

target_compile_definitions(ggml-ane
    PRIVATE
        GGML_BACKEND_DL
        GGML_BACKEND_BUILD
        GGML_BACKEND_SHARED
        GGML_SHARED)

target_link_libraries(ggml-ane
    PRIVATE
        "${GGML_BASE_LIBRARY}"
        "-framework Foundation"
        "-framework IOSurface")

set_target_properties(ggml-ane PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    SUFFIX ".so"
    BUILD_RPATH "@loader_path;${LLAMA_CPP_BIN_DIR};${LLAMA_CPP_BUILD_DIR}/lib"
    INSTALL_RPATH "@loader_path;${LLAMA_CPP_BIN_DIR};${LLAMA_CPP_BUILD_DIR}/lib")

install(TARGETS ggml-ane LIBRARY DESTINATION lib)
install(FILES include/ggml-ane.h DESTINATION include)

if(ANE_BUILD_EXAMPLES)
    add_subdirectory(examples/gemm)
endif()
