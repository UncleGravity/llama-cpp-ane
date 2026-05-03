cmake_minimum_required(VERSION 3.16)

project(ane_gemm_example LANGUAGES CXX OBJCXX)

if(NOT APPLE)
    message(FATAL_ERROR "ane_gemm is macOS-only and uses AppleNeuralEngine.framework")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD 17)

add_executable(ane_gemm gemm.mm)

target_compile_options(ane_gemm PRIVATE -fobjc-arc -Wall -Wextra)

target_link_libraries(ane_gemm PRIVATE
    "-framework Foundation"
    "-framework IOSurface"
    "-framework Accelerate")

install(TARGETS ane_gemm RUNTIME DESTINATION bin)
