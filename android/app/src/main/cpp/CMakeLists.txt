cmake_minimum_required(VERSION 3.22.1)
project(voidinput_openjev LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Disable unneeded llama.cpp / ggml targets & optional backends before FetchContent_MakeAvailable.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_ALL_WARNINGS OFF CACHE BOOL "" FORCE)
set(LLAMA_FATAL_WARNINGS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMIT "a96a04da" CACHE STRING "" FORCE)
set(LLAMA_BUILD_NUMBER "0" CACHE STRING "" FORCE)

set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_RPC OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN OFF CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_METAL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_COMMIT "a96a04da" CACHE STRING "" FORCE)
set(GGML_BUILD_NUMBER "0" CACHE STRING "" FORCE)

include(FetchContent)
if (CMAKE_VERSION VERSION_GREATER_EQUAL "3.24")
    cmake_policy(SET CMP0135 NEW)
endif()

FetchContent_Declare(
    llama
    URL "https://github.com/ggml-org/llama.cpp/archive/a96a04da020c5ca9bc881d9752d67d409436295a.tar.gz"
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(llama)

find_library(LOG_LIB log REQUIRED)

add_library(voidinput_openjev SHARED
    openjev_jni.cpp
)

target_compile_options(voidinput_openjev PRIVATE -Wall -Wextra -O3)

target_link_libraries(voidinput_openjev PRIVATE
    llama
    ${LOG_LIB}
)

# Enforce 16KB ELF LOAD segment alignment for Android 15/16 devices.
target_link_options(voidinput_openjev PRIVATE "-Wl,-z,max-page-size=16384")

# Lightweight C++17 zero-copy mmap binary N-gram language model engine
add_library(voidinput_lm SHARED
    voidinput_lm_jni.cpp
)

target_compile_options(voidinput_lm PRIVATE -Wall -Wextra -O3)

target_link_libraries(voidinput_lm PRIVATE
    ${LOG_LIB}
)

target_link_options(voidinput_lm PRIVATE "-Wl,-z,max-page-size=16384")

