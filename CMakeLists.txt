cmake_minimum_required (VERSION 3.18)
project(sz LANGUAGES CXX CUDA)
set (sz_VERSION_MAJOR 1)
set (sz_VERSION_MINOR 0)
set (CMAKE_CXX_STANDARD 17)
set (CMAKE_CXX_STANDARD_REQUIRED ON)
set (CMAKE_CXX_FLAGS "-g -O2")
set (CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -fuse-ld=gold")
set (CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -fuse-ld=gold")
set (CMAKE_CUDA_STANDARD 17)
set (CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 60 70 75 80 86)
endif()
set (CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR}/bin)

option(CPSZ_USE_GPU_HUFFMAN "Build cpSZ with cusz GPU Huffman (offline 2D GPU v2 path)" ON)

find_library(ZSTD_LIBRARY NAMES zstd PATHS /usr/lib/x86_64-linux-gnu NO_DEFAULT_PATH)
if(NOT ZSTD_LIBRARY)
  find_package(zstd REQUIRED)
endif()
find_package(FTK HINTS "${CMAKE_CURRENT_SOURCE_DIR}/external/ftk/install/lib/cmake/FTK")

if(CPSZ_USE_GPU_HUFFMAN)
  set(CPSZ_CUSZ_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../cusz-latest" CACHE PATH
      "Path to cusz-latest checkout (provides PHF::phf_cu and GPU histogram)")
  if(NOT EXISTS "${CPSZ_CUSZ_ROOT}/codec/hf/CMakeLists.txt")
    message(FATAL_ERROR
      "CPSZ_USE_GPU_HUFFMAN=ON but ${CPSZ_CUSZ_ROOT}/codec/hf/CMakeLists.txt not found. "
      "Set -DCPSZ_CUSZ_ROOT=... or disable with -DCPSZ_USE_GPU_HUFFMAN=OFF.")
  endif()
  add_subdirectory("${CPSZ_CUSZ_ROOT}/codec/hf" "${CMAKE_CURRENT_BINARY_DIR}/cusz_hf")
endif()

add_subdirectory (src)
add_subdirectory (test)

