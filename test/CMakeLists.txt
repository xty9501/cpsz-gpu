find_package(CUDAToolkit REQUIRED)

add_executable (sz_test sz_compress_test.cpp)
target_include_directories (sz_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries (sz_test cpsz)

add_executable (sz_test_with_eb sz_compress_test_with_eb.cpp)
target_include_directories (sz_test_with_eb PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries (sz_test_with_eb cpsz)

add_executable (sz_compress_cp_preserve_2d_test sz_compress_cp_preserve_2d_test.cpp)
target_include_directories (sz_compress_cp_preserve_2d_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries (sz_compress_cp_preserve_2d_test cpsz CUDA::cudart)

add_executable (sz_compress_2d_with_eb sz_compress_2d_with_eb.cpp)
target_include_directories (sz_compress_2d_with_eb PRIVATE ${PROJECT_SOURCE_DIR}/include)
target_link_libraries (sz_compress_2d_with_eb cpsz)

if(CPSZ_USE_GPU_HUFFMAN)
  add_executable (sz_phf_smoke_test sz_phf_smoke_test.cpp)
  target_link_libraries (sz_phf_smoke_test cpsz CUDA::cudart)

  add_executable (sz_compress_cp_preserve_2d_v2_test sz_compress_cp_preserve_2d_v2_test.cpp)
  target_include_directories (sz_compress_cp_preserve_2d_v2_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries (sz_compress_cp_preserve_2d_v2_test cpsz CUDA::cudart)
endif()

# Robust CP verification uses FTK's header-only fixed-point sign-of-determinant
# routines. We only need the headers (plus the generated config.hh).
set(_FTK_INCLUDE_HEADERS "${PROJECT_SOURCE_DIR}/external/ftk/include")
set(_FTK_INCLUDE_GENERATED "${PROJECT_SOURCE_DIR}/external/ftk/build/include")
if(EXISTS "${_FTK_INCLUDE_HEADERS}/ftk/numeric/critical_point_test.hh"
    AND EXISTS "${_FTK_INCLUDE_GENERATED}/ftk/config.hh")
  add_executable (cp_robust_verify cp_robust_verify.cpp)
  target_include_directories (cp_robust_verify PRIVATE
    ${_FTK_INCLUDE_HEADERS}
    ${_FTK_INCLUDE_GENERATED})
endif()

if(FTK_FOUND)
  add_executable (sz_compress_cp_preserve_3d_unstructured_test sz_compress_cp_preserve_3d_unstructured_test.cpp)
  target_include_directories (sz_compress_cp_preserve_3d_unstructured_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries (sz_compress_cp_preserve_3d_unstructured_test cpsz)

  add_executable (sz_compress_cp_preserve_3d_test sz_compress_cp_preserve_3d_test.cpp)
  target_include_directories (sz_compress_cp_preserve_3d_test PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries (sz_compress_cp_preserve_3d_test cpsz FTK::libftk)

  add_executable (cp_extraction_2d cp_extraction_2d.cpp)
  target_include_directories (cp_extraction_2d PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries (cp_extraction_2d cpsz FTK::libftk)

  add_executable (cp_extraction_3d cp_extraction_3d.cpp)
  target_include_directories (cp_extraction_3d PRIVATE ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries (cp_extraction_3d cpsz FTK::libftk)
endif()

install (TARGETS sz_compress_cp_preserve_2d_test sz_compress_2d_with_eb
  RUNTIME DESTINATION ${CMAKE_INSTALL_PREFIX}/bin
)
