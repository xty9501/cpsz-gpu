find_package(CUDAToolkit REQUIRED)

set(CPSZ_SOURCES
	sz_compression_utils.cpp
	sz_compress_cp_preserve_2d.cpp
	sz_compress_3d.cpp
	sz_compress_pwr.cpp
	sz_decompression_utils.cpp
	sz_decompress_cp_preserve_2d.cpp
	sz_decompress_cp_preserve_3d.cpp
	sz_decompress_3d.cpp
	sz_decompress_pwr.cpp
	sz_huffman.cpp
	sz_lossless.cpp
	sz_compress_cp_preserve_2d_gpu.cu)

if(FTK_FOUND)
	list(APPEND CPSZ_SOURCES
		sz_compress_cp_preserve_2d_bilinear.cpp
		sz_compress_cp_preserve_3d.cpp)
endif()

if(CPSZ_USE_GPU_HUFFMAN)
	# cusz GPU histogram impl is a single .cu file with template instantiations
	# for u1/u2/u4. We compile it directly into cpsz to avoid pulling in
	# psz_cu_core's full target graph.
	list(APPEND CPSZ_SOURCES
		${CPSZ_CUSZ_ROOT}/psz/src/kernel/hist_generic.cu)
	list(APPEND CPSZ_SOURCES
		sz_huffman_gpu_helper.cu
		sz_compress_cp_preserve_2d_gpu_v2.cu
		sz_decompress_cp_preserve_2d_gpu_v2.cu)
endif()

add_library (cpsz STATIC ${CPSZ_SOURCES})
target_include_directories(cpsz PUBLIC ${PROJECT_SOURCE_DIR}/include)
if(ZSTD_LIBRARY)
	target_link_libraries(cpsz PUBLIC ${ZSTD_LIBRARY} CUDA::cudart)
else()
	target_link_libraries(cpsz PUBLIC zstd::libzstd_shared CUDA::cudart)
endif()
if(FTK_FOUND)
	target_link_libraries(cpsz FTK::libftk)
endif()

if(CPSZ_USE_GPU_HUFFMAN)
	# cusz's hist_generic.cu needs PSZ_USE_CUDA + access to psz/include,
	# psz/src (for detail/hist.cuhip.inl), portable/include.
	# Keep these PRIVATE so cusz's c_type.h (which typedefs u1/u2/u4 at global
	# scope) does NOT leak into cpsz public headers, which use u1/u2 as
	# variable names (see include/sz_cp_preserve_utils.hpp).
	target_include_directories(cpsz PRIVATE
		${CPSZ_CUSZ_ROOT}/psz/include
		${CPSZ_CUSZ_ROOT}/psz/src
		${CPSZ_CUSZ_ROOT}/portable/include)
	target_compile_definitions(cpsz PRIVATE PSZ_USE_CUDA _PORTABLE_USE_CUDA)
	target_link_libraries(cpsz PUBLIC PHF::phf_cu)
endif()
file(GLOB header_files ${PROJECT_SOURCE_DIR}/include/*.hpp ${PROJECT_SOURCE_DIR}/include/*.cuh)

install(FILES ${header_files} DESTINATION ${CMAKE_INSTALL_PREFIX}/include)
install (TARGETS cpsz
  LIBRARY DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
  ARCHIVE DESTINATION ${CMAKE_INSTALL_PREFIX}/lib
  INCLUDES DESTINATION ${CMAKE_INSTALL_PREFIX}/include
)
