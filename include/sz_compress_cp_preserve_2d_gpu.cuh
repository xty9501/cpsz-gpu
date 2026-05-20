#ifndef _sz_compress_cp_preserve_2d_gpu_cuh
#define _sz_compress_cp_preserve_2d_gpu_cuh

#include <cstddef>

template<typename T>
unsigned char *
sz_compress_cp_preserve_2d_offline_gpu(const T * U, const T * V, size_t r1, size_t r2,
                                       size_t& compressed_size, bool transpose = false,
                                       double max_pwr_eb = 0.1);

// v2: GPU Huffman variant. Drop-in compatible API. Produces a NEW on-disk
// format prefixed by the magic 'CSZ2' (0x4353_5A32). Not interoperable with
// the v1 decoder; use sz_decompress_cp_preserve_2d_offline_gpu_v2 to read.
template<typename T>
unsigned char *
sz_compress_cp_preserve_2d_offline_gpu_v2(const T * U, const T * V, size_t r1, size_t r2,
                                          size_t& compressed_size, bool transpose = false,
                                          double max_pwr_eb = 0.1);

#endif
