#ifndef _sz_decompress_3d_hpp
#define _sz_decompress_3d_hpp

#include "sz_decompression_utils.hpp"
#include "sz_def.hpp"
#include "sz_prediction.hpp"
#include <vector>

template<typename T>
T *
sz_decompress_2d(const unsigned char * compressed, size_t r1, size_t r2);

template<typename T>
T *
sz_decompress_2d_with_eb(const unsigned char * compressed, const double * precisions, size_t r1, size_t r2);

// Exposed for v2 (GPU Huffman) callers that want to reuse the per-block
// Lorenzo reconstruction after decoding their own type[] array. Same behavior
// as the second half of sz_decompress_2d_with_eb.
template<typename T>
void
prediction_and_decompression_2d_with_border_prediction_with_eb(
    const DSize_2d& size, const double * precisions, const meanInfo<T>& mean_info,
    int intv_radius, const float * reg_params, const unsigned char * indicator,
    const int * type, const T * unpredictable_data_pos, T * dec_data);

template<typename T>
T *
sz_decompress_3d(const unsigned char * compressed, size_t r1, size_t r2, size_t r3);

#endif