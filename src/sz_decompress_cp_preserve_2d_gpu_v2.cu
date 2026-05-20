// v2 decoder: reads the CSZ2 format emitted by
// sz_compress_cp_preserve_2d_offline_gpu_v2.
//
// Flow:
//   1. Parse outer fields (magic + base + threshold + 3 blob sizes).
//   2. GPU Huffman-decode eb blob -> eb_quant_index (int[2N]) on host.
//   3. Compute per-pixel eb for U then call decode_uv_blob_v2; same for V.
//      decode_uv_blob_v2:
//        - parse inner v2 fields (block_size, intv_radius, mean_info, ...)
//        - GPU Huffman-decode type blob -> type[N] on host
//        - run prediction_and_decompression_2d_with_border_prediction_with_eb
//          to reconstruct one channel.

#include "sz_decompress_cp_preserve_2d.hpp"
#include "sz_decompress_3d.hpp"
#include "sz_decompress_block_processing.hpp"
#include "sz_def.hpp"
#include "sz_decompression_utils.hpp"
#include "sz_huffman_gpu_helper.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

#define CUDA_CHECK_V2(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

namespace {

constexpr std::uint32_t kCsz2OuterMagic = 0x4353'5A32u;  // 'CSZ2'

// Decode one v2 U/V blob and reconstruct the channel.
// On entry, *compressed_pos points at the start of the inner block; on exit
// it has advanced past the entire block.
template<typename T>
T* decode_uv_blob_v2(const unsigned char*& compressed_pos, const double* precisions,
                     size_t r1, size_t r2)
{
    const unsigned char* p = compressed_pos;

    int block_size = 0;
    read_variable_from_src(p, block_size);
    DSize_2d size(r1, r2, block_size);
    int intv_radius = 0;
    read_variable_from_src(p, intv_radius);
    meanInfo<T> mean_info;
    read_variable_from_src(p, mean_info);
    size_t reg_count = 0;
    read_variable_from_src(p, reg_count);
    size_t unpred_count = 0;
    read_variable_from_src(p, unpred_count);

    // v2 pair format: [u32 idx[unpred_count]] [T value[unpred_count]].
    const unsigned int* unpred_idx_arr = reinterpret_cast<const unsigned int*>(p);
    p += unpred_count * sizeof(unsigned int);
    const T* unpred_val_arr = reinterpret_cast<const T*>(p);
    p += unpred_count * sizeof(T);

    unsigned char* indicator = convertByteArray2IntArray_fast_1b_sz(
        size.num_blocks, p, (size.num_blocks - 1) / 8 + 1);

    if (reg_count != 0) {
        fprintf(stderr, "decode_uv_blob_v2: unexpected reg_count=%zu (v2 expects 0)\n",
                reg_count);
        free(indicator);
        return nullptr;
    }

    // GPU Huffman-decode type into a device buffer, then D2H.
    int* type_d = nullptr;
    CUDA_CHECK_V2(cudaMalloc(&type_d, size.num_elements * sizeof(int)));
    int rc = cpsz_phf::decode_int_from_bytes(&p, type_d, size.num_elements, /*stream=*/0);
    if (rc != 0) {
        fprintf(stderr, "decode_uv_blob_v2: phf decode failed rc=%d\n", rc);
        CUDA_CHECK_V2(cudaFree(type_d));
        free(indicator);
        return nullptr;
    }
    std::vector<int> type_h(size.num_elements);
    CUDA_CHECK_V2(cudaMemcpy(type_h.data(), type_d, size.num_elements * sizeof(int),
                             cudaMemcpyDeviceToHost));
    CUDA_CHECK_V2(cudaFree(type_d));

    // Re-order unpredictable values into the block-row-major consumption order
    // expected by prediction_and_decompression_2d_with_border_prediction_with_eb.
    // That function iterates blocks (i, j) in row-major, then within each block
    // iterates cells in row-major, consuming one unpredictable per type_val==0.
    std::unordered_map<unsigned int, T> idx_to_val;
    idx_to_val.reserve(unpred_count * 2);
    for (size_t k = 0; k < unpred_count; ++k) {
        idx_to_val.emplace(unpred_idx_arr[k], unpred_val_arr[k]);
    }
    std::vector<T> unpred_block_order;
    unpred_block_order.reserve(unpred_count);
    const int bs = size.block_size;
    for (size_t bi = 0; bi < size.num_x; ++bi) {
        int size_x = ((int)bi + 1) * bs < (int)size.d1 ? bs : (int)size.d1 - (int)bi * bs;
        for (size_t bj = 0; bj < size.num_y; ++bj) {
            int size_y = ((int)bj + 1) * bs < (int)size.d2 ? bs : (int)size.d2 - (int)bj * bs;
            for (int li = 0; li < size_x; ++li) {
                for (int lj = 0; lj < size_y; ++lj) {
                    unsigned int gidx = static_cast<unsigned int>(
                        ((size_t)bi * bs + li) * size.d2 + ((size_t)bj * bs + lj));
                    int tv = type_h[gidx];
                    if (tv == 0) {
                        auto it = idx_to_val.find(gidx);
                        if (it == idx_to_val.end()) {
                            fprintf(stderr,
                                "decode_uv_blob_v2: type=0 at gidx=%u but no unpred value found\n",
                                gidx);
                            free(indicator);
                            return nullptr;
                        }
                        unpred_block_order.push_back(it->second);
                    }
                }
            }
        }
    }
    if (unpred_block_order.size() != unpred_count) {
        fprintf(stderr,
            "decode_uv_blob_v2: synthesized unpred size %zu != header count %zu\n",
            unpred_block_order.size(), unpred_count);
        free(indicator);
        return nullptr;
    }

    // The CPU reconstruction function expects the type array in block-row-major
    // order too (it indexes type_pos sequentially per block). Build that too.
    std::vector<int> type_block_order(size.num_elements);
    {
        size_t out_pos = 0;
        for (size_t bi = 0; bi < size.num_x; ++bi) {
            int size_x = ((int)bi + 1) * bs < (int)size.d1 ? bs : (int)size.d1 - (int)bi * bs;
            for (size_t bj = 0; bj < size.num_y; ++bj) {
                int size_y = ((int)bj + 1) * bs < (int)size.d2 ? bs : (int)size.d2 - (int)bj * bs;
                for (int li = 0; li < size_x; ++li) {
                    for (int lj = 0; lj < size_y; ++lj) {
                        size_t gidx = ((size_t)bi * bs + li) * size.d2 + ((size_t)bj * bs + lj);
                        type_block_order[out_pos++] = type_h[gidx];
                    }
                }
            }
        }
    }

    T* dec_data = (T*)malloc(size.num_elements * sizeof(T));
    prediction_and_decompression_2d_with_border_prediction_with_eb<T>(
        size, precisions, mean_info,
        intv_radius, /*reg_params=*/nullptr, indicator,
        type_block_order.data(), unpred_block_order.data(), dec_data);
    free(indicator);

    compressed_pos = p;
    return dec_data;
}

}  // namespace

template<typename T>
void
sz_decompress_cp_preserve_2d_offline_gpu_v2(const unsigned char* compressed,
                                            size_t r1, size_t r2,
                                            T*& U, T*& V)
{
    if (U) { free(U); U = nullptr; }
    if (V) { free(V); V = nullptr; }
    size_t num_elements = r1 * r2;
    const unsigned char* compressed_pos = compressed;

    std::uint32_t magic = 0;
    read_variable_from_src(compressed_pos, magic);
    if (magic != kCsz2OuterMagic) {
        fprintf(stderr, "sz_decompress_cp_preserve_2d_offline_gpu_v2: bad magic 0x%08x"
                        " (expected 0x%08x). Did you compress with v1?\n",
                magic, kCsz2OuterMagic);
        return;
    }

    int base = 0;
    read_variable_from_src(compressed_pos, base);
    double threshold = 0;
    read_variable_from_src(compressed_pos, threshold);
    size_t compressed_eb_size = 0;
    read_variable_from_src(compressed_pos, compressed_eb_size);
    size_t compressed_u_size = 0;
    read_variable_from_src(compressed_pos, compressed_u_size);
    size_t compressed_v_size = 0;
    read_variable_from_src(compressed_pos, compressed_v_size);

    // Decode eb_quant_index (2N ints) via GPU Huffman.
    int* eb_quant_index_d = nullptr;
    CUDA_CHECK_V2(cudaMalloc(&eb_quant_index_d, 2 * num_elements * sizeof(int)));
    int rc = cpsz_phf::decode_int_from_bytes(
        &compressed_pos, eb_quant_index_d, 2 * num_elements, /*stream=*/0);
    if (rc != 0) {
        fprintf(stderr, "v2 decoder: eb Huffman decode failed rc=%d\n", rc);
        cudaFree(eb_quant_index_d);
        return;
    }
    std::vector<int> eb_quant_index(2 * num_elements);
    CUDA_CHECK_V2(cudaMemcpy(eb_quant_index.data(), eb_quant_index_d,
                             2 * num_elements * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK_V2(cudaFree(eb_quant_index_d));

    // Reconstruct U.
    std::vector<double> eb(num_elements);
    for (size_t i = 0; i < num_elements; ++i) {
        eb[i] = (eb_quant_index[i] == 0) ? 0.0
                                          : std::pow((double)base, eb_quant_index[i]) * threshold;
    }
    U = decode_uv_blob_v2<T>(compressed_pos, eb.data(), r1, r2);

    // Reconstruct V.
    for (size_t i = 0; i < num_elements; ++i) {
        eb[i] = (eb_quant_index[num_elements + i] == 0)
                    ? 0.0
                    : std::pow((double)base, eb_quant_index[num_elements + i]) * threshold;
    }
    V = decode_uv_blob_v2<T>(compressed_pos, eb.data(), r1, r2);
}

template
void
sz_decompress_cp_preserve_2d_offline_gpu_v2<float>(const unsigned char*, size_t, size_t,
                                                   float*&, float*&);
template
void
sz_decompress_cp_preserve_2d_offline_gpu_v2<double>(const unsigned char*, size_t, size_t,
                                                    double*&, double*&);
