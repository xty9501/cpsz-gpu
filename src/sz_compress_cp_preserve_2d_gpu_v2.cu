// v2 of sz_compress_cp_preserve_2d_offline_gpu.
//
// Differences from v1 (src/sz_compress_cp_preserve_2d_gpu.cu):
//   1. Three Huffman encode passes (eb_quant + type for U + type for V) run
//      entirely on the GPU via cusz's phf::high_level<uint16_t>, eliminating
//      the three D2H copies and the CPU Huffman tree construction.
//   2. Lorenzo quantization band reduced from capacity=65536 to capacity=8192
//      because cusz's encode silently produces wrong output for bklen >=
//      16384 (see src/sz_huffman_gpu_helper.cu for details).
//   3. New on-disk format prefixed by magic 'CSZ2'; not interoperable with v1.
//
// Kernels are duplicated from v1 into an anonymous namespace to avoid
// touching v1 while we A/B test. Future cleanup: extract shared kernels.

#include "sz_cp_preserve_utils_gpu.cuh"
#include "sz_compress_cp_preserve_2d_gpu.cuh"
#include "sz_def.hpp"
#include "sz_compression_utils.hpp"
#include "sz_huffman_gpu_helper.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cfloat>
#include <limits>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", \
                __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
} while(0)

namespace {

inline int ceil_div_v2(int a, int b) { return (a + b - 1) / b; }

// ==================== Kernel 0: Fill EB Array ====================

__global__ void fill_double_kernel(double* arr, size_t n, double val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) arr[i] = val;
}

// ==================== Kernel 1: EB Computation ====================

template<typename T>
__global__ void compute_eb_kernel(
    const T* __restrict__ U,
    const T* __restrict__ V,
    double* __restrict__ eb,
    int r1, int r2)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= r1 - 1 || j >= r2 - 1) return;

    size_t base = (size_t)i * r2 + j;
    {
        size_t o0 = base, o1 = base + r2, o2 = base + r2 + 1;
        double max_cur_eb = d_max_eb_to_keep_position_and_type(
            U[o0], U[o1], U[o2], V[o0], V[o1], V[o2],
            (T)0, (T)0, (T)1, (T)0, (T)1, (T)1);
        atomicMinDouble(&eb[o0], max_cur_eb);
        atomicMinDouble(&eb[o1], max_cur_eb);
        atomicMinDouble(&eb[o2], max_cur_eb);
    }
    {
        size_t o0 = base, o1 = base + 1, o2 = base + r2 + 1;
        double max_cur_eb = d_max_eb_to_keep_position_and_type(
            U[o0], U[o1], U[o2], V[o0], V[o1], V[o2],
            (T)0, (T)1, (T)1, (T)0, (T)0, (T)1);
        atomicMinDouble(&eb[o0], max_cur_eb);
        atomicMinDouble(&eb[o1], max_cur_eb);
        atomicMinDouble(&eb[o2], max_cur_eb);
    }
}

// ==================== Kernel 2: EB Scale + Exponential Quantize ====================

template<typename T>
__global__ void eb_scale_and_quantize_kernel(
    const T* __restrict__ U,
    const T* __restrict__ V,
    const double* __restrict__ eb,
    double* __restrict__ eb_u,
    double* __restrict__ eb_v,
    int* __restrict__ eb_quant_index,
    size_t num_elements,
    int base, double log2_of_base, double threshold)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_elements) return;

    double eb_i = eb[i];
    double ebu = fabs((double)U[i]) * eb_i;
    double ebu_q;
    eb_quant_index[i] = d_eb_exponential_quantize(ebu, base, log2_of_base, threshold, ebu_q);
    eb_u[i] = (ebu_q < threshold) ? 0.0 : ebu_q;

    double ebv = fabs((double)V[i]) * eb_i;
    double ebv_q;
    eb_quant_index[num_elements + i] = d_eb_exponential_quantize(ebv, base, log2_of_base, threshold, ebv_q);
    eb_v[i] = (ebv_q < threshold) ? 0.0 : ebv_q;
}

// ==================== Device: Lorenzo Quantize ====================

template<typename T>
__device__ __forceinline__
int d_quantize_v2(float pred, T cur_data, double precision, int capacity, int intv_radius,
                  T& decompressed) {
    double diff = cur_data - pred;
    double quant_diff = fabs(diff) / precision + 1;
    if (quant_diff < capacity) {
        quant_diff = (diff > 0) ? quant_diff : -quant_diff;
        int quant_index = (int)(quant_diff / 2) + intv_radius;
        T decompressed_data = pred + 2 * (quant_index - intv_radius) * precision;
        if (fabs(decompressed_data - cur_data) <= precision) {
            decompressed = decompressed_data;
            return quant_index;
        }
    }
    decompressed = cur_data;
    return 0;
}

// ==================== Kernel 3: Lorenzo Prediction + Quantization ====================

template<typename T>
__global__ void lorenzo_predict_quantize_block_kernel(
    const T* __restrict__ data,
    const double* __restrict__ precisions,
    T* __restrict__ decomp_buffer,
    int* __restrict__ type,
    T* __restrict__ unpred_data,
    unsigned int* __restrict__ unpred_idx,    // NEW: parallel array of global linear indices
    unsigned int* __restrict__ unpred_count,
    int diag,
    int r1, int r2,
    int capacity, int intv_radius,
    int num_x, int num_y, int tile_size)
{
    int br_start = (diag >= num_y) ? diag - num_y + 1 : 0;
    int block_row = br_start + blockIdx.x;
    int block_col = diag - block_row;
    if (block_row >= num_x || block_col < 0 || block_col >= num_y) return;

    int tid = threadIdx.x;
    int size_x = ((block_row + 1) * tile_size < r1) ? tile_size : r1 - block_row * tile_size;
    int size_y = ((block_col + 1) * tile_size < r2) ? tile_size : r2 - block_col * tile_size;

    const size_t buf_dim0 = (size_t)r2 + 1;
    const int s_dim0 = tile_size + 1;

    size_t gb_r = (size_t)block_row * tile_size;
    size_t gb_c = (size_t)block_col * tile_size;

    extern __shared__ char shared_mem[];
    T* s_buf = (T*)shared_mem;
    T* s_unpred = s_buf + (tile_size + 1) * (tile_size + 1);
    unsigned int* s_unpred_idx = (unsigned int*)(s_unpred + tile_size * tile_size);
    unsigned int* s_unpred_cnt = s_unpred_idx + tile_size * tile_size;

    if (tid == 0) *s_unpred_cnt = 0;

    if (tid < size_y) {
        s_buf[0 * s_dim0 + (tid + 1)] = decomp_buffer[gb_r * buf_dim0 + gb_c + tid + 1];
    }
    if (tid == 0) {
        s_buf[0] = decomp_buffer[gb_r * buf_dim0 + gb_c];
    }
    if (tid < size_x) {
        s_buf[(tid + 1) * s_dim0] = decomp_buffer[(gb_r + tid + 1) * buf_dim0 + gb_c];
    }
    __syncthreads();

    size_t data_start = (size_t)block_row * tile_size * r2 + (size_t)block_col * tile_size;

    int max_diag = size_x + size_y - 2;
    for (int d = 0; d <= max_diag; d++) {
        int j = tid;
        int i = d - j;
        if (j < size_y && i >= 0 && i < size_x) {
            size_t gidx = data_start + (size_t)i * r2 + j;
            double precision = precisions[gidx];
            T cur_data = data[gidx];
            int sr = i + 1, sc = j + 1;

            if (precision == 0) {
                type[gidx] = 0;
                s_buf[sr * s_dim0 + sc] = cur_data;
                unsigned int pos = atomicAdd(s_unpred_cnt, 1u);
                s_unpred[pos] = cur_data;
                s_unpred_idx[pos] = static_cast<unsigned int>(gidx);
            } else {
                T pred_val = s_buf[sr * s_dim0 + (sc - 1)]
                           + s_buf[(sr - 1) * s_dim0 + sc]
                           - s_buf[(sr - 1) * s_dim0 + (sc - 1)];
                T decompressed;
                int qidx = d_quantize_v2(pred_val, cur_data, precision, capacity, intv_radius, decompressed);
                type[gidx] = qidx;
                s_buf[sr * s_dim0 + sc] = decompressed;
                if (qidx == 0) {
                    unsigned int pos = atomicAdd(s_unpred_cnt, 1u);
                    s_unpred[pos] = cur_data;
                    s_unpred_idx[pos] = static_cast<unsigned int>(gidx);
                }
            }
        }
        __syncthreads();
    }

    if (tid < size_y) {
        for (int i = 0; i < size_x; i++) {
            decomp_buffer[(gb_r + i + 1) * buf_dim0 + gb_c + tid + 1]
                = s_buf[(i + 1) * s_dim0 + (tid + 1)];
        }
    }
    __syncthreads();

    unsigned int local_count = *s_unpred_cnt;
    __syncthreads();
    if (local_count > 0 && tid == 0) {
        unsigned int global_offset = atomicAdd(unpred_count, local_count);
        for (unsigned int k = 0; k < local_count; k++) {
            unpred_data[global_offset + k] = s_unpred[k];
            unpred_idx[global_offset + k]  = s_unpred_idx[k];
        }
    }
}

template<typename T>
void gpu_predict_quantize_2d_v2(
    const T* data_d, const double* precisions_d,
    int r1, int r2, int tile_size, int threads_per_block,
    int capacity, int intv_radius,
    int* type_d, T* unpred_data_d, unsigned int* unpred_idx_d, unsigned int* unpred_count_d,
    cudaStream_t stream)
{
    DSize_2d size(r1, r2, tile_size);
    int num_x = (int)size.num_x;
    int num_y = (int)size.num_y;

    size_t buf_dim0 = (size_t)r2 + 1;
    size_t buf_total = (size_t)(r1 + 1) * buf_dim0;

    T* decomp_buffer_d;
    CUDA_CHECK(cudaMalloc(&decomp_buffer_d, buf_total * sizeof(T)));
    CUDA_CHECK(cudaMemsetAsync(decomp_buffer_d, 0, buf_total * sizeof(T), stream));

    // shared mem: s_buf [(ts+1)*(ts+1)] T + s_unpred [ts*ts] T + s_unpred_idx [ts*ts] u32 + s_cnt u32.
    size_t smem_size = (tile_size + 1) * (tile_size + 1) * sizeof(T)
                     + tile_size * tile_size * sizeof(T)
                     + tile_size * tile_size * sizeof(unsigned int)
                     + sizeof(unsigned int);

    int total_diags = num_x + num_y - 1;
    for (int diag = 0; diag < total_diags; diag++) {
        int br_start = (diag >= num_y) ? diag - num_y + 1 : 0;
        int br_end   = (diag < num_x)  ? diag : num_x - 1;
        int num_blocks_on_diag = br_end - br_start + 1;

        lorenzo_predict_quantize_block_kernel<T><<<num_blocks_on_diag, threads_per_block, smem_size, stream>>>(
            data_d, precisions_d, decomp_buffer_d,
            type_d, unpred_data_d, unpred_idx_d, unpred_count_d,
            diag, r1, r2, capacity, intv_radius,
            num_x, num_y, tile_size);
    }
    CUDA_CHECK(cudaFree(decomp_buffer_d));
}

// Encode a U-or-V channel: run Lorenzo + GPU Huffman, write the inner blob.
// Mirrors sz_compress_2d_with_eb_gpu in v1 but stays on the device for Huffman.
template<typename T>
unsigned char* compress_2d_with_eb_gpu_v2(
    const T* data_d, const double* precisions_d,
    size_t r1, size_t r2, size_t& compressed_size,
    int capacity, int intv_radius,
    int huffman_bklen,
    int tile_size, int threads_per_block,
    cudaStream_t stream)
{
    size_t num_elements = r1 * r2;
    DSize_2d size(r1, r2, tile_size);
    meanInfo<T> mean_info;

    int* type_d;
    T* unpred_data_d;
    unsigned int* unpred_idx_d;
    unsigned int* unpred_count_d;
    CUDA_CHECK(cudaMalloc(&type_d, num_elements * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&unpred_data_d, num_elements * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&unpred_idx_d, num_elements * sizeof(unsigned int)));
    CUDA_CHECK(cudaMalloc(&unpred_count_d, sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(unpred_count_d, 0, sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(type_d, 0, num_elements * sizeof(int)));

    gpu_predict_quantize_2d_v2<T>(
        data_d, precisions_d, (int)r1, (int)r2,
        tile_size, threads_per_block,
        capacity, intv_radius,
        type_d, unpred_data_d, unpred_idx_d, unpred_count_d, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    unsigned int unpred_count_h = 0;
    CUDA_CHECK(cudaMemcpy(&unpred_count_h, unpred_count_d, sizeof(unsigned int), cudaMemcpyDeviceToHost));
    std::vector<T> unpred_h(unpred_count_h);
    std::vector<unsigned int> unpred_idx_h(unpred_count_h);
    if (unpred_count_h > 0) {
        CUDA_CHECK(cudaMemcpy(unpred_h.data(), unpred_data_d, unpred_count_h * sizeof(T),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(unpred_idx_h.data(), unpred_idx_d,
                              unpred_count_h * sizeof(unsigned int), cudaMemcpyDeviceToHost));
    }

    size_t reg_count = 0;
    unsigned char* indicator = (unsigned char*)calloc(size.num_blocks, sizeof(unsigned char));

    // Estimate output size: outer fields + indicator + (idx,val) pairs + Huffman max.
    size_t huffman_max = cpsz_phf::max_encoded_bytes(num_elements, huffman_bklen);
    size_t est_size = sizeof(int) /*block_size*/
                    + sizeof(int) /*intv_radius*/
                    + sizeof(meanInfo<T>)
                    + sizeof(size_t) /*reg_count*/
                    + sizeof(size_t) /*unpred_count*/
                    + unpred_count_h * (sizeof(T) + sizeof(unsigned int))
                    + (size.num_blocks + 7) / 8  // indicator bytes (upper bound)
                    + huffman_max
                    + 1024 /*slack*/;

    unsigned char* compressed = (unsigned char*)malloc(est_size);
    unsigned char* compressed_pos = compressed;

    write_variable_to_dst(compressed_pos, size.block_size);
    write_variable_to_dst(compressed_pos, intv_radius);
    write_variable_to_dst(compressed_pos, mean_info);
    write_variable_to_dst(compressed_pos, reg_count);
    size_t unpredictable_count = unpred_count_h;
    write_variable_to_dst(compressed_pos, unpredictable_count);
    // v2 stores (linear_idx, value) pairs because the GPU encoder emits unpred
    // entries in atomicAdd order (non-deterministic w.r.t. block-row-major
    // order assumed by the CPU decoder). Pairs let the decoder reorder them.
    if (unpredictable_count > 0) {
        write_array_to_dst(compressed_pos, unpred_idx_h.data(), unpredictable_count);
        write_array_to_dst(compressed_pos, unpred_h.data(), unpredictable_count);
    }
    convertIntArray2ByteArray_fast_1b_to_result_sz(indicator, size.num_blocks, compressed_pos);

    // GPU Huffman: encode type_d directly into the byte stream.
    int rc = cpsz_phf::encode_int_to_bytes(
        type_d, num_elements, huffman_bklen, &compressed_pos, stream);
    if (rc != 0) {
        fprintf(stderr, "cpsz_phf::encode_int_to_bytes(type) failed rc=%d\n", rc);
        free(indicator);
        free(compressed);
        CUDA_CHECK(cudaFree(type_d));
        CUDA_CHECK(cudaFree(unpred_data_d));
        CUDA_CHECK(cudaFree(unpred_idx_d));
        CUDA_CHECK(cudaFree(unpred_count_d));
        compressed_size = 0;
        return nullptr;
    }

    compressed_size = compressed_pos - compressed;
    free(indicator);
    CUDA_CHECK(cudaFree(type_d));
    CUDA_CHECK(cudaFree(unpred_data_d));
    CUDA_CHECK(cudaFree(unpred_idx_d));
    CUDA_CHECK(cudaFree(unpred_count_d));
    return compressed;
}

constexpr std::uint32_t kCsz2OuterMagic = 0x4353'5A32u;  // 'CSZ2'

}  // namespace

// ==================== Main Host Wrapper (v2) ====================

template<typename T>
unsigned char*
sz_compress_cp_preserve_2d_offline_gpu_v2(const T* U, const T* V, size_t r1, size_t r2,
                                          size_t& compressed_size, bool transpose,
                                          double max_pwr_eb)
{
    (void)transpose;  // matches v1 signature; not used here
    size_t num_elements = r1 * r2;

    T* U_d; T* V_d;
    double* eb_d; double* eb_u_d; double* eb_v_d;
    int* eb_quant_index_d;

    CUDA_CHECK(cudaMalloc(&U_d, num_elements * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&V_d, num_elements * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&eb_d, num_elements * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&eb_u_d, num_elements * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&eb_v_d, num_elements * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&eb_quant_index_d, 2 * num_elements * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(U_d, U, num_elements * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(V_d, V, num_elements * sizeof(T), cudaMemcpyHostToDevice));

    {
        int threads = 256;
        int blocks = ceil_div_v2((int)num_elements, threads);
        fill_double_kernel<<<blocks, threads>>>(eb_d, num_elements, max_pwr_eb);
    }
    {
        dim3 block(16, 16);
        dim3 grid(ceil_div_v2((int)r2 - 1, 16), ceil_div_v2((int)r1 - 1, 16));
        compute_eb_kernel<T><<<grid, block>>>(U_d, V_d, eb_d, (int)r1, (int)r2);
    }

    const int base = 4;
    double log2_of_base = log2((double)base);
    const double threshold = std::numeric_limits<double>::epsilon();
    {
        int threads = 256;
        int blocks = ceil_div_v2((int)num_elements, threads);
        eb_scale_and_quantize_kernel<T><<<blocks, threads>>>(
            U_d, V_d, eb_d, eb_u_d, eb_v_d, eb_quant_index_d,
            num_elements, base, log2_of_base, threshold);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    // GPU Huffman of eb_quant_index_d (replaces CPU Huffman of v1).
    const int eb_bklen = 2048;  // matches v1 state_num=2*1024
    size_t eb_huffman_max = cpsz_phf::max_encoded_bytes(2 * num_elements, eb_bklen);
    std::vector<unsigned char> eb_blob(eb_huffman_max);
    unsigned char* eb_pos = eb_blob.data();
    int rc_eb = cpsz_phf::encode_int_to_bytes(
        eb_quant_index_d, 2 * num_elements, eb_bklen, &eb_pos, /*stream=*/0);
    if (rc_eb != 0) {
        fprintf(stderr, "cpsz_phf::encode_int_to_bytes(eb_quant) failed rc=%d\n", rc_eb);
        compressed_size = 0;
        return nullptr;
    }
    size_t compressed_eb_size = eb_pos - eb_blob.data();
    CUDA_CHECK(cudaFree(eb_quant_index_d));
    CUDA_CHECK(cudaFree(eb_d));

    // GPU Lorenzo + GPU Huffman for U and V.
    // capacity=8192 keeps type values in [0, 8191] so bklen=8192 is safe.
    const int capacity = 8192;
    const int intv_radius = capacity >> 1;
    const int huffman_bklen = capacity;
    const int tile_size = 24;
    const int threads_per_block = 24;

    size_t compressed_u_size = 0, compressed_v_size = 0;
    unsigned char* compressed_u = compress_2d_with_eb_gpu_v2<T>(
        U_d, eb_u_d, r1, r2, compressed_u_size,
        capacity, intv_radius, huffman_bklen,
        tile_size, threads_per_block, /*stream=*/0);
    unsigned char* compressed_v = compress_2d_with_eb_gpu_v2<T>(
        V_d, eb_v_d, r1, r2, compressed_v_size,
        capacity, intv_radius, huffman_bklen,
        tile_size, threads_per_block, /*stream=*/0);

    if (!compressed_u || !compressed_v) {
        compressed_size = 0;
        return nullptr;
    }

    CUDA_CHECK(cudaFree(U_d));
    CUDA_CHECK(cudaFree(V_d));
    CUDA_CHECK(cudaFree(eb_u_d));
    CUDA_CHECK(cudaFree(eb_v_d));

    // Outer pack: magic + base + threshold + sizes + blobs.
    compressed_size = sizeof(kCsz2OuterMagic)
                    + sizeof(int) + sizeof(double)
                    + sizeof(size_t) + compressed_eb_size
                    + sizeof(size_t) + compressed_u_size
                    + sizeof(size_t) + compressed_v_size;
    unsigned char* compressed = (unsigned char*)malloc(compressed_size);
    unsigned char* compressed_pos = compressed;
    write_variable_to_dst(compressed_pos, kCsz2OuterMagic);
    write_variable_to_dst(compressed_pos, base);
    write_variable_to_dst(compressed_pos, threshold);
    write_variable_to_dst(compressed_pos, compressed_eb_size);
    write_variable_to_dst(compressed_pos, compressed_u_size);
    write_variable_to_dst(compressed_pos, compressed_v_size);
    write_array_to_dst(compressed_pos, eb_blob.data(), compressed_eb_size);
    write_array_to_dst(compressed_pos, compressed_u, compressed_u_size);
    write_array_to_dst(compressed_pos, compressed_v, compressed_v_size);

    free(compressed_u);
    free(compressed_v);
    return compressed;
}

template unsigned char*
sz_compress_cp_preserve_2d_offline_gpu_v2<float>(const float*, const float*, size_t, size_t,
                                                 size_t&, bool, double);
template unsigned char*
sz_compress_cp_preserve_2d_offline_gpu_v2<double>(const double*, const double*, size_t, size_t,
                                                  size_t&, bool, double);
