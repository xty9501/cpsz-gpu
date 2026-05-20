#include "sz_cp_preserve_utils_gpu.cuh"
#include "sz_compress_cp_preserve_2d_gpu.cuh"
#include "sz_def.hpp"
#include "sz_compression_utils.hpp"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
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

static inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

#define GPU_BSIZE 12

// ==================== Kernel 0: Fill EB Array ====================

__global__ void fill_double_kernel(double* arr, size_t n, double val) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) arr[i] = val;
}

// ==================== Kernel 1: EB Computation ====================
// 1 thread per cell (i,j), processes upper + lower triangles.
// atomicMinDouble writes to eb[] for shared vertices.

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

    // Upper triangle: offsets {0, r2, r2+1}
    // X_upper = {{0,0},{1,0},{1,1}}, passed as (X[][1], X[][0]) per CPU code
    {
        size_t o0 = base, o1 = base + r2, o2 = base + r2 + 1;
        double max_cur_eb = d_max_eb_to_keep_position_and_type(
            U[o0], U[o1], U[o2], V[o0], V[o1], V[o2],
            (T)0, (T)0, (T)1, (T)0, (T)1, (T)1);
        atomicMinDouble(&eb[o0], max_cur_eb);
        atomicMinDouble(&eb[o1], max_cur_eb);
        atomicMinDouble(&eb[o2], max_cur_eb);
    }

    // Lower triangle: offsets {0, 1, r2+1}
    // X_lower = {{0,0},{0,1},{1,1}}, passed as (X[][1], X[][0])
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
int d_quantize(float pred, T cur_data, double precision, int capacity, int intv_radius,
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

// ==================== Kernel 3: Lorenzo Prediction + Quantization (2D Block Wavefront) ====================
// Each CUDA block = 1 data block. Launched per block-level diagonal.
// Block (br, bc) depends on (br-1, bc) [top] and (br, bc-1) [left].
// On diagonal d = br + bc, all blocks are independent → full parallelism.
//
// Uses a full-size decomp buffer: (r1+1) x (r2+1), initialized to 0.
//   Row 0 / Col 0 = ghost borders (always 0).
//   Element (i,j) of data block (br,bc) stored at:
//     decomp_buffer[(br*bs + i + 1) * (r2+1) + bc*bs + j + 1]
//
// Within each data block: anti-diagonal element-level wavefront.
//   blockDim.x = block_size, each thread handles one column.

template<typename T>
__global__ void lorenzo_predict_quantize_block_kernel(
    const T* __restrict__ data,
    const double* __restrict__ precisions,
    T* __restrict__ decomp_buffer,       // (r1+1) * (r2+1)
    int* __restrict__ type,
    T* __restrict__ unpred_data,
    unsigned int* __restrict__ unpred_count,
    int diag,                            // block-level diagonal index (br + bc)
    int r1, int r2,
    int capacity, int intv_radius,
    int num_x, int num_y, int tile_size)
{
    // Map blockIdx.x → (block_row, block_col) on this diagonal
    int br_start = (diag >= num_y) ? diag - num_y + 1 : 0;
    int block_row = br_start + blockIdx.x;
    int block_col = diag - block_row;
    if (block_row >= num_x || block_col < 0 || block_col >= num_y) return;

    int tid = threadIdx.x;
    int size_x = ((block_row + 1) * tile_size < r1) ? tile_size : r1 - block_row * tile_size;
    int size_y = ((block_col + 1) * tile_size < r2) ? tile_size : r2 - block_col * tile_size;

    const size_t buf_dim0 = (size_t)r2 + 1;
    const int s_dim0 = tile_size + 1;

    // Global buffer base offsets (row 0 / col 0 are ghost)
    size_t gb_r = (size_t)block_row * tile_size;  // +1 applied per element below
    size_t gb_c = (size_t)block_col * tile_size;

    extern __shared__ char shared_mem[];
    T* s_buf = (T*)shared_mem;
    T* s_unpred = s_buf + (tile_size + 1) * (tile_size + 1);
    unsigned int* s_unpred_cnt = (unsigned int*)(s_unpred + tile_size * tile_size);

    if (tid == 0) *s_unpred_cnt = 0;

    // Load top border: decomp_buffer[gb_r][gb_c + j + 1] → s_buf[0][j+1]
    if (tid < size_y) {
        s_buf[0 * s_dim0 + (tid + 1)] = decomp_buffer[gb_r * buf_dim0 + gb_c + tid + 1];
    }
    // Top-left corner
    if (tid == 0) {
        s_buf[0] = decomp_buffer[gb_r * buf_dim0 + gb_c];
    }
    // Left border: decomp_buffer[gb_r + i + 1][gb_c] → s_buf[i+1][0]
    if (tid < size_x) {
        s_buf[(tid + 1) * s_dim0] = decomp_buffer[(gb_r + tid + 1) * buf_dim0 + gb_c];
    }
    __syncthreads();

    size_t data_start = (size_t)block_row * tile_size * r2 + (size_t)block_col * tile_size;

    // Element-level wavefront: anti-diagonals d = 0 .. (size_x-1)+(size_y-1)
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
            } else {
                T pred_val = s_buf[sr * s_dim0 + (sc - 1)]
                           + s_buf[(sr - 1) * s_dim0 + sc]
                           - s_buf[(sr - 1) * s_dim0 + (sc - 1)];
                T decompressed;
                int qidx = d_quantize(pred_val, cur_data, precision, capacity, intv_radius, decompressed);
                type[gidx] = qidx;
                s_buf[sr * s_dim0 + sc] = decompressed;
                if (qidx == 0) {
                    unsigned int pos = atomicAdd(s_unpred_cnt, 1u);
                    s_unpred[pos] = cur_data;
                }
            }
        }
        __syncthreads();
    }

    // Write decompressed values back to global decomp_buffer
    if (tid < size_y) {
        for (int i = 0; i < size_x; i++) {
            decomp_buffer[(gb_r + i + 1) * buf_dim0 + gb_c + tid + 1]
                = s_buf[(i + 1) * s_dim0 + (tid + 1)];
        }
    }
    __syncthreads();

    // Flush unpredictable data to global memory
    unsigned int local_count = *s_unpred_cnt;
    __syncthreads();
    if (local_count > 0 && tid == 0) {
        unsigned int global_offset = atomicAdd(unpred_count, local_count);
        for (unsigned int k = 0; k < local_count; k++) {
            unpred_data[global_offset + k] = s_unpred[k];
        }
    }
}

// ==================== Host: GPU Lorenzo + CPU Huffman ====================

template<typename T>
static void gpu_prediction_and_quantization_2d_with_eb(
    const T* data_d, const double* precisions_d,
    int r1, int r2, int tile_size, int threads_per_block,
    int* type_d, T* unpred_data_d, unsigned int* unpred_count_d,
    cudaStream_t stream)
{
    DSize_2d size(r1, r2, tile_size);
    // capacity aligned with v2 so the two paths produce the same lossy
    // quantization decisions and can be compared head-to-head. v2 is bounded
    // by cusz's empirical bklen <= 8192 limit.
    int capacity = 8192;
    int intv_radius = capacity >> 1;
    int num_x = (int)size.num_x;
    int num_y = (int)size.num_y;

    // Full-size decompressed buffer: (r1+1) x (r2+1), ghost row 0 and col 0 = 0
    size_t buf_dim0 = (size_t)r2 + 1;
    size_t buf_total = (size_t)(r1 + 1) * buf_dim0;

    T* decomp_buffer_d;
    CUDA_CHECK(cudaMalloc(&decomp_buffer_d, buf_total * sizeof(T)));
    CUDA_CHECK(cudaMemsetAsync(decomp_buffer_d, 0, buf_total * sizeof(T), stream));

    size_t smem_size = (tile_size + 1) * (tile_size + 1) * sizeof(T)
                     + tile_size * tile_size * sizeof(T)
                     + sizeof(unsigned int);

    // 2D block-level wavefront: launch one kernel per diagonal d = br + bc
    int total_diags = num_x + num_y - 1;
    for (int diag = 0; diag < total_diags; diag++) {
        int br_start = (diag >= num_y) ? diag - num_y + 1 : 0;
        int br_end   = (diag < num_x)  ? diag : num_x - 1;
        int num_blocks_on_diag = br_end - br_start + 1;

        lorenzo_predict_quantize_block_kernel<T><<<num_blocks_on_diag, threads_per_block, smem_size, stream>>>(
            data_d, precisions_d, decomp_buffer_d,
            type_d, unpred_data_d, unpred_count_d,
            diag, r1, r2, capacity, intv_radius,
            num_x, num_y, tile_size);
    }
    CUDA_CHECK(cudaFree(decomp_buffer_d));
}

template<typename T>
static unsigned char* sz_compress_2d_with_eb_gpu(
    const T* data_d, const double* precisions_d,
    size_t r1, size_t r2, size_t& compressed_size, int title_size = 32, int threads_per_block = 32) //bsize =12
{
    size_t num_elements = r1 * r2;
    DSize_2d size(r1, r2, title_size);
    // capacity aligned with v2 so the two paths produce the same lossy
    // quantization decisions and can be compared head-to-head. v2 is bounded
    // by cusz's empirical bklen <= 8192 limit.
    int capacity = 8192;
    int intv_radius = capacity >> 1;
    meanInfo<T> mean_info;

    int* type_d;
    T* unpred_data_d;
    unsigned int* unpred_count_d;
    CUDA_CHECK(cudaMalloc(&type_d, num_elements * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&unpred_data_d, num_elements * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&unpred_count_d, sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(unpred_count_d, 0, sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(type_d, 0, num_elements * sizeof(int)));

    gpu_prediction_and_quantization_2d_with_eb<T>(
        data_d, precisions_d, (int)r1, (int)r2, title_size,threads_per_block,
        type_d, unpred_data_d, unpred_count_d, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    int* type_h_image = (int*)malloc(num_elements * sizeof(int));
    T* data_h = (T*)malloc(num_elements * sizeof(T));
    unsigned int unpred_count_h = 0;
    CUDA_CHECK(cudaMemcpy(type_h_image, type_d, num_elements * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&unpred_count_h, unpred_count_d, sizeof(unsigned int), cudaMemcpyDeviceToHost));
    // The GPU kernel writes type[gidx] in image-row-major order, and pushes
    // unpredictable values via atomicAdd in non-deterministic order. The CPU
    // decoder (sz_decompress_2d_with_eb) consumes type/unpredictable in
    // block-row-major order. We reorder both on the host before Huffman:
    //   - type is reshuffled via the (bi, bj, li, lj) -> gidx mapping.
    //   - unpred values are reconstructed from the original input data, which
    //     equals the encoder's stored value (`s_unpred[*] = cur_data`) for
    //     every type==0 cell.
    CUDA_CHECK(cudaMemcpy(data_h, data_d, num_elements * sizeof(T), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(type_d));
    CUDA_CHECK(cudaFree(unpred_data_d));
    CUDA_CHECK(cudaFree(unpred_count_d));

    int* type_h = (int*)malloc(num_elements * sizeof(int));
    T* unpred_h = (T*)malloc(unpred_count_h ? unpred_count_h * sizeof(T) : sizeof(T));
    size_t out_pos = 0;
    size_t unpred_emit = 0;
    const int bs = size.block_size;
    for (size_t bi = 0; bi < size.num_x; ++bi) {
        int sx = ((int)bi + 1) * bs < (int)size.d1 ? bs : (int)size.d1 - (int)bi * bs;
        for (size_t bj = 0; bj < size.num_y; ++bj) {
            int sy = ((int)bj + 1) * bs < (int)size.d2 ? bs : (int)size.d2 - (int)bj * bs;
            for (int li = 0; li < sx; ++li) {
                for (int lj = 0; lj < sy; ++lj) {
                    size_t gidx = ((size_t)bi * bs + li) * size.d2 + ((size_t)bj * bs + lj);
                    int tv = type_h_image[gidx];
                    type_h[out_pos++] = tv;
                    if (tv == 0) {
                        if (unpred_emit < unpred_count_h) unpred_h[unpred_emit] = data_h[gidx];
                        unpred_emit++;
                    }
                }
            }
        }
    }
    if (unpred_emit != unpred_count_h) {
        fprintf(stderr, "v1 reorder: type==0 count %zu != kernel unpred_count %u\n",
                unpred_emit, unpred_count_h);
    }
    free(type_h_image);
    free(data_h);

    // CPU: pack compressed output (same format as sz_compress_2d_with_eb)
    size_t unpredictable_count = unpred_count_h;
    unsigned char* indicator = (unsigned char*)calloc(size.num_blocks, sizeof(unsigned char));
    size_t reg_count = 0;

    size_t est_size = (size_t)(num_elements * sizeof(T) * 1.2);
    unsigned char* compressed = (unsigned char*)malloc(est_size);
    unsigned char* compressed_pos = compressed;

    write_variable_to_dst(compressed_pos, size.block_size);
    write_variable_to_dst(compressed_pos, (char)false);
    write_variable_to_dst(compressed_pos, intv_radius);
    write_variable_to_dst(compressed_pos, mean_info);
    write_variable_to_dst(compressed_pos, reg_count);
    write_variable_to_dst(compressed_pos, unpredictable_count);
    write_array_to_dst(compressed_pos, unpred_h, unpredictable_count);
    convertIntArray2ByteArray_fast_1b_to_result_sz(indicator, size.num_blocks, compressed_pos);
    Huffman_encode_tree_and_data(2 * capacity, type_h, num_elements, compressed_pos);

    compressed_size = compressed_pos - compressed;
    free(indicator);
    free(unpred_h);
    free(type_h);
    return compressed;
}

// ==================== Main Host Wrapper ====================

template<typename T>
unsigned char*
sz_compress_cp_preserve_2d_offline_gpu(const T* U, const T* V, size_t r1, size_t r2,
                                       size_t& compressed_size, bool transpose, double max_pwr_eb)
{
    size_t num_elements = r1 * r2;

    // GPU memory allocation
    T* U_d; T* V_d;
    double* eb_d; double* eb_u_d; double* eb_v_d;
    int* eb_quant_index_d;

    CUDA_CHECK(cudaMalloc(&U_d, num_elements * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&V_d, num_elements * sizeof(T)));
    CUDA_CHECK(cudaMalloc(&eb_d, num_elements * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&eb_u_d, num_elements * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&eb_v_d, num_elements * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&eb_quant_index_d, 2 * num_elements * sizeof(int)));

    // H2D
    CUDA_CHECK(cudaMemcpy(U_d, U, num_elements * sizeof(T), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(V_d, V, num_elements * sizeof(T), cudaMemcpyHostToDevice));

    // Kernel 0: init eb to max_pwr_eb
    {
        int threads = 256;
        int blocks = ceil_div((int)num_elements, threads);
        fill_double_kernel<<<blocks, threads>>>(eb_d, num_elements, max_pwr_eb);
    }

    // Kernel 1: compute error bounds
    printf("GPU: compute eb\n");
    {
        dim3 block(16, 16);
        dim3 grid(ceil_div((int)r2 - 1, 16), ceil_div((int)r1 - 1, 16));
        compute_eb_kernel<T><<<grid, block>>>(U_d, V_d, eb_d, (int)r1, (int)r2);
    }

    // Kernel 2: EB scale + exponential quantize
    const int base = 4;
    double log2_of_base = log2((double)base);
    const double threshold = std::numeric_limits<double>::epsilon();
    {
        int threads = 256;
        int blocks = ceil_div((int)num_elements, threads);
        eb_scale_and_quantize_kernel<T><<<blocks, threads>>>(
            U_d, V_d, eb_d, eb_u_d, eb_v_d, eb_quant_index_d,
            num_elements, base, log2_of_base, threshold);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("GPU: compute eb done\n");

    // D2H: eb_quant_index for Huffman on CPU
    int* eb_quant_index = (int*)malloc(2 * num_elements * sizeof(int));
    CUDA_CHECK(cudaMemcpy(eb_quant_index, eb_quant_index_d, 2 * num_elements * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(eb_quant_index_d));
    CUDA_CHECK(cudaFree(eb_d));

    // CPU: Huffman encode EB quant indices
    printf("GPU: quantize eb done\n");
    unsigned char* compressed_eb = (unsigned char*)malloc(2 * num_elements * sizeof(int));
    unsigned char* compressed_eb_pos = compressed_eb;
    Huffman_encode_tree_and_data(2 * 1024, eb_quant_index, 2 * num_elements, compressed_eb_pos);
    size_t compressed_eb_size = compressed_eb_pos - compressed_eb;
    free(eb_quant_index);

    // GPU Phase 4: Lorenzo prediction + quantization for U and V
    int title_size = 24; // GPU_BSIZE;
    int threads_per_block = 24;
    size_t compressed_u_size = 0, compressed_v_size = 0;
    unsigned char* compressed_u = sz_compress_2d_with_eb_gpu<T>(U_d, eb_u_d, r1, r2, compressed_u_size, title_size, threads_per_block);
    unsigned char* compressed_v = sz_compress_2d_with_eb_gpu<T>(V_d, eb_v_d, r1, r2, compressed_v_size, title_size, threads_per_block);

    printf("GPU: eb_size = %ld, u_size = %ld, v_size = %ld\n",
           compressed_eb_size, compressed_u_size, compressed_v_size);

    // Free GPU memory
    CUDA_CHECK(cudaFree(U_d));
    CUDA_CHECK(cudaFree(V_d));
    CUDA_CHECK(cudaFree(eb_u_d));
    CUDA_CHECK(cudaFree(eb_v_d));

    // Pack output (same format as CPU version)
    compressed_size = sizeof(int) + sizeof(double)
                    + sizeof(size_t) + compressed_eb_size
                    + sizeof(size_t) + compressed_u_size
                    + sizeof(size_t) + compressed_v_size;
    unsigned char* compressed = (unsigned char*)malloc(compressed_size);
    unsigned char* compressed_pos = compressed;
    write_variable_to_dst(compressed_pos, base);
    write_variable_to_dst(compressed_pos, threshold);
    write_variable_to_dst(compressed_pos, compressed_eb_size);
    write_variable_to_dst(compressed_pos, compressed_u_size);
    write_variable_to_dst(compressed_pos, compressed_v_size);
    write_array_to_dst(compressed_pos, compressed_eb, compressed_eb_size);
    write_array_to_dst(compressed_pos, compressed_u, compressed_u_size);
    write_array_to_dst(compressed_pos, compressed_v, compressed_v_size);

    free(compressed_eb);
    free(compressed_u);
    free(compressed_v);
    return compressed;
}

// Explicit template instantiations
template unsigned char*
sz_compress_cp_preserve_2d_offline_gpu<float>(const float*, const float*, size_t, size_t,
                                              size_t&, bool, double);
template unsigned char*
sz_compress_cp_preserve_2d_offline_gpu<double>(const double*, const double*, size_t, size_t,
                                               size_t&, bool, double);
