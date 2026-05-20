// GPU Huffman helper for cpSZ offline 2D v2 path.
//
// This translation unit is the ONLY place in cpSZ that includes cusz headers.
// cusz's c_type.h typedefs u1/u2/u4 at global scope, which would collide with
// cpSZ identifiers such as the `u1, u2` template variables in
// include/sz_cp_preserve_utils.hpp. Keep this file self-contained.

#include "sz_huffman_gpu_helper.hpp"

#include "hf.h"
#include "hf_hl.hh"
#include "kernel/hist.hh"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

namespace cpsz_phf {

namespace {

__global__ void int_to_u16_kernel(
    const int* __restrict__ in, std::uint16_t* __restrict__ out, std::size_t n)
{
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int v = in[i];
#ifndef NDEBUG
    assert(static_cast<unsigned>(v) < 65536u);
#endif
    out[i] = static_cast<std::uint16_t>(v);
}

__global__ void u16_to_int_kernel(
    const std::uint16_t* __restrict__ in, int* __restrict__ out, std::size_t n)
{
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = static_cast<int>(in[i]);
}

// Atomic-add histogram. Works for any bklen, including bklen=65536 where
// cusz's p2013 shared-memory kernel computes r_per_block=0 (uses zero shmem
// then divides by zero in `tix % repeat`). Global atomics on modern GPUs
// are fast enough for our scale (~1M inputs).
__global__ void atomic_hist_u16_kernel(
    const std::uint16_t* __restrict__ in, std::size_t n,
    std::uint32_t* __restrict__ hist, int bklen)
{
    std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        std::uint16_t v = in[i];
        if (static_cast<int>(v) < bklen) atomicAdd(&hist[v], 1u);
    }
}

}  // namespace

extern "C" int cpsz_phf_smoke_test()
{
    const std::size_t inlen = 1024;
    const std::uint16_t bklen = 256;

    phf::Buf<std::uint16_t> buf(inlen, bklen);

    int grid_dim = 0, block_dim = 0, shmem_use = 0, r_per_block = 0;
    psz::module::GPU_histogram_generic<std::uint16_t>::init(
        inlen, bklen, grid_dim, block_dim, shmem_use, r_per_block);

    std::printf(
        "[cpsz_phf_smoke] hist init: grid=%d block=%d shmem=%d r_per_block=%d\n",
        grid_dim, block_dim, shmem_use, r_per_block);
    return 0;
}

void cast_int_to_u16(
    const int* in_d, std::uint16_t* out_d, std::size_t len, cudaStream_t stream)
{
    if (len == 0) return;
    constexpr int kTpb = 256;
    int blocks = static_cast<int>((len + kTpb - 1) / kTpb);
    int_to_u16_kernel<<<blocks, kTpb, 0, stream>>>(in_d, out_d, len);
}

void cast_u16_to_int(
    const std::uint16_t* in_d, int* out_d, std::size_t len, cudaStream_t stream)
{
    if (len == 0) return;
    constexpr int kTpb = 256;
    int blocks = static_cast<int>((len + kTpb - 1) / kTpb);
    u16_to_int_kernel<<<blocks, kTpb, 0, stream>>>(in_d, out_d, len);
}

void compute_histogram_u16(
    const std::uint16_t* in_d, std::size_t len,
    std::uint32_t* out_hist_d, int bklen,
    cudaStream_t stream)
{
    if (len == 0 || bklen == 0) return;

    // cusz's GPU_histogram_generic uses a shared-memory p2013 kernel that
    // fails for bklen >= ~16384 (r_per_block becomes 0, then divides by 0).
    // We need bklen up to 65536 for cpSZ's `type` array (capacity=65536), so
    // use a global-atomic kernel which is correct for any bklen.
    constexpr int kTpb = 256;
    int grid = static_cast<int>(std::min<std::size_t>((len + kTpb - 1) / kTpb,
                                                     static_cast<std::size_t>(65535)));
    atomic_hist_u16_kernel<<<grid, kTpb, 0, stream>>>(in_d, len, out_hist_d, bklen);
}

std::size_t max_encoded_bytes(std::size_t len, int bklen)
{
    // Worst case: each input symbol becomes a 32-bit code -> 4*len bytes.
    // Plus framing, phf_header, rvbk (~bklen * 8B), par_nbit/par_entry
    // (pardeg * 8B), and slack. Conservatively oversized.
    const std::size_t framing = 4 /*magic*/ + 2 /*bklen*/ + 8 /*data_len*/
                              + 4 /*hdr_size*/ + sizeof(phf_header)
                              + 8 /*payload_size*/;
    const std::size_t per_symbol = 4 * len;
    const std::size_t per_bin    = 16 * static_cast<std::size_t>(bklen);
    const std::size_t slack      = 4096;
    return framing + per_symbol + per_bin + slack;
}

namespace {

inline void write_bytes(unsigned char*& p, const void* src, std::size_t n)
{
    std::memcpy(p, src, n);
    p += n;
}

}  // namespace

int encode_int_to_bytes(
    const int* in_d, std::size_t len, int bklen,
    unsigned char** byte_pos, cudaStream_t stream)
{
    if (byte_pos == nullptr || *byte_pos == nullptr) return -1;
    // Empirical cusz limit: bklen >= 16384 makes phf::high_level::encode
    // silently produce wrong output (build_book + encode both return SUCCESS,
    // but the encoded payload decodes to garbage). bklen <= 8192 round-trips
    // bit-exactly on both uniform and gaussian distributions up to 1M symbols.
    // cpSZ callers that need a larger alphabet must remap symbols beforehand.
    if (in_d == nullptr || len == 0 || bklen <= 0 || bklen > 8192) return -2;

    // Scratch device buffers.
    std::uint16_t* d_u16 = nullptr;
    std::uint32_t* d_hist = nullptr;
    if (cudaMalloc(&d_u16, len * sizeof(std::uint16_t)) != cudaSuccess) return -3;
    if (cudaMalloc(&d_hist, static_cast<std::size_t>(bklen) * sizeof(std::uint32_t))
        != cudaSuccess) {
        cudaFree(d_u16);
        return -3;
    }
    cudaMemsetAsync(d_hist, 0, static_cast<std::size_t>(bklen) * sizeof(std::uint32_t),
                    stream);

    cast_int_to_u16(in_d, d_u16, len, stream);
    compute_histogram_u16(d_u16, len, d_hist, bklen, stream);

    // Host histogram for codebook construction.
    std::vector<std::uint32_t> h_hist(bklen);
    if (cudaMemcpyAsync(h_hist.data(), d_hist,
                        static_cast<std::size_t>(bklen) * sizeof(std::uint32_t),
                        cudaMemcpyDeviceToHost, stream)
        != cudaSuccess) {
        cudaFree(d_u16);
        cudaFree(d_hist);
        return -4;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        cudaFree(d_u16);
        cudaFree(d_hist);
        return -5;
    }

    // PHF encode.
    phf::Buf<std::uint16_t> buf(len, static_cast<std::uint16_t>(bklen));
    int rc_bb = phf::high_level<std::uint16_t>::build_book(
        &buf, h_hist.data(), static_cast<std::uint16_t>(bklen),
        reinterpret_cast<void*>(stream));
    if (rc_bb != PHF_SUCCESS) {
        std::fprintf(stderr, "phf build_book failed: %d\n", rc_bb);
        cudaFree(d_u16); cudaFree(d_hist);
        return -8;
    }

    std::uint8_t* d_payload = nullptr;
    std::size_t  payload_len = 0;
    phf_header   header{};
    int rc_enc = phf::high_level<std::uint16_t>::encode(
        &buf, d_u16, len, &d_payload, &payload_len, header,
        reinterpret_cast<void*>(stream));
    cudaStreamSynchronize(stream);
    if (rc_enc != PHF_SUCCESS) {
        std::fprintf(stderr, "phf encode failed: %d\n", rc_enc);
        cudaFree(d_u16); cudaFree(d_hist);
        return -9;
    }

    // Sanity: phf_encoded_bytes(&header) should equal payload_len.
    {
        std::uint32_t expected = phf_encoded_bytes(&header);
        if (static_cast<std::size_t>(expected) != payload_len) {
            std::fprintf(stderr,
                "encode_int_to_bytes: phf_encoded_bytes(%u) != payload_len(%zu)\n",
                expected, payload_len);
            cudaFree(d_u16);
            cudaFree(d_hist);
            return -6;
        }
    }

    // Host-side write of the framed block.
    unsigned char* p = *byte_pos;
    const std::uint32_t magic = kHfBlockMagic;
    const std::uint16_t bklen_u16 = static_cast<std::uint16_t>(bklen);
    const std::uint64_t data_len_u64 = static_cast<std::uint64_t>(len);
    const std::uint32_t hdr_size = static_cast<std::uint32_t>(sizeof(phf_header));
    const std::uint64_t payload_size_u64 = static_cast<std::uint64_t>(payload_len);

    write_bytes(p, &magic, sizeof(magic));
    write_bytes(p, &bklen_u16, sizeof(bklen_u16));
    write_bytes(p, &data_len_u64, sizeof(data_len_u64));
    write_bytes(p, &hdr_size, sizeof(hdr_size));
    write_bytes(p, &header, sizeof(header));
    write_bytes(p, &payload_size_u64, sizeof(payload_size_u64));

    if (cudaMemcpy(p, d_payload, payload_len, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaFree(d_u16);
        cudaFree(d_hist);
        return -7;
    }
    p += payload_len;

    *byte_pos = p;

    cudaFree(d_u16);
    cudaFree(d_hist);
    return 0;
}

namespace {

inline void read_bytes(const unsigned char*& p, void* dst, std::size_t n)
{
    std::memcpy(dst, p, n);
    p += n;
}

}  // namespace

int decode_int_from_bytes(
    const unsigned char** byte_pos,
    int* out_d,
    std::size_t len_check,
    cudaStream_t stream)
{
    if (byte_pos == nullptr || *byte_pos == nullptr || out_d == nullptr) return -1;

    const unsigned char* p = *byte_pos;

    std::uint32_t magic = 0;
    read_bytes(p, &magic, sizeof(magic));
    if (magic != kHfBlockMagic) return -10;

    std::uint16_t bklen_u16 = 0;
    read_bytes(p, &bklen_u16, sizeof(bklen_u16));
    std::uint64_t data_len_u64 = 0;
    read_bytes(p, &data_len_u64, sizeof(data_len_u64));
    std::uint32_t hdr_size = 0;
    read_bytes(p, &hdr_size, sizeof(hdr_size));
    if (hdr_size != sizeof(phf_header)) return -11;

    phf_header header{};
    read_bytes(p, &header, sizeof(header));
    std::uint64_t payload_size_u64 = 0;
    read_bytes(p, &payload_size_u64, sizeof(payload_size_u64));

    const std::size_t len = static_cast<std::size_t>(data_len_u64);
    const int bklen = static_cast<int>(bklen_u16);
    if (len_check != 0 && len_check != len) return -12;
    if (bklen <= 0 || bklen > 8192) return -13;

    // Upload encoded payload onto device.
    std::uint8_t* d_payload = nullptr;
    if (cudaMalloc(&d_payload, payload_size_u64) != cudaSuccess) return -3;
    if (cudaMemcpyAsync(d_payload, p, payload_size_u64, cudaMemcpyHostToDevice, stream)
        != cudaSuccess) {
        cudaFree(d_payload);
        return -4;
    }

    // Scratch u16 device buffer for the decoded symbols.
    std::uint16_t* d_u16 = nullptr;
    if (cudaMalloc(&d_u16, len * sizeof(std::uint16_t)) != cudaSuccess) {
        cudaFree(d_payload);
        return -3;
    }

    phf::Buf<std::uint16_t> buf(len, static_cast<std::uint16_t>(bklen));
    phf::high_level<std::uint16_t>::decode(
        &buf, header, d_payload, d_u16, reinterpret_cast<void*>(stream));
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        cudaFree(d_u16);
        cudaFree(d_payload);
        return -5;
    }

    cast_u16_to_int(d_u16, out_d, len, stream);
    cudaStreamSynchronize(stream);

    cudaFree(d_u16);
    cudaFree(d_payload);

    p += payload_size_u64;
    *byte_pos = p;
    return 0;
}

}  // namespace cpsz_phf
