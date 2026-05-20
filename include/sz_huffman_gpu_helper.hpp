// GPU Huffman helper for cpSZ offline 2D v2 path.
//
// This header intentionally exposes ONLY standard / CUDA-runtime types.
// It does NOT include any cusz headers, because cusz's c_type.h typedefs
// u1/u2/u4 at global scope and would collide with cpSZ identifiers such as
// the `u1, u2` template variables in include/sz_cp_preserve_utils.hpp.
//
// All cusz interactions are confined to src/sz_huffman_gpu_helper.cu.

#ifndef SZ_HUFFMAN_GPU_HELPER_HPP
#define SZ_HUFFMAN_GPU_HELPER_HPP

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace cpsz_phf {

// Smoke test: instantiates phf::Buf<uint16_t> and calls hist init.
// Returns 0 on success.
extern "C" int cpsz_phf_smoke_test();

// Cast in_d[i] (int) to out_d[i] (uint16_t) for i in [0, len).
// Asserts (in debug builds) that 0 <= in_d[i] < 65536.
void cast_int_to_u16(
    const int* in_d, std::uint16_t* out_d, std::size_t len, cudaStream_t stream);

// Inverse cast.
void cast_u16_to_int(
    const std::uint16_t* in_d, int* out_d, std::size_t len, cudaStream_t stream);

// Compute histogram on GPU: count occurrences of each value in [0, bklen).
// out_hist_d must point to bklen * sizeof(uint32_t) device bytes, pre-zeroed.
// Synchronous on the given stream when sync=true.
void compute_histogram_u16(
    const std::uint16_t* in_d, std::size_t len,
    std::uint32_t* out_hist_d, int bklen,
    cudaStream_t stream);

// Conservative upper bound on the bytes encode_int_to_bytes() writes for a
// given input length and codebook size. Used by callers to size the output
// buffer before calling encode_int_to_bytes(). Slightly oversized; safe.
std::size_t max_encoded_bytes(std::size_t len, int bklen);

// Magic constants framing one encoded Huffman block on disk. See the on-disk
// format spec in plans/cusz-latest-call-vast-sutherland.md.
inline constexpr std::uint32_t kHfBlockMagic = 0x4846'3230u;  // 'HF20'

// Encode `in_d` (int*, on device, length `len`) using a Huffman codebook of
// size `bklen`. Writes a self-contained Huffman block at `*byte_pos` and
// advances `*byte_pos` by the total bytes written. The block layout is:
//   [HF20: u32][bklen_used: u16][data_len: u64]
//   [phf_header_size: u32][phf_header_bytes ...]
//   [payload_size: u64][payload_bytes ...]
// `payload` is the device-side encoded blob returned by phf::high_level::encode
// (it contains rvbk + par_nbit + par_entry + bitstream internally).
//
// Caller must guarantee the destination buffer has >= max_encoded_bytes(len,
// bklen) bytes of free space starting at `*byte_pos`. The function performs a
// host-side write, so `byte_pos` is host memory.
//
// Returns 0 on success, non-zero on error (CUDA failure or PHF failure).
int encode_int_to_bytes(
    const int* in_d, std::size_t len, int bklen,
    unsigned char** byte_pos, cudaStream_t stream);

// Inverse of encode_int_to_bytes. Reads a self-contained Huffman block from
// `*byte_pos` (host memory), decodes onto `out_d` (device, length must equal
// `data_len` from the on-disk header), and advances `*byte_pos` past the
// block.
//
// Returns 0 on success; -1 on bad arguments; -10 if magic does not match;
// -11 if header is corrupted; other non-zero codes for CUDA / PHF errors.
//
// `len_check` is asserted equal to the encoded data_len if non-zero.
int decode_int_from_bytes(
    const unsigned char** byte_pos,
    int* out_d,
    std::size_t len_check,
    cudaStream_t stream);

}  // namespace cpsz_phf

#endif  // SZ_HUFFMAN_GPU_HELPER_HPP
