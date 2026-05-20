// End-to-end roundtrip test for the v2 (GPU Huffman) offline 2D path.
// Usage:
//   sz_compress_cp_preserve_2d_v2_test <U.dat> <V.dat> <r1> <r2> <max_eb> [mode]
//   mode = v1 | v2 (default v2)
//
// Loads single-precision U,V; runs compression + decompression with the chosen
// path; reports compressed size, lossless size, and verifies max-abs / PSNR.

#include "sz_compress_cp_preserve_2d_gpu.cuh"
#include "sz_decompress_cp_preserve_2d.hpp"
#include "sz_lossless.hpp"
#include "utils.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <string>

using namespace std;

static double diff_seconds(const timespec& a, const timespec& b) {
    return (double)(b.tv_sec - a.tv_sec)
         + (double)(b.tv_nsec - a.tv_nsec) / 1e9;
}

int main(int argc, char** argv) {
    if (argc < 6) {
        fprintf(stderr,
            "Usage: %s <U.dat> <V.dat> <r1> <r2> <max_eb> [mode=v1|v2]\n",
            argv[0]);
        return 1;
    }
    size_t num_elements = 0;
    float* U = readfile<float>(argv[1], num_elements);
    float* V = readfile<float>(argv[2], num_elements);
    int r1 = atoi(argv[3]);
    int r2 = atoi(argv[4]);
    double max_eb = atof(argv[5]);
    std::string mode = (argc >= 7) ? argv[6] : "v2";

    if ((size_t)r1 * r2 != num_elements) {
        fprintf(stderr, "r1*r2=%zu != file element count %zu\n",
                (size_t)r1 * r2, num_elements);
        return 1;
    }

    timespec t0{}, t1{};
    size_t result_size = 0;
    unsigned char* result = nullptr;
    clock_gettime(CLOCK_REALTIME, &t0);
    if (mode == "v1") {
        std::printf("[mode] v1 (CPU Huffman baseline)\n");
        result = sz_compress_cp_preserve_2d_offline_gpu(U, V, r1, r2, result_size, false, max_eb);
    } else {
        std::printf("[mode] v2 (GPU Huffman)\n");
        result = sz_compress_cp_preserve_2d_offline_gpu_v2(U, V, r1, r2, result_size, false, max_eb);
    }
    clock_gettime(CLOCK_REALTIME, &t1);
    double t_compress = diff_seconds(t0, t1);

    if (!result) {
        fprintf(stderr, "compression failed\n");
        return 1;
    }

    unsigned char* result_after_lossless = nullptr;
    size_t lossless_outsize = sz_lossless_compress(
        ZSTD_COMPRESSOR, 3, result, result_size, &result_after_lossless);

    std::printf("compressed bytes (raw) = %zu\n", result_size);
    std::printf("compressed bytes (zstd) = %zu\n", lossless_outsize);
    double cr_raw = (double)(2 * num_elements * sizeof(float)) / (double)result_size;
    double cr_zstd = (double)(2 * num_elements * sizeof(float)) / (double)lossless_outsize;
    std::printf("ratio raw / zstd = %.2fx / %.2fx\n", cr_raw, cr_zstd);
    std::printf("compression wall-clock = %.4f s\n", t_compress);

    // Decompress.
    unsigned char* result_zstd_round = nullptr;
    size_t lossless_output = sz_lossless_decompress(
        ZSTD_COMPRESSOR, result_after_lossless, lossless_outsize,
        &result_zstd_round, result_size);
    if (lossless_output != result_size) {
        fprintf(stderr, "zstd round-trip size mismatch: %zu vs %zu\n",
                lossless_output, result_size);
        return 1;
    }

    float* dec_U = nullptr;
    float* dec_V = nullptr;
    clock_gettime(CLOCK_REALTIME, &t0);
    if (mode == "v1") {
        sz_decompress_cp_preserve_2d_offline<float>(result_zstd_round, r1, r2, dec_U, dec_V);
    } else {
        sz_decompress_cp_preserve_2d_offline_gpu_v2<float>(result_zstd_round, r1, r2, dec_U, dec_V);
    }
    clock_gettime(CLOCK_REALTIME, &t1);
    double t_decompress = diff_seconds(t0, t1);
    std::printf("decompression wall-clock = %.4f s\n", t_decompress);

    std::printf("=== U verification ===\n");
    verify(U, dec_U, num_elements);
    std::printf("=== V verification ===\n");
    verify(V, dec_V, num_elements);

    // Write decompressed channels so CP extraction can read them back.
    std::string outU = std::string(argv[1]) + ".dec";
    std::string outV = std::string(argv[2]) + ".dec";
    writefile(outU.c_str(), dec_U, num_elements);
    writefile(outV.c_str(), dec_V, num_elements);
    std::printf("decompressed written to %s and %s\n", outU.c_str(), outV.c_str());

    free(result);
    free(result_after_lossless);
    free(result_zstd_round);
    free(dec_U);
    free(dec_V);
    free(U);
    free(V);
    return 0;
}
