// Smoke + correctness test for cpsz <-> cusz PHF integration.
//   - Step 1: phf::Buf<uint16_t> + GPU_histogram_generic::init link & run.
//   - Step 2: int<->uint16 cast and GPU histogram numerically match CPU.

#include "sz_huffman_gpu_helper.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_runtime.h>

#define CHECK(call)                                                              \
    do {                                                                          \
        cudaError_t err = (call);                                                 \
        if (err != cudaSuccess) {                                                 \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,   \
                         cudaGetErrorString(err));                                \
            std::exit(2);                                                         \
        }                                                                         \
    } while (0)

static int test_cast_and_hist(std::size_t N, int bklen, std::uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, bklen - 1);

    std::vector<int> host_int(N);
    for (std::size_t i = 0; i < N; ++i) host_int[i] = dist(rng);

    // CPU reference histogram
    std::vector<std::uint32_t> cpu_hist(bklen, 0);
    for (int v : host_int) cpu_hist[v] += 1;

    int* d_int = nullptr;
    std::uint16_t* d_u16 = nullptr;
    std::uint32_t* d_hist = nullptr;
    CHECK(cudaMalloc(&d_int, N * sizeof(int)));
    CHECK(cudaMalloc(&d_u16, N * sizeof(std::uint16_t)));
    CHECK(cudaMalloc(&d_hist, bklen * sizeof(std::uint32_t)));

    CHECK(cudaMemcpy(d_int, host_int.data(), N * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_hist, 0, bklen * sizeof(std::uint32_t)));

    cpsz_phf::cast_int_to_u16(d_int, d_u16, N, /*stream=*/0);

    // Round-trip cast back: int -> u16 -> int, must match.
    int* d_int_rt = nullptr;
    CHECK(cudaMalloc(&d_int_rt, N * sizeof(int)));
    cpsz_phf::cast_u16_to_int(d_u16, d_int_rt, N, /*stream=*/0);

    std::vector<int> host_int_rt(N);
    CHECK(cudaMemcpy(host_int_rt.data(), d_int_rt, N * sizeof(int), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < N; ++i) {
        if (host_int_rt[i] != host_int[i]) {
            std::fprintf(stderr, "cast round-trip mismatch at i=%zu: got %d want %d\n",
                         i, host_int_rt[i], host_int[i]);
            return 1;
        }
    }

    cpsz_phf::compute_histogram_u16(d_u16, N, d_hist, bklen, /*stream=*/0);
    CHECK(cudaDeviceSynchronize());

    std::vector<std::uint32_t> gpu_hist(bklen);
    CHECK(cudaMemcpy(gpu_hist.data(), d_hist, bklen * sizeof(std::uint32_t),
                     cudaMemcpyDeviceToHost));

    std::uint64_t gpu_total = 0;
    for (auto x : gpu_hist) gpu_total += x;
    if (gpu_total != static_cast<std::uint64_t>(N)) {
        std::fprintf(stderr, "GPU hist total = %llu, expected N = %zu\n",
                     (unsigned long long)gpu_total, N);
        return 1;
    }

    for (int v = 0; v < bklen; ++v) {
        if (gpu_hist[v] != cpu_hist[v]) {
            std::fprintf(stderr, "hist mismatch at bin %d: gpu=%u cpu=%u\n",
                         v, gpu_hist[v], cpu_hist[v]);
            return 1;
        }
    }

    cudaFree(d_int);
    cudaFree(d_u16);
    cudaFree(d_int_rt);
    cudaFree(d_hist);
    return 0;
}

// Encode + decode an int array and verify bit-exact round-trip.
// distribution=0: uniform [0, bklen-1].
// distribution=1: gaussian centered at bklen/2 with std=bklen/16 (mimics cpSZ
// type distribution which clusters near intv_radius).
static int test_encode_decode_roundtrip(std::size_t N, int bklen, std::uint32_t seed,
                                        int distribution = 0)
{
    std::mt19937 rng(seed);
    std::vector<int> host_int(N);
    if (distribution == 0) {
        std::uniform_int_distribution<int> dist(0, bklen - 1);
        for (std::size_t i = 0; i < N; ++i) host_int[i] = dist(rng);
    } else {
        std::normal_distribution<double> dist((double)bklen / 2.0, (double)bklen / 16.0);
        for (std::size_t i = 0; i < N; ++i) {
            int v = (int)std::round(dist(rng));
            if (v < 0) v = 0;
            if (v >= bklen) v = bklen - 1;
            host_int[i] = v;
        }
    }

    int* d_in = nullptr;
    int* d_out = nullptr;
    CHECK(cudaMalloc(&d_in, N * sizeof(int)));
    CHECK(cudaMalloc(&d_out, N * sizeof(int)));
    CHECK(cudaMemcpy(d_in, host_int.data(), N * sizeof(int), cudaMemcpyHostToDevice));

    std::vector<unsigned char> blob(cpsz_phf::max_encoded_bytes(N, bklen));
    unsigned char* wpos = blob.data();
    int rc = cpsz_phf::encode_int_to_bytes(d_in, N, bklen, &wpos, 0);
    if (rc != 0) { std::fprintf(stderr, "encode rc=%d\n", rc); return rc; }

    const unsigned char* rpos = blob.data();
    rc = cpsz_phf::decode_int_from_bytes(&rpos, d_out, N, 0);
    if (rc != 0) { std::fprintf(stderr, "decode rc=%d\n", rc); return rc; }

    std::vector<int> host_out(N);
    CHECK(cudaMemcpy(host_out.data(), d_out, N * sizeof(int), cudaMemcpyDeviceToHost));

    std::size_t diff_count = 0;
    int first_bad = -1;
    for (std::size_t i = 0; i < N; ++i) {
        if (host_out[i] != host_int[i]) {
            if (diff_count == 0) first_bad = static_cast<int>(i);
            diff_count++;
        }
    }
    if (diff_count != 0) {
        std::fprintf(stderr, "round-trip diff: %zu mismatches, first at i=%d (got=%d want=%d)\n",
                     diff_count, first_bad,
                     host_out[first_bad], host_int[first_bad]);
        cudaFree(d_in); cudaFree(d_out);
        return 1;
    }

    cudaFree(d_in);
    cudaFree(d_out);

    // Sanity: rpos should match wpos.
    if (rpos != wpos) {
        std::fprintf(stderr, "rpos/wpos mismatch: %zu vs %zu\n",
                     (std::size_t)(rpos - blob.data()),
                     (std::size_t)(wpos - blob.data()));
        return 1;
    }
    return 0;
}

// Encode a deterministic int array and check framing fields.
static int test_encode_framing(std::size_t N, int bklen, std::uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, bklen - 1);
    std::vector<int> host_int(N);
    for (std::size_t i = 0; i < N; ++i) host_int[i] = dist(rng);

    int* d_int = nullptr;
    CHECK(cudaMalloc(&d_int, N * sizeof(int)));
    CHECK(cudaMemcpy(d_int, host_int.data(), N * sizeof(int), cudaMemcpyHostToDevice));

    std::size_t cap = cpsz_phf::max_encoded_bytes(N, bklen);
    std::vector<unsigned char> dst(cap, 0xAB);
    unsigned char* pos = dst.data();
    int rc = cpsz_phf::encode_int_to_bytes(d_int, N, bklen, &pos, /*stream=*/0);
    if (rc != 0) {
        std::fprintf(stderr, "encode_int_to_bytes rc=%d\n", rc);
        return rc;
    }
    std::size_t written = static_cast<std::size_t>(pos - dst.data());

    // Parse framing.
    const unsigned char* p = dst.data();
    std::uint32_t magic = 0;
    std::memcpy(&magic, p, sizeof(magic)); p += sizeof(magic);
    if (magic != cpsz_phf::kHfBlockMagic) {
        std::fprintf(stderr, "magic mismatch: got 0x%08x\n", magic);
        return 1;
    }
    std::uint16_t bklen_read = 0;
    std::memcpy(&bklen_read, p, sizeof(bklen_read)); p += sizeof(bklen_read);
    if (bklen_read != static_cast<std::uint16_t>(bklen)) {
        std::fprintf(stderr, "bklen mismatch: %u vs %d\n", bklen_read, bklen);
        return 1;
    }
    std::uint64_t data_len = 0;
    std::memcpy(&data_len, p, sizeof(data_len)); p += sizeof(data_len);
    if (data_len != N) {
        std::fprintf(stderr, "data_len mismatch: %llu vs %zu\n",
                     (unsigned long long)data_len, N);
        return 1;
    }
    std::uint32_t hdr_size = 0;
    std::memcpy(&hdr_size, p, sizeof(hdr_size)); p += sizeof(hdr_size);
    p += hdr_size;  // skip phf_header
    std::uint64_t payload_size = 0;
    std::memcpy(&payload_size, p, sizeof(payload_size)); p += sizeof(payload_size);
    std::size_t expected_written = (p - dst.data()) + payload_size;
    if (written != expected_written) {
        std::fprintf(stderr, "byte count mismatch: written=%zu expected=%zu\n",
                     written, expected_written);
        return 1;
    }
    if (written > cap) {
        std::fprintf(stderr, "overflow! written=%zu cap=%zu\n", written, cap);
        return 1;
    }

    double cr = (double)(N * sizeof(int)) / (double)written;
    std::printf("  -> written=%zu (cap=%zu, CR vs int=%.2fx, payload=%llu)\n",
                written, cap, cr, (unsigned long long)payload_size);

    cudaFree(d_int);
    return 0;
}

int main()
{
    int rc = cpsz_phf::cpsz_phf_smoke_test();
    if (rc != 0) {
        std::fprintf(stderr, "[smoke] cpsz_phf_smoke_test failed: %d\n", rc);
        return rc;
    }

    struct Case { std::size_t N; int bklen; };
    // bklen capped at 8192 (cusz silently produces wrong output for bklen
    // >= 16384, see encode_int_to_bytes for details).
    const Case cases[] = {
        { 1024, 16 },          // tiny, eb-like sparse range
        { 65536, 256 },        // medium, eb bklen
        { 1u << 20, 4096 },    // 1M elements, conservative type bklen
        { 1u << 20, 8192 },    // 1M elements, max safe type bklen
    };
    for (auto& c : cases) {
        std::printf("[smoke] cast+hist N=%zu bklen=%d ... ", c.N, c.bklen);
        std::fflush(stdout);
        int r = test_cast_and_hist(c.N, c.bklen, /*seed=*/0xC0FFEE + c.bklen);
        if (r != 0) {
            std::printf("FAIL\n");
            return r;
        }
        std::printf("OK\n");

        std::printf("[smoke] encode N=%zu bklen=%d ...\n", c.N, c.bklen);
        std::fflush(stdout);
        r = test_encode_framing(c.N, c.bklen, /*seed=*/0xBEEF + c.bklen);
        if (r != 0) {
            std::printf("[smoke] encode FAIL\n");
            return r;
        }

        // Uniform random round-trip (worst case for Huffman).
        std::printf("[smoke] round-trip uniform N=%zu bklen=%d ... ", c.N, c.bklen);
        std::fflush(stdout);
        r = test_encode_decode_roundtrip(c.N, c.bklen,
                                         /*seed=*/0xD00D + c.bklen, /*dist=*/0);
        std::printf("%s\n", r == 0 ? "OK" : "FAIL");

        // Gaussian (cpSZ-like): heavily skewed toward bklen/2 -> realistic.
        std::printf("[smoke] round-trip gaussian N=%zu bklen=%d ... ", c.N, c.bklen);
        std::fflush(stdout);
        int r2 = test_encode_decode_roundtrip(c.N, c.bklen,
                                              /*seed=*/0xCAFE + c.bklen, /*dist=*/1);
        std::printf("%s\n", r2 == 0 ? "OK" : "FAIL");
        if (r2 != 0) return r2;
    }
    std::printf("[smoke] all tests passed.\n");
    return 0;
}
