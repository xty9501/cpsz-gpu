# cpSZ
Critical point preserving for vector fields

# Installation
sh build_script.sh <br>
Dependancies: ZSTD

# Run compression
./build/bin/sz_compress_cp_preserve_2d_test data/uf.dat data/vf.dat 2400 3600 0.1 <br>
Decompressed data files are data/uf.dat.out and data/vf.dat.out

# Evaluation
./external/ftk/build/bin/ex_cp_2d_bilinear 3600 2400 ./data/uf.dat ./data/vf.dat test <br>
To test 2D linear vector fields, re-build the executables and re-run the compression after changing the corresponding lines (comment line 23 and uncomment line 24) and then evaluate with the following command: <br>
./external/ftk/build/bin/ex_cp_2d 3600 2400 ./data/uf.dat ./data/vf.dat test

# v2: GPU-accelerated Huffman (offline 2D path)
The offline 2D GPU path has an experimental **v2** variant
(`sz_compress_cp_preserve_2d_offline_gpu_v2` /
`sz_decompress_cp_preserve_2d_offline_gpu_v2`) that runs all three Huffman
passes (eb_quant + type×2) on the GPU using cusz-latest's `phf::high_level`
codec, eliminating three D2H copies and three CPU Huffman tree builds.

Build prerequisite: a cusz-latest checkout at `../cusz-latest` (sibling
directory). Override with `cmake -DCPSZ_CUSZ_ROOT=<path>` or disable with
`cmake -DCPSZ_USE_GPU_HUFFMAN=OFF`.

Run:
```
./build/bin/sz_compress_cp_preserve_2d_v2_test data/uf.dat data/vf.dat 2400 3600 0.1 v2
```
Writes `data/uf.dat.dec` / `data/vf.dat.dec`. Reports PSNR/NRMSE.

Notable v2 details (full design in
`/home/<user>/.claude/plans/cusz-latest-call-vast-sutherland.md`):
- New on-disk format prefixed by magic `CSZ2` (0x43535A32); **not**
  interoperable with the v1 CPU decoder.
- Quantization band capacity reduced from 65536 → 8192 because cusz's
  `phf::high_level::encode` silently produces wrong output for `bklen >=
  16384` (verified empirically; build_book and encode both return
  `PHF_SUCCESS`).
- Unpredictable values are stored as `(linear_idx, value)` pairs because
  the GPU encoder emits them in atomicAdd order; the v2 decoder reorders
  them into the block-row-major order the CPU reconstruction expects.
  (This is also why the v1 GPU encode + CPU decode roundtrip was silently
  broken before v2: the type[] array and unpredictable[] list were both
  out of order; v2 fixes this for its own decoder.)

Validation result on data/uf.dat,vf.dat at max_eb=0.1 (v1 capacity lowered
from 65536 to 8192 to match v2, so the two paths produce bit-identical lossy
quantization decisions and can be compared head-to-head):
- PSNR U/V: 66.6345 / 68.6951 dB for **both** v1 and v2 (identical to 4 dp).
- Critical-point preservation (FTK's `robust_critical_point_in_simplex2`,
  exact fixed-point sign-of-determinant): identical for v1 and v2 —
  TP=25080, FN=112, FP=124 (recall 99.56%, precision 99.51%).
- Compressed size (zstd): v1 **9.4 MB**, v2 **28.8 MB**. v2 is bulkier
  because (a) it stores unpredictable values as `(u32 idx, T value)` pairs
  (v1 only stores the values), and (b) cusz's 4-stage coarse Huffman
  carries extra framing (`phf_header`, per-partition nbit/entry tables)
  that is cheap for very large alphabets but expensive at bklen=8192.
- Wall-clock: v1 0.80 s / 0.58 s (compress / decompress), v2 0.89 s /
  2.45 s.

Run the robust comparison with:
```
./build/bin/cp_robust_verify <U_orig> <V_orig> <U_dec> <V_dec> <r1> <r2>
```
The driver writes `<U>.dec` and `<V>.dec` files when launched as
`sz_compress_cp_preserve_2d_v2_test ... <v1|v2>`.

# v1 bug fix (offline 2D GPU path)
The original `sz_compress_cp_preserve_2d_offline_gpu` was silently broken: the
GPU encoder wrote `type[gidx]` in image-row-major order and pushed
unpredictable values via `atomicAdd` in non-deterministic order, while the
CPU decoder (`sz_decompress_2d_with_eb`) consumed both in block-row-major
order. The encoder now reorders `type` and reconstructs the
unpredictable-value list in block-row-major order on the host before CPU
Huffman, so the existing on-disk format and CPU decoder still work. The fix
is in `src/sz_compress_cp_preserve_2d_gpu.cu` (`sz_compress_2d_with_eb_gpu`).
v2 uses a different (CSZ2) on-disk format and applies the same conceptual fix
in its own decoder.