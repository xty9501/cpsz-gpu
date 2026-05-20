// Rigorous CP-preservation check using FTK's robust_critical_point_in_simplex2.
//
// Reads two pairs of (U, V) fields (the original and the decompressed) of the
// same 2D regular grid, walks every triangle of the standard 2x triangulation
// of the unit cells, and uses fixed-point sign-of-determinant tests to decide
// whether each triangle contains the zero vector. Reports TP / FN / FP between
// the two sets (matched by simplex_id) so we know whether compression added,
// removed, or preserved critical points.
//
// Usage:
//   cp_robust_verify <U_orig> <V_orig> <U_dec> <V_dec> <r1> <r2>

#include <ftk/numeric/critical_point_test.hh>
#include <ftk/numeric/fixed_point.hh>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

template <typename T>
static T* readfile(const char* path, size_t& num) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) { std::fprintf(stderr, "Cannot open %s\n", path); std::exit(1); }
    fin.seekg(0, std::ios::end);
    num = fin.tellg() / sizeof(T);
    fin.seekg(0, std::ios::beg);
    T* data = (T*)std::malloc(num * sizeof(T));
    fin.read(reinterpret_cast<char*>(data), num * sizeof(T));
    fin.close();
    return data;
}

using fp_t = ftk::fixed_point<>;

// Extract set of simplex_ids where the zero vector is robustly inside.
// Mesh: for cell (i, j) in [0, r1-1) x [0, r2-1), the two simplices are:
//   id = 2*(i*(r2-1) + j) + 0:  upper triangle  (i,j) (i+1,j) (i+1,j+1)
//   id = 2*(i*(r2-1) + j) + 1:  lower triangle  (i,j) (i,j+1) (i+1,j+1)
template <typename T>
static std::unordered_set<size_t>
extract_cp_simplices(const T* U, const T* V, int r1, int r2)
{
    std::unordered_set<size_t> cps;
    cps.reserve(1u << 14);

    fp_t vf[3][2];
    int  indices[3];

    auto load = [&](int local, int idx_global) {
        indices[local] = idx_global;
        vf[local][0] = static_cast<double>(U[idx_global]);
        vf[local][1] = static_cast<double>(V[idx_global]);
    };

    for (int i = 0; i < r1 - 1; ++i) {
        for (int j = 0; j < r2 - 1; ++j) {
            size_t cell_off = static_cast<size_t>(i) * (r2 - 1) + j;

            // Upper triangle: (i, j) (i+1, j) (i+1, j+1)
            load(0, i * r2 + j);
            load(1, (i + 1) * r2 + j);
            load(2, (i + 1) * r2 + (j + 1));
            if (ftk::robust_critical_point_in_simplex2(vf, indices)) {
                cps.insert(2 * cell_off + 0);
            }

            // Lower triangle: (i, j) (i, j+1) (i+1, j+1)
            load(0, i * r2 + j);
            load(1, i * r2 + (j + 1));
            load(2, (i + 1) * r2 + (j + 1));
            if (ftk::robust_critical_point_in_simplex2(vf, indices)) {
                cps.insert(2 * cell_off + 1);
            }
        }
    }
    return cps;
}

int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(stderr,
            "Usage: %s <U_orig> <V_orig> <U_dec> <V_dec> <r1> <r2>\n", argv[0]);
        return 1;
    }
    size_t nu_o = 0, nv_o = 0, nu_d = 0, nv_d = 0;
    float* U_o = readfile<float>(argv[1], nu_o);
    float* V_o = readfile<float>(argv[2], nv_o);
    float* U_d = readfile<float>(argv[3], nu_d);
    float* V_d = readfile<float>(argv[4], nv_d);
    int r1 = std::atoi(argv[5]);
    int r2 = std::atoi(argv[6]);
    size_t expected = static_cast<size_t>(r1) * r2;
    if (nu_o != expected || nv_o != expected || nu_d != expected || nv_d != expected) {
        std::fprintf(stderr,
            "size mismatch: r1*r2=%zu, file counts (%zu %zu %zu %zu)\n",
            expected, nu_o, nv_o, nu_d, nv_d);
        return 1;
    }

    std::printf("[robust-cp] extracting critical points on original ...\n");
    auto cp_orig = extract_cp_simplices(U_o, V_o, r1, r2);
    std::printf("  |CP_orig| = %zu\n", cp_orig.size());

    std::printf("[robust-cp] extracting critical points on decompressed ...\n");
    auto cp_dec = extract_cp_simplices(U_d, V_d, r1, r2);
    std::printf("  |CP_dec|  = %zu\n", cp_dec.size());

    size_t tp = 0, fn = 0, fp = 0;
    for (auto id : cp_orig) {
        if (cp_dec.find(id) != cp_dec.end()) ++tp;
        else ++fn;
    }
    for (auto id : cp_dec) {
        if (cp_orig.find(id) == cp_orig.end()) ++fp;
    }

    std::printf("[robust-cp] TP=%zu  FN=%zu  FP=%zu\n", tp, fn, fp);
    if (cp_orig.size()) {
        std::printf("[robust-cp] recall    = TP / |CP_orig| = %.6f\n",
                    (double)tp / cp_orig.size());
    }
    if (cp_dec.size()) {
        std::printf("[robust-cp] precision = TP / |CP_dec|  = %.6f\n",
                    (double)tp / cp_dec.size());
    }
    bool pass = (fn == 0) && (fp == 0);
    std::printf("[robust-cp] %s\n", pass ? "PASS (exact CP set match)"
                                         : "FAIL (CP set differs)");

    std::free(U_o); std::free(V_o);
    std::free(U_d); std::free(V_d);
    return pass ? 0 : 2;
}
