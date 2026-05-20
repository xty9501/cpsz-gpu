#ifndef _sz_cp_preserve_utils_gpu_cuh
#define _sz_cp_preserve_utils_gpu_cuh

#include <cmath>
#include <cfloat>

// ==================== Atomic Min for Double ====================

__device__ __forceinline__
void atomicMinDouble(double* addr, double val) {
    unsigned long long* addr_ull = (unsigned long long*)addr;
    unsigned long long old = *addr_ull, assumed;
    do {
        assumed = old;
        if (__longlong_as_double(assumed) <= val) break;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val));
    } while (assumed != old);
}

// ==================== Basic Utilities ====================

template<typename T>
__device__ __forceinline__
void d_accumulate(const T value, double& positive, double& negative) {
    if (value >= 0) positive += value;
    else negative += -value;
}

template<typename T>
__device__ __forceinline__
T d_MINF(const T a, const T b) {
    return (a < b) ? a : b;
}

template<typename T>
__device__ __forceinline__
T d_MAX(const T a, const T b) {
    return (a > b) ? a : b;
}

// ==================== EB Sign Preservation ====================

template<typename T>
__device__ __forceinline__
double d_max_eb_to_keep_sign(const T positive, const T negative, int degree) {
    if (negative == 0 || positive == 0) return 1.0;
    double P = 0, N = 0;
    switch (degree) {
        case 1:
            P = positive;
            N = negative;
            break;
        case 2:
            P = sqrt((double)positive);
            N = sqrt((double)negative);
            break;
        case 3:
            P = cbrt((double)positive);
            N = cbrt((double)negative);
            break;
        default:
            return 0;
    }
    return fabs(P - N) / (P + N);
}

// ==================== 2D Offline Sign Keep ====================

template<typename T>
__device__ __forceinline__
double d_max_eb_to_keep_sign_2d_offline_2(const T u0, const T u1, const int degree = 2) {
    double positive = 0, negative = 0;
    d_accumulate(u0, positive, negative);
    d_accumulate(u1, positive, negative);
    return d_max_eb_to_keep_sign(positive, negative, degree);
}

template<typename T>
__device__ __forceinline__
double d_max_eb_to_keep_sign_2d_offline_4(const T u0, const T u1, const T u2, const T u3, const int degree = 2) {
    double positive = 0, negative = 0;
    d_accumulate(u0, positive, negative);
    d_accumulate(u1, positive, negative);
    d_accumulate(u2, positive, negative);
    d_accumulate(u3, positive, negative);
    return d_max_eb_to_keep_sign(positive, negative, degree);
}

// ==================== Determinant 2x2 Sign Keep ====================

template<typename T>
__device__ __forceinline__
double d_max_eb_to_keep_sign_det2x2(const T u0, const T u1, const T u2,
                                     const T v0, const T v1, const T v2) {
    double positive = 0, negative = 0;
    d_accumulate(u0 * v1, positive, negative);
    d_accumulate(-u0 * v2, positive, negative);
    d_accumulate(u1 * v2, positive, negative);
    d_accumulate(-u1 * v0, positive, negative);
    d_accumulate(u2 * v0, positive, negative);
    d_accumulate(-u2 * v1, positive, negative);
    return d_max_eb_to_keep_sign(positive, negative, 2);
}

// ==================== Adjugate Matrix ====================

template<typename T>
__device__ __forceinline__
void d_get_adjugate_matrix_for_position(const T x0, const T x1, const T x2,
                                         const T y0, const T y1, const T y2, T c[4]) {
    T determinant = (x0 - x2) * (y1 - y2) - (x1 - x2) * (y0 - y2);
    c[0] = (y1 - y2) / determinant;
    c[1] = -(y0 - y2) / determinant;
    c[2] = -(x1 - x2) / determinant;
    c[3] = (x0 - x2) / determinant;
}

// ==================== Accumulate in Square (fixed-size array, no std::vector) ====================

template<typename T>
__device__ __forceinline__
void d_accumulate_in_square(const T coeff[6], double& positive, double& negative) {
    #pragma unroll
    for (int i = 0; i < 6; i++) {
        #pragma unroll
        for (int j = 0; j < 6; j++) {
            d_accumulate(coeff[i] * coeff[j], positive, negative);
        }
    }
}

// ==================== Eigenvalue Delta Sign Keep ====================

template<typename T>
__device__ __forceinline__
double d_max_eb_to_keep_sign_eigen_delta_2(
    const T u0, const T u1, const T u2,
    const T v0, const T v1, const T v2,
    const T x0, const T x1, const T x2,
    const T y0, const T y1, const T y2)
{
    double eb = 1;
    T c[4] = {0};
    d_get_adjugate_matrix_for_position(x0, x1, x2, y0, y1, y2, c);

    // keep sign for B
    {
        double positive = 0, negative = 0;
        d_accumulate(c[0] * u0, positive, negative);
        d_accumulate(c[1] * u1, positive, negative);
        d_accumulate(-(c[0] + c[1]) * u2, positive, negative);
        d_accumulate(c[2] * v0, positive, negative);
        d_accumulate(c[3] * v1, positive, negative);
        d_accumulate(-(c[2] + c[3]) * v2, positive, negative);
        eb = d_max_eb_to_keep_sign(positive, negative, 1);
    }
    // keep sign for C
    eb = d_MINF(eb, d_max_eb_to_keep_sign_det2x2(u0, u1, u2, v0, v1, v2));

    T m = c[1] * c[2] - c[0] * c[3];
    T C = (-m) * (u0 * v1 - u0 * v2 + u1 * v2 - u1 * v0 + u2 * v0 - u2 * v1);
    if (C == 0) return 0;
    if (C < 0) return eb;

    // keep sign for B^2 - 4*C
    {
        T coeff[6];
        coeff[0] = c[0] * u0;
        coeff[1] = c[1] * u1;
        coeff[2] = -(c[1] + c[0]) * u2;
        coeff[3] = c[2] * v0;
        coeff[4] = c[3] * v1;
        coeff[5] = -(c[3] + c[2]) * v2;

        double positive = 0, negative = 0;
        d_accumulate_in_square(coeff, positive, negative);
        d_accumulate(-4 * m * u1 * v0, positive, negative);
        d_accumulate(4 * m * u2 * v0, positive, negative);
        d_accumulate(4 * m * u0 * v1, positive, negative);
        d_accumulate(-4 * m * u2 * v1, positive, negative);
        d_accumulate(-4 * m * u0 * v2, positive, negative);
        d_accumulate(4 * m * u1 * v2, positive, negative);
        eb = d_MINF(eb, d_max_eb_to_keep_sign(positive, negative, 2));
    }
    return eb;
}

// ==================== Main: Position and Type Preservation ====================

template<typename T>
__device__ __forceinline__
double d_max_eb_to_keep_position_and_type(
    const T u0, const T u1, const T u2,
    const T v0, const T v1, const T v2,
    const T x0, const T x1, const T x2,
    const T y0, const T y1, const T y2)
{
    double u0v1 = (double)u0 * v1;
    double u1v0 = (double)u1 * v0;
    double u0v2 = (double)u0 * v2;
    double u2v0 = (double)u2 * v0;
    double u1v2 = (double)u1 * v2;
    double u2v1 = (double)u2 * v1;
    double det = u0v1 - u1v0 + u1v2 - u2v1 + u2v0 - u0v2;
    double eb = 0;

    if (det != 0) {
        bool f1 = (det / (u2v0 - u0v2) >= 1);
        bool f2 = (det / (u1v2 - u2v1) >= 1);
        bool f3 = (det / (u0v1 - u1v0) >= 1);

        if (f1 && f2 && f3) {
            // critical point found
            eb = 1;
            double eb1 = d_MINF(d_max_eb_to_keep_sign_2d_offline_2(u2v0, -u0v2),
                                d_max_eb_to_keep_sign_2d_offline_4(u0v1, -u1v0, u1v2, -u2v1));
            double eb2 = d_MINF(d_max_eb_to_keep_sign_2d_offline_2(u1v2, -u2v1),
                                d_max_eb_to_keep_sign_2d_offline_4(u0v1, -u1v0, u2v0, -u0v2));
            double eb3 = d_MINF(d_max_eb_to_keep_sign_2d_offline_2(u0v1, -u1v0),
                                d_max_eb_to_keep_sign_2d_offline_4(u1v2, -u2v1, u2v0, -u0v2));
            double eb4 = d_MINF(eb3, d_max_eb_to_keep_sign_eigen_delta_2(u0, u1, u2, v0, v1, v2, x0, x1, x2, y0, y1, y2));
            eb = d_MINF(eb1, eb2);
            eb = d_MINF(eb, eb4);
        } else {
            // no critical point
            eb = 0;
            if (!f1) {
                double eb_cur = d_MINF(d_max_eb_to_keep_sign_2d_offline_2(u2v0, -u0v2),
                                       d_max_eb_to_keep_sign_2d_offline_4(u0v1, -u1v0, u1v2, -u2v1));
                eb = d_MAX(eb, eb_cur);
            }
            if (!f2) {
                double eb_cur = d_MINF(d_max_eb_to_keep_sign_2d_offline_2(u1v2, -u2v1),
                                       d_max_eb_to_keep_sign_2d_offline_4(u0v1, -u1v0, u2v0, -u0v2));
                eb = d_MAX(eb, eb_cur);
            }
            if (!f3) {
                double eb_cur = d_MINF(d_max_eb_to_keep_sign_2d_offline_2(u0v1, -u1v0),
                                       d_max_eb_to_keep_sign_2d_offline_4(u1v2, -u2v1, u2v0, -u0v2));
                eb = d_MAX(eb, eb_cur);
            }
        }
    }
    return eb;
}

// ==================== EB Exponential Quantize ====================

__device__ __forceinline__
int d_eb_exponential_quantize(double eb, int base, double log_of_base, double threshold,
                               double& eb_out) {
    if (eb <= threshold) {
        eb_out = 0;
        return 0;
    }
    int id = (int)(log2(eb / threshold) / log_of_base);
    eb_out = pow((double)base, id) * threshold;
    return id;
}

#endif
