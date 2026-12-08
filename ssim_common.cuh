#pragma once
// Pieces shared by the 2D (ssim.cu) and 3D (ssim3d.cu) CUDA kernels.
//
// All filters are written so that every kernel evaluates exactly the same
// floating-point expressions, in the same order, as the original fused-ssim
// kernels: results are bit-identical to them. Keep it that way when editing:
// do not reorder the sums or factor the weights differently.

namespace fssim {

constexpr int HALO = 5;               // window radius
constexpr int WIN  = 2 * HALO + 1;    // 11-tap window
constexpr int MAX_GRID_Z = 65535;

// float32 values of the normalised 1D Gaussian (sigma = 1.5), identical to the
// reference implementation's table. constexpr => folded into the FMAs.
__host__ __device__ __forceinline__ constexpr float gw(int k) {
    return k == 0 || k == 10 ? 0.001028380123898387f
         : k == 1 || k == 9  ? 0.0075987582094967365f
         : k == 2 || k == 8  ? 0.036000773310661316f
         : k == 3 || k == 7  ? 0.10936068743467331f
         : k == 4 || k == 6  ? 0.21300552785396576f
         :                     0.26601171493530273f;
}

// Symmetric 11-tap filter over taps 0..10 centred on tap 5:
//   sum_{d=1..5} (v(5-d) + v(5+d)) * w(5-d)  +  v(5) * w(5)
// `v(k)` returns tap k. Used for every horizontal / vertical pass.
template <class F>
__device__ __forceinline__ float sym_filter(F v) {
    float acc = 0.f;
#pragma unroll
    for (int d = 1; d <= HALO; ++d) acc += (v(HALO - d) + v(HALO + d)) * gw(HALO - d);
    acc += v(HALO) * gw(HALO);
    return acc;
}

// Horizontal pass producing the five local statistics
//   [img1, img1^2, img2, img2^2, img1*img2]
// from a row of (img1, img2) pairs; `row` points at tap 0.
__device__ __forceinline__ void stats5(const float2* row, float s[5]) {
    s[0] = sym_filter([&](int k) { return row[k].x; });
    s[1] = sym_filter([&](int k) { return row[k].x * row[k].x; });
    s[2] = sym_filter([&](int k) { return row[k].y; });
    s[3] = sym_filter([&](int k) { return row[k].y * row[k].y; });
    s[4] = sym_filter([&](int k) { return row[k].x * row[k].y; });
}

// dL/dimg1 from the three filtered products (chain rule through the stats):
//   G*(dm_dmu1*g) + 2*img1 * G*(dm_dsigma1_sq*g) + img2 * G*(dm_dsigma12*g)
__device__ __forceinline__ float chain_rule(const float sum[3], float p1, float p2) {
    return sum[0] + (2.f * p1) * sum[1] + (p2) * sum[2];
}

} // namespace fssim
