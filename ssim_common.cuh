#pragma once
// Building blocks shared by the 2D (ssim.cu, ssim_recompute.cuh) and 3D
// (ssim3d.cu) CUDA kernels: the Gaussian window, the filters, and the SSIM
// formula with its derivatives.
//
// The results are bit-identical to the original fused-ssim kernels because
// every sum below is evaluated in the same order. Keep it that way when
// editing: do not reorder the sums or factor the weights differently.

namespace fssim {

constexpr int HALO = 5;                 // window radius
constexpr int WINDOW = 2 * HALO + 1;    // 11-tap window
constexpr int MAX_GRID_Z = 65535;       // CUDA limit on gridDim.z

// The five local statistics that SSIM is computed from. G* = Gaussian blur.
enum Stat {
    MEAN_1,     // G*(img1)
    MEAN_11,    // G*(img1 * img1)
    MEAN_2,     // G*(img2)
    MEAN_22,    // G*(img2 * img2)
    MEAN_12,    // G*(img1 * img2)
    NUM_STATS
};

// The three partial derivatives of the SSIM map needed for dL/dimg1.
enum Deriv {
    DM_DMU1,
    DM_DSIGMA1_SQ,
    DM_DSIGMA12,
    NUM_DERIVS
};

// ----------------------------------------------------------------------------
// Gaussian filter
// ----------------------------------------------------------------------------

// Weight of tap 0..10 of the normalised 1D Gaussian (sigma = 1.5). A constexpr
// function rather than a table, so that weights become instruction immediates.
__host__ __device__ __forceinline__ constexpr float gauss_weight(int tap) {
    return tap == 0 || tap == 10 ? 0.001028380123898387f
         : tap == 1 || tap == 9  ? 0.0075987582094967365f
         : tap == 2 || tap == 8  ? 0.036000773310661316f
         : tap == 3 || tap == 7  ? 0.10936068743467331f
         : tap == 4 || tap == 6  ? 0.21300552785396576f
         :                         0.26601171493530273f;
}

// 1D Gaussian filter. `tap(k)` returns the k-th input, k = 0..10. Sums
// symmetric pairs from the centre outwards, then adds the centre tap.
template <class Tap>
__device__ __forceinline__ float gaussian_filter(Tap tap) {
    float sum = 0.f;
#pragma unroll
    for (int d = 1; d <= HALO; ++d)
        sum += (tap(HALO - d) + tap(HALO + d)) * gauss_weight(HALO - d);
    sum += tap(HALO) * gauss_weight(HALO);
    return sum;
}

// Horizontal pass for the five statistics. `row` points at tap 0 of a row of
// (img1, img2) pixel pairs.
__device__ __forceinline__ void filter_stats_row(const float2* row, float (&stats)[NUM_STATS]) {
    stats[MEAN_1]  = gaussian_filter([&](int k) { return row[k].x; });
    stats[MEAN_11] = gaussian_filter([&](int k) { return row[k].x * row[k].x; });
    stats[MEAN_2]  = gaussian_filter([&](int k) { return row[k].y; });
    stats[MEAN_22] = gaussian_filter([&](int k) { return row[k].y * row[k].y; });
    stats[MEAN_12] = gaussian_filter([&](int k) { return row[k].x * row[k].y; });
}

// The last 11 filtered rows (2D) or slices (3D) seen by one thread, N values
// each, from which the final filter pass is computed.
//
// This is a circular buffer: `newest` is the slot written last, and the slot
// after it holds the oldest entry. GPU registers cannot be indexed at run time,
// so `newest` must be a compile-time constant after loop unrolling. This is why
// the kernels unroll their main loop by WINDOW; otherwise the buffer would be
// placed in slow local memory.
template <int N>
struct SlidingWindow {
    float slots[WINDOW][N];

    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int slot = 0; slot < WINDOW; ++slot) clear_slot(slot);
    }

    __device__ __forceinline__ void clear_slot(int slot) {
#pragma unroll
        for (int i = 0; i < N; ++i) slots[slot][i] = 0.f;
    }

    // Slot of tap k, from k = 0 (oldest) to k = 10 (newest).
    __device__ __forceinline__ static constexpr int slot_of_tap(int newest, int k) {
        return (newest + 1 + k) % WINDOW;
    }

    // Gaussian filter over the window, summed in symmetric pairs.
    __device__ __forceinline__ void filter(int newest, float (&out)[N]) const {
#pragma unroll
        for (int i = 0; i < N; ++i)
            out[i] = gaussian_filter([&](int k) { return slots[slot_of_tap(newest, k)][i]; });
    }

    // Same filter, summed from oldest to newest. The original 3D kernels do
    // their z pass in this order, which rounds differently.
    __device__ __forceinline__ void filter_in_order(int newest, float (&out)[N]) const {
#pragma unroll
        for (int i = 0; i < N; ++i) out[i] = 0.f;
#pragma unroll
        for (int k = 0; k < WINDOW; ++k) {
#pragma unroll
            for (int i = 0; i < N; ++i)
                out[i] += slots[slot_of_tap(newest, k)][i] * gauss_weight(k);
        }
    }
};

// ----------------------------------------------------------------------------
// SSIM formula
// ----------------------------------------------------------------------------

struct SsimPixel {
    float ssim;
    float derivs[NUM_DERIVS];
};

// SSIM and its partial derivatives at one pixel. CLAMP restricts the variances
// to >= 0 and SSIM to [-1, 1] (with zero derivatives outside); the original 2D
// kernels do this and the 3D ones do not. Derivatives that the caller does not
// use are removed by the compiler.
template <bool CLAMP>
__device__ __forceinline__ SsimPixel compute_ssim(const float (&stats)[NUM_STATS], float C1, float C2) {
    const float mu1 = stats[MEAN_1];
    const float mu2 = stats[MEAN_2];
    const float mu1_sq = mu1 * mu1;
    const float mu2_sq = mu2 * mu2;

    float sigma1_sq = stats[MEAN_11] - mu1_sq;
    float sigma2_sq = stats[MEAN_22] - mu2_sq;
    const float sigma12 = stats[MEAN_12] - mu1 * mu2;
    if (CLAMP) {
        sigma1_sq = fmaxf(0.0f, sigma1_sq);
        sigma2_sq = fmaxf(0.0f, sigma2_sq);
    }

    // SSIM = (C * D) / (A * B)
    const float A = mu1_sq + mu2_sq + C1;
    const float B = sigma1_sq + sigma2_sq + C2;
    const float C = 2.f * mu1 * mu2 + C1;
    const float D = 2.f * sigma12 + C2;

    SsimPixel out;
    out.ssim = (C * D) / (A * B);
    const bool clamped = CLAMP && (out.ssim < -1.0f || out.ssim > 1.0f);
    if (CLAMP) out.ssim = fmaxf(-1.0f, fminf(1.0f, out.ssim));

    out.derivs[DM_DMU1] = clamped ? 0.0f : (
        (mu2 * 2.f * D) / (A * B)
        - (mu2 * 2.f * C) / (A * B)
        - (mu1 * 2.f * C * D) / (A * A * B)
        + (mu1 * 2.f * C * D) / (A * B * B));
    out.derivs[DM_DSIGMA1_SQ] = clamped ? 0.0f : (-C * D) / (A * B * B);
    out.derivs[DM_DSIGMA12]   = clamped ? 0.0f : (2.f * C) / (A * B);
    return out;
}

// Last step of the backward pass at one pixel. `blurred[i]` is
// G*(derivative map i * dL/dmap), and the result is
//   dL/dimg1 = blurred[DM_DMU1] + 2 * img1 * blurred[DM_DSIGMA1_SQ]
//                               +     img2 * blurred[DM_DSIGMA12]
__device__ __forceinline__ float chain_rule(const float (&blurred)[NUM_DERIVS], float img1, float img2) {
    return blurred[DM_DMU1] + (2.f * img1) * blurred[DM_DSIGMA1_SQ] + img2 * blurred[DM_DSIGMA12];
}

} // namespace fssim
