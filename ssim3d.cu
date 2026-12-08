#include <torch/extension.h>
#include <algorithm>
#include <cstdint>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

#include "ssim_common.cuh"

// ============================================================================
// Fused SSIM (3D), 11x11x11 separable Gaussian window (sigma = 1.5), zero
// ("same") padding. Volumes are laid out (B, C, D, H, W).
//
// Optimizations (all exact; the arithmetic and its order are unchanged):
//  * z-marching ("2.5D blocking", Micikevicius 2009): a block owns an XY tile
//    and walks along z. For every z slice it computes the X and Y passes in
//    shared memory and pushes the per-pixel result into an 11-slice ring that
//    lives in registers; the Z pass is evaluated from that ring as soon as
//    the slice 5 planes ahead is available. The X/Y-filtered statistics are
//    therefore never written to (and read back from) global memory, which
//    removes a 5-volume (forward) / 3-volume (backward) round trip.
//  * The ring is indexed with compile-time indices (z loop unrolled by 11),
//    so it stays in registers instead of spilling to local memory.
//  * Depth is split into chunks and (batch, channel, chunk) is spread over
//    the grid, so small volumes still fill the GPU.
//  * Warp-wide 32-pixel rows: coalesced loads/stores.
//  * Outputs allocated with empty_like (every element is written).
//  * dL/dmap read through its strides (broadcast gradients stay broadcast).
//  * 64-bit indexing throughout.
// ============================================================================

namespace {

using fssim::gw;
using fssim::sym_filter;
constexpr int HALO3 = fssim::HALO;
constexpr int WIN3  = fssim::WIN;           // 11
constexpr int TW3   = 32;                   // tile width (= warp)
constexpr int TH3   = 8;                    // tile height (= warps per block)
constexpr int NT3   = TW3 * TH3;
constexpr int SW3   = TW3 + 2 * HALO3;      // 42
constexpr int SH3   = TH3 + 2 * HALO3;

// Z pass over the 11-slice ring. Unlike the X/Y passes this sums the taps
// sequentially (m = 0..10), as the original 3D kernel did. Slices s-10 .. s
// live in slots (k + 1 + m) % 11, where slot k holds slice s.
template <int N>
__device__ __forceinline__ void z_filter(const float (&ring)[WIN3][N], int k, float (&sum)[N]) {
#pragma unroll
    for (int q = 0; q < N; ++q) sum[q] = 0.f;
#pragma unroll
    for (int m = 0; m < WIN3; ++m) {
        const int slot = (k + 1 + m) % WIN3;
        const int ad = m < HALO3 ? HALO3 - m : m - HALO3;
        const float wt = gw(HALO3 - ad);
#pragma unroll
        for (int q = 0; q < N; ++q) sum[q] += ring[slot][q] * wt;
    }
}

// SSIM and its partial derivatives, as in the original 3D kernel (which, unlike
// the 2D one, neither clamps the variances nor the SSIM value).
template <bool DERIV>
__device__ __forceinline__ void ssim3d_from_stats(
    const float s[5], float C1, float C2,
    float& val, float& d_mu1, float& d_s1, float& d_s12)
{
    const float mu1 = s[0];
    const float mu2 = s[2];
    const float mu1_sq = mu1 * mu1;
    const float mu2_sq = mu2 * mu2;
    const float sigma1_sq = s[1] - mu1_sq;
    const float sigma2_sq = s[3] - mu2_sq;
    const float sigma12   = s[4] - mu1 * mu2;

    const float A  = mu1_sq + mu2_sq + C1;
    const float B  = sigma1_sq + sigma2_sq + C2;
    const float C_ = 2.f * mu1 * mu2 + C1;
    const float D_ = 2.f * sigma12 + C2;

    val = (C_ * D_) / (A * B);
    if (DERIV) {
        d_mu1 = (
            (mu2 * 2.f * D_) / (A * B)
            - (mu2 * 2.f * C_) / (A * B)
            - (mu1 * 2.f * C_ * D_) / (A * A * B)
            + (mu1 * 2.f * C_ * D_) / (A * B * B));
        d_s1  = (-C_ * D_) / (A * B * B);
        d_s12 = (2.f * C_) / (A * B);
    }
}

// Work decomposition shared by both kernels: blockIdx.z enumerates
// (plane, depth chunk) pairs.
struct ZWork {
    int p;      // plane = b * CH + c
    int z0;     // first output slice
    int z1;     // one past last output slice
};
__device__ __forceinline__ ZWork zwork(int w, int nchunks, int zc, int D) {
    ZWork r;
    r.p  = w / nchunks;
    r.z0 = (w - r.p * nchunks) * zc;
    r.z1 = min(r.z0 + zc, D);
    return r;
}

// ----------------------------------------------------------------------------
// Forward
// ----------------------------------------------------------------------------
template <bool TRAIN>
__global__ void __launch_bounds__(NT3)
fusedssim3d_fwd_kernel(
    int D, int H, int W, int works, int nchunks, int zc,
    float C1, float C2,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    float* __restrict__ ssim_map,
    float* __restrict__ dm_dmu1,
    float* __restrict__ dm_dsigma1_sq,
    float* __restrict__ dm_dsigma12)
{
    __shared__ float2 sIn[SH3][SW3];
    __shared__ float  sX[5][SH3][TW3];   // after X pass

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * TW3 + tx;
    const int x0 = blockIdx.x * TW3, y0 = blockIdx.y * TH3;
    const int gx = x0 + tx, gy = y0 + ty;
    const bool inside = gx < W && gy < H;
    const int64_t plane = (int64_t)H * W;
    const int64_t vol = plane * D;

    for (int w = blockIdx.z; w < works; w += gridDim.z) {
        const ZWork wk = zwork(w, nchunks, zc, D);
        const float* __restrict__ X = img1 + wk.p * vol;
        const float* __restrict__ Y = img2 + wk.p * vol;
        const int64_t obase = wk.p * vol + (int64_t)gy * W + gx;

        float ring[WIN3][5];
#pragma unroll
        for (int k = 0; k < WIN3; ++k)
#pragma unroll
            for (int q = 0; q < 5; ++q) ring[k][q] = 0.f;

        const int nslices = (wk.z1 - wk.z0) + 2 * HALO3;
        for (int s0 = 0; s0 < nslices; s0 += WIN3) {
#pragma unroll
            for (int k = 0; k < WIN3; ++k) {
                const int s = s0 + k;
                if (s >= nslices) break;
                const int zz = wk.z0 - HALO3 + s;   // slice entering the ring (block-uniform)

                float st[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
                if (zz >= 0 && zz < D) {
                    __syncthreads();   // previous slice is done with sIn / sX
                    const float* __restrict__ Xs = X + zz * plane;
                    const float* __restrict__ Ys = Y + zz * plane;
                    for (int i = tid; i < SH3 * SW3; i += NT3) {
                        const int ly = i / SW3, lx = i - (i / SW3) * SW3;
                        const int yy = y0 + ly - HALO3, xx = x0 + lx - HALO3;
                        float2 v = make_float2(0.f, 0.f);
                        if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                            const int64_t o = (int64_t)yy * W + xx;
                            v.x = __ldg(Xs + o);
                            v.y = __ldg(Ys + o);
                        }
                        sIn[ly][lx] = v;
                    }
                    __syncthreads();

                    // X pass (rows of the tile + Y halo)
                    for (int ly = ty; ly < SH3; ly += TH3) {
                        float st5[5];
                        fssim::stats5(sIn[ly] + tx, st5);
#pragma unroll
                        for (int q = 0; q < 5; ++q) sX[q][ly][tx] = st5[q];
                    }
                    __syncthreads();

                    // Y pass
#pragma unroll
                    for (int q = 0; q < 5; ++q)
                        st[q] = sym_filter([&](int n) { return sX[q][ty + n][tx]; });
                }
                // push into the ring: slot k holds slice s (s ≡ k mod 11)
#pragma unroll
                for (int q = 0; q < 5; ++q) ring[k][q] = st[q];

                if (s < 2 * HALO3) continue;
                // Z pass for output slice z = zz - 5
                const int z = zz - HALO3;
                float sum[5];
                z_filter(ring, k, sum);
                if (inside) {
                    float val, d_mu1, d_s1, d_s12;
                    ssim3d_from_stats<TRAIN>(sum, C1, C2, val, d_mu1, d_s1, d_s12);
                    const int64_t o = obase + (int64_t)z * plane;
                    ssim_map[o] = val;
                    if (TRAIN) {
                        dm_dmu1[o]       = d_mu1;
                        dm_dsigma1_sq[o] = d_s1;
                        dm_dsigma12[o]   = d_s12;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Backward
//   dL/dimg1 = G*(dm_dmu1*g) + 2*img1 * G*(dm_dsigma1_sq*g) + img2 * G*(dm_dsigma12*g)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(NT3)
fusedssim3d_bwd_kernel(
    int D, int H, int W, int CH, int works, int nchunks, int zc,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    const float* __restrict__ dL_dmap,
    int64_t gsb, int64_t gsc, int64_t gsd, int64_t gsh, int64_t gsw,
    float* __restrict__ dL_dimg1,
    const float* __restrict__ dm_dmu1,
    const float* __restrict__ dm_dsigma1_sq,
    const float* __restrict__ dm_dsigma12)
{
    __shared__ float sIn[3][SH3][SW3];
    __shared__ float sX[3][SH3][TW3];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * TW3 + tx;
    const int x0 = blockIdx.x * TW3, y0 = blockIdx.y * TH3;
    const int gx = x0 + tx, gy = y0 + ty;
    const bool inside = gx < W && gy < H;
    const int64_t plane = (int64_t)H * W;
    const int64_t vol = plane * D;

    for (int w = blockIdx.z; w < works; w += gridDim.z) {
        const ZWork wk = zwork(w, nchunks, zc, D);
        const int64_t base = wk.p * vol;
        const float* __restrict__ G = dL_dmap + (int64_t)(wk.p / CH) * gsb + (int64_t)(wk.p % CH) * gsc;
        const int64_t obase = base + (int64_t)gy * W + gx;

        float ring[WIN3][3];
#pragma unroll
        for (int k = 0; k < WIN3; ++k)
#pragma unroll
            for (int q = 0; q < 3; ++q) ring[k][q] = 0.f;

        const int nslices = (wk.z1 - wk.z0) + 2 * HALO3;
        for (int s0 = 0; s0 < nslices; s0 += WIN3) {
#pragma unroll
            for (int k = 0; k < WIN3; ++k) {
                const int s = s0 + k;
                if (s >= nslices) break;
                const int zz = wk.z0 - HALO3 + s;

                float st[3] = {0.f, 0.f, 0.f};
                if (zz >= 0 && zz < D) {
                    __syncthreads();
                    const int64_t sb = base + (int64_t)zz * plane;
                    const float* __restrict__ Gs = G + zz * gsd;
                    for (int i = tid; i < SH3 * SW3; i += NT3) {
                        const int ly = i / SW3, lx = i - (i / SW3) * SW3;
                        const int yy = y0 + ly - HALO3, xx = x0 + lx - HALO3;
                        float v0 = 0.f, v1 = 0.f, v2 = 0.f;
                        if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                            const int64_t o = sb + (int64_t)yy * W + xx;
                            const float chain = __ldg(Gs + yy * gsh + xx * gsw);
                            v0 = __ldg(dm_dmu1 + o)       * chain;
                            v1 = __ldg(dm_dsigma1_sq + o) * chain;
                            v2 = __ldg(dm_dsigma12 + o)   * chain;
                        }
                        sIn[0][ly][lx] = v0;
                        sIn[1][ly][lx] = v1;
                        sIn[2][ly][lx] = v2;
                    }
                    __syncthreads();

                    for (int ly = ty; ly < SH3; ly += TH3) {
#pragma unroll
                        for (int q = 0; q < 3; ++q) {
                            const float* row = sIn[q][ly] + tx;
                            sX[q][ly][tx] = sym_filter([&](int n) { return row[n]; });
                        }
                    }
                    __syncthreads();

#pragma unroll
                    for (int q = 0; q < 3; ++q)
                        st[q] = sym_filter([&](int n) { return sX[q][ty + n][tx]; });
                }
#pragma unroll
                for (int q = 0; q < 3; ++q) ring[k][q] = st[q];

                if (s < 2 * HALO3) continue;
                const int z = zz - HALO3;
                float sum[3];
                z_filter(ring, k, sum);
                if (inside) {
                    const int64_t o = obase + (int64_t)z * plane;
                    dL_dimg1[o] = fssim::chain_rule(sum, __ldg(img1 + o), __ldg(img2 + o));
                }
            }
        }
        __syncthreads();
    }
}

// Split depth into chunks so that there are enough blocks to fill the GPU.
// Each chunk re-computes 10 halo slices, so chunks are kept >= 16 slices.
struct ZSplit { int nchunks, zc, works; dim3 grid; };
inline ZSplit zsplit(int D, int H, int W, int planes) {
    const int tiles = ((W + TW3 - 1) / TW3) * ((H + TH3 - 1) / TH3);
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const int64_t target = 8LL * sms;               // ~8 blocks per SM
    const int64_t have = (int64_t)tiles * planes;
    int nchunks = 1;
    if (have < target) {
        nchunks = (int)std::min<int64_t>((target + have - 1) / have, std::max(1, D / 16));
        nchunks = std::max(1, nchunks);
    }
    ZSplit r;
    r.zc = (D + nchunks - 1) / nchunks;
    r.nchunks = (D + r.zc - 1) / r.zc;
    r.works = planes * r.nchunks;
    r.grid = dim3((W + TW3 - 1) / TW3, (H + TH3 - 1) / TH3, std::min(r.works, fssim::MAX_GRID_Z));
    return r;
}

} // namespace

// ------------------------------------------
// PyTorch Interface (Forward)
//   Returns (ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12).
//   If train=false, derivative Tensors are empty.
// ------------------------------------------
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fusedssim3d(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    bool train
) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(img1));
    TORCH_CHECK(img1.dim() == 5 && img1.sizes() == img2.sizes(), "fused_ssim3d: expected two (B, C, D, H, W) tensors of equal shape");
    TORCH_CHECK(img1.scalar_type() == torch::kFloat && img2.scalar_type() == torch::kFloat, "fused_ssim3d: expected float32 tensors");
    const int B  = img1.size(0);
    const int CH = img1.size(1);
    const int D  = img1.size(2);
    const int H  = img1.size(3);
    const int W  = img1.size(4);

    auto x = img1.contiguous();
    auto y = img2.contiguous();
    auto ssim_map = torch::empty_like(x, torch::MemoryFormat::Contiguous);
    auto dm_dmu1       = train ? torch::empty_like(ssim_map) : torch::empty({0}, x.options());
    auto dm_dsigma1_sq = train ? torch::empty_like(ssim_map) : torch::empty({0}, x.options());
    auto dm_dsigma12   = train ? torch::empty_like(ssim_map) : torch::empty({0}, x.options());
    if (ssim_map.numel() == 0) return std::make_tuple(ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12);

    const ZSplit zs = zsplit(D, H, W, B * CH);
    const dim3 block(TW3, TH3);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (train) {
        fusedssim3d_fwd_kernel<true><<<zs.grid, block, 0, stream>>>(
            D, H, W, zs.works, zs.nchunks, zs.zc, C1, C2,
            x.data_ptr<float>(), y.data_ptr<float>(), ssim_map.data_ptr<float>(),
            dm_dmu1.data_ptr<float>(), dm_dsigma1_sq.data_ptr<float>(), dm_dsigma12.data_ptr<float>());
    } else {
        fusedssim3d_fwd_kernel<false><<<zs.grid, block, 0, stream>>>(
            D, H, W, zs.works, zs.nchunks, zs.zc, C1, C2,
            x.data_ptr<float>(), y.data_ptr<float>(), ssim_map.data_ptr<float>(),
            nullptr, nullptr, nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12);
}

// ------------------------------------------
// PyTorch Interface (Backward)
// ------------------------------------------
torch::Tensor
fusedssim_backward3d(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    torch::Tensor &dL_dmap,
    torch::Tensor &dm_dmu1,
    torch::Tensor &dm_dsigma1_sq,
    torch::Tensor &dm_dsigma12
) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(img1));
    const int B  = img1.size(0);
    const int CH = img1.size(1);
    const int D  = img1.size(2);
    const int H  = img1.size(3);
    const int W  = img1.size(4);

    auto x = img1.contiguous();
    auto y = img2.contiguous();
    auto a = dm_dmu1.contiguous();
    auto b = dm_dsigma1_sq.contiguous();
    auto c = dm_dsigma12.contiguous();
    auto g = dL_dmap.expand_as(x);
    if (g.scalar_type() != torch::kFloat) g = g.to(torch::kFloat);

    auto dL_dimg1 = torch::empty_like(x, torch::MemoryFormat::Contiguous);
    if (dL_dimg1.numel() == 0) return dL_dimg1;

    const ZSplit zs = zsplit(D, H, W, B * CH);
    const dim3 block(TW3, TH3);
    auto stream = at::cuda::getCurrentCUDAStream();
    fusedssim3d_bwd_kernel<<<zs.grid, block, 0, stream>>>(
        D, H, W, CH, zs.works, zs.nchunks, zs.zc,
        x.data_ptr<float>(), y.data_ptr<float>(),
        g.data_ptr<float>(), g.stride(0), g.stride(1), g.stride(2), g.stride(3), g.stride(4),
        dL_dimg1.data_ptr<float>(),
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dL_dimg1;
}
