#include <torch/extension.h>
#include <algorithm>
#include <cstdint>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

#include "ssim.h"
#include "ssim_common.cuh"
#include "ssim_recompute.cuh"

// ============================================================================
// Fused SSIM (2D): 11x11 Gaussian window (sigma = 1.5), zero ("same") padding.
//
// Kernels:
//   fusedssim_fwd_kernel         SSIM map, and optionally its derivative maps
//   fusedssim_bwd_kernel         gradient from the stored derivative maps
//   fusedssim_bwd_stream_kernel  gradient (and optionally the mean loss) with the
//                                derivatives recomputed; see ssim_recompute.cuh,
//                                which also decides when to store or recompute
//
// The first two kernels split the image into 32 x 32 tiles, one per block. A
// block copies its tile plus a 5-pixel halo to shared memory. Each thread then
// walks down 8 output rows of one column: it blurs each row horizontally, keeps
// the last 11 results in registers, and blurs those vertically.
// ============================================================================

namespace {

using namespace fssim;

constexpr int TILE_W = 32;                                   // one warp per row
constexpr int ROWS_PER_THREAD = 8;                           // output rows
constexpr int THREADS_Y = 4;
constexpr int TILE_H = ROWS_PER_THREAD * THREADS_Y;          // 32
constexpr int TILE_THREADS = TILE_W * THREADS_Y;
constexpr int PADDED_W = TILE_W + 2 * HALO;                  // tile with halo
constexpr int PADDED_H = TILE_H + 2 * HALO;
constexpr int INPUT_ROWS_PER_THREAD = ROWS_PER_THREAD + 2 * HALO;

// ----------------------------------------------------------------------------
// Forward kernel
// ----------------------------------------------------------------------------
template <bool STORE_DERIVS>
__global__ void __launch_bounds__(TILE_THREADS)
fusedssim_fwd_kernel(
    ImageShape shape,
    float C1, float C2,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    float* __restrict__ ssim_map,
    float* __restrict__ dm_dmu1,
    float* __restrict__ dm_dsigma1_sq,
    float* __restrict__ dm_dsigma12)
{
    __shared__ float2 tile[PADDED_H][PADDED_W];    // (img1, img2)

    const int H = shape.H, W = shape.W;
    const int thread = threadIdx.y * TILE_W + threadIdx.x;
    const int tile_x = blockIdx.x * TILE_W;
    const int tile_y = blockIdx.y * TILE_H;
    const int first_row = threadIdx.y * ROWS_PER_THREAD;    // of this thread, in the tile
    const int x = tile_x + threadIdx.x;
    const ImagePair images = {img1, img2, H, W};

    for (int p = blockIdx.z; p < shape.planes; p += gridDim.z) {
        const int64_t plane_offset = p * ((int64_t)H * W);
        const ImagePair plane = images.plane(p);

        // 1) Load the tile and its halo
        for (int i = thread; i < PADDED_H * PADDED_W; i += TILE_THREADS) {
            const int row = i / PADDED_W, col = i % PADDED_W;
            tile[row][col] = plane.read_padded(tile_y + row - HALO, tile_x + col - HALO);
        }
        __syncthreads();

        // 2) Blur the statistics, compute SSIM
        SlidingWindow<NUM_STATS> window;
#pragma unroll
        for (int i = 0; i < INPUT_ROWS_PER_THREAD; ++i) {
            const int newest = i % WINDOW;
            filter_stats_row(tile[first_row + i] + threadIdx.x, window.slots[newest]);
            if (i < 2 * HALO) continue;    // window not full yet

            float stats[NUM_STATS];
            window.filter(newest, stats);

            const int y = tile_y + first_row + (i - 2 * HALO);
            if (x < W && y < H) {
                const SsimPixel pixel = compute_ssim<true>(stats, C1, C2);
                const int64_t offset = plane_offset + (int64_t)y * W + x;
                ssim_map[offset] = pixel.ssim;
                if (STORE_DERIVS) {
                    dm_dmu1[offset]       = pixel.derivs[DM_DMU1];
                    dm_dsigma1_sq[offset] = pixel.derivs[DM_DSIGMA1_SQ];
                    dm_dsigma12[offset]   = pixel.derivs[DM_DSIGMA12];
                }
            }
        }
        // Do not overwrite the tile while other threads still read it
        if (p + gridDim.z < shape.planes) __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Backward kernel, from stored derivative maps
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(TILE_THREADS)
fusedssim_bwd_kernel(
    ImageShape shape,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    StridedMap dL_dmap,
    float* __restrict__ dL_dimg1,
    const float* __restrict__ dm_dmu1,
    const float* __restrict__ dm_dsigma1_sq,
    const float* __restrict__ dm_dsigma12)
{
    __shared__ float tile[NUM_DERIVS][PADDED_H][PADDED_W];    // derivative map * dL/dmap

    const int H = shape.H, W = shape.W;
    const int thread = threadIdx.y * TILE_W + threadIdx.x;
    const int tile_x = blockIdx.x * TILE_W;
    const int tile_y = blockIdx.y * TILE_H;
    const int first_row = threadIdx.y * ROWS_PER_THREAD;
    const int x = tile_x + threadIdx.x;

    for (int p = blockIdx.z; p < shape.planes; p += gridDim.z) {
        const int64_t plane_offset = p * ((int64_t)H * W);
        const StridedMap upstream_plane = dL_dmap.plane(p, shape.channels);

        // 1) Load the tile and its halo, multiplied by the upstream gradient
        for (int i = thread; i < PADDED_H * PADDED_W; i += TILE_THREADS) {
            const int row = i / PADDED_W, col = i % PADDED_W;
            const int in_y = tile_y + row - HALO;
            const int in_x = tile_x + col - HALO;
            float products[NUM_DERIVS] = {0.f, 0.f, 0.f};
            if (in_y >= 0 && in_y < H && in_x >= 0 && in_x < W) {
                const int64_t offset = plane_offset + (int64_t)in_y * W + in_x;
                const float upstream = upstream_plane.read(in_y, in_x);
                products[DM_DMU1]       = __ldg(dm_dmu1 + offset)       * upstream;
                products[DM_DSIGMA1_SQ] = __ldg(dm_dsigma1_sq + offset) * upstream;
                products[DM_DSIGMA12]   = __ldg(dm_dsigma12 + offset)   * upstream;
            }
#pragma unroll
            for (int d = 0; d < NUM_DERIVS; ++d) tile[d][row][col] = products[d];
        }
        __syncthreads();

        // 2) Blur the products, apply the chain rule
        SlidingWindow<NUM_DERIVS> window;
#pragma unroll
        for (int i = 0; i < INPUT_ROWS_PER_THREAD; ++i) {
            const int newest = i % WINDOW;
#pragma unroll
            for (int d = 0; d < NUM_DERIVS; ++d) {
                const float* row = tile[d][first_row + i] + threadIdx.x;
                window.slots[newest][d] = gaussian_filter([&](int k) { return row[k]; });
            }
            if (i < 2 * HALO) continue;    // window not full yet

            float blurred[NUM_DERIVS];
            window.filter(newest, blurred);

            const int y = tile_y + first_row + (i - 2 * HALO);
            if (x < W && y < H) {
                const int64_t offset = plane_offset + (int64_t)y * W + x;
                dL_dimg1[offset] = chain_rule(blurred, __ldg(img1 + offset), __ldg(img2 + offset));
            }
        }
        if (p + gridDim.z < shape.planes) __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Kernel launchers. All tensors are contiguous, except dL_dmap.
// ----------------------------------------------------------------------------

struct DerivMaps {
    torch::Tensor dmu1, dsigma1_sq, dsigma12;
};

DerivMaps allocate_deriv_maps(const torch::Tensor& like) {
    return {torch::empty_like(like), torch::empty_like(like), torch::empty_like(like)};
}

ImageShape shape_of(const torch::Tensor& img) {
    ImageShape shape;
    shape.channels = img.size(1);
    shape.H = img.size(2);
    shape.W = img.size(3);
    shape.planes = img.size(0) * img.size(1);
    return shape;
}

StridedMap strided_map(const torch::Tensor& map) {
    return {map.data_ptr<float>(), map.stride(0), map.stride(1), map.stride(2), map.stride(3)};
}

dim3 tile_grid(const ImageShape& shape) {
    return dim3((shape.W + TILE_W - 1) / TILE_W,
                (shape.H + TILE_H - 1) / TILE_H,
                std::min(shape.planes, MAX_GRID_Z));
}

void launch_forward(float C1, float C2, const torch::Tensor& img1, const torch::Tensor& img2,
                    torch::Tensor& ssim_map) {
    const ImageShape shape = shape_of(img1);
    fusedssim_fwd_kernel<false><<<tile_grid(shape), dim3(TILE_W, THREADS_Y), 0, at::cuda::getCurrentCUDAStream()>>>(
        shape, C1, C2, img1.data_ptr<float>(), img2.data_ptr<float>(),
        ssim_map.data_ptr<float>(), nullptr, nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_forward_storing(float C1, float C2, const torch::Tensor& img1, const torch::Tensor& img2,
                            torch::Tensor& ssim_map, DerivMaps& derivs) {
    const ImageShape shape = shape_of(img1);
    fusedssim_fwd_kernel<true><<<tile_grid(shape), dim3(TILE_W, THREADS_Y), 0, at::cuda::getCurrentCUDAStream()>>>(
        shape, C1, C2, img1.data_ptr<float>(), img2.data_ptr<float>(), ssim_map.data_ptr<float>(),
        derivs.dmu1.data_ptr<float>(), derivs.dsigma1_sq.data_ptr<float>(), derivs.dsigma12.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_backward_stored(const torch::Tensor& img1, const torch::Tensor& img2,
                            const torch::Tensor& dL_dmap, const DerivMaps& derivs,
                            torch::Tensor& dL_dimg1) {
    const ImageShape shape = shape_of(img1);
    fusedssim_bwd_kernel<<<tile_grid(shape), dim3(TILE_W, THREADS_Y), 0, at::cuda::getCurrentCUDAStream()>>>(
        shape, img1.data_ptr<float>(), img2.data_ptr<float>(), strided_map(dL_dmap), dL_dimg1.data_ptr<float>(),
        derivs.dmu1.data_ptr<float>(), derivs.dsigma1_sq.data_ptr<float>(), derivs.dsigma12.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_backward_recompute(float C1, float C2, const torch::Tensor& img1, const torch::Tensor& img2,
                               const torch::Tensor& dL_dmap, torch::Tensor& dL_dimg1) {
    const ImageShape shape = shape_of(img1);
    const StreamLaunch launch = plan_stream_launch<false>(shape);
    fusedssim_bwd_stream_kernel<false><<<launch.grid, STREAM_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        shape, launch.strip_rows, C1, C2, img1.data_ptr<float>(), img2.data_ptr<float>(),
        strided_map(dL_dmap), MeanLoss{}, dL_dimg1.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Writes the gradient of the mean loss to dL_dimg1; returns the SSIM sum of each block.
torch::Tensor launch_mean_loss(float C1, float C2, const torch::Tensor& img1, const torch::Tensor& img2,
                               float scale, bool valid, torch::Tensor& dL_dimg1) {
    const ImageShape shape = shape_of(img1);
    const StreamLaunch launch = plan_stream_launch<true>(shape);
    const int64_t num_blocks = (int64_t)launch.grid.x * launch.grid.y * launch.grid.z;
    auto block_sums = torch::empty({num_blocks}, img1.options().dtype(torch::kDouble));
    fusedssim_bwd_stream_kernel<true><<<launch.grid, STREAM_THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        shape, launch.strip_rows, C1, C2, img1.data_ptr<float>(), img2.data_ptr<float>(),
        StridedMap{}, MeanLoss{scale, valid, block_sums.data_ptr<double>()}, dL_dimg1.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return block_sums;
}

// ----------------------------------------------------------------------------
// Helpers for the PyTorch interface
// ----------------------------------------------------------------------------

void check_inputs(const torch::Tensor& img1, const torch::Tensor& img2) {
    TORCH_CHECK(img1.dim() == 4 && img1.sizes() == img2.sizes(),
                "fused_ssim: expected two (B, C, H, W) tensors of equal shape");
    TORCH_CHECK(img1.scalar_type() == torch::kFloat && img2.scalar_type() == torch::kFloat,
                "fused_ssim: expected float32 tensors");
}

// The pixels averaged by "valid" padding.
torch::Tensor crop_valid(const torch::Tensor& map) {
    return map.slice(2, HALO, map.size(2) - HALO).slice(3, HALO, map.size(3) - HALO);
}

// Mean loss and gradient without the fused kernel: forward, mean, backward.
std::tuple<torch::Tensor, torch::Tensor>
mean_loss_in_separate_passes(float C1, float C2, const torch::Tensor& img1, const torch::Tensor& img2,
                             float scale, bool valid) {
    auto ssim_map = torch::empty_like(img1);
    auto derivs = allocate_deriv_maps(img1);
    launch_forward_storing(C1, C2, img1, img2, ssim_map, derivs);

    torch::Tensor dL_dmap;
    if (valid) {
        dL_dmap = torch::zeros_like(img1);
        crop_valid(dL_dmap).fill_(scale);
    } else {
        dL_dmap = torch::full({1, 1, 1, 1}, scale, img1.options()).expand_as(img1);
    }

    auto dL_dimg1 = torch::empty_like(img1);
    launch_backward_stored(img1, img2, dL_dmap, derivs, dL_dimg1);
    auto loss = valid ? crop_valid(ssim_map).mean() : ssim_map.mean();
    return std::make_tuple(loss, dL_dimg1);
}

} // namespace

// ------------------------------------------
// PyTorch Interface (Forward)
//   Returns (ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12).
//   The derivative maps are empty if train=false, and also when the backward
//   pass will recompute them (see should_store_derivatives()).
// ------------------------------------------
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
fusedssim(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    bool train
) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(img1));
    check_inputs(img1, img2);
    auto x = img1.contiguous();
    auto y = img2.contiguous();
    auto ssim_map = torch::empty_like(x);

    if (train && should_store_derivatives(x.numel())) {
        auto derivs = allocate_deriv_maps(x);
        if (x.numel() > 0) launch_forward_storing(C1, C2, x, y, ssim_map, derivs);
        return std::make_tuple(ssim_map, derivs.dmu1, derivs.dsigma1_sq, derivs.dsigma12);
    }

    if (x.numel() > 0) launch_forward(C1, C2, x, y, ssim_map);
    auto empty = torch::empty({0}, x.options());
    return std::make_tuple(ssim_map, empty, empty, empty);
}

// ------------------------------------------
// PyTorch Interface (Backward)
//   Takes the gradient wrt the SSIM map and the derivative maps from forward
//   (empty => recompute them); returns dL/d(img1).
// ------------------------------------------
torch::Tensor
fusedssim_backward(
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
    auto x = img1.contiguous();
    auto y = img2.contiguous();
    auto dL_dimg1 = torch::empty_like(x);
    if (x.numel() == 0) return dL_dimg1;

    auto upstream = dL_dmap.expand_as(x).to(torch::kFloat);    // stays broadcast
    if (dm_dmu1.numel() == 0) {
        launch_backward_recompute(C1, C2, x, y, upstream, dL_dimg1);
    } else {
        const DerivMaps derivs = {dm_dmu1.contiguous(), dm_dsigma1_sq.contiguous(), dm_dsigma12.contiguous()};
        launch_backward_stored(x, y, upstream, derivs, dL_dimg1);
    }
    return dL_dimg1;
}

// ------------------------------------------
// PyTorch Interface (Fused loss + gradient)
//   Returns (loss, dloss/dimg1) for loss = mean(ssim_map), where valid=true
//   averages only the interior of the map. No map is written to global memory.
//   The caller scales the gradient by its incoming scalar gradient.
// ------------------------------------------
std::tuple<torch::Tensor, torch::Tensor>
fusedssim_loss(
    float C1,
    float C2,
    torch::Tensor &img1,
    torch::Tensor &img2,
    bool valid
) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(img1));
    check_inputs(img1, img2);
    TORCH_CHECK(img1.numel() > 0, "fused_ssim: empty input");
    const ImageShape shape = shape_of(img1);
    TORCH_CHECK(!valid || (shape.H > 2 * HALO && shape.W > 2 * HALO),
                "fused_ssim: 'valid' padding needs H, W > 10");

    auto x = img1.contiguous();
    auto y = img2.contiguous();
    const int margin = valid ? 2 * HALO : 0;
    const int64_t count = (int64_t)shape.planes * (shape.H - margin) * (shape.W - margin);
    const float scale = 1.0f / (float)count;    // dL/dmap, as torch computes it for mean()

    // The fused kernel was faster on every GPU tried; the switch is for testing.
    static const bool use_fused_kernel = read_env_flag("FUSED_SSIM_FUSED_LOSS") != EnvFlag::OFF;
    if (!use_fused_kernel) return mean_loss_in_separate_passes(C1, C2, x, y, scale, valid);

    auto dL_dimg1 = torch::empty_like(x);
    auto block_sums = launch_mean_loss(C1, C2, x, y, scale, valid, dL_dimg1);
    auto loss = (block_sums.sum() / (double)count).to(torch::kFloat);
    return std::make_tuple(loss, dL_dimg1);
}
