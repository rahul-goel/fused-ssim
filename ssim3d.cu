#include <torch/extension.h>
#include <algorithm>
#include <cstdint>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

#include "ssim3d.h"
#include "ssim_common.cuh"

// ============================================================================
// Fused SSIM (3D): 11x11x11 Gaussian window (sigma = 1.5), zero ("same")
// padding. Volumes are laid out (B, C, D, H, W).
//
// Both kernels work the same way. A block owns a 32 x 8 tile in x and y and
// walks along z, one slice per step. Each slice goes through:
//
//   load     global memory -> shared `input`      tile plus a 5-pixel halo
//   x pass   `input`       -> shared `x_blurred`  blur along x
//   y pass   `x_blurred`   -> register window     blur along y
//
// The window keeps the last 11 blurred slices. Once it is full, the z pass
// blurs across it and one output slice is written.
//
// Three slices are in progress at the same time, so that loading overlaps with
// computing and one barrier per step is enough. Step s does:
//
//   start loading slice s + 2
//   x pass of slice s + 1
//   y pass of slice s, then z pass and output
//   finish loading slice s + 2
//   barrier
//
// `input` and `x_blurred` therefore have two buffers each, slice s using buffer
// s % 2. Loading slice s + 2 overwrites slice s, whose x pass was done in the
// previous step; within a step no buffer is both read and written.
// ============================================================================

namespace {

using namespace fssim;

constexpr int TILE_W = 32;                       // one warp per row
constexpr int TILE_H = 8;
constexpr int TILE_THREADS = TILE_W * TILE_H;    // one thread per tile pixel
constexpr int PADDED_W = TILE_W + 2 * HALO;      // tile with halo
constexpr int PADDED_H = TILE_H + 2 * HALO;
constexpr int PADDED_PIXELS = PADDED_W * PADDED_H;

// ----------------------------------------------------------------------------
// Volume and work description
// ----------------------------------------------------------------------------

struct VolumeShape {
    int channels, D, H, W;
};

// Each channel of each volume in the batch is split along z into chunks, so that
// small inputs also fill the GPU. A work item is one chunk of one channel.
struct DepthChunks {
    int chunks_per_channel;
    int chunk_depth;         // output slices per chunk
    int num_items;           // batch * channels * chunks_per_channel
};

// The slices that a block walks over for one work item: the output slices plus
// HALO more on each side. Those outside the volume are zero and are skipped, so
// only steps [first_active, end_active) load and blur anything.
struct SliceWalk {
    int channel_index;       // batch * channels + channel
    int z_of_step_0;         // may be negative
    int num_steps;
    int first_active, end_active;

    __device__ __forceinline__ SliceWalk(int item, const DepthChunks& chunks, int D) {
        channel_index = item / chunks.chunks_per_channel;
        const int chunk = item - channel_index * chunks.chunks_per_channel;
        const int z_begin = chunk * chunks.chunk_depth;               // output slices
        const int z_end = min(z_begin + chunks.chunk_depth, D);       // [z_begin, z_end)
        z_of_step_0 = z_begin - HALO;
        num_steps = (z_end - z_begin) + 2 * HALO;
        first_active = max(0, -z_of_step_0);
        end_active = min(num_steps, D - z_of_step_0);
    }

    __device__ __forceinline__ int z(int step) const { return z_of_step_0 + step; }
    __device__ __forceinline__ bool active(int step) const {
        return step >= first_active && step < end_active;
    }
};

// Which of the two shared buffers a slice uses: step % 2, written as a bit mask
// because the compiler does not know that step >= 0 and `%` would cost registers.
__device__ __forceinline__ int buffer_of(int step) { return step & 1; }

// ----------------------------------------------------------------------------
// Results of the x pass in shared memory. Values of a pixel are packed into
// vectors, which takes fewer load instructions in the y pass. (One float4 for
// four of the statistics is not faster, and makes some GPUs run out of registers.)
// ----------------------------------------------------------------------------

struct XBlurredStats {
    float2 stats01[PADDED_H][TILE_W];
    float2 stats23[PADDED_H][TILE_W];
    float  stat4[PADDED_H][TILE_W];

    __device__ __forceinline__ void write(int row, int col, const float (&v)[NUM_STATS]) {
        stats01[row][col] = make_float2(v[0], v[1]);
        stats23[row][col] = make_float2(v[2], v[3]);
        stat4[row][col] = v[4];
    }
    __device__ __forceinline__ void read(int row, int col, float (&v)[NUM_STATS]) const {
        const float2 a = stats01[row][col];
        const float2 b = stats23[row][col];
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
        v[4] = stat4[row][col];
    }
};

struct XBlurredDerivs {
    float2 derivs01[PADDED_H][TILE_W];
    float  deriv2[PADDED_H][TILE_W];

    __device__ __forceinline__ void write(int row, int col, const float (&v)[NUM_DERIVS]) {
        derivs01[row][col] = make_float2(v[0], v[1]);
        deriv2[row][col] = v[2];
    }
    __device__ __forceinline__ void read(int row, int col, float (&v)[NUM_DERIVS]) const {
        const float2 a = derivs01[row][col];
        v[0] = a.x; v[1] = a.y;
        v[2] = deriv2[row][col];
    }
};

// y pass at tile pixel (row, col): gaussian_filter() for all N values at once,
// so that each packed vector is loaded only once. Adds to `sum`.
template <class XBlurred, int N>
__device__ __forceinline__ void blur_along_y(const XBlurred& x_blurred, int row, int col, float (&sum)[N]) {
    const int center = row + HALO;
#pragma unroll
    for (int d = 1; d <= HALO; ++d) {
        float above[N], below[N];
        x_blurred.read(center - d, col, above);
        x_blurred.read(center + d, col, below);
#pragma unroll
        for (int i = 0; i < N; ++i) sum[i] += (above[i] + below[i]) * gauss_weight(HALO - d);
    }
    float middle[N];
    x_blurred.read(center, col, middle);
#pragma unroll
    for (int i = 0; i < N; ++i) sum[i] += middle[i] * gauss_weight(HALO);
}

// ----------------------------------------------------------------------------
// Asynchronous copy from global to shared memory, without going through
// registers. Available from sm_80 on.
// ----------------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define FUSED_SSIM_ASYNC_COPY 1
#else
#define FUSED_SSIM_ASYNC_COPY 0
#endif

#if FUSED_SSIM_ASYNC_COPY
// Starts copying one float; writes 0 instead if !valid.
__device__ __forceinline__ void start_async_copy(float* shared, const float* global, bool valid) {
    const unsigned shared_address = (unsigned)__cvta_generic_to_shared(shared);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(shared_address), "l"(global), "r"(valid ? 4 : 0));
}

__device__ __forceinline__ void wait_for_async_copies() {
    asm volatile("cp.async.wait_all;\n" ::: "memory");
}
#endif

// ----------------------------------------------------------------------------
// Forward kernel
//
// The second argument of __launch_bounds__ asks for 2 resident blocks per SM,
// which limits the kernel to 128 registers. Without it the compiler uses ~150
// and only half as many blocks fit. The same holds for the backward kernel.
// ----------------------------------------------------------------------------
template <bool STORE_DERIVS>
__global__ void __launch_bounds__(TILE_THREADS, 2)
fusedssim3d_fwd_kernel(
    VolumeShape shape, DepthChunks chunks,
    float C1, float C2,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    float* __restrict__ ssim_map,
    float* __restrict__ dm_dmu1,
    float* __restrict__ dm_dsigma1_sq,
    float* __restrict__ dm_dsigma12)
{
    __shared__ float2 input[2][PADDED_H][PADDED_W];    // (img1, img2)
    __shared__ XBlurredStats x_blurred[2];

    const int D = shape.D, H = shape.H, W = shape.W;
    const int col = threadIdx.x, row = threadIdx.y;
    const int thread = row * TILE_W + col;
    const int tile_x = blockIdx.x * TILE_W;
    const int tile_y = blockIdx.y * TILE_H;
    const int x = tile_x + col, y = tile_y + row;
    const bool inside = x < W && y < H;
    const int64_t slice_size = (int64_t)H * W;

    for (int item = blockIdx.z; item < chunks.num_items; item += gridDim.z) {
        const SliceWalk walk(item, chunks, D);
        const int64_t channel_offset = walk.channel_index * (slice_size * D);

        // Calls visit(pixel, offset, valid) for each pixel of the padded tile that
        // this thread loads. `offset` is its position in the images.
        auto for_each_input_pixel = [&](int step, auto visit) {
            float2* tile = &input[buffer_of(step)][0][0];
            for (int i = thread; i < PADDED_PIXELS; i += TILE_THREADS) {
                const int in_y = tile_y + i / PADDED_W - HALO;
                const int in_x = tile_x + i % PADDED_W - HALO;
                const bool valid = in_y >= 0 && in_y < H && in_x >= 0 && in_x < W;
                const int64_t offset = channel_offset + walk.z(step) * slice_size + (int64_t)in_y * W + in_x;
                visit(tile + i, offset, valid);
            }
        };

        // Loading has two halves. With asynchronous copies, the first starts the
        // copy and the second waits for it; otherwise the second does everything.
        auto start_load = [&](int step) {
#if FUSED_SSIM_ASYNC_COPY
            for_each_input_pixel(step, [&](float2* pixel, int64_t offset, bool valid) {
                if (!valid) offset = 0;    // keep the address legal
                start_async_copy(&pixel->x, img1 + offset, valid);
                start_async_copy(&pixel->y, img2 + offset, valid);
            });
#endif
        };
        auto finish_load = [&](int step) {
#if FUSED_SSIM_ASYNC_COPY
            wait_for_async_copies();
#else
            for_each_input_pixel(step, [&](float2* pixel, int64_t offset, bool valid) {
                *pixel = valid ? make_float2(__ldg(img1 + offset), __ldg(img2 + offset))
                               : make_float2(0.f, 0.f);
            });
#endif
        };

        auto blur_along_x = [&](int step) {
            for (int r = row; r < PADDED_H; r += TILE_H) {
                float stats[NUM_STATS];
                filter_stats_row(input[buffer_of(step)][r] + col, stats);
                x_blurred[buffer_of(step)].write(r, col, stats);
            }
        };

        // Bring the first two slices to the state that the main loop expects
        const int first = walk.first_active;
        const bool has_second = first + 1 < walk.end_active;
        start_load(first);
        if (has_second) start_load(first + 1);
        finish_load(first);
        if (has_second) finish_load(first + 1);
        __syncthreads();
        blur_along_x(first);
        __syncthreads();

        SlidingWindow<NUM_STATS> window;
        window.clear();

        for (int first_step = 0; first_step < walk.num_steps; first_step += WINDOW) {
#pragma unroll
            for (int k = 0; k < WINDOW; ++k) {
                const int step = first_step + k;
                if (step >= walk.num_steps) break;
                const bool active = walk.active(step);
                const bool load_ahead = active && step + 2 < walk.end_active;

                if (load_ahead) start_load(step + 2);

                window.clear_slot(k);    // slot k == step % WINDOW is the newest
                if (active) {
                    if (step + 1 < walk.end_active) blur_along_x(step + 1);
                    blur_along_y(x_blurred[buffer_of(step)], row, col, window.slots[k]);
                }

                if (step >= 2 * HALO) {    // window is full
                    float stats[NUM_STATS];
                    window.filter_in_order(k, stats);
                    if (inside) {
                        const SsimPixel pixel = compute_ssim<false>(stats, C1, C2);
                        const int z = walk.z(step) - HALO;
                        const int64_t offset = channel_offset + z * slice_size + (int64_t)y * W + x;
                        ssim_map[offset] = pixel.ssim;
                        if (STORE_DERIVS) {
                            dm_dmu1[offset]       = pixel.derivs[DM_DMU1];
                            dm_dsigma1_sq[offset] = pixel.derivs[DM_DSIGMA1_SQ];
                            dm_dsigma12[offset]   = pixel.derivs[DM_DSIGMA12];
                        }
                    }
                }

                if (load_ahead) finish_load(step + 2);
                if (active) __syncthreads();
            }
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Backward kernel
// ----------------------------------------------------------------------------

// dL/dmap, read through its strides so that a broadcast gradient (e.g. from
// mean()) does not have to be expanded in memory.
struct StridedVolume {
    const float* data;
    int64_t stride_b, stride_c, stride_z, stride_y, stride_x;

    __device__ __forceinline__ StridedVolume channel(int channel_index, int channels) const {
        StridedVolume out = *this;
        out.data += (int64_t)(channel_index / channels) * stride_b
                  + (int64_t)(channel_index % channels) * stride_c;
        return out;
    }

    __device__ __forceinline__ float read(int z, int y, int x) const {
        return __ldg(data + z * stride_z + y * stride_y + x * stride_x);
    }
};

__global__ void __launch_bounds__(TILE_THREADS, 2)
fusedssim3d_bwd_kernel(
    VolumeShape shape, DepthChunks chunks,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    StridedVolume dL_dmap,
    float* __restrict__ dL_dimg1,
    const float* __restrict__ dm_dmu1,
    const float* __restrict__ dm_dsigma1_sq,
    const float* __restrict__ dm_dsigma12)
{
    __shared__ float input[2][NUM_DERIVS][PADDED_H][PADDED_W];    // derivative map * dL/dmap
    __shared__ XBlurredDerivs x_blurred[2];

    const int D = shape.D, H = shape.H, W = shape.W;
    const int col = threadIdx.x, row = threadIdx.y;
    const int thread = row * TILE_W + col;
    const int tile_x = blockIdx.x * TILE_W;
    const int tile_y = blockIdx.y * TILE_H;
    const int x = tile_x + col, y = tile_y + row;
    const bool inside = x < W && y < H;
    const int64_t slice_size = (int64_t)H * W;

    // Values loaded from global memory for one input pixel. They wait in
    // registers and are multiplied only when stored to shared memory, because
    // multiplying right away would stall until the loads complete.
    struct LoadedPixel {
        float derivs[NUM_DERIVS];
        float upstream;    // dL/dmap
    };
    constexpr int PIXELS_PER_THREAD = (PADDED_PIXELS + TILE_THREADS - 1) / TILE_THREADS;

    for (int item = blockIdx.z; item < chunks.num_items; item += gridDim.z) {
        const SliceWalk walk(item, chunks, D);
        const int64_t channel_offset = walk.channel_index * (slice_size * D);
        const int64_t column_offset = channel_offset + (int64_t)y * W + x;
        const StridedVolume upstream_channel = dL_dmap.channel(walk.channel_index, shape.channels);

        auto start_load = [&](int step, LoadedPixel (&loaded)[PIXELS_PER_THREAD]) {
            const int z = walk.z(step);
#pragma unroll
            for (int j = 0; j < PIXELS_PER_THREAD; ++j) {
                const int i = thread + j * TILE_THREADS;
                if (i >= PADDED_PIXELS) continue;
                const int in_y = tile_y + i / PADDED_W - HALO;
                const int in_x = tile_x + i % PADDED_W - HALO;
                if (in_y >= 0 && in_y < H && in_x >= 0 && in_x < W) {
                    const int64_t offset = channel_offset + z * slice_size + (int64_t)in_y * W + in_x;
                    loaded[j].upstream              = upstream_channel.read(z, in_y, in_x);
                    loaded[j].derivs[DM_DMU1]       = __ldg(dm_dmu1 + offset);
                    loaded[j].derivs[DM_DSIGMA1_SQ] = __ldg(dm_dsigma1_sq + offset);
                    loaded[j].derivs[DM_DSIGMA12]   = __ldg(dm_dsigma12 + offset);
                } else {
                    loaded[j] = LoadedPixel{};
                }
            }
        };
        auto finish_load = [&](int step, const LoadedPixel (&loaded)[PIXELS_PER_THREAD]) {
#pragma unroll
            for (int j = 0; j < PIXELS_PER_THREAD; ++j) {
                const int i = thread + j * TILE_THREADS;
                if (i >= PADDED_PIXELS) continue;
#pragma unroll
                for (int d = 0; d < NUM_DERIVS; ++d)
                    (&input[buffer_of(step)][d][0][0])[i] = loaded[j].derivs[d] * loaded[j].upstream;
            }
        };

        auto blur_along_x = [&](int step) {
            for (int r = row; r < PADDED_H; r += TILE_H) {
                float blurred[NUM_DERIVS];
#pragma unroll
                for (int d = 0; d < NUM_DERIVS; ++d) {
                    const float* taps = input[buffer_of(step)][d][r] + col;
                    blurred[d] = gaussian_filter([&](int k) { return taps[k]; });
                }
                x_blurred[buffer_of(step)].write(r, col, blurred);
            }
        };

        // Bring the first two slices to the state that the main loop expects
        for (int step = walk.first_active; step < min(walk.first_active + 2, walk.end_active); ++step) {
            LoadedPixel loaded[PIXELS_PER_THREAD];
            start_load(step, loaded);
            finish_load(step, loaded);
        }
        __syncthreads();
        blur_along_x(walk.first_active);
        __syncthreads();

        SlidingWindow<NUM_DERIVS> window;
        window.clear();

        for (int first_step = 0; first_step < walk.num_steps; first_step += WINDOW) {
#pragma unroll
            for (int k = 0; k < WINDOW; ++k) {
                const int step = first_step + k;
                if (step >= walk.num_steps) break;
                const bool active = walk.active(step);
                const bool load_ahead = active && step + 2 < walk.end_active;
                const bool has_output = step >= 2 * HALO && inside;    // window is full

                LoadedPixel loaded[PIXELS_PER_THREAD];
                if (load_ahead) start_load(step + 2, loaded);

                // Also load the pixel for the chain rule early
                const int64_t out_offset = column_offset + (walk.z(step) - HALO) * slice_size;
                float pixel1 = 0.f, pixel2 = 0.f;
                if (has_output) {
                    pixel1 = __ldg(img1 + out_offset);
                    pixel2 = __ldg(img2 + out_offset);
                }

                window.clear_slot(k);    // slot k == step % WINDOW is the newest
                if (active) {
                    if (step + 1 < walk.end_active) blur_along_x(step + 1);
                    blur_along_y(x_blurred[buffer_of(step)], row, col, window.slots[k]);
                }

                if (has_output) {
                    float blurred[NUM_DERIVS];
                    window.filter_in_order(k, blurred);
                    dL_dimg1[out_offset] = chain_rule(blurred, pixel1, pixel2);
                }

                if (load_ahead) finish_load(step + 2, loaded);
                if (active) __syncthreads();
            }
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Launch configuration
// ----------------------------------------------------------------------------

struct Launch3D {
    dim3 grid;    // tiles across x tiles down x work items
    DepthChunks chunks;
};

// Splits the depth into chunks if there are otherwise too few blocks to fill the
// GPU. Every chunk also blurs 10 halo slices, so chunks are not made too thin.
Launch3D plan_launch(int batch, const VolumeShape& shape) {
    constexpr int TARGET_BLOCKS_PER_SM = 8;
    constexpr int MIN_CHUNK_DEPTH = 16;

    const int tiles_across = (shape.W + TILE_W - 1) / TILE_W;
    const int tiles_down = (shape.H + TILE_H - 1) / TILE_H;
    const int num_volumes = batch * shape.channels;
    const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;

    const int64_t blocks_wanted = (int64_t)TARGET_BLOCKS_PER_SM * num_sms;
    const int64_t blocks_unsplit = (int64_t)tiles_across * tiles_down * num_volumes;
    const int64_t chunks_wanted = (blocks_wanted + blocks_unsplit - 1) / blocks_unsplit;    // >= 1
    const int max_chunks = std::max(1, shape.D / MIN_CHUNK_DEPTH);
    const int num_chunks = (int)std::min<int64_t>(chunks_wanted, max_chunks);

    DepthChunks chunks;
    chunks.chunk_depth = (shape.D + num_chunks - 1) / num_chunks;
    chunks.chunks_per_channel = (shape.D + chunks.chunk_depth - 1) / chunks.chunk_depth;
    chunks.num_items = num_volumes * chunks.chunks_per_channel;
    return {dim3(tiles_across, tiles_down, std::min(chunks.num_items, MAX_GRID_Z)), chunks};
}

VolumeShape shape_of(const torch::Tensor& img) {
    VolumeShape shape;
    shape.channels = img.size(1);
    shape.D = img.size(2);
    shape.H = img.size(3);
    shape.W = img.size(4);
    return shape;
}

} // namespace

// ------------------------------------------
// PyTorch Interface (Forward)
//   Returns (ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12).
//   If train=false, the derivative maps are empty.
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
    TORCH_CHECK(img1.dim() == 5 && img1.sizes() == img2.sizes(),
                "fused_ssim3d: expected two (B, C, D, H, W) tensors of equal shape");
    TORCH_CHECK(img1.scalar_type() == torch::kFloat && img2.scalar_type() == torch::kFloat,
                "fused_ssim3d: expected float32 tensors");

    auto x = img1.contiguous();
    auto y = img2.contiguous();
    auto ssim_map = torch::empty_like(x);
    auto empty = torch::empty({0}, x.options());
    auto dm_dmu1       = train ? torch::empty_like(x) : empty;
    auto dm_dsigma1_sq = train ? torch::empty_like(x) : empty;
    auto dm_dsigma12   = train ? torch::empty_like(x) : empty;
    if (x.numel() == 0) return std::make_tuple(ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12);

    const VolumeShape shape = shape_of(x);
    const Launch3D launch = plan_launch(x.size(0), shape);
    const dim3 block(TILE_W, TILE_H);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (train) {
        fusedssim3d_fwd_kernel<true><<<launch.grid, block, 0, stream>>>(
            shape, launch.chunks, C1, C2,
            x.data_ptr<float>(), y.data_ptr<float>(), ssim_map.data_ptr<float>(),
            dm_dmu1.data_ptr<float>(), dm_dsigma1_sq.data_ptr<float>(), dm_dsigma12.data_ptr<float>());
    } else {
        fusedssim3d_fwd_kernel<false><<<launch.grid, block, 0, stream>>>(
            shape, launch.chunks, C1, C2,
            x.data_ptr<float>(), y.data_ptr<float>(), ssim_map.data_ptr<float>(),
            nullptr, nullptr, nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12);
}

// ------------------------------------------
// PyTorch Interface (Backward)
//   Takes the gradient wrt the SSIM map and the derivative maps from forward;
//   returns dL/d(img1).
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
    auto x = img1.contiguous();
    auto y = img2.contiguous();
    auto dL_dimg1 = torch::empty_like(x);
    if (x.numel() == 0) return dL_dimg1;

    auto dmu1       = dm_dmu1.contiguous();
    auto dsigma1_sq = dm_dsigma1_sq.contiguous();
    auto dsigma12   = dm_dsigma12.contiguous();
    auto upstream = dL_dmap.expand_as(x).to(torch::kFloat);    // stays broadcast
    const StridedVolume upstream_view = {
        upstream.data_ptr<float>(), upstream.stride(0), upstream.stride(1),
        upstream.stride(2), upstream.stride(3), upstream.stride(4)};

    const VolumeShape shape = shape_of(x);
    const Launch3D launch = plan_launch(x.size(0), shape);
    fusedssim3d_bwd_kernel<<<launch.grid, dim3(TILE_W, TILE_H), 0, at::cuda::getCurrentCUDAStream()>>>(
        shape, launch.chunks, x.data_ptr<float>(), y.data_ptr<float>(), upstream_view,
        dL_dimg1.data_ptr<float>(),
        dmu1.data_ptr<float>(), dsigma1_sq.data_ptr<float>(), dsigma12.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dL_dimg1;
}
