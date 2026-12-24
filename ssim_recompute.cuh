#pragma once
// 2D backward kernel that recomputes the SSIM derivative maps on the fly
// instead of reading maps stored by the forward pass, plus the rules for when
// to use it and how to size its launch. Used by ssim.cu.
//
// The same kernel can also return mean(SSIM), which gives the loss and its
// gradient in one pass.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

#include "ssim_common.cuh"

namespace fssim {

// ----------------------------------------------------------------------------
// Views of the 2D inputs. A "plane" is one H x W channel of one image in the
// batch: plane = batch * channels + channel.
// ----------------------------------------------------------------------------

struct ImageShape {
    int channels, H, W;
    int planes;    // batch * channels
};

struct ImagePair {
    const float* img1;
    const float* img2;
    int H, W;

    __device__ __forceinline__ ImagePair plane(int p) const {
        const int64_t offset = p * ((int64_t)H * W);
        return {img1 + offset, img2 + offset, H, W};
    }

    // (img1, img2) at a pixel, zero outside the image.
    __device__ __forceinline__ float2 read_padded(int y, int x) const {
        if (y < 0 || y >= H || x < 0 || x >= W) return make_float2(0.f, 0.f);
        const int64_t offset = (int64_t)y * W + x;
        return make_float2(__ldg(img1 + offset), __ldg(img2 + offset));
    }
};

// dL/dmap, read through its strides so that a broadcast gradient (e.g. from
// mean()) does not have to be expanded in memory.
struct StridedMap {
    const float* data;
    int64_t stride_b, stride_c, stride_y, stride_x;

    __device__ __forceinline__ StridedMap plane(int p, int channels) const {
        StridedMap out = *this;
        out.data += (int64_t)(p / channels) * stride_b + (int64_t)(p % channels) * stride_c;
        return out;
    }

    __device__ __forceinline__ float read(int y, int x) const {
        return __ldg(data + y * stride_y + x * stride_x);
    }
};

// ----------------------------------------------------------------------------
// The recompute kernel
//
// Each block computes a strip of the output, STRIP_W columns wide and
// `strip_rows` rows high, walking down it one row per step. Half of its threads
// compute SSIM derivatives, the other half turn them into the gradient:
//
//   global memory
//     -> gradient threads     load input rows (they have less arithmetic to do)
//     -> shared.input_rows    the 13 newest rows
//     -> derivative threads
//     -> shared.deriv_rows    the 2 newest rows
//     -> gradient threads
//     -> dL/dimg1
//
//   derivative threads: blur a row horizontally, push it into a register window
//                       of 11 rows, blur vertically, evaluate the derivatives
//                       and multiply them by dL/dmap.
//   gradient threads:   do the same two blurs on the derivative rows, then apply
//                       the chain rule.
//
// All threads meet at one barrier per step. Data written in step t is read from
// step t + 1 on, so in step t (rows counted from the top of what is read):
//
//   gradient threads    publish input row t, start loading input row t + 1
//   derivative threads  consume input row t - 1, produce derivative row t - 11
//   gradient threads    consume derivative row t - 12, produce output row t - 22
//
// Each blur needs 5 more rows and columns on every side than it produces:
//   input rows/columns  = output + 2 * 10
//   derivative rows/... = output + 2 * 5
// ----------------------------------------------------------------------------

constexpr int THREADS_PER_ROLE = 128;                         // 4 warps
constexpr int STREAM_THREADS = 2 * THREADS_PER_ROLE;
constexpr int DERIV_W = THREADS_PER_ROLE;                     // one column per thread
constexpr int STRIP_W = DERIV_W - 2 * HALO;                   // output columns
constexpr int INPUT_W = DERIV_W + 2 * HALO;                   // input columns

// Steps between publishing an input row and consuming it / consuming the
// derivative row computed from it.
constexpr int DERIV_LAG = 1;
constexpr int GRAD_LAG = DERIV_LAG + 2 * HALO + 1;            // 12

// The chain rule needs the pixels of input row t - GRAD_LAG, so keep the input
// rows until then.
constexpr int INPUT_ROWS_KEPT = GRAD_LAG + 1;                 // 13

struct StreamBuffers {
    float2 input_rows[INPUT_ROWS_KEPT][INPUT_W];    // (img1, img2); row r is in slot r % 13
    float4 deriv_rows[2][DERIV_W];                  // (derivs * dL/dmap, unused); written in
                                                    // step t to slot t & 1
};

// The part of one image plane that a block works on.
struct Strip {
    int x0;            // first output column
    int y0, y1;        // output rows [y0, y1)

    __device__ __forceinline__ int input_rows() const { return (y1 - y0) + 4 * HALO; }
    __device__ __forceinline__ int deriv_rows() const { return (y1 - y0) + 2 * HALO; }
    __device__ __forceinline__ int steps() const { return input_rows() + DERIV_LAG + 1; }
};

// Description of loss = mean(SSIM map), for which dL/dmap is a constant.
struct MeanLoss {
    float scale;           // dL/dmap = 1 / number of averaged pixels
    bool valid;            // average only the interior ("valid" padding)
    double* block_sums;    // output: sum of the SSIM values, per block

    __device__ __forceinline__ bool averages(int y, int x, int H, int W) const {
        return !valid || (y >= HALO && y < H - HALO && x >= HALO && x < W - HALO);
    }
};

// Barrier for the whole block. The two roles wait at different places in the
// code, so this uses an explicit named barrier (id 1) instead of __syncthreads().
__device__ __forceinline__ void stream_barrier() {
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
    __syncthreads();
#else
    asm volatile("bar.sync 1, %0;" :: "r"(STREAM_THREADS) : "memory");
#endif
}

// Derivative threads: input rows -> derivative rows, for derivative column
// `col`. Returns the sum of the SSIM values this thread adds to the mean loss.
template <bool MEAN_LOSS>
__device__ __forceinline__ float run_derivative_thread(
    StreamBuffers& shared, const Strip& strip, int col, int H, int W, float C1, float C2,
    const StridedMap& dL_dmap, const MeanLoss& mean_loss)
{
    const int x = strip.x0 - HALO + col;
    const bool column_in_image = x >= 0 && x < W;
    // Halo columns are also computed by the neighbouring strips: count them once.
    const bool column_in_strip = col >= HALO && col < HALO + STRIP_W && x < W;

    float ssim_sum = 0.f;
    SlidingWindow<NUM_STATS> window;
    window.clear();

    const int steps = strip.steps();
    for (int first_step = 0; first_step < steps; first_step += WINDOW) {
#pragma unroll
        for (int k = 0; k < WINDOW; ++k) {
            const int step = first_step + k;
            if (step >= steps) break;

            const int input_row = step - DERIV_LAG;
            if (input_row >= 0 && input_row < strip.input_rows()) {
                constexpr int SHIFT = WINDOW - DERIV_LAG;
                const int newest = (k + SHIFT) % WINDOW;    // == input_row % WINDOW
                filter_stats_row(shared.input_rows[input_row % INPUT_ROWS_KEPT] + col, window.slots[newest]);

                if (input_row >= 2 * HALO) {                // window is full
                    float stats[NUM_STATS];
                    window.filter(newest, stats);

                    const int y = strip.y0 - HALO + (input_row - 2 * HALO);
                    float4 result = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (column_in_image && y >= 0 && y < H) {
                        const SsimPixel pixel = compute_ssim<true>(stats, C1, C2);
                        float upstream;                     // dL/dmap at this pixel
                        if (MEAN_LOSS) {
                            const bool averaged = mean_loss.averages(y, x, H, W);
                            upstream = averaged ? mean_loss.scale : 0.f;
                            if (averaged && column_in_strip && y >= strip.y0 && y < strip.y1)
                                ssim_sum += pixel.ssim;
                        } else {
                            upstream = dL_dmap.read(y, x);
                        }
                        result = make_float4(pixel.derivs[DM_DMU1] * upstream,
                                             pixel.derivs[DM_DSIGMA1_SQ] * upstream,
                                             pixel.derivs[DM_DSIGMA12] * upstream, 0.f);
                    }
                    shared.deriv_rows[step & 1][col] = result;
                }
            }
            stream_barrier();
        }
    }
    return ssim_sum;
}

// Gradient threads: load the input rows, and turn derivative rows into
// dL/dimg1 for output column `col`.
__device__ __forceinline__ void run_gradient_thread(
    StreamBuffers& shared, const Strip& strip, int col,
    const ImagePair& images, float* __restrict__ dL_dimg1)
{
    const int W = images.W;
    const int x = strip.x0 + col;
    // There are 2 * HALO more threads than output columns; the extra ones only load.
    const bool has_output = col < STRIP_W && x < W;

    // An input row is loaded into registers one step before it is published, so
    // that the memory latency overlaps with the computation of that step.
    constexpr int PIXELS_PER_THREAD = (INPUT_W + THREADS_PER_ROLE - 1) / THREADS_PER_ROLE;
    float2 next_row[PIXELS_PER_THREAD];
    auto load_row = [&](int input_row) {
        const int y = strip.y0 - 2 * HALO + input_row;
        // Not read_padded(): testing y once per row makes the kernel up to 15% faster.
        const bool row_in_image = y >= 0 && y < images.H;
#pragma unroll
        for (int i = 0; i < PIXELS_PER_THREAD; ++i) {
            const int input_col = col + i * THREADS_PER_ROLE;
            const int in_x = strip.x0 - 2 * HALO + input_col;
            next_row[i] = make_float2(0.f, 0.f);
            if (input_col < INPUT_W && row_in_image && in_x >= 0 && in_x < W) {
                const int64_t offset = (int64_t)y * W + in_x;
                next_row[i].x = __ldg(images.img1 + offset);
                next_row[i].y = __ldg(images.img2 + offset);
            }
        }
    };
    auto publish_row = [&](int input_row) {
#pragma unroll
        for (int i = 0; i < PIXELS_PER_THREAD; ++i) {
            const int input_col = col + i * THREADS_PER_ROLE;
            if (input_col < INPUT_W)
                shared.input_rows[input_row % INPUT_ROWS_KEPT][input_col] = next_row[i];
        }
    };

    SlidingWindow<NUM_DERIVS> window;
    window.clear();
    load_row(0);

    const int steps = strip.steps();
    for (int first_step = 0; first_step < steps; first_step += WINDOW) {
#pragma unroll
        for (int k = 0; k < WINDOW; ++k) {
            const int step = first_step + k;
            if (step >= steps) break;

            if (step < strip.input_rows()) publish_row(step);
            if (step + 1 < strip.input_rows()) load_row(step + 1);

            const int deriv_row = step - GRAD_LAG;
            if (deriv_row >= 0 && deriv_row < strip.deriv_rows() && col < STRIP_W) {
                constexpr int SHIFT = 2 * WINDOW - GRAD_LAG;
                const int newest = (k + SHIFT) % WINDOW;    // == deriv_row % WINDOW
                const float4* row = shared.deriv_rows[(step - 1) & 1] + col;
                window.slots[newest][DM_DMU1]       = gaussian_filter([&](int n) { return row[n].x; });
                window.slots[newest][DM_DSIGMA1_SQ] = gaussian_filter([&](int n) { return row[n].y; });
                window.slots[newest][DM_DSIGMA12]   = gaussian_filter([&](int n) { return row[n].z; });

                if (deriv_row >= 2 * HALO && has_output) {  // window is full
                    float blurred[NUM_DERIVS];
                    window.filter(newest, blurred);

                    // Output row deriv_row - 10 is input row deriv_row.
                    const int y = strip.y0 + (deriv_row - 2 * HALO);
                    const float2 pixel = shared.input_rows[deriv_row % INPUT_ROWS_KEPT][col + 2 * HALO];
                    dL_dimg1[(int64_t)y * W + x] = chain_rule(blurred, pixel.x, pixel.y);
                }
            }
            stream_barrier();
        }
    }
}

// Sums `value` over the threads of the block; the result is valid in thread 0.
__device__ __forceinline__ double sum_over_block(double (&scratch)[STREAM_THREADS], double value) {
    const int tid = threadIdx.x;
    __syncthreads();
    scratch[tid] = value;
    __syncthreads();
#pragma unroll
    for (int half = STREAM_THREADS / 2; half > 0; half /= 2) {
        if (tid < half) scratch[tid] += scratch[tid + half];
        __syncthreads();
    }
    return scratch[0];
}

// MEAN_LOSS = false: gradient for the given dL_dmap; mean_loss is unused.
// MEAN_LOSS = true:  loss sums and gradient for mean(SSIM); dL_dmap is unused.
template <bool MEAN_LOSS>
__global__ void __launch_bounds__(STREAM_THREADS)
fusedssim_bwd_stream_kernel(
    ImageShape shape, int strip_rows,
    float C1, float C2,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    StridedMap dL_dmap,
    MeanLoss mean_loss,
    float* __restrict__ dL_dimg1)
{
    __shared__ StreamBuffers shared;
    __shared__ double sum_scratch[STREAM_THREADS];

    const int tid = threadIdx.x;
    const int H = shape.H, W = shape.W;
    const ImagePair images = {img1, img2, H, W};

    Strip strip;
    strip.x0 = blockIdx.x * STRIP_W;
    strip.y0 = blockIdx.y * strip_rows;
    strip.y1 = min(strip.y0 + strip_rows, H);

    float ssim_sum = 0.f;
    for (int p = blockIdx.z; p < shape.planes; p += gridDim.z) {
        if (tid < THREADS_PER_ROLE) {
            ssim_sum += run_derivative_thread<MEAN_LOSS>(
                shared, strip, tid, H, W, C1, C2,
                MEAN_LOSS ? dL_dmap : dL_dmap.plane(p, shape.channels), mean_loss);
        } else {
            run_gradient_thread(shared, strip, tid - THREADS_PER_ROLE,
                                images.plane(p), dL_dimg1 + p * ((int64_t)H * W));
        }
    }

    if (MEAN_LOSS) {
        const double block_sum = sum_over_block(sum_scratch, (double)ssim_sum);
        const int64_t block = ((int64_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
        if (tid == 0) mean_loss.block_sums[block] = block_sum;
    }
}

// ----------------------------------------------------------------------------
// Launch configuration
// ----------------------------------------------------------------------------

// Remembers one positive number per GPU, computed on first use.
class PerDeviceCache {
public:
    template <class Compute>
    double get(Compute compute) {
        int device = 0;
        C10_CUDA_CHECK(cudaGetDevice(&device));
        if (device >= MAX_DEVICES) return compute(device);
        double value = values_[device].load(std::memory_order_relaxed);
        if (value == 0.0) {
            value = compute(device);
            values_[device].store(value, std::memory_order_relaxed);
        }
        return value;
    }

private:
    static constexpr int MAX_DEVICES = 64;
    std::atomic<double> values_[MAX_DEVICES] = {};    // 0 = not computed yet
};

// How many blocks of the recompute kernel one SM can run at the same time.
template <bool MEAN_LOSS>
inline double stream_blocks_per_sm() {
    static PerDeviceCache cache;
    return cache.get([](int) {
        int blocks = 0;
        const cudaError_t status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, fusedssim_bwd_stream_kernel<MEAN_LOSS>, STREAM_THREADS, 0);
        if (status != cudaSuccess) (void)cudaGetLastError();    // clear the error
        return status == cudaSuccess && blocks > 0 ? (double)blocks : 1.0;
    });
}

struct StreamLaunch {
    dim3 grid;         // strips across x strips down x planes
    int strip_rows;    // output rows per strip
};

// Chooses the strip height. Short strips give more blocks to fill the GPU, but
// every strip also walks OVERHEAD_ROWS rows that produce no output. The GPU runs
// blocks in waves, and a partly filled last wave takes as long as a full one, so
//     time ~ number of waves * rows walked per block.
// Tries every number of strips and keeps the cheapest.
template <bool MEAN_LOSS>
inline StreamLaunch plan_stream_launch(const ImageShape& shape) {
    constexpr int MIN_STRIP_ROWS = 8;
    constexpr int OVERHEAD_ROWS = 4 * HALO + 2;    // halo rows + pipeline start-up

    const int H = shape.H;
    const int strips_across = (shape.W + STRIP_W - 1) / STRIP_W;
    const int grid_z = std::min(shape.planes, MAX_GRID_Z);
    const double blocks_per_wave = at::cuda::getCurrentDeviceProperties()->multiProcessorCount
                                 * stream_blocks_per_sm<MEAN_LOSS>();
    const double blocks_per_strip_down = (double)strips_across * grid_z;

    int best_rows = H;
    double best_cost = 1e300;
    for (int n = 1; n <= std::max(1, H / MIN_STRIP_ROWS); ++n) {
        // The cost ignoring rounding only grows with n: stop once it is too high.
        const double lower_bound = blocks_per_strip_down * ((double)H + (double)OVERHEAD_ROWS * n) / blocks_per_wave;
        if (lower_bound >= best_cost) break;

        const int rows = (H + n - 1) / n;
        const int strips_down = (H + rows - 1) / rows;
        const double waves = std::ceil(blocks_per_strip_down * strips_down / blocks_per_wave);
        const double cost = waves * (double)(rows + OVERHEAD_ROWS);
        if (cost < best_cost) {
            best_cost = cost;
            best_rows = rows;
        }
    }
    return {dim3(strips_across, (H + best_rows - 1) / best_rows, grid_z), best_rows};
}

// ----------------------------------------------------------------------------
// Store the derivative maps in the forward pass, or recompute them in backward?
//
// Recomputing saves 24 bytes of memory traffic per pixel but costs about twice
// the arithmetic of the forward pass. It pays off on GPUs whose memory is slow
// relative to their compute, measured in bytes per SM per clock cycle:
//   GDDR memory: L40S ~2.4, RTX 4090 ~3               -> recompute (~1.7x faster)
//   HBM memory:  A100 ~13, H100/H200 ~18-25, B200 ~27 -> store
// If everything a training step touches fits in the L2 cache, storing is always
// better, because the maps never reach memory.
// ----------------------------------------------------------------------------

// Setting of a 0/1 environment variable.
enum class EnvFlag { UNSET, OFF, ON };
inline EnvFlag read_env_flag(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return EnvFlag::UNSET;
    return value[0] == '0' ? EnvFlag::OFF : EnvFlag::ON;
}

inline double memory_bytes_per_sm_cycle() {
    static PerDeviceCache cache;
    return cache.get([](int device) {
        int memory_khz = 0, bus_bits = 0, sm_khz = 0, num_sms = 0;
        cudaDeviceGetAttribute(&memory_khz, cudaDevAttrMemoryClockRate, device);
        cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, device);
        cudaDeviceGetAttribute(&sm_khz, cudaDevAttrClockRate, device);
        cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device);
        (void)cudaGetLastError();    // an attribute may be unsupported
        if (memory_khz <= 0 || bus_bits <= 0 || sm_khz <= 0 || num_sms <= 0)
            return 1.0;              // unknown: assume slow memory
        const double bytes_per_ms = 2.0 * memory_khz * (bus_bits / 8.0);    // 2: double data rate
        return bytes_per_ms / ((double)num_sms * sm_khz);
    });
}

inline bool should_store_derivatives(int64_t num_pixels) {
    constexpr double MIN_BYTES_PER_SM_CYCLE = 8.0;    // measured crossover
    // img1, img2, SSIM map, 3 derivative maps and dL/dimg1, 4 bytes each
    constexpr int64_t BYTES_PER_PIXEL = 7 * 4;

    static const EnvFlag override_flag = read_env_flag("FUSED_SSIM_STORE_INTERMEDIATES");
    if (override_flag != EnvFlag::UNSET) return override_flag == EnvFlag::ON;

    const int64_t l2_bytes = at::cuda::getCurrentDeviceProperties()->l2CacheSize;
    return memory_bytes_per_sm_cycle() > MIN_BYTES_PER_SM_CYCLE
        || BYTES_PER_PIXEL * num_pixels <= l2_bytes;
}

} // namespace fssim
