#include <torch/extension.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>

#include "ssim_common.cuh"

// ============================================================================
// Fused SSIM (2D), 11x11 Gaussian window (sigma = 1.5), zero ("same") padding.
//
// Kernels (all bit-identical to the original fused-ssim kernels):
//  * fusedssim_fwd_kernel        SSIM map (+ derivative maps when storing).
//  * fusedssim_bwd_kernel        backward from stored derivative maps.
//  * fusedssim_bwd_stream_kernel backward that recomputes the derivative maps
//                                on the fly; with FUSED=true it also computes
//                                mean(SSIM) (fused loss + gradient).
//
// Techniques:
//  * Separable filtering with a register sliding window (thread coarsening):
//    each thread walks down a column, filters every input row once
//    horizontally and keeps the last 11 results in registers (fully unrolled,
//    so no local memory), emitting an output as soon as its window is full.
//  * Large tiles (32 x 32) to amortise the 5-pixel halo; one block per
//    (tile, image plane); warp-wide rows => coalesced 128-byte accesses.
//  * Recomputation instead of storage (rematerialisation, as in gradient
//    checkpointing / FlashAttention's backward) on GPUs with little DRAM
//    bandwidth per SM: a training step moves ~28 B/pixel instead of ~52.
//    The recompute kernel streams rows through shared-memory line buffers with
//    warp specialisation (producer/consumer warps), double buffering,
//    software-pipelined loads and named barriers. See store_intermediates()
//    for when it is used.
//  * Fused loss: for loss = mean(map), dL/dmap is a constant, so the gradient
//    is produced in the same pass as the loss (deterministic fp64 block sums).
//  * Gaussian weights are compile-time constants; outputs use empty_like
//    (every element is written); dL/dmap is read through its strides so a
//    broadcast gradient is never materialised; 64-bit offsets; kernels run on
//    the current PyTorch stream.
//  * Plain CUDA with static shared memory < 48 KB: runs on every NVIDIA GPU
//    PyTorch supports (sm_70 .. sm_120 checked).
// ============================================================================

namespace {

using fssim::HALO;
using fssim::WIN;
using fssim::MAX_GRID_Z;
using fssim::gw;
using fssim::sym_filter;

// Tile geometry of the forward / stored-backward kernels.
constexpr int TILE_W = 32;                 // == warp size: one warp per row
constexpr int ROWS   = 8;                  // output rows per thread (coarsening)
constexpr int BDY    = 4;                  // warps per block
constexpr int TILE_H = ROWS * BDY;         // 32
constexpr int SH_W   = TILE_W + 2 * HALO;  // shared tile incl. halo
constexpr int SH_H   = TILE_H + 2 * HALO;
constexpr int NTHREADS = TILE_W * BDY;

// SSIM value and its partial derivatives from the five local statistics.
// Shared by the forward kernel and by the recomputation in the backward
// kernel, so both evaluate exactly the same expressions.
template <bool DERIV>
__device__ __forceinline__ void ssim_from_stats(
    const float s[5], float C1, float C2,
    float& val, float& d_mu1, float& d_s1, float& d_s12)
{
    const float mu1 = s[0];
    const float mu2 = s[2];
    const float mu1_sq = mu1 * mu1;
    const float mu2_sq = mu2 * mu2;

    const float sigma1_sq = fmaxf(0.0f, s[1] - mu1_sq);
    const float sigma2_sq = fmaxf(0.0f, s[3] - mu2_sq);
    const float sigma12   = s[4] - mu1 * mu2;

    const float A  = mu1_sq + mu2_sq + C1;
    const float B  = sigma1_sq + sigma2_sq + C2;
    const float C_ = 2.f * mu1 * mu2 + C1;
    const float D_ = 2.f * sigma12 + C2;

    val = (C_ * D_) / (A * B);
    const bool clamped = (val < -1.0f || val > 1.0f);
    val = fmaxf(-1.0f, fminf(1.0f, val));

    if (DERIV) {
        d_mu1 = clamped ? 0.0f : (
            (mu2 * 2.f * D_) / (A * B)
            - (mu2 * 2.f * C_) / (A * B)
            - (mu1 * 2.f * C_ * D_) / (A * A * B)
            + (mu1 * 2.f * C_ * D_) / (A * B * B));
        d_s1  = clamped ? 0.0f : (-C_ * D_) / (A * B * B);
        d_s12 = clamped ? 0.0f : (2.f * C_) / (A * B);
    }
}

// ----------------------------------------------------------------------------
// Forward kernel. Block = 32 x 4 threads, tile = 32 x 32 outputs; every thread
// produces a column of ROWS outputs from ROWS + 10 horizontally filtered rows.
// ----------------------------------------------------------------------------
template <bool TRAIN>
__global__ void __launch_bounds__(NTHREADS)
fusedssim_fwd_kernel(
    int H, int W, int planes,
    float C1, float C2,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    float* __restrict__ ssim_map,
    float* __restrict__ dm_dmu1,
    float* __restrict__ dm_dsigma1_sq,
    float* __restrict__ dm_dsigma12)
{
    __shared__ float2 sIn[SH_H][SH_W];   // (img1, img2) tile + halo

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;
    const int x0 = blockIdx.x * TILE_W;
    const int y0 = blockIdx.y * TILE_H;
    const int64_t num_pix = (int64_t)H * W;

    for (int p = blockIdx.z; p < planes; p += gridDim.z) {
        const float* __restrict__ X = img1 + p * num_pix;
        const float* __restrict__ Y = img2 + p * num_pix;

        // 1) cooperative tile load with zero padding
        for (int i = tid; i < SH_H * SH_W; i += NTHREADS) {
            const int ly = i / SH_W;
            const int lx = i - ly * SH_W;
            const int gy = y0 + ly - HALO;
            const int gx = x0 + lx - HALO;
            float2 v = make_float2(0.f, 0.f);
            if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
                const int64_t o = (int64_t)gy * W + gx;
                v.x = __ldg(X + o);
                v.y = __ldg(Y + o);
            }
            sIn[ly][lx] = v;
        }
        __syncthreads();

        // 2) horizontal pass per input row, vertical pass as soon as 11 rows
        //    are available (h[] is fully unrolled => registers)
        float h[ROWS + 2 * HALO][5];
        const int r0 = ty * ROWS;
        const int gx = x0 + tx;
#pragma unroll
        for (int i = 0; i < ROWS + 2 * HALO; ++i) {
            fssim::stats5(sIn[r0 + i] + tx, h[i]);
            if (i < 2 * HALO) continue;

            const int j = i - 2 * HALO;          // output row within the column
            float s[5];
#pragma unroll
            for (int q = 0; q < 5; ++q) s[q] = sym_filter([&](int k) { return h[j + k][q]; });

            const int gy = y0 + r0 + j;
            if (gx < W && gy < H) {
                float val, d_mu1, d_s1, d_s12;
                ssim_from_stats<TRAIN>(s, C1, C2, val, d_mu1, d_s1, d_s12);
                const int64_t o = p * num_pix + (int64_t)gy * W + gx;
                ssim_map[o] = val;
                if (TRAIN) {
                    dm_dmu1[o]       = d_mu1;
                    dm_dsigma1_sq[o] = d_s1;
                    dm_dsigma12[o]   = d_s12;
                }
            }
        }
        if (p + gridDim.z < planes) __syncthreads();  // tile reuse
    }
}

// ----------------------------------------------------------------------------
// Backward kernel from stored derivative maps (same tiling as the forward):
//   dL/dimg1 = G*(dm_dmu1*g) + 2*img1 * G*(dm_dsigma1_sq*g) + img2 * G*(dm_dsigma12*g)
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(NTHREADS)
fusedssim_bwd_kernel(
    int H, int W, int CH, int planes,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    const float* __restrict__ dL_dmap,
    int64_t gsb, int64_t gsc, int64_t gsh, int64_t gsw,   // strides of dL_dmap
    float* __restrict__ dL_dimg1,
    const float* __restrict__ dm_dmu1,
    const float* __restrict__ dm_dsigma1_sq,
    const float* __restrict__ dm_dsigma12)
{
    __shared__ float sD[3][SH_H][SH_W];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;
    const int x0 = blockIdx.x * TILE_W;
    const int y0 = blockIdx.y * TILE_H;
    const int64_t num_pix = (int64_t)H * W;

    for (int p = blockIdx.z; p < planes; p += gridDim.z) {
        const int64_t base = p * num_pix;
        const float* __restrict__ G = dL_dmap + (int64_t)(p / CH) * gsb + (int64_t)(p % CH) * gsc;

        // 1) load + fuse multiplication with the upstream gradient
        for (int i = tid; i < SH_H * SH_W; i += NTHREADS) {
            const int ly = i / SH_W;
            const int lx = i - ly * SH_W;
            const int gy = y0 + ly - HALO;
            const int gx = x0 + lx - HALO;
            float v0 = 0.f, v1 = 0.f, v2 = 0.f;
            if (gy >= 0 && gy < H && gx >= 0 && gx < W) {
                const int64_t o = base + (int64_t)gy * W + gx;
                const float chain = __ldg(G + gy * gsh + gx * gsw);
                v0 = __ldg(dm_dmu1 + o)       * chain;
                v1 = __ldg(dm_dsigma1_sq + o) * chain;
                v2 = __ldg(dm_dsigma12 + o)   * chain;
            }
            sD[0][ly][lx] = v0;
            sD[1][ly][lx] = v1;
            sD[2][ly][lx] = v2;
        }
        __syncthreads();

        // 2) separable filter (register sliding window) + chain rule
        float h[ROWS + 2 * HALO][3];
        const int r0 = ty * ROWS;
        const int gx = x0 + tx;
#pragma unroll
        for (int i = 0; i < ROWS + 2 * HALO; ++i) {
#pragma unroll
            for (int q = 0; q < 3; ++q) {
                const float* row = sD[q][r0 + i] + tx;
                h[i][q] = sym_filter([&](int k) { return row[k]; });
            }
            if (i < 2 * HALO) continue;

            const int j = i - 2 * HALO;
            float sum[3];
#pragma unroll
            for (int q = 0; q < 3; ++q) sum[q] = sym_filter([&](int k) { return h[j + k][q]; });

            const int gy = y0 + r0 + j;
            if (gx < W && gy < H) {
                const int64_t o = base + (int64_t)gy * W + gx;
                dL_dimg1[o] = fssim::chain_rule(sum, __ldg(img1 + o), __ldg(img2 + o));
            }
        }
        if (p + gridDim.z < planes) __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Backward with recomputation: row-streaming, warp-specialised kernel.
//
//   A block owns a vertical strip of OW = 32*NW - 10 output columns and a
//   chunk of `rch` output rows, and walks down it one row per step (line
//   buffering / "2.5D blocking"). The block's threads split into two roles:
//
//   * stats warps (RW = 32*NW threads, one per column of the dm region, which
//     is the output strip plus a 5-column halo on each side): horizontal pass
//     of an input row -> 5 statistics -> 11-row register ring -> vertical pass
//     -> ssim_from_stats -> (dm_dmu1, dm_dsigma1_sq, dm_dsigma12) * dL/dmap,
//     written as one float4 per column to the shared row buffer sD.
//   * grad warps (RW threads, one per output column): load input rows into the
//     shared ring sIn (prefetched one step ahead in registers), horizontal pass
//     over the dm row in sD -> 11-row register ring -> vertical pass -> chain
//     rule -> dL/dimg1.
//
//   Timeline, step t (one named barrier per step; rows counted from the top
//   of the chunk's input window, which starts 10 rows above the chunk):
//
//     grad  : publish input row t to sIn[t % NB], prefetch row t + 1
//     stats : input row i = t - 1        -> dm row i - 10   -> sD[t & 1]
//     grad  : dm row m = t - 12 (sD[(t - 1) & 1], written at step t - 1)
//             -> output row m - 10, whose pixel values sit in input row
//                t - 12, i.e. still in the sIn ring (NB = 13 rows: t-12 .. t)
//
//   Every horizontal result is computed once per strip; the only redundancy is
//   the strip's 10-column / 20-row halo. Arithmetic and order are unchanged.
// ----------------------------------------------------------------------------
__device__ __forceinline__ void named_barrier_sync(int nthreads) {
#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
    __syncthreads();
#else
    asm volatile("bar.sync 1, %0;" :: "r"(nthreads) : "memory");
#endif
}

constexpr int ST_NW = 4;                      // warps per role
constexpr int ST_RW = 32 * ST_NW;             // dm region width = threads per role
constexpr int ST_OW = ST_RW - 2 * HALO;       // output columns per strip
constexpr int ST_IW = ST_RW + 2 * HALO;       // input columns per strip
constexpr int ST_NT = 2 * ST_RW;              // threads per block
constexpr int ST_LAG_STATS = 1;               // stats warps read the row published 1 step earlier
constexpr int ST_LAG_GRAD  = ST_LAG_STATS + 1 + 2 * HALO;   // 12: dm row consumed at step t
constexpr int ST_NB = ST_LAG_GRAD + 1;        // 13 input rows kept in shared memory

template <bool FUSED>
__global__ void __launch_bounds__(ST_NT)
fusedssim_bwd_stream_kernel(
    int H, int W, int CH, int planes, int rch,
    float C1, float C2,
    const float* __restrict__ img1,
    const float* __restrict__ img2,
    const float* __restrict__ dL_dmap,                    // !FUSED
    int64_t gsb, int64_t gsc, int64_t gsh, int64_t gsw,
    float* __restrict__ dL_dimg1,
    float scale, bool valid, double* __restrict__ block_sums)   // FUSED
{
    __shared__ float2 sIn[ST_NB][ST_IW];  // ring of input rows (img1, img2)
    __shared__ float4 sD[2][ST_RW];       // dm * dL/dmap row, double-buffered
    __shared__ double red[ST_NT];         // FUSED: block reduction

    const int tid = threadIdx.x;
    const bool stats_role = tid < ST_RW;
    const int c = stats_role ? tid : tid - ST_RW;   // column within the role
    const int x0 = blockIdx.x * ST_OW;              // first output column
    const int ry0 = blockIdx.y * rch;               // first output row
    const int ry1 = min(ry0 + rch, H);
    const int NI = (ry1 - ry0) + 4 * HALO;          // input rows walked
    const int NM = (ry1 - ry0) + 2 * HALO;          // dm rows produced
    const int T  = NI + ST_LAG_STATS + 1;           // pipeline steps
    const int64_t num_pix = (int64_t)H * W;
    float ssim_sum = 0.f;

    for (int p = blockIdx.z; p < planes; p += gridDim.z) {
        const int64_t base = p * num_pix;
        const float* __restrict__ X = img1 + base;
        const float* __restrict__ Y = img2 + base;

        if (stats_role) {
            // ---------------- stats warps ----------------
            const float* __restrict__ G = FUSED ? nullptr
                : dL_dmap + (int64_t)(p / CH) * gsb + (int64_t)(p % CH) * gsc;
            const int gxd = x0 - HALO + c;                    // dm column (global)
            const bool col_in = gxd >= 0 && gxd < W;
            const bool col_own = c >= HALO && c < HALO + ST_OW && gxd < W;
            float ring[WIN][5] = {};

            // t loop unrolled by WIN so that ring slots are compile-time indices
            for (int t0 = 0; t0 < T; t0 += WIN) {
#pragma unroll
                for (int k = 0; k < WIN; ++k) {
                    const int t = t0 + k;
                    if (t >= T) break;
                    const int i = t - ST_LAG_STATS;           // input row processed
                    if (i >= 0 && i < NI) {
                        // ring slot of row i is (k - 1) mod 11; the window
                        // i-10 .. i occupies slots (k + n) mod 11, n = 0..10
                        fssim::stats5(sIn[i % ST_NB] + c, ring[(k + WIN - 1) % WIN]);

                        if (i >= 2 * HALO) {
                            float s[5];
#pragma unroll
                            for (int q = 0; q < 5; ++q)
                                s[q] = sym_filter([&](int n) { return ring[(k + n) % WIN][q]; });

                            const int gy = ry0 - HALO + (i - 2 * HALO);   // dm row (global)
                            float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
                            if (col_in && gy >= 0 && gy < H) {
                                float val, d_mu1, d_s1, d_s12;
                                ssim_from_stats<true>(s, C1, C2, val, d_mu1, d_s1, d_s12);
                                float chain;
                                if (FUSED) {
                                    const bool in_avg = !valid ||
                                        (gy >= HALO && gy < H - HALO && gxd >= HALO && gxd < W - HALO);
                                    chain = in_avg ? scale : 0.f;
                                    if (in_avg && col_own && gy >= ry0 && gy < ry1) ssim_sum += val;
                                } else {
                                    chain = __ldg(G + gy * gsh + gxd * gsw);
                                }
                                r = make_float4(d_mu1 * chain, d_s1 * chain, d_s12 * chain, 0.f);
                            }
                            sD[t & 1][c] = r;
                        }
                    }
                    named_barrier_sync(ST_NT);
                }
            }
        } else {
            // ---------------- grad warps ----------------
            const int gx = x0 + c;
            const bool col_out = c < ST_OW && gx < W;
            float ring[WIN][3] = {};

            // software pipelining: row t+1 is fetched into registers while
            // step t computes, and written to shared memory at step t+1
            constexpr int PER_THREAD = (ST_IW + ST_RW - 1) / ST_RW;   // 2
            float2 pf[PER_THREAD];
            auto fetch_row = [&](int t) {
                const int gy = ry0 - 2 * HALO + t;
                const bool row_in = t < NI && gy >= 0 && gy < H;
#pragma unroll
                for (int e = 0; e < PER_THREAD; ++e) {
                    const int kk = c + e * ST_RW;
                    const int gxx = x0 - 2 * HALO + kk;
                    pf[e] = make_float2(0.f, 0.f);
                    if (kk < ST_IW && row_in && gxx >= 0 && gxx < W) {
                        const int64_t o = (int64_t)gy * W + gxx;
                        pf[e].x = __ldg(X + o);
                        pf[e].y = __ldg(Y + o);
                    }
                }
            };
            fetch_row(0);

            for (int t0 = 0; t0 < T; t0 += WIN) {
#pragma unroll
                for (int k = 0; k < WIN; ++k) {
                    const int t = t0 + k;
                    if (t >= T) break;
                    if (t < NI) {
#pragma unroll
                        for (int e = 0; e < PER_THREAD; ++e) {
                            const int kk = c + e * ST_RW;
                            if (kk < ST_IW) sIn[t % ST_NB][kk] = pf[e];
                        }
                    }
                    if (t + 1 < NI) fetch_row(t + 1);

                    const int m = t - ST_LAG_GRAD;            // dm row consumed
                    if (m >= 0 && m < NM) {
                        // ring slot of dm row m is (k - 1) mod 11 (12 = 1 mod 11)
                        float* slot = ring[(k + WIN - 1) % WIN];
                        if (c < ST_OW) {
                            const float4* row = sD[(t - 1) & 1] + c;
                            slot[0] = sym_filter([&](int n) { return row[n].x; });
                            slot[1] = sym_filter([&](int n) { return row[n].y; });
                            slot[2] = sym_filter([&](int n) { return row[n].z; });
                        } else {
                            slot[0] = slot[1] = slot[2] = 0.f;
                        }

                        if (m >= 2 * HALO && col_out) {
                            float sum[3];
#pragma unroll
                            for (int q = 0; q < 3; ++q)
                                sum[q] = sym_filter([&](int n) { return ring[(k + n) % WIN][q]; });
                            const int gy = ry0 + (m - 2 * HALO);
                            // pixel values of this output: input row t - 12, still in the ring
                            const float2 pp = sIn[(t - ST_LAG_GRAD) % ST_NB][c + 2 * HALO];
                            dL_dimg1[base + (int64_t)gy * W + gx] = fssim::chain_rule(sum, pp.x, pp.y);
                        }
                    }
                    named_barrier_sync(ST_NT);
                }
            }
        }
    }

    if (FUSED) {
        __syncthreads();
        red[tid] = (double)ssim_sum;
        __syncthreads();
#pragma unroll
        for (int off = ST_NT / 2; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        if (tid == 0)
            block_sums[((int64_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x] = red[0];
    }
}

// ----------------------------------------------------------------------------
// Launch configuration
// ----------------------------------------------------------------------------
inline dim3 tile_grid(int H, int W, int planes) {
    return dim3((W + TILE_W - 1) / TILE_W, (H + TILE_H - 1) / TILE_H, std::min(planes, MAX_GRID_Z));
}

// Strips x row chunks x planes for the streaming kernel.
// Blocks run in waves of (SMs x resident blocks per SM), and a partly filled
// last wave takes about as long as a full one, while every chunk re-walks a
// 20-row halo plus 2 pipeline-fill steps. So pick the chunk count minimising
//     ceil(blocks / slots) * (chunk rows + 22)
// (rows walked per block x waves). On an L40S this is 6-30% faster than a
// fixed blocks-per-SM target for 1080p, 4K and small-image batches.
template <bool FUSED>
inline int stream_blocks_per_sm() {
    constexpr int MAXDEV = 64;
    static std::atomic<int> cache[MAXDEV];         // 0 = not computed yet
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < MAXDEV) {
        const int v = cache[dev].load(std::memory_order_relaxed);
        if (v > 0) return v;
    }
    int n = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, fusedssim_bwd_stream_kernel<FUSED>, ST_NT, 0) != cudaSuccess || n < 1) {
        (void)cudaGetLastError();
        n = 1;
    }
    if (dev < MAXDEV) cache[dev].store(n, std::memory_order_relaxed);
    return n;
}

struct StreamLaunch { dim3 grid; int rch; };
template <bool FUSED>
inline StreamLaunch stream_launch(int H, int W, int planes) {
    const int tiles_x = (W + ST_OW - 1) / ST_OW;
    const int gz = std::min(planes, MAX_GRID_Z);
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const double slots = (double)sms * stream_blocks_per_sm<FUSED>();
    const double have = (double)tiles_x * gz;      // blocks per row chunk
    constexpr int EXTRA_ROWS = 4 * HALO + 2;       // halo rows + pipeline fill per chunk
    int best_rch = H;
    double best = 1e300;
    int prev_rch = -1;
    for (int n = 1; n <= std::max(1, H / 8); ++n) {   // chunks >= 8 rows
        // lower bound of the cost for this and any larger n: stop searching
        if (have * ((double)H + (double)EXTRA_ROWS * n) / slots >= best) break;
        const int rch = (H + n - 1) / n;
        if (rch == prev_rch) continue;
        prev_rch = rch;
        const int nb = (H + rch - 1) / rch;
        const double cost = std::ceil(have * nb / slots) * (double)(rch + EXTRA_ROWS);
        if (cost < best) { best = cost; best_rch = rch; }
    }
    StreamLaunch L;
    L.rch = best_rch;
    L.grid = dim3(tiles_x, (H + L.rch - 1) / L.rch, gz);
    return L;
}

// ----------------------------------------------------------------------------
// Store-or-recompute policy.
//   Recomputing the derivative maps in backward saves 24 B/pixel of DRAM
//   traffic but costs about twice the forward pass's arithmetic. Which wins
//   depends on the GPU's DRAM bytes per SM clock cycle (machine balance):
//   GDDR parts (L40S ~2.4, RTX 4090 ~3) are bandwidth-starved and recompute
//   wins by ~1.7x; HBM parts (A100 ~13, H100/H200 ~18-25, B200 ~27) stream
//   the stored maps faster than they can recompute them. Measured crossover
//   ~8 B/SM-cycle. Problems whose training-step working set (img1, img2, map,
//   3 derivative maps, dL/dimg1 = 28 B/pixel) fits in L2 always store: the
//   maps then never reach DRAM (L40S, 96 MB L2: recompute loses below ~3.5
//   Mpixels). The fused loss was faster than store + mean on every GPU tried
//   (L40S, A100, H100, H200, B200), so it is always used.
//   Overrides: FUSED_SSIM_STORE_INTERMEDIATES=0/1, FUSED_SSIM_FUSED_LOSS=0/1.
// ----------------------------------------------------------------------------
inline int env_flag(const char* name) {           // -1: unset, else 0 / 1
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return -1;
    return e[0] != '0';
}

inline double bytes_per_sm_cycle() {
    constexpr int MAXDEV = 64;
    static std::atomic<double> cache[MAXDEV];      // 0 = not computed yet
    int dev = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < MAXDEV) {
        const double v = cache[dev].load(std::memory_order_relaxed);
        if (v > 0.0) return v;
    }
    int mem_khz = 0, bus_bits = 0, sm_khz = 0, sms = 0;
    cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, dev);
    cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev);
    cudaDeviceGetAttribute(&sm_khz, cudaDevAttrClockRate, dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    (void)cudaGetLastError();                      // an attribute may be unsupported
    double r = 1.0;                                // unknown: assume bandwidth-starved
    if (mem_khz > 0 && bus_bits > 0 && sm_khz > 0 && sms > 0)
        r = (2.0 * mem_khz * (bus_bits / 8.0)) / ((double)sms * sm_khz);   // DDR
    if (dev < MAXDEV) cache[dev].store(r, std::memory_order_relaxed);
    return r;
}

inline bool store_intermediates(int64_t numel) {
    static const int f = env_flag("FUSED_SSIM_STORE_INTERMEDIATES");
    if (f >= 0) return f == 1;
    const int64_t l2 = at::cuda::getCurrentDeviceProperties()->l2CacheSize;
    return bytes_per_sm_cycle() > 8.0 || 28 * numel <= l2;
}

inline bool use_fused_loss() {
    static const int f = env_flag("FUSED_SSIM_FUSED_LOSS");
    return f != 0;
}

// ----------------------------------------------------------------------------
// Kernel launchers
// ----------------------------------------------------------------------------
struct Dims {
    int CH, H, W, planes;
    explicit Dims(const torch::Tensor& t)
        : CH(t.size(1)), H(t.size(2)), W(t.size(3)), planes(t.size(0) * t.size(1)) {}
};

void check_inputs(const torch::Tensor& img1, const torch::Tensor& img2) {
    TORCH_CHECK(img1.dim() == 4 && img1.sizes() == img2.sizes(),
                "fused_ssim: expected two (B, C, H, W) tensors of equal shape");
    TORCH_CHECK(img1.scalar_type() == torch::kFloat && img2.scalar_type() == torch::kFloat,
                "fused_ssim: expected float32 tensors");
}

// map, and the three derivative maps when `a` is defined
void launch_fwd(const Dims& d, float C1, float C2, const torch::Tensor& x, const torch::Tensor& y,
                torch::Tensor& map, torch::Tensor* a, torch::Tensor* b, torch::Tensor* c) {
    const dim3 grid = tile_grid(d.H, d.W, d.planes), block(TILE_W, BDY);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (a != nullptr)
        fusedssim_fwd_kernel<true><<<grid, block, 0, stream>>>(
            d.H, d.W, d.planes, C1, C2, x.data_ptr<float>(), y.data_ptr<float>(),
            map.data_ptr<float>(), a->data_ptr<float>(), b->data_ptr<float>(), c->data_ptr<float>());
    else
        fusedssim_fwd_kernel<false><<<grid, block, 0, stream>>>(
            d.H, d.W, d.planes, C1, C2, x.data_ptr<float>(), y.data_ptr<float>(),
            map.data_ptr<float>(), nullptr, nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void launch_bwd_stored(const Dims& d, const torch::Tensor& x, const torch::Tensor& y,
                       const torch::Tensor& g, torch::Tensor& out,
                       const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& c) {
    const dim3 grid = tile_grid(d.H, d.W, d.planes), block(TILE_W, BDY);
    fusedssim_bwd_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        d.H, d.W, d.CH, d.planes, x.data_ptr<float>(), y.data_ptr<float>(),
        g.data_ptr<float>(), g.stride(0), g.stride(1), g.stride(2), g.stride(3),
        out.data_ptr<float>(), a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// g defined: backward for an arbitrary dL/dmap. g undefined: fused loss,
// returns the per-block SSIM sums (dL/dmap = scale inside the averaged region).
torch::Tensor launch_bwd_stream(const Dims& d, float C1, float C2,
                                const torch::Tensor& x, const torch::Tensor& y,
                                const torch::Tensor& g, torch::Tensor& out,
                                float scale = 0.f, bool valid = false) {
    auto stream = at::cuda::getCurrentCUDAStream();
    if (g.defined()) {
        const StreamLaunch L = stream_launch<false>(d.H, d.W, d.planes);
        fusedssim_bwd_stream_kernel<false><<<L.grid, ST_NT, 0, stream>>>(
            d.H, d.W, d.CH, d.planes, L.rch, C1, C2, x.data_ptr<float>(), y.data_ptr<float>(),
            g.data_ptr<float>(), g.stride(0), g.stride(1), g.stride(2), g.stride(3),
            out.data_ptr<float>(), 0.f, false, nullptr);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return torch::Tensor();
    }
    const StreamLaunch L = stream_launch<true>(d.H, d.W, d.planes);
    auto sums = torch::empty({(int64_t)L.grid.x * L.grid.y * L.grid.z}, x.options().dtype(torch::kDouble));
    fusedssim_bwd_stream_kernel<true><<<L.grid, ST_NT, 0, stream>>>(
        d.H, d.W, d.CH, d.planes, L.rch, C1, C2, x.data_ptr<float>(), y.data_ptr<float>(),
        nullptr, 0, 0, 0, 0, out.data_ptr<float>(), scale, valid, sums.data_ptr<double>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return sums;
}

torch::Tensor valid_crop(const torch::Tensor& t) {
    return t.slice(2, HALO, t.size(2) - HALO).slice(3, HALO, t.size(3) - HALO);
}

} // namespace

// ------------------------------------------
// PyTorch Interface (Forward)
//   Returns (ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12).
//   The derivative maps are empty if train=false, and also when the backward
//   pass will recompute them instead (see store_intermediates()).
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
    const Dims d(img1);
    auto x = img1.contiguous();
    auto y = img2.contiguous();

    const bool store = train && store_intermediates(x.numel());
    auto ssim_map = torch::empty_like(x, torch::MemoryFormat::Contiguous);
    auto empty = torch::empty({0}, x.options());
    auto dm_dmu1       = store ? torch::empty_like(ssim_map) : empty;
    auto dm_dsigma1_sq = store ? torch::empty_like(ssim_map) : empty;
    auto dm_dsigma12   = store ? torch::empty_like(ssim_map) : empty;

    if (ssim_map.numel() > 0) {
        if (store) launch_fwd(d, C1, C2, x, y, ssim_map, &dm_dmu1, &dm_dsigma1_sq, &dm_dsigma12);
        else       launch_fwd(d, C1, C2, x, y, ssim_map, nullptr, nullptr, nullptr);
    }
    return std::make_tuple(ssim_map, dm_dmu1, dm_dsigma1_sq, dm_dsigma12);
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
    const Dims d(img1);
    auto x = img1.contiguous();
    auto y = img2.contiguous();
    // dL_dmap is read through its strides (a broadcast gradient stays broadcast)
    auto g = dL_dmap.expand_as(x);
    if (g.scalar_type() != torch::kFloat) g = g.to(torch::kFloat);

    auto dL_dimg1 = torch::empty_like(x, torch::MemoryFormat::Contiguous);
    if (dL_dimg1.numel() == 0) return dL_dimg1;

    if (dm_dmu1.numel() == 0)
        launch_bwd_stream(d, C1, C2, x, y, g, dL_dimg1);
    else
        launch_bwd_stored(d, x, y, g, dL_dimg1,
                          dm_dmu1.contiguous(), dm_dsigma1_sq.contiguous(), dm_dsigma12.contiguous());
    return dL_dimg1;
}

// ------------------------------------------
// PyTorch Interface (fused loss + gradient)
//   loss = mean(ssim_map)  ("same": whole map, "valid": interior crop)
//   Returns (loss, dloss/dimg1) computed in a single pass; neither the SSIM
//   map nor the derivative maps are written to global memory. The caller
//   multiplies the gradient by the incoming scalar gradient in backward.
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
    const Dims d(img1);
    TORCH_CHECK(img1.numel() > 0, "fused_ssim: empty input");
    TORCH_CHECK(!valid || (d.H > 2 * HALO && d.W > 2 * HALO), "fused_ssim: 'valid' padding needs H, W > 10");

    auto x = img1.contiguous();
    auto y = img2.contiguous();
    auto grad = torch::empty_like(x, torch::MemoryFormat::Contiguous);

    const int64_t count = valid ? (int64_t)d.planes * (d.H - 2 * HALO) * (d.W - 2 * HALO)
                                : (int64_t)d.planes * d.H * d.W;
    const float scale = 1.0f / (float)count;     // dL/dmap of mean(), as torch computes it

    if (!use_fused_loss()) {
        // FUSED_SSIM_FUSED_LOSS=0: forward storing the derivative maps, torch's
        // mean of the map, backward with a constant dL/dmap.
        auto map = torch::empty_like(grad);
        auto a = torch::empty_like(grad), b = torch::empty_like(grad), c = torch::empty_like(grad);
        launch_fwd(d, C1, C2, x, y, map, &a, &b, &c);
        torch::Tensor g;
        if (valid) {
            g = torch::zeros_like(x);
            valid_crop(g).fill_(scale);
        } else {
            g = torch::full({1, 1, 1, 1}, scale, x.options()).expand_as(x);
        }
        launch_bwd_stored(d, x, y, g, grad, a, b, c);
        return std::make_tuple(valid ? valid_crop(map).mean() : map.mean(), grad);
    }

    auto sums = launch_bwd_stream(d, C1, C2, x, y, torch::Tensor(), grad, scale, valid);
    auto loss = (sums.sum() / (double)count).to(torch::kFloat);
    return std::make_tuple(loss, grad);
}
