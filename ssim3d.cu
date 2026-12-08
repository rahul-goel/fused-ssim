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
//  * Software pipeline over slices (see "Slice pipeline" below): the input
//    tile and the X-pass output are double-buffered in shared memory, the
//    loads of slice s+2 (cp.async on sm_80+) and the X pass of slice s+1 run
//    in the iteration that does the Y and Z passes of slice s, so there is a
//    single __syncthreads per slice instead of three.
//  * X-pass output stored as one vector per pixel: the Y pass issues 2-3
//    vector shared loads per row instead of 5 (forward) / 3 (backward).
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
// Slice pipeline shared by both kernels.
//
// Slices s = 0 .. nslices-1 enter the ring in order; only slices with
// 0 <= zz < D ("active", s in [sa, sb)) carry data, the others are zero.
// Each active slice goes through
//   LOAD  (global -> sIn[s & 1]; see the PIPE modes below)
//   XP    (X pass: sIn[s & 1] -> sX[s & 1])
//   YP    (Y pass: sX[s & 1] -> registers -> ring)
// and iteration s overlaps the stages of three slices:
//   [issue LOAD(s+2)] | XP(s+1) | YP(s) + Z pass | [finish LOAD(s+2)] | __syncthreads
// Within one iteration the shared buffers written (sX[(s+1)&1], sIn[s&1]) and
// read (sIn[(s+1)&1], sX[s&1]) are disjoint, so one barrier per slice suffices
// (the original needed three).
//
// PIPE modes (how LOAD(s+2) is done):
//   2: cp.async global -> shared issued at the start of the iteration and
//      waited for before the barrier (sm_80+ only; forward default there)
//   1: global -> registers at the start, registers -> shared at the end
//   0: global -> registers -> shared at the end of the iteration (no
//      prefetch: the latency is hidden by the other resident block)
// Defaults were chosen by measurement (L40S, H200): the forward uses 2 on
// sm_80+ and 0 before (mode 1 needs too many registers next to the 55-float
// ring); the backward uses 1 (cp.async would need an extra shared-memory
// pass to form the dm_* x dL/dmap products; that measured slower). Override
// with -DFSSIM3D_FWD_PIPE=<n> / -DFSSIM3D_BWD_PIPE=<n> (bwd: 0 or 1).
// ----------------------------------------------------------------------------

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define FSSIM3D_HAS_CPASYNC 1
#else
#define FSSIM3D_HAS_CPASYNC 0
#endif
#ifndef FSSIM3D_FWD_PIPE
#define FSSIM3D_FWD_PIPE 2
#endif
#ifndef FSSIM3D_BWD_PIPE
#define FSSIM3D_BWD_PIPE 1
#endif
// Layout of the X-pass output (FSSIM3D_FWD_SX4 / FSSIM3D_BWD_SX4):
//   0: one plane per statistic (as before; 5 / 3 shared loads per Y-pass row)
//   1: one vector per pixel: forward float4 + float, backward float2 + float
//      (2 loads per row)
//   2: forward only: float2 + float2 + float (3 loads per row)
// Layout 1 is fastest but pushes the forward kernel 2 registers past the
// 128-register cap (8-byte spill) on sm_75 / sm_80 / sm_90 with nvcc 12.9,
// so the forward uses layout 2 there.
#ifndef FSSIM3D_FWD_SX4
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 750 || __CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
#define FSSIM3D_FWD_SX4 2
#else
#define FSSIM3D_FWD_SX4 1
#endif
#endif
#ifndef FSSIM3D_BWD_SX4
#define FSSIM3D_BWD_SX4 1
#endif
// 2 blocks per SM: caps registers at 128 (without it ptxas goes to ~150 and
// occupancy halves).
#ifndef FSSIM3D_MINB
#define FSSIM3D_MINB 2
#endif
constexpr int FWD_PIPE = (FSSIM3D_FWD_PIPE == 2 && !FSSIM3D_HAS_CPASYNC) ? 0 : FSSIM3D_FWD_PIPE;
constexpr int BWD_PIPE = FSSIM3D_BWD_PIPE == 2 ? 0 : FSSIM3D_BWD_PIPE;

// 4-byte asynchronous global -> shared copy; zero-fills when !valid.
__device__ __forceinline__ void cp_async4(void* smem, const float* gmem, bool valid) {
#if FSSIM3D_HAS_CPASYNC
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s), "l"(gmem), "r"(valid ? 4 : 0));
#endif
}
__device__ __forceinline__ void cp_async_wait_all() {
#if FSSIM3D_HAS_CPASYNC
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

template <int TH>
struct Tile3 {
    static constexpr int NT  = TW3 * TH;
    static constexpr int SH  = TH + 2 * HALO3;
    static constexpr int NE  = SH * SW3;               // halo tile elements
    static constexpr int NLD = (NE + NT - 1) / NT;     // elements per thread
};

// ----------------------------------------------------------------------------
// Forward
// ----------------------------------------------------------------------------
template <bool TRAIN, int TH = TH3>
__global__ void __launch_bounds__(TW3 * TH, FSSIM3D_MINB)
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
    using T = Tile3<TH>;
    constexpr int NT = T::NT, SH = T::SH, NE = T::NE, NLD = T::NLD;
    __shared__ float2 sIn[2][SH][SW3];
#if FSSIM3D_FWD_SX4 == 2
    __shared__ float2 sXa[2][SH][TW3];     // after X pass: stats 0, 1
    __shared__ float2 sXc[2][SH][TW3];     //               stats 2, 3
    __shared__ float  sXb[2][SH][TW3];     //               stat 4
#elif FSSIM3D_FWD_SX4
    __shared__ float4 sXa[2][SH][TW3];     // after X pass: stats 0..3
    __shared__ float  sXb[2][SH][TW3];     //               stat 4
#else
    __shared__ float  sX[2][5][SH][TW3];   // after X pass
#endif

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * TW3 + tx;
    const int x0 = blockIdx.x * TW3, y0 = blockIdx.y * TH;
    const int gx = x0 + tx, gy = y0 + ty;
    const bool inside = gx < W && gy < H;
    const int64_t plane = (int64_t)H * W;
    const int64_t vol = plane * D;

    for (int w = blockIdx.z; w < works; w += gridDim.z) {
        const ZWork wk = zwork(w, nchunks, zc, D);
        // offsets from the kernel arguments (not per-plane pointers): fewer
        // live registers
        const int64_t pbase = wk.p * vol;

        // halo tile element i of slice zz (0 outside the volume)
        auto fetch = [&](int zz, int i) {
            const int ly = i / SW3, lx = i - (i / SW3) * SW3;
            const int yy = y0 + ly - HALO3, xx = x0 + lx - HALO3;
            float2 v = make_float2(0.f, 0.f);
            if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                const int64_t o = pbase + zz * plane + (int64_t)yy * W + xx;
                v.x = __ldg(img1 + o);
                v.y = __ldg(img2 + o);
            }
            return v;
        };
        // PIPE 1: global -> registers / registers -> sIn
        auto load = [&](int zz, float2 (&r)[NLD]) {
#pragma unroll
            for (int j = 0; j < NLD; ++j) {
                const int i = tid + j * NT;
                r[j] = (NE % NT == 0 || i < NE) ? fetch(zz, i) : make_float2(0.f, 0.f);
            }
        };
        auto store = [&](int buf, const float2 (&r)[NLD]) {
#pragma unroll
            for (int j = 0; j < NLD; ++j) {
                const int i = tid + j * NT;
                if (NE % NT == 0 || i < NE) (&sIn[buf][0][0])[i] = r[j];
            }
        };
        // PIPE 0: global -> sIn
        auto load_sync = [&](int zz, int buf) {
            for (int i = tid; i < NE; i += NT) (&sIn[buf][0][0])[i] = fetch(zz, i);
        };
        // PIPE 2: cp.async global -> sIn
        auto load_async = [&](int zz, int buf) {
            for (int i = tid; i < NE; i += NT) {
                const int ly = i / SW3, lx = i - (i / SW3) * SW3;
                const int yy = y0 + ly - HALO3, xx = x0 + lx - HALO3;
                const bool ok = yy >= 0 && yy < H && xx >= 0 && xx < W;
                const int64_t o = ok ? pbase + zz * plane + (int64_t)yy * W + xx : 0;
                float2* d = &sIn[buf][0][0] + i;
                cp_async4(&d->x, img1 + o, ok);
                cp_async4(&d->y, img2 + o, ok);
            }
        };
        auto xpass = [&](int buf) {
            for (int ly = ty; ly < SH; ly += TH) {
                float st5[5];
                fssim::stats5(sIn[buf][ly] + tx, st5);
#if FSSIM3D_FWD_SX4 == 2
                sXa[buf][ly][tx] = make_float2(st5[0], st5[1]);
                sXc[buf][ly][tx] = make_float2(st5[2], st5[3]);
                sXb[buf][ly][tx] = st5[4];
#elif FSSIM3D_FWD_SX4
                sXa[buf][ly][tx] = make_float4(st5[0], st5[1], st5[2], st5[3]);
                sXb[buf][ly][tx] = st5[4];
#else
#pragma unroll
                for (int q = 0; q < 5; ++q) sX[buf][q][ly][tx] = st5[q];
#endif
            }
        };

        const int nslices = (wk.z1 - wk.z0) + 2 * HALO3;
        const int zbeg = wk.z0 - HALO3;                       // zz of slice 0
        const int sa = max(0, -zbeg);                         // first active slice
        const int sb = min(nslices, D - zbeg);                // one past last active slice

        // prologue: sX[sa&1] = XP(sa), sIn[(sa+1)&1] = slice sa+1
        if (FWD_PIPE == 2) {
            load_async(zbeg + sa, sa & 1);
            if (sa + 1 < sb) load_async(zbeg + sa + 1, (sa + 1) & 1);
            cp_async_wait_all();
            __syncthreads();
            xpass(sa & 1);
        } else {
            load_sync(zbeg + sa, sa & 1);
            __syncthreads();
            xpass(sa & 1);
            if (sa + 1 < sb) load_sync(zbeg + sa + 1, (sa + 1) & 1);
        }
        __syncthreads();

        float ring[WIN3][5];
#pragma unroll
        for (int k = 0; k < WIN3; ++k)
#pragma unroll
            for (int q = 0; q < 5; ++q) ring[k][q] = 0.f;

        for (int s0 = 0; s0 < nslices; s0 += WIN3) {
#pragma unroll
            for (int k = 0; k < WIN3; ++k) {
                const int s = s0 + k;
                if (s >= nslices) break;
                const bool act = s >= sa && s < sb;          // block-uniform
                const bool ld2 = act && s + 2 < sb;

                float2 r[NLD];
                if (ld2) {
                    if (FWD_PIPE == 2)      load_async(zbeg + s + 2, s & 1);
                    else if (FWD_PIPE == 1) load(zbeg + s + 2, r);
                }
                // ring slot k receives slice s (s ≡ k mod 11); its old content
                // (slice s-11) is no longer needed. Accumulate the Y pass in place.
                float (&st)[5] = ring[k];
#pragma unroll
                for (int q = 0; q < 5; ++q) st[q] = 0.f;
                if (act) {
                    if (s + 1 < sb) xpass((s + 1) & 1);
                    // Y pass
#if FSSIM3D_FWD_SX4 == 2
                    const int b = s & 1;
#pragma unroll
                    for (int d = 1; d <= HALO3; ++d) {
                        const float2 u = sXa[b][ty + HALO3 - d][tx], v = sXa[b][ty + HALO3 + d][tx];
                        const float2 u2 = sXc[b][ty + HALO3 - d][tx], v2 = sXc[b][ty + HALO3 + d][tx];
                        const float  u4 = sXb[b][ty + HALO3 - d][tx], v4 = sXb[b][ty + HALO3 + d][tx];
                        st[0] += (u.x + v.x) * gw(HALO3 - d);
                        st[1] += (u.y + v.y) * gw(HALO3 - d);
                        st[2] += (u2.x + v2.x) * gw(HALO3 - d);
                        st[3] += (u2.y + v2.y) * gw(HALO3 - d);
                        st[4] += (u4 + v4) * gw(HALO3 - d);
                    }
                    const float2 c = sXa[b][ty + HALO3][tx], c2 = sXc[b][ty + HALO3][tx];
                    st[0] += c.x * gw(HALO3);
                    st[1] += c.y * gw(HALO3);
                    st[2] += c2.x * gw(HALO3);
                    st[3] += c2.y * gw(HALO3);
                    st[4] += sXb[b][ty + HALO3][tx] * gw(HALO3);
#elif FSSIM3D_FWD_SX4 == 3
                    // stats 0..3 (float4 rows), then stat 4 (same per-stat order)
                    const int b = s & 1;
#pragma unroll
                    for (int d = 1; d <= HALO3; ++d) {
                        const float4 u = sXa[b][ty + HALO3 - d][tx], v = sXa[b][ty + HALO3 + d][tx];
                        st[0] += (u.x + v.x) * gw(HALO3 - d);
                        st[1] += (u.y + v.y) * gw(HALO3 - d);
                        st[2] += (u.z + v.z) * gw(HALO3 - d);
                        st[3] += (u.w + v.w) * gw(HALO3 - d);
                    }
                    const float4 c = sXa[b][ty + HALO3][tx];
                    st[0] += c.x * gw(HALO3);
                    st[1] += c.y * gw(HALO3);
                    st[2] += c.z * gw(HALO3);
                    st[3] += c.w * gw(HALO3);
                    st[4] = sym_filter([&](int n) { return sXb[b][ty + n][tx]; });
#elif FSSIM3D_FWD_SX4
                    // sym_filter for the five stats at once (same per-stat order)
                    const int b = s & 1;
#pragma unroll
                    for (int d = 1; d <= HALO3; ++d) {
                        const float4 u = sXa[b][ty + HALO3 - d][tx], v = sXa[b][ty + HALO3 + d][tx];
                        const float  u4 = sXb[b][ty + HALO3 - d][tx], v4 = sXb[b][ty + HALO3 + d][tx];
                        st[0] += (u.x + v.x) * gw(HALO3 - d);
                        st[1] += (u.y + v.y) * gw(HALO3 - d);
                        st[2] += (u.z + v.z) * gw(HALO3 - d);
                        st[3] += (u.w + v.w) * gw(HALO3 - d);
                        st[4] += (u4 + v4) * gw(HALO3 - d);
                    }
                    const float4 c = sXa[b][ty + HALO3][tx];
                    st[0] += c.x * gw(HALO3);
                    st[1] += c.y * gw(HALO3);
                    st[2] += c.z * gw(HALO3);
                    st[3] += c.w * gw(HALO3);
                    st[4] += sXb[b][ty + HALO3][tx] * gw(HALO3);
#else
#pragma unroll
                    for (int q = 0; q < 5; ++q)
                        st[q] = sym_filter([&](int n) { return sX[s & 1][q][ty + n][tx]; });
#endif
                }
                if (s >= 2 * HALO3) {
                    // Z pass for output slice z = zz(s) - 5
                    const int z = zbeg + s - HALO3;
                    float sum[5];
                    z_filter(ring, k, sum);
                    if (inside) {
                        float val, d_mu1, d_s1, d_s12;
                        ssim3d_from_stats<TRAIN>(sum, C1, C2, val, d_mu1, d_s1, d_s12);
                        const int64_t o = pbase + (int64_t)z * plane + (int64_t)gy * W + gx;
                        ssim_map[o] = val;
                        if (TRAIN) {
                            dm_dmu1[o]       = d_mu1;
                            dm_dsigma1_sq[o] = d_s1;
                            dm_dsigma12[o]   = d_s12;
                        }
                    }
                }
                if (act) {
                    if (ld2) {
                        if (FWD_PIPE == 2)      cp_async_wait_all();
                        else if (FWD_PIPE == 1) store(s & 1, r);
                        else                    load_sync(zbeg + s + 2, s & 1);
                    }
                    __syncthreads();
                }
            }
        }
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// Backward
//   dL/dimg1 = G*(dm_dmu1*g) + 2*img1 * G*(dm_dsigma1_sq*g) + img2 * G*(dm_dsigma12*g)
// Same pipeline as the forward (modes 0 and 1).
// ----------------------------------------------------------------------------
template <int TH = TH3>
__global__ void __launch_bounds__(TW3 * TH, FSSIM3D_MINB)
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
    using T = Tile3<TH>;
    constexpr int NT = T::NT, SH = T::SH, NE = T::NE, NLD = T::NLD;
    __shared__ float sIn[2][3][SH][SW3];
#if FSSIM3D_BWD_SX4
    __shared__ float2 sXa[2][SH][TW3];
    __shared__ float  sXb[2][SH][TW3];
#else
    __shared__ float sX[2][3][SH][TW3];
#endif

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * TW3 + tx;
    const int x0 = blockIdx.x * TW3, y0 = blockIdx.y * TH;
    const int gx = x0 + tx, gy = y0 + ty;
    const bool inside = gx < W && gy < H;
    const int64_t plane = (int64_t)H * W;
    const int64_t vol = plane * D;

    for (int w = blockIdx.z; w < works; w += gridDim.z) {
        const ZWork wk = zwork(w, nchunks, zc, D);
        const int64_t base = wk.p * vol;
        const float* __restrict__ G = dL_dmap + (int64_t)(wk.p / CH) * gsb + (int64_t)(wk.p % CH) * gsc;
        const int64_t obase = base + (int64_t)gy * W + gx;

        // raw values of halo element i: r[0..2] = dm_*, r[3] = dL/dmap (0 outside)
        auto fetch = [&](int zz, int i, float (&r)[4]) {
            const int ly = i / SW3, lx = i - (i / SW3) * SW3;
            const int yy = y0 + ly - HALO3, xx = x0 + lx - HALO3;
            r[0] = r[1] = r[2] = r[3] = 0.f;
            if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                const int64_t o = base + (int64_t)zz * plane + (int64_t)yy * W + xx;
                r[3] = __ldg(G + zz * gsd + yy * gsh + xx * gsw);
                r[0] = __ldg(dm_dmu1 + o);
                r[1] = __ldg(dm_dsigma1_sq + o);
                r[2] = __ldg(dm_dsigma12 + o);
            }
        };
        // products as the original computed them (outside: 0 * 0 = +0)
        auto put = [&](int buf, int i, const float (&r)[4]) {
            const float chain = r[3];
            (&sIn[buf][0][0][0])[i] = r[0] * chain;
            (&sIn[buf][1][0][0])[i] = r[1] * chain;
            (&sIn[buf][2][0][0])[i] = r[2] * chain;
        };
        auto load = [&](int zz, float (&r)[NLD][4]) {
#pragma unroll
            for (int j = 0; j < NLD; ++j) {
                const int i = tid + j * NT;
                if (NE % NT == 0 || i < NE) fetch(zz, i, r[j]);
            }
        };
        auto store = [&](int buf, const float (&r)[NLD][4]) {
#pragma unroll
            for (int j = 0; j < NLD; ++j) {
                const int i = tid + j * NT;
                if (NE % NT == 0 || i < NE) put(buf, i, r[j]);
            }
        };
        auto load_sync = [&](int zz, int buf) {
            for (int i = tid; i < NE; i += NT) {
                float r[4];
                fetch(zz, i, r);
                put(buf, i, r);
            }
        };
        auto xpass = [&](int buf) {
            for (int ly = ty; ly < SH; ly += TH) {
                float st3[3];
#pragma unroll
                for (int q = 0; q < 3; ++q) {
                    const float* row = sIn[buf][q][ly] + tx;
                    st3[q] = sym_filter([&](int n) { return row[n]; });
                }
#if FSSIM3D_BWD_SX4
                sXa[buf][ly][tx] = make_float2(st3[0], st3[1]);
                sXb[buf][ly][tx] = st3[2];
#else
#pragma unroll
                for (int q = 0; q < 3; ++q) sX[buf][q][ly][tx] = st3[q];
#endif
            }
        };

        const int nslices = (wk.z1 - wk.z0) + 2 * HALO3;
        const int zbeg = wk.z0 - HALO3;
        const int sa = max(0, -zbeg);
        const int sb = min(nslices, D - zbeg);

        load_sync(zbeg + sa, sa & 1);
        __syncthreads();
        xpass(sa & 1);
        if (sa + 1 < sb) load_sync(zbeg + sa + 1, (sa + 1) & 1);
        __syncthreads();

        float ring[WIN3][3];
#pragma unroll
        for (int k = 0; k < WIN3; ++k)
#pragma unroll
            for (int q = 0; q < 3; ++q) ring[k][q] = 0.f;

        for (int s0 = 0; s0 < nslices; s0 += WIN3) {
#pragma unroll
            for (int k = 0; k < WIN3; ++k) {
                const int s = s0 + k;
                if (s >= nslices) break;
                const bool act = s >= sa && s < sb;
                const bool ld2 = act && s + 2 < sb;

                float r[NLD][4];
                if (ld2 && BWD_PIPE == 1) load(zbeg + s + 2, r);
                const int z = zbeg + s - HALO3;
                const int64_t o = obase + (int64_t)z * plane;
                float p1 = 0.f, p2 = 0.f;
                if (s >= 2 * HALO3 && inside) { p1 = __ldg(img1 + o); p2 = __ldg(img2 + o); }

                float (&st)[3] = ring[k];   // slot k: slice s (see forward)
#pragma unroll
                for (int q = 0; q < 3; ++q) st[q] = 0.f;
                if (act) {
                    if (s + 1 < sb) xpass((s + 1) & 1);
#if FSSIM3D_BWD_SX4
                    const int b = s & 1;
#pragma unroll
                    for (int d = 1; d <= HALO3; ++d) {
                        const float2 u = sXa[b][ty + HALO3 - d][tx], v = sXa[b][ty + HALO3 + d][tx];
                        const float  u2 = sXb[b][ty + HALO3 - d][tx], v2 = sXb[b][ty + HALO3 + d][tx];
                        st[0] += (u.x + v.x) * gw(HALO3 - d);
                        st[1] += (u.y + v.y) * gw(HALO3 - d);
                        st[2] += (u2 + v2) * gw(HALO3 - d);
                    }
                    const float2 c = sXa[b][ty + HALO3][tx];
                    st[0] += c.x * gw(HALO3);
                    st[1] += c.y * gw(HALO3);
                    st[2] += sXb[b][ty + HALO3][tx] * gw(HALO3);
#else
#pragma unroll
                    for (int q = 0; q < 3; ++q)
                        st[q] = sym_filter([&](int n) { return sX[s & 1][q][ty + n][tx]; });
#endif
                }
                if (s >= 2 * HALO3) {
                    float sum[3];
                    z_filter(ring, k, sum);
                    if (inside) dL_dimg1[o] = fssim::chain_rule(sum, p1, p2);
                }
                if (act) {
                    if (ld2) {
                        if (BWD_PIPE == 1) store(s & 1, r);
                        else               load_sync(zbeg + s + 2, s & 1);
                    }
                    __syncthreads();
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
    fusedssim3d_bwd_kernel<><<<zs.grid, block, 0, stream>>>(
        D, H, W, CH, zs.works, zs.nchunks, zs.zc,
        x.data_ptr<float>(), y.data_ptr<float>(),
        g.data_ptr<float>(), g.stride(0), g.stride(1), g.stride(2), g.stride(3), g.stride(4),
        dL_dimg1.data_ptr<float>(),
        a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dL_dimg1;
}
