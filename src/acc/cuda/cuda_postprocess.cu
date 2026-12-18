// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Exact-FP64 CUDA/cuFFT acceleration for Postprocessing (standard run() and
 * --locres pruned separable 1D batched cuFFT).
 *
 * Strictly guarded by #ifdef _CUDA_ENABLED. Never invoked unless --gpu is
 * explicitly passed. Uses modern CUDA 12/13 APIs (cufftMakePlanMany64,
 * cufftSetAutoAllocation(0)), PCI-bus-ID CudaDeviceSemGuard (magic 0x504F5354u),
 * CAS double atomicAdd fallback for __CUDA_ARCH__ < 600, and static shared
 * memory <= 24.6 KiB (safe on sm_75 through sm_120).
 *
 ***************************************************************************/
#include "src/acc/cuda/cuda_postprocess.h"

#ifdef _CUDA_ENABLED

#include "src/acc/cuda/cuda_reconstruct.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace
{

constexpr double PP_PI = 3.14159265358979323846;
constexpr uint32_t PP_SEM_MAGIC = 0x504F5354u; // 'POST'
constexpr int LOCRES_SHMEM_SHELLS = 1025;      // 3 * 1025 * 8 = 24,600 B <= 48 KiB (sm_75 safe)
constexpr int LOCRES_MAX_BZ = 8192;
constexpr size_t PP_BASE_VRAM_MARGIN = 512ULL << 20;

__device__ __forceinline__ double pp_atomic_add_double(double *addr, double val)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
	return atomicAdd(addr, val);
#else
	unsigned long long int *addr_ull = reinterpret_cast<unsigned long long int *>(addr);
	unsigned long long int old = *addr_ull, assumed;
	do
	{
		assumed = old;
		old = atomicCAS(addr_ull, assumed,
		                __double_as_longlong(val + __longlong_as_double(assumed)));
	} while (assumed != old);
	return __longlong_as_double(old);
#endif
}

__device__ __forceinline__ int pp_round_pos(double x)
{
	return static_cast<int>(x + 0.5);
}

__device__ __forceinline__ int pp_floor_pos(double x)
{
	return static_cast<int>(x);
}

// -------------------- Locres Pruned Separable 1D Kernels (Exact FP64) --------------------

// Pad compact [Lz, Ly, Lx] bbox into fixed [L_max * L_max, N] real X-rows,
// multiplying by sphere_tpl * inv_n3 inside [x0..x1] and zeroing everywhere else.
__global__ void k_padMaskBboxX(
	const double * __restrict__ d_bbox,
	const double * __restrict__ d_sphere_tpl,
	double * __restrict__ d_x_real,
	int N,
	int L_max_rows, // L_max * L_max
	int Lz, int Ly, int Lx,
	int x0, int x1,
	int dz_off, int dy_off, int dx_off,
	int L_tpl,
	double inv_n3)
{
	const size_t total = static_cast<size_t>(L_max_rows) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const int active_rows = Lz * Ly;

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int r = static_cast<int>(idx / static_cast<size_t>(N));
		const int x = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(N));
		if (r < active_rows && x >= x0 && x <= x1)
		{
			const int dz = r / Ly;
			const int dy = r - dz * Ly;
			const int dx = x - x0;
			const size_t tpl_idx = (static_cast<size_t>(dz + dz_off) * static_cast<size_t>(L_tpl)
			                      + static_cast<size_t>(dy + dy_off)) * static_cast<size_t>(L_tpl)
			                      + static_cast<size_t>(dx + dx_off);
			const size_t bb_idx = static_cast<size_t>(r) * static_cast<size_t>(Lx) + static_cast<size_t>(dx);
			d_x_real[idx] = d_bbox[bb_idx] * (d_sphere_tpl[tpl_idx] * inv_n3);
		}
		else
		{
			d_x_real[idx] = 0.0;
		}
	}
}

// Coalesced 16x16 shared-memory tiled transpose from d_x_freq[Lz, Ly, H]
// into pre-zeroed d_y[L_max, H, N] at y = y0 + dy (so Stage 2 Y CUFFT_Z2Z is 100% coalesced).
__global__ void k_scatterXtoY(
	const cufftDoubleComplex * __restrict__ d_x_freq,
	cufftDoubleComplex * __restrict__ d_y,
	int N, int H, int Lz, int Ly, int y0)
{
	__shared__ cufftDoubleComplex tile[16][17];
	const int dz = blockIdx.z;
	if (dz >= Lz)
		return;

	const int kx_in = blockIdx.x * 16 + threadIdx.x;
	const int dy_in = blockIdx.y * 16 + threadIdx.y;
	if (kx_in < H && dy_in < Ly)
	{
		const size_t sidx = (static_cast<size_t>(dz) * static_cast<size_t>(Ly) + static_cast<size_t>(dy_in))
		                  * static_cast<size_t>(H) + static_cast<size_t>(kx_in);
		tile[threadIdx.y][threadIdx.x] = d_x_freq[sidx];
	}
	__syncthreads();

	const int dy_out = blockIdx.y * 16 + threadIdx.x;
	const int kx_out = blockIdx.x * 16 + threadIdx.y;
	if (kx_out < H && dy_out < Ly)
	{
		const size_t didx = (static_cast<size_t>(dz) * static_cast<size_t>(H) + static_cast<size_t>(kx_out))
		                  * static_cast<size_t>(N) + static_cast<size_t>(y0 + dy_out);
		d_y[didx] = tile[threadIdx.x][threadIdx.y];
	}
}

// Gather chunk of active (ky, kx) Z-pencils from d_y1, d_y2 [L_max, H, N] into d_z1, d_z2 [B_z, N].
__global__ void k_gatherYtoZPair(
	const cufftDoubleComplex * __restrict__ d_y1,
	const cufftDoubleComplex * __restrict__ d_y2,
	cufftDoubleComplex * __restrict__ d_z1,
	cufftDoubleComplex * __restrict__ d_z2,
	const int2 * __restrict__ d_pencils,
	int p0, int chunk_n,
	int N, int H, int z0, int z1)
{
	const size_t total = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int p = static_cast<int>(elem / static_cast<size_t>(N));
		const int z = static_cast<int>(elem - static_cast<size_t>(p) * static_cast<size_t>(N));
		if (z >= z0 && z <= z1)
		{
			const int2 pk = d_pencils[p0 + p];
			const int ky = pk.x;
			const int kx = pk.y;
			const int dz = z - z0;
			const size_t yidx = (static_cast<size_t>(dz) * static_cast<size_t>(H) + static_cast<size_t>(kx))
			                  * static_cast<size_t>(N) + static_cast<size_t>(ky);
			d_z1[elem] = d_y1[yidx];
			d_z2[elem] = d_y2[yidx];
		}
		else
		{
			cufftDoubleComplex zero;
			zero.x = 0.0;
			zero.y = 0.0;
			d_z1[elem] = zero;
			d_z2[elem] = zero;
		}
	}
}

// Fused FP64 shared-memory getFSC accumulation for Stage 3 Z pencils (H <= LOCRES_SHMEM_SHELLS = 1025).
__global__ void k_fusedFscAccumShared(
	const cufftDoubleComplex * __restrict__ d_z1,
	const cufftDoubleComplex * __restrict__ d_z2,
	const int2 * __restrict__ d_pencils,
	int p0, int chunk_n,
	int N, int H,
	double * __restrict__ d_fsc_accum) // [3 * H]: num, den1, den2
{
	__shared__ double s_num[LOCRES_SHMEM_SHELLS];
	__shared__ double s_den1[LOCRES_SHMEM_SHELLS];
	__shared__ double s_den2[LOCRES_SHMEM_SHELLS];

	for (int s = threadIdx.x; s < H; s += blockDim.x)
	{
		s_num[s] = 0.0;
		s_den1[s] = 0.0;
		s_den2[s] = 0.0;
	}
	__syncthreads();

	const long long max_r2 = static_cast<long long>(H) * static_cast<long long>(H);
	const size_t total = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int p = static_cast<int>(elem / static_cast<size_t>(N));
		const int kz = static_cast<int>(elem - static_cast<size_t>(p) * static_cast<size_t>(N));
		const int2 pk = d_pencils[p0 + p];
		const int ky = pk.x;
		const int kx = pk.y;
		const long long kp = (kz < H) ? kz : (kz - N);
		const long long ip = (ky < H) ? ky : (ky - N);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(kx) * static_cast<long long>(kx);
		if (r2 < max_r2)
		{
			const int idx = pp_round_pos(sqrt(static_cast<double>(r2)));
			if (idx < H)
			{
				const cufftDoubleComplex c1 = d_z1[elem];
				const cufftDoubleComplex c2 = d_z2[elem];
				pp_atomic_add_double(&s_num[idx],  c1.x * c2.x + c1.y * c2.y);
				pp_atomic_add_double(&s_den1[idx], c1.x * c1.x + c1.y * c1.y);
				pp_atomic_add_double(&s_den2[idx], c2.x * c2.x + c2.y * c2.y);
			}
		}
	}
	__syncthreads();

	for (int s = threadIdx.x; s < H; s += blockDim.x)
	{
		if (s_num[s] != 0.0)
			pp_atomic_add_double(&d_fsc_accum[s], s_num[s]);
		if (s_den1[s] != 0.0)
			pp_atomic_add_double(&d_fsc_accum[H + s], s_den1[s]);
		if (s_den2[s] != 0.0)
			pp_atomic_add_double(&d_fsc_accum[2 * H + s], s_den2[s]);
	}
}

// Global atomic fallback for H > LOCRES_SHMEM_SHELLS (N > 2048).
__global__ void k_fusedFscAccumGlobal(
	const cufftDoubleComplex * __restrict__ d_z1,
	const cufftDoubleComplex * __restrict__ d_z2,
	const int2 * __restrict__ d_pencils,
	int p0, int chunk_n,
	int N, int H,
	double * __restrict__ d_fsc_accum)
{
	const long long max_r2 = static_cast<long long>(H) * static_cast<long long>(H);
	const size_t total = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int p = static_cast<int>(elem / static_cast<size_t>(N));
		const int kz = static_cast<int>(elem - static_cast<size_t>(p) * static_cast<size_t>(N));
		const int2 pk = d_pencils[p0 + p];
		const int ky = pk.x;
		const int kx = pk.y;
		const long long kp = (kz < H) ? kz : (kz - N);
		const long long ip = (ky < H) ? ky : (ky - N);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(kx) * static_cast<long long>(kx);
		if (r2 < max_r2)
		{
			const int idx = pp_round_pos(sqrt(static_cast<double>(r2)));
			if (idx < H)
			{
				const cufftDoubleComplex c1 = d_z1[elem];
				const cufftDoubleComplex c2 = d_z2[elem];
				pp_atomic_add_double(&d_fsc_accum[idx],         c1.x * c2.x + c1.y * c2.y);
				pp_atomic_add_double(&d_fsc_accum[H + idx],     c1.x * c1.x + c1.y * c1.y);
				pp_atomic_add_double(&d_fsc_accum[2 * H + idx], c2.x * c2.x + c2.y * c2.y);
			}
		}
	}
}

// Inverse Stage 1: gather FTsum(kz, ky, kx) with exact fused FSC-weight + raised-cosine lowpass into d_z1[chunk_n, N].
__global__ void k_gatherFilterFTsumToZ(
	const cufftDoubleComplex * __restrict__ d_FTsum,
	const double * __restrict__ d_fsc_w,
	const int2 * __restrict__ d_pencils,
	cufftDoubleComplex * __restrict__ d_z1,
	int p0, int chunk_n,
	int N, int H,
	int ires_max,
	long long r2_cut,
	double edge_low, double edge_high, double edge_width)
{
	const size_t total = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const double inv_N = 1.0 / static_cast<double>(N);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int p = static_cast<int>(elem / static_cast<size_t>(N));
		const int kz = static_cast<int>(elem - static_cast<size_t>(p) * static_cast<size_t>(N));
		const int2 pk = d_pencils[p0 + p];
		const int ky = pk.x;
		const int kx = pk.y;
		const long long kp = (kz < H) ? kz : (kz - N);
		const long long ip = (ky < H) ? ky : (ky - N);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(kx) * static_cast<long long>(kx);

		cufftDoubleComplex out;
		out.x = 0.0;
		out.y = 0.0;
		if (r2 <= r2_cut)
		{
			const double r = sqrt(static_cast<double>(r2));
			const int ires = pp_round_pos(r);
			if (ires <= ires_max)
			{
				double w = d_fsc_w[ires];
				if (w != 0.0)
				{
					const double res = r * inv_N;
					if (res > edge_high)
					{
						w = 0.0;
					}
					else if (res >= edge_low && edge_width > 0.0)
					{
						w *= (0.5 + 0.5 * cos(PP_PI * (res - edge_low) / edge_width));
					}
					if (w != 0.0)
					{
						const size_t fidx = (static_cast<size_t>(kz) * static_cast<size_t>(N) + static_cast<size_t>(ky))
						                  * static_cast<size_t>(H) + static_cast<size_t>(kx);
						const cufftDoubleComplex v = d_FTsum[fidx];
						out.x = v.x * w;
						out.y = v.y * w;
					}
				}
			}
		}
		d_z1[elem] = out;
	}
}

// Scatter inverse Z-FFT outputs at z in [z0..z1] into pre-zeroed d_y1[L_max, H, N].
__global__ void k_scatterZtoY(
	const cufftDoubleComplex * __restrict__ d_z1,
	cufftDoubleComplex * __restrict__ d_y1,
	const int2 * __restrict__ d_pencils,
	int p0, int chunk_n,
	int N, int H, int z0, int Lz)
{
	const size_t total = static_cast<size_t>(chunk_n) * static_cast<size_t>(Lz);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int p = static_cast<int>(idx / static_cast<size_t>(Lz));
		const int dz = static_cast<int>(idx - static_cast<size_t>(p) * static_cast<size_t>(Lz));
		const int2 pk = d_pencils[p0 + p];
		const int ky = pk.x;
		const int kx = pk.y;
		const size_t sidx = static_cast<size_t>(p) * static_cast<size_t>(N) + static_cast<size_t>(z0 + dz);
		const size_t didx = (static_cast<size_t>(dz) * static_cast<size_t>(H) + static_cast<size_t>(kx))
		                  * static_cast<size_t>(N) + static_cast<size_t>(ky);
		d_y1[didx] = d_z1[sidx];
	}
}

// Coalesced 16x16 shared-memory tiled transpose from d_y1[L_max, H, N] (at y in [y0..y1])
// into temporary X-input scratch d_x_freq[L_max * L_max, H] for Stage 3 X CUFFT_Z2D.
__global__ void k_gatherYtoX(
	const cufftDoubleComplex * __restrict__ d_y1,
	cufftDoubleComplex * __restrict__ d_x_freq,
	int N, int H, int Lz, int Ly, int y0)
{
	__shared__ cufftDoubleComplex tile[16][17];
	const int dz = blockIdx.z;
	if (dz >= Lz)
		return;

	const int dy_in = blockIdx.x * 16 + threadIdx.x;
	const int kx_in = blockIdx.y * 16 + threadIdx.y;
	if (dy_in < Ly && kx_in < H)
	{
		const size_t sidx = (static_cast<size_t>(dz) * static_cast<size_t>(H) + static_cast<size_t>(kx_in))
		                  * static_cast<size_t>(N) + static_cast<size_t>(y0 + dy_in);
		tile[threadIdx.y][threadIdx.x] = d_y1[sidx];
	}
	__syncthreads();

	const int kx_out = blockIdx.y * 16 + threadIdx.x;
	const int dy_out = blockIdx.x * 16 + threadIdx.y;
	if (dy_out < Ly && kx_out < H)
	{
		const size_t didx = (static_cast<size_t>(dz) * static_cast<size_t>(Ly) + static_cast<size_t>(dy_out))
		                  * static_cast<size_t>(H) + static_cast<size_t>(kx_out);
		d_x_freq[didx] = tile[threadIdx.x][threadIdx.y];
	}
}

// Extract compact bbox [Lz, Ly, Lx] from d_x_real[Lz * Ly, N] at x in [x0..x1].
// NO 1/N^3 scaling: FTsum already carries 1/N^3 from forward FourierTransformer.
__global__ void k_extractBboxX(
	const double * __restrict__ d_x_real,
	double * __restrict__ d_b_out,
	int N, int Lz, int Ly, int Lx, int x0)
{
	const size_t total = static_cast<size_t>(Lz) * static_cast<size_t>(Ly) * static_cast<size_t>(Lx);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int r = static_cast<int>(idx / static_cast<size_t>(Lx));
		const int dx = static_cast<int>(idx - static_cast<size_t>(r) * static_cast<size_t>(Lx));
		d_b_out[idx] = d_x_real[static_cast<size_t>(r) * static_cast<size_t>(N) + static_cast<size_t>(x0 + dx)];
	}
}

// -------------------- Locres Per-GPU Worker Context --------------------

struct LocresGpuWorker
{
	int dev_id = -1;
	cudaStream_t stream = nullptr;
	cufftHandle plan_x_d2z = 0;
	cufftHandle plan_y_z2z = 0;
	cufftHandle plan_z_z2z = 0;
	cufftHandle plan_x_z2d = 0;
	bool has_x_d2z = false;
	bool has_y_z2z = false;
	bool has_z_z2z = false;
	bool has_x_z2d = false;

	cufftDoubleComplex *d_FTsum = nullptr;
	double *d_sphere_tpl = nullptr;
	int2 *d_pencils = nullptr;
	double *d_b1 = nullptr;
	double *d_b2 = nullptr;
	double *d_b1p = nullptr;
	double *d_b2p = nullptr;
	double *d_b_out = nullptr;
	double *d_x_real = nullptr;
	cufftDoubleComplex *d_x_freq = nullptr;
	cufftDoubleComplex *d_y1 = nullptr;
	cufftDoubleComplex *d_y2 = nullptr;
	cufftDoubleComplex *d_z1 = nullptr;
	cufftDoubleComplex *d_z2 = nullptr;
	double *d_fsc_accum = nullptr;
	double *d_fsc_w = nullptr;
	void *d_work = nullptr;

	// Pinned host staging buffers
	double *h_pin_b1 = nullptr;
	double *h_pin_b2 = nullptr;
	double *h_pin_b1p = nullptr;
	double *h_pin_b2p = nullptr;
	double *h_pin_out = nullptr;
	double *h_pin_fsc_accum = nullptr;

	int N = 0;
	int H = 0;
	int L_max = 0;
	int B_z = 0;

	void destroy()
	{
		if (dev_id < 0)
			return;
		ScopedCudaDeviceGuard dev_guard(true, dev_id);
		if (stream)
			cudaStreamSynchronize(stream);
		else if (has_x_d2z || has_y_z2z || has_z_z2z || has_x_z2d)
			cudaDeviceSynchronize();
		if (has_x_d2z) { cufftDestroy(plan_x_d2z); has_x_d2z = false; }
		if (has_y_z2z) { cufftDestroy(plan_y_z2z); has_y_z2z = false; }
		if (has_z_z2z) { cufftDestroy(plan_z_z2z); has_z_z2z = false; }
		if (has_x_z2d) { cufftDestroy(plan_x_z2d); has_x_z2d = false; }
		if (d_work) { cudaFree(d_work); d_work = nullptr; }
		if (d_fsc_w) { cudaFree(d_fsc_w); d_fsc_w = nullptr; }
		if (d_fsc_accum) { cudaFree(d_fsc_accum); d_fsc_accum = nullptr; }
		if (d_z2) { cudaFree(d_z2); d_z2 = nullptr; }
		if (d_z1) { cudaFree(d_z1); d_z1 = nullptr; }
		if (d_y2) { cudaFree(d_y2); d_y2 = nullptr; }
		if (d_y1) { cudaFree(d_y1); d_y1 = nullptr; }
		if (d_x_freq) { cudaFree(d_x_freq); d_x_freq = nullptr; }
		if (d_x_real) { cudaFree(d_x_real); d_x_real = nullptr; }
		if (d_b_out) { cudaFree(d_b_out); d_b_out = nullptr; }
		if (d_b2p) { cudaFree(d_b2p); d_b2p = nullptr; }
		if (d_b1p) { cudaFree(d_b1p); d_b1p = nullptr; }
		if (d_b2) { cudaFree(d_b2); d_b2 = nullptr; }
		if (d_b1) { cudaFree(d_b1); d_b1 = nullptr; }
		if (d_pencils) { cudaFree(d_pencils); d_pencils = nullptr; }
		if (d_sphere_tpl) { cudaFree(d_sphere_tpl); d_sphere_tpl = nullptr; }
		if (d_FTsum) { cudaFree(d_FTsum); d_FTsum = nullptr; }

		if (h_pin_fsc_accum) { cudaFreeHost(h_pin_fsc_accum); h_pin_fsc_accum = nullptr; }
		if (h_pin_out) { cudaFreeHost(h_pin_out); h_pin_out = nullptr; }
		if (h_pin_b2p) { cudaFreeHost(h_pin_b2p); h_pin_b2p = nullptr; }
		if (h_pin_b1p) { cudaFreeHost(h_pin_b1p); h_pin_b1p = nullptr; }
		if (h_pin_b2) { cudaFreeHost(h_pin_b2); h_pin_b2 = nullptr; }
		if (h_pin_b1) { cudaFreeHost(h_pin_b1); h_pin_b1 = nullptr; }

		if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
		cudaGetLastError();
		dev_id = -1;
	}

	~LocresGpuWorker() { destroy(); }
};

bool initLocresWorker(
	LocresGpuWorker &w,
	int target_dev_id,
	int N,
	int L_max,
	int L_tpl,
	int B_z,
	const std::vector<int2> &h_pencils,
	const Complex *h_FTsum,
	const double *h_sphere_tpl,
	size_t min_free_bytes,
	std::string &fail_reason)
{
	ScopedCudaDeviceGuard dev_guard(true, target_dev_id);
	if (!dev_guard.ok())
	{
		fail_reason = "cudaSetDevice failed on GPU " + std::to_string(target_dev_id);
		return false;
	}

	CudaDeviceSemGuard sem_guard;
	if (!sem_guard.lock(target_dev_id, PP_SEM_MAGIC))
	{
		fail_reason = "Failed to acquire GPU semaphore on GPU " + std::to_string(target_dev_id);
		return false;
	}

	w.dev_id = target_dev_id;
	w.N = N;
	w.H = N / 2 + 1;
	w.L_max = L_max;
	w.B_z = B_z;

	const int H = w.H;
	const long long int L_max_rows = static_cast<long long int>(L_max) * static_cast<long long int>(L_max);
	const long long int y_batch = static_cast<long long int>(L_max) * static_cast<long long int>(H);

	if (cudaStreamCreate(&w.stream) != cudaSuccess)
	{
		fail_reason = "cudaStreamCreate failed";
		w.destroy();
		return false;
	}

	// Build 4 batched 1D FP64 cuFFT plans with manual workspace allocation BEFORE memory check
	long long int n1[1] = { N };
	long long int r_embed[1] = { N };
	long long int c_embed_h[1] = { H };
	long long int c_embed_n[1] = { N };
	size_t ws_x_d2z = 0, ws_y_z2z = 0, ws_z_z2z = 0, ws_x_z2d = 0;

	if (cufftCreate(&w.plan_x_d2z) != CUFFT_SUCCESS) { fail_reason = "cufftCreate(x_d2z) failed"; w.destroy(); return false; }
	w.has_x_d2z = true;
	if (cufftSetAutoAllocation(w.plan_x_d2z, 0) != CUFFT_SUCCESS ||
		cufftMakePlanMany64(w.plan_x_d2z, 1, n1, r_embed, 1, N, c_embed_h, 1, H, CUFFT_D2Z, L_max_rows, &ws_x_d2z) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(x_d2z) failed";
		w.destroy();
		return false;
	}

	if (cufftCreate(&w.plan_y_z2z) != CUFFT_SUCCESS) { fail_reason = "cufftCreate(y_z2z) failed"; w.destroy(); return false; }
	w.has_y_z2z = true;
	if (cufftSetAutoAllocation(w.plan_y_z2z, 0) != CUFFT_SUCCESS ||
		cufftMakePlanMany64(w.plan_y_z2z, 1, n1, c_embed_n, 1, N, c_embed_n, 1, N, CUFFT_Z2Z, y_batch, &ws_y_z2z) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(y_z2z) failed";
		w.destroy();
		return false;
	}

	if (cufftCreate(&w.plan_z_z2z) != CUFFT_SUCCESS) { fail_reason = "cufftCreate(z_z2z) failed"; w.destroy(); return false; }
	w.has_z_z2z = true;
	if (cufftSetAutoAllocation(w.plan_z_z2z, 0) != CUFFT_SUCCESS ||
		cufftMakePlanMany64(w.plan_z_z2z, 1, n1, c_embed_n, 1, N, c_embed_n, 1, N, CUFFT_Z2Z, static_cast<long long int>(B_z), &ws_z_z2z) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(z_z2z) failed";
		w.destroy();
		return false;
	}

	if (cufftCreate(&w.plan_x_z2d) != CUFFT_SUCCESS) { fail_reason = "cufftCreate(x_z2d) failed"; w.destroy(); return false; }
	w.has_x_z2d = true;
	if (cufftSetAutoAllocation(w.plan_x_z2d, 0) != CUFFT_SUCCESS ||
		cufftMakePlanMany64(w.plan_x_z2d, 1, n1, c_embed_h, 1, H, r_embed, 1, N, CUFFT_Z2D, L_max_rows, &ws_x_z2d) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(x_z2d) failed";
		w.destroy();
		return false;
	}

	const size_t ws_max = std::max(std::max(ws_x_d2z, ws_y_z2z), std::max(ws_z_z2z, ws_x_z2d));
	const size_t ftsum_elems = static_cast<size_t>(N) * static_cast<size_t>(N) * static_cast<size_t>(H);
	const size_t ftsum_bytes = ftsum_elems * sizeof(cufftDoubleComplex);
	const size_t tpl_bytes = static_cast<size_t>(L_tpl) * static_cast<size_t>(L_tpl) * static_cast<size_t>(L_tpl) * sizeof(double);
	const size_t pencils_bytes = std::max<size_t>(1, h_pencils.size()) * sizeof(int2);
	const size_t bbox_bytes = static_cast<size_t>(L_max) * static_cast<size_t>(L_max) * static_cast<size_t>(L_max) * sizeof(double);
	const size_t x_real_bytes = static_cast<size_t>(L_max_rows) * static_cast<size_t>(N) * sizeof(double);
	const size_t x_freq_bytes = static_cast<size_t>(L_max_rows) * static_cast<size_t>(H) * sizeof(cufftDoubleComplex);
	const size_t y_bytes = static_cast<size_t>(y_batch) * static_cast<size_t>(N) * sizeof(cufftDoubleComplex);
	const size_t z_bytes = static_cast<size_t>(B_z) * static_cast<size_t>(N) * sizeof(cufftDoubleComplex);
	const size_t accum_bytes = static_cast<size_t>(3 * H) * sizeof(double);
	const size_t fsc_w_bytes = static_cast<size_t>(H) * sizeof(double);

	const size_t total_req = ftsum_bytes + tpl_bytes + pencils_bytes + 5 * bbox_bytes
	                       + x_real_bytes + x_freq_bytes + 2 * y_bytes + 2 * z_bytes
	                       + accum_bytes + fsc_w_bytes + ws_max;

	size_t mem_free = 0, mem_tot = 0;
	const bool vram_ok = (cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess)
	                  && (mem_free > PP_BASE_VRAM_MARGIN)
	                  && ((mem_free - PP_BASE_VRAM_MARGIN) > min_free_bytes)
	                  && ((mem_free - PP_BASE_VRAM_MARGIN - min_free_bytes) > total_req);
	if (!vram_ok)
	{
		fail_reason = "Insufficient GPU memory on GPU " + std::to_string(target_dev_id)
		            + " (need " + std::to_string(total_req >> 20) + " MiB, free " + std::to_string(mem_free >> 20) + " MiB)";
		w.destroy();
		return false;
	}

	if (cudaMalloc(&w.d_FTsum, ftsum_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_sphere_tpl, tpl_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_pencils, pencils_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_b1, bbox_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_b2, bbox_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_b1p, bbox_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_b2p, bbox_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_b_out, bbox_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_x_real, x_real_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_x_freq, x_freq_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_y1, y_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_y2, y_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_z1, z_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_z2, z_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_fsc_accum, accum_bytes) != cudaSuccess ||
		cudaMalloc(&w.d_fsc_w, fsc_w_bytes) != cudaSuccess ||
		(ws_max > 0 && cudaMalloc(&w.d_work, ws_max) != cudaSuccess))
	{
		fail_reason = "cudaMalloc failed on GPU " + std::to_string(target_dev_id);
		w.destroy();
		return false;
	}

	if (cudaMallocHost(&w.h_pin_b1, bbox_bytes) != cudaSuccess ||
		cudaMallocHost(&w.h_pin_b2, bbox_bytes) != cudaSuccess ||
		cudaMallocHost(&w.h_pin_b1p, bbox_bytes) != cudaSuccess ||
		cudaMallocHost(&w.h_pin_b2p, bbox_bytes) != cudaSuccess ||
		cudaMallocHost(&w.h_pin_out, bbox_bytes) != cudaSuccess ||
		cudaMallocHost(&w.h_pin_fsc_accum, accum_bytes) != cudaSuccess)
	{
		fail_reason = "cudaMallocHost failed";
		w.destroy();
		return false;
	}

	if (ws_max > 0)
	{
		if (cufftSetWorkArea(w.plan_x_d2z, w.d_work) != CUFFT_SUCCESS ||
			cufftSetWorkArea(w.plan_y_z2z, w.d_work) != CUFFT_SUCCESS ||
			cufftSetWorkArea(w.plan_z_z2z, w.d_work) != CUFFT_SUCCESS ||
			cufftSetWorkArea(w.plan_x_z2d, w.d_work) != CUFFT_SUCCESS)
		{
			fail_reason = "cufftSetWorkArea failed";
			w.destroy();
			return false;
		}
	}

	if (cufftSetStream(w.plan_x_d2z, w.stream) != CUFFT_SUCCESS ||
		cufftSetStream(w.plan_y_z2z, w.stream) != CUFFT_SUCCESS ||
		cufftSetStream(w.plan_z_z2z, w.stream) != CUFFT_SUCCESS ||
		cufftSetStream(w.plan_x_z2d, w.stream) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftSetStream failed";
		w.destroy();
		return false;
	}

	// Zero scratch arrays once so padded/trailing batch entries never contain uninitialized NaNs
	if (cudaMemsetAsync(w.d_x_real, 0, x_real_bytes, w.stream) != cudaSuccess ||
		cudaMemsetAsync(w.d_x_freq, 0, x_freq_bytes, w.stream) != cudaSuccess ||
		cudaMemsetAsync(w.d_z1, 0, z_bytes, w.stream) != cudaSuccess ||
		cudaMemsetAsync(w.d_z2, 0, z_bytes, w.stream) != cudaSuccess)
	{
		fail_reason = "cudaMemsetAsync failed";
		w.destroy();
		return false;
	}

	// Upload static FTsum, sphere template, and sorted pencil list
	if (sizeof(Complex) == sizeof(cufftDoubleComplex))
	{
		if (cudaMemcpyAsync(w.d_FTsum, h_FTsum, ftsum_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess)
		{
			fail_reason = "cudaMemcpyAsync(FTsum) failed";
			w.destroy();
			return false;
		}
	}
	else
	{
		std::vector<cufftDoubleComplex> tmp_ft(ftsum_elems);
		for (size_t i = 0; i < ftsum_elems; i++)
		{
			tmp_ft[i].x = static_cast<double>(h_FTsum[i].real);
			tmp_ft[i].y = static_cast<double>(h_FTsum[i].imag);
		}
		if (cudaMemcpy(w.d_FTsum, tmp_ft.data(), ftsum_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
		{
			fail_reason = "cudaMemcpy(FTsum fp32->fp64) failed";
			w.destroy();
			return false;
		}
	}

	if (cudaMemcpyAsync(w.d_sphere_tpl, h_sphere_tpl, tpl_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
		(!h_pencils.empty() && cudaMemcpyAsync(w.d_pencils, h_pencils.data(), pencils_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess) ||
		cudaStreamSynchronize(w.stream) != cudaSuccess)
	{
		fail_reason = "Static H2D upload failed on GPU " + std::to_string(target_dev_id);
		w.destroy();
		return false;
	}

	return true;
}

bool runLocresForwardPairGpu(
	LocresGpuWorker &w,
	const double *d_map1,
	const double *d_map2,
	int z0, int z1, int y0, int x0, int x1,
	int Lz, int Ly, int Lx,
	int dz_off, int dy_off, int dx_off,
	int L_tpl,
	double inv_n3,
	int num_fwd_pencils,
	std::vector<RFLOAT> &fsc_out)
{
	const int N = w.N;
	const int H = w.H;
	const int L_max = w.L_max;
	const int L_max_rows = L_max * L_max;
	const size_t y_bytes = static_cast<size_t>(L_max) * static_cast<size_t>(H) * static_cast<size_t>(N) * sizeof(cufftDoubleComplex);
	const int threads = 256;
	const int blocks_x = static_cast<int>(std::min<size_t>((static_cast<size_t>(L_max_rows) * static_cast<size_t>(N) + threads - 1) / threads, 65535ULL));
	const dim3 block_tr(16, 16, 1);
	const dim3 grid_tr((H + 15) / 16, (Ly + 15) / 16, Lz);

	// Map 1: Stage 1 (X D2Z) -> Tiled transpose to d_y1[L_max, H, N] -> Stage 2 (Y Z2Z)
	k_padMaskBboxX<<<blocks_x, threads, 0, w.stream>>>(
		d_map1, w.d_sphere_tpl, w.d_x_real, N, L_max_rows, Lz, Ly, Lx, x0, x1, dz_off, dy_off, dx_off, L_tpl, inv_n3);
	if (cudaGetLastError() != cudaSuccess) return false;
	if (cufftExecD2Z(w.plan_x_d2z, w.d_x_real, w.d_x_freq) != CUFFT_SUCCESS) return false;
	if (cudaMemsetAsync(w.d_y1, 0, y_bytes, w.stream) != cudaSuccess) return false;
	k_scatterXtoY<<<grid_tr, block_tr, 0, w.stream>>>(w.d_x_freq, w.d_y1, N, H, Lz, Ly, y0);
	if (cudaGetLastError() != cudaSuccess) return false;
	if (cufftExecZ2Z(w.plan_y_z2z, w.d_y1, w.d_y1, CUFFT_FORWARD) != CUFFT_SUCCESS) return false;

	// Map 2: Stage 1 (X D2Z) -> Tiled transpose to d_y2[L_max, H, N] -> Stage 2 (Y Z2Z)
	k_padMaskBboxX<<<blocks_x, threads, 0, w.stream>>>(
		d_map2, w.d_sphere_tpl, w.d_x_real, N, L_max_rows, Lz, Ly, Lx, x0, x1, dz_off, dy_off, dx_off, L_tpl, inv_n3);
	if (cudaGetLastError() != cudaSuccess) return false;
	if (cufftExecD2Z(w.plan_x_d2z, w.d_x_real, w.d_x_freq) != CUFFT_SUCCESS) return false;
	if (cudaMemsetAsync(w.d_y2, 0, y_bytes, w.stream) != cudaSuccess) return false;
	k_scatterXtoY<<<grid_tr, block_tr, 0, w.stream>>>(w.d_x_freq, w.d_y2, N, H, Lz, Ly, y0);
	if (cudaGetLastError() != cudaSuccess) return false;
	if (cufftExecZ2Z(w.plan_y_z2z, w.d_y2, w.d_y2, CUFFT_FORWARD) != CUFFT_SUCCESS) return false;

	// Stage 3: Chunked Z CUFFT_Z2Z + Fused FP64 Shared-Mem getFSC
	const size_t accum_bytes = static_cast<size_t>(3 * H) * sizeof(double);
	if (cudaMemsetAsync(w.d_fsc_accum, 0, accum_bytes, w.stream) != cudaSuccess) return false;

	for (int p0 = 0; p0 < num_fwd_pencils; p0 += w.B_z)
	{
		const int chunk_n = std::min(w.B_z, num_fwd_pencils - p0);
		const size_t chunk_elems = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
		const int blocks_g = static_cast<int>(std::min<size_t>((chunk_elems + threads - 1) / threads, 65535ULL));

		k_gatherYtoZPair<<<blocks_g, threads, 0, w.stream>>>(
			w.d_y1, w.d_y2, w.d_z1, w.d_z2, w.d_pencils, p0, chunk_n, N, H, z0, z1);
		if (cudaGetLastError() != cudaSuccess) return false;

		if (cufftExecZ2Z(w.plan_z_z2z, w.d_z1, w.d_z1, CUFFT_FORWARD) != CUFFT_SUCCESS) return false;
		if (cufftExecZ2Z(w.plan_z_z2z, w.d_z2, w.d_z2, CUFFT_FORWARD) != CUFFT_SUCCESS) return false;

		if (H <= LOCRES_SHMEM_SHELLS)
		{
			const int blocks_fsc = static_cast<int>(std::min<size_t>((chunk_elems + threads - 1) / threads, 256ULL));
			k_fusedFscAccumShared<<<blocks_fsc, threads, 0, w.stream>>>(
				w.d_z1, w.d_z2, w.d_pencils, p0, chunk_n, N, H, w.d_fsc_accum);
		}
		else
		{
			k_fusedFscAccumGlobal<<<blocks_g, threads, 0, w.stream>>>(
				w.d_z1, w.d_z2, w.d_pencils, p0, chunk_n, N, H, w.d_fsc_accum);
		}
		if (cudaGetLastError() != cudaSuccess) return false;
	}

	if (cudaMemcpyAsync(w.h_pin_fsc_accum, w.d_fsc_accum, accum_bytes, cudaMemcpyDeviceToHost, w.stream) != cudaSuccess ||
		cudaStreamSynchronize(w.stream) != cudaSuccess)
		return false;

	fsc_out.resize(static_cast<size_t>(H));
	const double *num = w.h_pin_fsc_accum;
	const double *den1 = w.h_pin_fsc_accum + H;
	const double *den2 = w.h_pin_fsc_accum + 2 * H;
	for (int s = 0; s < H; s++)
	{
		fsc_out[static_cast<size_t>(s)] = static_cast<RFLOAT>(num[s] / std::sqrt(den1[s] * den2[s]));
	}
	return true;
}

bool runLocresInverseGpu(
	LocresGpuWorker &w,
	const std::vector<double> &fsc_w,
	int ires_max,
	long long r2_cut,
	double edge_low, double edge_high, double edge_width,
	int num_inv_pencils,
	int z0, int y0, int x0,
	int Lz, int Ly, int Lx)
{
	const int N = w.N;
	const int H = w.H;
	const int L_max = w.L_max;
	const int L_max_rows = L_max * L_max;
	const size_t y_bytes = static_cast<size_t>(L_max) * static_cast<size_t>(H) * static_cast<size_t>(N) * sizeof(cufftDoubleComplex);
	const int threads = 256;

	if (cudaMemcpyAsync(w.d_fsc_w, fsc_w.data(), static_cast<size_t>(ires_max + 1) * sizeof(double), cudaMemcpyHostToDevice, w.stream) != cudaSuccess)
		return false;
	if (cudaMemsetAsync(w.d_y1, 0, y_bytes, w.stream) != cudaSuccess)
		return false;

	// Inverse Stage 1: Fused filter on FTsum -> chunked 1D Z CUFFT_INVERSE -> scatter z in [z0..z1] into d_y1
	for (int p0 = 0; p0 < num_inv_pencils; p0 += w.B_z)
	{
		const int chunk_n = std::min(w.B_z, num_inv_pencils - p0);
		const size_t chunk_elems = static_cast<size_t>(chunk_n) * static_cast<size_t>(N);
		const int blocks_z = static_cast<int>(std::min<size_t>((chunk_elems + threads - 1) / threads, 65535ULL));

		k_gatherFilterFTsumToZ<<<blocks_z, threads, 0, w.stream>>>(
			w.d_FTsum, w.d_fsc_w, w.d_pencils, w.d_z1, p0, chunk_n, N, H, ires_max, r2_cut, edge_low, edge_high, edge_width);
		if (cudaGetLastError() != cudaSuccess) return false;

		if (cufftExecZ2Z(w.plan_z_z2z, w.d_z1, w.d_z1, CUFFT_INVERSE) != CUFFT_SUCCESS) return false;

		const size_t sc_elems = static_cast<size_t>(chunk_n) * static_cast<size_t>(Lz);
		const int blocks_sc = static_cast<int>(std::min<size_t>((sc_elems + threads - 1) / threads, 65535ULL));
		k_scatterZtoY<<<blocks_sc, threads, 0, w.stream>>>(
			w.d_z1, w.d_y1, w.d_pencils, p0, chunk_n, N, H, z0, Lz);
		if (cudaGetLastError() != cudaSuccess) return false;
	}

	// Inverse Stage 2: 1D Y CUFFT_INVERSE (100% coalesced batch = L_max * H)
	if (cufftExecZ2Z(w.plan_y_z2z, w.d_y1, w.d_y1, CUFFT_INVERSE) != CUFFT_SUCCESS) return false;

	// Inverse Stage 3: Tiled gather y in [y0..y1] into temporary X scratch d_x_freq -> 1D X CUFFT_Z2D (NO 1/N^3!) -> extract bbox
	const int active_rows = Lz * Ly;
	if (active_rows < L_max_rows)
	{
		const size_t tail_bytes = static_cast<size_t>(L_max_rows - active_rows) * static_cast<size_t>(H) * sizeof(cufftDoubleComplex);
		if (cudaMemsetAsync(w.d_x_freq + static_cast<size_t>(active_rows) * static_cast<size_t>(H), 0, tail_bytes, w.stream) != cudaSuccess)
			return false;
	}
	const dim3 block_tr(16, 16, 1);
	const dim3 grid_tr((Ly + 15) / 16, (H + 15) / 16, Lz);
	k_gatherYtoX<<<grid_tr, block_tr, 0, w.stream>>>(w.d_y1, w.d_x_freq, N, H, Lz, Ly, y0);
	if (cudaGetLastError() != cudaSuccess) return false;

	if (cufftExecZ2D(w.plan_x_z2d, w.d_x_freq, w.d_x_real) != CUFFT_SUCCESS) return false;

	const size_t bb_elems = static_cast<size_t>(Lz) * static_cast<size_t>(Ly) * static_cast<size_t>(Lx);
	const int blocks_bb = static_cast<int>(std::min<size_t>((bb_elems + threads - 1) / threads, 65535ULL));
	k_extractBboxX<<<blocks_bb, threads, 0, w.stream>>>(w.d_x_real, w.d_b_out, N, Lz, Ly, Lx, x0);
	if (cudaGetLastError() != cudaSuccess) return false;

	if (cudaMemcpyAsync(w.h_pin_out, w.d_b_out, bb_elems * sizeof(double), cudaMemcpyDeviceToHost, w.stream) != cudaSuccess ||
		cudaStreamSynchronize(w.stream) != cudaSuccess)
		return false;

	return true;
}

// -------------------- Standard Postprocessing 3D Kernels (Exact FP64) --------------------

__global__ void k_scaleComplex(cufftDoubleComplex * __restrict__ d_FT, size_t total, double scale)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		cufftDoubleComplex v = d_FT[idx];
		v.x *= scale;
		v.y *= scale;
		d_FT[idx] = v;
	}
}

__global__ void k_averageComplexInPlace(
	cufftDoubleComplex * __restrict__ d_FT1,
	const cufftDoubleComplex * __restrict__ d_FT2,
	size_t total)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const cufftDoubleComplex a = d_FT1[idx];
		const cufftDoubleComplex b = d_FT2[idx];
		cufftDoubleComplex s;
		s.x = 0.5 * (a.x + b.x);
		s.y = 0.5 * (a.y + b.y);
		d_FT1[idx] = s;
	}
}

__global__ void k_multiplyPitchedMask3D(
	double * __restrict__ d_real_pitched,
	const double * __restrict__ d_mask,
	int Z, int Y, int X, int real_pitch)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(X);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const size_t row = idx / static_cast<size_t>(X);
		const size_t j = idx - row * static_cast<size_t>(X);
		d_real_pitched[row * static_cast<size_t>(real_pitch) + j] *= d_mask[idx];
	}
}

__global__ void k_getFSC3DShared(
	const cufftDoubleComplex * __restrict__ d_FT1,
	const cufftDoubleComplex * __restrict__ d_FT2,
	int Z, int Y, int H,
	double * __restrict__ d_fsc_accum)
{
	__shared__ double s_num[LOCRES_SHMEM_SHELLS];
	__shared__ double s_den1[LOCRES_SHMEM_SHELLS];
	__shared__ double s_den2[LOCRES_SHMEM_SHELLS];

	for (int s = threadIdx.x; s < H; s += blockDim.x)
	{
		s_num[s] = 0.0;
		s_den1[s] = 0.0;
		s_den2[s] = 0.0;
	}
	__syncthreads();

	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const long long max_r2 = static_cast<long long>(H) * static_cast<long long>(H);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		if (r2 < max_r2)
		{
			const int idx = pp_round_pos(sqrt(static_cast<double>(r2)));
			if (idx < H)
			{
				const cufftDoubleComplex c1 = d_FT1[elem];
				const cufftDoubleComplex c2 = d_FT2[elem];
				pp_atomic_add_double(&s_num[idx],  c1.x * c2.x + c1.y * c2.y);
				pp_atomic_add_double(&s_den1[idx], c1.x * c1.x + c1.y * c1.y);
				pp_atomic_add_double(&s_den2[idx], c2.x * c2.x + c2.y * c2.y);
			}
		}
	}
	__syncthreads();

	for (int s = threadIdx.x; s < H; s += blockDim.x)
	{
		if (s_num[s] != 0.0)
			pp_atomic_add_double(&d_fsc_accum[s], s_num[s]);
		if (s_den1[s] != 0.0)
			pp_atomic_add_double(&d_fsc_accum[H + s], s_den1[s]);
		if (s_den2[s] != 0.0)
			pp_atomic_add_double(&d_fsc_accum[2 * H + s], s_den2[s]);
	}
}

__global__ void k_getFSC3DGlobal(
	const cufftDoubleComplex * __restrict__ d_FT1,
	const cufftDoubleComplex * __restrict__ d_FT2,
	int Z, int Y, int H,
	double * __restrict__ d_fsc_accum)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const long long max_r2 = static_cast<long long>(H) * static_cast<long long>(H);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		if (r2 < max_r2)
		{
			const int idx = pp_round_pos(sqrt(static_cast<double>(r2)));
			if (idx < H)
			{
				const cufftDoubleComplex c1 = d_FT1[elem];
				const cufftDoubleComplex c2 = d_FT2[elem];
				pp_atomic_add_double(&d_fsc_accum[idx],         c1.x * c2.x + c1.y * c2.y);
				pp_atomic_add_double(&d_fsc_accum[H + idx],     c1.x * c1.x + c1.y * c1.y);
				pp_atomic_add_double(&d_fsc_accum[2 * H + idx], c2.x * c2.x + c2.y * c2.y);
			}
		}
	}
}

__global__ void k_makeGuinier3DShared(
	const cufftDoubleComplex * __restrict__ d_FT,
	int Z, int Y, int H,
	double * __restrict__ d_lnF,
	unsigned long long * __restrict__ d_cnt)
{
	__shared__ double s_lnF[LOCRES_SHMEM_SHELLS];
	__shared__ unsigned long long s_cnt[LOCRES_SHMEM_SHELLS];

	for (int s = threadIdx.x; s < H; s += blockDim.x)
	{
		s_lnF[s] = 0.0;
		s_cnt[s] = 0ULL;
	}
	__syncthreads();

	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const long long max_r2 = static_cast<long long>(H) * static_cast<long long>(H);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		if (r2 < max_r2)
		{
			const int idx = pp_round_pos(sqrt(static_cast<double>(r2)));
			if (idx < H)
			{
				const cufftDoubleComplex c = d_FT[elem];
				pp_atomic_add_double(&s_lnF[idx], sqrt(c.x * c.x + c.y * c.y));
				atomicAdd(&s_cnt[idx], 1ULL);
			}
		}
	}
	__syncthreads();

	for (int s = threadIdx.x; s < H; s += blockDim.x)
	{
		if (s_lnF[s] != 0.0)
			pp_atomic_add_double(&d_lnF[s], s_lnF[s]);
		if (s_cnt[s] != 0ULL)
			atomicAdd(&d_cnt[s], s_cnt[s]);
	}
}

__global__ void k_makeGuinier3DGlobal(
	const cufftDoubleComplex * __restrict__ d_FT,
	int Z, int Y, int H,
	double * __restrict__ d_lnF,
	unsigned long long * __restrict__ d_cnt)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const long long max_r2 = static_cast<long long>(H) * static_cast<long long>(H);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		if (r2 < max_r2)
		{
			const int idx = pp_round_pos(sqrt(static_cast<double>(r2)));
			if (idx < H)
			{
				const cufftDoubleComplex c = d_FT[elem];
				pp_atomic_add_double(&d_lnF[idx], sqrt(c.x * c.x + c.y * c.y));
				atomicAdd(&d_cnt[idx], 1ULL);
			}
		}
	}
}

__global__ void k_divideByMtf3D(
	cufftDoubleComplex * __restrict__ d_FT,
	int Z, int Y, int H,
	const double * __restrict__ d_mtf_resol,
	const double * __restrict__ d_mtf_value,
	int n_mtf,
	double res_per_elem,
	double xsize_ang,
	double nyq)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		const double res = sqrt(static_cast<double>(r2)) / xsize_ang;
		if (res < nyq)
		{
			const int i_0 = pp_floor_pos(res / res_per_elem);
			double mtf;
			if (i_0 >= n_mtf - 1)
				mtf = d_mtf_value[n_mtf - 1];
			else if (i_0 <= 0)
				mtf = d_mtf_value[0];
			else
			{
				const double x_0 = d_mtf_resol[i_0];
				const double y_0 = d_mtf_value[i_0];
				const double x_1 = d_mtf_resol[i_0 + 1];
				const double y_1 = d_mtf_value[i_0 + 1];
				mtf = y_0 + (y_1 - y_0) * (res - x_0) / (x_1 - x_0);
			}
			cufftDoubleComplex v = d_FT[elem];
			v.x /= mtf;
			v.y /= mtf;
			d_FT[elem] = v;
		}
	}
}

__global__ void k_applyFscWeighting3D(
	cufftDoubleComplex * __restrict__ d_FT,
	int Z, int Y, int H,
	const double * __restrict__ d_fsc_w,
	int ires_max,
	long long r2_max)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);

		if (r2 <= r2_max)
		{
			const int ires = pp_round_pos(sqrt(static_cast<double>(r2)));
			const double w = (ires <= ires_max) ? d_fsc_w[ires] : 0.0;
			cufftDoubleComplex v = d_FT[elem];
			v.x *= w;
			v.y *= w;
			d_FT[elem] = v;
		}
		else
		{
			cufftDoubleComplex z;
			z.x = 0.0;
			z.y = 0.0;
			d_FT[elem] = z;
		}
	}
}

__global__ void k_applyBFactor3D(
	cufftDoubleComplex * __restrict__ d_FT,
	int Z, int Y, int H,
	double ori_ang,
	double nyq,
	double neg_bf_4)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		const double res = sqrt(static_cast<double>(r2)) / ori_ang;
		if (res <= nyq)
		{
			const double w = exp(neg_bf_4 * res * res);
			cufftDoubleComplex v = d_FT[elem];
			v.x *= w;
			v.y *= w;
			d_FT[elem] = v;
		}
		else
		{
			cufftDoubleComplex z;
			z.x = 0.0;
			z.y = 0.0;
			d_FT[elem] = z;
		}
	}
}

__global__ void k_lowPassFilter3D(
	cufftDoubleComplex * __restrict__ d_FT,
	int Z, int Y, int H,
	int ori_size,
	double edge_low, double edge_high, double edge_width)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t xy = static_cast<size_t>(Y) * static_cast<size_t>(H);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t elem = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; elem < total; elem += stride)
	{
		const int k = static_cast<int>(elem / xy);
		const size_t rem = elem - static_cast<size_t>(k) * xy;
		const int i = static_cast<int>(rem / static_cast<size_t>(H));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(H));
		const long long kp = (k < H) ? k : (k - Z);
		const long long ip = (i < H) ? i : (i - Y);
		const long long r2 = kp * kp + ip * ip + static_cast<long long>(j) * static_cast<long long>(j);
		const double res = sqrt(static_cast<double>(r2)) / static_cast<double>(ori_size);
		if (res < edge_low)
		{
			continue;
		}
		else if (res > edge_high)
		{
			cufftDoubleComplex z;
			z.x = 0.0;
			z.y = 0.0;
			d_FT[elem] = z;
		}
		else if (edge_width > 0.0)
		{
			const double w = 0.5 + 0.5 * cos(PP_PI * (res - edge_low) / edge_width);
			cufftDoubleComplex v = d_FT[elem];
			v.x *= w;
			v.y *= w;
			d_FT[elem] = v;
		}
	}
}

void buildGuinierPointsFromShells(
	const std::vector<double> &lnF,
	const std::vector<unsigned long long> &cnt,
	int box_x,
	double angpix,
	double fit_minres,
	double fit_maxres,
	std::vector<fit_point2D> &guinier)
{
	guinier.clear();
	const RFLOAT xsize = static_cast<RFLOAT>(box_x);
	const RFLOAT apix = static_cast<RFLOAT>(angpix);
	const RFLOAT fmin = static_cast<RFLOAT>(fit_minres);
	const RFLOAT fmax = static_cast<RFLOAT>(fit_maxres);

	for (size_t i = 0; i < cnt.size(); i++)
	{
		const RFLOAT res = (xsize * apix) / static_cast<RFLOAT>(i);
		if (res >= apix * static_cast<RFLOAT>(2.0))
		{
			fit_point2D pt;
			pt.x = static_cast<RFLOAT>(1.0) / (res * res);
			if (lnF[i] > 0.0)
			{
				pt.y = static_cast<RFLOAT>(std::log(lnF[i] / static_cast<double>(cnt[i])));
				pt.w = (res <= fmin && res >= fmax) ? static_cast<RFLOAT>(1.0) : static_cast<RFLOAT>(0.0);
			}
			else
			{
				pt.y = static_cast<RFLOAT>(-99.0);
				pt.w = static_cast<RFLOAT>(0.0);
			}
			guinier.push_back(pt);
		}
	}
}

} // anonymous namespace

// ==================== Public API: cudaPostprocessRunLocres ====================

bool cudaPostprocessRunLocres(
	const CudaLocresConfig &cfg,
	const RFLOAT *h_I1,
	const RFLOAT *h_I2,
	const RFLOAT *h_I1p,
	const RFLOAT *h_I2p,
	const Complex *h_FTsum,
	const RFLOAT *h_fsc_unmasked,
	const double *h_sphere_tpl,
	int R_out,
	const std::vector<CudaLocresPoint> &my_points,
	std::vector<uint8_t> &point_done,
	const CudaLocresPointDoneFn &on_point_done,
	const CudaLocresAbortCheckFn &should_abort,
	bool &aborted_out,
	std::string &fail_reason)
{
	aborted_out = false;
	fail_reason.clear();
	(void)h_fsc_unmasked;

	if (my_points.empty())
		return true;

	if (cfg.N <= 0 || R_out < 0 || !h_I1 || !h_I2 || !h_I1p || !h_I2p || !h_FTsum || !h_sphere_tpl)
	{
		fail_reason = "Invalid arguments to cudaPostprocessRunLocres";
		return false;
	}

	std::vector<int> raw_devs;
	if (!cudaResolveGpuDevices(cfg.gpu_ids, raw_devs) || raw_devs.empty())
	{
		fail_reason = "No usable CUDA devices found for --gpu";
		return false;
	}

	// Select worker GPU(s):
	// - MPI mode (mpi_size > 1): 1 GPU per rank via rank % raw_devs.size()
	// - Standalone mode (mpi_size <= 1): deduplicate raw_devs (--gpu 0:0 safe!)
	std::vector<int> worker_devs;
	if (cfg.mpi_size > 1)
	{
		const int my_dev = raw_devs[static_cast<size_t>(std::max(0, cfg.rank)) % raw_devs.size()];
		worker_devs.push_back(my_dev);
	}
	else
	{
		for (int d : raw_devs)
		{
			if (std::find(worker_devs.begin(), worker_devs.end(), d) == worker_devs.end())
				worker_devs.push_back(d);
		}
		if (worker_devs.size() > my_points.size())
			worker_devs.resize(my_points.size());
	}

	const int N = cfg.N;
	const int H = N / 2 + 1;
	const int L_tpl = 2 * R_out + 1;
	const int L_max = std::min(N, L_tpl);
	const double inv_n3 = 1.0 / (static_cast<double>(N) * static_cast<double>(N) * static_cast<double>(N));

	// Precompute active (ky, kx) pencils inside Nyquist disk ip^2 + kx^2 < H^2,
	// sorted by ascending ip^2 + kx^2 so inverse active pencils are a contiguous O(log N^2) prefix!
	struct PencilEntry { int ky; int kx; long long d2; };
	std::vector<PencilEntry> pencil_entries;
	pencil_entries.reserve(static_cast<size_t>(N) * static_cast<size_t>(H));
	const long long H2 = static_cast<long long>(H) * static_cast<long long>(H);
	for (int ky = 0; ky < N; ky++)
	{
		const long long ip = (ky < H) ? ky : (ky - N);
		const long long ip2 = ip * ip;
		if (ip2 >= H2) continue;
		for (int kx = 0; kx < H; kx++)
		{
			const long long d2 = ip2 + static_cast<long long>(kx) * static_cast<long long>(kx);
			if (d2 >= H2) break;
			pencil_entries.push_back({ky, kx, d2});
		}
	}
	std::sort(pencil_entries.begin(), pencil_entries.end(),
		[](const PencilEntry &a, const PencilEntry &b) {
			if (a.d2 != b.d2) return a.d2 < b.d2;
			if (a.kx != b.kx) return a.kx < b.kx;
			return a.ky < b.ky;
		});

	const int num_fwd_pencils = static_cast<int>(pencil_entries.size());
	const int B_z = std::min(LOCRES_MAX_BZ, std::max(1, num_fwd_pencils));
	std::vector<int2> h_pencils(pencil_entries.size());
	std::vector<long long> h_pencil_d2(pencil_entries.size());
	for (size_t i = 0; i < pencil_entries.size(); i++)
	{
		h_pencils[i] = make_int2(pencil_entries[i].ky, pencil_entries[i].kx);
		h_pencil_d2[i] = pencil_entries[i].d2;
	}
	pencil_entries.clear();

	// Initialize per-GPU workers up front (drops any GPU that fails OOM/init; fallback if 0 succeed)
	std::vector<LocresGpuWorker> workers(worker_devs.size());
	std::vector<int> active_worker_indices;
	std::string last_init_err;
	for (size_t wi = 0; wi < worker_devs.size(); wi++)
	{
		std::string err;
		if (initLocresWorker(workers[wi], worker_devs[wi], N, L_max, L_tpl, B_z,
		                     h_pencils, h_FTsum, h_sphere_tpl, cfg.min_free_bytes, err))
		{
			active_worker_indices.push_back(static_cast<int>(wi));
		}
		else
		{
			last_init_err = err;
		}
	}

	if (active_worker_indices.empty())
	{
		fail_reason = last_init_err.empty() ? "All GPU workers failed to initialize" : last_init_err;
		return false;
	}

	if (point_done.size() != my_points.size())
		point_done.assign(my_points.size(), 0);

	std::atomic<size_t> next_idx(0);
	std::atomic<bool> abort_requested(false);
	std::atomic<bool> runtime_failed(false);
	std::mutex host_mutex;
	std::string runtime_err;
	size_t processed_count = 0;

	const size_t N_sz = static_cast<size_t>(N);
	const size_t NN_sz = N_sz * N_sz;

	auto workerLoop = [&](int wi)
	{
		LocresGpuWorker &w = workers[static_cast<size_t>(wi)];
		ScopedCudaDeviceGuard dev_guard(true, w.dev_id);
		if (!dev_guard.ok())
		{
			runtime_failed.store(true);
			return;
		}

		std::vector<double> fsc_w(static_cast<size_t>(H), 0.0);

		while (!abort_requested.load(std::memory_order_relaxed))
		{
			const size_t local_idx = next_idx.fetch_add(1, std::memory_order_relaxed);
			if (local_idx >= my_points.size())
				break;
			if (point_done[local_idx])
				continue;

			const CudaLocresPoint &pt = my_points[local_idx];

			// Preserve stock center mapping: raisedCosineMask(..., kk, ii, jj) -> cx=kk, cy=ii, cz=jj
			const int cz = static_cast<int>(pt.jj) - cfg.zinit;
			const int cy = static_cast<int>(pt.ii) - cfg.yinit;
			const int cx = static_cast<int>(pt.kk) - cfg.xinit;

			const int z0 = std::max(0, cz - R_out);
			const int z1 = std::min(N - 1, cz + R_out);
			const int y0 = std::max(0, cy - R_out);
			const int y1 = std::min(N - 1, cy + R_out);
			const int x0 = std::max(0, cx - R_out);
			const int x1 = std::min(N - 1, cx + R_out);

			const int Lz = z1 - z0 + 1;
			const int Ly = y1 - y0 + 1;
			const int Lx = x1 - x0 + 1;
			if (Lz <= 0 || Ly <= 0 || Lx <= 0)
			{
				CudaLocresPointResult empty_res;
				empty_res.kk = pt.kk;
				empty_res.ii = pt.ii;
				empty_res.jj = pt.jj;
				empty_res.global_nn = pt.global_nn;
				empty_res.local_resol = std::min<float>(static_cast<float>(cfg.locres_minres), 999.f);
				std::lock_guard<std::mutex> lk(host_mutex);
				if (cfg.rank == 0 && on_point_done)
					on_point_done(local_idx, nullptr, 0, 0, 0, 0, 0, 0, empty_res);
				point_done[local_idx] = 1;
				continue;
			}

			const int dz_off = (z0 - cz) + R_out;
			const int dy_off = (y0 - cy) + R_out;
			const int dx_off = (x0 - cx) + R_out;

			// Stage compact [Lz, Ly, Lx] bboxes into pinned host buffers BEFORE acquiring GPU semaphore
			for (int dz = 0; dz < Lz; dz++)
			{
				const size_t z_base = static_cast<size_t>(z0 + dz) * NN_sz;
				for (int dy = 0; dy < Ly; dy++)
				{
					const size_t src_off = z_base + static_cast<size_t>(y0 + dy) * N_sz + static_cast<size_t>(x0);
					const size_t dst_off = (static_cast<size_t>(dz) * static_cast<size_t>(Ly) + static_cast<size_t>(dy)) * static_cast<size_t>(Lx);
					if (sizeof(RFLOAT) == sizeof(double))
					{
						std::memcpy(w.h_pin_b1 + dst_off,  h_I1  + src_off, static_cast<size_t>(Lx) * sizeof(double));
						std::memcpy(w.h_pin_b2 + dst_off,  h_I2  + src_off, static_cast<size_t>(Lx) * sizeof(double));
						std::memcpy(w.h_pin_b1p + dst_off, h_I1p + src_off, static_cast<size_t>(Lx) * sizeof(double));
						std::memcpy(w.h_pin_b2p + dst_off, h_I2p + src_off, static_cast<size_t>(Lx) * sizeof(double));
					}
					else
					{
						for (int dx = 0; dx < Lx; dx++)
						{
							w.h_pin_b1[dst_off + dx]  = static_cast<double>(h_I1[src_off + dx]);
							w.h_pin_b2[dst_off + dx]  = static_cast<double>(h_I2[src_off + dx]);
							w.h_pin_b1p[dst_off + dx] = static_cast<double>(h_I1p[src_off + dx]);
							w.h_pin_b2p[dst_off + dx] = static_cast<double>(h_I2p[src_off + dx]);
						}
					}
				}
			}

			CudaLocresPointResult res;
			res.kk = pt.kk;
			res.ii = pt.ii;
			res.jj = pt.jj;
			res.global_nn = pt.global_nn;
			long long r2_cut = -1;
			bool ok = true;

			{
				// Acquire PCI-bus-ID semaphore per sampling point so MPI ranks share a GPU cleanly
				CudaDeviceSemGuard sem_guard;
				if (!sem_guard.lock(w.dev_id, PP_SEM_MAGIC))
				{
					ok = false;
				}
				else
				{
					const size_t bb_bytes = static_cast<size_t>(Lz) * static_cast<size_t>(Ly) * static_cast<size_t>(Lx) * sizeof(double);
					if (cudaMemcpyAsync(w.d_b1,  w.h_pin_b1,  bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
						cudaMemcpyAsync(w.d_b2,  w.h_pin_b2,  bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
						cudaMemcpyAsync(w.d_b1p, w.h_pin_b1p, bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess ||
						cudaMemcpyAsync(w.d_b2p, w.h_pin_b2p, bb_bytes, cudaMemcpyHostToDevice, w.stream) != cudaSuccess)
					{
						ok = false;
					}

					if (ok)
					{
						ok = runLocresForwardPairGpu(
							w, w.d_b1, w.d_b2, z0, z1, y0, x0, x1, Lz, Ly, Lx,
							dz_off, dy_off, dx_off, L_tpl, inv_n3, num_fwd_pencils, res.fsc_masked);
					}
					if (ok)
					{
						ok = runLocresForwardPairGpu(
							w, w.d_b1p, w.d_b2p, z0, z1, y0, x0, x1, Lz, Ly, Lx,
							dz_off, dy_off, dx_off, L_tpl, inv_n3, num_fwd_pencils, res.fsc_random_masked);
					}

					if (ok)
					{
						// Exact calculateFSCtrue
						if (H > 0)
						{
							if (res.fsc_masked[0] <= static_cast<RFLOAT>(0.0))
								res.fsc_masked[0] = static_cast<RFLOAT>(1.0);
							if (res.fsc_random_masked[0] <= static_cast<RFLOAT>(0.0))
								res.fsc_random_masked[0] = static_cast<RFLOAT>(1.0);
						}
						res.fsc_true.resize(static_cast<size_t>(H));
						for (int i = 0; i < H; i++)
						{
							if (i < cfg.randomize_at + 2)
							{
								res.fsc_true[static_cast<size_t>(i)] = res.fsc_masked[static_cast<size_t>(i)];
							}
							else
							{
								const RFLOAT fsct = res.fsc_masked[static_cast<size_t>(i)];
								const RFLOAT fscn = res.fsc_random_masked[static_cast<size_t>(i)];
								res.fsc_true[static_cast<size_t>(i)] = (fsct - fscn) / (static_cast<RFLOAT>(1.0) - fscn);
							}
						}

						// Exact local_resol (float matching stock postprocessing.cpp:1121-1129)
						float local_resol = 999.f;
						for (int i = 0; i < H; i++)
						{
							if (res.fsc_true[static_cast<size_t>(i)] < static_cast<RFLOAT>(0.143))
								break;
							local_resol = (i > 0)
								? static_cast<float>(static_cast<RFLOAT>(N) * static_cast<RFLOAT>(cfg.angpix) / static_cast<RFLOAT>(i))
								: 999.f;
						}
						local_resol = std::min<float>(static_cast<float>(cfg.locres_minres), local_resol);
						res.local_resol = local_resol;

						// Exact applyFscWeighting + lowPassFilterMap parameters & combined r2_cut
						int ires_max = 0;
						for (int i = 0; i < H; i++)
						{
							if (res.fsc_true[static_cast<size_t>(i)] < static_cast<RFLOAT>(0.0001))
								break;
							ires_max = i;
						}
						for (int i = 0; i <= ires_max; i++)
						{
							const double fsc = static_cast<double>(res.fsc_true[static_cast<size_t>(i)]);
							fsc_w[static_cast<size_t>(i)] = (fsc > 0.0) ? std::sqrt((2.0 * fsc) / (1.0 + fsc)) : 0.0;
						}
						const long long r2_fsc_max = static_cast<long long>(ires_max) * static_cast<long long>(ires_max) + static_cast<long long>(ires_max);

						const int ires_filter = ROUND((static_cast<double>(N) * cfg.angpix) / static_cast<double>(local_resol));
						const int edge_half = cfg.filter_edge_width / 2;
						const double edge_low = std::max(0.0, static_cast<double>(ires_filter - edge_half) / static_cast<double>(N));
						const double edge_high = std::min(static_cast<double>(H), static_cast<double>(ires_filter + edge_half) / static_cast<double>(N));
						const double edge_width = edge_high - edge_low;

						if (edge_high >= 0.0)
						{
							const double hi_lim = std::min(
								static_cast<double>(H),
								std::max(0.0, edge_high * static_cast<double>(N) * (1.0 + 1e-12) + 1e-9));
							const long long r2_lp_max = static_cast<long long>(std::ceil(hi_lim * hi_lim));
							r2_cut = std::min(r2_fsc_max, r2_lp_max);
						}
						else
						{
							r2_cut = -1;
						}

						if (r2_cut >= 0)
						{
							const auto it = std::upper_bound(h_pencil_d2.begin(), h_pencil_d2.end(), r2_cut);
							const int num_inv_pencils = static_cast<int>(it - h_pencil_d2.begin());
							if (num_inv_pencils > 0)
							{
								ok = runLocresInverseGpu(
									w, fsc_w, ires_max, r2_cut, edge_low, edge_high, edge_width,
									num_inv_pencils, z0, y0, x0, Lz, Ly, Lx);
							}
							else
							{
								r2_cut = -1;
							}
						}
					}

					if (!ok)
						cudaGetLastError();
				}
			} // GPU semaphore unlocked here!

			if (!ok)
			{
				std::lock_guard<std::mutex> lk(host_mutex);
				runtime_failed.store(true);
				if (runtime_err.empty())
					runtime_err = "CUDA/cuFFT runtime error on GPU " + std::to_string(w.dev_id);
				break;
			}

			// Serialize host bbox accumulation + deterministic STAR buffering + throttled abort check
			{
				std::lock_guard<std::mutex> lk(host_mutex);
				on_point_done(local_idx, (r2_cut >= 0 ? w.h_pin_out : nullptr), z0, y0, x0, Lz, Ly, Lx, res);
				point_done[local_idx] = 1;
				processed_count++;
				if (cfg.rank == 0 && should_abort && (processed_count % 16 == 0))
				{
					if (should_abort())
					{
						aborted_out = true;
						abort_requested.store(true, std::memory_order_relaxed);
					}
				}
			}
		}
	};

	if (active_worker_indices.size() == 1)
	{
		workerLoop(active_worker_indices[0]);
	}
	else
	{
		std::vector<std::thread> threads;
		threads.reserve(active_worker_indices.size());
		for (int wi : active_worker_indices)
			threads.emplace_back(workerLoop, wi);
		for (auto &t : threads)
			t.join();
	}

	// Clean up all GPU workers explicitly before returning
	for (auto &w : workers)
		w.destroy();

	if (aborted_out)
		return true;

	if (runtime_failed.load())
	{
		fail_reason = runtime_err.empty() ? "CUDA/cuFFT runtime error in locres" : runtime_err;
		return false;
	}

	return true;
}

// ==================== Public API: cudaPostprocessRunStandard ====================

bool cudaPostprocessRunStandard(
	const CudaPostprocessStdConfig &cfg,
	const RFLOAT *h_I1_in,
	const RFLOAT *h_I2_in,
	const RFLOAT *h_Im_in,
	RFLOAT *h_I1_out,
	const CudaPostprocessStdCallbacks &cbs,
	bool &rng_consumed_out,
	bool &host_mutated_out,
	bool &user_error_out,
	std::string &fail_reason)
{
	rng_consumed_out = false;
	host_mutated_out = false;
	user_error_out = false;
	fail_reason.clear();

	const int Z = cfg.box_z;
	const int Y = cfg.box_y;
	const int X = cfg.box_x;
	if (Z <= 0 || Y <= 0 || X <= 0 || !h_I1_in || !h_I2_in || !h_I1_out)
	{
		fail_reason = "Invalid arguments to cudaPostprocessRunStandard";
		return false;
	}
	if (cfg.do_mask && !h_Im_in)
	{
		fail_reason = "Missing mask buffer for cudaPostprocessRunStandard";
		return false;
	}

	std::vector<int> devs;
	if (!cudaResolveGpuDevices(cfg.gpu_ids, devs) || devs.empty())
	{
		fail_reason = "No usable CUDA devices found for --gpu";
		return false;
	}
	const int dev_id = devs[0];

	ScopedCudaDeviceGuard dev_guard(true, dev_id);
	if (!dev_guard.ok())
	{
		fail_reason = "cudaSetDevice failed on GPU " + std::to_string(dev_id);
		return false;
	}

	CudaDeviceSemGuard sem_guard;
	if (!sem_guard.lock(dev_id, PP_SEM_MAGIC))
	{
		fail_reason = "Failed to acquire GPU semaphore on GPU " + std::to_string(dev_id);
		return false;
	}

	const int H = X / 2 + 1;
	const int real_pitch = 2 * H;
	const size_t r_elems = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(X);
	const size_t f_elems = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(H);
	const double inv_r_elems = 1.0 / static_cast<double>(r_elems);

	// RAII device resource guard declared AFTER dev_guard (and sem_guard) so any early
	// return or exception thrown inside host callbacks releases cuFFT plans & VRAM while
	// dev_id is still active (after synchronizing device before cufftDestroy).
	struct StdGpuResources
	{
		cufftHandle plan_d2z = 0;
		cufftHandle plan_z2d = 0;
		bool has_d2z = false;
		bool has_z2d = false;
		cufftDoubleComplex *d_buf1 = nullptr;
		cufftDoubleComplex *d_buf2 = nullptr;
		double *d_mask = nullptr;
		double *d_fsc_accum = nullptr;
		double *d_lnF = nullptr;
		unsigned long long *d_cnt = nullptr;
		double *d_fsc_w = nullptr;
		double *d_mtf_resol = nullptr;
		double *d_mtf_value = nullptr;
		void *d_work = nullptr;

		void release()
		{
			if (has_d2z || has_z2d || d_work || d_buf1 || d_buf2)
				cudaDeviceSynchronize();
			if (has_d2z) { cufftDestroy(plan_d2z); has_d2z = false; }
			if (has_z2d) { cufftDestroy(plan_z2d); has_z2d = false; }
			if (d_work) { cudaFree(d_work); d_work = nullptr; }
			if (d_mtf_value) { cudaFree(d_mtf_value); d_mtf_value = nullptr; }
			if (d_mtf_resol) { cudaFree(d_mtf_resol); d_mtf_resol = nullptr; }
			if (d_fsc_w) { cudaFree(d_fsc_w); d_fsc_w = nullptr; }
			if (d_cnt) { cudaFree(d_cnt); d_cnt = nullptr; }
			if (d_lnF) { cudaFree(d_lnF); d_lnF = nullptr; }
			if (d_fsc_accum) { cudaFree(d_fsc_accum); d_fsc_accum = nullptr; }
			if (d_mask) { cudaFree(d_mask); d_mask = nullptr; }
			if (d_buf2) { cudaFree(d_buf2); d_buf2 = nullptr; }
			if (d_buf1) { cudaFree(d_buf1); d_buf1 = nullptr; }
			cudaGetLastError();
		}

		~StdGpuResources() { release(); }
	} gpu;

	cufftHandle &plan_d2z = gpu.plan_d2z;
	cufftHandle &plan_z2d = gpu.plan_z2d;
	bool &has_d2z = gpu.has_d2z;
	bool &has_z2d = gpu.has_z2d;
	cufftDoubleComplex *&d_buf1 = gpu.d_buf1;
	cufftDoubleComplex *&d_buf2 = gpu.d_buf2;
	double *&d_mask = gpu.d_mask;
	double *&d_fsc_accum = gpu.d_fsc_accum;
	double *&d_lnF = gpu.d_lnF;
	unsigned long long *&d_cnt = gpu.d_cnt;
	double *&d_fsc_w = gpu.d_fsc_w;
	double *&d_mtf_resol = gpu.d_mtf_resol;
	double *&d_mtf_value = gpu.d_mtf_value;
	void *&d_work = gpu.d_work;

	// Create 3D in-place D2Z & Z2D plans with manual workspace allocation BEFORE memory check
	long long int n[3] = { Z, Y, X };
	long long int r_embed[3] = { Z, Y, real_pitch };
	long long int c_embed[3] = { Z, Y, H };
	const long long int rdist = static_cast<long long int>(Z) * static_cast<long long int>(Y) * static_cast<long long int>(real_pitch);
	const long long int cdist = static_cast<long long int>(Z) * static_cast<long long int>(Y) * static_cast<long long int>(H);
	size_t ws_d2z = 0, ws_z2d = 0;

	if (cufftCreate(&plan_d2z) != CUFFT_SUCCESS) { fail_reason = "cufftCreate(3d d2z) failed"; return false; }
	has_d2z = true;
	if (cufftSetAutoAllocation(plan_d2z, 0) != CUFFT_SUCCESS ||
		cufftMakePlanMany64(plan_d2z, 3, n, r_embed, 1, rdist, c_embed, 1, cdist, CUFFT_D2Z, 1, &ws_d2z) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(3d d2z) failed";
		return false;
	}

	if (cufftCreate(&plan_z2d) != CUFFT_SUCCESS) { fail_reason = "cufftCreate(3d z2d) failed"; return false; }
	has_z2d = true;
	if (cufftSetAutoAllocation(plan_z2d, 0) != CUFFT_SUCCESS ||
		cufftMakePlanMany64(plan_z2d, 3, n, c_embed, 1, cdist, r_embed, 1, rdist, CUFFT_Z2D, 1, &ws_z2d) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(3d z2d) failed";
		return false;
	}

	const size_t ws_max = std::max(ws_d2z, ws_z2d);
	const size_t buf_bytes = f_elems * sizeof(cufftDoubleComplex);
	const size_t mask_bytes = cfg.do_mask ? (r_elems * sizeof(double)) : 0;
	const size_t accum_bytes = static_cast<size_t>(3 * H) * sizeof(double);
	const size_t lnf_bytes = static_cast<size_t>(H) * sizeof(double);
	const size_t cnt_bytes = static_cast<size_t>(H) * sizeof(unsigned long long);
	const size_t mtf_bytes = cfg.has_mtf ? (cfg.mtf_resol.size() * sizeof(double)) : 0;
	const size_t total_req = 2 * buf_bytes + mask_bytes + ws_max + accum_bytes + 2 * lnf_bytes + cnt_bytes + 2 * mtf_bytes;

	size_t mem_free = 0, mem_tot = 0;
	const bool vram_ok = (cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess)
	                  && (mem_free > PP_BASE_VRAM_MARGIN)
	                  && ((mem_free - PP_BASE_VRAM_MARGIN) > cfg.min_free_bytes)
	                  && ((mem_free - PP_BASE_VRAM_MARGIN - cfg.min_free_bytes) > total_req);
	if (!vram_ok)
	{
		fail_reason = "Insufficient GPU memory on GPU " + std::to_string(dev_id)
		            + " (need " + std::to_string(total_req >> 20) + " MiB, free " + std::to_string(mem_free >> 20) + " MiB)";
		return false;
	}

	if (cudaMalloc(&d_buf1, buf_bytes) != cudaSuccess ||
		cudaMalloc(&d_buf2, buf_bytes) != cudaSuccess ||
		(mask_bytes > 0 && cudaMalloc(&d_mask, mask_bytes) != cudaSuccess) ||
		cudaMalloc(&d_fsc_accum, accum_bytes) != cudaSuccess ||
		cudaMalloc(&d_lnF, lnf_bytes) != cudaSuccess ||
		cudaMalloc(&d_cnt, cnt_bytes) != cudaSuccess ||
		cudaMalloc(&d_fsc_w, lnf_bytes) != cudaSuccess ||
		(mtf_bytes > 0 && cudaMalloc(&d_mtf_resol, mtf_bytes) != cudaSuccess) ||
		(mtf_bytes > 0 && cudaMalloc(&d_mtf_value, mtf_bytes) != cudaSuccess) ||
		(ws_max > 0 && cudaMalloc(&d_work, ws_max) != cudaSuccess))
	{
		fail_reason = "cudaMalloc failed in cudaPostprocessRunStandard";
		return false;
	}

	if (ws_max > 0)
	{
		if (cufftSetWorkArea(plan_d2z, d_work) != CUFFT_SUCCESS ||
			cufftSetWorkArea(plan_z2d, d_work) != CUFFT_SUCCESS)
		{
			fail_reason = "cufftSetWorkArea failed in cudaPostprocessRunStandard";
			return false;
		}
	}

	if (cfg.has_mtf && !cfg.mtf_resol.empty())
	{
		if (cudaMemcpy(d_mtf_resol, cfg.mtf_resol.data(), mtf_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
			cudaMemcpy(d_mtf_value, cfg.mtf_value.data(), mtf_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
		{
			fail_reason = "H2D MTF copy failed";
			return false;
		}
	}

	const int threads = 256;
	const int blocks_f = static_cast<int>(std::min<size_t>((f_elems + threads - 1) / threads, 65535ULL));
	const int blocks_r = static_cast<int>(std::min<size_t>((r_elems + threads - 1) / threads, 65535ULL));
	const int blocks_red = static_cast<int>(std::min<size_t>((f_elems + threads - 1) / threads, 256ULL));

	// Helper: upload real [Z, Y, X] into pitched in-place d_buf [Z, Y, 2*H]
	auto uploadRealPitched = [&](const RFLOAT *h_src, cufftDoubleComplex *d_dst) -> bool
	{
		if (sizeof(RFLOAT) == sizeof(double))
		{
			return cudaMemcpy2D(
				reinterpret_cast<double *>(d_dst),
				static_cast<size_t>(real_pitch) * sizeof(double),
				h_src,
				static_cast<size_t>(X) * sizeof(double),
				static_cast<size_t>(X) * sizeof(double),
				static_cast<size_t>(Z) * static_cast<size_t>(Y),
				cudaMemcpyHostToDevice) == cudaSuccess;
		}
		else
		{
			std::vector<double> tmp(r_elems);
			for (size_t i = 0; i < r_elems; i++)
				tmp[i] = static_cast<double>(h_src[i]);
			return cudaMemcpy2D(
				reinterpret_cast<double *>(d_dst),
				static_cast<size_t>(real_pitch) * sizeof(double),
				tmp.data(),
				static_cast<size_t>(X) * sizeof(double),
				static_cast<size_t>(X) * sizeof(double),
				static_cast<size_t>(Z) * static_cast<size_t>(Y),
				cudaMemcpyHostToDevice) == cudaSuccess;
		}
	};

	auto downloadRealPitched = [&](const cufftDoubleComplex *d_src, RFLOAT *h_dst) -> bool
	{
		if (sizeof(RFLOAT) == sizeof(double))
		{
			return cudaMemcpy2D(
				h_dst,
				static_cast<size_t>(X) * sizeof(double),
				reinterpret_cast<const double *>(d_src),
				static_cast<size_t>(real_pitch) * sizeof(double),
				static_cast<size_t>(X) * sizeof(double),
				static_cast<size_t>(Z) * static_cast<size_t>(Y),
				cudaMemcpyDeviceToHost) == cudaSuccess;
		}
		else
		{
			std::vector<double> tmp(r_elems);
			if (cudaMemcpy2D(
				tmp.data(),
				static_cast<size_t>(X) * sizeof(double),
				reinterpret_cast<const double *>(d_src),
				static_cast<size_t>(real_pitch) * sizeof(double),
				static_cast<size_t>(X) * sizeof(double),
				static_cast<size_t>(Z) * static_cast<size_t>(Y),
				cudaMemcpyDeviceToHost) != cudaSuccess)
				return false;
			for (size_t i = 0; i < r_elems; i++)
				h_dst[i] = static_cast<RFLOAT>(tmp[i]);
			return true;
		}
	};

	auto downloadFT = [&](const cufftDoubleComplex *d_src, std::vector<Complex> &h_dst) -> bool
	{
		h_dst.resize(f_elems);
		if (sizeof(Complex) == sizeof(cufftDoubleComplex))
		{
			return cudaMemcpy(h_dst.data(), d_src, buf_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
		}
		else
		{
			std::vector<cufftDoubleComplex> tmp(f_elems);
			if (cudaMemcpy(tmp.data(), d_src, buf_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
				return false;
			for (size_t i = 0; i < f_elems; i++)
				h_dst[i] = Complex(static_cast<RFLOAT>(tmp[i].x), static_cast<RFLOAT>(tmp[i].y));
			return true;
		}
	};

	auto uploadFT = [&](const std::vector<Complex> &h_src, cufftDoubleComplex *d_dst) -> bool
	{
		if (sizeof(Complex) == sizeof(cufftDoubleComplex))
		{
			return cudaMemcpy(d_dst, h_src.data(), buf_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
		}
		else
		{
			std::vector<cufftDoubleComplex> tmp(f_elems);
			for (size_t i = 0; i < f_elems; i++)
			{
				tmp[i].x = static_cast<double>(h_src[i].real);
				tmp[i].y = static_cast<double>(h_src[i].imag);
			}
			return cudaMemcpy(d_dst, tmp.data(), buf_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
		}
	};

	auto computeFscOnGpu = [&](std::vector<RFLOAT> &fsc_out) -> bool
	{
		if (cudaMemset(d_fsc_accum, 0, accum_bytes) != cudaSuccess) return false;
		if (H <= LOCRES_SHMEM_SHELLS)
			k_getFSC3DShared<<<blocks_red, threads>>>(d_buf1, d_buf2, Z, Y, H, d_fsc_accum);
		else
			k_getFSC3DGlobal<<<blocks_f, threads>>>(d_buf1, d_buf2, Z, Y, H, d_fsc_accum);
		if (cudaGetLastError() != cudaSuccess) return false;
		std::vector<double> h_acc(static_cast<size_t>(3 * H));
		if (cudaMemcpy(h_acc.data(), d_fsc_accum, accum_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
		fsc_out.resize(static_cast<size_t>(H));
		for (int s = 0; s < H; s++)
			fsc_out[static_cast<size_t>(s)] = static_cast<RFLOAT>(h_acc[s] / std::sqrt(h_acc[H + s] * h_acc[2 * H + s]));
		return true;
	};

	auto computeGuinierOnGpu = [&](std::vector<fit_point2D> &guinier) -> bool
	{
		if (cudaMemset(d_lnF, 0, lnf_bytes) != cudaSuccess ||
			cudaMemset(d_cnt, 0, cnt_bytes) != cudaSuccess)
			return false;
		if (H <= LOCRES_SHMEM_SHELLS)
			k_makeGuinier3DShared<<<blocks_red, threads>>>(d_buf1, Z, Y, H, d_lnF, d_cnt);
		else
			k_makeGuinier3DGlobal<<<blocks_f, threads>>>(d_buf1, Z, Y, H, d_lnF, d_cnt);
		if (cudaGetLastError() != cudaSuccess) return false;
		std::vector<double> h_lnF(static_cast<size_t>(H));
		std::vector<unsigned long long> h_cnt(static_cast<size_t>(H));
		if (cudaMemcpy(h_lnF.data(), d_lnF, lnf_bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
			cudaMemcpy(h_cnt.data(), d_cnt, cnt_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
			return false;
		buildGuinierPointsFromShells(h_lnF, h_cnt, X, cfg.angpix, cfg.fit_minres, cfg.fit_maxres, guinier);
		return true;
	};

	// Step 1: Forward 3D FFT of I1 and I2 + unmasked FSC
	if (!uploadRealPitched(h_I1_in, d_buf1) ||
		cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf1), d_buf1) != CUFFT_SUCCESS)
	{
		fail_reason = "Forward D2Z(I1) failed";
		return false;
	}
	k_scaleComplex<<<blocks_f, threads>>>(d_buf1, f_elems, inv_r_elems);
	if (cudaGetLastError() != cudaSuccess) { fail_reason = "k_scaleComplex(I1) failed"; return false; }

	if (!uploadRealPitched(h_I2_in, d_buf2) ||
		cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf2), d_buf2) != CUFFT_SUCCESS)
	{
		fail_reason = "Forward D2Z(I2) failed";
		return false;
	}
	k_scaleComplex<<<blocks_f, threads>>>(d_buf2, f_elems, inv_r_elems);
	if (cudaGetLastError() != cudaSuccess) { fail_reason = "k_scaleComplex(I2) failed"; return false; }

	std::vector<RFLOAT> fsc_unmasked, fsc_masked, fsc_random_masked;
	if (!computeFscOnGpu(fsc_unmasked))
	{
		fail_reason = "GPU unmasked getFSC failed";
		return false;
	}

	std::vector<Complex> h_FT1, h_FT2, h_FTsum;

	if (cfg.do_mask)
	{
		int randomize_at = -1;
		if (!cbs.on_unmasked_fsc(fsc_unmasked, randomize_at))
		{
			user_error_out = true;
			return false;
		}

		// Save FT1, FT2 to host for host-side RNG randomization + FTsum formation (and optional --half_maps)
		if (!downloadFT(d_buf1, h_FT1) || !downloadFT(d_buf2, h_FT2))
		{
			fail_reason = "D2H FT1/FT2 failed";
			return false;
		}

		// Form FTsum = 0.5 * (FT1 + FT2) BEFORE phase randomization!
		h_FTsum.resize(f_elems);
		for (size_t i = 0; i < f_elems; i++)
		{
			h_FTsum[i] = Complex(
				static_cast<RFLOAT>(0.5) * (h_FT1[i].real + h_FT2[i].real),
				static_cast<RFLOAT>(0.5) * (h_FT1[i].imag + h_FT2[i].imag));
		}

		// Upload mask
		if (sizeof(RFLOAT) == sizeof(double))
		{
			if (cudaMemcpy(d_mask, h_Im_in, mask_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "H2D mask failed";
				return false;
			}
		}
		else
		{
			std::vector<double> tmp_m(r_elems);
			for (size_t i = 0; i < r_elems; i++)
				tmp_m[i] = static_cast<double>(h_Im_in[i]);
			if (cudaMemcpy(d_mask, tmp_m.data(), mask_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "H2D mask fp32->fp64 failed";
				return false;
			}
		}

		// Compute fsc_masked on GPU
		if (!uploadRealPitched(h_I1_in, d_buf1)) { fail_reason = "H2D I1 (masked) failed"; return false; }
		k_multiplyPitchedMask3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf1), d_mask, Z, Y, X, real_pitch);
		if (cudaGetLastError() != cudaSuccess ||
			cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf1), d_buf1) != CUFFT_SUCCESS)
		{
			fail_reason = "Masked D2Z(I1) failed";
			return false;
		}
		k_scaleComplex<<<blocks_f, threads>>>(d_buf1, f_elems, inv_r_elems);
		if (cudaGetLastError() != cudaSuccess) { fail_reason = "k_scaleComplex(I1m) failed"; return false; }

		if (!uploadRealPitched(h_I2_in, d_buf2)) { fail_reason = "H2D I2 (masked) failed"; return false; }
		k_multiplyPitchedMask3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf2), d_mask, Z, Y, X, real_pitch);
		if (cudaGetLastError() != cudaSuccess ||
			cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf2), d_buf2) != CUFFT_SUCCESS)
		{
			fail_reason = "Masked D2Z(I2) failed";
			return false;
		}
		k_scaleComplex<<<blocks_f, threads>>>(d_buf2, f_elems, inv_r_elems);
		if (cudaGetLastError() != cudaSuccess) { fail_reason = "k_scaleComplex(I2m) failed"; return false; }

		if (!computeFscOnGpu(fsc_masked))
		{
			fail_reason = "GPU masked getFSC failed";
			return false;
		}

		// Strictly HOST-SIDE RNG phase randomization (exact sequential RNG order: half1 then half2)
		rng_consumed_out = true;
		host_mutated_out = true;
		if (!cfg.write_halfmaps)
		{
			cbs.on_randomize_ft(h_FT1.data(), Z, Y, H, randomize_at);
			if (!uploadFT(h_FT1, d_buf1)) { fail_reason = "H2D rand FT1 failed"; return false; }
			std::vector<Complex>().swap(h_FT1);

			if (cufftExecZ2D(plan_z2d, d_buf1, reinterpret_cast<cufftDoubleReal *>(d_buf1)) != CUFFT_SUCCESS)
			{
				fail_reason = "Z2D(rand FT1) failed";
				return false;
			}
			k_multiplyPitchedMask3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf1), d_mask, Z, Y, X, real_pitch);
			if (cudaGetLastError() != cudaSuccess ||
				cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf1), d_buf1) != CUFFT_SUCCESS)
			{
				fail_reason = "D2Z(rand I1*Im) failed";
				return false;
			}
			k_scaleComplex<<<blocks_f, threads>>>(d_buf1, f_elems, inv_r_elems);

			cbs.on_randomize_ft(h_FT2.data(), Z, Y, H, randomize_at);
			if (!uploadFT(h_FT2, d_buf2)) { fail_reason = "H2D rand FT2 failed"; return false; }
			std::vector<Complex>().swap(h_FT2);

			if (cufftExecZ2D(plan_z2d, d_buf2, reinterpret_cast<cufftDoubleReal *>(d_buf2)) != CUFFT_SUCCESS)
			{
				fail_reason = "Z2D(rand FT2) failed";
				return false;
			}
			k_multiplyPitchedMask3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf2), d_mask, Z, Y, X, real_pitch);
			if (cudaGetLastError() != cudaSuccess ||
				cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf2), d_buf2) != CUFFT_SUCCESS)
			{
				fail_reason = "D2Z(rand I2*Im) failed";
				return false;
			}
			k_scaleComplex<<<blocks_f, threads>>>(d_buf2, f_elems, inv_r_elems);
		}
		else
		{
			// Preserve un-randomized h_FT1, h_FT2 for --half_maps
			std::vector<Complex> h_tmp = h_FT1;
			cbs.on_randomize_ft(h_tmp.data(), Z, Y, H, randomize_at);
			if (!uploadFT(h_tmp, d_buf1)) { fail_reason = "H2D rand FT1 failed"; return false; }
			if (cufftExecZ2D(plan_z2d, d_buf1, reinterpret_cast<cufftDoubleReal *>(d_buf1)) != CUFFT_SUCCESS)
			{
				fail_reason = "Z2D(rand FT1) failed";
				return false;
			}
			k_multiplyPitchedMask3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf1), d_mask, Z, Y, X, real_pitch);
			if (cudaGetLastError() != cudaSuccess ||
				cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf1), d_buf1) != CUFFT_SUCCESS)
			{
				fail_reason = "D2Z(rand I1*Im) failed";
				return false;
			}
			k_scaleComplex<<<blocks_f, threads>>>(d_buf1, f_elems, inv_r_elems);

			h_tmp = h_FT2;
			cbs.on_randomize_ft(h_tmp.data(), Z, Y, H, randomize_at);
			if (!uploadFT(h_tmp, d_buf2)) { fail_reason = "H2D rand FT2 failed"; return false; }
			std::vector<Complex>().swap(h_tmp);
			if (cufftExecZ2D(plan_z2d, d_buf2, reinterpret_cast<cufftDoubleReal *>(d_buf2)) != CUFFT_SUCCESS)
			{
				fail_reason = "Z2D(rand FT2) failed";
				return false;
			}
			k_multiplyPitchedMask3D<<<blocks_r, threads>>>(reinterpret_cast<double *>(d_buf2), d_mask, Z, Y, X, real_pitch);
			if (cudaGetLastError() != cudaSuccess ||
				cufftExecD2Z(plan_d2z, reinterpret_cast<cufftDoubleReal *>(d_buf2), d_buf2) != CUFFT_SUCCESS)
			{
				fail_reason = "D2Z(rand I2*Im) failed";
				return false;
			}
			k_scaleComplex<<<blocks_f, threads>>>(d_buf2, f_elems, inv_r_elems);
		}

		if (cudaGetLastError() != cudaSuccess || !computeFscOnGpu(fsc_random_masked))
		{
			fail_reason = "GPU random-masked getFSC failed";
			return false;
		}

		// Upload FTsum into d_buf1 for sharpening
		if (!uploadFT(h_FTsum, d_buf1))
		{
			fail_reason = "H2D FTsum failed";
			return false;
		}
		std::vector<Complex>().swap(h_FTsum);
	}
	else
	{
		// !do_mask: keep un-randomized FT1/FT2 only if --half_maps, form FTsum = 0.5*(FT1+FT2) directly on GPU!
		if (cfg.write_halfmaps)
		{
			if (!downloadFT(d_buf1, h_FT1) || !downloadFT(d_buf2, h_FT2))
			{
				fail_reason = "D2H FT1/FT2 (--half_maps) failed";
				return false;
			}
		}
		k_averageComplexInPlace<<<blocks_f, threads>>>(d_buf1, d_buf2, f_elems);
		if (cudaGetLastError() != cudaSuccess)
		{
			fail_reason = "k_averageComplexInPlace failed";
			return false;
		}
	}

	// Host computes fsc_true, global_resol, fract_resol, mask checks, and applied_low_pass
	std::vector<RFLOAT> fsc_true;
	double applied_low_pass = 0.0;
	cbs.on_fscs_ready(fsc_unmasked, fsc_masked, fsc_random_masked, fsc_true, applied_low_pass);

	// Prepare FSC weights on GPU (if do_fsc_weighting)
	int ires_max = 0;
	long long r2_fsc_max = 0;
	if (cfg.do_fsc_weighting && !fsc_true.empty())
	{
		for (int i = 0; i < static_cast<int>(fsc_true.size()); i++)
		{
			if (fsc_true[static_cast<size_t>(i)] < static_cast<RFLOAT>(0.0001))
				break;
			ires_max = i;
		}
		std::vector<double> h_fsc_w(static_cast<size_t>(H), 0.0);
		for (int i = 0; i <= ires_max; i++)
		{
			const double fsc = static_cast<double>(fsc_true[static_cast<size_t>(i)]);
			h_fsc_w[static_cast<size_t>(i)] = (fsc > 0.0) ? std::sqrt((2.0 * fsc) / (1.0 + fsc)) : 0.0;
		}
		r2_fsc_max = static_cast<long long>(ires_max) * static_cast<long long>(ires_max) + static_cast<long long>(ires_max);
		if (cudaMemcpy(d_fsc_w, h_fsc_w.data(), lnf_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
		{
			fail_reason = "H2D fsc_w failed";
			return false;
		}
	}

	// GPU sharpen helper operating in-place on d_buf1 -> downloads real map into h_I1_out
	auto sharpenInPlaceOnGpu = [&](
		bool record_guinier,
		bool use_auto_bfac_cb,
		double &bfac_inout,
		std::vector<fit_point2D> &guinierin,
		std::vector<fit_point2D> &guinierinvmtf,
		std::vector<fit_point2D> &guinierweighted,
		std::vector<fit_point2D> &guiniersharpen) -> bool
	{
		if (record_guinier)
		{
			if (!computeGuinierOnGpu(guinierin)) return false;
		}

		if (cfg.has_mtf && !cfg.mtf_resol.empty())
		{
			const double xsize_ang = cfg.angpix * static_cast<double>(X);
			const double nyq = 1.0 / (2.0 * cfg.angpix);
			k_divideByMtf3D<<<blocks_f, threads>>>(
				d_buf1, Z, Y, H, d_mtf_resol, d_mtf_value,
				static_cast<int>(cfg.mtf_resol.size()), cfg.mtf_res_per_elem, xsize_ang, nyq);
			if (cudaGetLastError() != cudaSuccess) return false;
			if (record_guinier)
			{
				if (!computeGuinierOnGpu(guinierinvmtf)) return false;
			}
		}

		if (cfg.do_fsc_weighting)
		{
			if (fsc_true.empty())
			{
				if (cudaMemset(d_buf1, 0, buf_bytes) != cudaSuccess) return false;
			}
			else
			{
				k_applyFscWeighting3D<<<blocks_f, threads>>>(d_buf1, Z, Y, H, d_fsc_w, ires_max, r2_fsc_max);
				if (cudaGetLastError() != cudaSuccess) return false;
			}
			if (record_guinier || use_auto_bfac_cb)
			{
				if (!computeGuinierOnGpu(guinierweighted)) return false;
			}
		}
		else if (use_auto_bfac_cb)
		{
			// BLOCKER B3: !do_fsc_weighting && do_auto_bfac -> reuse without redundant GPU scan
			if (record_guinier)
				guinierweighted = cfg.has_mtf ? guinierinvmtf : guinierin;
			else if (!computeGuinierOnGpu(guinierweighted))
				return false;
		}

		if (use_auto_bfac_cb)
		{
			bfac_inout = cbs.on_determine_bfactor(guinierweighted);
		}

		if (std::fabs(bfac_inout) > 0.0)
		{
			const double ori_ang = static_cast<double>(X) * cfg.angpix;
			const double nyq = 1.0 / (cfg.angpix * 2.0);
			const double neg_bf_4 = -(bfac_inout / 4.0);
			k_applyBFactor3D<<<blocks_f, threads>>>(d_buf1, Z, Y, H, ori_ang, nyq, neg_bf_4);
			if (cudaGetLastError() != cudaSuccess) return false;
		}

		if (record_guinier && (cfg.do_auto_bfac || std::fabs(cfg.adhoc_bfac) > 0.0))
		{
			if (std::fabs(bfac_inout) > 0.0)
			{
				if (!computeGuinierOnGpu(guiniersharpen)) return false;
			}
			else
			{
				guiniersharpen = guinierweighted;
			}
		}

		if (applied_low_pass != 0.0)
		{
			const int ires_filter = ROUND((static_cast<double>(X) * cfg.angpix) / applied_low_pass);
			const int edge_half = cfg.filter_edge_width / 2;
			const double edge_low = std::max(0.0, static_cast<double>(ires_filter - edge_half) / static_cast<double>(X));
			const double edge_high = std::min(static_cast<double>(H), static_cast<double>(ires_filter + edge_half) / static_cast<double>(X));
			const double edge_width = edge_high - edge_low;
			if (edge_high < 0.0)
			{
				if (cudaMemset(d_buf1, 0, buf_bytes) != cudaSuccess) return false;
			}
			else
			{
				k_lowPassFilter3D<<<blocks_f, threads>>>(d_buf1, Z, Y, H, X, edge_low, edge_high, edge_width);
				if (cudaGetLastError() != cudaSuccess) return false;
			}
		}

		// Inverse 3D Z2D (NO 1/R division!)
		if (cufftExecZ2D(plan_z2d, d_buf1, reinterpret_cast<cufftDoubleReal *>(d_buf1)) != CUFFT_SUCCESS ||
			cudaDeviceSynchronize() != cudaSuccess)
			return false;

		host_mutated_out = true;
		if (!downloadRealPitched(d_buf1, h_I1_out) || cudaDeviceSynchronize() != cudaSuccess)
			return false;

		return true;
	};

	// Sharpen merged map
	std::vector<fit_point2D> guinierin, guinierinvmtf, guinierweighted, guiniersharpen;
	double global_bfac = cfg.adhoc_bfac;
	if (!sharpenInPlaceOnGpu(true, true, global_bfac, guinierin, guinierinvmtf, guinierweighted, guiniersharpen))
	{
		fail_reason = "GPU sharpenMap(merged) failed";
		return false;
	}

	// Release GPU semaphore during NAS writes (and if !write_halfmaps, release all GPU resources now!)
	if (!cfg.write_halfmaps)
	{
		gpu.release();
		sem_guard.unlock();
		host_mutated_out = true;
		cbs.on_merged_ready(guinierin, guinierinvmtf, guinierweighted, guiniersharpen, applied_low_pass);
		return true;
	}

	sem_guard.unlock();
	host_mutated_out = true;
	cbs.on_merged_ready(guinierin, guinierinvmtf, guinierweighted, guiniersharpen, applied_low_pass);

	// Sharpen half1 and half2 (with record_guinier = false: skips all 4 Guinier plots!)
	std::vector<fit_point2D> dummy_g1, dummy_g2, dummy_g3, dummy_g4;
	for (int half = 1; half <= 2; half++)
	{
		const std::vector<Complex> &h_half = (half == 1) ? h_FT1 : h_FT2;
		if (!sem_guard.lock(dev_id, PP_SEM_MAGIC))
		{
			fail_reason = "Failed to re-acquire GPU semaphore for halfmap";
			return false;
		}
		if (!uploadFT(h_half, d_buf1))
		{
			fail_reason = "H2D halfmap FT failed";
			return false;
		}
		double half_bfac = global_bfac;
		if (!sharpenInPlaceOnGpu(false, false, half_bfac, dummy_g1, dummy_g2, dummy_g3, dummy_g4))
		{
			fail_reason = "GPU sharpenMap(halfmap) failed";
			return false;
		}
		if (half == 2)
			gpu.release();
		sem_guard.unlock();
		host_mutated_out = true;
		cbs.on_halfmap_ready(half);
	}

	return true;
}

#endif // _CUDA_ENABLED
