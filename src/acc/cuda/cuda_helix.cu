// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Exact FP64 / XFLOAT CUDA kernels for RELION-5 Neon helical reconstruction.
#include "src/acc/cuda/cuda_helix.h"
#include "src/acc/cuda/cuda_float16.cuh"
#include "src/macros.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <memory>
#include <mutex>
#include <vector>

namespace relion_helix
{

namespace
{

struct HelixHostCpx64
{
	double x;
	double y;
};
static_assert(sizeof(HelixHostCpx64) == sizeof(cufftDoubleComplex), "HelixHostCpx64 size mismatch");
static_assert(alignof(HelixHostCpx64) <= alignof(cufftDoubleComplex), "HelixHostCpx64 align mismatch");

struct ScopedHelixDeviceGuard
{
	int prev_dev = -1;
	bool switched = false;
	bool valid = false;

	explicit ScopedHelixDeviceGuard(int req_dev)
	{
		int count = 0;
		if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
			return;
		if (cudaGetDevice(&prev_dev) != cudaSuccess)
			return;
		if (req_dev >= 0 && req_dev < count && req_dev != prev_dev)
		{
			if (cudaSetDevice(req_dev) != cudaSuccess)
				return;
			switched = true;
		}
		valid = true;
	}
	~ScopedHelixDeviceGuard()
	{
		if (switched && prev_dev >= 0)
			cudaSetDevice(prev_dev);
	}
};

struct HelixMat9
{
	double a[9];
};

static constexpr int kHelixMaskMaxBlocks2D = 256;
static constexpr int kHelixMaskMaxBlocks3D = 512;
static_assert(kHelixMaskPartialsCount >= (size_t)(2 * kHelixMaskMaxBlocks3D),
              "kHelixMaskPartialsCount must hold 2 * kHelixMaskMaxBlocks3D doubles");
static constexpr size_t kHelixPersistVolCapBytes = 256ULL << 20; // 256 MiB persistent cap per buffer

inline bool isCudaRuntimeAlive()
{
	int count = 0;
	const cudaError_t err = cudaGetDeviceCount(&count);
	return (err == cudaSuccess && count > 0);
}

// Mutex-guarded per-(device, stream) fallback reduction scratch for softMaskOutsideMapForHelix
// when caller does not supply d_partials_ext. Explicitly releasable via releaseHelixDeviceCaches()
// so OpenMP worker threads never leak device memory past MPI_Finalize / teardown.
struct HelixMaskScratchCache
{
	struct Entry
	{
		int dev_id = -1;
		cudaStream_t stream = (cudaStream_t)0;
		double *d_partials = NULL; // [2 * kHelixMaskMaxBlocks3D]
	};

	std::mutex mu;
	std::vector<Entry> entries;

	double *getPartialsLocked(int dev_id, cudaStream_t stream)
	{
		for (size_t i = 0; i < entries.size(); i++)
		{
			if (entries[i].dev_id == dev_id && entries[i].stream == stream)
				return entries[i].d_partials;
		}
		double *ptr = NULL;
		if (cudaMalloc(&ptr, (size_t)(2 * kHelixMaskMaxBlocks3D) * sizeof(double)) != cudaSuccess)
		{
			cudaGetLastError();
			return NULL;
		}
		Entry e;
		e.dev_id = dev_id;
		e.stream = stream;
		e.d_partials = ptr;
		entries.push_back(e);
		return ptr;
	}

	void release(int dev_id)
	{
		std::vector<Entry> to_free;
		{
			std::lock_guard<std::mutex> lk(mu);
			if (!isCudaRuntimeAlive())
			{
				entries.clear();
				return;
			}
			std::vector<Entry> keep;
			keep.reserve(entries.size());
			for (size_t i = 0; i < entries.size(); i++)
			{
				if (dev_id < 0 || entries[i].dev_id == dev_id)
					to_free.push_back(entries[i]);
				else
					keep.push_back(entries[i]);
			}
			entries.swap(keep);
		}
		if (to_free.empty() || !isCudaRuntimeAlive())
			return;

		int prev_dev = -1;
		const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
		std::vector<int> synced_devs;
		for (size_t i = 0; i < to_free.size(); i++)
		{
			const int d = to_free[i].dev_id;
			if (d >= 0 && std::find(synced_devs.begin(), synced_devs.end(), d) == synced_devs.end())
			{
				if (cudaSetDevice(d) == cudaSuccess)
					cudaDeviceSynchronize();
				synced_devs.push_back(d);
			}
		}
		for (size_t i = 0; i < to_free.size(); i++)
		{
			if (to_free[i].d_partials != NULL)
			{
				if (to_free[i].dev_id >= 0)
					cudaSetDevice(to_free[i].dev_id);
				cudaFree(to_free[i].d_partials);
			}
		}
		if (have_prev && prev_dev >= 0)
			cudaSetDevice(prev_dev);
		cudaGetLastError();
	}

	~HelixMaskScratchCache()
	{
		release(-1);
	}
};

// Pooled per-device persistent scratch + pinned host staging for imposeHelicalSymmetryInRealSpace
// and calcCCofHelicalSymmetryBatch / CudaHelixSearchSession.
struct HelixSymScratchDevice
{
	int dev_id = -1;
	bool in_use = false;
	bool pending_free = false;
	double *d_v = NULL;
	size_t cap_dv = 0;
	double *d_vout = NULL;
	size_t cap_dvout = 0;
	double *d_v_search = NULL;
	size_t cap_dv_search = 0;

	double *d_sin = NULL;
	double *d_cos = NULL;
	size_t cap_tab = 0;

	double *d_rise = NULL;
	double *d_twist = NULL;
	double *d_dev = NULL;
	int *d_nvox = NULL;
	size_t cap_cand = 0;

	double *h_pinned_vol = NULL;
	size_t cap_pinned_vol = 0;

	void freeVolBuffers()
	{
		if (d_v) { cudaFree(d_v); d_v = NULL; cap_dv = 0; }
		if (d_vout) { cudaFree(d_vout); d_vout = NULL; cap_dvout = 0; }
	}

	void freeSearchBuffer()
	{
		if (d_v_search) { cudaFree(d_v_search); d_v_search = NULL; cap_dv_search = 0; }
	}

	void freeAll()
	{
		freeVolBuffers();
		freeSearchBuffer();
		if (d_sin) { cudaFree(d_sin); d_sin = NULL; }
		if (d_cos) { cudaFree(d_cos); d_cos = NULL; }
		cap_tab = 0;
		if (d_rise) { cudaFree(d_rise); d_rise = NULL; }
		if (d_twist) { cudaFree(d_twist); d_twist = NULL; }
		if (d_dev) { cudaFree(d_dev); d_dev = NULL; }
		if (d_nvox) { cudaFree(d_nvox); d_nvox = NULL; }
		cap_cand = 0;
		if (h_pinned_vol) { cudaFreeHost(h_pinned_vol); h_pinned_vol = NULL; cap_pinned_vol = 0; }
	}

	bool ensureImposeVol(size_t vol_bytes, size_t extra_bytes)
	{
		if (cap_dv >= vol_bytes && cap_dvout >= vol_bytes)
			return true;
		freeVolBuffers();
		size_t free_b = 0, total_b = 0;
		if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
		    free_b < 2 * vol_bytes + extra_bytes + (64ULL << 20))
		{
			cudaGetLastError();
			return false;
		}
		if (cudaMalloc(&d_v, vol_bytes) != cudaSuccess ||
		    cudaMalloc(&d_vout, vol_bytes) != cudaSuccess)
		{
			cudaGetLastError();
			freeVolBuffers();
			return false;
		}
		cap_dv = vol_bytes;
		cap_dvout = vol_bytes;
		return true;
	}

	bool ensureSearchVol(size_t vol_bytes, size_t extra_bytes)
	{
		if (cap_dv_search >= vol_bytes)
			return true;
		freeSearchBuffer();
		size_t free_b = 0, total_b = 0;
		if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
		    free_b < vol_bytes + extra_bytes + (64ULL << 20))
		{
			cudaGetLastError();
			return false;
		}
		if (cudaMalloc(&d_v_search, vol_bytes) != cudaSuccess)
		{
			cudaGetLastError();
			freeSearchBuffer();
			return false;
		}
		cap_dv_search = vol_bytes;
		return true;
	}

	bool ensureTab(size_t tab_bytes)
	{
		if (cap_tab >= tab_bytes)
			return true;
		if (d_sin) { cudaFree(d_sin); d_sin = NULL; }
		if (d_cos) { cudaFree(d_cos); d_cos = NULL; }
		cap_tab = 0;
		if (cudaMalloc(&d_sin, tab_bytes) != cudaSuccess ||
		    cudaMalloc(&d_cos, tab_bytes) != cudaSuccess)
		{
			cudaGetLastError();
			if (d_sin) { cudaFree(d_sin); d_sin = NULL; }
			if (d_cos) { cudaFree(d_cos); d_cos = NULL; }
			return false;
		}
		cap_tab = tab_bytes;
		return true;
	}

	bool ensureCand(size_t n_cand)
	{
		if (cap_cand >= n_cand)
			return true;
		if (d_rise) { cudaFree(d_rise); d_rise = NULL; }
		if (d_twist) { cudaFree(d_twist); d_twist = NULL; }
		if (d_dev) { cudaFree(d_dev); d_dev = NULL; }
		if (d_nvox) { cudaFree(d_nvox); d_nvox = NULL; }
		cap_cand = 0;
		const size_t alloc_n = std::max<size_t>(n_cand, 256);
		if (cudaMalloc(&d_rise, alloc_n * sizeof(double)) != cudaSuccess ||
		    cudaMalloc(&d_twist, alloc_n * sizeof(double)) != cudaSuccess ||
		    cudaMalloc(&d_dev, alloc_n * sizeof(double)) != cudaSuccess ||
		    cudaMalloc(&d_nvox, alloc_n * sizeof(int)) != cudaSuccess)
		{
			cudaGetLastError();
			if (d_rise) { cudaFree(d_rise); d_rise = NULL; }
			if (d_twist) { cudaFree(d_twist); d_twist = NULL; }
			if (d_dev) { cudaFree(d_dev); d_dev = NULL; }
			if (d_nvox) { cudaFree(d_nvox); d_nvox = NULL; }
			return false;
		}
		cap_cand = alloc_n;
		return true;
	}

	double *tryGetPinnedVol(size_t vol_bytes)
	{
		if (vol_bytes > kHelixPersistVolCapBytes)
			return NULL;
		if (cap_pinned_vol >= vol_bytes)
			return h_pinned_vol;
		if (h_pinned_vol)
		{
			cudaFreeHost(h_pinned_vol);
			h_pinned_vol = NULL;
			cap_pinned_vol = 0;
		}
		if (cudaHostAlloc(&h_pinned_vol, vol_bytes, cudaHostAllocDefault) != cudaSuccess)
		{
			cudaGetLastError();
			h_pinned_vol = NULL;
			cap_pinned_vol = 0;
			return NULL;
		}
		cap_pinned_vol = vol_bytes;
		return h_pinned_vol;
	}
};

struct HelixSymScratchPool
{
	std::mutex mu;
	std::vector<std::unique_ptr<HelixSymScratchDevice>> slots;

	HelixSymScratchDevice *acquire(int dev_id)
	{
		std::lock_guard<std::mutex> lk(mu);
		for (size_t i = 0; i < slots.size(); i++)
		{
			if (slots[i]->dev_id == dev_id && !slots[i]->in_use && !slots[i]->pending_free)
			{
				slots[i]->in_use = true;
				return slots[i].get();
			}
		}
		std::unique_ptr<HelixSymScratchDevice> entry(new HelixSymScratchDevice());
		entry->dev_id = dev_id;
		entry->in_use = true;
		HelixSymScratchDevice *ptr = entry.get();
		slots.push_back(std::move(entry));
		return ptr;
	}

	void releaseSlot(HelixSymScratchDevice *slot)
	{
		if (slot == NULL)
			return;
		std::unique_ptr<HelixSymScratchDevice> to_delete;
		{
			std::lock_guard<std::mutex> lk(mu);
			for (size_t i = 0; i < slots.size(); i++)
			{
				if (slots[i].get() == slot)
				{
					if (slots[i]->pending_free)
					{
						to_delete = std::move(slots[i]);
						slots.erase(slots.begin() + (std::ptrdiff_t)i);
					}
					else
					{
						slots[i]->in_use = false;
					}
					break;
				}
			}
		}
		if (to_delete && isCudaRuntimeAlive())
		{
			ScopedHelixDeviceGuard guard(to_delete->dev_id);
			if (guard.valid)
				to_delete->freeAll();
		}
	}

	void releaseDevice(int dev_id)
	{
		std::vector<std::unique_ptr<HelixSymScratchDevice>> to_delete;
		{
			std::lock_guard<std::mutex> lk(mu);
			std::vector<std::unique_ptr<HelixSymScratchDevice>> keep;
			keep.reserve(slots.size());
			for (size_t i = 0; i < slots.size(); i++)
			{
				if (dev_id < 0 || slots[i]->dev_id == dev_id)
				{
					if (slots[i]->in_use)
					{
						slots[i]->pending_free = true;
						keep.push_back(std::move(slots[i]));
					}
					else
					{
						to_delete.push_back(std::move(slots[i]));
					}
				}
				else
				{
					keep.push_back(std::move(slots[i]));
				}
			}
			slots.swap(keep);
		}
		if (to_delete.empty() || !isCudaRuntimeAlive())
			return;
		int prev_dev = -1;
		const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
		for (size_t i = 0; i < to_delete.size(); i++)
		{
			if (to_delete[i]->dev_id >= 0)
				cudaSetDevice(to_delete[i]->dev_id);
			to_delete[i]->freeAll();
		}
		if (have_prev && prev_dev >= 0)
			cudaSetDevice(prev_dev);
		cudaGetLastError();
	}

	~HelixSymScratchPool()
	{
		releaseDevice(-1);
	}
};

HelixMaskScratchCache &getGlobalMaskScratch()
{
	static HelixMaskScratchCache cache;
	return cache;
}

HelixSymScratchPool &getGlobalSymScratchPool()
{
	static HelixSymScratchPool pool;
	return pool;
}

struct ScopedHelixSymSlot
{
	HelixSymScratchDevice *slot = NULL;
	explicit ScopedHelixSymSlot(int dev_id)
		: slot(getGlobalSymScratchPool().acquire(dev_id))
	{}
	~ScopedHelixSymSlot()
	{
		if (slot != NULL)
			getGlobalSymScratchPool().releaseSlot(slot);
	}
	ScopedHelixSymSlot(const ScopedHelixSymSlot &) = delete;
	ScopedHelixSymSlot &operator=(const ScopedHelixSymSlot &) = delete;
};

bool uploadRfloatVolToDeviceFP64(
	double *d_dst,
	const RFLOAT *h_src,
	size_t nvox,
	HelixSymScratchDevice &scratch)
{
	const size_t vol_bytes = nvox * sizeof(double);
	double *pinned = scratch.tryGetPinnedVol(vol_bytes);
	if (pinned != NULL)
	{
#ifndef RELION_SINGLE_PRECISION
		std::memcpy(pinned, h_src, vol_bytes);
#else
		for (size_t idx = 0; idx < nvox; idx++) pinned[idx] = (double)h_src[idx];
#endif
		return cudaMemcpy(d_dst, pinned, vol_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
	}
#ifndef RELION_SINGLE_PRECISION
	return cudaMemcpy(d_dst, h_src, vol_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
#else
	std::unique_ptr<double[]> tmp(new double[nvox]);
	for (size_t idx = 0; idx < nvox; idx++) tmp[idx] = (double)h_src[idx];
	return cudaMemcpy(d_dst, tmp.get(), vol_bytes, cudaMemcpyHostToDevice) == cudaSuccess;
#endif
}

bool downloadDeviceFP64ToRfloatVol(
	RFLOAT *h_dst,
	const double *d_src,
	size_t nvox,
	HelixSymScratchDevice &scratch)
{
	const size_t vol_bytes = nvox * sizeof(double);
	double *pinned = scratch.tryGetPinnedVol(vol_bytes);
	if (pinned != NULL)
	{
		if (cudaMemcpy(pinned, d_src, vol_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
			return false;
#ifndef RELION_SINGLE_PRECISION
		std::memcpy(h_dst, pinned, vol_bytes);
#else
		for (size_t idx = 0; idx < nvox; idx++) h_dst[idx] = (RFLOAT)pinned[idx];
#endif
		return true;
	}
#ifndef RELION_SINGLE_PRECISION
	return cudaMemcpy(h_dst, d_src, vol_bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
#else
	std::unique_ptr<double[]> tmp(new double[nvox]);
	if (cudaMemcpy(tmp.get(), d_src, vol_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
		return false;
	for (size_t idx = 0; idx < nvox; idx++) h_dst[idx] = (RFLOAT)tmp[idx];
	return true;
#endif
}

// =========================================================================
// 1. GPU softMaskOutsideMapForHelix (Multi-Block 2D & 3D deterministic FP64)
// =========================================================================

template <typename T>
__global__ void k_softMaskHelix2DPass1(
	const T * __restrict__ d_img,
	int xdim, int ydim,
	int startx, int starty,
	HelixMat9 m,
	double D1, double D2, double cosine_width,
	double * __restrict__ d_partials,
	int nblocks)
{
	const int tid = (int)threadIdx.x;
	const size_t npix = (size_t)xdim * (size_t)ydim;
	const size_t gidx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid;
	const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
	const double inv_cw = (cosine_width > 0.0) ? (PI / cosine_width) : 0.0;

	double l_bg = 0.0;
	double l_w = 0.0;
	for (size_t idx = gidx; idx < npix; idx += stride)
	{
		const int yi = (int)(idx / (size_t)xdim);
		const int xi = (int)(idx - (size_t)yi * (size_t)xdim);
		const double i = (double)(yi + starty);
		const double j = (double)(xi + startx);
		const double yp = m.a[3] * j + m.a[4] * i;
		const double d = fabs(yp);
		if (d > D2)
		{
			l_bg += (double)d_img[idx];
			l_w += 1.0;
		}
		else if (d > D1)
		{
			const double nw = 0.5 + 0.5 * cos((D2 - d) * inv_cw);
			l_bg += nw * (double)d_img[idx];
			l_w += nw;
		}
	}

	__shared__ double s_bg[256];
	__shared__ double s_w[256];
	s_bg[tid] = l_bg;
	s_w[tid] = l_w;
	__syncthreads();
	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			s_bg[tid] += s_bg[tid + s];
			s_w[tid] += s_w[tid + s];
		}
		__syncthreads();
	}
	if (tid == 0)
	{
		d_partials[blockIdx.x] = s_bg[0];
		d_partials[nblocks + blockIdx.x] = s_w[0];
	}
}

template <typename T>
__global__ void k_softMaskHelix2DPass2(
	T * __restrict__ d_img,
	const T * __restrict__ d_rand,
	const double * __restrict__ d_partials,
	int nblocks,
	int xdim, int ydim,
	int startx, int starty,
	HelixMat9 m,
	double R1, double R2, double D1, double D2, double cosine_width)
{
	const int tid = (int)threadIdx.x;
	const size_t npix = (size_t)xdim * (size_t)ydim;
	const size_t gidx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid;
	const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
	const double inv_cw = (cosine_width > 0.0) ? (PI / cosine_width) : 0.0;

	__shared__ double s_bg[256];
	__shared__ double s_w[256];
	__shared__ double s_bg_avg;

	if (d_rand == NULL)
	{
		double b_bg = 0.0, b_w = 0.0;
		for (int b = tid; b < nblocks; b += 256)
		{
			b_bg += d_partials[b];
			b_w  += d_partials[nblocks + b];
		}
		s_bg[tid] = b_bg;
		s_w[tid] = b_w;
		__syncthreads();
		for (int s = 128; s > 0; s >>= 1)
		{
			if (tid < s)
			{
				s_bg[tid] += s_bg[tid + s];
				s_w[tid] += s_w[tid + s];
			}
			__syncthreads();
		}
		if (tid == 0)
			s_bg_avg = (s_w[0] >= 1e-5) ? (s_bg[0] / s_w[0]) : 0.0;
		__syncthreads();
	}
	else
	{
		if (tid == 0) s_bg_avg = 0.0;
		__syncthreads();
	}

	const double bg_avg = s_bg_avg;
	for (size_t idx = gidx; idx < npix; idx += stride)
	{
		const int yi = (int)(idx / (size_t)xdim);
		const int xi = (int)(idx - (size_t)yi * (size_t)xdim);
		const double i = (double)(yi + starty);
		const double j = (double)(xi + startx);
		const double yp = m.a[3] * j + m.a[4] * i;
		const double d = fabs(yp);
		const double r = sqrt(i * i + j * j);

		if (r < R1 && d < D1)
			continue;

		const double noise_val = (d_rand != NULL) ? (double)d_rand[idx] : bg_avg;
		if (r > R2 || d > D2)
		{
			d_img[idx] = (T)noise_val;
		}
		else
		{
			double nw1 = 0.0, nw2 = 0.0;
			if (r > R1) nw1 = 0.5 + 0.5 * cos((R2 - r) * inv_cw);
			if (d > D1) nw2 = 0.5 + 0.5 * cos((D2 - d) * inv_cw);
			const double nw = (nw1 > nw2) ? nw1 : nw2;
			d_img[idx] = (T)((1.0 - nw) * (double)d_img[idx] + nw * noise_val);
		}
	}
}

template <typename T>
__global__ void k_softMaskHelix3DPass1(
	const T * __restrict__ d_img,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	HelixMat9 m,
	double D1, double D2, double cosine_width,
	double * __restrict__ d_partials,
	int nblocks)
{
	const int tid = (int)threadIdx.x;
	const size_t nvox = (size_t)xdim * (size_t)ydim * (size_t)zdim;
	const size_t xy = (size_t)xdim * (size_t)ydim;
	const size_t gidx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid;
	const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
	const double inv_cw = (cosine_width > 0.0) ? (PI / cosine_width) : 0.0;

	double l_bg = 0.0, l_w = 0.0;
	for (size_t idx = gidx; idx < nvox; idx += stride)
	{
		const int zi = (int)(idx / xy);
		const size_t rem = idx - (size_t)zi * xy;
		const int yi = (int)(rem / (size_t)xdim);
		const int xi = (int)(rem - (size_t)yi * (size_t)xdim);
		const double k = (double)(zi + startz);
		const double i = (double)(yi + starty);
		const double j = (double)(xi + startx);
		const double xp = m.a[0] * j + m.a[1] * i + m.a[2] * k;
		const double yp = m.a[3] * j + m.a[4] * i + m.a[5] * k;
		const double d = sqrt(xp * xp + yp * yp);
		if (d > D2)
		{
			l_bg += (double)d_img[idx];
			l_w += 1.0;
		}
		else if (d > D1)
		{
			const double nw = 0.5 + 0.5 * cos((D2 - d) * inv_cw);
			l_bg += nw * (double)d_img[idx];
			l_w += nw;
		}
	}

	__shared__ double s_bg[256];
	__shared__ double s_w[256];
	s_bg[tid] = l_bg;
	s_w[tid] = l_w;
	__syncthreads();
	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			s_bg[tid] += s_bg[tid + s];
			s_w[tid] += s_w[tid + s];
		}
		__syncthreads();
	}
	if (tid == 0)
	{
		d_partials[blockIdx.x] = s_bg[0];
		d_partials[nblocks + blockIdx.x] = s_w[0];
	}
}

template <typename T>
__global__ void k_softMaskHelix3DPass2(
	T * __restrict__ d_img,
	const T * __restrict__ d_rand,
	const double * __restrict__ d_partials,
	int nblocks,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	HelixMat9 m,
	double R1, double R2, double D1, double D2, double cosine_width)
{
	const int tid = (int)threadIdx.x;
	const size_t nvox = (size_t)xdim * (size_t)ydim * (size_t)zdim;
	const size_t xy = (size_t)xdim * (size_t)ydim;
	const size_t gidx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid;
	const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
	const double inv_cw = (cosine_width > 0.0) ? (PI / cosine_width) : 0.0;

	__shared__ double s_bg[256];
	__shared__ double s_w[256];
	__shared__ double s_bg_avg;

	if (d_rand == NULL)
	{
		double b_bg = 0.0, b_w = 0.0;
		for (int b = tid; b < nblocks; b += 256)
		{
			b_bg += d_partials[b];
			b_w  += d_partials[nblocks + b];
		}
		s_bg[tid] = b_bg;
		s_w[tid] = b_w;
		__syncthreads();
		for (int s = 128; s > 0; s >>= 1)
		{
			if (tid < s)
			{
				s_bg[tid] += s_bg[tid + s];
				s_w[tid] += s_w[tid + s];
			}
			__syncthreads();
		}
		if (tid == 0)
			s_bg_avg = (s_w[0] >= 1e-5) ? (s_bg[0] / s_w[0]) : 0.0;
		__syncthreads();
	}
	else
	{
		if (tid == 0) s_bg_avg = 0.0;
		__syncthreads();
	}

	const double bg_avg = s_bg_avg;
	for (size_t idx = gidx; idx < nvox; idx += stride)
	{
		const int zi = (int)(idx / xy);
		const size_t rem = idx - (size_t)zi * xy;
		const int yi = (int)(rem / (size_t)xdim);
		const int xi = (int)(rem - (size_t)yi * (size_t)xdim);
		const double k = (double)(zi + startz);
		const double i = (double)(yi + starty);
		const double j = (double)(xi + startx);
		const double xp = m.a[0] * j + m.a[1] * i + m.a[2] * k;
		const double yp = m.a[3] * j + m.a[4] * i + m.a[5] * k;
		const double d = sqrt(xp * xp + yp * yp);
		const double r = sqrt(i * i + j * j + k * k);

		if (r < R1 && d < D1)
			continue;

		const double noise_val = (d_rand != NULL) ? (double)d_rand[idx] : bg_avg;
		if (r > R2 || d > D2)
		{
			d_img[idx] = (T)noise_val;
		}
		else
		{
			double nw1 = 0.0, nw2 = 0.0;
			if (r > R1) nw1 = 0.5 + 0.5 * cos((R2 - r) * inv_cw);
			if (d > D1) nw2 = 0.5 + 0.5 * cos((D2 - d) * inv_cw);
			const double nw = (nw1 > nw2) ? nw1 : nw2;
			d_img[idx] = (T)((1.0 - nw) * (double)d_img[idx] + nw * noise_val);
		}
	}
}

template <typename T>
bool launchSoftMaskHelixImpl(
	T *d_img, const T *d_random_img,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	const double a[9],
	double R1, double R2, double D1, double D2, double cosine_width,
	void *cuda_stream_ptr,
	double *d_partials_ext)
{
	if (!d_img || xdim <= 0 || ydim <= 0 || zdim <= 0)
		return false;
	cudaStream_t stream = (cuda_stream_ptr != NULL) ? *reinterpret_cast<cudaStream_t *>(cuda_stream_ptr) : (cudaStream_t)0;

	HelixMat9 m;
	for (int t = 0; t < 9; t++) m.a[t] = a[t];

	if (zdim == 1)
	{
		const size_t npix = (size_t)xdim * (size_t)ydim;
		int grid = (int)((npix + 255) / 256);
		if (grid < 1) grid = 1;
		if (grid > kHelixMaskMaxBlocks2D) grid = kHelixMaskMaxBlocks2D;

		if (d_random_img == NULL && d_partials_ext == NULL)
		{
			int cur_dev = 0;
			if (cudaGetDevice(&cur_dev) != cudaSuccess)
				return false;
			HelixMaskScratchCache &cache = getGlobalMaskScratch();
			std::lock_guard<std::mutex> lk(cache.mu);
			double *d_partials = cache.getPartialsLocked(cur_dev, stream);
			if (d_partials == NULL)
				return false;
			k_softMaskHelix2DPass1<T><<<grid, 256, 0, stream>>>(
				d_img, xdim, ydim, startx, starty, m,
				D1, D2, cosine_width, d_partials, grid);
			k_softMaskHelix2DPass2<T><<<grid, 256, 0, stream>>>(
				d_img, d_random_img, d_partials, grid,
				xdim, ydim, startx, starty, m,
				R1, R2, D1, D2, cosine_width);
			return cudaGetLastError() == cudaSuccess;
		}

		if (d_random_img == NULL)
		{
			k_softMaskHelix2DPass1<T><<<grid, 256, 0, stream>>>(
				d_img, xdim, ydim, startx, starty, m,
				D1, D2, cosine_width, d_partials_ext, grid);
		}
		k_softMaskHelix2DPass2<T><<<grid, 256, 0, stream>>>(
			d_img, d_random_img, d_partials_ext, grid,
			xdim, ydim, startx, starty, m,
			R1, R2, D1, D2, cosine_width);
		return cudaGetLastError() == cudaSuccess;
	}

	const size_t nvox = (size_t)xdim * (size_t)ydim * (size_t)zdim;
	int grid = (int)((nvox + 255) / 256);
	if (grid < 1) grid = 1;
	if (grid > kHelixMaskMaxBlocks3D) grid = kHelixMaskMaxBlocks3D;

	if (d_random_img == NULL && d_partials_ext == NULL)
	{
		int cur_dev = 0;
		if (cudaGetDevice(&cur_dev) != cudaSuccess)
			return false;
		HelixMaskScratchCache &cache = getGlobalMaskScratch();
		std::lock_guard<std::mutex> lk(cache.mu);
		double *d_partials = cache.getPartialsLocked(cur_dev, stream);
		if (d_partials == NULL)
			return false;
		k_softMaskHelix3DPass1<T><<<grid, 256, 0, stream>>>(
			d_img, xdim, ydim, zdim, startx, starty, startz, m,
			D1, D2, cosine_width, d_partials, grid);
		k_softMaskHelix3DPass2<T><<<grid, 256, 0, stream>>>(
			d_img, d_random_img, d_partials, grid,
			xdim, ydim, zdim, startx, starty, startz, m,
			R1, R2, D1, D2, cosine_width);
		return cudaGetLastError() == cudaSuccess;
	}

	if (d_random_img == NULL)
	{
		k_softMaskHelix3DPass1<T><<<grid, 256, 0, stream>>>(
			d_img, xdim, ydim, zdim, startx, starty, startz, m,
			D1, D2, cosine_width, d_partials_ext, grid);
	}
	k_softMaskHelix3DPass2<T><<<grid, 256, 0, stream>>>(
		d_img, d_random_img, d_partials_ext, grid,
		xdim, ydim, zdim, startx, starty, startz, m,
		R1, R2, D1, D2, cosine_width);
	return cudaGetLastError() == cudaSuccess;
}

// =========================================================================
// 2. FP64 GPU imposeHelicalSymmetryInRealSpace
// =========================================================================

__global__ void k_imposeHelicalSymRealSpaceFP64(
	const double * __restrict__ d_v,
	double * __restrict__ d_vout,
	const double * __restrict__ d_sin,
	const double * __restrict__ d_cos,
	int rec_len,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	double r_min, double r_max,
	double d_min, double d_max,
	double D_min, double D_max,
	double z_min, double z_max,
	double rise_pix,
	double cosine_width_pix)
{
	const size_t xy = (size_t)xdim * (size_t)ydim;
	const size_t nvox = xy * (size_t)zdim;
	const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
	if (idx >= nvox) return;

	const int zi_idx = (int)(idx / xy);
	const size_t rem = idx - (size_t)zi_idx * xy;
	const int yi_idx = (int)(rem / (size_t)xdim);
	const int xi_idx = (int)(rem - (size_t)yi_idx * (size_t)xdim);

	const double k = (double)(zi_idx + startz);
	const double i = (double)(yi_idx + starty);
	const double j = (double)(xi_idx + startx);

	const double dd = i * i + j * j;
	const double rr = dd + k * k;
	const double d = sqrt(dd);
	const double r = sqrt(rr);
	if (r > r_max || d < d_min || d > D_max)
	{
		d_vout[idx] = 0.0;
		return;
	}

	const int rot_max = -(int)ceil((k - z_max) / rise_pix);
	const int rot_min = -(int)floor((k - z_min) / rise_pix);
	if (rot_max < rot_min)
	{
		d_vout[idx] = 0.0;
		return;
	}

	double pix_sum = 0.0;
	double pix_weight = 0.0;
	for (int id = rot_min; id <= rot_max; id++)
	{
		const int aid = (id >= 0) ? id : -id;
		if (aid >= rec_len) continue;
		const double sin_val = (id >= 0) ? d_sin[aid] : -d_sin[aid];
		const double cos_val = d_cos[aid];

		const double zp = k + (double)id * rise_pix;
		const double yp = j * sin_val + i * cos_val;
		const double xp = j * cos_val - i * sin_val;

		const double fx_fl = floor(xp);
		const double fy_fl = floor(yp);
		const double fz_fl = floor(zp);
		const int x0 = (int)fx_fl - startx;
		const int y0 = (int)fy_fl - starty;
		const int z0 = (int)fz_fl - startz;
		const int x1 = x0 + 1;
		const int y1 = y0 + 1;
		const int z1 = z0 + 1;
		if (x0 < 0 || x1 >= xdim || y0 < 0 || y1 >= ydim || z0 < 0 || z1 >= zdim)
			continue;

		const double fx = xp - fx_fl;
		const double fy = yp - fy_fl;
		const double fz = zp - fz_fl;

		const size_t off00 = (size_t)z0 * xy + (size_t)y0 * (size_t)xdim;
		const size_t off01 = (size_t)z0 * xy + (size_t)y1 * (size_t)xdim;
		const size_t off10 = (size_t)z1 * xy + (size_t)y0 * (size_t)xdim;
		const size_t off11 = (size_t)z1 * xy + (size_t)y1 * (size_t)xdim;

		const double d000 = d_v[off00 + x0], d001 = d_v[off00 + x1];
		const double d010 = d_v[off01 + x0], d011 = d_v[off01 + x1];
		const double d100 = d_v[off10 + x0], d101 = d_v[off10 + x1];
		const double d110 = d_v[off11 + x0], d111 = d_v[off11 + x1];

		const double dx00 = d000 + (d001 - d000) * fx;
		const double dx01 = d100 + (d101 - d100) * fx;
		const double dx10 = d010 + (d011 - d010) * fx;
		const double dx11 = d110 + (d111 - d110) * fx;
		const double dxy0 = dx00 + (dx10 - dx00) * fy;
		const double dxy1 = dx01 + (dx11 - dx01) * fy;
		pix_sum += dxy0 + (dxy1 - dxy0) * fz;
		pix_weight += 1.0;
	}

	if (pix_weight > 0.9)
	{
		double val = pix_sum / pix_weight;
		if (!(d > d_max && d < D_min && r < r_min))
		{
			double w = 1.0;
			if (d < d_max)
				w = 0.5 + 0.5 * cos(PI * ((d_max - d) / cosine_width_pix));
			else if (d > D_min)
				w = 0.5 + 0.5 * cos(PI * ((d - D_min) / cosine_width_pix));
			if (r > r_min)
			{
				const double wr = 0.5 + 0.5 * cos(PI * ((r - r_min) / cosine_width_pix));
				if (wr < w) w = wr;
			}
			val *= w;
		}
		d_vout[idx] = val;
	}
	else
	{
		d_vout[idx] = 0.0;
	}
}

// =========================================================================
// 3. FP64 GPU Batched calcCCofHelicalSymmetry
// =========================================================================

__global__ void k_calcCCHelicalSymBatchFP64(
	const double * __restrict__ d_v,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	double r_min_pix, double r_max_pix,
	int startZ, int finishZ,
	const double * __restrict__ d_rise_pix,
	const double * __restrict__ d_twist_deg,
	int n_cand,
	double * __restrict__ d_out_dev,
	int * __restrict__ d_out_nr_vox)
{
	const int c = (int)blockIdx.x;
	if (c >= n_cand) return;

	const double rise_pix = fabs(d_rise_pix[c]);
	const double twist_rad = d_twist_deg[c] * (PI / 180.0);
	const int tid = (int)threadIdx.x;
	const int nthreads = (int)blockDim.x;

	const int k_hi = min(finishZ, startZ + (int)floor(rise_pix));
	const int nz_chunk = (k_hi >= startZ) ? (k_hi - startZ + 1) : 0;
	const size_t xy = (size_t)xdim * (size_t)ydim;
	const size_t chunk_vox = (size_t)nz_chunk * xy;

	double l_dev_sum = 0.0;
	double l_n_sum = 0.0;

	for (size_t idx = (size_t)tid; idx < chunk_vox; idx += (size_t)nthreads)
	{
		const int dk = (int)(idx / xy);
		const size_t rem = idx - (size_t)dk * xy;
		const int yi_idx = (int)(rem / (size_t)xdim);
		const int xi_idx = (int)(rem - (size_t)yi_idx * (size_t)xdim);

		const int k = startZ + dk;
		const int i = starty + yi_idx;
		const int j = startx + xi_idx;

		const double dist_r = sqrt((double)(i * i + j * j));
		if (dist_r < r_min_pix || dist_r > r_max_pix)
			continue;

		const size_t base_idx = (size_t)(k - startz) * xy + (size_t)yi_idx * (size_t)xdim + (size_t)xi_idx;
		const double v0 = d_v[base_idx];

		// Shifted variance around v0 (mathematically equivalent to E[x^2]-E[x]^2 with much better precision)
		double zp = (double)k;
		int rot_id = 0;
		double sum_d1 = 0.0;
		double sum_d2 = 0.0;
		double sum_n = 1.0;

		while (true)
		{
			zp += rise_pix;
			if (zp > (double)finishZ)
				break;
			rot_id++;
			double s_val, c_val;
			sincos((double)rot_id * twist_rad, &s_val, &c_val);
			const double xp = (double)j * c_val - (double)i * s_val;
			const double yp = (double)j * s_val + (double)i * c_val;

			const double fx_fl = floor(xp);
			const double fy_fl = floor(yp);
			const double fz_fl = floor(zp);
			const int x0 = (int)fx_fl - startx;
			const int y0 = (int)fy_fl - starty;
			const int z0 = (int)fz_fl - startz;
			const int x1 = x0 + 1, y1 = y0 + 1, z1 = z0 + 1;
			if (x0 < 0 || x1 >= xdim || y0 < 0 || y1 >= ydim || z0 < 0 || z1 >= zdim)
				continue;

			const double fx = xp - fx_fl;
			const double fy = yp - fy_fl;
			const double fz = zp - fz_fl;

			const size_t off00 = (size_t)z0 * xy + (size_t)y0 * (size_t)xdim;
			const size_t off01 = (size_t)z0 * xy + (size_t)y1 * (size_t)xdim;
			const size_t off10 = (size_t)z1 * xy + (size_t)y0 * (size_t)xdim;
			const size_t off11 = (size_t)z1 * xy + (size_t)y1 * (size_t)xdim;

			const double dx00 = d_v[off00 + x0] + (d_v[off00 + x1] - d_v[off00 + x0]) * fx;
			const double dx01 = d_v[off10 + x0] + (d_v[off10 + x1] - d_v[off10 + x0]) * fx;
			const double dx10 = d_v[off01 + x0] + (d_v[off01 + x1] - d_v[off01 + x0]) * fx;
			const double dx11 = d_v[off11 + x0] + (d_v[off11 + x1] - d_v[off11 + x0]) * fx;
			const double dxy0 = dx00 + (dx10 - dx00) * fy;
			const double dxy1 = dx01 + (dx11 - dx01) * fy;
			const double val = dxy0 + (dxy1 - dxy0) * fz;

			const double dv = val - v0;
			sum_d1 += dv;
			sum_d2 += dv * dv;
			sum_n += 1.0;
		}

		const double mean_d = sum_d1 / sum_n;
		double var = sum_d2 / sum_n - mean_d * mean_d;
		if (var < 0.0) var = 0.0;
		l_dev_sum += var;
		l_n_sum += 1.0;
	}

	__shared__ double s_dev[256];
	__shared__ double s_cnt[256];
	s_dev[tid] = l_dev_sum;
	s_cnt[tid] = l_n_sum;
	__syncthreads();
	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			s_dev[tid] += s_dev[tid + s];
			s_cnt[tid] += s_cnt[tid + s];
		}
		__syncthreads();
	}
	if (tid == 0)
	{
		if (s_cnt[0] > 0.9)
		{
			d_out_dev[c] = s_dev[0] / s_cnt[0];
			d_out_nr_vox[c] = (int)llround(s_cnt[0]);
		}
		else
		{
			d_out_dev[c] = 1e10;
			d_out_nr_vox[c] = 0;
		}
	}
}

// =========================================================================
// 4. FP64 GPU BackProjector::applyHelicalSymmetry (fused hh-inner)
// =========================================================================

struct HelicalSymOp
{
	double r00, r01, r10, r11;
	double twopi_zshift;
};

__global__ void k_applyHelicalSymmetry3DFP64(
	const cufftDoubleComplex * __restrict__ d_in_data,
	const double * __restrict__ d_in_weight,
	cufftDoubleComplex * __restrict__ d_out_data,
	double * __restrict__ d_out_weight,
	const HelicalSymOp * __restrict__ d_ops,
	int n_ops,
	int do_zshift,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	int rmax2)
{
	const size_t xy = (size_t)xdim * (size_t)ydim;
	const size_t nvox = xy * (size_t)zdim;
	const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
	if (idx >= nvox) return;

	cufftDoubleComplex acc_d = d_in_data[idx];
	double acc_w = d_in_weight[idx];

	const int zi_idx = (int)(idx / xy);
	const size_t rem = idx - (size_t)zi_idx * xy;
	const int yi_idx = (int)(rem / (size_t)xdim);
	const int xi_idx = (int)(rem - (size_t)yi_idx * (size_t)xdim);

	const double z = (double)(zi_idx + startz);
	const double y = (double)(yi_idx + starty);
	const double x = (double)(xi_idx + startx);

	if (x * x + y * y + z * z <= (double)rmax2)
	{
		for (int op = 0; op < n_ops; op++)
		{
			const HelicalSymOp o = d_ops[op];
			double xp = x * o.r00 + y * o.r01;
			double yp = x * o.r10 + y * o.r11;
			double zp = z;

			const bool is_neg_x = (xp < 0.0);
			if (is_neg_x)
			{
				xp = -xp;
				yp = -yp;
				zp = -zp;
			}

			const double fx_fl = floor(xp);
			const double fy_fl = floor(yp);
			const int x0 = (int)fx_fl;
			const int x1 = x0 + 1;
			const int y0 = (int)fy_fl - starty;
			const int y1 = y0 + 1;
			const int z0 = (int)floor(zp) - startz;
			if (x0 < 0 || x1 >= xdim || y0 < 0 || y1 >= ydim || z0 < 0 || z0 >= zdim)
				continue;

			const double fx = xp - fx_fl;
			const double fy = yp - fy_fl;

			const size_t row0 = (size_t)z0 * xy + (size_t)y0 * (size_t)xdim;
			const size_t row1 = (size_t)z0 * xy + (size_t)y1 * (size_t)xdim;

			const cufftDoubleComplex d00 = d_in_data[row0 + x0];
			const cufftDoubleComplex d01 = d_in_data[row0 + x1];
			const cufftDoubleComplex d10 = d_in_data[row1 + x0];
			const cufftDoubleComplex d11 = d_in_data[row1 + x1];

			const double dx0_r = d00.x + (d01.x - d00.x) * fx;
			const double dx0_i = d00.y + (d01.y - d00.y) * fx;
			const double dx1_r = d10.x + (d11.x - d10.x) * fx;
			const double dx1_i = d10.y + (d11.y - d10.y) * fx;

			double dr = dx0_r + (dx1_r - dx0_r) * fy;
			double di = dx0_i + (dx1_i - dx0_i) * fy;
			if (is_neg_x) di = -di;

			if (do_zshift)
			{
				double ps, pc;
				sincos(o.twopi_zshift * z, &ps, &pc);
				const double nr = pc * dr - ps * di;
				const double ni = pc * di + ps * dr;
				dr = nr;
				di = ni;
			}
			acc_d.x += dr;
			acc_d.y += di;

			const double w00 = d_in_weight[row0 + x0];
			const double w01 = d_in_weight[row0 + x1];
			const double w10 = d_in_weight[row1 + x0];
			const double w11 = d_in_weight[row1 + x1];
			const double wx0 = w00 + (w01 - w00) * fx;
			const double wx1 = w10 + (w11 - w10) * fx;
			acc_w += wx0 + (wx1 - wx0) * fy;
		}
	}

	d_out_data[idx] = acc_d;
	d_out_weight[idx] = acc_w;
}

} // anonymous namespace

void releaseHelixDeviceCaches(int dev_id)
{
	getGlobalMaskScratch().release(dev_id);
	getGlobalSymScratchPool().releaseDevice(dev_id);
}

bool cudaSoftMaskOutsideMapForHelixF32(
	float *d_img, const float *d_random_img,
	int xdim, int ydim, int zdim, int startx, int starty, int startz,
	const double a[9], double R1, double R2, double D1, double D2, double cosine_width,
	void *cuda_stream_ptr,
	double *d_partials_ext)
{
	return launchSoftMaskHelixImpl<float>(
		d_img, d_random_img, xdim, ydim, zdim, startx, starty, startz,
		a, R1, R2, D1, D2, cosine_width, cuda_stream_ptr, d_partials_ext);
}

bool cudaSoftMaskOutsideMapForHelixF64(
	double *d_img, const double *d_random_img,
	int xdim, int ydim, int zdim, int startx, int starty, int startz,
	const double a[9], double R1, double R2, double D1, double D2, double cosine_width,
	void *cuda_stream_ptr,
	double *d_partials_ext)
{
	return launchSoftMaskHelixImpl<double>(
		d_img, d_random_img, xdim, ydim, zdim, startx, starty, startz,
		a, R1, R2, D1, D2, cosine_width, cuda_stream_ptr, d_partials_ext);
}

bool cudaImposeHelicalSymmetryInRealSpaceFP64(
	const RFLOAT *h_v_in,
	RFLOAT *h_v_out,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	double r_min, double r_max,
	double d_min, double d_max,
	double D_min, double D_max,
	double z_min, double z_max,
	double rise_pix, double twist_deg,
	double cosine_width_pix,
	int gpu_dev_id)
{
	if (!h_v_in || !h_v_out || xdim <= 0 || ydim <= 0 || zdim <= 0 || rise_pix <= 0.0)
		return false;

	ScopedHelixDeviceGuard guard(gpu_dev_id);
	if (!guard.valid)
		return false;

	int cur_dev = 0;
	if (cudaGetDevice(&cur_dev) != cudaSuccess)
		return false;

	const size_t nvox = (size_t)xdim * (size_t)ydim * (size_t)zdim;
	const size_t vol_bytes = nvox * sizeof(double);
	const int rec_len = 2 + (int)std::ceil(((double)zdim + 2.0) / rise_pix);
	const size_t tab_bytes = (size_t)rec_len * sizeof(double);

	ScopedHelixSymSlot slot_guard(cur_dev);
	HelixSymScratchDevice &scratch = *slot_guard.slot;
	if (!scratch.ensureImposeVol(vol_bytes, 2 * tab_bytes) || !scratch.ensureTab(tab_bytes))
		return false;

	std::vector<double> h_sin((size_t)rec_len), h_cos((size_t)rec_len);
	for (int id = 0; id < rec_len; id++)
	{
		const double ang = ((double)id * twist_deg) * (PI / 180.0);
		h_sin[id] = std::sin(ang);
		h_cos[id] = std::cos(ang);
	}

	bool ok = uploadRfloatVolToDeviceFP64(scratch.d_v, h_v_in, nvox, scratch);
	if (ok)
	{
		ok = (cudaMemcpy(scratch.d_sin, h_sin.data(), tab_bytes, cudaMemcpyHostToDevice) == cudaSuccess) &&
		     (cudaMemcpy(scratch.d_cos, h_cos.data(), tab_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
	}
	if (ok)
	{
		const int threads = 256;
		const unsigned int blocks = (unsigned int)((nvox + (size_t)threads - 1) / (size_t)threads);
		k_imposeHelicalSymRealSpaceFP64<<<blocks, threads>>>(
			scratch.d_v, scratch.d_vout, scratch.d_sin, scratch.d_cos, rec_len,
			xdim, ydim, zdim, startx, starty, startz,
			r_min, r_max, d_min, d_max, D_min, D_max,
			z_min, z_max, rise_pix, cosine_width_pix);
		ok = (cudaGetLastError() == cudaSuccess) && (cudaDeviceSynchronize() == cudaSuccess);
	}
	if (ok)
	{
		ok = downloadDeviceFP64ToRfloatVol(h_v_out, scratch.d_vout, nvox, scratch);
	}

	if (vol_bytes > kHelixPersistVolCapBytes)
		scratch.freeVolBuffers();
	return ok;
}

struct CudaHelixSearchSession::Impl
{
	int dev_id = -1;
	int xdim = 0, ydim = 0, zdim = 0;
	int startx = 0, starty = 0, startz = 0;
	size_t vol_bytes = 0;
	double *d_v = NULL;
	HelixSymScratchDevice *slot = NULL;
	bool uses_scratch = false;
	bool ready = false;
};

CudaHelixSearchSession::CudaHelixSearchSession() : impl_(NULL) {}

CudaHelixSearchSession::~CudaHelixSearchSession()
{
	release();
}

bool CudaHelixSearchSession::isReady() const
{
	return impl_ != NULL && impl_->ready;
}

void CudaHelixSearchSession::release()
{
	if (!impl_)
		return;
	if (impl_->ready && isCudaRuntimeAlive())
	{
		ScopedHelixDeviceGuard guard(impl_->dev_id);
		if (guard.valid)
		{
			if (impl_->uses_scratch)
			{
				if (impl_->slot != NULL && impl_->vol_bytes > kHelixPersistVolCapBytes)
					impl_->slot->freeSearchBuffer();
			}
			else if (impl_->d_v != NULL)
			{
				cudaFree(impl_->d_v);
			}
		}
	}
	if (impl_->slot != NULL)
	{
		getGlobalSymScratchPool().releaseSlot(impl_->slot);
		impl_->slot = NULL;
	}
	delete impl_;
	impl_ = NULL;
}

bool CudaHelixSearchSession::init(
	const RFLOAT *h_v_in,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	int gpu_dev_id)
{
	release();
	if (!h_v_in || xdim <= 0 || ydim <= 0 || zdim <= 0)
		return false;

	ScopedHelixDeviceGuard guard(gpu_dev_id);
	if (!guard.valid)
		return false;

	int cur_dev = 0;
	if (cudaGetDevice(&cur_dev) != cudaSuccess)
		return false;

	const size_t nvox = (size_t)xdim * (size_t)ydim * (size_t)zdim;
	const size_t vol_bytes = nvox * sizeof(double);
	HelixSymScratchDevice *slot = getGlobalSymScratchPool().acquire(cur_dev);

	double *d_v = NULL;
	bool uses_scratch = false;
	if (vol_bytes <= kHelixPersistVolCapBytes)
	{
		if (!slot->ensureSearchVol(vol_bytes, 64ULL * 1024ULL))
		{
			getGlobalSymScratchPool().releaseSlot(slot);
			return false;
		}
		d_v = slot->d_v_search;
		uses_scratch = true;
	}
	else
	{
		size_t free_b = 0, total_b = 0;
		if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < vol_bytes + (64ULL << 20))
		{
			getGlobalSymScratchPool().releaseSlot(slot);
			return false;
		}
		if (cudaMalloc(&d_v, vol_bytes) != cudaSuccess)
		{
			cudaGetLastError();
			getGlobalSymScratchPool().releaseSlot(slot);
			return false;
		}
	}

	if (!uploadRfloatVolToDeviceFP64(d_v, h_v_in, nvox, *slot))
	{
		if (!uses_scratch)
			cudaFree(d_v);
		getGlobalSymScratchPool().releaseSlot(slot);
		return false;
	}

	impl_ = new Impl();
	impl_->dev_id = cur_dev;
	impl_->xdim = xdim;
	impl_->ydim = ydim;
	impl_->zdim = zdim;
	impl_->startx = startx;
	impl_->starty = starty;
	impl_->startz = startz;
	impl_->vol_bytes = vol_bytes;
	impl_->d_v = d_v;
	impl_->slot = slot;
	impl_->uses_scratch = uses_scratch;
	impl_->ready = true;
	return true;
}

bool CudaHelixSearchSession::evalBatch(
	double r_min_pix, double r_max_pix,
	int startZ, int finishZ,
	const double *h_rise_pix,
	const double *h_twist_deg,
	int n_cand,
	double *h_out_dev,
	int *h_out_nr_vox)
{
	if (!impl_ || !impl_->ready || !impl_->slot || !h_rise_pix || !h_twist_deg || !h_out_dev || !h_out_nr_vox || n_cand <= 0)
		return false;
	for (int c = 0; c < n_cand; c++)
	{
		if (!std::isfinite(h_rise_pix[c]) || std::fabs(h_rise_pix[c]) < 1e-6 || !std::isfinite(h_twist_deg[c]))
			return false;
	}

	ScopedHelixDeviceGuard guard(impl_->dev_id);
	if (!guard.valid)
		return false;

	HelixSymScratchDevice &scratch = *impl_->slot;
	if (!scratch.ensureCand((size_t)n_cand))
		return false;

	const size_t cand_d_bytes = (size_t)n_cand * sizeof(double);
	const size_t cand_i_bytes = (size_t)n_cand * sizeof(int);

	bool ok = (cudaMemcpy(scratch.d_rise, h_rise_pix, cand_d_bytes, cudaMemcpyHostToDevice) == cudaSuccess) &&
	          (cudaMemcpy(scratch.d_twist, h_twist_deg, cand_d_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
	if (ok)
	{
		k_calcCCHelicalSymBatchFP64<<<(unsigned int)n_cand, 256>>>(
			impl_->d_v, impl_->xdim, impl_->ydim, impl_->zdim,
			impl_->startx, impl_->starty, impl_->startz,
			r_min_pix, r_max_pix, startZ, finishZ,
			scratch.d_rise, scratch.d_twist, n_cand,
			scratch.d_dev, scratch.d_nvox);
		ok = (cudaGetLastError() == cudaSuccess) && (cudaDeviceSynchronize() == cudaSuccess);
	}
	if (ok)
	{
		ok = (cudaMemcpy(h_out_dev, scratch.d_dev, cand_d_bytes, cudaMemcpyDeviceToHost) == cudaSuccess) &&
		     (cudaMemcpy(h_out_nr_vox, scratch.d_nvox, cand_i_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
	}
	return ok;
}

bool cudaCalcCCofHelicalSymmetryBatchFP64(
	const RFLOAT *h_v_in,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	double r_min_pix, double r_max_pix,
	int startZ, int finishZ,
	const double *h_rise_pix,
	const double *h_twist_deg,
	int n_cand,
	double *h_out_dev,
	int *h_out_nr_vox,
	int gpu_dev_id)
{
	CudaHelixSearchSession session;
	if (!session.init(h_v_in, xdim, ydim, zdim, startx, starty, startz, gpu_dev_id))
		return false;
	return session.evalBatch(
		r_min_pix, r_max_pix, startZ, finishZ,
		h_rise_pix, h_twist_deg, n_cand,
		h_out_dev, h_out_nr_vox);
}

bool cudaApplyHelicalSymmetry3D(
	const Complex *h_data_in,
	const RFLOAT *h_weight_in,
	Complex *h_data_out,
	RFLOAT *h_weight_out,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	int rmax2,
	int ori_size,
	double padding_factor,
	int nr_helical_asu,
	double helical_twist,
	double helical_rise,
	int gpu_dev_id)
{
	if (!h_data_in || !h_weight_in || !h_data_out || !h_weight_out ||
	    nr_helical_asu < 2 || xdim <= 0 || ydim <= 0 || zdim <= 0)
		return false;

	ScopedHelixDeviceGuard guard(gpu_dev_id);
	if (!guard.valid)
		return false;

	const size_t nvox = (size_t)xdim * (size_t)ydim * (size_t)zdim;
	const size_t cpx_bytes = nvox * sizeof(cufftDoubleComplex);
	const size_t w_bytes = nvox * sizeof(double);

	const int h_min = -nr_helical_asu / 2;
	const int h_max = -h_min + (nr_helical_asu % 2);
	const int do_zshift = (std::fabs(helical_rise) > 0.0) ? 1 : 0;

	std::vector<HelicalSymOp> h_ops;
	h_ops.reserve((size_t)nr_helical_asu);
	for (int hh = h_min; hh < h_max; hh++)
	{
		if (hh == 0) continue;
		const double ang_rad = ((double)hh * (-helical_twist)) * (PI / 180.0);
		double ca = std::cos(ang_rad);
		double sa = std::sin(ang_rad);
		if (std::fabs(ca) < XMIPP_EQUAL_ACCURACY) ca = 0.0;
		if (std::fabs(sa) < XMIPP_EQUAL_ACCURACY) sa = 0.0;
		HelicalSymOp op;
		// Matches rotation3DMatrix(rot_ang, 'Z', R) in src/transformations.cpp:
		// R(0,0)=ca, R(0,1)=-sa, R(1,0)=sa, R(1,1)=ca
		op.r00 = ca;
		op.r01 = -sa;
		op.r10 = sa;
		op.r11 = ca;
		op.twopi_zshift = do_zshift
			? (2.0 * PI * ((double)hh * helical_rise) / (-(double)ori_size * padding_factor))
			: 0.0;
		h_ops.push_back(op);
	}
	if (h_ops.empty())
		return false;

	size_t free_b = 0, total_b = 0;
	const size_t need_bytes = 2 * (cpx_bytes + w_bytes) + h_ops.size() * sizeof(HelicalSymOp) + (64ULL << 20);
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < need_bytes)
		return false;

	cufftDoubleComplex *d_in_d = NULL, *d_out_d = NULL;
	double *d_in_w = NULL, *d_out_w = NULL;
	HelicalSymOp *d_ops = NULL;

	bool ok = (cudaMalloc(&d_in_d, cpx_bytes) == cudaSuccess) &&
	          (cudaMalloc(&d_out_d, cpx_bytes) == cudaSuccess) &&
	          (cudaMalloc(&d_in_w, w_bytes) == cudaSuccess) &&
	          (cudaMalloc(&d_out_w, w_bytes) == cudaSuccess) &&
	          (cudaMalloc(&d_ops, h_ops.size() * sizeof(HelicalSymOp)) == cudaSuccess);

	if (ok)
	{
#ifndef RELION_SINGLE_PRECISION
		ok = (cudaMemcpy(d_in_d, h_data_in, cpx_bytes, cudaMemcpyHostToDevice) == cudaSuccess) &&
		     (cudaMemcpy(d_in_w, h_weight_in, w_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
#else
		std::unique_ptr<HelixHostCpx64[]> tmp_d(new HelixHostCpx64[nvox]);
		std::unique_ptr<double[]> tmp_w(new double[nvox]);
		for (size_t i = 0; i < nvox; i++)
		{
			tmp_d[i].x = (double)h_data_in[i].real;
			tmp_d[i].y = (double)h_data_in[i].imag;
			tmp_w[i] = (double)h_weight_in[i];
		}
		ok = (cudaMemcpy(d_in_d, tmp_d.get(), cpx_bytes, cudaMemcpyHostToDevice) == cudaSuccess) &&
		     (cudaMemcpy(d_in_w, tmp_w.get(), w_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
#endif
	}
	if (ok)
	{
		ok = (cudaMemcpy(d_ops, h_ops.data(), h_ops.size() * sizeof(HelicalSymOp), cudaMemcpyHostToDevice) == cudaSuccess);
	}
	if (ok)
	{
		const int threads = 256;
		const unsigned int blocks = (unsigned int)((nvox + (size_t)threads - 1) / (size_t)threads);
		k_applyHelicalSymmetry3DFP64<<<blocks, threads>>>(
			d_in_d, d_in_w, d_out_d, d_out_w, d_ops, (int)h_ops.size(), do_zshift,
			xdim, ydim, zdim, startx, starty, startz, rmax2);
		ok = (cudaGetLastError() == cudaSuccess) && (cudaDeviceSynchronize() == cudaSuccess);
	}
	if (ok)
	{
#ifndef RELION_SINGLE_PRECISION
		ok = (cudaMemcpy(h_data_out, d_out_d, cpx_bytes, cudaMemcpyDeviceToHost) == cudaSuccess) &&
		     (cudaMemcpy(h_weight_out, d_out_w, w_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
#else
		std::unique_ptr<HelixHostCpx64[]> tmp_d(new HelixHostCpx64[nvox]);
		std::unique_ptr<double[]> tmp_w(new double[nvox]);
		ok = (cudaMemcpy(tmp_d.get(), d_out_d, cpx_bytes, cudaMemcpyDeviceToHost) == cudaSuccess) &&
		     (cudaMemcpy(tmp_w.get(), d_out_w, w_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
		if (ok)
		{
			for (size_t i = 0; i < nvox; i++)
			{
				h_data_out[i].real = (RFLOAT)tmp_d[i].x;
				h_data_out[i].imag = (RFLOAT)tmp_d[i].y;
				h_weight_out[i] = (RFLOAT)tmp_w[i];
			}
		}
#endif
	}

	if (d_ops) cudaFree(d_ops);
	if (d_out_w) cudaFree(d_out_w);
	if (d_in_w) cudaFree(d_in_w);
	if (d_out_d) cudaFree(d_out_d);
	if (d_in_d) cudaFree(d_in_d);
	return ok;
}

} // namespace relion_helix
