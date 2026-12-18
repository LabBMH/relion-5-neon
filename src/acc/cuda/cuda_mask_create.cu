// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Exact-FP64 GPU acceleration for relion_mask_create (strictly opt-in via --gpu).
 *
 ***************************************************************************/
#include "src/acc/cuda/cuda_mask_create.h"

#ifdef _CUDA_ENABLED

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <vector>
#include "src/acc/cuda/cuda_reconstruct.h"

namespace
{

static constexpr uint32_t CUDA_MASK_SEM_MAGIC = 0x4D41534Bu; // 'MASK'
static constexpr double MASK_PI = PI;
static constexpr int REDUCE_THREADS = 256;
static constexpr int SEDT_THREADS = 128;

enum SedtWriteMode
{
	SEDT_MODE_EXTEND    = 0,
	SEDT_MODE_SHRINK    = 1,
	SEDT_MODE_SOFT_EDGE = 2
};

// -------------------- Exact FP64 Low-Pass & Unpack Kernels --------------------

// Exact match to lowPassFilterMap(FT, ori_size, low_pass, angpix, filter_edge_width, false)
// in src/fftw.cpp, with forward FFT normalization (1 / (Z * Y * X)) folded in identically to
// FourierTransformer::Transform(FFTW_FORWARD) followed by lowPassFilterMap(FT).
__global__ void k_lowPassFilter3D(
	cufftDoubleComplex * __restrict__ d_ft,
	int Z,
	int Y,
	int fxdim,
	int ori_size,
	double edge_low,
	double edge_high,
	double edge_width,
	double inv_total)
{
	const size_t yx_f = static_cast<size_t>(Y) * static_cast<size_t>(fxdim);
	const size_t total_f = static_cast<size_t>(Z) * yx_f;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const double ori_d = static_cast<double>(ori_size);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total_f; idx += stride)
	{
		const int k = static_cast<int>(idx / yx_f);
		const size_t rem = idx - static_cast<size_t>(k) * yx_f;
		const int i = static_cast<int>(rem / static_cast<size_t>(fxdim));
		const int j = static_cast<int>(rem - static_cast<size_t>(i) * static_cast<size_t>(fxdim));

		const int kp = (k < fxdim) ? k : (k - Z);
		const int ip = (i < fxdim) ? i : (i - Y);
		const double r2 = static_cast<double>(kp) * static_cast<double>(kp)
		                + static_cast<double>(ip) * static_cast<double>(ip)
		                + static_cast<double>(j)  * static_cast<double>(j);
		const double res = sqrt(r2) / ori_d;

		if (res < edge_low)
		{
			cufftDoubleComplex c = d_ft[idx];
			c.x *= inv_total;
			c.y *= inv_total;
			d_ft[idx] = c;
		}
		else if (res > edge_high)
		{
			cufftDoubleComplex z;
			z.x = 0.0;
			z.y = 0.0;
			d_ft[idx] = z;
		}
		else
		{
			const double w = 0.5 + 0.5 * cos(MASK_PI * (res - edge_low) / edge_width);
			cufftDoubleComplex c = d_ft[idx];
			c.x = (c.x * inv_total) * w;
			c.y = (c.y * inv_total) * w;
			d_ft[idx] = c;
		}
	}
}

__global__ void k_unpackPitchedToCompact3D(
	const double * __restrict__ d_pitched,
	double * __restrict__ d_compact,
	int Z,
	int Y,
	int X,
	int real_pitch)
{
	const size_t total = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(X);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const size_t x_sz = static_cast<size_t>(X);
	const size_t pitch_sz = static_cast<size_t>(real_pitch);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const size_t row = idx / x_sz;
		const size_t x = idx - row * x_sz;
		d_compact[idx] = d_pitched[row * pitch_sz + x];
	}
}

// -------------------- Stage A: Binarization (+ Optional Boolean Op) --------------------

__global__ void k_binarize3D(
	double * __restrict__ d_vol,
	size_t total,
	double threshold,
	unsigned long long * __restrict__ d_cnt_ones)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	unsigned long long local_ones = 0ULL;

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		if (d_vol[idx] >= threshold)
		{
			d_vol[idx] = 1.0;
			local_ones++;
		}
		else
		{
			d_vol[idx] = 0.0;
		}
	}

	__shared__ unsigned long long s_cnt[REDUCE_THREADS];
	const int tid = threadIdx.x;
	s_cnt[tid] = local_ones;
	__syncthreads();

	for (int s = REDUCE_THREADS / 2; s > 0; s >>= 1)
	{
		if (tid < s)
			s_cnt[tid] += s_cnt[tid + s];
		__syncthreads();
	}

	if (tid == 0 && s_cnt[0] > 0ULL)
		atomicAdd(d_cnt_ones, s_cnt[0]);
}

__global__ void k_boolAndBinarize3D(
	double * __restrict__ d_vol,
	const double * __restrict__ d_bool,
	size_t chunk_len,
	int bool_op,
	double threshold,
	unsigned long long * __restrict__ d_cnt_ones)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	unsigned long long local_ones = 0ULL;

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < chunk_len; idx += stride)
	{
		const double vin = d_vol[idx];
		const double vbp = d_bool[idx];
		bool cond = false;
		if (bool_op == CUDA_MASK_BOOL_AND)
			cond = (vbp > threshold && vin > threshold);
		else if (bool_op == CUDA_MASK_BOOL_OR)
			cond = (vbp > threshold || vin > threshold);
		else if (bool_op == CUDA_MASK_BOOL_AND_NOT)
			cond = (vin > threshold && vbp < threshold);
		else // CUDA_MASK_BOOL_OR_NOT
			cond = (vin > threshold || vbp < threshold);

		const double vcomb = cond ? (threshold + 1.0) : (threshold - 1.0);
		if (vcomb >= threshold)
		{
			d_vol[idx] = 1.0;
			local_ones++;
		}
		else
		{
			d_vol[idx] = 0.0;
		}
	}

	__shared__ unsigned long long s_cnt[REDUCE_THREADS];
	const int tid = threadIdx.x;
	s_cnt[tid] = local_ones;
	__syncthreads();

	for (int s = REDUCE_THREADS / 2; s > 0; s >>= 1)
	{
		if (tid < s)
			s_cnt[tid] += s_cnt[tid + s];
		__syncthreads();
	}

	if (tid == 0 && s_cnt[0] > 0ULL)
		atomicAdd(d_cnt_ones, s_cnt[0]);
}

// -------------------- Exact 3D Separable Euclidean Distance Transform --------------------

__device__ __forceinline__ int64_t gpuFloorDivI64(int64_t num, int64_t den)
{
	int64_t q = num / den;
	int64_t r = num % den;
	if (r < 0)
		q -= 1;
	return q;
}

// Pass 1 (X): 1 thread per (z, y) row -> exact 1D squared distance along X stored in d_D.
template <typename T>
__global__ void k_sedtPass1X(
	const double * __restrict__ d_vol,
	T * __restrict__ d_D,
	int Z,
	int Y,
	int X,
	bool feature_is_one,
	int64_t inf_1d,
	int64_t inf_d2)
{
	const size_t total_rows = static_cast<size_t>(Z) * static_cast<size_t>(Y);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < total_rows; row += stride)
	{
		const size_t row_off = row * static_cast<size_t>(X);
		const double *row_m = d_vol + row_off;
		T *row_d = d_D + row_off;

		int first_feat = -1;
		int64_t dist = inf_1d;
		for (int x = 0; x < X; x++)
		{
			const double v = row_m[x];
			const bool is_feat = feature_is_one ? (v > 0.999) : (v < 0.001);
			if (is_feat)
			{
				if (first_feat < 0)
					first_feat = x;
				dist = 0;
				row_d[x] = static_cast<T>(0);
			}
			else if (first_feat < 0)
			{
				row_d[x] = static_cast<T>(inf_d2);
			}
			else
			{
				if (dist < inf_1d)
					dist++;
				row_d[x] = static_cast<T>(dist);
			}
		}

		if (first_feat < 0)
			continue; // Entire row already filled with inf_d2

		dist = inf_1d;
		for (int x = X - 1; x >= 0; x--)
		{
			int64_t best;
			if (x < first_feat)
			{
				if (dist < inf_1d)
					dist++;
				best = dist;
			}
			else
			{
				const int64_t fwd = static_cast<int64_t>(row_d[x]);
				if (fwd == 0)
					dist = 0;
				else if (dist < inf_1d)
					dist++;
				best = (dist < fwd) ? dist : fwd;
			}

			if (best >= inf_1d)
			{
				row_d[x] = static_cast<T>(inf_d2);
			}
			else
			{
				const int64_t d2 = best * best;
				row_d[x] = static_cast<T>((d2 < inf_d2) ? d2 : inf_d2);
			}
		}
	}
}

// Pass 2 (Y): 1 thread per (z, x) column -> exact 1D Meijster lower-envelope along Y (in-place on d_D).
// Adjacent threads in a warp map to adjacent x for coalesced d_D and workspace (d_s, d_t, d_gs) access.
template <typename T>
__global__ void k_sedtPass2Y(
	T * __restrict__ d_D,
	int32_t * __restrict__ d_s,
	int32_t * __restrict__ d_t,
	T * __restrict__ d_gs,
	int Z,
	int Y,
	int X,
	int64_t inf_d2)
{
	const size_t total_cols = static_cast<size_t>(Z) * static_cast<size_t>(X);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const size_t xy_size = static_cast<size_t>(Y) * static_cast<size_t>(X);
	const size_t x_sz = static_cast<size_t>(X);
	const size_t ws_base = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(Y) * static_cast<size_t>(blockDim.x)
	                     + static_cast<size_t>(threadIdx.x);
	const size_t ws_stride = static_cast<size_t>(blockDim.x);

	for (size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; col < total_cols; col += stride)
	{
		const int z = static_cast<int>(col / x_sz);
		const int x = static_cast<int>(col - static_cast<size_t>(z) * x_sz);
		T *col_ptr = d_D + static_cast<size_t>(z) * xy_size + static_cast<size_t>(x);

		int q = -1;
		for (int u = 0; u < Y; u++)
		{
			const int64_t gu = static_cast<int64_t>(col_ptr[static_cast<size_t>(u) * x_sz]);
			if (gu >= inf_d2)
				continue;

			while (q >= 0)
			{
				const size_t q_off = ws_base + static_cast<size_t>(q) * ws_stride;
				const int64_t sq = static_cast<int64_t>(d_s[q_off]);
				const int64_t tq = static_cast<int64_t>(d_t[q_off]);
				const int64_t gsq = static_cast<int64_t>(d_gs[q_off]);
				const int64_t d1 = tq - sq;
				const int64_t d2 = tq - static_cast<int64_t>(u);
				if (gsq + d1 * d1 > gu + d2 * d2)
					q--;
				else
					break;
			}

			if (q < 0)
			{
				q = 0;
				d_s[ws_base] = u;
				d_t[ws_base] = 0;
				d_gs[ws_base] = static_cast<T>(gu);
			}
			else
			{
				const size_t q_off = ws_base + static_cast<size_t>(q) * ws_stride;
				const int64_t sq = static_cast<int64_t>(d_s[q_off]);
				const int64_t gsq = static_cast<int64_t>(d_gs[q_off]);
				const int64_t num = static_cast<int64_t>(u) * static_cast<int64_t>(u) - sq * sq + gu - gsq;
				const int64_t w = 1 + gpuFloorDivI64(num, 2LL * (static_cast<int64_t>(u) - sq));
				if (w < static_cast<int64_t>(Y))
				{
					q++;
					const size_t qn_off = ws_base + static_cast<size_t>(q) * ws_stride;
					d_s[qn_off] = u;
					d_t[qn_off] = static_cast<int32_t>(w);
					d_gs[qn_off] = static_cast<T>(gu);
				}
			}
		}

		if (q < 0)
			continue; // All elements in col_ptr already equal inf_d2

		size_t q_off = ws_base + static_cast<size_t>(q) * ws_stride;
		int64_t sq = static_cast<int64_t>(d_s[q_off]);
		int32_t tq = d_t[q_off];
		int64_t gsq = static_cast<int64_t>(d_gs[q_off]);

		for (int u = Y - 1; u >= 0; u--)
		{
			const int64_t du = static_cast<int64_t>(u) - sq;
			const int64_t d2 = gsq + du * du;
			col_ptr[static_cast<size_t>(u) * x_sz] = static_cast<T>((d2 < inf_d2) ? d2 : inf_d2);
			if (u == tq)
			{
				q--;
				if (q >= 0)
				{
					q_off = ws_base + static_cast<size_t>(q) * ws_stride;
					sq = static_cast<int64_t>(d_s[q_off]);
					tq = d_t[q_off];
					gsq = static_cast<int64_t>(d_gs[q_off]);
				}
			}
		}
	}
}

// Pass 3 (Z): 1 thread per (y, x) pencil -> exact 1D Meijster lower-envelope along Z,
// writing directly into d_vol for Stage B (extend/shrink) or Stage C (raised-cosine soft edge).
template <typename T, int Mode>
__global__ void k_sedtPass3Z(
	const T * __restrict__ d_D,
	double * __restrict__ d_vol,
	int32_t * __restrict__ d_s,
	int32_t * __restrict__ d_t,
	T * __restrict__ d_gs,
	int Z,
	int Y,
	int X,
	int64_t inf_d2,
	double threshold_r2,
	double width_soft_edge,
	const double * __restrict__ d_cos_lut,
	size_t cos_lut_len,
	unsigned long long * __restrict__ d_flipped)
{
	const size_t xy_size = static_cast<size_t>(Y) * static_cast<size_t>(X);
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	const size_t ws_base = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(Z) * static_cast<size_t>(blockDim.x)
	                     + static_cast<size_t>(threadIdx.x);
	const size_t ws_stride = static_cast<size_t>(blockDim.x);

	unsigned long long local_flipped = 0ULL;

	for (size_t p_idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; p_idx < xy_size; p_idx += stride)
	{
		const T *pen_d = d_D + p_idx;
		double *pen_v = d_vol + p_idx;

		int q = -1;
		for (int u = 0; u < Z; u++)
		{
			const int64_t gu = static_cast<int64_t>(pen_d[static_cast<size_t>(u) * xy_size]);
			if (gu >= inf_d2)
				continue;

			while (q >= 0)
			{
				const size_t q_off = ws_base + static_cast<size_t>(q) * ws_stride;
				const int64_t sq = static_cast<int64_t>(d_s[q_off]);
				const int64_t tq = static_cast<int64_t>(d_t[q_off]);
				const int64_t gsq = static_cast<int64_t>(d_gs[q_off]);
				const int64_t d1 = tq - sq;
				const int64_t d2 = tq - static_cast<int64_t>(u);
				if (gsq + d1 * d1 > gu + d2 * d2)
					q--;
				else
					break;
			}

			if (q < 0)
			{
				q = 0;
				d_s[ws_base] = u;
				d_t[ws_base] = 0;
				d_gs[ws_base] = static_cast<T>(gu);
			}
			else
			{
				const size_t q_off = ws_base + static_cast<size_t>(q) * ws_stride;
				const int64_t sq = static_cast<int64_t>(d_s[q_off]);
				const int64_t gsq = static_cast<int64_t>(d_gs[q_off]);
				const int64_t num = static_cast<int64_t>(u) * static_cast<int64_t>(u) - sq * sq + gu - gsq;
				const int64_t w = 1 + gpuFloorDivI64(num, 2LL * (static_cast<int64_t>(u) - sq));
				if (w < static_cast<int64_t>(Z))
				{
					q++;
					const size_t qn_off = ws_base + static_cast<size_t>(q) * ws_stride;
					d_s[qn_off] = u;
					d_t[qn_off] = static_cast<int32_t>(w);
					d_gs[qn_off] = static_cast<T>(gu);
				}
			}
		}

		if (q < 0)
			continue;

		size_t q_off = ws_base + static_cast<size_t>(q) * ws_stride;
		int64_t sq = static_cast<int64_t>(d_s[q_off]);
		int32_t tq = d_t[q_off];
		int64_t gsq = static_cast<int64_t>(d_gs[q_off]);

		for (int u = Z - 1; u >= 0; u--)
		{
			const int64_t du = static_cast<int64_t>(u) - sq;
			const int64_t d2 = gsq + du * du;
			if (d2 > 0 && d2 < inf_d2 && static_cast<double>(d2) < threshold_r2)
			{
				const size_t v_off = static_cast<size_t>(u) * xy_size;
				if (Mode == SEDT_MODE_EXTEND)
				{
					pen_v[v_off] = 1.0;
					local_flipped++;
				}
				else if (Mode == SEDT_MODE_SHRINK)
				{
					pen_v[v_off] = 0.0;
					local_flipped++;
				}
				else // SEDT_MODE_SOFT_EDGE
				{
					if (static_cast<size_t>(d2) < cos_lut_len)
						pen_v[v_off] = d_cos_lut[d2];
					else
						pen_v[v_off] = 0.5 + 0.5 * cos(MASK_PI * sqrt(static_cast<double>(d2)) / width_soft_edge);
				}
			}

			if (u == tq)
			{
				q--;
				if (q >= 0)
				{
					q_off = ws_base + static_cast<size_t>(q) * ws_stride;
					sq = static_cast<int64_t>(d_s[q_off]);
					tq = d_t[q_off];
					gsq = static_cast<int64_t>(d_gs[q_off]);
				}
			}
		}
	}

	if (Mode != SEDT_MODE_SOFT_EDGE && d_flipped != NULL)
	{
		__shared__ unsigned long long s_cnt[SEDT_THREADS];
		const int tid = threadIdx.x;
		s_cnt[tid] = local_flipped;
		__syncthreads();

		for (int s = SEDT_THREADS / 2; s > 0; s >>= 1)
		{
			if (tid < s)
				s_cnt[tid] += s_cnt[tid + s];
			__syncthreads();
		}

		if (tid == 0 && s_cnt[0] > 0ULL)
			atomicAdd(d_flipped, s_cnt[0]);
	}
}

template <typename T>
bool launchGpuSEDTStage(
	double *d_vol,
	void *d_D_raw,
	int32_t *d_s,
	int32_t *d_t,
	void *d_gs_raw,
	size_t ws_blocks,
	int Z,
	int Y,
	int X,
	bool feature_is_one,
	bool use_u16,
	int64_t inf_d2,
	int mode,
	double threshold_r2,
	double width_soft_edge,
	const double *d_cos_lut,
	size_t cos_lut_len,
	unsigned long long *d_flipped)
{
	T *d_D = reinterpret_cast<T *>(d_D_raw);
	T *d_gs = reinterpret_cast<T *>(d_gs_raw);

	const int64_t inf_1d = use_u16 ? 256LL : (static_cast<int64_t>(X) + 1LL);

	// Pass 1 (X)
	const size_t total_rows = static_cast<size_t>(Z) * static_cast<size_t>(Y);
	const int blocks_x = static_cast<int>(std::min<size_t>(
		std::max<size_t>(1ULL, (total_rows + REDUCE_THREADS - 1) / REDUCE_THREADS),
		65535ULL));
	k_sedtPass1X<T><<<blocks_x, REDUCE_THREADS>>>(
		d_vol, d_D, Z, Y, X, feature_is_one, inf_1d, inf_d2);
	if (cudaGetLastError() != cudaSuccess)
		return false;

	// Pass 2 (Y)
	if (Y > 1)
	{
		const size_t total_cols = static_cast<size_t>(Z) * static_cast<size_t>(X);
		const int blocks_y = static_cast<int>(std::min<size_t>(
			ws_blocks,
			std::max<size_t>(1ULL, (total_cols + SEDT_THREADS - 1) / SEDT_THREADS)));
		k_sedtPass2Y<T><<<blocks_y, SEDT_THREADS>>>(
			d_D, d_s, d_t, d_gs, Z, Y, X, inf_d2);
		if (cudaGetLastError() != cudaSuccess)
			return false;
	}

	// Pass 3 (Z)
	const size_t xy_size = static_cast<size_t>(Y) * static_cast<size_t>(X);
	const int blocks_z = static_cast<int>(std::min<size_t>(
		ws_blocks,
		std::max<size_t>(1ULL, (xy_size + SEDT_THREADS - 1) / SEDT_THREADS)));

	if (mode == SEDT_MODE_EXTEND)
	{
		k_sedtPass3Z<T, SEDT_MODE_EXTEND><<<blocks_z, SEDT_THREADS>>>(
			d_D, d_vol, d_s, d_t, d_gs, Z, Y, X, inf_d2,
			threshold_r2, width_soft_edge, d_cos_lut, cos_lut_len, d_flipped);
	}
	else if (mode == SEDT_MODE_SHRINK)
	{
		k_sedtPass3Z<T, SEDT_MODE_SHRINK><<<blocks_z, SEDT_THREADS>>>(
			d_D, d_vol, d_s, d_t, d_gs, Z, Y, X, inf_d2,
			threshold_r2, width_soft_edge, d_cos_lut, cos_lut_len, d_flipped);
	}
	else
	{
		k_sedtPass3Z<T, SEDT_MODE_SOFT_EDGE><<<blocks_z, SEDT_THREADS>>>(
			d_D, d_vol, d_s, d_t, d_gs, Z, Y, X, inf_d2,
			threshold_r2, width_soft_edge, d_cos_lut, cos_lut_len, NULL);
	}

	return (cudaGetLastError() == cudaSuccess);
}

bool dispatchGpuSEDTStage(
	double *d_vol,
	void *d_D_raw,
	int32_t *d_s,
	int32_t *d_t,
	void *d_gs_raw,
	size_t ws_blocks,
	int Z,
	int Y,
	int X,
	int64_t box_max_d2,
	bool feature_is_one,
	double radius_abs,
	int mode,
	double threshold_r2,
	double width_soft_edge,
	const double *d_cos_lut,
	size_t cos_lut_len,
	unsigned long long *d_flipped)
{
	const bool use_u16 = (radius_abs <= 255.0);
	const int64_t inf_d2 = use_u16
		? std::min<int64_t>(65535LL, box_max_d2 + 1LL)
		: (box_max_d2 + 1LL);

	if (use_u16)
	{
		return launchGpuSEDTStage<uint16_t>(
			d_vol, d_D_raw, d_s, d_t, d_gs_raw, ws_blocks, Z, Y, X,
			feature_is_one, true, inf_d2, mode, threshold_r2,
			width_soft_edge, d_cos_lut, cos_lut_len, d_flipped);
	}
	else if (box_max_d2 < static_cast<int64_t>(INT32_MAX))
	{
		return launchGpuSEDTStage<int32_t>(
			d_vol, d_D_raw, d_s, d_t, d_gs_raw, ws_blocks, Z, Y, X,
			feature_is_one, false, inf_d2, mode, threshold_r2,
			width_soft_edge, d_cos_lut, cos_lut_len, d_flipped);
	}
	else
	{
		return launchGpuSEDTStage<int64_t>(
			d_vol, d_D_raw, d_s, d_t, d_gs_raw, ws_blocks, Z, Y, X,
			feature_is_one, false, inf_d2, mode, threshold_r2,
			width_soft_edge, d_cos_lut, cos_lut_len, d_flipped);
	}
}

// -------------------- Helix Z-Cut, Invert, and De Novo Crown Kernels --------------------

__global__ void k_helixAndInvert3D(
	double * __restrict__ d_vol,
	const double * __restrict__ d_z_scale,
	int Z,
	int Y,
	int X,
	bool do_invert)
{
	const size_t xy_size = static_cast<size_t>(Y) * static_cast<size_t>(X);
	const size_t total = static_cast<size_t>(Z) * xy_size;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int z = static_cast<int>(idx / xy_size);
		const double sc = d_z_scale[z];
		if (sc == 1.0 && !do_invert)
			continue;

		double v;
		if (sc < 0.0)
			v = 0.0;
		else if (sc == 1.0)
			v = d_vol[idx];
		else
			v = d_vol[idx] * sc;

		if (do_invert)
			v = 1.0 - v;

		d_vol[idx] = v;
	}
}

__global__ void k_invert3D(
	double * __restrict__ d_vol,
	size_t total)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		d_vol[idx] = 1.0 - d_vol[idx];
	}
}

__global__ void k_raisedCrownMask3D(
	double * __restrict__ d_vol,
	int box_size,
	int z0,
	double inner_radius,
	double outer_radius,
	double width,
	double center_x,
	double center_y,
	double center_z,
	bool do_invert)
{
	const double inner_border = inner_radius - width;
	const double outer_border = outer_radius + width;
	const double ob_hi = fmax(0.0, outer_border * (1.0 + 1e-12) + 1e-9);
	const double r2_ob_hi = ob_hi * ob_hi;
	const double ib_lo = (inner_border > 0.0) ? fmax(0.0, inner_border * (1.0 - 1e-12) - 1e-9) : -1.0;
	const double r2_ib_lo = (ib_lo > 0.0) ? (ib_lo * ib_lo) : -1.0;
	const double ir_hi = fmax(0.0, inner_radius * (1.0 + 1e-12) + 1e-9);
	const double or_lo = fmax(0.0, outer_radius * (1.0 - 1e-12) - 1e-9);
	const double r2_ir_hi = ir_hi * ir_hi;
	const double r2_or_lo = or_lo * or_lo;

	const size_t b_sz = static_cast<size_t>(box_size);
	const size_t plane = b_sz * b_sz;
	const size_t total = plane * b_sz;
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
	{
		const int kz = static_cast<int>(idx / plane);
		const size_t rem = idx - static_cast<size_t>(kz) * plane;
		const int ky = static_cast<int>(rem / b_sz);
		const int kx = static_cast<int>(rem - static_cast<size_t>(ky) * b_sz);

		const double dk = center_z - static_cast<double>(kz + z0);
		const double di = center_y - static_cast<double>(ky + z0);
		const double dj = center_x - static_cast<double>(kx + z0);
		const double r2 = dk * dk + di * di + dj * dj;

		double val;
		if (outer_border >= 0.0 && r2 > r2_ob_hi)
		{
			val = 0.0;
		}
		else if (r2_ib_lo > 0.0 && r2 < r2_ib_lo)
		{
			val = 0.0;
		}
		else if (inner_radius >= 0.0 && outer_radius > inner_radius && r2 > r2_ir_hi && r2 < r2_or_lo)
		{
			val = 1.0;
		}
		else
		{
			const double d = sqrt(r2);
			if (d < inner_border)
				val = 0.0;
			else if (d < inner_radius)
				val = 0.5 - 0.5 * cos(MASK_PI * (d - inner_border) / width);
			else if (d < outer_radius)
				val = 1.0;
			else if (d < outer_border)
				val = 0.5 - 0.5 * cos(MASK_PI * (outer_border - d) / width);
			else
				val = 0.0;
		}

		if (do_invert)
			val = 1.0 - val;

		d_vol[idx] = val;
	}
}

// -------------------- RAII Device Resource Holder --------------------

struct MaskCreateGpuResources
{
	cufftHandle plan_d2z = 0;
	cufftHandle plan_z2d = 0;
	bool has_d2z = false;
	bool has_z2d = false;
	cufftDoubleComplex *d_buf = NULL;
	void *d_work = NULL;
	double *d_vol = NULL;
	double *d_bool_chunk = NULL;
	void *d_D = NULL;
	int32_t *d_s = NULL;
	int32_t *d_t = NULL;
	void *d_gs = NULL;
	unsigned long long *d_cnt = NULL;
	double *d_cos_lut = NULL;
	double *d_z_scale = NULL;

	void releaseFft(bool already_synced = false)
	{
		if ((has_z2d || has_d2z) && !already_synced)
			cudaDeviceSynchronize();
		if (has_z2d) { cufftDestroy(plan_z2d); has_z2d = false; }
		if (has_d2z) { cufftDestroy(plan_d2z); has_d2z = false; }
		if (d_work)  { cudaFree(d_work); d_work = NULL; }
	}

	void releaseSedt()
	{
		if (d_cos_lut) { cudaFree(d_cos_lut); d_cos_lut = NULL; }
		if (d_gs)      { cudaFree(d_gs); d_gs = NULL; }
		if (d_t)       { cudaFree(d_t); d_t = NULL; }
		if (d_s)       { cudaFree(d_s); d_s = NULL; }
		if (d_D)       { cudaFree(d_D); d_D = NULL; }
		if (d_cnt)     { cudaFree(d_cnt); d_cnt = NULL; }
	}

	~MaskCreateGpuResources()
	{
		if (has_z2d || has_d2z || d_work || d_buf || d_vol || d_D || d_bool_chunk || d_z_scale)
			cudaDeviceSynchronize();
		releaseFft(/*already_synced=*/true);
		releaseSedt();
		if (d_z_scale)    { cudaFree(d_z_scale); d_z_scale = NULL; }
		if (d_bool_chunk) { cudaFree(d_bool_chunk); d_bool_chunk = NULL; }
		if (d_buf)        { cudaFree(d_buf); d_buf = NULL; }
		if (d_vol)        { cudaFree(d_vol); d_vol = NULL; }
		cudaGetLastError();
	}
};

} // anonymous namespace

bool cudaMaskCreateFromVolume3D(
	RFLOAT *h_vol_io,
	const RFLOAT *h_bool,
	const CudaMaskCreateConfig &cfg)
{
	const int Z = cfg.Z;
	const int Y = cfg.Y;
	const int X = cfg.X;

	if (h_vol_io == NULL || Z <= 1 || Y <= 0 || X <= 0)
		return false;
	if (cfg.bool_op < CUDA_MASK_BOOL_NONE || cfg.bool_op > CUDA_MASK_BOOL_OR_NOT)
		return false;
	if (cfg.bool_op != CUDA_MASK_BOOL_NONE && h_bool == NULL)
		return false;

	// Defer error cases to CPU so exact stock RELION REPORT_ERROR messages fire
	if (cfg.lowpass > 0.0)
	{
		if (X != Y || cfg.angpix <= 0.0)
			return false;
	}
	if (cfg.do_helix)
	{
		if (Z < 5 || cfg.helical_z_percentage < 0.1 || cfg.helical_z_percentage > 0.9 || cfg.width_soft_edge < 0.001)
			return false;
	}

	const size_t xy_size = static_cast<size_t>(Y) * static_cast<size_t>(X);
	if (xy_size / static_cast<size_t>(X) != static_cast<size_t>(Y))
		return false;
	const size_t total = static_cast<size_t>(Z) * xy_size;
	if (total == 0 || total / xy_size != static_cast<size_t>(Z))
		return false;
	const size_t vol_bytes = total * sizeof(double);
	if (vol_bytes / sizeof(double) != total)
		return false;

	// Precompute low-pass parameters if requested
	const int fxdim = X / 2 + 1;
	const int real_pitch = 2 * fxdim;
	double edge_low = 0.0, edge_high = 0.0, edge_width = 0.0;
	bool need_fft = false;
	bool lowpass_zero_all = false;
	if (cfg.lowpass > 0.0)
	{
		const int few = (cfg.filter_edge_width > 0) ? cfg.filter_edge_width : 2;
		const int ires_filter = ROUND((static_cast<double>(X) * cfg.angpix) / cfg.lowpass);
		const int filter_edge_halfwidth = few / 2;
		edge_low = std::max(0.0, static_cast<double>(ires_filter - filter_edge_halfwidth) / static_cast<double>(X));
		edge_high = std::min(static_cast<double>(fxdim), static_cast<double>(ires_filter + filter_edge_halfwidth) / static_cast<double>(X));
		edge_width = edge_high - edge_low;
		if (edge_high < 0.0)
		{
			lowpass_zero_all = true;
		}
		else if (edge_width <= 0.0)
		{
			return false; // Degenerate case -> let CPU match exact stock behavior
		}
		else
		{
			need_fft = true;
		}
	}

	CudaDeviceSemGuard sem_guard;
	if (!sem_guard.lock(cfg.gpu_dev_id, CUDA_MASK_SEM_MAGIC))
		return false;

	ScopedCudaDeviceGuard dev_guard(true, cfg.gpu_dev_id);
	if (!dev_guard.ok())
		return false;

	// Declared AFTER dev_guard so destructor runs while gpu_dev_id is still active
	MaskCreateGpuResources res;

	// Phase 1 VRAM estimate (in-place cuFFT plans with manual workspace allocation)
	size_t ws_d2z = 0, ws_z2d = 0, ws_max = 0;
	const size_t c_elems = static_cast<size_t>(Z) * static_cast<size_t>(Y) * static_cast<size_t>(fxdim);
	const size_t ft_bytes = c_elems * sizeof(cufftDoubleComplex);
	size_t phase1_peak = vol_bytes;

	if (need_fft)
	{
		long long int n[3] = {Z, Y, X};
		long long int c_embed[3] = {Z, Y, fxdim};
		long long int r_embed[3] = {Z, Y, real_pitch};
		const long long int cdist = static_cast<long long int>(Z) * static_cast<long long int>(Y) * static_cast<long long int>(fxdim);
		const long long int rdist = static_cast<long long int>(Z) * static_cast<long long int>(Y) * static_cast<long long int>(real_pitch);

		if (cufftCreate(&res.plan_d2z) != CUFFT_SUCCESS)
			return false;
		res.has_d2z = true;
		if (cufftSetAutoAllocation(res.plan_d2z, 0) != CUFFT_SUCCESS)
			return false;
		if (cufftMakePlanMany64(res.plan_d2z, 3, n, r_embed, 1, rdist, c_embed, 1, cdist, CUFFT_D2Z, 1, &ws_d2z) != CUFFT_SUCCESS)
			return false;

		if (cufftCreate(&res.plan_z2d) != CUFFT_SUCCESS)
			return false;
		res.has_z2d = true;
		if (cufftSetAutoAllocation(res.plan_z2d, 0) != CUFFT_SUCCESS)
			return false;
		if (cufftMakePlanMany64(res.plan_z2d, 3, n, c_embed, 1, cdist, r_embed, 1, rdist, CUFFT_Z2D, 1, &ws_z2d) != CUFFT_SUCCESS)
			return false;

		ws_max = std::max(ws_d2z, ws_z2d);
		phase1_peak = std::max(ft_bytes + ws_max, ft_bytes + vol_bytes);
	}

	// Phase 2 VRAM estimate (streamed boolean chunk + binarization counter)
	const size_t bool_chunk_elems = (cfg.bool_op != CUDA_MASK_BOOL_NONE)
		? std::min<size_t>(total, 8ULL << 20)
		: 0ULL;
	const size_t bool_chunk_bytes = bool_chunk_elems * sizeof(double);
	const size_t phase2_peak = vol_bytes + bool_chunk_bytes + 64ULL;

	// Phase 3 VRAM estimate (Two-Stage Exact 3D SEDT)
	const int64_t box_max_d2 = static_cast<int64_t>(Z - 1) * static_cast<int64_t>(Z - 1)
	                         + static_cast<int64_t>(Y - 1) * static_cast<int64_t>(Y - 1)
	                         + static_cast<int64_t>(X - 1) * static_cast<int64_t>(X - 1);
	const double extend_r2 = cfg.extend_ini_mask * cfg.extend_ini_mask;
	const double soft_r2 = cfg.width_soft_edge * cfg.width_soft_edge;
	const bool need_stage_b = (cfg.extend_ini_mask > 0.0 || cfg.extend_ini_mask < 0.0) && (extend_r2 > 1.0);
	const bool need_stage_c = (cfg.width_soft_edge > 0.0) && (soft_r2 > 1.0);

	auto stageElemSize = [box_max_d2](double r_abs) -> size_t
	{
		if (r_abs <= 255.0)
			return sizeof(uint16_t);
		if (box_max_d2 < static_cast<int64_t>(INT32_MAX))
			return sizeof(int32_t);
		return sizeof(int64_t);
	};

	size_t max_d_elem = 0;
	if (need_stage_b)
		max_d_elem = std::max(max_d_elem, stageElemSize(std::abs(cfg.extend_ini_mask)));
	if (need_stage_c)
		max_d_elem = std::max(max_d_elem, stageElemSize(cfg.width_soft_edge));

	size_t cos_lut_len = 0;
	if (need_stage_c)
	{
		const int64_t lut_n = std::min<int64_t>(
			static_cast<int64_t>(std::ceil(soft_r2)),
			std::min<int64_t>(box_max_d2 + 1LL, 1048576LL));
		cos_lut_len = static_cast<size_t>(std::max<int64_t>(1LL, lut_n));
	}
	const size_t cos_lut_bytes = cos_lut_len * sizeof(double);

	const size_t n_ws = static_cast<size_t>(std::max(Y, Z));
	size_t ws_blocks = 0;
	size_t d_D_bytes = 0;
	size_t ws_s_bytes = 0;
	size_t ws_gs_bytes = 0;
	if (max_d_elem > 0)
	{
		d_D_bytes = total * max_d_elem;
		const size_t max_pencils = std::max(static_cast<size_t>(Z) * static_cast<size_t>(X), xy_size);
		const size_t max_useful_blocks = std::max<size_t>(1ULL, (max_pencils + SEDT_THREADS - 1) / SEDT_THREADS);
		const size_t bytes_per_block = static_cast<size_t>(SEDT_THREADS) * n_ws * (2ULL * sizeof(int32_t) + max_d_elem);
		const size_t target_ws_budget = 128ULL << 20; // 128 MiB cap on Meijster workspace
		size_t blocks_by_budget = (bytes_per_block > 0) ? (target_ws_budget / bytes_per_block) : 1ULL;
		if (blocks_by_budget < 1ULL)
			blocks_by_budget = 1ULL;
		ws_blocks = std::min<size_t>(std::min<size_t>(max_useful_blocks, 512ULL), blocks_by_budget);
		if (ws_blocks < 1ULL)
			ws_blocks = 1ULL;
		ws_s_bytes = ws_blocks * static_cast<size_t>(SEDT_THREADS) * n_ws * sizeof(int32_t);
		ws_gs_bytes = ws_blocks * static_cast<size_t>(SEDT_THREADS) * n_ws * max_d_elem;
	}
	const size_t phase3_peak = vol_bytes + d_D_bytes + 2ULL * ws_s_bytes + ws_gs_bytes + cos_lut_bytes + 64ULL;

	// Phase 4 VRAM estimate (helix Z-cut + invert)
	const size_t phase4_peak = vol_bytes + (cfg.do_helix ? static_cast<size_t>(Z) * sizeof(double) : 0ULL);

	const size_t peak_req = std::max(std::max(phase1_peak, phase2_peak), std::max(phase3_peak, phase4_peak));
	const size_t base_margin = 512ULL << 20; // 512 MiB headroom

	size_t mem_free = 0, mem_tot = 0;
	const bool vram_ok = (cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess)
	                  && (mem_free > base_margin)
	                  && ((mem_free - base_margin) > cfg.min_free_bytes)
	                  && ((mem_free - base_margin - cfg.min_free_bytes) > peak_req);
	if (!vram_ok)
		return false;

	const int blocks_vol = static_cast<int>(std::min<size_t>(
		std::max<size_t>(1ULL, (total + REDUCE_THREADS - 1) / REDUCE_THREADS),
		65535ULL));

	// -------------------- Phase 1: Upload & Optional Exact FP64 Low-Pass --------------------
	if (need_fft)
	{
		if (cudaMalloc(&res.d_buf, ft_bytes) != cudaSuccess)
			return false;
		if (ws_max > 0)
		{
			if (cudaMalloc(&res.d_work, ws_max) != cudaSuccess)
				return false;
			if (cufftSetWorkArea(res.plan_d2z, res.d_work) != CUFFT_SUCCESS ||
				cufftSetWorkArea(res.plan_z2d, res.d_work) != CUFFT_SUCCESS)
				return false;
		}

		const size_t dst_pitch = static_cast<size_t>(real_pitch) * sizeof(double);
		const size_t src_pitch = static_cast<size_t>(X) * sizeof(double);
		const size_t num_rows = static_cast<size_t>(Z) * static_cast<size_t>(Y);
		if (sizeof(RFLOAT) == sizeof(double))
		{
			if (cudaMemcpy2D(res.d_buf, dst_pitch, h_vol_io, src_pitch, src_pitch, num_rows, cudaMemcpyHostToDevice) != cudaSuccess)
				return false;
		}
		else
		{
			std::vector<double> tmp_in(total);
			for (size_t i = 0; i < total; i++)
				tmp_in[i] = static_cast<double>(h_vol_io[i]);
			if (cudaMemcpy2D(res.d_buf, dst_pitch, tmp_in.data(), src_pitch, src_pitch, num_rows, cudaMemcpyHostToDevice) != cudaSuccess)
				return false;
		}

		if (cufftExecD2Z(res.plan_d2z, reinterpret_cast<cufftDoubleReal *>(res.d_buf), res.d_buf) != CUFFT_SUCCESS)
			return false;

		const int blocks_f = static_cast<int>(std::min<size_t>(
			std::max<size_t>(1ULL, (c_elems + REDUCE_THREADS - 1) / REDUCE_THREADS),
			65535ULL));
		const double inv_total = 1.0 / static_cast<double>(total);
		k_lowPassFilter3D<<<blocks_f, REDUCE_THREADS>>>(
			res.d_buf, Z, Y, fxdim, X, edge_low, edge_high, edge_width, inv_total);
		if (cudaGetLastError() != cudaSuccess)
			return false;

		if (cufftExecZ2D(res.plan_z2d, res.d_buf, reinterpret_cast<cufftDoubleReal *>(res.d_buf)) != CUFFT_SUCCESS ||
			cudaDeviceSynchronize() != cudaSuccess)
			return false;

		// Free FFT plans & workspace BEFORE allocating compact d_vol
		res.releaseFft(/*already_synced=*/true);

		if (cudaMalloc(&res.d_vol, vol_bytes) != cudaSuccess)
			return false;
		k_unpackPitchedToCompact3D<<<blocks_vol, REDUCE_THREADS>>>(
			reinterpret_cast<const double *>(res.d_buf), res.d_vol, Z, Y, X, real_pitch);
		if (cudaGetLastError() != cudaSuccess)
			return false;

		cudaFree(res.d_buf);
		res.d_buf = NULL;
	}
	else
	{
		if (cudaMalloc(&res.d_vol, vol_bytes) != cudaSuccess)
			return false;

		if (lowpass_zero_all)
		{
			if (cudaMemset(res.d_vol, 0, vol_bytes) != cudaSuccess)
				return false;
		}
		else if (sizeof(RFLOAT) == sizeof(double))
		{
			if (cudaMemcpy(res.d_vol, h_vol_io, vol_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
				return false;
		}
		else
		{
			std::vector<double> tmp_in(total);
			for (size_t i = 0; i < total; i++)
				tmp_in[i] = static_cast<double>(h_vol_io[i]);
			if (cudaMemcpy(res.d_vol, tmp_in.data(), vol_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
				return false;
		}
	}

	// -------------------- Phase 2: Optional Boolean Op + Binarization --------------------
	if (cudaMalloc(&res.d_cnt, sizeof(unsigned long long)) != cudaSuccess ||
		cudaMemset(res.d_cnt, 0, sizeof(unsigned long long)) != cudaSuccess)
		return false;

	if (cfg.bool_op == CUDA_MASK_BOOL_NONE)
	{
		k_binarize3D<<<blocks_vol, REDUCE_THREADS>>>(res.d_vol, total, cfg.ini_threshold, res.d_cnt);
		if (cudaGetLastError() != cudaSuccess)
			return false;
	}
	else
	{
		if (cudaMalloc(&res.d_bool_chunk, bool_chunk_bytes) != cudaSuccess)
			return false;

		std::vector<double> tmp_bool;
		if (sizeof(RFLOAT) != sizeof(double))
			tmp_bool.resize(bool_chunk_elems);

		for (size_t offset = 0; offset < total; offset += bool_chunk_elems)
		{
			const size_t chunk = std::min(bool_chunk_elems, total - offset);
			if (sizeof(RFLOAT) == sizeof(double))
			{
				if (cudaMemcpy(res.d_bool_chunk, h_bool + offset, chunk * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
					return false;
			}
			else
			{
				for (size_t i = 0; i < chunk; i++)
					tmp_bool[i] = static_cast<double>(h_bool[offset + i]);
				if (cudaMemcpy(res.d_bool_chunk, tmp_bool.data(), chunk * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
					return false;
			}

			const int blocks_chunk = static_cast<int>(std::min<size_t>(
				std::max<size_t>(1ULL, (chunk + REDUCE_THREADS - 1) / REDUCE_THREADS),
				65535ULL));
			k_boolAndBinarize3D<<<blocks_chunk, REDUCE_THREADS>>>(
				res.d_vol + offset, res.d_bool_chunk, chunk, cfg.bool_op, cfg.ini_threshold, res.d_cnt);
			if (cudaGetLastError() != cudaSuccess)
				return false;
		}

		cudaFree(res.d_bool_chunk);
		res.d_bool_chunk = NULL;
	}

	unsigned long long cnt_ones = 0ULL;
	if (cudaMemcpy(&cnt_ones, res.d_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess)
		return false;

	// -------------------- Phase 3: Two-Stage Exact 3D SEDT (NEVER fused!) --------------------
	if ((need_stage_b || need_stage_c) && cnt_ones > 0ULL && cnt_ones < static_cast<unsigned long long>(total))
	{
		if (cudaMalloc(&res.d_D, d_D_bytes) != cudaSuccess ||
			cudaMalloc(&res.d_s, ws_s_bytes) != cudaSuccess ||
			cudaMalloc(&res.d_t, ws_s_bytes) != cudaSuccess ||
			cudaMalloc(&res.d_gs, ws_gs_bytes) != cudaSuccess)
			return false;

		// Stage B: Extend / Shrink binary mask
		if (need_stage_b)
		{
			const bool extend_pos = (cfg.extend_ini_mask > 0.0);
			if (cudaMemset(res.d_cnt, 0, sizeof(unsigned long long)) != cudaSuccess)
				return false;

			if (!dispatchGpuSEDTStage(
					res.d_vol, res.d_D, res.d_s, res.d_t, res.d_gs, ws_blocks,
					Z, Y, X, box_max_d2,
					/*feature_is_one=*/extend_pos,
					/*radius_abs=*/std::abs(cfg.extend_ini_mask),
					/*mode=*/extend_pos ? SEDT_MODE_EXTEND : SEDT_MODE_SHRINK,
					/*threshold_r2=*/extend_r2,
					/*width_soft_edge=*/0.0,
					/*d_cos_lut=*/NULL,
					/*cos_lut_len=*/0,
					/*d_flipped=*/res.d_cnt))
				return false;

			if (need_stage_c)
			{
				unsigned long long flipped = 0ULL;
				if (cudaMemcpy(&flipped, res.d_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost) != cudaSuccess)
					return false;
				cnt_ones = extend_pos ? (cnt_ones + flipped) : (cnt_ones - flipped);
			}
		}

		// Stage C: Raised-cosine soft edge (strictly second independent SEDT stage!)
		if (need_stage_c && cnt_ones > 0ULL && cnt_ones < static_cast<unsigned long long>(total))
		{
			std::vector<double> h_cos_lut(cos_lut_len, 0.0);
			for (size_t d2 = 1; d2 < cos_lut_len; d2++)
			{
				if (static_cast<double>(d2) < soft_r2)
					h_cos_lut[d2] = 0.5 + 0.5 * std::cos(PI * std::sqrt(static_cast<double>(d2)) / cfg.width_soft_edge);
			}

			if (cudaMalloc(&res.d_cos_lut, cos_lut_bytes) != cudaSuccess ||
				cudaMemcpy(res.d_cos_lut, h_cos_lut.data(), cos_lut_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
				return false;

			if (!dispatchGpuSEDTStage(
					res.d_vol, res.d_D, res.d_s, res.d_t, res.d_gs, ws_blocks,
					Z, Y, X, box_max_d2,
					/*feature_is_one=*/true,
					/*radius_abs=*/cfg.width_soft_edge,
					/*mode=*/SEDT_MODE_SOFT_EDGE,
					/*threshold_r2=*/soft_r2,
					/*width_soft_edge=*/cfg.width_soft_edge,
					/*d_cos_lut=*/res.d_cos_lut,
					/*cos_lut_len=*/cos_lut_len,
					/*d_flipped=*/NULL))
				return false;
		}
	}

	res.releaseSedt();

	// -------------------- Phase 4: Optional Helix Z-Cut & Invert --------------------
	if (cfg.do_helix)
	{
		const double idz_e = (static_cast<double>(Z) * cfg.helical_z_percentage) * 0.5;
		const double idz_s = idz_e * (-1.0);
		const double idz_s_w = idz_s - cfg.width_soft_edge;
		const double idz_e_w = idz_e + cfg.width_soft_edge;
		const long int z0 = FIRST_XMIPP_INDEX(Z);

		std::vector<double> h_z_scale(static_cast<size_t>(Z), 1.0);
		for (int kz = 0; kz < Z; kz++)
		{
			const double idz = static_cast<double>(kz + z0);
			if ((idz > idz_s) && (idz < idz_e))
			{
				h_z_scale[static_cast<size_t>(kz)] = 1.0;
			}
			else if ((idz < idz_s_w) || (idz > idz_e_w))
			{
				h_z_scale[static_cast<size_t>(kz)] = -1.0; // sentinel: explicitly zero slice
			}
			else
			{
				double val = 1.0;
				if (idz < idz_s)
					val = 0.5 + 0.5 * std::cos(PI * (idz_s - idz) / cfg.width_soft_edge);
				else if (idz > idz_e)
					val = 0.5 + 0.5 * std::cos(PI * (idz - idz_e) / cfg.width_soft_edge);
				h_z_scale[static_cast<size_t>(kz)] = val;
			}
		}

		const size_t z_bytes = static_cast<size_t>(Z) * sizeof(double);
		if (cudaMalloc(&res.d_z_scale, z_bytes) != cudaSuccess ||
			cudaMemcpy(res.d_z_scale, h_z_scale.data(), z_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
			return false;

		k_helixAndInvert3D<<<blocks_vol, REDUCE_THREADS>>>(res.d_vol, res.d_z_scale, Z, Y, X, cfg.do_invert);
		if (cudaGetLastError() != cudaSuccess)
			return false;
	}
	else if (cfg.do_invert)
	{
		k_invert3D<<<blocks_vol, REDUCE_THREADS>>>(res.d_vol, total);
		if (cudaGetLastError() != cudaSuccess)
			return false;
	}

	// Ensure all kernels succeeded BEFORE modifying host h_vol_io!
	if (cudaDeviceSynchronize() != cudaSuccess)
		return false;

	if (sizeof(RFLOAT) == sizeof(double))
	{
		if (cudaMemcpy(h_vol_io, res.d_vol, vol_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
			return false;
	}
	else
	{
		std::vector<double> tmp_out(total);
		if (cudaMemcpy(tmp_out.data(), res.d_vol, vol_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
			return false;
		for (size_t i = 0; i < total; i++)
			h_vol_io[i] = static_cast<RFLOAT>(tmp_out[i]);
	}

	return true;
}

bool cudaMaskCreateDenovo3D(
	RFLOAT *h_vol_out,
	int box_size,
	double inner_radius,
	double outer_radius,
	double width_soft_edge,
	double center_x,
	double center_y,
	double center_z,
	bool do_invert,
	int gpu_dev_id,
	size_t min_free_bytes)
{
	if (h_vol_out == NULL || box_size <= 0)
		return false;

	const size_t b_sz = static_cast<size_t>(box_size);
	const size_t plane = b_sz * b_sz;
	if (plane / b_sz != b_sz)
		return false;
	const size_t total = plane * b_sz;
	if (total == 0 || total / plane != b_sz)
		return false;
	const size_t vol_bytes = total * sizeof(double);
	if (vol_bytes / sizeof(double) != total)
		return false;

	CudaDeviceSemGuard sem_guard;
	if (!sem_guard.lock(gpu_dev_id, CUDA_MASK_SEM_MAGIC))
		return false;

	ScopedCudaDeviceGuard dev_guard(true, gpu_dev_id);
	if (!dev_guard.ok())
		return false;

	MaskCreateGpuResources res;

	const size_t base_margin = 512ULL << 20;
	size_t mem_free = 0, mem_tot = 0;
	const bool vram_ok = (cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess)
	                  && (mem_free > base_margin)
	                  && ((mem_free - base_margin) > min_free_bytes)
	                  && ((mem_free - base_margin - min_free_bytes) > vol_bytes);
	if (!vram_ok)
		return false;

	if (cudaMalloc(&res.d_vol, vol_bytes) != cudaSuccess)
		return false;

	const int z0 = static_cast<int>(FIRST_XMIPP_INDEX(box_size));
	const int blocks = static_cast<int>(std::min<size_t>(
		std::max<size_t>(1ULL, (total + REDUCE_THREADS - 1) / REDUCE_THREADS),
		65535ULL));

	k_raisedCrownMask3D<<<blocks, REDUCE_THREADS>>>(
		res.d_vol, box_size, z0,
		inner_radius, outer_radius, width_soft_edge,
		center_x, center_y, center_z, do_invert);
	if (cudaGetLastError() != cudaSuccess)
		return false;

	if (cudaDeviceSynchronize() != cudaSuccess)
		return false;

	if (sizeof(RFLOAT) == sizeof(double))
	{
		if (cudaMemcpy(h_vol_out, res.d_vol, vol_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
			return false;
	}
	else
	{
		std::vector<double> tmp_out(total);
		if (cudaMemcpy(tmp_out.data(), res.d_vol, vol_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
			return false;
		for (size_t i = 0; i < total; i++)
			h_vol_out[i] = static_cast<RFLOAT>(tmp_out[i]);
	}

	return true;
}

#endif // _CUDA_ENABLED
