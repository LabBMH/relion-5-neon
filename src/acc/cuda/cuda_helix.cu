// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Exact FP64 / XFLOAT CUDA kernels for RELION-5 Neon helical reconstruction.
#include "src/acc/cuda/cuda_helix.h"
#include "src/acc/cuda/cuda_float16.cuh"
#include "src/macros.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <cufft.h>
#include <memory>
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

// =========================================================================
// 1. GPU softMaskOutsideMapForHelix (2D single-block fused 2-pass + 3D multi-block)
// =========================================================================

template <typename T>
__global__ void k_softMaskHelix2DFused(
	T * __restrict__ d_img,
	const T * __restrict__ d_rand,
	int xdim, int ydim,
	int startx, int starty,
	HelixMat9 m,
	double R1, double R2, double D1, double D2, double cosine_width)
{
	const int tid = (int)threadIdx.x;
	const int nthreads = (int)blockDim.x;
	const int npix = xdim * ydim;
	const double inv_cw = (cosine_width > 0.0) ? (PI / cosine_width) : 0.0;

	__shared__ double s_bg[512];
	__shared__ double s_w[512];
	__shared__ double s_bg_avg;

	if (d_rand == NULL)
	{
		double l_bg = 0.0;
		double l_w = 0.0;
		for (int idx = tid; idx < npix; idx += nthreads)
		{
			const int yi = idx / xdim;
			const int xi = idx - yi * xdim;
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
		s_bg[tid] = l_bg;
		s_w[tid] = l_w;
		__syncthreads();
		for (int s = nthreads >> 1; s > 0; s >>= 1)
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
	else if (tid == 0)
	{
		s_bg_avg = 0.0;
	}
	if (d_rand != NULL)
		__syncthreads();

	const double bg_avg = s_bg_avg;
	for (int idx = tid; idx < npix; idx += nthreads)
	{
		const int yi = idx / xdim;
		const int xi = idx - yi * xdim;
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
	double * __restrict__ d_accum)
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
		relion_atomicAdd_double(&d_accum[0], s_bg[0]);
		relion_atomicAdd_double(&d_accum[1], s_w[0]);
	}
}

template <typename T>
__global__ void k_softMaskHelix3DPass2(
	T * __restrict__ d_img,
	const T * __restrict__ d_rand,
	const double * __restrict__ d_accum,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	HelixMat9 m,
	double R1, double R2, double D1, double D2, double cosine_width)
{
	const size_t nvox = (size_t)xdim * (size_t)ydim * (size_t)zdim;
	const size_t xy = (size_t)xdim * (size_t)ydim;
	const size_t gidx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
	const size_t stride = (size_t)gridDim.x * (size_t)blockDim.x;
	const double inv_cw = (cosine_width > 0.0) ? (PI / cosine_width) : 0.0;
	const double bg_avg = (d_rand == NULL && d_accum != NULL && d_accum[1] >= 1e-5)
		? (d_accum[0] / d_accum[1]) : 0.0;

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
	void *cuda_stream_ptr)
{
	if (!d_img || xdim <= 0 || ydim <= 0 || zdim <= 0)
		return false;
	cudaStream_t stream = (cuda_stream_ptr != NULL) ? *reinterpret_cast<cudaStream_t *>(cuda_stream_ptr) : (cudaStream_t)0;
	HelixMat9 m;
	for (int t = 0; t < 9; t++) m.a[t] = a[t];

	if (zdim == 1)
	{
		k_softMaskHelix2DFused<T><<<1, 512, 0, stream>>>(
			d_img, d_random_img, xdim, ydim, startx, starty, m,
			R1, R2, D1, D2, cosine_width);
		return cudaGetLastError() == cudaSuccess;
	}

	const size_t nvox = (size_t)xdim * (size_t)ydim * (size_t)zdim;
	int grid = (int)((nvox + 255) / 256);
	if (grid > 1024) grid = 1024;
	double *d_accum = NULL;
	if (d_random_img == NULL)
	{
		if (cudaMalloc(&d_accum, 2 * sizeof(double)) != cudaSuccess)
			return false;
		if (cudaMemsetAsync(d_accum, 0, 2 * sizeof(double), stream) != cudaSuccess)
		{
			cudaFree(d_accum);
			return false;
		}
		k_softMaskHelix3DPass1<T><<<grid, 256, 0, stream>>>(
			d_img, xdim, ydim, zdim, startx, starty, startz, m,
			D1, D2, cosine_width, d_accum);
	}
	k_softMaskHelix3DPass2<T><<<grid, 256, 0, stream>>>(
		d_img, d_random_img, d_accum, xdim, ydim, zdim, startx, starty, startz, m,
		R1, R2, D1, D2, cosine_width);
	cudaError_t err = cudaGetLastError();
	if (d_accum != NULL)
	{
		cudaStreamSynchronize(stream);
		cudaFree(d_accum);
	}
	return err == cudaSuccess;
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

bool cudaSoftMaskOutsideMapForHelixF32(
	float *d_img, const float *d_random_img,
	int xdim, int ydim, int zdim, int startx, int starty, int startz,
	const double a[9], double R1, double R2, double D1, double D2, double cosine_width,
	void *cuda_stream_ptr)
{
	return launchSoftMaskHelixImpl<float>(
		d_img, d_random_img, xdim, ydim, zdim, startx, starty, startz,
		a, R1, R2, D1, D2, cosine_width, cuda_stream_ptr);
}

bool cudaSoftMaskOutsideMapForHelixF64(
	double *d_img, const double *d_random_img,
	int xdim, int ydim, int zdim, int startx, int starty, int startz,
	const double a[9], double R1, double R2, double D1, double D2, double cosine_width,
	void *cuda_stream_ptr)
{
	return launchSoftMaskHelixImpl<double>(
		d_img, d_random_img, xdim, ydim, zdim, startx, starty, startz,
		a, R1, R2, D1, D2, cosine_width, cuda_stream_ptr);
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

	const size_t nvox = (size_t)xdim * (size_t)ydim * (size_t)zdim;
	const size_t vol_bytes = nvox * sizeof(double);
	const int rec_len = 2 + (int)std::ceil(((double)zdim + 2.0) / rise_pix);
	const size_t tab_bytes = (size_t)rec_len * sizeof(double);

	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < 2 * vol_bytes + 2 * tab_bytes + (64ULL << 20))
		return false;

	std::vector<double> h_sin((size_t)rec_len), h_cos((size_t)rec_len);
	for (int id = 0; id < rec_len; id++)
	{
		const double ang = ((double)id * twist_deg) * (PI / 180.0);
		h_sin[id] = std::sin(ang);
		h_cos[id] = std::cos(ang);
	}

	double *d_v = NULL, *d_vout = NULL, *d_sin = NULL, *d_cos = NULL;
	bool ok = (cudaMalloc(&d_v, vol_bytes) == cudaSuccess) &&
	          (cudaMalloc(&d_vout, vol_bytes) == cudaSuccess) &&
	          (cudaMalloc(&d_sin, tab_bytes) == cudaSuccess) &&
	          (cudaMalloc(&d_cos, tab_bytes) == cudaSuccess);

	if (ok)
	{
#ifndef RELION_SINGLE_PRECISION
		ok = (cudaMemcpy(d_v, h_v_in, vol_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
#else
		std::unique_ptr<double[]> tmp(new double[nvox]);
		for (size_t idx = 0; idx < nvox; idx++) tmp[idx] = (double)h_v_in[idx];
		ok = (cudaMemcpy(d_v, tmp.get(), vol_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
#endif
	}
	if (ok)
	{
		ok = (cudaMemcpy(d_sin, h_sin.data(), tab_bytes, cudaMemcpyHostToDevice) == cudaSuccess) &&
		     (cudaMemcpy(d_cos, h_cos.data(), tab_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
	}
	if (ok)
	{
		const int threads = 256;
		const unsigned int blocks = (unsigned int)((nvox + (size_t)threads - 1) / (size_t)threads);
		k_imposeHelicalSymRealSpaceFP64<<<blocks, threads>>>(
			d_v, d_vout, d_sin, d_cos, rec_len,
			xdim, ydim, zdim, startx, starty, startz,
			r_min, r_max, d_min, d_max, D_min, D_max,
			z_min, z_max, rise_pix, cosine_width_pix);
		ok = (cudaGetLastError() == cudaSuccess) && (cudaDeviceSynchronize() == cudaSuccess);
	}
	if (ok)
	{
#ifndef RELION_SINGLE_PRECISION
		ok = (cudaMemcpy(h_v_out, d_vout, vol_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
#else
		std::unique_ptr<double[]> tmp(new double[nvox]);
		ok = (cudaMemcpy(tmp.get(), d_vout, vol_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
		if (ok)
		{
			for (size_t idx = 0; idx < nvox; idx++) h_v_out[idx] = (RFLOAT)tmp[idx];
		}
#endif
	}

	if (d_cos) cudaFree(d_cos);
	if (d_sin) cudaFree(d_sin);
	if (d_vout) cudaFree(d_vout);
	if (d_v) cudaFree(d_v);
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
	if (!h_v_in || !h_rise_pix || !h_twist_deg || !h_out_dev || !h_out_nr_vox ||
	    n_cand <= 0 || xdim <= 0 || ydim <= 0 || zdim <= 0)
		return false;
	for (int c = 0; c < n_cand; c++)
	{
		if (!std::isfinite(h_rise_pix[c]) || std::fabs(h_rise_pix[c]) < 1e-6 || !std::isfinite(h_twist_deg[c]))
			return false;
	}

	ScopedHelixDeviceGuard guard(gpu_dev_id);
	if (!guard.valid)
		return false;

	const size_t nvox = (size_t)xdim * (size_t)ydim * (size_t)zdim;
	const size_t vol_bytes = nvox * sizeof(double);
	const size_t cand_d_bytes = (size_t)n_cand * sizeof(double);
	const size_t cand_i_bytes = (size_t)n_cand * sizeof(int);

	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < vol_bytes + 3 * cand_d_bytes + (64ULL << 20))
		return false;

	double *d_v = NULL, *d_rise = NULL, *d_twist = NULL, *d_dev = NULL;
	int *d_nvox = NULL;
	bool ok = (cudaMalloc(&d_v, vol_bytes) == cudaSuccess) &&
	          (cudaMalloc(&d_rise, cand_d_bytes) == cudaSuccess) &&
	          (cudaMalloc(&d_twist, cand_d_bytes) == cudaSuccess) &&
	          (cudaMalloc(&d_dev, cand_d_bytes) == cudaSuccess) &&
	          (cudaMalloc(&d_nvox, cand_i_bytes) == cudaSuccess);

	if (ok)
	{
#ifndef RELION_SINGLE_PRECISION
		ok = (cudaMemcpy(d_v, h_v_in, vol_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
#else
		std::unique_ptr<double[]> tmp(new double[nvox]);
		for (size_t idx = 0; idx < nvox; idx++) tmp[idx] = (double)h_v_in[idx];
		ok = (cudaMemcpy(d_v, tmp.get(), vol_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
#endif
	}
	if (ok)
	{
		ok = (cudaMemcpy(d_rise, h_rise_pix, cand_d_bytes, cudaMemcpyHostToDevice) == cudaSuccess) &&
		     (cudaMemcpy(d_twist, h_twist_deg, cand_d_bytes, cudaMemcpyHostToDevice) == cudaSuccess);
	}
	if (ok)
	{
		k_calcCCHelicalSymBatchFP64<<<(unsigned int)n_cand, 256>>>(
			d_v, xdim, ydim, zdim, startx, starty, startz,
			r_min_pix, r_max_pix, startZ, finishZ,
			d_rise, d_twist, n_cand, d_dev, d_nvox);
		ok = (cudaGetLastError() == cudaSuccess) && (cudaDeviceSynchronize() == cudaSuccess);
	}
	if (ok)
	{
		ok = (cudaMemcpy(h_out_dev, d_dev, cand_d_bytes, cudaMemcpyDeviceToHost) == cudaSuccess) &&
		     (cudaMemcpy(h_out_nr_vox, d_nvox, cand_i_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
	}

	if (d_nvox) cudaFree(d_nvox);
	if (d_dev) cudaFree(d_dev);
	if (d_twist) cudaFree(d_twist);
	if (d_rise) cudaFree(d_rise);
	if (d_v) cudaFree(d_v);
	return ok;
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
