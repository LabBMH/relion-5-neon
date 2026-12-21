// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Opt-in exact-FP64 GPU acceleration for 2D particle extraction and
 * stack operations (relion_preprocess / relion_preprocess_mpi).
 *
 ***************************************************************************/
#include "src/acc/cuda/cuda_preprocess.h"

#ifdef _CUDA_ENABLED

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <vector>

#include "src/acc/cuda/cuda_float16.cuh"
#include "src/acc/cuda/cuda_reconstruct.h"

namespace
{

constexpr uint32_t kPrepSemMagic = 0x50524550u; // 'PREP'
constexpr int kMaxDustPerPart = 4096;
constexpr double kPi = 3.14159265358979323846264338327950288;

inline bool isGpuPreprocessDisabled()
{
	const char *env = std::getenv("RELION_NO_GPU_PREPROCESS");
	if (env == NULL || env[0] == '\0')
		return false;
	return !(env[0] == '0' && env[1] == '\0');
}

struct DustPatch
{
	int p;
	int idx;
	double val;
};

// -------------------- Stage A Kernels (CTF Premultiply / Phase Flip) --------------------

// Crop ctf_extract_size^2 patches from float32 micrograph with mic_avg fill outside bounds -> FP64
__global__ void k_cropMicWithFillFP64(
	const float * __restrict__ d_mic,
	int nx_mic,
	int ny_mic,
	double mic_avg,
	const CudaPreprocess2DParticle * __restrict__ d_parts,
	int n_batch,
	int ctf_size,
	double * __restrict__ d_out)
{
	const int p = static_cast<int>(blockIdx.y);
	if (p >= n_batch) return;

	const long long xpos = static_cast<long long>(d_parts[p].xpos);
	const long long ypos = static_cast<long long>(d_parts[p].ypos);
	const int half = ctf_size / 2;
	const int pix = ctf_size * ctf_size;
	double *dst = d_out + static_cast<size_t>(p) * static_cast<size_t>(pix);

	const int idx0 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
	const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
	for (int idx = idx0; idx < pix; idx += stride)
	{
		const int y = idx / ctf_size;
		const int x = idx - y * ctf_size;
		const long long mx = xpos + static_cast<long long>(x - half);
		const long long my = ypos + static_cast<long long>(y - half);
		if (mx >= 0 && mx < nx_mic && my >= 0 && my < ny_mic)
			dst[idx] = static_cast<double>(d_mic[static_cast<size_t>(my) * static_cast<size_t>(nx_mic) + static_cast<size_t>(mx)]);
		else
			dst[idx] = mic_avg;
	}
}

// Multiply batched FFTs by micrograph-constant Fctf * (1 / ctf_size^2)
__global__ void k_multiplySharedCtfFP64(
	cufftDoubleComplex * __restrict__ d_fft,
	const double * __restrict__ d_Fctf_scaled,
	int n_batch,
	int fft_elems)
{
	const int p = static_cast<int>(blockIdx.y);
	if (p >= n_batch) return;

	cufftDoubleComplex *row = d_fft + static_cast<size_t>(p) * static_cast<size_t>(fft_elems);
	const int idx0 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
	const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
	for (int idx = idx0; idx < fft_elems; idx += stride)
	{
		const double f = d_Fctf_scaled[idx];
		cufftDoubleComplex v = row[idx];
		v.x *= f;
		v.y *= f;
		row[idx] = v;
	}
}

// Multiply batched FFTs by exact per-particle analytic FP64 CTF (including mag matrix & even Zernike)
// Matches src/ctf.cpp:667-850 with do_damping=true, do_abs=false, do_ctf_padding=false, folding inv_n2.
__global__ void k_multiplyPerParticleCtfFP64(
	cufftDoubleComplex * __restrict__ d_fft,
	const CudaPreprocess2DParticle * __restrict__ d_parts,
	const double * const * __restrict__ d_gamma_ptrs,
	const int * __restrict__ d_og_has_mag,
	const double * __restrict__ d_og_mag,
	int num_optics,
	int n_batch,
	int ctf_size,
	int ctf_hx,
	int do_phase_flip,
	int do_intact_first_peak,
	double inv_n2)
{
	const int p = static_cast<int>(blockIdx.y);
	if (p >= n_batch) return;

	const CudaPreprocess2DCtfParam cp = d_parts[p].ctf;
	const int og = cp.og_idx;
	const bool has_mag = (d_og_has_mag != NULL && og >= 0 && og < num_optics && d_og_has_mag[og] != 0);
	const double m00 = has_mag ? d_og_mag[og * 4 + 0] : 1.0;
	const double m01 = has_mag ? d_og_mag[og * 4 + 1] : 0.0;
	const double m10 = has_mag ? d_og_mag[og * 4 + 2] : 0.0;
	const double m11 = has_mag ? d_og_mag[og * 4 + 3] : 1.0;
	const double *d_gamma = (d_gamma_ptrs != NULL && og >= 0 && og < num_optics) ? d_gamma_ptrs[og] : NULL;

	const int fft_elems = ctf_size * ctf_hx;
	cufftDoubleComplex *row = d_fft + static_cast<size_t>(p) * static_cast<size_t>(fft_elems);

	const int idx0 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
	const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
	for (int idx = idx0; idx < fft_elems; idx += stride)
	{
		const int i = idx / ctf_hx;
		const int j = idx - i * ctf_hx;
		const int ip = (i < ctf_hx) ? i : (i - ctf_size);

		double x = static_cast<double>(j) * cp.inv_s_angpix;
		double y = static_cast<double>(ip) * cp.inv_s_angpix;
		if (has_mag)
		{
			const double xd = m00 * x + m01 * y;
			const double yd = m10 * x + m11 * y;
			x = xd;
			y = yd;
		}
		const double u2 = x * x + y * y;
		const double gamma_off = (d_gamma != NULL) ? d_gamma[idx] : 0.0;
		const double gamma = cp.K1_Axx * x * x + cp.K1_2Axy * x * y + cp.K1_Ayy * y * y
		                   + cp.K2 * (u2 * u2) + cp.gamma_const + gamma_off;

		double retval;
		if (do_intact_first_peak && fabs(gamma) < kPi * 0.5)
			retval = 1.0;
		else
			retval = -sin(gamma);

		if (cp.dose >= 0.0)
		{
			const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
			retval *= exp(-0.5 * cp.dose / d0);
		}
		else if (cp.K4 != 0.0)
		{
			retval *= exp(cp.K4 * u2);
		}

		if (do_phase_flip)
			retval = (retval < 0.0) ? -1.0 : 1.0;

		retval *= cp.scale;
		if (fabs(retval) < 1e-8)
			retval = ((retval >= 0.0) ? 1.0 : -1.0) * 1e-8;

		const double f = retval * inv_n2;
		cufftDoubleComplex v = row[idx];
		v.x *= f;
		v.y *= f;
		row[idx] = v;
	}
}

// Stage A output: crop ctf_extract_size -> extract_size AND apply exact X-then-Y edge-clamp
// (single-read equivalence proven for sequential X-pass followed by Y-pass on distinct d_dst!)
__global__ void k_cropAfterCtfAndEdgeClampFP64(
	const double * __restrict__ d_src,
	double * __restrict__ d_dst,
	const CudaPreprocess2DParticle * __restrict__ d_parts,
	int n_batch,
	int ctf_size,
	int ext_size,
	int nx_mic,
	int ny_mic)
{
	const int p = static_cast<int>(blockIdx.y);
	if (p >= n_batch) return;

	const long long xpos = static_cast<long long>(d_parts[p].xpos);
	const long long ypos = static_cast<long long>(d_parts[p].ypos);
	const int ctf_half = ctf_size / 2;
	const int ext_half = ext_size / 2;
	const long long x0 = xpos - ctf_half;
	const long long xF = xpos + ctf_half - 1;
	const long long y0 = ypos - ctf_half;
	const long long yF = ypos + ctf_half - 1;
	const bool clamp_x = (x0 < 0 || xF >= nx_mic);
	const bool clamp_y = (y0 < 0 || yF >= ny_mic);

	const int ctf_pix = ctf_size * ctf_size;
	const int ext_pix = ext_size * ext_size;
	const double *src = d_src + static_cast<size_t>(p) * static_cast<size_t>(ctf_pix);
	double *dst = d_dst + static_cast<size_t>(p) * static_cast<size_t>(ext_pix);

	const int idx0 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
	const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
	for (int idx = idx0; idx < ext_pix; idx += stride)
	{
		const int y = idx / ext_size;
		const int x = idx - y * ext_size;
		long long j = static_cast<long long>(x - ext_half);
		long long i = static_cast<long long>(y - ext_half);

		if (clamp_x)
		{
			if (j + xpos < 0)
				j = -xpos;
			else if (j + xpos >= nx_mic)
				j = static_cast<long long>(nx_mic) - xpos - 1;
		}
		if (clamp_y)
		{
			if (i + ypos < 0)
				i = -ypos;
			else if (i + ypos >= ny_mic)
				i = static_cast<long long>(ny_mic) - ypos - 1;
		}

		// Clamp logical indices within extract_size box defensively before mapping to ctf_size
		long long sx_ext = j + ext_half;
		long long sy_ext = i + ext_half;
		if (sx_ext < 0) sx_ext = 0;
		else if (sx_ext >= ext_size) sx_ext = ext_size - 1;
		if (sy_ext < 0) sy_ext = 0;
		else if (sy_ext >= ext_size) sy_ext = ext_size - 1;

		const long long sx_ctf = (sx_ext - ext_half) + ctf_half;
		const long long sy_ctf = (sy_ext - ext_half) + ctf_half;
		if (sx_ctf >= 0 && sx_ctf < ctf_size && sy_ctf >= 0 && sy_ctf < ctf_size)
			dst[idx] = src[static_cast<size_t>(sy_ctf) * static_cast<size_t>(ctf_size) + static_cast<size_t>(sx_ctf)];
		else
			dst[idx] = 0.0;
	}
}

// Non-CTF direct micrograph crop + exact X-then-Y edge-clamp -> FP64
__global__ void k_cropMicEdgeClampFP64(
	const float * __restrict__ d_mic,
	int nx_mic,
	int ny_mic,
	double mic_avg,
	const CudaPreprocess2DParticle * __restrict__ d_parts,
	int n_batch,
	int ext_size,
	double * __restrict__ d_dst)
{
	const int p = static_cast<int>(blockIdx.y);
	if (p >= n_batch) return;

	const long long xpos = static_cast<long long>(d_parts[p].xpos);
	const long long ypos = static_cast<long long>(d_parts[p].ypos);
	const int half = ext_size / 2;
	const long long x0 = xpos - half;
	const long long xF = xpos + half - 1;
	const long long y0 = ypos - half;
	const long long yF = ypos + half - 1;
	const bool overlaps = (x0 < nx_mic && xF >= 0 && y0 < ny_mic && yF >= 0);

	const int ext_pix = ext_size * ext_size;
	double *dst = d_dst + static_cast<size_t>(p) * static_cast<size_t>(ext_pix);

	const int idx0 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
	const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
	if (overlaps)
	{
		for (int idx = idx0; idx < ext_pix; idx += stride)
		{
			const int y = idx / ext_size;
			const int x = idx - y * ext_size;
			long long mx = xpos + static_cast<long long>(x - half);
			long long my = ypos + static_cast<long long>(y - half);
			if (mx < 0) mx = 0;
			else if (mx >= nx_mic) mx = nx_mic - 1;
			if (my < 0) my = 0;
			else if (my >= ny_mic) my = ny_mic - 1;
			dst[idx] = static_cast<double>(d_mic[static_cast<size_t>(my) * static_cast<size_t>(nx_mic) + static_cast<size_t>(mx)]);
		}
	}
	else
	{
		for (int idx = idx0; idx < ext_pix; idx += stride)
			dst[idx] = mic_avg;
	}
}

// Widen float32 stack slices -> FP64 for --operate_on
__global__ void k_widenFloatToDouble(
	const float * __restrict__ d_in,
	double * __restrict__ d_out,
	size_t total)
{
	const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride)
		d_out[idx] = static_cast<double>(d_in[idx]);
}

// -------------------- Stage B Kernels (Exact Fourier Rescaling) --------------------

// Downscale (or equal): out_dim <= in_dim, positive Nyquist at i = out_dim / 2 (i < out_hx)
__global__ void k_windowFourierDownscale2D_FP64(
	const cufftDoubleComplex * __restrict__ d_in,
	cufftDoubleComplex * __restrict__ d_out,
	int n_batch,
	int in_dim,
	int in_hx,
	int out_dim,
	int out_hx,
	double inv_in_n2)
{
	const int p = static_cast<int>(blockIdx.y);
	if (p >= n_batch) return;

	const int in_elems = in_dim * in_hx;
	const int out_elems = out_dim * out_hx;
	const cufftDoubleComplex *src = d_in + static_cast<size_t>(p) * static_cast<size_t>(in_elems);
	cufftDoubleComplex *dst = d_out + static_cast<size_t>(p) * static_cast<size_t>(out_elems);

	const int idx0 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
	const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
	for (int idx = idx0; idx < out_elems; idx += stride)
	{
		const int i = idx / out_hx;
		const int j = idx - i * out_hx;
		const int ip = (i < out_hx) ? i : (i - out_dim);
		const int ii = (ip < 0) ? (ip + in_dim) : ip;
		cufftDoubleComplex v = src[ii * in_hx + j];
		v.x *= inv_in_n2;
		v.y *= inv_in_n2;
		dst[idx] = v;
	}
}

// Upscale: out_dim > in_dim (d_out must be zero-initialized!), circular mask ip^2 + j^2 <= (in_hx - 1)^2
__global__ void k_windowFourierUpscale2D_FP64(
	const cufftDoubleComplex * __restrict__ d_in,
	cufftDoubleComplex * __restrict__ d_out,
	int n_batch,
	int in_dim,
	int in_hx,
	int out_dim,
	int out_hx,
	double inv_in_n2)
{
	const int p = static_cast<int>(blockIdx.y);
	if (p >= n_batch) return;

	const long long max_r2 = static_cast<long long>(in_hx - 1) * static_cast<long long>(in_hx - 1);
	const int in_elems = in_dim * in_hx;
	const int out_elems = out_dim * out_hx;
	const cufftDoubleComplex *src = d_in + static_cast<size_t>(p) * static_cast<size_t>(in_elems);
	cufftDoubleComplex *dst = d_out + static_cast<size_t>(p) * static_cast<size_t>(out_elems);

	const int idx0 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
	const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
	for (int idx = idx0; idx < in_elems; idx += stride)
	{
		const int i = idx / in_hx;
		const int j = idx - i * in_hx;
		const int ip = (i < in_hx) ? i : (i - in_dim);
		if (static_cast<long long>(ip) * ip + static_cast<long long>(j) * j <= max_r2)
		{
			const int oi = (ip < 0) ? (ip + out_dim) : ip;
			cufftDoubleComplex v = src[idx];
			v.x *= inv_in_n2;
			v.y *= inv_in_n2;
			dst[oi * out_hx + j] = v;
		}
	}
}

// Optional real-space rewindow (--window), preserving exact stock src_init = -(extract_size / 2)
__global__ void k_rewindow2D_FP64(
	const double * __restrict__ d_src,
	double * __restrict__ d_dst,
	int n_batch,
	int cur_size,
	int win_size,
	int src_init)
{
	const int p = static_cast<int>(blockIdx.y);
	if (p >= n_batch) return;

	const int win_init = -(win_size / 2);
	const int cur_pix = cur_size * cur_size;
	const int win_pix = win_size * win_size;
	const double *src = d_src + static_cast<size_t>(p) * static_cast<size_t>(cur_pix);
	double *dst = d_dst + static_cast<size_t>(p) * static_cast<size_t>(win_pix);

	const int idx0 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
	const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
	for (int idx = idx0; idx < win_pix; idx += stride)
	{
		const int oy = idx / win_size;
		const int ox = idx - oy * win_size;
		const int sy = (oy + win_init) - src_init;
		const int sx = (ox + win_init) - src_init;
		if (sy >= 0 && sy < cur_size && sx >= 0 && sx < cur_size)
			dst[idx] = src[sy * cur_size + sx];
		else
			dst[idx] = 0.0;
	}
}

// -------------------- Optional Exact-RNG Two-Phase Dust Detection & Patch --------------------

// 1 block (256 threads) per particle. Static shared mem = 2*256*8 + 16 = ~4 KiB.
__global__ void k_computeBgStatsAndFindDust(
	const double * __restrict__ d_img,
	int n_batch,
	int out_size,
	int bg_r2,
	double bg_count,
	double white_dust_stddev,
	double black_dust_stddev,
	double * __restrict__ d_avg_out,
	double * __restrict__ d_std_out,
	int * __restrict__ d_white_idx,
	int * __restrict__ d_black_idx,
	int * __restrict__ d_white_cnt,
	int * __restrict__ d_black_cnt,
	int * __restrict__ d_overflow)
{
	const int p = static_cast<int>(blockIdx.x);
	if (p >= n_batch) return;

	const int tid = static_cast<int>(threadIdx.x);
	const int half = out_size / 2;
	const int pix = out_size * out_size;
	const double *img = d_img + static_cast<size_t>(p) * static_cast<size_t>(pix);

	double l_sum = 0.0, l_sum2 = 0.0;
	for (int idx = tid; idx < pix; idx += 256)
	{
		const int y = idx / out_size;
		const int x = idx - y * out_size;
		const int i = y - half;
		const int j = x - half;
		if (i * i + j * j > bg_r2)
		{
			const double v = img[idx];
			l_sum += v;
			l_sum2 += v * v;
		}
	}

	__shared__ double s_sum[256];
	__shared__ double s_sum2[256];
	__shared__ double s_avg;
	__shared__ double s_std;
	__shared__ int s_wcnt;
	__shared__ int s_bcnt;

	s_sum[tid] = l_sum;
	s_sum2[tid] = l_sum2;
	__syncthreads();

	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			s_sum[tid] += s_sum[tid + s];
			s_sum2[tid] += s_sum2[tid + s];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		const double avg = s_sum[0] / bg_count;
		const double var = s_sum2[0] / bg_count - avg * avg;
		const double sd = (var > 0.0) ? sqrt(var) : 0.0;
		s_avg = avg;
		s_std = sd;
		d_avg_out[p] = avg;
		d_std_out[p] = sd;
		s_wcnt = 0;
		s_bcnt = 0;
	}
	__syncthreads();

	const double avg = s_avg;
	const double sd = s_std;
	const double w_thr = white_dust_stddev * sd;
	const double b_thr = -black_dust_stddev * sd;
	const bool do_w = (white_dust_stddev > 0.0);
	const bool do_b = (black_dust_stddev > 0.0);
	int *w_out = d_white_idx + static_cast<size_t>(p) * static_cast<size_t>(kMaxDustPerPart);
	int *b_out = d_black_idx + static_cast<size_t>(p) * static_cast<size_t>(kMaxDustPerPart);

	for (int idx = tid; idx < pix; idx += 256)
	{
		const double diff = img[idx] - avg;
		if (do_w && diff > w_thr)
		{
			const int pos = atomicAdd(&s_wcnt, 1);
			if (pos < kMaxDustPerPart)
				w_out[pos] = idx;
			else
				*d_overflow = 1;
		}
		else if (do_b && diff < b_thr)
		{
			const int pos = atomicAdd(&s_bcnt, 1);
			if (pos < kMaxDustPerPart)
				b_out[pos] = idx;
			else
				*d_overflow = 1;
		}
	}
	__syncthreads();

	if (tid == 0)
	{
		d_white_cnt[p] = (s_wcnt < kMaxDustPerPart) ? s_wcnt : kMaxDustPerPart;
		d_black_cnt[p] = (s_bcnt < kMaxDustPerPart) ? s_bcnt : kMaxDustPerPart;
	}
}

__global__ void k_applyDustPatches(
	double * __restrict__ d_img,
	const DustPatch * __restrict__ d_patches,
	int n_patches,
	int out_pix)
{
	const int k = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
	if (k >= n_patches) return;
	const DustPatch dp = d_patches[k];
	d_img[static_cast<size_t>(dp.p) * static_cast<size_t>(out_pix) + static_cast<size_t>(dp.idx)] = dp.val;
}

// -------------------- Fused Ramp + Norm + Invert + FP64 Stats + Quantize --------------------

// 1 block (256 threads) per particle. Static shared memory = 4 * 256 * 8 = 8 KiB (<= 48 KiB).
__global__ void k_fusedRampNormInvertStatsCast(
	const double * __restrict__ d_img,
	unsigned char * __restrict__ d_out_packed,
	CudaPreprocess2DSliceStats * __restrict__ d_stats_out,
	int * __restrict__ d_skip_norm_out,
	int n_batch,
	int out_size,
	int do_normalise,
	int do_ramp,
	int do_invert_contrast,
	int write_float16,
	int bg_r2,
	double bg_D,
	double bg_E,
	double bg_F,
	double bg_G,
	double bg_H,
	double bg_I,
	double bg_denom)
{
	const int p = static_cast<int>(blockIdx.x);
	if (p >= n_batch) return;

	const int tid = static_cast<int>(threadIdx.x);
	const int half = out_size / 2;
	const int pix = out_size * out_size;
	const double *img = d_img + static_cast<size_t>(p) * static_cast<size_t>(pix);

	__shared__ double s_b0[256];
	__shared__ double s_b1[256];
	__shared__ double s_b2[256];
	__shared__ double s_b3[256];
	__shared__ double s_pA, s_pB, s_pC;
	__shared__ double s_avg, s_std;
	__shared__ int s_skip_norm;

	if (tid == 0)
	{
		s_pA = 0.0; s_pB = 0.0; s_pC = 0.0;
		s_avg = 0.0; s_std = 1.0;
		s_skip_norm = 0;
	}
	__syncthreads();

	if (do_normalise)
	{
		if (do_ramp)
		{
			double lJ = 0.0, lK = 0.0, lL = 0.0;
			for (int idx = tid; idx < pix; idx += 256)
			{
				const int y = idx / out_size;
				const int x = idx - y * out_size;
				const int i = y - half;
				const int j = x - half;
				if (i * i + j * j > bg_r2)
				{
					const double z = img[idx];
					lJ += static_cast<double>(j) * z;
					lK += static_cast<double>(i) * z;
					lL += z;
				}
			}
			s_b0[tid] = lJ;
			s_b1[tid] = lK;
			s_b2[tid] = lL;
			__syncthreads();

			for (int s = 128; s > 0; s >>= 1)
			{
				if (tid < s)
				{
					s_b0[tid] += s_b0[tid + s];
					s_b1[tid] += s_b1[tid + s];
					s_b2[tid] += s_b2[tid + s];
				}
				__syncthreads();
			}

			if (tid == 0)
			{
				const double J = s_b0[0];
				const double K = s_b1[0];
				const double L = s_b2[0];
				s_pA = (bg_H * bg_H * J - bg_G * bg_I * J + bg_E * bg_I * K + bg_F * bg_G * L - bg_H * (bg_F * K + bg_E * L)) / bg_denom;
				s_pB = (bg_E * bg_I * J + bg_F * bg_F * K - bg_D * bg_I * K + bg_D * bg_H * L - bg_F * (bg_H * J + bg_E * L)) / bg_denom;
				s_pC = (bg_F * bg_G * J - bg_E * bg_H * J - bg_E * bg_F * K + bg_D * bg_H * K + bg_E * bg_E * L - bg_D * bg_G * L) / bg_denom;
			}
			__syncthreads();
		}

		const double pA = s_pA;
		const double pB = s_pB;
		const double pC = s_pC;

		double l_sum = 0.0, l_sum2 = 0.0;
		for (int idx = tid; idx < pix; idx += 256)
		{
			const int y = idx / out_size;
			const int x = idx - y * out_size;
			const int i = y - half;
			const int j = x - half;
			if (i * i + j * j > bg_r2)
			{
				double v = img[idx];
				if (do_ramp)
					v -= (pA * static_cast<double>(j) + pB * static_cast<double>(i) + pC);
				l_sum += v;
				l_sum2 += v * v;
			}
		}
		s_b0[tid] = l_sum;
		s_b1[tid] = l_sum2;
		__syncthreads();

		for (int s = 128; s > 0; s >>= 1)
		{
			if (tid < s)
			{
				s_b0[tid] += s_b0[tid + s];
				s_b1[tid] += s_b1[tid + s];
			}
			__syncthreads();
		}

		if (tid == 0)
		{
			const double avg = s_b0[0] / bg_I;
			const double var = s_b1[0] / bg_I - avg * avg;
			const double sd = (var > 0.0) ? sqrt(var) : 0.0;
			s_avg = avg;
			s_std = sd;
			s_skip_norm = (sd < 1e-10) ? 1 : 0;
			d_skip_norm_out[p] = s_skip_norm;
		}
		__syncthreads();
	}
	else if (tid == 0)
	{
		d_skip_norm_out[p] = 0;
	}

	const double pA = s_pA;
	const double pB = s_pB;
	const double pC = s_pC;
	const double avg = s_avg;
	const double sd = s_std;
	const int skip_norm = s_skip_norm;

	double l_min = DBL_MAX;
	double l_max = -DBL_MAX;
	double l_s1 = 0.0;
	double l_s2 = 0.0;

	if (write_float16)
	{
		unsigned short *dst16 = reinterpret_cast<unsigned short *>(d_out_packed) + static_cast<size_t>(p) * static_cast<size_t>(pix);
		for (int idx = tid; idx < pix; idx += 256)
		{
			double v = img[idx];
			if (do_normalise)
			{
				if (do_ramp)
				{
					const int y = idx / out_size;
					const int x = idx - y * out_size;
					v -= (pA * static_cast<double>(x - half) + pB * static_cast<double>(y - half) + pC);
				}
				if (!skip_norm)
					v = (v - avg) / sd;
			}
			if (do_invert_contrast)
				v = -v;
			if (v < l_min) l_min = v;
			if (v > l_max) l_max = v;
			l_s1 += v;
			l_s2 += v * v;
			dst16[idx] = relion_float2half_dev(static_cast<float>(v));
		}
	}
	else
	{
		float *dst32 = reinterpret_cast<float *>(d_out_packed) + static_cast<size_t>(p) * static_cast<size_t>(pix);
		for (int idx = tid; idx < pix; idx += 256)
		{
			double v = img[idx];
			if (do_normalise)
			{
				if (do_ramp)
				{
					const int y = idx / out_size;
					const int x = idx - y * out_size;
					v -= (pA * static_cast<double>(x - half) + pB * static_cast<double>(y - half) + pC);
				}
				if (!skip_norm)
					v = (v - avg) / sd;
			}
			if (do_invert_contrast)
				v = -v;
			if (v < l_min) l_min = v;
			if (v > l_max) l_max = v;
			l_s1 += v;
			l_s2 += v * v;
			dst32[idx] = static_cast<float>(v);
		}
	}

	s_b0[tid] = l_min;
	s_b1[tid] = l_max;
	s_b2[tid] = l_s1;
	s_b3[tid] = l_s2;
	__syncthreads();

	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			if (s_b0[tid + s] < s_b0[tid]) s_b0[tid] = s_b0[tid + s];
			if (s_b1[tid + s] > s_b1[tid]) s_b1[tid] = s_b1[tid + s];
			s_b2[tid] += s_b2[tid + s];
			s_b3[tid] += s_b3[tid + s];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		const double inv_n = 1.0 / static_cast<double>(pix);
		const double mean = s_b2[0] * inv_n;
		double var = s_b3[0] * inv_n - mean * mean;
		if (var < 0.0) var = 0.0;
		CudaPreprocess2DSliceStats st;
		st.min_val = s_b0[0];
		st.max_val = s_b1[0];
		st.sum_val = s_b2[0];
		st.sum2_val = s_b3[0];
		st.slice_std = sqrt(var);
		d_stats_out[p] = st;
	}
}

} // anonymous namespace

struct CudaPreprocess2DContext
{
	CudaPreprocess2DConfig cfg;
	int batch_cap = 0;
	int num_optics = 0;
	int cur_nx_mic = 0;
	int cur_ny_mic = 0;
	size_t mic_cap_pixels = 0;
	bool has_dust = false;

	// Precomputed background circle geometry for out_size
	int bg_r2 = 0;
	double bg_D = 0.0, bg_E = 0.0, bg_F = 0.0, bg_G = 0.0, bg_H = 0.0, bg_I = 0.0, bg_denom = 1.0;

	cudaStream_t stream = 0;
	bool has_stream = false;

	// cuFFT plans (manual shared workspace d_work)
	cufftHandle plan_ctf_d2z = 0, plan_ctf_z2d = 0;
	cufftHandle plan_res_d2z = 0, plan_res_z2d = 0;
	bool has_ctf_d2z = false, has_ctf_z2d = false;
	bool has_res_d2z = false, has_res_z2d = false;
	bool res_d2z_reuses_ctf = false;
	void *d_work = NULL;

	// Device buffers
	float *d_mic = NULL;
	float *d_in_f32 = NULL; // for --operate_on
	double *d_real_a = NULL;
	double *d_real_b = NULL;
	cufftDoubleComplex *d_fft_a = NULL;
	cufftDoubleComplex *d_fft_b = NULL;
	double *d_Fctf_shared = NULL;
	CudaPreprocess2DParticle *d_parts = NULL;
	unsigned char *d_out_packed = NULL;
	CudaPreprocess2DSliceStats *d_stats = NULL;
	int *d_skip_norm = NULL;

	// Optics LUTs (for per-particle analytic CTF when do_ctf)
	int *d_og_has_mag = NULL;
	double *d_og_mag = NULL;
	std::vector<double *> d_gamma_vec;
	double **d_gamma_ptrs = NULL;

	// Optional dust buffers
	double *d_dust_avg = NULL;
	double *d_dust_std = NULL;
	int *d_dust_widx = NULL;
	int *d_dust_bidx = NULL;
	int *d_dust_wcnt = NULL;
	int *d_dust_bcnt = NULL;
	int *d_dust_overflow = NULL;
	DustPatch *d_dust_patches = NULL;
	size_t dust_patch_cap = 0;

	// Compact pinned host staging
	unsigned char *h_out_pinned = NULL;
	CudaPreprocess2DSliceStats *h_stats_pinned = NULL;
	int *h_skip_norm_pinned = NULL;
	float *h_in_pinned = NULL; // for --operate_on
};

static bool runPostPipelineBatch(
	CudaPreprocess2DContext *ctx,
	double *d_real_final,
	int n_batch,
	CudaPreprocessRndGausFn rnd_gaus_fn,
	unsigned char *h_out_dst,
	CudaPreprocess2DSliceStats *h_stats_dst,
	int *h_skip_norm_dst)
{
	const int out_size = ctx->cfg.out_size;
	const int out_pix = out_size * out_size;
	const size_t slice_bytes = static_cast<size_t>(out_pix) * (ctx->cfg.write_float16 ? 2ULL : 4ULL);

	// Optional bit-exact host-RNG two-phase dust removal
	if (ctx->has_dust)
	{
		if (!rnd_gaus_fn)
			return false;

		if (cudaMemsetAsync(ctx->d_dust_overflow, 0, sizeof(int), ctx->stream) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}

		k_computeBgStatsAndFindDust<<<static_cast<unsigned int>(n_batch), 256, 0, ctx->stream>>>(
			d_real_final,
			n_batch,
			out_size,
			ctx->bg_r2,
			ctx->bg_I,
			ctx->cfg.white_dust_stddev,
			ctx->cfg.black_dust_stddev,
			ctx->d_dust_avg,
			ctx->d_dust_std,
			ctx->d_dust_widx,
			ctx->d_dust_bidx,
			ctx->d_dust_wcnt,
			ctx->d_dust_bcnt,
			ctx->d_dust_overflow);
		if (cudaGetLastError() != cudaSuccess)
			return false;

		std::vector<double> h_avg(n_batch), h_std(n_batch);
		std::vector<int> h_wcnt(n_batch), h_bcnt(n_batch);
		int h_overflow = 0;
		if (cudaMemcpyAsync(h_avg.data(), ctx->d_dust_avg, n_batch * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
			cudaMemcpyAsync(h_std.data(), ctx->d_dust_std, n_batch * sizeof(double), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
			cudaMemcpyAsync(h_wcnt.data(), ctx->d_dust_wcnt, n_batch * sizeof(int), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
			cudaMemcpyAsync(h_bcnt.data(), ctx->d_dust_bcnt, n_batch * sizeof(int), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
			cudaMemcpyAsync(&h_overflow, ctx->d_dust_overflow, sizeof(int), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
			cudaStreamSynchronize(ctx->stream) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}

		if (h_overflow != 0)
		{
			// Rare fallback: >4096 dust pixels in a single box -> exact serial host pass over batch
			const size_t batch_elems = static_cast<size_t>(n_batch) * static_cast<size_t>(out_pix);
			std::vector<double> h_imgs(batch_elems);
			if (cudaMemcpy(h_imgs.data(), d_real_final, batch_elems * sizeof(double), cudaMemcpyDeviceToHost) != cudaSuccess)
			{
				cudaGetLastError();
				return false;
			}
			for (int p = 0; p < n_batch; p++)
			{
				double *img = h_imgs.data() + static_cast<size_t>(p) * static_cast<size_t>(out_pix);
				const double avg = h_avg[p];
				const double sd = h_std[p];
				if (ctx->cfg.white_dust_stddev > 0.0)
				{
					const double thr = ctx->cfg.white_dust_stddev * sd;
					for (int idx = 0; idx < out_pix; idx++)
						if (img[idx] - avg > thr)
							img[idx] = static_cast<double>(rnd_gaus_fn(static_cast<float>(avg), static_cast<float>(sd)));
				}
				if (ctx->cfg.black_dust_stddev > 0.0)
				{
					const double thr = -ctx->cfg.black_dust_stddev * sd;
					for (int idx = 0; idx < out_pix; idx++)
						if (img[idx] - avg < thr)
							img[idx] = static_cast<double>(rnd_gaus_fn(static_cast<float>(avg), static_cast<float>(sd)));
				}
			}
			if (cudaMemcpyAsync(d_real_final, h_imgs.data(), batch_elems * sizeof(double), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
			{
				cudaGetLastError();
				return false;
			}
		}
		else
		{
			int total_w = 0, total_b = 0;
			for (int p = 0; p < n_batch; p++)
			{
				total_w += h_wcnt[p];
				total_b += h_bcnt[p];
			}
			if (total_w > 0 || total_b > 0)
			{
				std::vector<DustPatch> patches;
				patches.reserve(static_cast<size_t>(total_w + total_b));
				std::vector<int> w_idx, b_idx;

				for (int p = 0; p < n_batch; p++)
				{
					const int wc = h_wcnt[p];
					const int bc = h_bcnt[p];
					if (wc == 0 && bc == 0) continue;

					w_idx.resize(wc);
					b_idx.resize(bc);
					if (wc > 0 && cudaMemcpy(w_idx.data(), ctx->d_dust_widx + static_cast<size_t>(p) * kMaxDustPerPart,
					                         wc * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
					{
						cudaGetLastError();
						return false;
					}
					if (bc > 0 && cudaMemcpy(b_idx.data(), ctx->d_dust_bidx + static_cast<size_t>(p) * kMaxDustPerPart,
					                         bc * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess)
					{
						cudaGetLastError();
						return false;
					}
					std::sort(w_idx.begin(), w_idx.end());
					std::sort(b_idx.begin(), b_idx.end());

					const double avg = h_avg[p];
					const double sd = h_std[p];
					const double b_thr = -ctx->cfg.black_dust_stddev * sd;

					// Exact stock draw order: white pass in ascending row-major order, then black pass
					if (ctx->cfg.white_dust_stddev > 0.0)
					{
						for (int k = 0; k < wc; k++)
						{
							const int idx = w_idx[k];
							const double nv = static_cast<double>(rnd_gaus_fn(static_cast<float>(avg), static_cast<float>(sd)));
							if (ctx->cfg.black_dust_stddev > 0.0 && (nv - avg) < b_thr)
							{
								// Re-trigger in black pass at exact row-major position (avoid duplicate patch!)
								auto it = std::lower_bound(b_idx.begin(), b_idx.end(), idx);
								b_idx.insert(it, idx);
							}
							else
							{
								patches.push_back(DustPatch{p, idx, nv});
							}
						}
					}
					if (ctx->cfg.black_dust_stddev > 0.0)
					{
						for (size_t k = 0; k < b_idx.size(); k++)
						{
							const double nv = static_cast<double>(rnd_gaus_fn(static_cast<float>(avg), static_cast<float>(sd)));
							patches.push_back(DustPatch{p, b_idx[k], nv});
						}
					}
				}

				if (!patches.empty())
				{
					if (patches.size() > ctx->dust_patch_cap)
					{
						if (ctx->d_dust_patches) { cudaFree(ctx->d_dust_patches); ctx->d_dust_patches = NULL; }
						ctx->dust_patch_cap = std::max<size_t>(patches.size(), 4096);
						if (cudaMalloc(&ctx->d_dust_patches, ctx->dust_patch_cap * sizeof(DustPatch)) != cudaSuccess)
						{
							ctx->dust_patch_cap = 0;
							cudaGetLastError();
							return false;
						}
					}
					if (cudaMemcpyAsync(ctx->d_dust_patches, patches.data(), patches.size() * sizeof(DustPatch),
					                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
					{
						cudaGetLastError();
						return false;
					}
					const int n_p = static_cast<int>(patches.size());
					k_applyDustPatches<<<static_cast<unsigned int>((n_p + 255) / 256), 256, 0, ctx->stream>>>(
						d_real_final, ctx->d_dust_patches, n_p, out_pix);
					if (cudaGetLastError() != cudaSuccess)
						return false;
				}
			}
		}
	}

	// Fused ramp subtraction + background norm + contrast invert + FP64 stats + exact Float16/Float32 cast
	k_fusedRampNormInvertStatsCast<<<static_cast<unsigned int>(n_batch), 256, 0, ctx->stream>>>(
		d_real_final,
		ctx->d_out_packed,
		ctx->d_stats,
		ctx->d_skip_norm,
		n_batch,
		out_size,
		ctx->cfg.do_normalise,
		ctx->cfg.do_ramp,
		ctx->cfg.do_invert_contrast,
		ctx->cfg.write_float16,
		ctx->bg_r2,
		ctx->bg_D,
		ctx->bg_E,
		ctx->bg_F,
		ctx->bg_G,
		ctx->bg_H,
		ctx->bg_I,
		ctx->bg_denom);
	if (cudaGetLastError() != cudaSuccess)
		return false;

	const size_t copy_bytes = static_cast<size_t>(n_batch) * slice_bytes;
	if (cudaMemcpyAsync(ctx->h_out_pinned, ctx->d_out_packed, copy_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
		cudaMemcpyAsync(ctx->h_stats_pinned, ctx->d_stats, n_batch * sizeof(CudaPreprocess2DSliceStats), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
		cudaMemcpyAsync(ctx->h_skip_norm_pinned, ctx->d_skip_norm, n_batch * sizeof(int), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
		cudaStreamSynchronize(ctx->stream) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	std::memcpy(h_out_dst, ctx->h_out_pinned, copy_bytes);
	std::memcpy(h_stats_dst, ctx->h_stats_pinned, n_batch * sizeof(CudaPreprocess2DSliceStats));
	std::memcpy(h_skip_norm_dst, ctx->h_skip_norm_pinned, n_batch * sizeof(int));
	return true;
}

static bool runStageBAndRewindow(
	CudaPreprocess2DContext *ctx,
	double *d_in_ext,
	double *d_scratch_other,
	int n_batch,
	double *&d_out_final)
{
	double *d_cur = d_in_ext;
	double *d_alt = d_scratch_other;

	if (ctx->cfg.do_rescale)
	{
		const int ext_size = ctx->cfg.extract_size;
		const int ext_hx = ext_size / 2 + 1;
		const int sc = ctx->cfg.scale;
		const int sc_hx = sc / 2 + 1;
		const double inv_ext_n2 = 1.0 / (static_cast<double>(ext_size) * static_cast<double>(ext_size));

		if (cufftExecD2Z(ctx->plan_res_d2z, d_cur, ctx->d_fft_a) != CUFFT_SUCCESS)
		{
			cudaGetLastError();
			return false;
		}

		const int threads = 256;
		if (sc <= ext_size)
		{
			const int out_elems = sc * sc_hx;
			dim3 grid(static_cast<unsigned int>((out_elems + threads - 1) / threads), static_cast<unsigned int>(n_batch));
			k_windowFourierDownscale2D_FP64<<<grid, threads, 0, ctx->stream>>>(
				ctx->d_fft_a, ctx->d_fft_b, n_batch, ext_size, ext_hx, sc, sc_hx, inv_ext_n2);
		}
		else
		{
			const size_t zero_bytes = static_cast<size_t>(ctx->batch_cap) * static_cast<size_t>(sc) * static_cast<size_t>(sc_hx) * sizeof(cufftDoubleComplex);
			if (cudaMemsetAsync(ctx->d_fft_b, 0, zero_bytes, ctx->stream) != cudaSuccess)
			{
				cudaGetLastError();
				return false;
			}
			const int in_elems = ext_size * ext_hx;
			dim3 grid(static_cast<unsigned int>((in_elems + threads - 1) / threads), static_cast<unsigned int>(n_batch));
			k_windowFourierUpscale2D_FP64<<<grid, threads, 0, ctx->stream>>>(
				ctx->d_fft_a, ctx->d_fft_b, n_batch, ext_size, ext_hx, sc, sc_hx, inv_ext_n2);
		}
		if (cudaGetLastError() != cudaSuccess)
			return false;

		if (cufftExecZ2D(ctx->plan_res_z2d, ctx->d_fft_b, d_cur) != CUFFT_SUCCESS)
		{
			cudaGetLastError();
			return false;
		}
	}

	if (ctx->cfg.do_rewindow)
	{
		const int cur_size = ctx->cfg.do_rescale ? ctx->cfg.scale : ctx->cfg.extract_size;
		const int win_size = ctx->cfg.window;
		// Preserve exact stock origin: MultidimArray::resize inside rescale() keeps xinit = -(extract_size/2)
		const int src_init = -(ctx->cfg.extract_size / 2);
		const int win_pix = win_size * win_size;
		const int threads = 256;
		dim3 grid(static_cast<unsigned int>((win_pix + threads - 1) / threads), static_cast<unsigned int>(n_batch));
		k_rewindow2D_FP64<<<grid, threads, 0, ctx->stream>>>(
			d_cur, d_alt, n_batch, cur_size, win_size, src_init);
		if (cudaGetLastError() != cudaSuccess)
			return false;
		d_out_final = d_alt;
	}
	else
	{
		d_out_final = d_cur;
	}
	return true;
}

CudaPreprocess2DContext *cudaPreprocess2DCreate(
	const CudaPreprocess2DConfig &cfg,
	const CudaPreprocess2DOpticsHost *optics,
	int num_optics,
	std::string &fail_reason)
{
	fail_reason.clear();
	if (isGpuPreprocessDisabled())
	{
		fail_reason = "RELION_NO_GPU_PREPROCESS is set";
		return NULL;
	}
	if (cfg.extract_size <= 0 || (cfg.extract_size & 1) != 0 ||
		cfg.ctf_extract_size <= 0 || (cfg.ctf_extract_size & 1) != 0 ||
		cfg.scale <= 0 || (cfg.scale & 1) != 0 ||
		cfg.out_size <= 0 || (cfg.out_size & 1) != 0)
	{
		fail_reason = "box dimensions must be positive even integers";
		return NULL;
	}
	if (cfg.do_normalise && 2 * cfg.bg_radius > cfg.out_size)
	{
		fail_reason = "2*bg_radius exceeds output image size";
		return NULL;
	}

	// Precompute exact background geometry on host before touching GPU
	const int out_size = cfg.out_size;
	const int out_half = out_size / 2;
	const int bg_r2 = cfg.bg_radius * cfg.bg_radius;
	double bg_D = 0.0, bg_E = 0.0, bg_F = 0.0, bg_G = 0.0, bg_H = 0.0, bg_I = 0.0, bg_denom = 1.0;
	if (cfg.do_normalise)
	{
		for (int y = 0; y < out_size; y++)
		{
			const int i = y - out_half;
			const double yd = static_cast<double>(i);
			for (int x = 0; x < out_size; x++)
			{
				const int j = x - out_half;
				if (i * i + j * j > bg_r2)
				{
					const double xd = static_cast<double>(j);
					bg_D += xd * xd;
					bg_E += xd * yd;
					bg_F += xd;
					bg_G += yd * yd;
					bg_H += yd;
					bg_I += 1.0;
				}
			}
		}
		if (bg_I < 0.9)
		{
			fail_reason = "no background pixels outside bg_radius";
			return NULL;
		}
		if (cfg.do_ramp)
		{
			bg_denom = bg_F * bg_F * bg_G - 2.0 * bg_E * bg_F * bg_H + bg_D * bg_H * bg_H
			         + bg_E * bg_E * bg_I - bg_D * bg_G * bg_I;
			if (bg_I < 5.0 || fabs(bg_denom) < 1e-30)
			{
				fail_reason = "degenerate background ramp geometry";
				return NULL;
			}
		}
	}

	// Acquire per-physical-GPU semaphore ONLY for VRAM probing + fixed Create() allocations!
	// Released automatically when sem_guard leaves scope (NEVER held across micrographs/MPI!).
	CudaDeviceSemGuard sem_guard;
	if (!sem_guard.lock(cfg.gpu_dev_id, kPrepSemMagic))
	{
		fail_reason = "failed to acquire per-GPU semaphore";
		return NULL;
	}

	ScopedCudaDeviceGuard dev_guard(true, cfg.gpu_dev_id);
	if (!dev_guard.ok())
	{
		fail_reason = "cudaSetDevice failed";
		return NULL;
	}

	CudaPreprocess2DContext *ctx = new CudaPreprocess2DContext();
	ctx->cfg = cfg;
	ctx->num_optics = std::max(0, num_optics);
	ctx->has_dust = (cfg.do_normalise != 0) && (cfg.white_dust_stddev > 0.0 || cfg.black_dust_stddev > 0.0);
	ctx->bg_r2 = bg_r2;
	ctx->bg_D = bg_D; ctx->bg_E = bg_E; ctx->bg_F = bg_F;
	ctx->bg_G = bg_G; ctx->bg_H = bg_H; ctx->bg_I = bg_I;
	ctx->bg_denom = bg_denom;

	const int max_box = std::max(std::max(cfg.extract_size, cfg.ctf_extract_size), std::max(cfg.scale, cfg.out_size));
	const size_t max_real_pix = static_cast<size_t>(max_box) * static_cast<size_t>(max_box);
	int batch_cap = static_cast<int>((64ULL << 20) / std::max<size_t>(1, max_real_pix * sizeof(double)));
	batch_cap = std::max(4, std::min(64, batch_cap));
	ctx->batch_cap = batch_cap;

	if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess)
	{
		fail_reason = "cudaStreamCreateWithFlags failed";
		cudaPreprocess2DDestroy(ctx);
		return NULL;
	}
	ctx->has_stream = true;

	// Build batched 2D cuFFT plans with cufftSetAutoAllocation(0) so all plans share ONE d_work
	auto makePlan2D = [&](cufftHandle &plan, bool &flag, int dim, cufftType type, size_t &ws_out) -> bool {
		long long int n[2] = {dim, dim};
		const int hx = dim / 2 + 1;
		long long int r_embed[2] = {dim, dim};
		long long int c_embed[2] = {dim, hx};
		const long long int rdist = static_cast<long long int>(dim) * static_cast<long long int>(dim);
		const long long int cdist = static_cast<long long int>(dim) * static_cast<long long int>(hx);
		if (cufftCreate(&plan) != CUFFT_SUCCESS) return false;
		flag = true;
		if (cufftSetAutoAllocation(plan, 0) != CUFFT_SUCCESS) return false;
		if (type == CUFFT_D2Z)
		{
			if (cufftMakePlanMany64(plan, 2, n, r_embed, 1, rdist, c_embed, 1, cdist, CUFFT_D2Z, batch_cap, &ws_out) != CUFFT_SUCCESS)
				return false;
		}
		else
		{
			if (cufftMakePlanMany64(plan, 2, n, c_embed, 1, cdist, r_embed, 1, rdist, CUFFT_Z2D, batch_cap, &ws_out) != CUFFT_SUCCESS)
				return false;
		}
		if (cufftSetStream(plan, ctx->stream) != CUFFT_SUCCESS) return false;
		return true;
	};

	size_t ws_max = 0;
	if (cfg.do_ctf)
	{
		size_t ws1 = 0, ws2 = 0;
		if (!makePlan2D(ctx->plan_ctf_d2z, ctx->has_ctf_d2z, cfg.ctf_extract_size, CUFFT_D2Z, ws1) ||
			!makePlan2D(ctx->plan_ctf_z2d, ctx->has_ctf_z2d, cfg.ctf_extract_size, CUFFT_Z2D, ws2))
		{
			fail_reason = "cuFFT CTF plan creation failed";
			cudaPreprocess2DDestroy(ctx);
			return NULL;
		}
		ws_max = std::max(ws_max, std::max(ws1, ws2));
	}
	if (cfg.do_rescale)
	{
		size_t ws1 = 0, ws2 = 0;
		if (cfg.do_ctf && cfg.ctf_extract_size == cfg.extract_size)
		{
			ctx->plan_res_d2z = ctx->plan_ctf_d2z;
			ctx->res_d2z_reuses_ctf = true;
		}
		else if (!makePlan2D(ctx->plan_res_d2z, ctx->has_res_d2z, cfg.extract_size, CUFFT_D2Z, ws1))
		{
			fail_reason = "cuFFT rescale D2Z plan creation failed";
			cudaPreprocess2DDestroy(ctx);
			return NULL;
		}
		if (!makePlan2D(ctx->plan_res_z2d, ctx->has_res_z2d, cfg.scale, CUFFT_Z2D, ws2))
		{
			fail_reason = "cuFFT rescale Z2D plan creation failed";
			cudaPreprocess2DDestroy(ctx);
			return NULL;
		}
		ws_max = std::max(ws_max, std::max(ws1, ws2));
	}

	const size_t ctf_fft_elems = static_cast<size_t>(cfg.ctf_extract_size) * static_cast<size_t>(cfg.ctf_extract_size / 2 + 1);
	const size_t ext_fft_elems = static_cast<size_t>(cfg.extract_size) * static_cast<size_t>(cfg.extract_size / 2 + 1);
	const size_t sc_fft_elems  = static_cast<size_t>(cfg.scale) * static_cast<size_t>(cfg.scale / 2 + 1);
	const size_t max_fft_a_elems = std::max(cfg.do_ctf ? ctf_fft_elems : 0ULL, cfg.do_rescale ? ext_fft_elems : 0ULL);

	const size_t real_buf_bytes = static_cast<size_t>(batch_cap) * max_real_pix * sizeof(double);
	const size_t fft_a_bytes = static_cast<size_t>(batch_cap) * max_fft_a_elems * sizeof(cufftDoubleComplex);
	const size_t fft_b_bytes = cfg.do_rescale ? (static_cast<size_t>(batch_cap) * sc_fft_elems * sizeof(cufftDoubleComplex)) : 0ULL;
	const size_t mic_bytes = (!cfg.is_operate_mode && cfg.init_mic_pixels > 0) ? (cfg.init_mic_pixels * sizeof(float)) : 0ULL;
	const size_t in_f32_bytes = cfg.is_operate_mode
		? (static_cast<size_t>(batch_cap) * static_cast<size_t>(cfg.extract_size) * static_cast<size_t>(cfg.extract_size) * sizeof(float))
		: 0ULL;
	const size_t out_slice_bytes = static_cast<size_t>(out_size) * static_cast<size_t>(out_size) * (cfg.write_float16 ? 2ULL : 4ULL);
	const size_t out_buf_bytes = static_cast<size_t>(batch_cap) * out_slice_bytes;
	const size_t fctf_bytes = cfg.do_ctf ? (ctf_fft_elems * sizeof(double)) : 0ULL;
	const size_t part_bytes = static_cast<size_t>(batch_cap) * sizeof(CudaPreprocess2DParticle);
	const size_t stats_bytes = static_cast<size_t>(batch_cap) * (sizeof(CudaPreprocess2DSliceStats) + sizeof(int));
	const size_t dust_bytes = ctx->has_dust
		? (static_cast<size_t>(batch_cap) * (2ULL * sizeof(double) + 2ULL * sizeof(int) + 2ULL * kMaxDustPerPart * sizeof(int)) + sizeof(int))
		: 0ULL;

	size_t optics_bytes = 0;
	bool any_gamma = false;
	if (cfg.do_ctf && optics != NULL && ctx->num_optics > 0)
	{
		optics_bytes += static_cast<size_t>(ctx->num_optics) * (sizeof(int) + 4ULL * sizeof(double));
		for (int og = 0; og < ctx->num_optics; og++)
		{
			if (optics[og].gamma_offset != NULL)
			{
				any_gamma = true;
				optics_bytes += ctf_fft_elems * sizeof(double);
			}
		}
		if (any_gamma)
			optics_bytes += static_cast<size_t>(ctx->num_optics) * sizeof(double *);
	}

	const size_t total_req = 2ULL * real_buf_bytes + fft_a_bytes + fft_b_bytes + mic_bytes + in_f32_bytes
	                       + out_buf_bytes + fctf_bytes + part_bytes + stats_bytes + dust_bytes + optics_bytes + ws_max;
	const size_t base_margin = 512ULL << 20;

	size_t mem_free = 0, mem_tot = 0;
	const bool vram_ok = (cudaMemGetInfo(&mem_free, &mem_tot) == cudaSuccess)
	                  && (mem_free > base_margin)
	                  && ((mem_free - base_margin) > cfg.min_free_bytes)
	                  && ((mem_free - base_margin - cfg.min_free_bytes) > total_req);
	if (!vram_ok)
	{
		fail_reason = "insufficient GPU VRAM (~"
		            + std::to_string((total_req + base_margin + cfg.min_free_bytes) >> 20)
		            + " MiB required, " + std::to_string(mem_free >> 20) + " MiB free)";
		cudaPreprocess2DDestroy(ctx);
		return NULL;
	}

	// Allocate fixed device buffers
	if (cudaMalloc(&ctx->d_real_a, real_buf_bytes) != cudaSuccess ||
		cudaMalloc(&ctx->d_real_b, real_buf_bytes) != cudaSuccess ||
		(fft_a_bytes > 0 && cudaMalloc(&ctx->d_fft_a, fft_a_bytes) != cudaSuccess) ||
		(fft_b_bytes > 0 && cudaMalloc(&ctx->d_fft_b, fft_b_bytes) != cudaSuccess) ||
		(mic_bytes > 0 && cudaMalloc(&ctx->d_mic, mic_bytes) != cudaSuccess) ||
		(in_f32_bytes > 0 && cudaMalloc(&ctx->d_in_f32, in_f32_bytes) != cudaSuccess) ||
		(fctf_bytes > 0 && cudaMalloc(&ctx->d_Fctf_shared, fctf_bytes) != cudaSuccess) ||
		cudaMalloc(&ctx->d_parts, part_bytes) != cudaSuccess ||
		cudaMalloc(&ctx->d_out_packed, out_buf_bytes) != cudaSuccess ||
		cudaMalloc(&ctx->d_stats, static_cast<size_t>(batch_cap) * sizeof(CudaPreprocess2DSliceStats)) != cudaSuccess ||
		cudaMalloc(&ctx->d_skip_norm, static_cast<size_t>(batch_cap) * sizeof(int)) != cudaSuccess)
	{
		fail_reason = "cudaMalloc failed";
		cudaPreprocess2DDestroy(ctx);
		return NULL;
	}
	if (mic_bytes > 0)
		ctx->mic_cap_pixels = cfg.init_mic_pixels;

	// Zero-init real buffers so unused tail batch slots in cuFFT always contain finite zeros
	if (cudaMemsetAsync(ctx->d_real_a, 0, real_buf_bytes, ctx->stream) != cudaSuccess ||
		cudaMemsetAsync(ctx->d_real_b, 0, real_buf_bytes, ctx->stream) != cudaSuccess)
	{
		fail_reason = "cudaMemsetAsync failed";
		cudaPreprocess2DDestroy(ctx);
		return NULL;
	}

	if (ws_max > 0)
	{
		if (cudaMalloc(&ctx->d_work, ws_max) != cudaSuccess)
		{
			fail_reason = "cuFFT shared work area cudaMalloc failed";
			cudaPreprocess2DDestroy(ctx);
			return NULL;
		}
		if ((ctx->has_ctf_d2z && cufftSetWorkArea(ctx->plan_ctf_d2z, ctx->d_work) != CUFFT_SUCCESS) ||
			(ctx->has_ctf_z2d && cufftSetWorkArea(ctx->plan_ctf_z2d, ctx->d_work) != CUFFT_SUCCESS) ||
			(ctx->has_res_d2z && cufftSetWorkArea(ctx->plan_res_d2z, ctx->d_work) != CUFFT_SUCCESS) ||
			(ctx->has_res_z2d && cufftSetWorkArea(ctx->plan_res_z2d, ctx->d_work) != CUFFT_SUCCESS))
		{
			fail_reason = "cufftSetWorkArea failed";
			cudaPreprocess2DDestroy(ctx);
			return NULL;
		}
	}

	if (ctx->has_dust)
	{
		if (cudaMalloc(&ctx->d_dust_avg, batch_cap * sizeof(double)) != cudaSuccess ||
			cudaMalloc(&ctx->d_dust_std, batch_cap * sizeof(double)) != cudaSuccess ||
			cudaMalloc(&ctx->d_dust_widx, static_cast<size_t>(batch_cap) * kMaxDustPerPart * sizeof(int)) != cudaSuccess ||
			cudaMalloc(&ctx->d_dust_bidx, static_cast<size_t>(batch_cap) * kMaxDustPerPart * sizeof(int)) != cudaSuccess ||
			cudaMalloc(&ctx->d_dust_wcnt, batch_cap * sizeof(int)) != cudaSuccess ||
			cudaMalloc(&ctx->d_dust_bcnt, batch_cap * sizeof(int)) != cudaSuccess ||
			cudaMalloc(&ctx->d_dust_overflow, sizeof(int)) != cudaSuccess)
		{
			fail_reason = "dust scratch cudaMalloc failed";
			cudaPreprocess2DDestroy(ctx);
			return NULL;
		}
	}

	// Upload optional optics LUTs for per-particle analytic CTF
	if (cfg.do_ctf && optics != NULL && ctx->num_optics > 0)
	{
		std::vector<int> h_has_mag(ctx->num_optics, 0);
		std::vector<double> h_mag(static_cast<size_t>(ctx->num_optics) * 4, 0.0);
		for (int og = 0; og < ctx->num_optics; og++)
		{
			h_has_mag[og] = optics[og].has_mag;
			h_mag[og * 4 + 0] = optics[og].m00;
			h_mag[og * 4 + 1] = optics[og].m01;
			h_mag[og * 4 + 2] = optics[og].m10;
			h_mag[og * 4 + 3] = optics[og].m11;
		}
		if (cudaMalloc(&ctx->d_og_has_mag, ctx->num_optics * sizeof(int)) != cudaSuccess ||
			cudaMalloc(&ctx->d_og_mag, h_mag.size() * sizeof(double)) != cudaSuccess ||
			cudaMemcpy(ctx->d_og_has_mag, h_has_mag.data(), ctx->num_optics * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
			cudaMemcpy(ctx->d_og_mag, h_mag.data(), h_mag.size() * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
		{
			fail_reason = "optics mag matrix upload failed";
			cudaPreprocess2DDestroy(ctx);
			return NULL;
		}

		if (any_gamma)
		{
			ctx->d_gamma_vec.assign(ctx->num_optics, NULL);
			std::vector<double> tmp_g;
			for (int og = 0; og < ctx->num_optics; og++)
			{
				if (optics[og].gamma_offset != NULL)
				{
					if (cudaMalloc(&ctx->d_gamma_vec[og], ctf_fft_elems * sizeof(double)) != cudaSuccess)
					{
						fail_reason = "gammaOffset cudaMalloc failed";
						cudaPreprocess2DDestroy(ctx);
						return NULL;
					}
					if (sizeof(RFLOAT) == sizeof(double))
					{
						if (cudaMemcpy(ctx->d_gamma_vec[og], optics[og].gamma_offset, ctf_fft_elems * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
						{
							fail_reason = "gammaOffset upload failed";
							cudaPreprocess2DDestroy(ctx);
							return NULL;
						}
					}
					else
					{
						tmp_g.resize(ctf_fft_elems);
						for (size_t k = 0; k < ctf_fft_elems; k++)
							tmp_g[k] = static_cast<double>(optics[og].gamma_offset[k]);
						if (cudaMemcpy(ctx->d_gamma_vec[og], tmp_g.data(), ctf_fft_elems * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
						{
							fail_reason = "gammaOffset upload failed";
							cudaPreprocess2DDestroy(ctx);
							return NULL;
						}
					}
				}
			}
			if (cudaMalloc(&ctx->d_gamma_ptrs, ctx->num_optics * sizeof(double *)) != cudaSuccess ||
				cudaMemcpy(ctx->d_gamma_ptrs, ctx->d_gamma_vec.data(), ctx->num_optics * sizeof(double *), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "gammaOffset pointer table upload failed";
				cudaPreprocess2DDestroy(ctx);
				return NULL;
			}
		}
	}

	// Compact pinned host staging buffers
	if (cudaHostAlloc(&ctx->h_out_pinned, out_buf_bytes, cudaHostAllocDefault) != cudaSuccess ||
		cudaHostAlloc(&ctx->h_stats_pinned, static_cast<size_t>(batch_cap) * sizeof(CudaPreprocess2DSliceStats), cudaHostAllocDefault) != cudaSuccess ||
		cudaHostAlloc(&ctx->h_skip_norm_pinned, static_cast<size_t>(batch_cap) * sizeof(int), cudaHostAllocDefault) != cudaSuccess ||
		(in_f32_bytes > 0 && cudaHostAlloc(&ctx->h_in_pinned, in_f32_bytes, cudaHostAllocDefault) != cudaSuccess))
	{
		fail_reason = "cudaHostAlloc failed";
		cudaPreprocess2DDestroy(ctx);
		return NULL;
	}

	if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
	{
		fail_reason = "initial stream sync failed";
		cudaPreprocess2DDestroy(ctx);
		return NULL;
	}

	return ctx;
}

bool cudaPreprocess2DUploadMicrograph(
	CudaPreprocess2DContext *ctx,
	const float *h_mic,
	int nx_mic,
	int ny_mic,
	const double *h_shared_Fctf)
{
	if (!ctx || !h_mic || nx_mic <= 0 || ny_mic <= 0)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok())
		return false;

	const size_t npix = static_cast<size_t>(nx_mic) * static_cast<size_t>(ny_mic);
	if (npix > ctx->mic_cap_pixels)
	{
		const size_t need_bytes = npix * sizeof(float);
		const size_t base_margin = 512ULL << 20;
		size_t mem_free = 0, mem_tot = 0;
		if (cudaMemGetInfo(&mem_free, &mem_tot) != cudaSuccess ||
			mem_free <= base_margin ||
			(mem_free - base_margin) <= ctx->cfg.min_free_bytes ||
			(mem_free - base_margin - ctx->cfg.min_free_bytes) <= need_bytes)
		{
			cudaGetLastError();
			return false;
		}
		if (ctx->d_mic)
		{
			cudaFree(ctx->d_mic);
			ctx->d_mic = NULL;
			ctx->mic_cap_pixels = 0;
		}
		if (cudaMalloc(&ctx->d_mic, need_bytes) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
		ctx->mic_cap_pixels = npix;
	}

	if (cudaMemcpyAsync(ctx->d_mic, h_mic, npix * sizeof(float), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}
	ctx->cur_nx_mic = nx_mic;
	ctx->cur_ny_mic = ny_mic;

	std::vector<double> scaled;
	if (ctx->cfg.do_ctf && h_shared_Fctf != NULL)
	{
		const int ctf_size = ctx->cfg.ctf_extract_size;
		const size_t fft_elems = static_cast<size_t>(ctf_size) * static_cast<size_t>(ctf_size / 2 + 1);
		const double inv_n2 = 1.0 / (static_cast<double>(ctf_size) * static_cast<double>(ctf_size));
		scaled.resize(fft_elems);
		for (size_t k = 0; k < fft_elems; k++)
			scaled[k] = h_shared_Fctf[k] * inv_n2;
		if (cudaMemcpyAsync(ctx->d_Fctf_shared, scaled.data(), fft_elems * sizeof(double), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
	}

	// Ensure host staging buffers (h_mic and local scaled CTF) can be safely reused/destroyed on return
	if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	return true;
}

bool cudaPreprocess2DProcessMicrographChunk(
	CudaPreprocess2DContext *ctx,
	double mic_avg,
	const CudaPreprocess2DParticle *h_particles,
	int n_particles,
	bool use_shared_ctf,
	CudaPreprocessRndGausFn rnd_gaus_fn,
	unsigned char *h_out_payload,
	CudaPreprocess2DSliceStats *h_out_stats,
	int *h_out_skip_norm)
{
	if (!ctx || !h_particles || n_particles <= 0 || !h_out_payload || !h_out_stats || !h_out_skip_norm)
		return false;
	if (!ctx->d_mic || ctx->cur_nx_mic <= 0 || ctx->cur_ny_mic <= 0)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok())
		return false;

	const int out_size = ctx->cfg.out_size;
	const size_t slice_bytes = static_cast<size_t>(out_size) * static_cast<size_t>(out_size) * (ctx->cfg.write_float16 ? 2ULL : 4ULL);
	const int threads = 256;

	for (int p0 = 0; p0 < n_particles; p0 += ctx->batch_cap)
	{
		const int nb = std::min(ctx->batch_cap, n_particles - p0);
		if (cudaMemcpyAsync(ctx->d_parts, h_particles + p0, nb * sizeof(CudaPreprocess2DParticle),
		                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}

		double *d_ext = NULL;
		double *d_other = NULL;

		if (ctx->cfg.do_ctf)
		{
			const int ctf_size = ctx->cfg.ctf_extract_size;
			const int ctf_hx = ctf_size / 2 + 1;
			const int ctf_pix = ctf_size * ctf_size;
			const int ctf_fft = ctf_size * ctf_hx;
			const double inv_ctf_n2 = 1.0 / static_cast<double>(ctf_pix);

			// Stage A1: crop ctf_extract_size^2 with mic_avg fill -> d_real_a
			{
				dim3 grid(static_cast<unsigned int>((ctf_pix + threads - 1) / threads), static_cast<unsigned int>(nb));
				k_cropMicWithFillFP64<<<grid, threads, 0, ctx->stream>>>(
					ctx->d_mic, ctx->cur_nx_mic, ctx->cur_ny_mic, mic_avg,
					ctx->d_parts, nb, ctf_size, ctx->d_real_a);
				if (cudaGetLastError() != cudaSuccess) return false;
			}
			// Stage A2: forward 2D FFT -> multiply CTF (with 1/ctf_size^2) -> inverse 2D FFT
			if (cufftExecD2Z(ctx->plan_ctf_d2z, ctx->d_real_a, ctx->d_fft_a) != CUFFT_SUCCESS)
			{
				cudaGetLastError();
				return false;
			}
			{
				dim3 grid(static_cast<unsigned int>((ctf_fft + threads - 1) / threads), static_cast<unsigned int>(nb));
				if (use_shared_ctf)
				{
					k_multiplySharedCtfFP64<<<grid, threads, 0, ctx->stream>>>(
						ctx->d_fft_a, ctx->d_Fctf_shared, nb, ctf_fft);
				}
				else
				{
					k_multiplyPerParticleCtfFP64<<<grid, threads, 0, ctx->stream>>>(
						ctx->d_fft_a, ctx->d_parts, ctx->d_gamma_ptrs, ctx->d_og_has_mag, ctx->d_og_mag,
						ctx->num_optics, nb, ctf_size, ctf_hx,
						ctx->cfg.do_phase_flip, ctx->cfg.do_ctf_intact_first_peak, inv_ctf_n2);
				}
				if (cudaGetLastError() != cudaSuccess) return false;
			}
			if (cufftExecZ2D(ctx->plan_ctf_z2d, ctx->d_fft_a, ctx->d_real_a) != CUFFT_SUCCESS)
			{
				cudaGetLastError();
				return false;
			}
			// Stage A3: crop ctf_extract_size -> extract_size + exact X-then-Y edge-clamp into d_real_b
			{
				const int ext_pix = ctx->cfg.extract_size * ctx->cfg.extract_size;
				dim3 grid(static_cast<unsigned int>((ext_pix + threads - 1) / threads), static_cast<unsigned int>(nb));
				k_cropAfterCtfAndEdgeClampFP64<<<grid, threads, 0, ctx->stream>>>(
					ctx->d_real_a, ctx->d_real_b, ctx->d_parts, nb,
					ctf_size, ctx->cfg.extract_size, ctx->cur_nx_mic, ctx->cur_ny_mic);
				if (cudaGetLastError() != cudaSuccess) return false;
			}
			d_ext = ctx->d_real_b;
			d_other = ctx->d_real_a;
		}
		else
		{
			// Non-CTF: direct crop extract_size^2 + exact X-then-Y edge-clamp into d_real_a
			const int ext_pix = ctx->cfg.extract_size * ctx->cfg.extract_size;
			dim3 grid(static_cast<unsigned int>((ext_pix + threads - 1) / threads), static_cast<unsigned int>(nb));
			k_cropMicEdgeClampFP64<<<grid, threads, 0, ctx->stream>>>(
				ctx->d_mic, ctx->cur_nx_mic, ctx->cur_ny_mic, mic_avg,
				ctx->d_parts, nb, ctx->cfg.extract_size, ctx->d_real_a);
			if (cudaGetLastError() != cudaSuccess) return false;
			d_ext = ctx->d_real_a;
			d_other = ctx->d_real_b;
		}

		// Stage B (rescale) + optional rewindow
		double *d_final = NULL;
		if (!runStageBAndRewindow(ctx, d_ext, d_other, nb, d_final))
			return false;

		// Optional dust + fused ramp/norm/invert/stats/cast + compact D2H
		if (!runPostPipelineBatch(
				ctx, d_final, nb, rnd_gaus_fn,
				h_out_payload + static_cast<size_t>(p0) * slice_bytes,
				h_out_stats + p0,
				h_out_skip_norm + p0))
			return false;
	}

	return true;
}

bool cudaPreprocess2DProcessOperateChunk(
	CudaPreprocess2DContext *ctx,
	const float *h_in_slices_f32,
	int n_slices,
	CudaPreprocessRndGausFn rnd_gaus_fn,
	unsigned char *h_out_payload,
	CudaPreprocess2DSliceStats *h_out_stats,
	int *h_out_skip_norm)
{
	if (!ctx || !h_in_slices_f32 || n_slices <= 0 || !h_out_payload || !h_out_stats || !h_out_skip_norm)
		return false;
	if (!ctx->cfg.is_operate_mode || !ctx->d_in_f32 || !ctx->h_in_pinned)
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok())
		return false;

	const size_t in_pix = static_cast<size_t>(ctx->cfg.extract_size) * static_cast<size_t>(ctx->cfg.extract_size);
	const int out_size = ctx->cfg.out_size;
	const size_t out_slice_bytes = static_cast<size_t>(out_size) * static_cast<size_t>(out_size) * (ctx->cfg.write_float16 ? 2ULL : 4ULL);

	for (int p0 = 0; p0 < n_slices; p0 += ctx->batch_cap)
	{
		const int nb = std::min(ctx->batch_cap, n_slices - p0);
		const size_t elems = static_cast<size_t>(nb) * in_pix;
		std::memcpy(ctx->h_in_pinned, h_in_slices_f32 + static_cast<size_t>(p0) * in_pix, elems * sizeof(float));
		if (cudaMemcpyAsync(ctx->d_in_f32, ctx->h_in_pinned, elems * sizeof(float), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
		const int threads = 256;
		const unsigned int blocks = static_cast<unsigned int>(std::min<size_t>((elems + threads - 1) / threads, 65535ULL));
		k_widenFloatToDouble<<<blocks, threads, 0, ctx->stream>>>(ctx->d_in_f32, ctx->d_real_a, elems);
		if (cudaGetLastError() != cudaSuccess)
			return false;

		double *d_final = NULL;
		if (!runStageBAndRewindow(ctx, ctx->d_real_a, ctx->d_real_b, nb, d_final))
			return false;

		if (!runPostPipelineBatch(
				ctx, d_final, nb, rnd_gaus_fn,
				h_out_payload + static_cast<size_t>(p0) * out_slice_bytes,
				h_out_stats + p0,
				h_out_skip_norm + p0))
			return false;
	}

	return true;
}

void cudaPreprocess2DDestroy(CudaPreprocess2DContext *ctx)
{
	if (!ctx) return;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (ctx->has_stream)
		cudaStreamSynchronize(ctx->stream);

	if (ctx->has_res_z2d) { cufftDestroy(ctx->plan_res_z2d); ctx->has_res_z2d = false; }
	if (ctx->has_res_d2z && !ctx->res_d2z_reuses_ctf) { cufftDestroy(ctx->plan_res_d2z); ctx->has_res_d2z = false; }
	if (ctx->has_ctf_z2d) { cufftDestroy(ctx->plan_ctf_z2d); ctx->has_ctf_z2d = false; }
	if (ctx->has_ctf_d2z) { cufftDestroy(ctx->plan_ctf_d2z); ctx->has_ctf_d2z = false; }

	if (ctx->d_work) { cudaFree(ctx->d_work); ctx->d_work = NULL; }
	if (ctx->d_mic) { cudaFree(ctx->d_mic); ctx->d_mic = NULL; }
	if (ctx->d_in_f32) { cudaFree(ctx->d_in_f32); ctx->d_in_f32 = NULL; }
	if (ctx->d_real_a) { cudaFree(ctx->d_real_a); ctx->d_real_a = NULL; }
	if (ctx->d_real_b) { cudaFree(ctx->d_real_b); ctx->d_real_b = NULL; }
	if (ctx->d_fft_a) { cudaFree(ctx->d_fft_a); ctx->d_fft_a = NULL; }
	if (ctx->d_fft_b) { cudaFree(ctx->d_fft_b); ctx->d_fft_b = NULL; }
	if (ctx->d_Fctf_shared) { cudaFree(ctx->d_Fctf_shared); ctx->d_Fctf_shared = NULL; }
	if (ctx->d_parts) { cudaFree(ctx->d_parts); ctx->d_parts = NULL; }
	if (ctx->d_out_packed) { cudaFree(ctx->d_out_packed); ctx->d_out_packed = NULL; }
	if (ctx->d_stats) { cudaFree(ctx->d_stats); ctx->d_stats = NULL; }
	if (ctx->d_skip_norm) { cudaFree(ctx->d_skip_norm); ctx->d_skip_norm = NULL; }

	if (ctx->d_og_has_mag) { cudaFree(ctx->d_og_has_mag); ctx->d_og_has_mag = NULL; }
	if (ctx->d_og_mag) { cudaFree(ctx->d_og_mag); ctx->d_og_mag = NULL; }
	if (ctx->d_gamma_ptrs) { cudaFree(ctx->d_gamma_ptrs); ctx->d_gamma_ptrs = NULL; }
	for (size_t i = 0; i < ctx->d_gamma_vec.size(); i++)
		if (ctx->d_gamma_vec[i]) cudaFree(ctx->d_gamma_vec[i]);
	ctx->d_gamma_vec.clear();

	if (ctx->d_dust_avg) { cudaFree(ctx->d_dust_avg); ctx->d_dust_avg = NULL; }
	if (ctx->d_dust_std) { cudaFree(ctx->d_dust_std); ctx->d_dust_std = NULL; }
	if (ctx->d_dust_widx) { cudaFree(ctx->d_dust_widx); ctx->d_dust_widx = NULL; }
	if (ctx->d_dust_bidx) { cudaFree(ctx->d_dust_bidx); ctx->d_dust_bidx = NULL; }
	if (ctx->d_dust_wcnt) { cudaFree(ctx->d_dust_wcnt); ctx->d_dust_wcnt = NULL; }
	if (ctx->d_dust_bcnt) { cudaFree(ctx->d_dust_bcnt); ctx->d_dust_bcnt = NULL; }
	if (ctx->d_dust_overflow) { cudaFree(ctx->d_dust_overflow); ctx->d_dust_overflow = NULL; }
	if (ctx->d_dust_patches) { cudaFree(ctx->d_dust_patches); ctx->d_dust_patches = NULL; }

	if (ctx->h_out_pinned) { cudaFreeHost(ctx->h_out_pinned); ctx->h_out_pinned = NULL; }
	if (ctx->h_stats_pinned) { cudaFreeHost(ctx->h_stats_pinned); ctx->h_stats_pinned = NULL; }
	if (ctx->h_skip_norm_pinned) { cudaFreeHost(ctx->h_skip_norm_pinned); ctx->h_skip_norm_pinned = NULL; }
	if (ctx->h_in_pinned) { cudaFreeHost(ctx->h_in_pinned); ctx->h_in_pinned = NULL; }

	if (ctx->has_stream) { cudaStreamDestroy(ctx->stream); ctx->has_stream = false; }

	cudaGetLastError();
	delete ctx;
}

#endif // _CUDA_ENABLED
