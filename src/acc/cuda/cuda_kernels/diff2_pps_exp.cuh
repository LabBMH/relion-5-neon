// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef CUDA_DIFF2_PPS_EXP_CUH_
#define CUDA_DIFF2_PPS_EXP_CUH_

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#include "src/acc/acc_projector.h"
#include "src/acc/acc_projectorkernel_impl.h"
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"

// Host launchers (defined in src/acc/cuda/cuda_helper_functions.cu when RELION_PPS_EXP is set)
void runDiff2KernelCoarsePpsExp(
		AccProjectorKernel &projector,
		const XFLOAT *trans_x,
		const XFLOAT *trans_y,
		const XFLOAT *ctf2_invs2,
		const XFLOAT *wimg_real,
		const XFLOAT *wimg_imag,
		const XFLOAT *d_eulers,
		XFLOAT *diff2s,
		unsigned long orientation_num,
		unsigned long translation_num,
		unsigned long image_size,
		double smin,
		double smax,
		double tau,
		bool do_laplace,
		cudaStream_t stream);

void runDiff2KernelFinePpsExp(
		AccProjectorKernel &projector,
		const XFLOAT *ctf2_invs2,
		const XFLOAT *wimg_real,
		const XFLOAT *wimg_imag,
		const XFLOAT *trans_x,
		const XFLOAT *trans_y,
		const XFLOAT *eulers,
		const unsigned long *rot_idx,
		const unsigned long *trans_idx,
		const unsigned long *job_idx,
		const unsigned long *job_num,
		XFLOAT *diff2s,
		XFLOAT *pps_xa,
		XFLOAT *pps_aa,
		unsigned long image_size,
		unsigned long job_num_count,
		double smin,
		double smax,
		double tau,
		bool do_laplace,
		cudaStream_t stream);

void runReducePpsScaleKernel(
		const XFLOAT *d_weights,
		const XFLOAT *d_xa,
		const XFLOAT *d_aa,
		size_t n,
		XFLOAT sig_weight,
		double *d_out,
		cudaStream_t stream);

#ifdef RELION_PPS_EXP_DEFINE_KERNELS

__device__ __forceinline__ XFLOAT pps_exp_eval_profiled_energy(
		double xa,
		double aa,
		double smin,
		double smax,
		double tau,
		bool do_laplace)
{
	double alpha = 1.0;
	const double denom = aa + tau;
	if (denom > 1e-12)
		alpha = (xa + tau) / denom;
	if (!isfinite(alpha))
		alpha = 1.0;
	if (alpha < smin) alpha = smin;
	if (alpha > smax) alpha = smax;

	double delta_E = 0.5 * alpha * alpha * aa
	               - alpha * xa
	               + 0.5 * tau * (alpha - 1.0) * (alpha - 1.0);
	if (do_laplace && tau > 0.0)
		delta_E += 0.5 * log((aa + tau) / tau);
	return (XFLOAT)delta_E;
}

/*
 * Deep joint pose+scale coarse squared-difference kernel (2D SPA data, 2D or 3D ref).
 * Algebraic 3-buffer pre-multiplication:
 *   g_wimg_r[k]     = Fimg_r[k] * C_0[k] * local_Minvsigma2[k]
 *   g_wimg_i[k]     = Fimg_i[k] * C_0[k] * local_Minvsigma2[k]
 *   g_ctf2_invs2[k] = C_0[k]^2  * local_Minvsigma2[k]
 * Uses the exact same 3 shared arrays as stock diff2_coarse + only s_aa[eulers_per_block] (64 B),
 * staying strictly <= 48 KiB on sm_75 even at block_sz = 1024.
 * Supports chunked translation tiling via (tile_trans_num, trans_offset, total_trans_num).
 */
template<bool REF3D, int block_sz, int eulers_per_block, int prefetch_fraction>
__global__ void __launch_bounds__(block_sz) cuda_kernel_diff2_coarse_pps_exp(
		const XFLOAT * __restrict__ g_eulers,
		const XFLOAT * __restrict__ trans_x,
		const XFLOAT * __restrict__ trans_y,
		const XFLOAT * __restrict__ g_wimg_r,
		const XFLOAT * __restrict__ g_wimg_i,
		AccProjectorKernel projector,
		const XFLOAT * __restrict__ g_ctf2_invs2,
		XFLOAT * __restrict__ g_diff2s,
		int tile_trans_num,
		int trans_offset,
		int total_trans_num,
		int image_size,
		double smin,
		double smax,
		double tau,
		bool do_laplace)
{
	const int tid = threadIdx.x;
	constexpr int PREFETCH_PIXELS = block_sz / prefetch_fraction;
	constexpr int REF_STRIDE =
		(eulers_per_block > 1 && (eulers_per_block % 2 == 0) && (sizeof(XFLOAT) == 4 || block_sz <= 256))
		? (eulers_per_block + 1) : eulers_per_block;
	constexpr int AA_PER_THREAD = (eulers_per_block + prefetch_fraction - 1) / prefetch_fraction;

	// Prefetch euler matrices premultiplied by padding_factor
	__shared__ XFLOAT s_eulers[eulers_per_block * 9];
	const XFLOAT pad = projector.padding_factor;
	for (int i = tid; i < eulers_per_block * 9; i += block_sz)
		s_eulers[i] = g_eulers[((size_t)blockIdx.x * (size_t)eulers_per_block) * 9 + (size_t)i] * pad;

	// Exact same shared footprint as stock diff2_coarse minus s_corr (reads g_ctf2_invs2 via __ldg) + tiny s_aa
	__shared__ XFLOAT s_ref_real[PREFETCH_PIXELS * REF_STRIDE];
	__shared__ XFLOAT s_ref_imag[PREFETCH_PIXELS * REF_STRIDE];
	__shared__ XFLOAT s_wimg_r[block_sz];
	__shared__ XFLOAT s_wimg_i[block_sz];
	__shared__ int16_t s_x[PREFETCH_PIXELS];
	__shared__ int16_t s_y[PREFETCH_PIXELS];
	__shared__ XFLOAT s_aa[eulers_per_block];

	XFLOAT xa_acc[eulers_per_block];
	#pragma unroll
	for (int e = 0; e < eulers_per_block; e++)
		xa_acc[e] = (XFLOAT)0.0;

	XFLOAT aa_local[AA_PER_THREAD];
	#pragma unroll
	for (int a = 0; a < AA_PER_THREAD; a++)
		aa_local[a] = (XFLOAT)0.0;

	const int t_idx = tid % tile_trans_num;
	const int group_id = tid / tile_trans_num;
	const int num_groups = block_sz / tile_trans_num;

	const XFLOAT tx = trans_x[trans_offset + t_idx];
	const XFLOAT ty = trans_y[trans_offset + t_idx];

	const int imgX = projector.imgX;
	const int imgY = projector.imgY;
	const int maxR = projector.maxR;

	const int p_local = tid / prefetch_fraction;
	const int p_lane  = tid % prefetch_fraction;

	for (int init_pixel = 0; init_pixel < image_size; init_pixel += PREFETCH_PIXELS)
	{
		__syncthreads();

		// Prefetch reference projections and accumulate AA outside translation loop
		const int pix = init_pixel + p_local;
		if (pix < image_size)
		{
			int y = pix / imgX;
			int x = pix - y * imgX;
			if (y > maxR)
				y -= imgY;

			if (p_lane == 0)
			{
				s_x[p_local] = (int16_t)x;
				s_y[p_local] = (int16_t)y;
			}

			const XFLOAT c2i = __ldg(&g_ctf2_invs2[pix]);
			int a_idx = 0;
			for (int i = p_lane; i < eulers_per_block; i += prefetch_fraction, a_idx++)
			{
				XFLOAT rr, ri;
				if (REF3D)
					projector.project3Dmodel_premul(
						x, y,
						s_eulers[i*9  ],
						s_eulers[i*9+1],
						s_eulers[i*9+3],
						s_eulers[i*9+4],
						s_eulers[i*9+6],
						s_eulers[i*9+7],
						rr, ri);
				else
					projector.project2Dmodel_premul(
						x, y,
						s_eulers[i*9  ],
						s_eulers[i*9+1],
						s_eulers[i*9+3],
						s_eulers[i*9+4],
						rr, ri);
				s_ref_real[REF_STRIDE * p_local + i] = rr;
				s_ref_imag[REF_STRIDE * p_local + i] = ri;
				aa_local[a_idx] += (rr * rr + ri * ri) * c2i;
			}
		}

		// Prefetch block-wise weighted image data
		const int block_offset = init_pixel % block_sz;
		if (block_offset == 0 && init_pixel + tid < image_size)
		{
			s_wimg_r[tid] = g_wimg_r[init_pixel + tid];
			s_wimg_i[tid] = g_wimg_i[init_pixel + tid];
		}

		__syncthreads();

		if (group_id < num_groups)
		{
			for (int i = group_id; i < PREFETCH_PIXELS; i += num_groups)
			{
				if ((init_pixel + i) >= image_size) break;

				const int x = (int)s_x[i];
				const int y = (int)s_y[i];
				const int s_idx = i + block_offset;
				const XFLOAT in_r = s_wimg_r[s_idx];
				const XFLOAT in_i = s_wimg_i[s_idx];

				XFLOAT sh_r, sh_i;
				translatePixel(x, y, tx, ty, in_r, in_i, sh_r, sh_i);

				#pragma unroll
				for (int j = 0; j < eulers_per_block; j++)
				{
					xa_acc[j] += s_ref_real[REF_STRIDE * i + j] * sh_r
					           + s_ref_imag[REF_STRIDE * i + j] * sh_i;
				}
			}
		}
	}

	// Deterministic zero-atomic reduction of aa_local into s_aa[0..eulers_per_block-1]
	// Reuses dead s_wimg_r; preserves p_lane = tid % prefetch_fraction stride at every step.
	for (int a_idx = 0; a_idx < AA_PER_THREAD; a_idx++)
	{
		__syncthreads();
		const int e = p_lane + a_idx * prefetch_fraction;
		s_wimg_r[tid] = (e < eulers_per_block) ? aa_local[a_idx] : (XFLOAT)0.0;
		__syncthreads();

		for (int s = block_sz >> 1; s >= prefetch_fraction; s >>= 1)
		{
			if (tid < s)
				s_wimg_r[tid] += s_wimg_r[tid + s];
			__syncthreads();
		}

		if (tid < prefetch_fraction)
		{
			const int e_out = tid + a_idx * prefetch_fraction;
			if (e_out < eulers_per_block)
				s_aa[e_out] = s_wimg_r[tid];
		}
	}
	__syncthreads();

	// Intra-block reduction of xa_acc reusing s_wimg_r/s_wimg_i, then write Delta E^prof
	if (num_groups == 1)
	{
		if (tid < tile_trans_num)
		{
			#pragma unroll
			for (int e = 0; e < eulers_per_block; e++)
			{
				const size_t out_idx = ((size_t)blockIdx.x * (size_t)eulers_per_block + (size_t)e) * (size_t)total_trans_num + (size_t)(trans_offset + tid);
				g_diff2s[out_idx] =
					pps_exp_eval_profiled_energy((double)xa_acc[e], (double)s_aa[e], smin, smax, tau, do_laplace);
			}
		}
	}
	else
	{
		for (int e0 = 0; e0 < eulers_per_block; e0 += 2)
		{
			__syncthreads();
			s_wimg_r[tid] = xa_acc[e0];
			if (e0 + 1 < eulers_per_block)
				s_wimg_i[tid] = xa_acc[e0 + 1];
			__syncthreads();

			for (int rem = num_groups; rem > 1; )
			{
				const int half = (rem + 1) >> 1;
				const int stride = half * tile_trans_num;
				if (tid + stride < rem * tile_trans_num)
				{
					s_wimg_r[tid] += s_wimg_r[tid + stride];
					if (e0 + 1 < eulers_per_block)
						s_wimg_i[tid] += s_wimg_i[tid + stride];
				}
				rem = half;
				__syncthreads();
			}

			if (tid < tile_trans_num)
			{
				const size_t out0 = ((size_t)blockIdx.x * (size_t)eulers_per_block + (size_t)e0) * (size_t)total_trans_num + (size_t)(trans_offset + tid);
				g_diff2s[out0] =
					pps_exp_eval_profiled_energy((double)s_wimg_r[tid], (double)s_aa[e0], smin, smax, tau, do_laplace);
				if (e0 + 1 < eulers_per_block)
				{
					const size_t out1 = ((size_t)blockIdx.x * (size_t)eulers_per_block + (size_t)(e0 + 1)) * (size_t)total_trans_num + (size_t)(trans_offset + tid);
					g_diff2s[out1] =
						pps_exp_eval_profiled_energy((double)s_wimg_i[tid], (double)s_aa[e0 + 1], smin, smax, tau, do_laplace);
				}
			}
		}
	}
}

/*
 * Deep joint pose+scale fine squared-difference kernel (2D SPA data, 2D or 3D ref).
 * Writes Delta E^prof to g_diff2s (with sum_init = 0.0) and emits (XA, AA) to
 * g_pps_xa / g_pps_aa for the subsequent 1-block posterior scale reduction.
 */
template<bool REF3D, int block_sz, int chunk_sz>
__global__ void __launch_bounds__(block_sz) cuda_kernel_diff2_fine_pps_exp(
		const XFLOAT * __restrict__ g_eulers,
		const XFLOAT * __restrict__ g_wimg_r,
		const XFLOAT * __restrict__ g_wimg_i,
		const XFLOAT * __restrict__ trans_x,
		const XFLOAT * __restrict__ trans_y,
		AccProjectorKernel projector,
		const XFLOAT * __restrict__ g_ctf2_invs2,
		XFLOAT * __restrict__ g_diff2s,
		XFLOAT * __restrict__ g_pps_xa,
		XFLOAT * __restrict__ g_pps_aa,
		unsigned image_size,
		const unsigned long * __restrict__ d_rot_idx,
		const unsigned long * __restrict__ d_trans_idx,
		const unsigned long * __restrict__ d_job_idx,
		const unsigned long * __restrict__ d_job_num,
		double smin,
		double smax,
		double tau,
		bool do_laplace)
{
	const int bid = blockIdx.x;
	const int tid = threadIdx.x;
	constexpr int NUM_WARPS = block_sz / 32;

	__shared__ XFLOAT s_eulers[9];
	__shared__ XFLOAT s_tx[chunk_sz];
	__shared__ XFLOAT s_ty[chunk_sz];
	__shared__ XFLOAT s_warp_xa[chunk_sz * NUM_WARPS];
	__shared__ XFLOAT s_warp_aa[NUM_WARPS];

	const unsigned trans_num = (unsigned)d_job_num[bid];
	const unsigned long job_idx = d_job_idx[bid];
	const unsigned long ix = d_rot_idx[job_idx];
	const unsigned long trans_base = d_trans_idx[job_idx];

	if (tid < 9)
		s_eulers[tid] = __ldg(&g_eulers[ix * 9 + tid]) * projector.padding_factor;
	if (tid < (int)trans_num)
	{
		s_tx[tid] = __ldg(&trans_x[trans_base + tid]);
		s_ty[tid] = __ldg(&trans_y[trans_base + tid]);
	}
	__syncthreads();

	XFLOAT acc_xa[chunk_sz];
	#pragma unroll
	for (int c = 0; c < chunk_sz; c++)
		acc_xa[c] = (XFLOAT)0.0;
	XFLOAT acc_aa = (XFLOAT)0.0;

	const int imgX = projector.imgX;
	const int imgY = projector.imgY;
	const int maxR = projector.maxR;

	int px = tid % imgX;
	int py = tid / imgX;
	const int step_x = block_sz % imgX;
	const int step_y = block_sz / imgX;

	const unsigned pass_num = (unsigned)ceilfracf(image_size, block_sz);
	for (unsigned pass = 0; pass < pass_num; pass++)
	{
		const unsigned pixel = (pass * block_sz) + tid;

		if (pixel < image_size)
		{
			int x = px;
			int y = py;
			if (y > maxR)
			{
				if (y >= imgY - maxR)
					y = y - imgY;
				else
					x = maxR;
			}

			XFLOAT ref_real, ref_imag;
			if (REF3D)
				projector.project3Dmodel_premul(
					x, y,
					s_eulers[0], s_eulers[1],
					s_eulers[3], s_eulers[4],
					s_eulers[6], s_eulers[7],
					ref_real, ref_imag);
			else
				projector.project2Dmodel_premul(
					x, y,
					s_eulers[0], s_eulers[1],
					s_eulers[3], s_eulers[4],
					ref_real, ref_imag);

			const XFLOAT in_r = __ldg(&g_wimg_r[pixel]);
			const XFLOAT in_i = __ldg(&g_wimg_i[pixel]);
			const XFLOAT c2i  = __ldg(&g_ctf2_invs2[pixel]);

			acc_aa += (ref_real * ref_real + ref_imag * ref_imag) * c2i;

			for (unsigned itrans = 0; itrans < trans_num; itrans++)
			{
				XFLOAT sh_r, sh_i;
				translatePixel(x, y, s_tx[itrans], s_ty[itrans], in_r, in_i, sh_r, sh_i);
				acc_xa[itrans] += ref_real * sh_r + ref_imag * sh_i;
			}
		}

		px += step_x;
		py += step_y;
		if (px >= imgX)
		{
			px -= imgX;
			py += 1;
		}
	}

	const int lane = tid & 31;
	const int warp_id = tid >> 5;

	XFLOAT vaa = acc_aa;
	#pragma unroll
	for (int offset = 16; offset > 0; offset >>= 1)
		vaa += __shfl_down_sync(0xffffffff, vaa, offset);
	if (lane == 0)
		s_warp_aa[warp_id] = vaa;

	for (unsigned itrans = 0; itrans < trans_num; itrans++)
	{
		XFLOAT vxa = acc_xa[itrans];
		#pragma unroll
		for (int offset = 16; offset > 0; offset >>= 1)
			vxa += __shfl_down_sync(0xffffffff, vxa, offset);
		if (lane == 0)
			s_warp_xa[itrans * NUM_WARPS + warp_id] = vxa;
	}
	__syncthreads();

	if (tid < (int)trans_num)
	{
		double aa_d = 0.0;
		double xa_d = 0.0;
		#pragma unroll
		for (int w = 0; w < NUM_WARPS; w++)
		{
			aa_d += (double)s_warp_aa[w];
			xa_d += (double)s_warp_xa[tid * NUM_WARPS + w];
		}
		g_diff2s[job_idx + tid] = pps_exp_eval_profiled_energy(xa_d, aa_d, smin, smax, tau, do_laplace);
		g_pps_xa[job_idx + tid] = (XFLOAT)xa_d;
		g_pps_aa[job_idx + tid] = (XFLOAT)aa_d;
	}
}

/*
 * Lightweight 1-block FP64 posterior scale reduction over FinePassWeights.
 * Applies exact w >= sig_weight && w > 0 filter and tracks (xa_at_pmax, aa_at_pmax) fallback.
 * Outputs 5 doubles: [sum_w, sum_w_xa, sum_w_aa, xa_at_pmax, aa_at_pmax].
 */
template<int BLOCK_SZ>
__global__ void __launch_bounds__(BLOCK_SZ) cuda_kernel_reduce_pps_scale(
		const XFLOAT * __restrict__ d_weights,
		const XFLOAT * __restrict__ d_xa,
		const XFLOAT * __restrict__ d_aa,
		size_t n,
		XFLOAT sig_weight,
		double * __restrict__ d_out)
{
	__shared__ double s_w[BLOCK_SZ];
	__shared__ double s_wxa[BLOCK_SZ];
	__shared__ double s_waa[BLOCK_SZ];
	__shared__ double s_maxw[BLOCK_SZ];
	__shared__ double s_bxa[BLOCK_SZ];
	__shared__ double s_baa[BLOCK_SZ];

	const int tid = threadIdx.x;
	double lw = 0.0, lwxa = 0.0, lwaa = 0.0;
	double best_w = -1.0, best_xa = 0.0, best_aa = 0.0;

	for (size_t i = (size_t)tid; i < n; i += (size_t)BLOCK_SZ)
	{
		const XFLOAT w = d_weights[i];
		const double dw = (double)w;
		const double xa = (double)d_xa[i];
		const double aa = (double)d_aa[i];
		if (w >= sig_weight && w > (XFLOAT)0.0)
		{
			lw += dw;
			lwxa += dw * xa;
			lwaa += dw * aa;
		}
		if (dw > best_w)
		{
			best_w = dw;
			best_xa = xa;
			best_aa = aa;
		}
	}

	s_w[tid]    = lw;
	s_wxa[tid]  = lwxa;
	s_waa[tid]  = lwaa;
	s_maxw[tid] = best_w;
	s_bxa[tid]  = best_xa;
	s_baa[tid]  = best_aa;
	__syncthreads();

	for (int s = BLOCK_SZ >> 1; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			s_w[tid]   += s_w[tid + s];
			s_wxa[tid] += s_wxa[tid + s];
			s_waa[tid] += s_waa[tid + s];
			if (s_maxw[tid + s] > s_maxw[tid])
			{
				s_maxw[tid] = s_maxw[tid + s];
				s_bxa[tid]  = s_bxa[tid + s];
				s_baa[tid]  = s_baa[tid + s];
			}
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		d_out[0] = s_w[0];
		d_out[1] = s_wxa[0];
		d_out[2] = s_waa[0];
		d_out[3] = s_bxa[0];
		d_out[4] = s_baa[0];
	}
}

#endif // RELION_PPS_EXP_DEFINE_KERNELS
#endif // CUDA_DIFF2_PPS_EXP_CUH_
