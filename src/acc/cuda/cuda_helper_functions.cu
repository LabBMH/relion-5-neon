#undef ALTCPU
#include <cuda_runtime.h>
#include "src/ml_optimiser.h"
#include "src/acc/acc_ptr.h"
#include "src/acc/acc_projector.h"
#include "src/acc/acc_projector_plan.h"
#include "src/acc/acc_backprojector.h"
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/cuda/cuda_fft.h"
#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"

#ifdef CUDA_FORCESTL
#include "src/acc/cuda/cuda_utils_stl.cuh"
#else
#include "src/acc/cuda/cuda_utils_cub.cuh"
#endif

#include "src/acc/utilities.h"
#include "src/acc/acc_helper_functions.h"
#include "src/acc/cuda/cuda_kernels/BP.cuh"
#include "src/macros.h"
#include "src/error.h"

#include "src/acc/acc_ml_optimiser.h"
#include "src/acc/cuda/cuda_ml_optimiser.h"
#include "src/acc/acc_helper_functions.h"


#include "src/acc/acc_helper_functions_impl.h"

#ifdef RELION_PPS_EXP
#define RELION_PPS_EXP_DEFINE_KERNELS
#include "src/acc/cuda/cuda_kernels/diff2_pps_exp.cuh"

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
		cudaStream_t stream)
{
	if (orientation_num == 0 || translation_num == 0)
		return;

	if (projector.mdlZ != 0)
	{
		const unsigned long eulersPerBlock = (unsigned long)D2C_EULERS_PER_BLOCK_REF3D;
		const unsigned long rest = orientation_num % eulersPerBlock;
		const unsigned long even_orientation_num = orientation_num - rest;
#ifdef ACC_DOUBLE_PRECISION
		const unsigned long max_tile = (unsigned long)(D2C_BLOCK_SIZE_REF3D * 4);
#else
		const unsigned long max_tile = (unsigned long)(D2C_BLOCK_SIZE_REF3D * 8);
#endif
		for (unsigned long t_off = 0; t_off < translation_num; t_off += max_tile)
		{
			const unsigned long tile_t = (translation_num - t_off > max_tile) ? max_tile : (translation_num - t_off);
			if (tile_t <= (unsigned long)D2C_BLOCK_SIZE_REF3D)
			{
				if (even_orientation_num != 0)
				{
					cuda_kernel_diff2_coarse_pps_exp<true, D2C_BLOCK_SIZE_REF3D, D2C_EULERS_PER_BLOCK_REF3D, 4>
						<<<even_orientation_num / eulersPerBlock, D2C_BLOCK_SIZE_REF3D, 0, stream>>>(
							d_eulers, trans_x, trans_y, wimg_real, wimg_imag, projector, ctf2_invs2, diff2s,
							(int)tile_t, (int)t_off, (int)translation_num, (int)image_size,
							smin, smax, tau, do_laplace);
				}
				if (rest != 0)
				{
					cuda_kernel_diff2_coarse_pps_exp<true, D2C_BLOCK_SIZE_REF3D, 1, 4>
						<<<rest, D2C_BLOCK_SIZE_REF3D, 0, stream>>>(
							&d_eulers[9 * even_orientation_num], trans_x, trans_y, wimg_real, wimg_imag, projector, ctf2_invs2,
							&diff2s[translation_num * even_orientation_num],
							(int)tile_t, (int)t_off, (int)translation_num, (int)image_size,
							smin, smax, tau, do_laplace);
				}
			}
			else if (tile_t <= (unsigned long)(D2C_BLOCK_SIZE_REF3D * 2))
			{
				if (even_orientation_num != 0)
				{
					cuda_kernel_diff2_coarse_pps_exp<true, D2C_BLOCK_SIZE_REF3D * 2, D2C_EULERS_PER_BLOCK_REF3D, 4>
						<<<even_orientation_num / eulersPerBlock, D2C_BLOCK_SIZE_REF3D * 2, 0, stream>>>(
							d_eulers, trans_x, trans_y, wimg_real, wimg_imag, projector, ctf2_invs2, diff2s,
							(int)tile_t, (int)t_off, (int)translation_num, (int)image_size,
							smin, smax, tau, do_laplace);
				}
				if (rest != 0)
				{
					cuda_kernel_diff2_coarse_pps_exp<true, D2C_BLOCK_SIZE_REF3D * 2, 1, 4>
						<<<rest, D2C_BLOCK_SIZE_REF3D * 2, 0, stream>>>(
							&d_eulers[9 * even_orientation_num], trans_x, trans_y, wimg_real, wimg_imag, projector, ctf2_invs2,
							&diff2s[translation_num * even_orientation_num],
							(int)tile_t, (int)t_off, (int)translation_num, (int)image_size,
							smin, smax, tau, do_laplace);
				}
			}
			else if (tile_t <= (unsigned long)(D2C_BLOCK_SIZE_REF3D * 4))
			{
				if (even_orientation_num != 0)
				{
					cuda_kernel_diff2_coarse_pps_exp<true, D2C_BLOCK_SIZE_REF3D * 4, D2C_EULERS_PER_BLOCK_REF3D, 4>
						<<<even_orientation_num / eulersPerBlock, D2C_BLOCK_SIZE_REF3D * 4, 0, stream>>>(
							d_eulers, trans_x, trans_y, wimg_real, wimg_imag, projector, ctf2_invs2, diff2s,
							(int)tile_t, (int)t_off, (int)translation_num, (int)image_size,
							smin, smax, tau, do_laplace);
				}
				if (rest != 0)
				{
					cuda_kernel_diff2_coarse_pps_exp<true, D2C_BLOCK_SIZE_REF3D * 4, 1, 4>
						<<<rest, D2C_BLOCK_SIZE_REF3D * 4, 0, stream>>>(
							&d_eulers[9 * even_orientation_num], trans_x, trans_y, wimg_real, wimg_imag, projector, ctf2_invs2,
							&diff2s[translation_num * even_orientation_num],
							(int)tile_t, (int)t_off, (int)translation_num, (int)image_size,
							smin, smax, tau, do_laplace);
				}
			}
#ifndef ACC_DOUBLE_PRECISION
			else
			{
				if (even_orientation_num != 0)
				{
					cuda_kernel_diff2_coarse_pps_exp<true, D2C_BLOCK_SIZE_REF3D * 8, D2C_EULERS_PER_BLOCK_REF3D, 4>
						<<<even_orientation_num / eulersPerBlock, D2C_BLOCK_SIZE_REF3D * 8, 0, stream>>>(
							d_eulers, trans_x, trans_y, wimg_real, wimg_imag, projector, ctf2_invs2, diff2s,
							(int)tile_t, (int)t_off, (int)translation_num, (int)image_size,
							smin, smax, tau, do_laplace);
				}
				if (rest != 0)
				{
					cuda_kernel_diff2_coarse_pps_exp<true, D2C_BLOCK_SIZE_REF3D * 8, 1, 4>
						<<<rest, D2C_BLOCK_SIZE_REF3D * 8, 0, stream>>>(
							&d_eulers[9 * even_orientation_num], trans_x, trans_y, wimg_real, wimg_imag, projector, ctf2_invs2,
							&diff2s[translation_num * even_orientation_num],
							(int)tile_t, (int)t_off, (int)translation_num, (int)image_size,
							smin, smax, tau, do_laplace);
				}
			}
#endif
			LAUNCH_HANDLE_ERROR(cudaGetLastError());
		}
	}
	else
	{
		const unsigned long eulersPerBlock = (unsigned long)D2C_EULERS_PER_BLOCK_2D;
		const unsigned long rest = orientation_num % eulersPerBlock;
		const unsigned long even_orientation_num = orientation_num - rest;
		const unsigned long max_tile = (unsigned long)D2C_BLOCK_SIZE_2D;
		for (unsigned long t_off = 0; t_off < translation_num; t_off += max_tile)
		{
			const unsigned long tile_t = (translation_num - t_off > max_tile) ? max_tile : (translation_num - t_off);
			if (even_orientation_num != 0)
			{
				cuda_kernel_diff2_coarse_pps_exp<false, D2C_BLOCK_SIZE_2D, D2C_EULERS_PER_BLOCK_2D, 2>
					<<<even_orientation_num / eulersPerBlock, D2C_BLOCK_SIZE_2D, 0, stream>>>(
						d_eulers, trans_x, trans_y, wimg_real, wimg_imag, projector, ctf2_invs2, diff2s,
						(int)tile_t, (int)t_off, (int)translation_num, (int)image_size,
						smin, smax, tau, do_laplace);
			}
			if (rest != 0)
			{
				cuda_kernel_diff2_coarse_pps_exp<false, D2C_BLOCK_SIZE_2D, 1, 2>
					<<<rest, D2C_BLOCK_SIZE_2D, 0, stream>>>(
						&d_eulers[9 * even_orientation_num], trans_x, trans_y, wimg_real, wimg_imag, projector, ctf2_invs2,
						&diff2s[translation_num * even_orientation_num],
						(int)tile_t, (int)t_off, (int)translation_num, (int)image_size,
						smin, smax, tau, do_laplace);
			}
			LAUNCH_HANDLE_ERROR(cudaGetLastError());
		}
	}
}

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
		cudaStream_t stream)
{
	if (job_num_count == 0)
		return;

	if (projector.mdlZ != 0)
	{
		cuda_kernel_diff2_fine_pps_exp<true, D2F_BLOCK_SIZE_REF3D, D2F_CHUNK_REF3D>
			<<<job_num_count, D2F_BLOCK_SIZE_REF3D, 0, stream>>>(
				eulers, wimg_real, wimg_imag, trans_x, trans_y, projector, ctf2_invs2,
				diff2s, pps_xa, pps_aa, (unsigned)image_size,
				rot_idx, trans_idx, job_idx, job_num,
				smin, smax, tau, do_laplace);
	}
	else
	{
		cuda_kernel_diff2_fine_pps_exp<false, D2F_BLOCK_SIZE_2D, D2F_CHUNK_2D>
			<<<job_num_count, D2F_BLOCK_SIZE_2D, 0, stream>>>(
				eulers, wimg_real, wimg_imag, trans_x, trans_y, projector, ctf2_invs2,
				diff2s, pps_xa, pps_aa, (unsigned)image_size,
				rot_idx, trans_idx, job_idx, job_num,
				smin, smax, tau, do_laplace);
	}
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
}

void runReducePpsScaleKernel(
		const XFLOAT *d_weights,
		const XFLOAT *d_xa,
		const XFLOAT *d_aa,
		size_t n,
		XFLOAT sig_weight,
		double *d_out,
		cudaStream_t stream)
{
	cuda_kernel_reduce_pps_scale<256><<<1, 256, 0, stream>>>(
		d_weights, d_xa, d_aa, n, sig_weight, d_out);
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
}
#endif // RELION_PPS_EXP
