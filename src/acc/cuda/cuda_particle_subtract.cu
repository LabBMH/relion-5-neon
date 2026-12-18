// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Strictly opt-in (--gpu) exact IEEE-754 FP64 CUDA acceleration for
 * Particle Subtraction (relion_particle_subtract / relion_particle_subtract_mpi).
 *
 * Implements:
 *   1. Pre-FFT float32->FP64 widen + norm_scale + optional multi-body cyclic shift
 *   2. Batched 2D CUFFT_D2Z (cufftMakePlanMany64, cufftSetAutoAllocation(0))
 *   3. Fused FP64 3D trilinear / nearest-neighbour slicing (multi-body loop) +
 *      Fourier phase shift (+S/2 Nyquist) + exact analytic CTF (aniso mag, even
 *      Zernike gammaOffset, ctf_phase_flipped, intact_ctf_first_peak, B-factor /
 *      dose damping, 1e-8 clamp, ctf_premultiplied squaring after clamp) +
 *      UNCONJUGATED odd Zernike phase modulation + multi-MTF (mtf/avgmtf ONLY
 *      when hasMultipleMtfs) + scale_correction (even if !do_ctf) + sign-fused
 *      subtraction (or FP64 SSNR accumulation skipping iFFT)
 *   4. Batched 2D CUFFT_Z2D sharing single-stream d_work
 *   5. Fused post-iFFT bounds-first window crop/zero-pad + cyclic integer shift +
 *      bit-exact relion_float2half_dev / float32 + FP64 stats reduction
 *
 ***************************************************************************/
#include "src/acc/cuda/cuda_particle_subtract.h"

#ifdef _CUDA_ENABLED

#include "src/acc/cuda/cuda_float16.cuh"
#include "src/acc/cuda/cuda_reconstruct.h"
#include "src/mrcs_writer.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <cufft.h>
#include <vector>

namespace
{

constexpr double SUB_PI = 3.14159265358979323846;
constexpr int SUB_STATS_MAX_BLOCKS = 16;

inline bool isGpuSubtractDisabledEnv()
{
	const char *env = std::getenv("RELION_NO_GPU_SUBTRACT");
	if (env == NULL || env[0] == '\0')
		return false;
	return !(env[0] == '0' && env[1] == '\0');
}

inline int computeBatchCapForBox(
	int box_size, int out_box, bool do_ssnr, bool write_float16, uint64_t pin_cap)
{
	const size_t in_pix = static_cast<size_t>(box_size) * static_cast<size_t>(box_size);
	const size_t out_pix = static_cast<size_t>(out_box) * static_cast<size_t>(out_box);
	const size_t max_pix = do_ssnr ? in_pix : std::max<size_t>(in_pix, out_pix);
	int b = static_cast<int>(4194304ULL / std::max<size_t>(1ULL, max_pix));
	b = std::max(4, std::min(64, b));

	const size_t in_slice_bytes = in_pix * sizeof(float);
	const size_t out_slice_bytes = do_ssnr ? 0ULL : (out_pix * (write_float16 ? 2ULL : 4ULL));
	const size_t per_part_pin = in_slice_bytes + out_slice_bytes;
	if (per_part_pin > 0)
	{
		const uint64_t max_b_pin = pin_cap / (2ULL * static_cast<uint64_t>(per_part_pin));
		if (max_b_pin < static_cast<uint64_t>(b))
			b = std::max(4, static_cast<int>(max_b_pin));
	}
	return b;
}

__device__ __forceinline__ int sub_round_relion(double x)
{
	// Exact match to RELION ROUND(x) = (((x) > 0) ? (int)((x) + 0.5) : (int)((x) - 0.5))
	return (x > 0.0) ? static_cast<int>(x + 0.5) : static_cast<int>(x - 0.5);
}

__device__ __forceinline__ cufftDoubleComplex sub_ldg_cpx(const cufftDoubleComplex *ptr)
{
	cufftDoubleComplex v;
	v.x = __ldg(&ptr->x);
	v.y = __ldg(&ptr->y);
	return v;
}

__device__ __forceinline__ cufftDoubleComplex sub_lin_interp_cpx(
	double a, const cufftDoubleComplex &l, const cufftDoubleComplex &h)
{
	cufftDoubleComplex out;
	out.x = l.x + (h.x - l.x) * a;
	out.y = l.y + (h.y - l.y) * a;
	return out;
}

// Kernel 1: float32 -> FP64 widen + norm_scale + optional multi-body pre-FFT cyclic integer shift
__global__ void k_preFftPrepFP64(
	const float * __restrict__ d_in_f32,
	const CudaSubtractParticleParams * __restrict__ d_params,
	double * __restrict__ d_real,
	int n_particles,
	int box_size)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_particles) return;

	const int n_pix = box_size * box_size;
	const int pix = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	if (pix >= n_pix) return;

	const CudaSubtractParticleParams &p = d_params[b];
	const float *src_img = d_in_f32 + static_cast<size_t>(b) * static_cast<size_t>(n_pix);

	double val;
	if (p.has_pre_shift)
	{
		const int oy = pix / box_size;
		const int ox = pix - oy * box_size;
		const long long S = static_cast<long long>(box_size);
		const long long sy = ((static_cast<long long>(oy) - p.pre_dy) % S + S) % S;
		const long long sx = ((static_cast<long long>(ox) - p.pre_dx) % S + S) % S;
		val = static_cast<double>(src_img[static_cast<size_t>(sy) * static_cast<size_t>(box_size) + static_cast<size_t>(sx)]);
	}
	else
	{
		val = static_cast<double>(src_img[pix]);
	}

	d_real[static_cast<size_t>(b) * static_cast<size_t>(n_pix) + static_cast<size_t>(pix)] = val * p.norm_scale;
}

// Kernel 3: Fused FP64 3D projection (trilinear & NN, multi-body loop) + Fourier shift (+S/2 Nyquist) +
// exact analytic CTF + UNCONJUGATED odd Zernike + multi-MTF (hasMultipleMtfs only) + scale_correction +
// sign-fused subtraction (or SSNR accumulation skipping iFFT).
__global__ void k_fusedProjectAndSubtractFP64(
	const cufftDoubleComplex * const * __restrict__ d_proj_ptrs,
	cufftDoubleComplex * __restrict__ d_fft,
	const CudaSubtractParticleParams * __restrict__ d_params,
	const CudaSubtractBodyTransform * __restrict__ d_transforms,
	const double * const * __restrict__ d_gamma_ptrs,
	const cufftDoubleComplex * const * __restrict__ d_phase_ptrs,
	const double * const * __restrict__ d_mtf_ptrs,
	const double * __restrict__ d_avg_mtf,
	const int * __restrict__ d_og_has_mag,
	const double * __restrict__ d_og_mag,
	double * __restrict__ d_ssnr_S2,
	double * __restrict__ d_ssnr_N2,
	double * __restrict__ d_ssnr_cnt,
	int ssnr_len,
	int n_particles,
	int nr_bodies,
	int box_size,
	int sh,
	int vol_xdim,
	int vol_ydim,
	int vol_zdim,
	int vol_start_y,
	int vol_start_z,
	int r_max_ref_2,
	int r_min_nn_ref_2,
	int is_trilinear,
	int do_ctf,
	int ctf_phase_flipped,
	int intact_ctf_first_peak,
	int do_scale_correction,
	int do_ssnr)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_particles) return;

	const int n2d = box_size * sh;
	const int idx2d = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	if (idx2d >= n2d) return;

	const int yi = idx2d / sh;
	const int xi = idx2d - yi * sh;
	const int r_max_out = sh - 1; // == box_size / 2
	const int r_max_out_2 = r_max_out * r_max_out;
	// Positive Nyquist (+S/2) matching fftw.cpp:1282, projector.cpp:924, ctf.cpp:740
	const int y = (yi <= r_max_out) ? yi : (yi - box_size);

	cufftDoubleComplex fsub;
	fsub.x = 0.0;
	fsub.y = 0.0;

	if (xi * xi + y * y <= r_max_out_2)
	{
		const size_t xs = static_cast<size_t>(vol_xdim);
		const size_t ys = static_cast<size_t>(vol_ydim);
		const CudaSubtractBodyTransform *t_base =
			d_transforms + static_cast<size_t>(b) * static_cast<size_t>(nr_bodies);

		for (int ob = 0; ob < nr_bodies; ob++)
		{
			const CudaSubtractBodyTransform &tr = t_base[ob];
			double xp = tr.a00 * static_cast<double>(xi) + tr.a01 * static_cast<double>(y);
			double yp = tr.a10 * static_cast<double>(xi) + tr.a11 * static_cast<double>(y);
			double zp = tr.a20 * static_cast<double>(xi) + tr.a21 * static_cast<double>(y);

			const double r_ref_2 = xp * xp + yp * yp + zp * zp;
			if (r_ref_2 > static_cast<double>(r_max_ref_2))
				continue;

			cufftDoubleComplex val;
			bool valid = false;

			if (is_trilinear || r_ref_2 < static_cast<double>(r_min_nn_ref_2))
			{
				const bool is_neg_x = (xp < 0.0);
				if (is_neg_x)
				{
					xp = -xp;
					yp = -yp;
					zp = -zp;
				}

				const double x_fl = floor(xp);
				const int x0 = static_cast<int>(x_fl);
				const double fx = xp - x_fl;
				const int x1 = x0 + 1;

				const double y_fl = floor(yp);
				const double fy = yp - y_fl;
				const int y0 = static_cast<int>(y_fl) - vol_start_y;
				const int y1 = y0 + 1;

				const double z_fl = floor(zp);
				const double fz = zp - z_fl;
				const int z0 = static_cast<int>(z_fl) - vol_start_z;
				const int z1 = z0 + 1;

				if (x0 >= 0 && x1 < vol_xdim && y0 >= 0 && y1 < vol_ydim && z0 >= 0 && z1 < vol_zdim)
				{
					const cufftDoubleComplex *vol = d_proj_ptrs[tr.proj_slot];
					const size_t z0y0 = (static_cast<size_t>(z0) * ys + static_cast<size_t>(y0)) * xs;
					const size_t z0y1 = (static_cast<size_t>(z0) * ys + static_cast<size_t>(y1)) * xs;
					const size_t z1y0 = (static_cast<size_t>(z1) * ys + static_cast<size_t>(y0)) * xs;
					const size_t z1y1 = (static_cast<size_t>(z1) * ys + static_cast<size_t>(y1)) * xs;

					const cufftDoubleComplex d000 = sub_ldg_cpx(&vol[z0y0 + static_cast<size_t>(x0)]);
					const cufftDoubleComplex d001 = sub_ldg_cpx(&vol[z0y0 + static_cast<size_t>(x1)]);
					const cufftDoubleComplex d010 = sub_ldg_cpx(&vol[z0y1 + static_cast<size_t>(x0)]);
					const cufftDoubleComplex d011 = sub_ldg_cpx(&vol[z0y1 + static_cast<size_t>(x1)]);
					const cufftDoubleComplex d100 = sub_ldg_cpx(&vol[z1y0 + static_cast<size_t>(x0)]);
					const cufftDoubleComplex d101 = sub_ldg_cpx(&vol[z1y0 + static_cast<size_t>(x1)]);
					const cufftDoubleComplex d110 = sub_ldg_cpx(&vol[z1y1 + static_cast<size_t>(x0)]);
					const cufftDoubleComplex d111 = sub_ldg_cpx(&vol[z1y1 + static_cast<size_t>(x1)]);

					const cufftDoubleComplex dx00 = sub_lin_interp_cpx(fx, d000, d001);
					const cufftDoubleComplex dx01 = sub_lin_interp_cpx(fx, d100, d101);
					const cufftDoubleComplex dx10 = sub_lin_interp_cpx(fx, d010, d011);
					const cufftDoubleComplex dx11 = sub_lin_interp_cpx(fx, d110, d111);
					const cufftDoubleComplex dxy0 = sub_lin_interp_cpx(fy, dx00, dx10);
					const cufftDoubleComplex dxy1 = sub_lin_interp_cpx(fy, dx01, dx11);
					val = sub_lin_interp_cpx(fz, dxy0, dxy1);

					if (is_neg_x)
						val.y = -val.y;
					valid = true;
				}
			}
			else
			{
				// Exact NEAREST_NEIGHBOUR matching Projector::project (src/projector.cpp:1000-1030)
				int x0 = sub_round_relion(xp);
				int y0 = sub_round_relion(yp);
				int z0 = sub_round_relion(zp);
				const bool is_neg_x = (x0 < 0);
				if (is_neg_x)
				{
					x0 = -x0;
					y0 = -y0;
					z0 = -z0;
				}
				const int yr = y0 - vol_start_y;
				const int zr = z0 - vol_start_z;
				if (x0 >= 0 && x0 < vol_xdim && yr >= 0 && yr < vol_ydim && zr >= 0 && zr < vol_zdim)
				{
					const cufftDoubleComplex *vol = d_proj_ptrs[tr.proj_slot];
					val = sub_ldg_cpx(&vol[(static_cast<size_t>(zr) * ys + static_cast<size_t>(yr)) * xs + static_cast<size_t>(x0)]);
					if (is_neg_x)
						val.y = -val.y;
					valid = true;
				}
			}

			if (valid)
			{
				if (tr.has_shift)
				{
					const double dotp = tr.twopi_xshift * static_cast<double>(xi)
					                  + tr.twopi_yshift * static_cast<double>(y);
					double sb, ca;
					sincos(dotp, &sb, &ca);
					const double nr = ca * val.x - sb * val.y;
					const double ni = ca * val.y + sb * val.x;
					val.x = nr;
					val.y = ni;
				}
				fsub.x += val.x;
				fsub.y += val.y;
			}
		}
	}

	const CudaSubtractParticleParams &p = d_params[b];
	const int og = p.og_slot;

	if (do_ctf)
	{
		// Exact analytic CTF::getFftwImage(do_abs=ctf_phase_flipped, do_only_flip=false,
		// do_intact_until=intact_ctf_first_peak, do_damping=true, do_ctf_padding=false)
		double fx = static_cast<double>(xi) * p.inv_s_angpix;
		double fy = static_cast<double>(y) * p.inv_s_angpix;
		if (d_og_has_mag != NULL && d_og_has_mag[og])
		{
			const double *M = &d_og_mag[static_cast<size_t>(og) * 4];
			const double xd = M[0] * fx + M[1] * fy;
			const double yd = M[2] * fx + M[3] * fy;
			fx = xd;
			fy = yd;
		}

		const double u2 = fx * fx + fy * fy;
		double gamma = p.K1_Axx * fx * fx + p.K1_2Axy * fx * fy + p.K1_Ayy * fy * fy
		             + p.K2 * (u2 * u2) + p.gamma_const;
		if (d_gamma_ptrs != NULL)
		{
			const double *g_arr = d_gamma_ptrs[og];
			if (g_arr != NULL)
				gamma += __ldg(&g_arr[idx2d]);
		}

		double ctf_val;
		if (intact_ctf_first_peak && fabs(gamma) < (0.5 * SUB_PI))
			ctf_val = 1.0;
		else
			ctf_val = -sin(gamma);

		if (p.dose >= 0.0)
		{
			if (u2 > 0.0)
			{
				const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
				ctf_val *= exp(-0.5 * p.dose / d0);
			}
		}
		else if (p.K4 != 0.0)
		{
			ctf_val *= exp(p.K4 * u2);
		}

		if (ctf_phase_flipped)
			ctf_val = fabs(ctf_val);

		ctf_val *= p.ctf_scale;

		// Exact match to RELION SGN(x) = ((x >= 0) ? 1 : -1)
		if (fabs(ctf_val) < 1e-8)
			ctf_val = (ctf_val >= 0.0) ? 1e-8 : -1e-8;

		// ctf_premultiplied squares AFTER 1e-8 clamp (exact match to particle_subtractor.cpp:607-609)
		if (p.ctf_premultiplied)
			ctf_val *= ctf_val;

		fsub.x *= ctf_val;
		fsub.y *= ctf_val;

		// UNCONJUGATED odd Zernike modulation: obsModel.demodulatePhase(og, Fsub, do_modulate_instead=true)
		if (d_phase_ptrs != NULL)
		{
			const cufftDoubleComplex *corr_arr = d_phase_ptrs[og];
			if (corr_arr != NULL)
			{
				const cufftDoubleComplex c = sub_ldg_cpx(&corr_arr[idx2d]);
				const double nr = fsub.x * c.x - fsub.y * c.y;
				const double ni = fsub.x * c.y + fsub.y * c.x;
				fsub.x = nr;
				fsub.y = ni;
			}
		}

		// Multi-MTF modulation: obsModel.divideByMtf(og, Fsub, do_multiply_instead=true)
		// Only non-NULL when obsModel.hasMultipleMtfs is true!
		if (d_mtf_ptrs != NULL && d_avg_mtf != NULL)
		{
			const double *mtf_arr = d_mtf_ptrs[og];
			if (mtf_arr != NULL)
			{
				const double m = __ldg(&mtf_arr[idx2d]);
				const double am = __ldg(&d_avg_mtf[idx2d]);
				fsub.x = (fsub.x * m) / am;
				fsub.y = (fsub.y * m) / am;
			}
		}
	}

	// Scale correction (applied EVEN WHEN !do_ctf!)
	if (do_scale_correction)
	{
		fsub.x *= p.myscale;
		fsub.y *= p.myscale;
	}

	// Forward FFT normalization 1/(S*S) + sign-fused subtraction (fuses both CenterFFTbySign passes!)
	const size_t flat = static_cast<size_t>(b) * static_cast<size_t>(n2d) + static_cast<size_t>(idx2d);
	cufftDoubleComplex fimg = d_fft[flat];
	const double inv_s2 = 1.0 / (static_cast<double>(box_size) * static_cast<double>(box_size));
	fimg.x *= inv_s2;
	fimg.y *= inv_s2;

	const double sgn = ((yi ^ xi) & 1) ? -1.0 : 1.0;
	fimg.x -= sgn * fsub.x;
	fimg.y -= sgn * fsub.y;

	if (do_ssnr)
	{
		const int idx = sub_round_relion(sqrt(static_cast<double>(y * y + xi * xi)));
		const int idx_remapped = sub_round_relion(p.remap_image_sizes * static_cast<double>(idx));
		if (idx_remapped >= 0 && idx_remapped < ssnr_len)
		{
			const double s2 = (fsub.x * fsub.x + fsub.y * fsub.y) * 0.5;
			const double n2 = (fimg.x * fimg.x + fimg.y * fimg.y) * 0.5;
			relion_atomicAdd_double(&d_ssnr_S2[idx_remapped], s2);
			relion_atomicAdd_double(&d_ssnr_N2[idx_remapped], n2);
			relion_atomicAdd_double(&d_ssnr_cnt[idx_remapped], 1.0);
		}
	}
	else
	{
		d_fft[flat] = fimg;
	}
}

// Kernel 5a: Fused post-iFFT bounds-first window crop/zero-pad + cyclic integer shift +
// bit-exact relion_float2half_dev / float32 quantization + block-reduced FP64 stats.
// Static shared memory: 4 * 256 * 8 = 8 KiB (well under 48 KiB sm_75..sm_120 limit).
__global__ void k_postIfftWindowShiftQuantStatsFP64(
	const double * __restrict__ d_real,
	const CudaSubtractParticleParams * __restrict__ d_params,
	unsigned char * __restrict__ d_out_raw,
	CudaSubtractSliceStats * __restrict__ d_partial_stats,
	int n_particles,
	int box_size,
	int out_box,
	int write_float16,
	int blocks_per_part)
{
	const int b = static_cast<int>(blockIdx.y);
	if (b >= n_particles) return;

	const int bx = static_cast<int>(blockIdx.x);
	const int tid = static_cast<int>(threadIdx.x);
	const int stride = blocks_per_part * static_cast<int>(blockDim.x);

	const int out_pix = out_box * out_box;
	const int offset = box_size / 2 - out_box / 2;
	const long long S_ll = static_cast<long long>(box_size);

	const CudaSubtractParticleParams &p = d_params[b];
	const double *src_img = d_real + static_cast<size_t>(b) * static_cast<size_t>(box_size) * static_cast<size_t>(box_size);

	unsigned short *dst16 = write_float16
		? (reinterpret_cast<unsigned short *>(d_out_raw) + static_cast<size_t>(b) * static_cast<size_t>(out_pix))
		: NULL;
	float *dst32 = (!write_float16)
		? (reinterpret_cast<float *>(d_out_raw) + static_cast<size_t>(b) * static_cast<size_t>(out_pix))
		: NULL;

	double l_min = DBL_MAX;
	double l_max = -DBL_MAX;
	double l_sum = 0.0;
	double l_sum2 = 0.0;

	for (int pix = bx * static_cast<int>(blockDim.x) + tid; pix < out_pix; pix += stride)
	{
		const int oy = pix / out_box;
		const int ox = pix - oy * out_box;
		const int sy = oy + offset;
		const int sx = ox + offset;

		// Bounds check FIRST (writes 0.0 outside [0, S) when --new_box > orig_box),
		// wrap modulo S ONLY inside [0, S)!
		double val = 0.0;
		if (sy >= 0 && sy < box_size && sx >= 0 && sx < box_size)
		{
			if (p.has_post_shift)
			{
				const long long src_y = ((static_cast<long long>(sy) - p.post_dy) % S_ll + S_ll) % S_ll;
				const long long src_x = ((static_cast<long long>(sx) - p.post_dx) % S_ll + S_ll) % S_ll;
				val = src_img[static_cast<size_t>(src_y) * static_cast<size_t>(box_size) + static_cast<size_t>(src_x)];
			}
			else
			{
				val = src_img[static_cast<size_t>(sy) * static_cast<size_t>(box_size) + static_cast<size_t>(sx)];
			}
		}

		// Accumulate FP64 stats BEFORE quantization
		if (val < l_min) l_min = val;
		if (val > l_max) l_max = val;
		l_sum += val;
		l_sum2 += val * val;

		if (write_float16)
			dst16[pix] = relion_float2half_dev(static_cast<float>(val));
		else
			dst32[pix] = static_cast<float>(val);
	}

	__shared__ double s_min[256];
	__shared__ double s_max[256];
	__shared__ double s_sum[256];
	__shared__ double s_sum2[256];

	s_min[tid] = l_min;
	s_max[tid] = l_max;
	s_sum[tid] = l_sum;
	s_sum2[tid] = l_sum2;
	__syncthreads();

	for (int s = 128; s > 0; s >>= 1)
	{
		if (tid < s)
		{
			if (s_min[tid + s] < s_min[tid]) s_min[tid] = s_min[tid + s];
			if (s_max[tid + s] > s_max[tid]) s_max[tid] = s_max[tid + s];
			s_sum[tid] += s_sum[tid + s];
			s_sum2[tid] += s_sum2[tid + s];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		CudaSubtractSliceStats &out = d_partial_stats[b * blocks_per_part + bx];
		out.min_val = s_min[0];
		out.max_val = s_max[0];
		out.sum_val = s_sum[0];
		out.sum2_val = s_sum2[0];
	}
}

// Kernel 5b: Deterministic final reduction of <= 16 block-partial stats per particle
__global__ void k_reduceSliceStatsFP64(
	const CudaSubtractSliceStats * __restrict__ d_partial_stats,
	CudaSubtractSliceStats * __restrict__ d_stats,
	int n_particles,
	int blocks_per_part)
{
	const int b = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
	if (b >= n_particles) return;

	const CudaSubtractSliceStats *base = d_partial_stats + b * blocks_per_part;
	double mn = base[0].min_val;
	double mx = base[0].max_val;
	double s1 = base[0].sum_val;
	double s2 = base[0].sum2_val;
	for (int k = 1; k < blocks_per_part; k++)
	{
		if (base[k].min_val < mn) mn = base[k].min_val;
		if (base[k].max_val > mx) mx = base[k].max_val;
		s1 += base[k].sum_val;
		s2 += base[k].sum2_val;
	}
	d_stats[b].min_val = mn;
	d_stats[b].max_val = mx;
	d_stats[b].sum_val = s1;
	d_stats[b].sum2_val = s2;
}

bool uploadComplexHostToDevice(
	cufftDoubleComplex *d_dst, const Complex *h_src, size_t n, cudaStream_t stream)
{
	if constexpr (sizeof(RFLOAT) == sizeof(double))
	{
		return cudaMemcpyAsync(
			d_dst, h_src, n * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice, stream) == cudaSuccess;
	}
	else
	{
		std::vector<cufftDoubleComplex> tmp(n);
		for (size_t i = 0; i < n; i++)
		{
			tmp[i].x = static_cast<double>(h_src[i].real);
			tmp[i].y = static_cast<double>(h_src[i].imag);
		}
		return cudaMemcpy(
			d_dst, tmp.data(), n * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice) == cudaSuccess;
	}
}

bool uploadRealLutSync(const RFLOAT *h_src, size_t n, double **d_dst)
{
	if (cudaMalloc(d_dst, n * sizeof(double)) != cudaSuccess)
		return false;
	if constexpr (sizeof(RFLOAT) == sizeof(double))
	{
		return cudaMemcpy(*d_dst, h_src, n * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;
	}
	else
	{
		std::vector<double> tmp(n);
		for (size_t i = 0; i < n; i++)
			tmp[i] = static_cast<double>(h_src[i]);
		return cudaMemcpy(*d_dst, tmp.data(), n * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;
	}
}

bool uploadComplexLutUnconjSync(const Complex *h_src, size_t n, cufftDoubleComplex **d_dst)
{
	if (cudaMalloc(d_dst, n * sizeof(cufftDoubleComplex)) != cudaSuccess)
		return false;
	if constexpr (sizeof(RFLOAT) == sizeof(double))
	{
		return cudaMemcpy(*d_dst, h_src, n * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice) == cudaSuccess;
	}
	else
	{
		std::vector<cufftDoubleComplex> tmp(n);
		for (size_t i = 0; i < n; i++)
		{
			tmp[i].x = static_cast<double>(h_src[i].real);
			tmp[i].y = static_cast<double>(h_src[i].imag);
		}
		return cudaMemcpy(*d_dst, tmp.data(), n * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice) == cudaSuccess;
	}
}

} // anonymous namespace

struct CudaParticleSubtractContext
{
	CudaSubtractSessionConfig cfg;
	size_t vol_elems;
	uint64_t pin_cap;
	bool all_proj_resident;
	int num_proj_slots;

	// Current configured box-size state
	int cur_box_size;
	int cur_sh;
	int cur_out_box;
	int cur_batch_cap;
	int cur_num_optics;

	// Pre-allocated max capacities across all unique box sizes
	int max_batch_cap;
	size_t work_bytes;

	cudaStream_t stream;
	bool has_stream;
	cudaEvent_t h2d_done[2];
	cudaEvent_t d2h_done[2];
	bool has_h2d_event[2];
	bool has_d2h_event[2];

	cufftHandle plan_d2z;
	cufftHandle plan_z2d;
	bool has_plan_d2z;
	bool has_plan_z2d;
	void *d_work;

	// 3D projector slots
	std::vector<cufftDoubleComplex *> d_proj_slots;
	cufftDoubleComplex **d_proj_ptrs;

	// Batched device working buffers
	float *d_in_f32;
	double *d_real;
	cufftDoubleComplex *d_fft;
	unsigned char *d_out_raw;
	CudaSubtractSliceStats *d_partial_stats;
	CudaSubtractSliceStats *d_stats;
	CudaSubtractParticleParams *d_params;
	CudaSubtractBodyTransform *d_transforms;

	// SSNR accumulators (when do_ssnr == 1)
	double *d_ssnr_S2;
	double *d_ssnr_N2;
	double *d_ssnr_cnt;

	// 2-slot pinned host buffers
	float *h_in_f32[2];
	CudaSubtractParticleParams *h_params[2];
	CudaSubtractBodyTransform *h_transforms[2];
	unsigned char *h_out_raw[2];
	CudaSubtractSliceStats *h_stats[2];

	// Optics LUTs for active box_size
	std::vector<double *> d_gamma_vec;
	std::vector<cufftDoubleComplex *> d_phase_vec;
	std::vector<double *> d_mtf_vec;
	double **d_gamma_ptrs;
	cufftDoubleComplex **d_phase_ptrs;
	double **d_mtf_ptrs;
	double *d_avg_mtf;
	int *d_og_has_mag;
	double *d_og_mag;

	CudaParticleSubtractContext()
		: vol_elems(0), pin_cap(0), all_proj_resident(false), num_proj_slots(0),
		  cur_box_size(0), cur_sh(0), cur_out_box(0), cur_batch_cap(0), cur_num_optics(0),
		  max_batch_cap(0), work_bytes(0),
		  stream(NULL), has_stream(false),
		  plan_d2z(0), plan_z2d(0), has_plan_d2z(false), has_plan_z2d(false), d_work(NULL),
		  d_proj_ptrs(NULL),
		  d_in_f32(NULL), d_real(NULL), d_fft(NULL), d_out_raw(NULL),
		  d_partial_stats(NULL), d_stats(NULL), d_params(NULL), d_transforms(NULL),
		  d_ssnr_S2(NULL), d_ssnr_N2(NULL), d_ssnr_cnt(NULL),
		  d_gamma_ptrs(NULL), d_phase_ptrs(NULL), d_mtf_ptrs(NULL),
		  d_avg_mtf(NULL), d_og_has_mag(NULL), d_og_mag(NULL)
	{
		for (int s = 0; s < 2; s++)
		{
			h2d_done[s] = NULL;
			d2h_done[s] = NULL;
			has_h2d_event[s] = false;
			has_d2h_event[s] = false;
			h_in_f32[s] = NULL;
			h_params[s] = NULL;
			h_transforms[s] = NULL;
			h_out_raw[s] = NULL;
			h_stats[s] = NULL;
		}
	}
};

static void freeOpticsLuts(CudaParticleSubtractContext *ctx)
{
	if (!ctx) return;
	for (double *p : ctx->d_gamma_vec) if (p) cudaFree(p);
	ctx->d_gamma_vec.clear();
	for (cufftDoubleComplex *p : ctx->d_phase_vec) if (p) cudaFree(p);
	ctx->d_phase_vec.clear();
	for (double *p : ctx->d_mtf_vec) if (p) cudaFree(p);
	ctx->d_mtf_vec.clear();
	if (ctx->d_gamma_ptrs) { cudaFree(ctx->d_gamma_ptrs); ctx->d_gamma_ptrs = NULL; }
	if (ctx->d_phase_ptrs) { cudaFree(ctx->d_phase_ptrs); ctx->d_phase_ptrs = NULL; }
	if (ctx->d_mtf_ptrs)   { cudaFree(ctx->d_mtf_ptrs);   ctx->d_mtf_ptrs = NULL; }
	if (ctx->d_avg_mtf)    { cudaFree(ctx->d_avg_mtf);    ctx->d_avg_mtf = NULL; }
	if (ctx->d_og_has_mag) { cudaFree(ctx->d_og_has_mag); ctx->d_og_has_mag = NULL; }
	if (ctx->d_og_mag)     { cudaFree(ctx->d_og_mag);     ctx->d_og_mag = NULL; }
	ctx->cur_num_optics = 0;
}

static void freeCufftPlans(CudaParticleSubtractContext *ctx)
{
	if (!ctx) return;
	if (ctx->has_plan_d2z) { cufftDestroy(ctx->plan_d2z); ctx->has_plan_d2z = false; }
	if (ctx->has_plan_z2d) { cufftDestroy(ctx->plan_z2d); ctx->has_plan_z2d = false; }
}

void cudaParticleSubtractDestroy(CudaParticleSubtractContext *ctx)
{
	if (!ctx) return;
	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);

	if (ctx->has_stream)
		cudaStreamSynchronize(ctx->stream);

	for (int s = 0; s < 2; s++)
	{
		if (ctx->has_h2d_event[s]) { cudaEventDestroy(ctx->h2d_done[s]); ctx->has_h2d_event[s] = false; }
		if (ctx->has_d2h_event[s]) { cudaEventDestroy(ctx->d2h_done[s]); ctx->has_d2h_event[s] = false; }
		if (ctx->h_in_f32[s])     { cudaFreeHost(ctx->h_in_f32[s]);     ctx->h_in_f32[s] = NULL; }
		if (ctx->h_params[s])     { cudaFreeHost(ctx->h_params[s]);     ctx->h_params[s] = NULL; }
		if (ctx->h_transforms[s]) { cudaFreeHost(ctx->h_transforms[s]); ctx->h_transforms[s] = NULL; }
		if (ctx->h_out_raw[s])    { cudaFreeHost(ctx->h_out_raw[s]);    ctx->h_out_raw[s] = NULL; }
		if (ctx->h_stats[s])      { cudaFreeHost(ctx->h_stats[s]);      ctx->h_stats[s] = NULL; }
	}

	freeCufftPlans(ctx);
	freeOpticsLuts(ctx);

	if (ctx->d_work)          { cudaFree(ctx->d_work);          ctx->d_work = NULL; }
	if (ctx->d_in_f32)        { cudaFree(ctx->d_in_f32);        ctx->d_in_f32 = NULL; }
	if (ctx->d_real)          { cudaFree(ctx->d_real);          ctx->d_real = NULL; }
	if (ctx->d_fft)           { cudaFree(ctx->d_fft);           ctx->d_fft = NULL; }
	if (ctx->d_out_raw)       { cudaFree(ctx->d_out_raw);       ctx->d_out_raw = NULL; }
	if (ctx->d_partial_stats) { cudaFree(ctx->d_partial_stats); ctx->d_partial_stats = NULL; }
	if (ctx->d_stats)         { cudaFree(ctx->d_stats);         ctx->d_stats = NULL; }
	if (ctx->d_params)        { cudaFree(ctx->d_params);        ctx->d_params = NULL; }
	if (ctx->d_transforms)    { cudaFree(ctx->d_transforms);    ctx->d_transforms = NULL; }
	if (ctx->d_ssnr_S2)       { cudaFree(ctx->d_ssnr_S2);       ctx->d_ssnr_S2 = NULL; }
	if (ctx->d_ssnr_N2)       { cudaFree(ctx->d_ssnr_N2);       ctx->d_ssnr_N2 = NULL; }
	if (ctx->d_ssnr_cnt)      { cudaFree(ctx->d_ssnr_cnt);      ctx->d_ssnr_cnt = NULL; }

	if (ctx->d_proj_ptrs)     { cudaFree(ctx->d_proj_ptrs);     ctx->d_proj_ptrs = NULL; }
	for (cufftDoubleComplex *p : ctx->d_proj_slots)
		if (p) cudaFree(p);
	ctx->d_proj_slots.clear();

	if (ctx->has_stream) { cudaStreamDestroy(ctx->stream); ctx->has_stream = false; }

	cudaGetLastError();
	delete ctx;
}

CudaParticleSubtractContext *cudaParticleSubtractCreate(
	const CudaSubtractSessionConfig &cfg,
	const Complex * const *h_active_projs,
	bool &out_all_proj_resident,
	std::string &fail_reason)
{
	out_all_proj_resident = false;
	fail_reason.clear();

	if (isGpuSubtractDisabledEnv())
	{
		fail_reason = "RELION_NO_GPU_SUBTRACT is set";
		return NULL;
	}
	if (cfg.vol_xdim <= 0 || cfg.vol_ydim <= 0 || cfg.vol_zdim <= 0 ||
	    cfg.nr_bodies < 1 || cfg.num_active_proj < 1 || cfg.unique_box_sizes.empty() ||
	    h_active_projs == NULL)
	{
		fail_reason = "invalid session or projector dimensions";
		return NULL;
	}
	for (int s : cfg.unique_box_sizes)
	{
		if (s <= 0 || (s & 1) != 0)
		{
			fail_reason = "non-even or invalid input box size " + std::to_string(s);
			return NULL;
		}
	}
	if (cfg.out_boxsize_opt > 0 && (cfg.out_boxsize_opt & 1) != 0)
	{
		fail_reason = "odd output --new_box " + std::to_string(cfg.out_boxsize_opt);
		return NULL;
	}

	ScopedCudaDeviceGuard dev_guard(true, cfg.gpu_dev_id);
	if (!dev_guard.ok())
	{
		fail_reason = "cudaSetDevice(" + std::to_string(cfg.gpu_dev_id) + ") failed";
		return NULL;
	}

	CudaParticleSubtractContext *ctx = new CudaParticleSubtractContext();
	ctx->cfg = cfg;
	ctx->vol_elems = static_cast<size_t>(cfg.vol_zdim)
	               * static_cast<size_t>(cfg.vol_ydim)
	               * static_cast<size_t>(cfg.vol_xdim);

	// Dynamically cap pinned host ring to <= min(64 MiB, avail_ram * 0.05)
	const uint64_t avail_ram = relion_io::getAvailableRamBytes();
	const uint64_t five_pct = avail_ram / 20ULL;
	ctx->pin_cap = std::min<uint64_t>(64ULL << 20, std::max<uint64_t>(16ULL << 20, five_pct));

	if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess)
	{
		fail_reason = "cudaStreamCreateWithFlags failed";
		cudaParticleSubtractDestroy(ctx);
		return NULL;
	}
	ctx->has_stream = true;

	for (int s = 0; s < 2; s++)
	{
		if (cudaEventCreateWithFlags(&ctx->h2d_done[s], cudaEventDisableTiming) != cudaSuccess)
		{
			fail_reason = "cudaEventCreateWithFlags(h2d) failed";
			cudaParticleSubtractDestroy(ctx);
			return NULL;
		}
		ctx->has_h2d_event[s] = true;
		if (!cfg.do_ssnr)
		{
			if (cudaEventCreateWithFlags(&ctx->d2h_done[s], cudaEventDisableTiming) != cudaSuccess)
			{
				fail_reason = "cudaEventCreateWithFlags(d2h) failed";
				cudaParticleSubtractDestroy(ctx);
				return NULL;
			}
			ctx->has_d2h_event[s] = true;
		}
	}

	// Compute worst-case scratch, cuFFT work area, and optics LUT requirements across all unique box sizes
	size_t max_in_f32_bytes = 0;
	size_t max_real_bytes = 0;
	size_t max_fft_bytes = 0;
	size_t max_out_raw_bytes = 0;
	size_t max_ws = 0;
	size_t max_lut_elems = 0;
	int max_batch_cap = 0;

	for (int s : cfg.unique_box_sizes)
	{
		const int sh = s / 2 + 1;
		const int out_b = (cfg.out_boxsize_opt > 0) ? cfg.out_boxsize_opt : s;
		const int bcap = computeBatchCapForBox(s, out_b, cfg.do_ssnr != 0, cfg.write_float16 != 0, ctx->pin_cap);
		max_batch_cap = std::max(max_batch_cap, bcap);

		const size_t in_pix = static_cast<size_t>(s) * static_cast<size_t>(s);
		const size_t out_pix = static_cast<size_t>(out_b) * static_cast<size_t>(out_b);
		const size_t cdist = static_cast<size_t>(s) * static_cast<size_t>(sh);

		max_in_f32_bytes = std::max(max_in_f32_bytes, static_cast<size_t>(bcap) * in_pix * sizeof(float));
		max_real_bytes = std::max(max_real_bytes, static_cast<size_t>(bcap) * in_pix * sizeof(double));
		max_fft_bytes = std::max(max_fft_bytes, static_cast<size_t>(bcap) * cdist * sizeof(cufftDoubleComplex));
		if (!cfg.do_ssnr)
			max_out_raw_bytes = std::max<size_t>(
				max_out_raw_bytes,
				static_cast<size_t>(bcap) * out_pix * static_cast<size_t>(cfg.write_float16 ? 2 : 4));
		max_lut_elems = std::max(max_lut_elems, cdist);

		// Query exact cuFFT workspace sizes with cufftSetAutoAllocation(0) (allocates zero VRAM)
		long long int n2d[2] = {s, s};
		long long int r_embed[2] = {s, s};
		long long int c_embed[2] = {s, sh};
		const long long int rdist = static_cast<long long int>(in_pix);
		const long long int cdist_ll = static_cast<long long int>(cdist);

		cufftHandle q_d2z = 0;
		size_t ws_d2z = 0;
		if (cufftCreate(&q_d2z) != CUFFT_SUCCESS ||
			cufftSetAutoAllocation(q_d2z, 0) != CUFFT_SUCCESS ||
			cufftMakePlanMany64(q_d2z, 2, n2d, r_embed, 1, rdist, c_embed, 1, cdist_ll, CUFFT_D2Z, bcap, &ws_d2z) != CUFFT_SUCCESS)
		{
			if (q_d2z) cufftDestroy(q_d2z);
			fail_reason = "cufftMakePlanMany64 (D2Z size query) failed";
			cudaParticleSubtractDestroy(ctx);
			return NULL;
		}
		cufftDestroy(q_d2z);
		max_ws = std::max(max_ws, ws_d2z);

		if (!cfg.do_ssnr)
		{
			cufftHandle q_z2d = 0;
			size_t ws_z2d = 0;
			if (cufftCreate(&q_z2d) != CUFFT_SUCCESS ||
				cufftSetAutoAllocation(q_z2d, 0) != CUFFT_SUCCESS ||
				cufftMakePlanMany64(q_z2d, 2, n2d, c_embed, 1, cdist_ll, r_embed, 1, rdist, CUFFT_Z2D, bcap, &ws_z2d) != CUFFT_SUCCESS)
			{
				if (q_z2d) cufftDestroy(q_z2d);
				fail_reason = "cufftMakePlanMany64 (Z2D size query) failed";
				cudaParticleSubtractDestroy(ctx);
				return NULL;
			}
			cufftDestroy(q_z2d);
			max_ws = std::max(max_ws, ws_z2d);
		}
	}

	ctx->max_batch_cap = max_batch_cap;
	ctx->work_bytes = max_ws;

	const size_t max_param_bytes = static_cast<size_t>(max_batch_cap) * sizeof(CudaSubtractParticleParams);
	const size_t max_trans_bytes = static_cast<size_t>(max_batch_cap) * static_cast<size_t>(cfg.nr_bodies) * sizeof(CudaSubtractBodyTransform);
	const size_t max_partial_stats_bytes = cfg.do_ssnr ? 0ULL : (static_cast<size_t>(max_batch_cap) * static_cast<size_t>(SUB_STATS_MAX_BLOCKS) * sizeof(CudaSubtractSliceStats));
	const size_t max_stats_bytes = cfg.do_ssnr ? 0ULL : (static_cast<size_t>(max_batch_cap) * sizeof(CudaSubtractSliceStats));
	const size_t ssnr_bytes = (cfg.do_ssnr && cfg.ssnr_len > 0) ? (3ULL * static_cast<size_t>(cfg.ssnr_len) * sizeof(double)) : 0ULL;

	size_t max_lut_bytes = 0;
	if (cfg.do_ctf && cfg.max_optics_per_box > 0)
	{
		const size_t per_og_lut = max_lut_elems * (sizeof(double) + sizeof(cufftDoubleComplex) + sizeof(double));
		max_lut_bytes = static_cast<size_t>(cfg.max_optics_per_box) * per_og_lut + max_lut_elems * sizeof(double)
		              + static_cast<size_t>(cfg.max_optics_per_box) * (sizeof(int) + 4 * sizeof(double) + 3 * sizeof(void *));
	}

	const size_t fixed_non_proj_bytes =
		max_in_f32_bytes + max_real_bytes + max_fft_bytes + max_out_raw_bytes +
		max_param_bytes + max_trans_bytes + max_partial_stats_bytes + max_stats_bytes +
		ssnr_bytes + max_ws + max_lut_bytes +
		static_cast<size_t>(cfg.num_active_proj) * sizeof(cufftDoubleComplex *);

	const size_t proj_bytes = ctx->vol_elems * sizeof(cufftDoubleComplex);
	const size_t all_proj_bytes = static_cast<size_t>(cfg.num_active_proj) * proj_bytes;
	const size_t base_margin = 512ULL << 20; // 512 MiB safety margin

	// Hold per-GPU System V semaphore ('SUBT') ONLY around cudaMemGetInfo() + fixed allocations
	// inside Create() — NEVER across MPI collectives or compute loops!
	{
		CudaDeviceSemGuard sem_guard;
		if (!sem_guard.lock(cfg.gpu_dev_id, 0x53554254u)) // 'SUBT'
		{
			fail_reason = "failed to acquire per-GPU semaphore";
			cudaParticleSubtractDestroy(ctx);
			return NULL;
		}

		size_t mem_free = 0, mem_tot = 0;
		if (cudaMemGetInfo(&mem_free, &mem_tot) != cudaSuccess)
		{
			fail_reason = "cudaMemGetInfo failed";
			cudaParticleSubtractDestroy(ctx);
			return NULL;
		}

		const size_t avail_budget =
			(mem_free > base_margin && (mem_free - base_margin) > cfg.min_free_bytes)
			? (mem_free - base_margin - cfg.min_free_bytes)
			: 0ULL;

		if (all_proj_bytes + fixed_non_proj_bytes <= avail_budget)
		{
			ctx->num_proj_slots = cfg.num_active_proj;
			ctx->all_proj_resident = true;
		}
		else if (!cfg.require_all_proj && (proj_bytes + fixed_non_proj_bytes <= avail_budget))
		{
			// Multi-class streaming mode: pre-allocate ONE projector slot in Create(), zero mid-loop cudaMalloc
			ctx->num_proj_slots = 1;
			ctx->all_proj_resident = false;
		}
		else
		{
			const size_t needed = (cfg.require_all_proj ? all_proj_bytes : proj_bytes)
			                    + fixed_non_proj_bytes + base_margin + cfg.min_free_bytes;
			fail_reason = "insufficient GPU VRAM (~" + std::to_string(needed >> 20)
			            + " MiB required, " + std::to_string(mem_free >> 20) + " MiB free)";
			cudaParticleSubtractDestroy(ctx);
			return NULL;
		}

		// Allocate projector slot(s)
		ctx->d_proj_slots.assign(static_cast<size_t>(ctx->num_proj_slots), NULL);
		for (int p = 0; p < ctx->num_proj_slots; p++)
		{
			if (cudaMalloc(&ctx->d_proj_slots[p], proj_bytes) != cudaSuccess)
			{
				fail_reason = "cudaMalloc(d_proj_slots) failed";
				cudaParticleSubtractDestroy(ctx);
				return NULL;
			}
		}
		if (cudaMalloc(&ctx->d_proj_ptrs, static_cast<size_t>(ctx->num_proj_slots) * sizeof(cufftDoubleComplex *)) != cudaSuccess ||
			cudaMemcpy(ctx->d_proj_ptrs, ctx->d_proj_slots.data(),
			           static_cast<size_t>(ctx->num_proj_slots) * sizeof(cufftDoubleComplex *),
			           cudaMemcpyHostToDevice) != cudaSuccess)
		{
			fail_reason = "cudaMalloc/Memcpy(d_proj_ptrs) failed";
			cudaParticleSubtractDestroy(ctx);
			return NULL;
		}

		// Allocate fixed batched device buffers
		if (cudaMalloc(&ctx->d_in_f32, max_in_f32_bytes) != cudaSuccess ||
			cudaMalloc(&ctx->d_real, max_real_bytes) != cudaSuccess ||
			cudaMalloc(&ctx->d_fft, max_fft_bytes) != cudaSuccess ||
			cudaMalloc(&ctx->d_params, max_param_bytes) != cudaSuccess ||
			cudaMalloc(&ctx->d_transforms, max_trans_bytes) != cudaSuccess)
		{
			fail_reason = "cudaMalloc(batch buffers) failed";
			cudaParticleSubtractDestroy(ctx);
			return NULL;
		}
		if (!cfg.do_ssnr)
		{
			if (cudaMalloc(&ctx->d_out_raw, max_out_raw_bytes) != cudaSuccess ||
				cudaMalloc(&ctx->d_partial_stats, max_partial_stats_bytes) != cudaSuccess ||
				cudaMalloc(&ctx->d_stats, max_stats_bytes) != cudaSuccess)
			{
				fail_reason = "cudaMalloc(output/stats buffers) failed";
				cudaParticleSubtractDestroy(ctx);
				return NULL;
			}
		}
		else if (cfg.ssnr_len > 0)
		{
			const size_t sbytes = static_cast<size_t>(cfg.ssnr_len) * sizeof(double);
			if (cudaMalloc(&ctx->d_ssnr_S2, sbytes) != cudaSuccess ||
				cudaMalloc(&ctx->d_ssnr_N2, sbytes) != cudaSuccess ||
				cudaMalloc(&ctx->d_ssnr_cnt, sbytes) != cudaSuccess)
			{
				fail_reason = "cudaMalloc(SSNR buffers) failed";
				cudaParticleSubtractDestroy(ctx);
				return NULL;
			}
		}
		if (ctx->work_bytes > 0)
		{
			if (cudaMalloc(&ctx->d_work, ctx->work_bytes) != cudaSuccess)
			{
				fail_reason = "cudaMalloc(cuFFT d_work) failed";
				cudaParticleSubtractDestroy(ctx);
				return NULL;
			}
		}

		// sem_guard releases automatically here right after all fixed VRAM allocations complete!
	}

	// Zero d_real (prevents uninitialized trailing batch slots on first partial batch) and SSNR arrays
	if (cudaMemsetAsync(ctx->d_real, 0, max_real_bytes, ctx->stream) != cudaSuccess)
	{
		fail_reason = "cudaMemsetAsync(d_real) failed";
		cudaParticleSubtractDestroy(ctx);
		return NULL;
	}
	if (cfg.do_ssnr && cfg.ssnr_len > 0)
	{
		const size_t sbytes = static_cast<size_t>(cfg.ssnr_len) * sizeof(double);
		if (cudaMemsetAsync(ctx->d_ssnr_S2, 0, sbytes, ctx->stream) != cudaSuccess ||
			cudaMemsetAsync(ctx->d_ssnr_N2, 0, sbytes, ctx->stream) != cudaSuccess ||
			cudaMemsetAsync(ctx->d_ssnr_cnt, 0, sbytes, ctx->stream) != cudaSuccess)
		{
			fail_reason = "cudaMemsetAsync(SSNR) failed";
			cudaParticleSubtractDestroy(ctx);
			return NULL;
		}
	}

	// Allocate 2-slot pinned host buffers (strictly bounded by pin_cap)
	for (int s = 0; s < 2; s++)
	{
		if (cudaHostAlloc(&ctx->h_in_f32[s], max_in_f32_bytes, cudaHostAllocDefault) != cudaSuccess ||
			cudaHostAlloc(&ctx->h_params[s], max_param_bytes, cudaHostAllocDefault) != cudaSuccess ||
			cudaHostAlloc(&ctx->h_transforms[s], max_trans_bytes, cudaHostAllocDefault) != cudaSuccess)
		{
			fail_reason = "cudaHostAlloc(input staging) failed";
			cudaParticleSubtractDestroy(ctx);
			return NULL;
		}
		if (!cfg.do_ssnr)
		{
			if (cudaHostAlloc(&ctx->h_out_raw[s], max_out_raw_bytes, cudaHostAllocDefault) != cudaSuccess ||
				cudaHostAlloc(&ctx->h_stats[s], max_stats_bytes, cudaHostAllocDefault) != cudaSuccess)
			{
				fail_reason = "cudaHostAlloc(output staging) failed";
				cudaParticleSubtractDestroy(ctx);
				return NULL;
			}
		}
	}

	// Upload all resident projectors (when all fit)
	if (ctx->all_proj_resident)
	{
		for (int p = 0; p < ctx->num_proj_slots; p++)
		{
			if (h_active_projs[p] == NULL ||
				!uploadComplexHostToDevice(ctx->d_proj_slots[p], h_active_projs[p], ctx->vol_elems, ctx->stream))
			{
				fail_reason = "projector upload failed";
				cudaParticleSubtractDestroy(ctx);
				return NULL;
			}
		}
	}

	if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
	{
		fail_reason = "initial stream synchronize failed";
		cudaParticleSubtractDestroy(ctx);
		return NULL;
	}

	out_all_proj_resident = ctx->all_proj_resident;
	return ctx;
}

bool cudaParticleSubtractConfigureBox(
	CudaParticleSubtractContext *ctx,
	const CudaSubtractBoxConfig &bcfg,
	const CudaSubtractOpticsHost *optics,
	int num_optics,
	int &out_batch_cap,
	std::string &fail_reason)
{
	out_batch_cap = 0;
	fail_reason.clear();
	if (!ctx || bcfg.box_size <= 0 || (bcfg.box_size & 1) != 0 || bcfg.out_box <= 0)
	{
		fail_reason = "invalid box configuration";
		return false;
	}

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok())
	{
		fail_reason = "cudaSetDevice failed";
		return false;
	}

	if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
	{
		fail_reason = "stream synchronize failed before box reconfigure";
		return false;
	}

	freeCufftPlans(ctx);
	freeOpticsLuts(ctx);

	const int s = bcfg.box_size;
	const int sh = s / 2 + 1;
	const int out_b = bcfg.out_box;
	const int bcap = computeBatchCapForBox(s, out_b, ctx->cfg.do_ssnr != 0, ctx->cfg.write_float16 != 0, ctx->pin_cap);
	if (bcap > ctx->max_batch_cap)
	{
		fail_reason = "box batch_cap exceeded pre-allocated capacity";
		return false;
	}

	long long int n2d[2] = {s, s};
	long long int r_embed[2] = {s, s};
	long long int c_embed[2] = {s, sh};
	const long long int rdist = static_cast<long long int>(s) * static_cast<long long int>(s);
	const long long int cdist = static_cast<long long int>(s) * static_cast<long long int>(sh);

	size_t ws_d2z = 0;
	if (cufftCreate(&ctx->plan_d2z) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftCreate(D2Z) failed";
		return false;
	}
	ctx->has_plan_d2z = true;
	if (cufftSetAutoAllocation(ctx->plan_d2z, 0) != CUFFT_SUCCESS ||
		cufftMakePlanMany64(ctx->plan_d2z, 2, n2d, r_embed, 1, rdist, c_embed, 1, cdist, CUFFT_D2Z, bcap, &ws_d2z) != CUFFT_SUCCESS ||
		ws_d2z > ctx->work_bytes ||
		(ws_d2z > 0 && cufftSetWorkArea(ctx->plan_d2z, ctx->d_work) != CUFFT_SUCCESS) ||
		cufftSetStream(ctx->plan_d2z, ctx->stream) != CUFFT_SUCCESS)
	{
		fail_reason = "cufftMakePlanMany64(D2Z) failed";
		freeCufftPlans(ctx);
		return false;
	}

	if (!ctx->cfg.do_ssnr)
	{
		size_t ws_z2d = 0;
		if (cufftCreate(&ctx->plan_z2d) != CUFFT_SUCCESS)
		{
			fail_reason = "cufftCreate(Z2D) failed";
			freeCufftPlans(ctx);
			return false;
		}
		ctx->has_plan_z2d = true;
		if (cufftSetAutoAllocation(ctx->plan_z2d, 0) != CUFFT_SUCCESS ||
			cufftMakePlanMany64(ctx->plan_z2d, 2, n2d, c_embed, 1, cdist, r_embed, 1, rdist, CUFFT_Z2D, bcap, &ws_z2d) != CUFFT_SUCCESS ||
			ws_z2d > ctx->work_bytes ||
			(ws_z2d > 0 && cufftSetWorkArea(ctx->plan_z2d, ctx->d_work) != CUFFT_SUCCESS) ||
			cufftSetStream(ctx->plan_z2d, ctx->stream) != CUFFT_SUCCESS)
		{
			fail_reason = "cufftMakePlanMany64(Z2D) failed";
			freeCufftPlans(ctx);
			return false;
		}
	}

	// Upload optics LUTs for this box_size (when do_ctf is enabled)
	ctx->cur_num_optics = std::max(0, num_optics);
	if (ctx->cfg.do_ctf && optics != NULL && ctx->cur_num_optics > 0)
	{
		const size_t lut_elems = static_cast<size_t>(s) * static_cast<size_t>(sh);
		bool any_gamma = false, any_phase = false, any_mtf = false;
		std::vector<int> h_has_mag(static_cast<size_t>(ctx->cur_num_optics), 0);
		std::vector<double> h_mag(static_cast<size_t>(ctx->cur_num_optics) * 4, 0.0);

		for (int og = 0; og < ctx->cur_num_optics; og++)
		{
			if (optics[og].gamma_offset) any_gamma = true;
			if (optics[og].phase_corr)   any_phase = true;
			if (optics[og].mtf_img)      any_mtf = true;
			h_has_mag[og] = optics[og].has_mag;
			h_mag[og * 4 + 0] = optics[og].m00;
			h_mag[og * 4 + 1] = optics[og].m01;
			h_mag[og * 4 + 2] = optics[og].m10;
			h_mag[og * 4 + 3] = optics[og].m11;
		}

		if (cudaMalloc(&ctx->d_og_has_mag, static_cast<size_t>(ctx->cur_num_optics) * sizeof(int)) != cudaSuccess ||
			cudaMalloc(&ctx->d_og_mag, h_mag.size() * sizeof(double)) != cudaSuccess ||
			cudaMemcpy(ctx->d_og_has_mag, h_has_mag.data(), static_cast<size_t>(ctx->cur_num_optics) * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
			cudaMemcpy(ctx->d_og_mag, h_mag.data(), h_mag.size() * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
		{
			fail_reason = "optics mag matrix upload failed";
			freeOpticsLuts(ctx);
			return false;
		}

		if (any_gamma)
		{
			ctx->d_gamma_vec.assign(static_cast<size_t>(ctx->cur_num_optics), NULL);
			for (int og = 0; og < ctx->cur_num_optics; og++)
			{
				if (optics[og].gamma_offset && !uploadRealLutSync(optics[og].gamma_offset, lut_elems, &ctx->d_gamma_vec[og]))
				{
					fail_reason = "gammaOffset LUT upload failed";
					freeOpticsLuts(ctx);
					return false;
				}
			}
			if (cudaMalloc(&ctx->d_gamma_ptrs, static_cast<size_t>(ctx->cur_num_optics) * sizeof(double *)) != cudaSuccess ||
				cudaMemcpy(ctx->d_gamma_ptrs, ctx->d_gamma_vec.data(), static_cast<size_t>(ctx->cur_num_optics) * sizeof(double *), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "gammaOffset pointer table upload failed";
				freeOpticsLuts(ctx);
				return false;
			}
		}

		if (any_phase)
		{
			// UNCONJUGATED upload matching obsModel.demodulatePhase(og, Fsub, do_modulate_instead=true)!
			ctx->d_phase_vec.assign(static_cast<size_t>(ctx->cur_num_optics), NULL);
			for (int og = 0; og < ctx->cur_num_optics; og++)
			{
				if (optics[og].phase_corr && !uploadComplexLutUnconjSync(optics[og].phase_corr, lut_elems, &ctx->d_phase_vec[og]))
				{
					fail_reason = "phaseCorr LUT upload failed";
					freeOpticsLuts(ctx);
					return false;
				}
			}
			if (cudaMalloc(&ctx->d_phase_ptrs, static_cast<size_t>(ctx->cur_num_optics) * sizeof(cufftDoubleComplex *)) != cudaSuccess ||
				cudaMemcpy(ctx->d_phase_ptrs, ctx->d_phase_vec.data(), static_cast<size_t>(ctx->cur_num_optics) * sizeof(cufftDoubleComplex *), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "phaseCorr pointer table upload failed";
				freeOpticsLuts(ctx);
				return false;
			}
		}

		if (any_mtf && bcfg.avg_mtf != NULL)
		{
			if (!uploadRealLutSync(bcfg.avg_mtf, lut_elems, &ctx->d_avg_mtf))
			{
				fail_reason = "avgMtf LUT upload failed";
				freeOpticsLuts(ctx);
				return false;
			}
			ctx->d_mtf_vec.assign(static_cast<size_t>(ctx->cur_num_optics), NULL);
			for (int og = 0; og < ctx->cur_num_optics; og++)
			{
				if (optics[og].mtf_img && !uploadRealLutSync(optics[og].mtf_img, lut_elems, &ctx->d_mtf_vec[og]))
				{
					fail_reason = "mtf LUT upload failed";
					freeOpticsLuts(ctx);
					return false;
				}
			}
			if (cudaMalloc(&ctx->d_mtf_ptrs, static_cast<size_t>(ctx->cur_num_optics) * sizeof(double *)) != cudaSuccess ||
				cudaMemcpy(ctx->d_mtf_ptrs, ctx->d_mtf_vec.data(), static_cast<size_t>(ctx->cur_num_optics) * sizeof(double *), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "mtf pointer table upload failed";
				freeOpticsLuts(ctx);
				return false;
			}
		}
	}

	if (cudaStreamSynchronize(0) != cudaSuccess || cudaStreamSynchronize(ctx->stream) != cudaSuccess)
	{
		fail_reason = "box reconfigure stream synchronization failed";
		return false;
	}

	ctx->cur_box_size = s;
	ctx->cur_sh = sh;
	ctx->cur_out_box = out_b;
	ctx->cur_batch_cap = bcap;
	out_batch_cap = bcap;
	return true;
}

bool cudaParticleSubtractUploadProjector(
	CudaParticleSubtractContext *ctx,
	int slot_idx,
	const Complex *h_proj_data)
{
	if (!ctx || slot_idx < 0 || slot_idx >= ctx->num_proj_slots || h_proj_data == NULL)
		return false;
	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;
	return uploadComplexHostToDevice(ctx->d_proj_slots[slot_idx], h_proj_data, ctx->vol_elems, ctx->stream);
}

float *cudaParticleSubtractGetInputSlot(
	CudaParticleSubtractContext *ctx,
	int in_slot,
	CudaSubtractParticleParams **out_params,
	CudaSubtractBodyTransform **out_transforms)
{
	if (!ctx || in_slot < 0 || in_slot > 1) return NULL;
	if (out_params)     *out_params = ctx->h_params[in_slot];
	if (out_transforms) *out_transforms = ctx->h_transforms[in_slot];
	return ctx->h_in_f32[in_slot];
}

unsigned char *cudaParticleSubtractGetOutputSlot(
	CudaParticleSubtractContext *ctx,
	int out_slot,
	CudaSubtractSliceStats **out_stats)
{
	if (!ctx || out_slot < 0 || out_slot > 1 || ctx->cfg.do_ssnr) return NULL;
	if (out_stats) *out_stats = ctx->h_stats[out_slot];
	return ctx->h_out_raw[out_slot];
}

bool cudaParticleSubtractSubmit(
	CudaParticleSubtractContext *ctx,
	int in_slot,
	int out_slot,
	int n_particles)
{
	if (!ctx || in_slot < 0 || in_slot > 1 || n_particles <= 0 || n_particles > ctx->cur_batch_cap)
		return false;
	if (!ctx->cfg.do_ssnr && (out_slot < 0 || out_slot > 1))
		return false;

	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const int s = ctx->cur_box_size;
	const int sh = ctx->cur_sh;
	const int out_b = ctx->cur_out_box;
	const size_t in_pix = static_cast<size_t>(s) * static_cast<size_t>(s);
	const size_t in_bytes = static_cast<size_t>(n_particles) * in_pix * sizeof(float);
	const size_t param_bytes = static_cast<size_t>(n_particles) * sizeof(CudaSubtractParticleParams);
	const size_t trans_bytes = static_cast<size_t>(n_particles) * static_cast<size_t>(ctx->cfg.nr_bodies) * sizeof(CudaSubtractBodyTransform);

	// 1. Async H2D of input float32 slices + particle/body metadata
	if (cudaMemcpyAsync(ctx->d_in_f32, ctx->h_in_f32[in_slot], in_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
		cudaMemcpyAsync(ctx->d_params, ctx->h_params[in_slot], param_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
		cudaMemcpyAsync(ctx->d_transforms, ctx->h_transforms[in_slot], trans_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
		cudaEventRecord(ctx->h2d_done[in_slot], ctx->stream) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}

	const int threads = 256;

	// 2. Pre-FFT: float32 -> FP64, norm_scale, optional multi-body pre-FFT cyclic shift
	{
		dim3 grid(static_cast<unsigned int>((in_pix + threads - 1) / threads),
		          static_cast<unsigned int>(n_particles));
		k_preFftPrepFP64<<<grid, threads, 0, ctx->stream>>>(
			ctx->d_in_f32, ctx->d_params, ctx->d_real, n_particles, s);
	}

	// 3. Batched 2D forward CUFFT_D2Z
	if (cufftExecD2Z(ctx->plan_d2z, ctx->d_real, ctx->d_fft) != CUFFT_SUCCESS)
	{
		cudaGetLastError();
		return false;
	}

	// 4. Fused 3D slicing + shift + analytic CTF + odd Zernike + multi-MTF + scale + sign-fused subtract (or SSNR)
	{
		const size_t n2d = static_cast<size_t>(s) * static_cast<size_t>(sh);
		dim3 grid(static_cast<unsigned int>((n2d + threads - 1) / threads),
		          static_cast<unsigned int>(n_particles));
		k_fusedProjectAndSubtractFP64<<<grid, threads, 0, ctx->stream>>>(
			ctx->d_proj_ptrs,
			ctx->d_fft,
			ctx->d_params,
			ctx->d_transforms,
			ctx->d_gamma_ptrs,
			ctx->d_phase_ptrs,
			ctx->d_mtf_ptrs,
			ctx->d_avg_mtf,
			ctx->d_og_has_mag,
			ctx->d_og_mag,
			ctx->d_ssnr_S2,
			ctx->d_ssnr_N2,
			ctx->d_ssnr_cnt,
			ctx->cfg.ssnr_len,
			n_particles,
			ctx->cfg.nr_bodies,
			s,
			sh,
			ctx->cfg.vol_xdim,
			ctx->cfg.vol_ydim,
			ctx->cfg.vol_zdim,
			ctx->cfg.vol_start_y,
			ctx->cfg.vol_start_z,
			ctx->cfg.r_max_ref_2,
			ctx->cfg.r_min_nn_ref_2,
			ctx->cfg.is_trilinear,
			ctx->cfg.do_ctf,
			ctx->cfg.ctf_phase_flipped,
			ctx->cfg.intact_ctf_first_peak,
			ctx->cfg.do_scale_correction,
			ctx->cfg.do_ssnr);
	}

	if (!ctx->cfg.do_ssnr)
	{
		// 5. Batched 2D inverse CUFFT_Z2D (reusing shared single-stream d_work)
		if (cufftExecZ2D(ctx->plan_z2d, ctx->d_fft, ctx->d_real) != CUFFT_SUCCESS)
		{
			cudaGetLastError();
			return false;
		}

		// 6. Fused post-iFFT bounds-first window + cyclic integer shift + float16/float32 + FP64 stats
		const int out_pix = out_b * out_b;
		const int blocks_per_part = std::max(1, std::min(SUB_STATS_MAX_BLOCKS, (out_pix + 2047) / 2048));
		{
			dim3 grid(static_cast<unsigned int>(blocks_per_part),
			          static_cast<unsigned int>(n_particles));
			k_postIfftWindowShiftQuantStatsFP64<<<grid, threads, 0, ctx->stream>>>(
				ctx->d_real,
				ctx->d_params,
				ctx->d_out_raw,
				ctx->d_partial_stats,
				n_particles,
				s,
				out_b,
				ctx->cfg.write_float16,
				blocks_per_part);
		}
		{
			const int rthreads = 64;
			const int rblocks = (n_particles + rthreads - 1) / rthreads;
			k_reduceSliceStatsFP64<<<rblocks, rthreads, 0, ctx->stream>>>(
				ctx->d_partial_stats, ctx->d_stats, n_particles, blocks_per_part);
		}

		// 7. Compact D2H of quantized output bytes + FP64 stats
		const size_t out_bytes = static_cast<size_t>(n_particles) * static_cast<size_t>(out_pix)
		                       * (ctx->cfg.write_float16 ? 2ULL : 4ULL);
		const size_t stats_bytes = static_cast<size_t>(n_particles) * sizeof(CudaSubtractSliceStats);
		if (cudaMemcpyAsync(ctx->h_out_raw[out_slot], ctx->d_out_raw, out_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
			cudaMemcpyAsync(ctx->h_stats[out_slot], ctx->d_stats, stats_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
			cudaEventRecord(ctx->d2h_done[out_slot], ctx->stream) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
	}

	if (cudaGetLastError() != cudaSuccess)
		return false;

	return true;
}

bool cudaParticleSubtractWaitH2D(CudaParticleSubtractContext *ctx, int in_slot)
{
	if (!ctx || in_slot < 0 || in_slot > 1) return false;
	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;
	if (cudaEventSynchronize(ctx->h2d_done[in_slot]) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}
	return true;
}

bool cudaParticleSubtractWaitD2H(CudaParticleSubtractContext *ctx, int out_slot)
{
	if (!ctx || out_slot < 0 || out_slot > 1 || ctx->cfg.do_ssnr) return false;
	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;
	if (cudaEventSynchronize(ctx->d2h_done[out_slot]) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}
	return true;
}

bool cudaParticleSubtractSyncStream(CudaParticleSubtractContext *ctx)
{
	if (!ctx) return false;
	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;
	if (cudaStreamSynchronize(ctx->stream) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}
	return true;
}

bool cudaParticleSubtractDownloadSSNR(
	CudaParticleSubtractContext *ctx,
	double *h_sum_S2,
	double *h_sum_N2,
	double *h_sum_cnt,
	int ssnr_len)
{
	if (!ctx || !ctx->cfg.do_ssnr || ssnr_len <= 0 || ssnr_len > ctx->cfg.ssnr_len)
		return false;
	ScopedCudaDeviceGuard dev_guard(true, ctx->cfg.gpu_dev_id);
	if (!dev_guard.ok()) return false;

	const size_t sbytes = static_cast<size_t>(ssnr_len) * sizeof(double);
	if (cudaStreamSynchronize(ctx->stream) != cudaSuccess ||
		cudaMemcpy(h_sum_S2, ctx->d_ssnr_S2, sbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
		cudaMemcpy(h_sum_N2, ctx->d_ssnr_N2, sbytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
		cudaMemcpy(h_sum_cnt, ctx->d_ssnr_cnt, sbytes, cudaMemcpyDeviceToHost) != cudaSuccess)
	{
		cudaGetLastError();
		return false;
	}
	return true;
}

#endif // _CUDA_ENABLED
