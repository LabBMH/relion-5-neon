// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Single-source header-only FP64 CUDA CTF, optics-LUT, phase-shift, and
 * 3D Fourier trilinear slicing helpers shared across GPU engines:
 *   - cuda_motion_refine.cu
 *   - cuda_reconstruct.cu
 *   - cuda_particle_subtract.cu
 *   - cuda_preprocess.cu
 *   - cuda_ctf_refine.cu
 *
 * Preserves exact IEEE-754 FP64 semantics matching CPU RELION CTF::getFftwImage,
 * ObservationModel (anisotropic magnification, even/odd Zernike, MTF), and
 * Projector::project trilinear interpolation.
 *
 ***************************************************************************/
#ifndef CUDA_CTF_OPTICS_CUH_
#define CUDA_CTF_OPTICS_CUH_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <cuda_runtime.h>
#include <cufft.h>

#include "src/complex.h"
#include "src/macros.h"

namespace cuda_optics
{

constexpr double kPi    = 3.14159265358979323846264338327950288;
constexpr double kTwoPi = 6.28318530717958647692528676655900576;

enum CtfEvalFlags : unsigned int
{
	CTF_FLAG_NONE              = 0u,
	CTF_FLAG_DAMPING           = 1u << 0, // Dose or K4 B-factor damping
	CTF_FLAG_INTACT_FIRST_PEAK = 1u << 1, // |gamma| < pi/2 -> 1.0
	CTF_FLAG_PHASE_FLIPPED     = 1u << 2, // do_abs: fabs(ctf)
	CTF_FLAG_ONLY_FLIP_PHASES  = 1u << 3, // (ctf < 0) ? -1.0 : 1.0
	CTF_FLAG_PREMULTIPLIED     = 1u << 4, // Square CTF after 1e-8 clamp
	CTF_FLAG_APPLY_SCALE       = 1u << 5  // Multiply by p.scale before 1e-8 clamp
};

struct CtfEvalParamsFP64
{
	double inv_s_angpix;
	double K1_Axx;
	double K1_2Axy;
	double K1_Ayy;
	double K2;
	double gamma_const;
	double K4;
	double scale;
	double dose;
};

__device__ __forceinline__ CtfEvalParamsFP64 makeCtfEvalParams(
	double inv_s_angpix,
	double K1_Axx,
	double K1_2Axy,
	double K1_Ayy,
	double K2,
	double gamma_const,
	double K4,
	double scale,
	double dose)
{
	CtfEvalParamsFP64 p;
	p.inv_s_angpix = inv_s_angpix;
	p.K1_Axx       = K1_Axx;
	p.K1_2Axy      = K1_2Axy;
	p.K1_Ayy       = K1_Ayy;
	p.K2           = K2;
	p.gamma_const  = gamma_const;
	p.K4           = K4;
	p.scale        = scale;
	p.dose         = dose;
	return p;
}

template <typename ParticleT>
__device__ __forceinline__ CtfEvalParamsFP64 makeCtfEvalParamsFrom(const ParticleT &src)
{
	return makeCtfEvalParams(
		src.inv_s_angpix,
		src.K1_Axx,
		src.K1_2Axy,
		src.K1_Ayy,
		src.K2,
		src.gamma_const,
		src.K4,
		src.scale,
		src.dose);
}

// =========================================================================
// FP64 Complex & Interpolation Micro-Helpers
// =========================================================================

__device__ __forceinline__ int roundAwayFromZero(double x)
{
	// Exact match to RELION ROUND(x) = (((x) > 0) ? (int)((x) + 0.5) : (int)((x) - 0.5))
	return (x > 0.0) ? static_cast<int>(x + 0.5) : static_cast<int>(x - 0.5);
}

__device__ __forceinline__ cufftDoubleComplex ldgCpx(const cufftDoubleComplex *ptr)
{
	cufftDoubleComplex v;
	v.x = __ldg(&ptr->x);
	v.y = __ldg(&ptr->y);
	return v;
}

__device__ __forceinline__ cufftDoubleComplex linInterpCpx(
	double a, const cufftDoubleComplex &l, const cufftDoubleComplex &h)
{
	cufftDoubleComplex out;
	out.x = l.x + (h.x - l.x) * a;
	out.y = l.y + (h.y - l.y) * a;
	return out;
}

__device__ __forceinline__ cufftDoubleComplex subCpx(
	const cufftDoubleComplex &a, const cufftDoubleComplex &b)
{
	cufftDoubleComplex out;
	out.x = a.x - b.x;
	out.y = a.y - b.y;
	return out;
}

__device__ __forceinline__ cufftDoubleComplex mulCpx(
	const cufftDoubleComplex &a, const cufftDoubleComplex &b)
{
	cufftDoubleComplex out;
	out.x = a.x * b.x - a.y * b.y;
	out.y = a.x * b.y + a.y * b.x;
	return out;
}

__device__ __forceinline__ void shiftPhaseCpx(
	cufftDoubleComplex &val,
	double twopi_xshift,
	double twopi_yshift,
	int xi,
	int y)
{
	const double dotp = twopi_xshift * static_cast<double>(xi)
	                  + twopi_yshift * static_cast<double>(y);
	double sb, ca;
	sincos(dotp, &sb, &ca);
	const double nr = ca * val.x - sb * val.y;
	const double ni = ca * val.y + sb * val.x;
	val.x = nr;
	val.y = ni;
}

// =========================================================================
// Exact FP64 3D Trilinear Fourier Slice Sampling (Projector::project)
// =========================================================================

__device__ __forceinline__ bool sample3DTrilinearFP64(
	const cufftDoubleComplex * __restrict__ vol,
	double xp,
	double yp,
	double zp,
	int vol_xdim,
	int vol_ydim,
	int vol_zdim,
	int vol_start_y,
	int vol_start_z,
	cufftDoubleComplex &out_val)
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

	if (x0 < 0 || x1 >= vol_xdim || y0 < 0 || y1 >= vol_ydim || z0 < 0 || z1 >= vol_zdim)
		return false;

	const size_t xs = static_cast<size_t>(vol_xdim);
	const size_t ys = static_cast<size_t>(vol_ydim);
	const size_t z0y0 = (static_cast<size_t>(z0) * ys + static_cast<size_t>(y0)) * xs;
	const size_t z0y1 = (static_cast<size_t>(z0) * ys + static_cast<size_t>(y1)) * xs;
	const size_t z1y0 = (static_cast<size_t>(z1) * ys + static_cast<size_t>(y0)) * xs;
	const size_t z1y1 = (static_cast<size_t>(z1) * ys + static_cast<size_t>(y1)) * xs;

	const cufftDoubleComplex d000 = ldgCpx(&vol[z0y0 + static_cast<size_t>(x0)]);
	const cufftDoubleComplex d001 = ldgCpx(&vol[z0y0 + static_cast<size_t>(x1)]);
	const cufftDoubleComplex d010 = ldgCpx(&vol[z0y1 + static_cast<size_t>(x0)]);
	const cufftDoubleComplex d011 = ldgCpx(&vol[z0y1 + static_cast<size_t>(x1)]);
	const cufftDoubleComplex d100 = ldgCpx(&vol[z1y0 + static_cast<size_t>(x0)]);
	const cufftDoubleComplex d101 = ldgCpx(&vol[z1y0 + static_cast<size_t>(x1)]);
	const cufftDoubleComplex d110 = ldgCpx(&vol[z1y1 + static_cast<size_t>(x0)]);
	const cufftDoubleComplex d111 = ldgCpx(&vol[z1y1 + static_cast<size_t>(x1)]);

	const cufftDoubleComplex dx00 = linInterpCpx(fx, d000, d001);
	const cufftDoubleComplex dx01 = linInterpCpx(fx, d100, d101);
	const cufftDoubleComplex dx10 = linInterpCpx(fx, d010, d011);
	const cufftDoubleComplex dx11 = linInterpCpx(fx, d110, d111);
	const cufftDoubleComplex dxy0 = linInterpCpx(fy, dx00, dx10);
	const cufftDoubleComplex dxy1 = linInterpCpx(fy, dx01, dx11);
	out_val = linInterpCpx(fz, dxy0, dxy1);

	if (is_neg_x)
		out_val.y = -out_val.y;

	return true;
}

// =========================================================================
// Exact IEEE-754 FP64 Anisotropic Magnification + CTF + Even/Odd Zernike + MTF
// =========================================================================

__device__ __forceinline__ void applyAnisoMagFP64(
	double &fx,
	double &fy,
	double m00,
	double m01,
	double m10,
	double m11)
{
	const double xd = m00 * fx + m01 * fy;
	const double yd = m10 * fx + m11 * fy;
	fx = xd;
	fy = yd;
}

__device__ __forceinline__ void applyAnisoMagFromLutFP64(
	double &fx,
	double &fy,
	int og,
	const int *d_og_has_mag,
	const double *d_og_mag)
{
	if (d_og_has_mag != NULL && d_og_has_mag[og])
	{
		const double *M = &d_og_mag[static_cast<size_t>(og) * 4ULL];
		applyAnisoMagFP64(fx, fy, M[0], M[1], M[2], M[3]);
	}
}

__device__ __forceinline__ double evalCtfGammaFromFreqFP64(
	const CtfEvalParamsFP64 &p,
	double fx2,
	double fxfy,
	double fy2,
	double u4,
	double gamma_offset)
{
	return p.K1_Axx * fx2 + p.K1_2Axy * fxfy + p.K1_Ayy * fy2
	     + p.K2 * u4 + p.gamma_const + gamma_offset;
}

// Core exact IEEE-754 FP64 CTF evaluation from precomputed spatial frequencies.
// Supports hoisting (fx2, fxfy, fy2, u2, u4, gamma_offset, d0_cache) across particle loops.
__device__ __forceinline__ double evalCtfFromPrecomputedFreqFP64(
	const CtfEvalParamsFP64 &p,
	double fx2,
	double fxfy,
	double fy2,
	double u2,
	double u4,
	double gamma_offset,
	double &d0_cache,
	bool &d0_valid,
	unsigned int flags)
{
	const double gamma = evalCtfGammaFromFreqFP64(p, fx2, fxfy, fy2, u4, gamma_offset);

	double retval;
	if ((flags & CTF_FLAG_INTACT_FIRST_PEAK) && fabs(gamma) < (0.5 * kPi))
		retval = 1.0;
	else
		retval = -sin(gamma);

	if (flags & CTF_FLAG_DAMPING)
	{
		if (p.dose >= 0.0)
		{
			if (u2 > 0.0)
			{
				if (!d0_valid)
				{
					d0_cache = 0.245 * pow(u2, -0.8325) + 2.81;
					d0_valid = true;
				}
				retval *= exp(-0.5 * p.dose / d0_cache);
			}
		}
		else if (p.K4 != 0.0)
		{
			retval *= exp(p.K4 * u2);
		}
	}

	if (flags & CTF_FLAG_PHASE_FLIPPED)
		retval = fabs(retval);
	else if (flags & CTF_FLAG_ONLY_FLIP_PHASES)
		retval = (retval < 0.0) ? -1.0 : 1.0;

	if (flags & CTF_FLAG_APPLY_SCALE)
		retval *= p.scale;

	// Exact match to RELION SGN(x) = ((x >= 0) ? 1 : -1)
	if (fabs(retval) < 1e-8)
		retval = (retval >= 0.0) ? 1e-8 : -1e-8;

	// Premultiplied squaring happens after the 1e-8 floor clamp
	if (flags & CTF_FLAG_PREMULTIPLIED)
		retval *= retval;

	return retval;
}

// Per-pixel exact FP64 CTF with pre-hoisted magnification matrix and even-Zernike offset
__device__ __forceinline__ double evalCtf2DWithMagFP64(
	const CtfEvalParamsFP64 &p,
	int xi,
	int y_log,
	bool has_mag,
	double m00,
	double m01,
	double m10,
	double m11,
	double gamma_offset,
	unsigned int flags)
{
	double fx = static_cast<double>(xi) * p.inv_s_angpix;
	double fy = static_cast<double>(y_log) * p.inv_s_angpix;
	if (has_mag)
		applyAnisoMagFP64(fx, fy, m00, m01, m10, m11);

	const double fx2  = fx * fx;
	const double fxfy = fx * fy;
	const double fy2  = fy * fy;
	const double u2   = fx2 + fy2;
	const double u4   = u2 * u2;
	double d0_cache = 0.0;
	bool d0_valid = false;
	return evalCtfFromPrecomputedFreqFP64(
		p, fx2, fxfy, fy2, u2, u4, gamma_offset, d0_cache, d0_valid, flags);
}

// Per-pixel exact FP64 CTF reading aniso-mag and even-Zernike gammaOffset from optics LUTs
__device__ __forceinline__ double evalCtf2DFp64(
	const CtfEvalParamsFP64 &p,
	int xi,
	int y_log,
	int idx2d,
	int og,
	bool valid_og,
	const double * const *d_gamma_ptrs,
	const int *d_og_has_mag,
	const double *d_og_mag,
	unsigned int flags)
{
	double fx = static_cast<double>(xi) * p.inv_s_angpix;
	double fy = static_cast<double>(y_log) * p.inv_s_angpix;
	if (valid_og)
		applyAnisoMagFromLutFP64(fx, fy, og, d_og_has_mag, d_og_mag);

	double gamma_offset = 0.0;
	if (valid_og && d_gamma_ptrs != NULL)
	{
		const double *g_arr = d_gamma_ptrs[og];
		if (g_arr != NULL)
			gamma_offset = __ldg(&g_arr[idx2d]);
	}

	const double fx2  = fx * fx;
	const double fxfy = fx * fy;
	const double fy2  = fy * fy;
	const double u2   = fx2 + fy2;
	const double u4   = u2 * u2;
	double d0_cache = 0.0;
	bool d0_valid = false;
	return evalCtfFromPrecomputedFreqFP64(
		p, fx2, fxfy, fy2, u2, u4, gamma_offset, d0_cache, d0_valid, flags);
}

// Odd Zernike phase-correction LUT multiply (pre-conjugated or unconjugated per upload mode)
__device__ __forceinline__ void applyOddZernikeFP64(
	cufftDoubleComplex &val,
	int og,
	int idx2d,
	const cufftDoubleComplex * const *d_phase_ptrs)
{
	if (d_phase_ptrs != NULL)
	{
		const cufftDoubleComplex *corr_arr = d_phase_ptrs[og];
		if (corr_arr != NULL)
			val = mulCpx(val, ldgCpx(&corr_arr[idx2d]));
	}
}

// Direct MTF LUT multiply: val *= mtf[og][idx2d]
__device__ __forceinline__ void applyMtfFP64(
	cufftDoubleComplex &val,
	int og,
	int idx2d,
	const double * const *d_mtf_ptrs)
{
	if (d_mtf_ptrs != NULL)
	{
		const double *mtf_arr = d_mtf_ptrs[og];
		if (mtf_arr != NULL)
		{
			const double m = __ldg(&mtf_arr[idx2d]);
			val.x *= m;
			val.y *= m;
		}
	}
}

// Combined odd Zernike phase LUT + direct MTF LUT (used in prediction kernels)
__device__ __forceinline__ void applyOddZernikeAndMtfFP64(
	cufftDoubleComplex &val,
	int og,
	int idx2d,
	const cufftDoubleComplex * const *d_phase_ptrs,
	const double * const *d_mtf_ptrs)
{
	applyOddZernikeFP64(val, og, idx2d, d_phase_ptrs);
	applyMtfFP64(val, og, idx2d, d_mtf_ptrs);
}

// Multi-MTF ratio scaling:
//   multiply_by_mtf_over_avg == true  -> val = (val * mtf) / avg_mtf  (particle subtraction)
//   multiply_by_mtf_over_avg == false -> val *= (mtf > 0 ? avg_mtf / mtf : 1.0) (reconstruct)
__device__ __forceinline__ void applyMtfRatioFP64(
	cufftDoubleComplex &val,
	int og,
	int idx2d,
	const double * const *d_mtf_ptrs,
	const double *d_avg_mtf,
	bool multiply_by_mtf_over_avg)
{
	if (d_mtf_ptrs != NULL && d_avg_mtf != NULL)
	{
		const double *mtf_arr = d_mtf_ptrs[og];
		if (mtf_arr != NULL)
		{
			const double m = __ldg(&mtf_arr[idx2d]);
			const double am = __ldg(&d_avg_mtf[idx2d]);
			if (multiply_by_mtf_over_avg)
			{
				val.x = (val.x * m) / am;
				val.y = (val.y * m) / am;
			}
			else
			{
				const double scale_mtf = (m > 0.0) ? (am / m) : 1.0;
				val.x *= scale_mtf;
				val.y *= scale_mtf;
			}
		}
	}
}

// =========================================================================
// Host-Side Optics LUT Device Table Management (gamma, phase, mtf, mag)
// =========================================================================

struct CudaOpticsHostView
{
	const RFLOAT *gamma_offset = NULL;
	const Complex *phase_corr  = NULL;
	const RFLOAT *mtf_img      = NULL;
	int has_mag = 0;
	double m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
};

struct CudaOpticsLutTable
{
	std::vector<double *> d_gamma_vec;
	std::vector<cufftDoubleComplex *> d_phase_vec;
	std::vector<double *> d_mtf_vec;

	double **d_gamma_ptrs             = NULL;
	cufftDoubleComplex **d_phase_ptrs = NULL;
	double **d_mtf_ptrs               = NULL;
	double *d_avg_mtf                 = NULL;
	int *d_og_has_mag                 = NULL;
	double *d_og_mag                  = NULL;

	static bool uploadRealArray(const RFLOAT *src, size_t n, double **dst_ptr)
	{
		if (cudaMalloc(dst_ptr, n * sizeof(double)) != cudaSuccess)
			return false;
		if (sizeof(RFLOAT) == sizeof(double))
		{
			return cudaMemcpy(*dst_ptr, src, n * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;
		}
		std::vector<double> tmp(n);
		for (size_t k = 0; k < n; k++)
			tmp[k] = static_cast<double>(src[k]);
		return cudaMemcpy(*dst_ptr, tmp.data(), n * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess;
	}

	static bool uploadComplexArray(
		const Complex *src, size_t n, bool conjugate, cufftDoubleComplex **dst_ptr)
	{
		if (cudaMalloc(dst_ptr, n * sizeof(cufftDoubleComplex)) != cudaSuccess)
			return false;
		if (!conjugate && sizeof(Complex) == sizeof(cufftDoubleComplex))
		{
			return cudaMemcpy(*dst_ptr, src, n * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice) == cudaSuccess;
		}
		std::vector<cufftDoubleComplex> tmp(n);
		for (size_t k = 0; k < n; k++)
		{
			tmp[k].x = static_cast<double>(src[k].real);
			tmp[k].y = conjugate ? -static_cast<double>(src[k].imag) : static_cast<double>(src[k].imag);
		}
		return cudaMemcpy(*dst_ptr, tmp.data(), n * sizeof(cufftDoubleComplex), cudaMemcpyHostToDevice) == cudaSuccess;
	}

	void freeAll()
	{
		for (double *p : d_gamma_vec) if (p) cudaFree(p);
		d_gamma_vec.clear();
		for (cufftDoubleComplex *p : d_phase_vec) if (p) cudaFree(p);
		d_phase_vec.clear();
		for (double *p : d_mtf_vec) if (p) cudaFree(p);
		d_mtf_vec.clear();

		if (d_gamma_ptrs) { cudaFree(d_gamma_ptrs); d_gamma_ptrs = NULL; }
		if (d_phase_ptrs) { cudaFree(d_phase_ptrs); d_phase_ptrs = NULL; }
		if (d_mtf_ptrs)   { cudaFree(d_mtf_ptrs);   d_mtf_ptrs   = NULL; }
		if (d_avg_mtf)    { cudaFree(d_avg_mtf);    d_avg_mtf    = NULL; }
		if (d_og_has_mag) { cudaFree(d_og_has_mag); d_og_has_mag = NULL; }
		if (d_og_mag)     { cudaFree(d_og_mag);     d_og_mag     = NULL; }
		cudaGetLastError();
	}

	bool upload(
		const CudaOpticsHostView *views,
		int num_optics,
		size_t n2d,
		bool conjugate_phase,
		bool require_avg_mtf_for_mtf,
		const RFLOAT *avg_mtf,
		std::string &fail_reason)
	{
		freeAll();
		if (views == NULL || num_optics <= 0)
			return true;

		const size_t n_og = static_cast<size_t>(num_optics);
		bool any_gamma = false;
		bool any_phase = false;
		bool any_mtf = false;
		std::vector<int> h_has_mag(n_og, 0);
		std::vector<double> h_mag(n_og * 4ULL, 0.0);

		for (int og = 0; og < num_optics; og++)
		{
			if (views[og].gamma_offset != NULL) any_gamma = true;
			if (views[og].phase_corr != NULL)   any_phase = true;
			if (views[og].mtf_img != NULL)      any_mtf = true;
			h_has_mag[og] = views[og].has_mag;
			h_mag[static_cast<size_t>(og) * 4ULL + 0] = views[og].m00;
			h_mag[static_cast<size_t>(og) * 4ULL + 1] = views[og].m01;
			h_mag[static_cast<size_t>(og) * 4ULL + 2] = views[og].m10;
			h_mag[static_cast<size_t>(og) * 4ULL + 3] = views[og].m11;
		}

		if (cudaMalloc(&d_og_has_mag, n_og * sizeof(int)) != cudaSuccess ||
		    cudaMalloc(&d_og_mag, h_mag.size() * sizeof(double)) != cudaSuccess ||
		    cudaMemcpy(d_og_has_mag, h_has_mag.data(), n_og * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
		    cudaMemcpy(d_og_mag, h_mag.data(), h_mag.size() * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess)
		{
			fail_reason = "optics mag matrix upload failed";
			freeAll();
			return false;
		}

		if (any_gamma)
		{
			d_gamma_vec.assign(n_og, NULL);
			for (int og = 0; og < num_optics; og++)
			{
				if (views[og].gamma_offset != NULL &&
				    !uploadRealArray(views[og].gamma_offset, n2d, &d_gamma_vec[og]))
				{
					fail_reason = "gammaOffset LUT upload failed";
					freeAll();
					return false;
				}
			}
			if (cudaMalloc(&d_gamma_ptrs, n_og * sizeof(double *)) != cudaSuccess ||
			    cudaMemcpy(d_gamma_ptrs, d_gamma_vec.data(), n_og * sizeof(double *), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "gammaOffset pointer table upload failed";
				freeAll();
				return false;
			}
		}

		if (any_phase)
		{
			d_phase_vec.assign(n_og, NULL);
			for (int og = 0; og < num_optics; og++)
			{
				if (views[og].phase_corr != NULL &&
				    !uploadComplexArray(views[og].phase_corr, n2d, conjugate_phase, &d_phase_vec[og]))
				{
					fail_reason = "phaseCorr LUT upload failed";
					freeAll();
					return false;
				}
			}
			if (cudaMalloc(&d_phase_ptrs, n_og * sizeof(cufftDoubleComplex *)) != cudaSuccess ||
			    cudaMemcpy(d_phase_ptrs, d_phase_vec.data(), n_og * sizeof(cufftDoubleComplex *), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "phaseCorr pointer table upload failed";
				freeAll();
				return false;
			}
		}

		const bool do_mtf = any_mtf && (!require_avg_mtf_for_mtf || avg_mtf != NULL);
		if (do_mtf)
		{
			if (avg_mtf != NULL && !uploadRealArray(avg_mtf, n2d, &d_avg_mtf))
			{
				fail_reason = "avgMtf LUT upload failed";
				freeAll();
				return false;
			}
			d_mtf_vec.assign(n_og, NULL);
			for (int og = 0; og < num_optics; og++)
			{
				if (views[og].mtf_img != NULL &&
				    !uploadRealArray(views[og].mtf_img, n2d, &d_mtf_vec[og]))
				{
					fail_reason = "mtf LUT upload failed";
					freeAll();
					return false;
				}
			}
			if (cudaMalloc(&d_mtf_ptrs, n_og * sizeof(double *)) != cudaSuccess ||
			    cudaMemcpy(d_mtf_ptrs, d_mtf_vec.data(), n_og * sizeof(double *), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				fail_reason = "mtf pointer table upload failed";
				freeAll();
				return false;
			}
		}

		if (cudaStreamSynchronize(0) != cudaSuccess)
		{
			fail_reason = "optics LUT stream synchronization failed";
			freeAll();
			return false;
		}

		return true;
	}
};

} // namespace cuda_optics

#endif // CUDA_CTF_OPTICS_CUH_
