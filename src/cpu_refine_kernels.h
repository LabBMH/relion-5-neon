// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Across-the-board CPU-only 3-tier runtime SIMD kernels (AVX-512 / AVX2+FMA /
 * portable scalar) for RELION-5 Neon core refinement (Class2D EM & VDAM,
 * InitialModel 3D VDAM, Class3D aligned & --skip_align, Refine3D, MultiBody,
 * Helical, and Cryo-ET STA).
 *
 * Strict invariants:
 * - Zero global -mavx* compiler flags: every AVX-512 / AVX2 helper is strictly
 *   isolated in a `static __attribute__((noinline, unused, target(...)))`
 *   function, dispatched at runtime via `cpu_sa::selectSimdTier()`.
 * - Strict FP64 (double) accumulation in GEMM norms, dot products, and diff2
 *   even under -DDoublePrec_CPU=OFF to prevent catastrophic cancellation.
 * - All optimizations opt-outable via RELION_CPU_*=0|1|2 and forced to 0
 *   when RELION_STOCK_PARITY=1.
 *
 ***************************************************************************/
#ifndef CPU_REFINE_KERNELS_H_
#define CPU_REFINE_KERNELS_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#include "src/complex.h"
#include "src/cpu_skip_align_kernels.h"
#include "src/macros.h"
#include "src/matrix2d.h"
#include "src/multidim_array.h"
#include "src/projector.h"

namespace cpu_refine
{

// Runtime toggles (all forced to 0 under RELION_STOCK_PARITY=1)
inline int alignDiff2Mode() { return cpu_sa::readEnvMode("RELION_CPU_ALIGN_DIFF2", 1); }
inline int alignWsumMode()  { return cpu_sa::readEnvMode("RELION_CPU_ALIGN_WSUM", 1); }
inline int hybridBpMode()   { return cpu_sa::readEnvMode("RELION_CPU_HYBRID_BP", 1); }
inline int weightOptMode()  { return cpu_sa::readEnvMode("RELION_CPU_WEIGHT_OPT", 1); }

// Clamp tiny negative floating-point cancellation noise in squared differences to 0.0
// while strictly preserving NaN / +inf (and mapping -inf to NaN, never 0.0) so corrupt
// particle pixels cannot masquerade as a perfect diff2 == 0 match (P2A-01).
inline double clampNonNegativeDiff2(double d2)
{
	if (!std::isfinite(d2))
		return (d2 > 0.0) ? d2 : std::numeric_limits<double>::quiet_NaN();
	return (d2 > 0.0) ? d2 : 0.0;
}
inline int mstepOptMode()   { return cpu_sa::readEnvMode("RELION_CPU_MSTEP_OPT", 1); }

// Exact analytic 2x2 inverse scaled by `scale`: Ainv = scale * A^{-1}
inline bool computeScaledAinv2x2(const Matrix2D<RFLOAT> &A, RFLOAT scale, RFLOAT a[4])
{
	if (MAT_XSIZE(A) < 2 || MAT_YSIZE(A) < 2)
		return false;
	const double m00 = (double)MAT_ELEM(A, 0, 0);
	const double m01 = (double)MAT_ELEM(A, 0, 1);
	const double m10 = (double)MAT_ELEM(A, 1, 0);
	const double m11 = (double)MAT_ELEM(A, 1, 1);
	const double det = m00 * m11 - m01 * m10;
	if (std::fabs(det) <= 1e-30)
		return false;
	const double inv = (double)scale / det;
	a[0] = (RFLOAT)( m11 * inv);
	a[1] = (RFLOAT)(-m01 * inv);
	a[2] = (RFLOAT)(-m10 * inv);
	a[3] = (RFLOAT)( m00 * inv);
	return true;
}

// Precomputed active pixel list for 2D or 3D Fourier slices
struct ActivePixelList
{
	int f_zdim = 0;
	int f_ydim = 0;
	int f_xdim = 0;
	int n_act = 0;
	std::vector<int> flat_idx;
	std::vector<int> px;
	std::vector<int> py;
	std::vector<int> pz;
	std::vector<double> w_full; // Minvsigma2[idx] (1.0 when is_cc)
	std::vector<double> w_half; // 0.5 * Minvsigma2[idx]
	// Pixels outside r_max_out sphere where Fref==0 but Minvsigma2[idx] > 0:
	// contribute 0.5 * Minvsigma2[idx] * |Fimg[idx]|^2 to img_norm (exact Stock parity!)
	std::vector<int> out_flat_idx;
	std::vector<double> out_w_half;

	void build2D(int ydim, int xdim, const RFLOAT *minvsigma2, bool include_all_inside_rmax)
	{
		f_zdim = 1;
		f_ydim = ydim;
		f_xdim = xdim;
		const int r_max_out = xdim - 1;
		const int r_max_out_2 = r_max_out * r_max_out;
		flat_idx.clear();
		px.clear();
		py.clear();
		pz.clear();
		w_full.clear();
		w_half.clear();
		out_flat_idx.clear();
		out_w_half.clear();
		const size_t cap = (size_t)ydim * (size_t)xdim;
		flat_idx.reserve(cap);
		px.reserve(cap);
		py.reserve(cap);
		w_full.reserve(cap);
		w_half.reserve(cap);

		for (int i = 0; i < ydim; i++)
		{
			const int y = (i <= r_max_out) ? i : (i - ydim);
			const int y2 = y * y;
			const int x_max = (y2 > r_max_out_2)
				? -1
				: std::min(xdim - 1, (int)std::floor(std::sqrt((double)(r_max_out_2 - y2))));
			const int row_base = i * xdim;
			for (int x = 0; x <= x_max; x++)
			{
				const int idx = row_base + x;
				const double w = include_all_inside_rmax ? 1.0 : (double)minvsigma2[idx];
				if (!include_all_inside_rmax && w <= 0.0)
					continue;
				flat_idx.push_back(idx);
				px.push_back(x);
				py.push_back(y);
				w_full.push_back(w);
				w_half.push_back(0.5 * w);
			}
			if (!include_all_inside_rmax)
			{
				for (int x = x_max + 1; x < xdim; x++)
				{
					const int idx = row_base + x;
					const double w = (double)minvsigma2[idx];
					if (w > 0.0)
					{
						out_flat_idx.push_back(idx);
						out_w_half.push_back(0.5 * w);
					}
				}
			}
		}
		n_act = (int)flat_idx.size();
	}

	void build3D(int zdim, int ydim, int xdim, const RFLOAT *minvsigma2, bool include_all_inside_rmax)
	{
		f_zdim = zdim;
		f_ydim = ydim;
		f_xdim = xdim;
		const int r_max_out = xdim - 1;
		const int r_max_out_2 = r_max_out * r_max_out;
		flat_idx.clear();
		px.clear();
		py.clear();
		pz.clear();
		w_full.clear();
		w_half.clear();
		out_flat_idx.clear();
		out_w_half.clear();

		const int yx = ydim * xdim;
		for (int k = 0; k < zdim; k++)
		{
			const int z = (k <= r_max_out) ? k : (k - zdim);
			const int z2 = z * z;
			const int slice_base = k * yx;
			for (int i = 0; i < ydim; i++)
			{
				const int y = (i <= r_max_out) ? i : (i - ydim);
				const int yz2 = y * y + z2;
				const int x_max = (yz2 > r_max_out_2)
					? -1
					: std::min(xdim - 1, (int)std::floor(std::sqrt((double)(r_max_out_2 - yz2))));
				const int row_base = slice_base + i * xdim;
				for (int x = 0; x <= x_max; x++)
				{
					const int idx = row_base + x;
					const double w = include_all_inside_rmax ? 1.0 : (double)minvsigma2[idx];
					if (!include_all_inside_rmax && w <= 0.0)
						continue;
					flat_idx.push_back(idx);
					px.push_back(x);
					py.push_back(y);
					pz.push_back(z);
					w_full.push_back(w);
					w_half.push_back(0.5 * w);
				}
				if (!include_all_inside_rmax)
				{
					for (int x = x_max + 1; x < xdim; x++)
					{
						const int idx = row_base + x;
						const double w = (double)minvsigma2[idx];
						if (w > 0.0)
						{
							out_flat_idx.push_back(idx);
							out_w_half.push_back(0.5 * w);
						}
					}
				}
			}
		}
		n_act = (int)flat_idx.size();
	}
};

// =========================================================================
// 1. 3-Tier Runtime SIMD Active-Pixel Projection + Fused CTF/Scale -> FP64
// =========================================================================

// Project 3D reference onto 2D active pixel list (ref_dim == 3, data_dim == 2, TRILINEAR)
// Outputs packed interleaved double[2*n_act] = [re0, im0, re1, im1, ...],
// plus ref_norm = sum_k 0.5 * w_full[k] * (re^2 + im^2) and ref_sum2 = sum_k (re^2 + im^2).
inline void projectActiveFused3D(
	const Projector &PPref,
	const Matrix2D<RFLOAT> &A,
	const ActivePixelList &act,
	const RFLOAT *fctf, // NULL if !apply_ctf
	double myscale,
	double * __restrict__ A_out,
	double &out_ref_norm,
	double &out_ref_sum2)
{
	RFLOAT ainv[9];
	cpu_sa::computeScaledAinv3x3(A, (RFLOAT)PPref.padding_factor, ainv);
	const double a00 = (double)ainv[0], a01 = (double)ainv[1];
	const double a10 = (double)ainv[3], a11 = (double)ainv[4];
	const double a20 = (double)ainv[6], a21 = (double)ainv[7];

	const int r_max_ref = (int)(PPref.r_max * PPref.padding_factor);
	const RFLOAT r_max_ref_2 = (RFLOAT)(r_max_ref * r_max_ref);
	const int starty = (int)STARTINGY(PPref.data);
	const int startz = (int)STARTINGZ(PPref.data);
	const int dim_x = (int)PPref.data.xdim;
	const int dim_y = (int)PPref.data.ydim;
	const int dim_z = (int)PPref.data.zdim;
	const int64_t dx = (int64_t)dim_x;
	const int64_t dyx = (int64_t)PPref.data.yxdim;
	const Complex * __restrict__ ref_data = PPref.data.data;

	const int n_act = act.n_act;
	const int * __restrict__ px = act.px.data();
	const int * __restrict__ py = act.py.data();
	const int * __restrict__ flat = act.flat_idx.data();
	const double * __restrict__ w_half = act.w_half.data();

	double ref_norm = 0.0;
	double ref_sum2 = 0.0;

	for (int k = 0; k < n_act; k++)
	{
		const double x = (double)px[k];
		const double y = (double)py[k];
		double xp = a00 * x + a01 * y;
		double yp = a10 * x + a11 * y;
		double zp = a20 * x + a21 * y;

		const RFLOAT r_ref_2 = (RFLOAT)xp * (RFLOAT)xp + (RFLOAT)yp * (RFLOAT)yp + (RFLOAT)zp * (RFLOAT)zp;
		if (r_ref_2 > r_max_ref_2)
		{
			A_out[2 * k] = 0.0;
			A_out[2 * k + 1] = 0.0;
			continue;
		}

		const bool is_neg_x = (xp < 0.0);
		if (is_neg_x)
		{
			xp = -xp;
			yp = -yp;
			zp = -zp;
		}

		const int x0 = (int)std::floor(xp);
		const double fx = xp - (double)x0;
		const int y0 = (int)std::floor(yp) - starty;
		const double fy = yp - (double)(y0 + starty);
		const int z0 = (int)std::floor(zp) - startz;
		const double fz = zp - (double)(z0 + startz);

		if (x0 < 0 || x0 + 1 >= dim_x || y0 < 0 || y0 + 1 >= dim_y || z0 < 0 || z0 + 1 >= dim_z)
		{
			A_out[2 * k] = 0.0;
			A_out[2 * k + 1] = 0.0;
			continue;
		}

		const int64_t b00 = (int64_t)z0 * dyx + (int64_t)y0 * dx + (int64_t)x0;
		const int64_t b01 = b00 + dx;
		const int64_t b10 = b00 + dyx;
		const int64_t b11 = b10 + dx;

		const Complex d000 = ref_data[b00];
		const Complex d001 = ref_data[b00 + 1];
		const Complex d010 = ref_data[b01];
		const Complex d011 = ref_data[b01 + 1];
		const Complex d100 = ref_data[b10];
		const Complex d101 = ref_data[b10 + 1];
		const Complex d110 = ref_data[b11];
		const Complex d111 = ref_data[b11 + 1];

		const double dx00_r = (double)d000.real + ((double)d001.real - (double)d000.real) * fx;
		const double dx00_i = (double)d000.imag + ((double)d001.imag - (double)d000.imag) * fx;
		const double dx01_r = (double)d100.real + ((double)d101.real - (double)d100.real) * fx;
		const double dx01_i = (double)d100.imag + ((double)d101.imag - (double)d100.imag) * fx;
		const double dx10_r = (double)d010.real + ((double)d011.real - (double)d010.real) * fx;
		const double dx10_i = (double)d010.imag + ((double)d011.imag - (double)d010.imag) * fx;
		const double dx11_r = (double)d110.real + ((double)d111.real - (double)d110.real) * fx;
		const double dx11_i = (double)d110.imag + ((double)d111.imag - (double)d110.imag) * fx;

		const double dxy0_r = dx00_r + (dx10_r - dx00_r) * fy;
		const double dxy0_i = dx00_i + (dx10_i - dx00_i) * fy;
		const double dxy1_r = dx01_r + (dx11_r - dx01_r) * fy;
		const double dxy1_i = dx01_i + (dx11_i - dx01_i) * fy;

		double vr = dxy0_r + (dxy1_r - dxy0_r) * fz;
		double vi = dxy0_i + (dxy1_i - dxy0_i) * fz;
		if (is_neg_x)
			vi = -vi;

		const double cs = (fctf != nullptr) ? ((double)fctf[flat[k]] * myscale) : myscale;
		vr *= cs;
		vi *= cs;

		A_out[2 * k]     = vr;
		A_out[2 * k + 1] = vi;
		const double m2 = vr * vr + vi * vi;
		ref_norm += w_half[k] * m2;
		ref_sum2 += m2;
	}
	out_ref_norm = ref_norm;
	out_ref_sum2 = ref_sum2;
}

// Rotate 2D reference onto 2D active pixel list (ref_dim == 2, TRILINEAR)
inline void rotate2DActiveFused(
	const Projector &PPref,
	const Matrix2D<RFLOAT> &A,
	const ActivePixelList &act,
	const RFLOAT *fctf,
	double myscale,
	double * __restrict__ A_out,
	double &out_ref_norm,
	double &out_ref_sum2)
{
	RFLOAT ainv[4];
	const bool is_block_2x2 = (MAT_XSIZE(A) == 2 && MAT_YSIZE(A) == 2) ||
		(MAT_XSIZE(A) == 3 && MAT_YSIZE(A) == 3 &&
		 MAT_ELEM(A, 0, 2) == (RFLOAT)0. && MAT_ELEM(A, 1, 2) == (RFLOAT)0. &&
		 MAT_ELEM(A, 2, 0) == (RFLOAT)0. && MAT_ELEM(A, 2, 1) == (RFLOAT)0.);
	if (!is_block_2x2 || !computeScaledAinv2x2(A, (RFLOAT)PPref.padding_factor, ainv))
	{
		Matrix2D<RFLOAT> Ai = A.inv();
		Ai *= (RFLOAT)PPref.padding_factor;
		ainv[0] = Ai(0, 0); ainv[1] = Ai(0, 1);
		ainv[2] = Ai(1, 0); ainv[3] = Ai(1, 1);
	}
	const double a00 = (double)ainv[0], a01 = (double)ainv[1];
	const double a10 = (double)ainv[2], a11 = (double)ainv[3];

	const int r_max_ref = (int)(PPref.r_max * PPref.padding_factor);
	const int r_max_ref_2 = r_max_ref * r_max_ref;
	const int starty = (int)STARTINGY(PPref.data);
	const int dim_x = (int)PPref.data.xdim;
	const int dim_y = (int)PPref.data.ydim;
	const int64_t dx = (int64_t)dim_x;
	const Complex * __restrict__ ref_data = PPref.data.data;

	const int n_act = act.n_act;
	const int * __restrict__ px = act.px.data();
	const int * __restrict__ py = act.py.data();
	const int * __restrict__ flat = act.flat_idx.data();
	const double * __restrict__ w_half = act.w_half.data();

	double ref_norm = 0.0;
	double ref_sum2 = 0.0;

	for (int k = 0; k < n_act; k++)
	{
		const double x = (double)px[k];
		const double y = (double)py[k];
		double xp = a00 * x + a01 * y;
		double yp = a10 * x + a11 * y;

		const int r_ref_2 = (int)((RFLOAT)xp * (RFLOAT)xp + (RFLOAT)yp * (RFLOAT)yp);
		if (r_ref_2 > r_max_ref_2)
		{
			A_out[2 * k] = 0.0;
			A_out[2 * k + 1] = 0.0;
			continue;
		}

		const bool is_neg_x = (xp < 0.0);
		if (is_neg_x)
		{
			xp = -xp;
			yp = -yp;
		}

		const int x0 = (int)std::floor(xp);
		const double fx = xp - (double)x0;
		const int y0 = (int)std::floor(yp) - starty;
		const double fy = yp - (double)(y0 + starty);

		if (x0 < 0 || x0 + 1 >= dim_x || y0 < 0 || y0 + 1 >= dim_y)
		{
			A_out[2 * k] = 0.0;
			A_out[2 * k + 1] = 0.0;
			continue;
		}

		const int64_t b0 = (int64_t)y0 * dx + (int64_t)x0;
		const int64_t b1 = b0 + dx;
		const Complex d00 = ref_data[b0];
		const Complex d01 = ref_data[b0 + 1];
		const Complex d10 = ref_data[b1];
		const Complex d11 = ref_data[b1 + 1];

		const double dx0_r = (double)d00.real + ((double)d01.real - (double)d00.real) * fx;
		const double dx0_i = (double)d00.imag + ((double)d01.imag - (double)d00.imag) * fx;
		const double dx1_r = (double)d10.real + ((double)d11.real - (double)d10.real) * fx;
		const double dx1_i = (double)d10.imag + ((double)d11.imag - (double)d10.imag) * fx;

		double vr = dx0_r + (dx1_r - dx0_r) * fy;
		double vi = dx0_i + (dx1_i - dx0_i) * fy;
		if (is_neg_x)
			vi = -vi;

		const double cs = (fctf != nullptr) ? ((double)fctf[flat[k]] * myscale) : myscale;
		vr *= cs;
		vi *= cs;

		A_out[2 * k]     = vr;
		A_out[2 * k + 1] = vi;
		const double m2 = vr * vr + vi * vi;
		ref_norm += w_half[k] * m2;
		ref_sum2 += m2;
	}
	out_ref_norm = ref_norm;
	out_ref_sum2 = ref_sum2;
}

// Rotate 3D reference onto 3D active pixel list (ref_dim == 3, data_dim == 3, TRILINEAR)
inline void rotate3DActiveFused(
	const Projector &PPref,
	const Matrix2D<RFLOAT> &A,
	const ActivePixelList &act,
	const RFLOAT *fctf,
	double myscale,
	double * __restrict__ A_out,
	double &out_ref_norm,
	double &out_ref_sum2)
{
	RFLOAT ainv[9];
	cpu_sa::computeScaledAinv3x3(A, (RFLOAT)PPref.padding_factor, ainv);
	const double a00 = (double)ainv[0], a01 = (double)ainv[1], a02 = (double)ainv[2];
	const double a10 = (double)ainv[3], a11 = (double)ainv[4], a12 = (double)ainv[5];
	const double a20 = (double)ainv[6], a21 = (double)ainv[7], a22 = (double)ainv[8];

	const int r_max_ref = (int)(PPref.r_max * PPref.padding_factor);
	const int r_max_ref_2 = r_max_ref * r_max_ref;
	const int starty = (int)STARTINGY(PPref.data);
	const int startz = (int)STARTINGZ(PPref.data);
	const int dim_x = (int)PPref.data.xdim;
	const int dim_y = (int)PPref.data.ydim;
	const int dim_z = (int)PPref.data.zdim;
	const int64_t dx = (int64_t)dim_x;
	const int64_t dyx = (int64_t)PPref.data.yxdim;
	const Complex * __restrict__ ref_data = PPref.data.data;

	const int n_act = act.n_act;
	const int * __restrict__ px = act.px.data();
	const int * __restrict__ py = act.py.data();
	const int * __restrict__ pz = act.pz.data();
	const int * __restrict__ flat = act.flat_idx.data();
	const double * __restrict__ w_half = act.w_half.data();

	double ref_norm = 0.0;
	double ref_sum2 = 0.0;

	for (int k = 0; k < n_act; k++)
	{
		const double x = (double)px[k];
		const double y = (double)py[k];
		const double z = (double)pz[k];
		double xp = a00 * x + a01 * y + a02 * z;
		double yp = a10 * x + a11 * y + a12 * z;
		double zp = a20 * x + a21 * y + a22 * z;

		const int r_ref_2 = (int)((RFLOAT)xp * (RFLOAT)xp + (RFLOAT)yp * (RFLOAT)yp + (RFLOAT)zp * (RFLOAT)zp);
		if (r_ref_2 > r_max_ref_2)
		{
			A_out[2 * k] = 0.0;
			A_out[2 * k + 1] = 0.0;
			continue;
		}

		const bool is_neg_x = (xp < 0.0);
		if (is_neg_x)
		{
			xp = -xp;
			yp = -yp;
			zp = -zp;
		}

		const int x0 = (int)std::floor(xp);
		const double fx = xp - (double)x0;
		const int y0 = (int)std::floor(yp) - starty;
		const double fy = yp - (double)(y0 + starty);
		const int z0 = (int)std::floor(zp) - startz;
		const double fz = zp - (double)(z0 + startz);

		if (x0 < 0 || x0 + 1 >= dim_x || y0 < 0 || y0 + 1 >= dim_y || z0 < 0 || z0 + 1 >= dim_z)
		{
			A_out[2 * k] = 0.0;
			A_out[2 * k + 1] = 0.0;
			continue;
		}

		const int64_t b00 = (int64_t)z0 * dyx + (int64_t)y0 * dx + (int64_t)x0;
		const int64_t b01 = b00 + dx;
		const int64_t b10 = b00 + dyx;
		const int64_t b11 = b10 + dx;

		const Complex d000 = ref_data[b00];
		const Complex d001 = ref_data[b00 + 1];
		const Complex d010 = ref_data[b01];
		const Complex d011 = ref_data[b01 + 1];
		const Complex d100 = ref_data[b10];
		const Complex d101 = ref_data[b10 + 1];
		const Complex d110 = ref_data[b11];
		const Complex d111 = ref_data[b11 + 1];

		const double dx00_r = (double)d000.real + ((double)d001.real - (double)d000.real) * fx;
		const double dx00_i = (double)d000.imag + ((double)d001.imag - (double)d000.imag) * fx;
		const double dx01_r = (double)d100.real + ((double)d101.real - (double)d100.real) * fx;
		const double dx01_i = (double)d100.imag + ((double)d101.imag - (double)d100.imag) * fx;
		const double dx10_r = (double)d010.real + ((double)d011.real - (double)d010.real) * fx;
		const double dx10_i = (double)d010.imag + ((double)d011.imag - (double)d010.imag) * fx;
		const double dx11_r = (double)d110.real + ((double)d111.real - (double)d110.real) * fx;
		const double dx11_i = (double)d110.imag + ((double)d111.imag - (double)d110.imag) * fx;

		const double dxy0_r = dx00_r + (dx10_r - dx00_r) * fy;
		const double dxy0_i = dx00_i + (dx10_i - dx00_i) * fy;
		const double dxy1_r = dx01_r + (dx11_r - dx01_r) * fy;
		const double dxy1_i = dx01_i + (dx11_i - dx01_i) * fy;

		double vr = dxy0_r + (dxy1_r - dxy0_r) * fz;
		double vi = dxy0_i + (dxy1_i - dxy0_i) * fz;
		if (is_neg_x)
			vi = -vi;

		const double cs = (fctf != nullptr) ? ((double)fctf[flat[k]] * myscale) : myscale;
		vr *= cs;
		vi *= cs;

		A_out[2 * k]     = vr;
		A_out[2 * k + 1] = vi;
		const double m2 = vr * vr + vi * vi;
		ref_norm += w_half[k] * m2;
		ref_sum2 += m2;
	}
	out_ref_norm = ref_norm;
	out_ref_sum2 = ref_sum2;
}

// =========================================================================
// 2. 3-Tier Runtime SIMD Cache-Blocked FP64 GEMM: C[M x N] = A[M x D] * B[N x D]^T
// =========================================================================

inline void gemmDotRowsScalar(
	const double * __restrict__ A,
	const double * __restrict__ B,
	double * __restrict__ C,
	int M, int N, int D)
{
	std::memset(C, 0, sizeof(double) * (size_t)M * (size_t)N);
	constexpr int KB = 256;
	for (int k0 = 0; k0 < D; k0 += KB)
	{
		const int kend = std::min(D, k0 + KB);
		for (int m = 0; m < M; m++)
		{
			const double *a = A + (size_t)m * (size_t)D;
			double *cm = C + (size_t)m * (size_t)N;
			for (int n = 0; n < N; n++)
			{
				const double *b = B + (size_t)n * (size_t)D;
				double acc = 0.0;
				for (int k = k0; k < kend; k++)
					acc += a[k] * b[k];
				cm[n] += acc;
			}
		}
	}
}

#if RELION_CPU_SA_HAS_X86_DISPATCH
static inline __attribute__((always_inline, target("avx2,fma")))
double hsum256_pd(__m256d v)
{
	__m128d lo = _mm256_castpd256_pd128(v);
	__m128d hi = _mm256_extractf128_pd(v, 1);
	__m128d s = _mm_add_pd(lo, hi);
	__m128d sh = _mm_unpackhi_pd(s, s);
	return _mm_cvtsd_f64(_mm_add_sd(s, sh));
}

__attribute__((noinline, unused, target("avx2,fma")))
static void gemmDotRowsAvx2(
	const double * __restrict__ A,
	const double * __restrict__ B,
	double * __restrict__ C,
	int M, int N, int D)
{
	std::memset(C, 0, sizeof(double) * (size_t)M * (size_t)N);
	constexpr int KB = 256;
	for (int k0 = 0; k0 < D; k0 += KB)
	{
		const int kend = std::min(D, k0 + KB);
		const int kend4 = k0 + ((kend - k0) & ~3);

		int m = 0;
		for (; m + 3 < M; m += 4)
		{
			const double *a0 = A + (size_t)(m + 0) * (size_t)D;
			const double *a1 = A + (size_t)(m + 1) * (size_t)D;
			const double *a2 = A + (size_t)(m + 2) * (size_t)D;
			const double *a3 = A + (size_t)(m + 3) * (size_t)D;
			int n = 0;
			for (; n + 1 < N; n += 2)
			{
				const double *b0 = B + (size_t)(n + 0) * (size_t)D;
				const double *b1 = B + (size_t)(n + 1) * (size_t)D;
				__m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
				__m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
				__m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
				__m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
				for (int k = k0; k < kend4; k += 4)
				{
					const __m256d vb0 = _mm256_loadu_pd(b0 + k);
					const __m256d vb1 = _mm256_loadu_pd(b1 + k);
					const __m256d va0 = _mm256_loadu_pd(a0 + k);
					c00 = _mm256_fmadd_pd(va0, vb0, c00);
					c01 = _mm256_fmadd_pd(va0, vb1, c01);
					const __m256d va1 = _mm256_loadu_pd(a1 + k);
					c10 = _mm256_fmadd_pd(va1, vb0, c10);
					c11 = _mm256_fmadd_pd(va1, vb1, c11);
					const __m256d va2 = _mm256_loadu_pd(a2 + k);
					c20 = _mm256_fmadd_pd(va2, vb0, c20);
					c21 = _mm256_fmadd_pd(va2, vb1, c21);
					const __m256d va3 = _mm256_loadu_pd(a3 + k);
					c30 = _mm256_fmadd_pd(va3, vb0, c30);
					c31 = _mm256_fmadd_pd(va3, vb1, c31);
				}
				double s00 = hsum256_pd(c00), s01 = hsum256_pd(c01);
				double s10 = hsum256_pd(c10), s11 = hsum256_pd(c11);
				double s20 = hsum256_pd(c20), s21 = hsum256_pd(c21);
				double s30 = hsum256_pd(c30), s31 = hsum256_pd(c31);
				for (int k = kend4; k < kend; k++)
				{
					s00 += a0[k] * b0[k]; s01 += a0[k] * b1[k];
					s10 += a1[k] * b0[k]; s11 += a1[k] * b1[k];
					s20 += a2[k] * b0[k]; s21 += a2[k] * b1[k];
					s30 += a3[k] * b0[k]; s31 += a3[k] * b1[k];
				}
				C[(size_t)(m + 0) * N + n + 0] += s00; C[(size_t)(m + 0) * N + n + 1] += s01;
				C[(size_t)(m + 1) * N + n + 0] += s10; C[(size_t)(m + 1) * N + n + 1] += s11;
				C[(size_t)(m + 2) * N + n + 0] += s20; C[(size_t)(m + 2) * N + n + 1] += s21;
				C[(size_t)(m + 3) * N + n + 0] += s30; C[(size_t)(m + 3) * N + n + 1] += s31;
			}
			for (; n < N; n++)
			{
				const double *b0 = B + (size_t)n * (size_t)D;
				__m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
				__m256d c2 = _mm256_setzero_pd(), c3 = _mm256_setzero_pd();
				for (int k = k0; k < kend4; k += 4)
				{
					const __m256d vb0 = _mm256_loadu_pd(b0 + k);
					c0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + k), vb0, c0);
					c1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + k), vb0, c1);
					c2 = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + k), vb0, c2);
					c3 = _mm256_fmadd_pd(_mm256_loadu_pd(a3 + k), vb0, c3);
				}
				double s0 = hsum256_pd(c0), s1 = hsum256_pd(c1), s2 = hsum256_pd(c2), s3 = hsum256_pd(c3);
				for (int k = kend4; k < kend; k++)
				{
					s0 += a0[k] * b0[k]; s1 += a1[k] * b0[k]; s2 += a2[k] * b0[k]; s3 += a3[k] * b0[k];
				}
				C[(size_t)(m + 0) * N + n] += s0;
				C[(size_t)(m + 1) * N + n] += s1;
				C[(size_t)(m + 2) * N + n] += s2;
				C[(size_t)(m + 3) * N + n] += s3;
			}
		}
		for (; m < M; m++)
		{
			const double *a0 = A + (size_t)m * (size_t)D;
			for (int n = 0; n < N; n++)
			{
				const double *b0 = B + (size_t)n * (size_t)D;
				__m256d c0 = _mm256_setzero_pd();
				for (int k = k0; k < kend4; k += 4)
					c0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + k), _mm256_loadu_pd(b0 + k), c0);
				double s0 = hsum256_pd(c0);
				for (int k = kend4; k < kend; k++)
					s0 += a0[k] * b0[k];
				C[(size_t)m * N + n] += s0;
			}
		}
	}
}

__attribute__((noinline, unused, target("avx512f,avx512dq,avx512vl,fma")))
static void gemmDotRowsAvx512(
	const double * __restrict__ A,
	const double * __restrict__ B,
	double * __restrict__ C,
	int M, int N, int D)
{
	std::memset(C, 0, sizeof(double) * (size_t)M * (size_t)N);
	constexpr int KB = 256;
	for (int k0 = 0; k0 < D; k0 += KB)
	{
		const int kend = std::min(D, k0 + KB);
		const int kend8 = k0 + ((kend - k0) & ~7);

		int m = 0;
		for (; m + 3 < M; m += 4)
		{
			const double *a0 = A + (size_t)(m + 0) * (size_t)D;
			const double *a1 = A + (size_t)(m + 1) * (size_t)D;
			const double *a2 = A + (size_t)(m + 2) * (size_t)D;
			const double *a3 = A + (size_t)(m + 3) * (size_t)D;
			int n = 0;
			for (; n + 3 < N; n += 4)
			{
				const double *b0 = B + (size_t)(n + 0) * (size_t)D;
				const double *b1 = B + (size_t)(n + 1) * (size_t)D;
				const double *b2 = B + (size_t)(n + 2) * (size_t)D;
				const double *b3 = B + (size_t)(n + 3) * (size_t)D;
				__m512d c00 = _mm512_setzero_pd(), c01 = _mm512_setzero_pd(), c02 = _mm512_setzero_pd(), c03 = _mm512_setzero_pd();
				__m512d c10 = _mm512_setzero_pd(), c11 = _mm512_setzero_pd(), c12 = _mm512_setzero_pd(), c13 = _mm512_setzero_pd();
				__m512d c20 = _mm512_setzero_pd(), c21 = _mm512_setzero_pd(), c22 = _mm512_setzero_pd(), c23 = _mm512_setzero_pd();
				__m512d c30 = _mm512_setzero_pd(), c31 = _mm512_setzero_pd(), c32 = _mm512_setzero_pd(), c33 = _mm512_setzero_pd();
				for (int k = k0; k < kend8; k += 8)
				{
					const __m512d vb0 = _mm512_loadu_pd(b0 + k);
					const __m512d vb1 = _mm512_loadu_pd(b1 + k);
					const __m512d vb2 = _mm512_loadu_pd(b2 + k);
					const __m512d vb3 = _mm512_loadu_pd(b3 + k);
					const __m512d va0 = _mm512_loadu_pd(a0 + k);
					c00 = _mm512_fmadd_pd(va0, vb0, c00); c01 = _mm512_fmadd_pd(va0, vb1, c01);
					c02 = _mm512_fmadd_pd(va0, vb2, c02); c03 = _mm512_fmadd_pd(va0, vb3, c03);
					const __m512d va1 = _mm512_loadu_pd(a1 + k);
					c10 = _mm512_fmadd_pd(va1, vb0, c10); c11 = _mm512_fmadd_pd(va1, vb1, c11);
					c12 = _mm512_fmadd_pd(va1, vb2, c12); c13 = _mm512_fmadd_pd(va1, vb3, c13);
					const __m512d va2 = _mm512_loadu_pd(a2 + k);
					c20 = _mm512_fmadd_pd(va2, vb0, c20); c21 = _mm512_fmadd_pd(va2, vb1, c21);
					c22 = _mm512_fmadd_pd(va2, vb2, c22); c23 = _mm512_fmadd_pd(va2, vb3, c23);
					const __m512d va3 = _mm512_loadu_pd(a3 + k);
					c30 = _mm512_fmadd_pd(va3, vb0, c30); c31 = _mm512_fmadd_pd(va3, vb1, c31);
					c32 = _mm512_fmadd_pd(va3, vb2, c32); c33 = _mm512_fmadd_pd(va3, vb3, c33);
				}
				double s[16] = {
					_mm512_reduce_add_pd(c00), _mm512_reduce_add_pd(c01), _mm512_reduce_add_pd(c02), _mm512_reduce_add_pd(c03),
					_mm512_reduce_add_pd(c10), _mm512_reduce_add_pd(c11), _mm512_reduce_add_pd(c12), _mm512_reduce_add_pd(c13),
					_mm512_reduce_add_pd(c20), _mm512_reduce_add_pd(c21), _mm512_reduce_add_pd(c22), _mm512_reduce_add_pd(c23),
					_mm512_reduce_add_pd(c30), _mm512_reduce_add_pd(c31), _mm512_reduce_add_pd(c32), _mm512_reduce_add_pd(c33)
				};
				for (int k = kend8; k < kend; k++)
				{
					const double v0 = a0[k], v1 = a1[k], v2 = a2[k], v3 = a3[k];
					const double u0 = b0[k], u1 = b1[k], u2 = b2[k], u3 = b3[k];
					s[0]  += v0 * u0; s[1]  += v0 * u1; s[2]  += v0 * u2; s[3]  += v0 * u3;
					s[4]  += v1 * u0; s[5]  += v1 * u1; s[6]  += v1 * u2; s[7]  += v1 * u3;
					s[8]  += v2 * u0; s[9]  += v2 * u1; s[10] += v2 * u2; s[11] += v2 * u3;
					s[12] += v3 * u0; s[13] += v3 * u1; s[14] += v3 * u2; s[15] += v3 * u3;
				}
				for (int r = 0; r < 4; r++)
					for (int c = 0; c < 4; c++)
						C[(size_t)(m + r) * N + (n + c)] += s[r * 4 + c];
			}
			for (; n < N; n++)
			{
				const double *b0 = B + (size_t)n * (size_t)D;
				__m512d c0 = _mm512_setzero_pd(), c1 = _mm512_setzero_pd();
				__m512d c2 = _mm512_setzero_pd(), c3 = _mm512_setzero_pd();
				for (int k = k0; k < kend8; k += 8)
				{
					const __m512d vb0 = _mm512_loadu_pd(b0 + k);
					c0 = _mm512_fmadd_pd(_mm512_loadu_pd(a0 + k), vb0, c0);
					c1 = _mm512_fmadd_pd(_mm512_loadu_pd(a1 + k), vb0, c1);
					c2 = _mm512_fmadd_pd(_mm512_loadu_pd(a2 + k), vb0, c2);
					c3 = _mm512_fmadd_pd(_mm512_loadu_pd(a3 + k), vb0, c3);
				}
				double s0 = _mm512_reduce_add_pd(c0), s1 = _mm512_reduce_add_pd(c1);
				double s2 = _mm512_reduce_add_pd(c2), s3 = _mm512_reduce_add_pd(c3);
				for (int k = kend8; k < kend; k++)
				{
					s0 += a0[k] * b0[k]; s1 += a1[k] * b0[k]; s2 += a2[k] * b0[k]; s3 += a3[k] * b0[k];
				}
				C[(size_t)(m + 0) * N + n] += s0; C[(size_t)(m + 1) * N + n] += s1;
				C[(size_t)(m + 2) * N + n] += s2; C[(size_t)(m + 3) * N + n] += s3;
			}
		}
		for (; m < M; m++)
		{
			const double *a0 = A + (size_t)m * (size_t)D;
			for (int n = 0; n < N; n++)
			{
				const double *b0 = B + (size_t)n * (size_t)D;
				__m512d c0 = _mm512_setzero_pd();
				for (int k = k0; k < kend8; k += 8)
					c0 = _mm512_fmadd_pd(_mm512_loadu_pd(a0 + k), _mm512_loadu_pd(b0 + k), c0);
				double s0 = _mm512_reduce_add_pd(c0);
				for (int k = kend8; k < kend; k++)
					s0 += a0[k] * b0[k];
				C[(size_t)m * N + n] += s0;
			}
		}
	}
}
#endif

inline void gemmDotRowsFP64(
	const double * __restrict__ A,
	const double * __restrict__ B,
	double * __restrict__ C,
	int M, int N, int D,
	cpu_sa::SimdTier tier)
{
	if (M <= 0 || N <= 0 || D <= 0)
	{
		if (M > 0 && N > 0)
			std::memset(C, 0, sizeof(double) * (size_t)M * (size_t)N);
		return;
	}
#if RELION_CPU_SA_HAS_X86_DISPATCH
	if (tier == cpu_sa::SIMD_AVX512)
	{
		gemmDotRowsAvx512(A, B, C, M, N, D);
		return;
	}
	if (tier == cpu_sa::SIMD_AVX2)
	{
		gemmDotRowsAvx2(A, B, C, M, N, D);
		return;
	}
#else
	(void)tier;
#endif
	gemmDotRowsScalar(A, B, C, M, N, D);
}

// =========================================================================
// 3. 3-Tier Runtime SIMD Direct Dot Product (Sparse Pass 1 / On-the-fly)
// =========================================================================

inline double dotRowsScalar(const double * __restrict__ a, const double * __restrict__ b, int D)
{
	double acc = 0.0;
	for (int k = 0; k < D; k++)
		acc += a[k] * b[k];
	return acc;
}

#if RELION_CPU_SA_HAS_X86_DISPATCH
__attribute__((noinline, unused, target("avx2,fma")))
static double dotRowsAvx2(const double * __restrict__ a, const double * __restrict__ b, int D)
{
	__m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
	int k = 0;
	for (; k + 7 < D; k += 8)
	{
		c0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k),     _mm256_loadu_pd(b + k),     c0);
		c1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + k + 4), _mm256_loadu_pd(b + k + 4), c1);
	}
	double s = hsum256_pd(_mm256_add_pd(c0, c1));
	for (; k < D; k++) s += a[k] * b[k];
	return s;
}

__attribute__((noinline, unused, target("avx512f,avx512dq,avx512vl,fma")))
static double dotRowsAvx512(const double * __restrict__ a, const double * __restrict__ b, int D)
{
	__m512d c0 = _mm512_setzero_pd(), c1 = _mm512_setzero_pd();
	int k = 0;
	for (; k + 15 < D; k += 16)
	{
		c0 = _mm512_fmadd_pd(_mm512_loadu_pd(a + k),     _mm512_loadu_pd(b + k),     c0);
		c1 = _mm512_fmadd_pd(_mm512_loadu_pd(a + k + 8), _mm512_loadu_pd(b + k + 8), c1);
	}
	double s = _mm512_reduce_add_pd(_mm512_add_pd(c0, c1));
	for (; k < D; k++) s += a[k] * b[k];
	return s;
}
#endif

inline double dotRowsFP64(const double * __restrict__ a, const double * __restrict__ b, int D, cpu_sa::SimdTier tier)
{
#if RELION_CPU_SA_HAS_X86_DISPATCH
	if (tier == cpu_sa::SIMD_AVX512) return dotRowsAvx512(a, b, D);
	if (tier == cpu_sa::SIMD_AVX2)   return dotRowsAvx2(a, b, D);
#else
	(void)tier;
#endif
	return dotRowsScalar(a, b, D);
}

// =========================================================================
// 4. Wave 3B: 3-Tier Runtime SIMD Fimg / Fweight Accumulation (storeWeightedSums)
// =========================================================================

inline void accumFimgFweightScalar(
	Complex * __restrict__ Fimg,
	RFLOAT * __restrict__ Fweight,
	const Complex * __restrict__ Fimg_store,
	const RFLOAT * __restrict__ Mctf_Minv,
	const RFLOAT * __restrict__ Mctf2_Minv,
	RFLOAT weight,
	long int n_pix)
{
	for (long int n = 0; n < n_pix; n++)
	{
		const RFLOAT wm = weight * Mctf_Minv[n];
		Fimg[n].real += Fimg_store[n].real * wm;
		Fimg[n].imag += Fimg_store[n].imag * wm;
		Fweight[n] += weight * Mctf2_Minv[n];
	}
}

#if RELION_CPU_SA_HAS_X86_DISPATCH
__attribute__((noinline, unused, target("avx2,fma")))
static void accumFimgFweightAvx2(
	Complex * __restrict__ Fimg,
	RFLOAT * __restrict__ Fweight,
	const Complex * __restrict__ Fimg_store,
	const RFLOAT * __restrict__ Mctf_Minv,
	const RFLOAT * __restrict__ Mctf2_Minv,
	RFLOAT weight,
	long int n_pix)
{
#ifdef RELION_SINGLE_PRECISION
	const __m256 vw = _mm256_set1_ps(weight);
	float * __restrict__ dst_c = reinterpret_cast<float *>(Fimg);
	const float * __restrict__ src_c = reinterpret_cast<const float *>(Fimg_store);
	long int n = 0;
	for (; n + 7 < n_pix; n += 8)
	{
		const __m256 m1 = _mm256_mul_ps(vw, _mm256_loadu_ps(Mctf_Minv + n));
		const __m256 m2 = _mm256_loadu_ps(Mctf2_Minv + n);
		_mm256_storeu_ps(Fweight + n, _mm256_fmadd_ps(vw, m2, _mm256_loadu_ps(Fweight + n)));

		// Duplicate each of 8 weights for (re, im) pairs: [w0,w0,w1,w1,w2,w2,w3,w3] and [w4..w7]
		const __m128 m1_lo = _mm256_castps256_ps128(m1);
		const __m128 m1_hi = _mm256_extractf128_ps(m1, 1);
		const __m256 dup0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(m1_lo, m1_lo)), _mm_unpackhi_ps(m1_lo, m1_lo), 1);
		const __m256 dup1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_unpacklo_ps(m1_hi, m1_hi)), _mm_unpackhi_ps(m1_hi, m1_hi), 1);

		const __m256 d0 = _mm256_loadu_ps(dst_c + 2 * n);
		const __m256 s0 = _mm256_loadu_ps(src_c + 2 * n);
		_mm256_storeu_ps(dst_c + 2 * n, _mm256_fmadd_ps(s0, dup0, d0));

		const __m256 d1 = _mm256_loadu_ps(dst_c + 2 * n + 8);
		const __m256 s1 = _mm256_loadu_ps(src_c + 2 * n + 8);
		_mm256_storeu_ps(dst_c + 2 * n + 8, _mm256_fmadd_ps(s1, dup1, d1));
	}
	for (; n < n_pix; n++)
	{
		const RFLOAT wm = weight * Mctf_Minv[n];
		Fimg[n].real += Fimg_store[n].real * wm;
		Fimg[n].imag += Fimg_store[n].imag * wm;
		Fweight[n] += weight * Mctf2_Minv[n];
	}
#else
	const __m256d vw = _mm256_set1_pd(weight);
	double * __restrict__ dst_c = reinterpret_cast<double *>(Fimg);
	const double * __restrict__ src_c = reinterpret_cast<const double *>(Fimg_store);
	long int n = 0;
	for (; n + 3 < n_pix; n += 4)
	{
		const __m256d m1 = _mm256_mul_pd(vw, _mm256_loadu_pd(Mctf_Minv + n));
		const __m256d m2 = _mm256_loadu_pd(Mctf2_Minv + n);
		_mm256_storeu_pd(Fweight + n, _mm256_fmadd_pd(vw, m2, _mm256_loadu_pd(Fweight + n)));

		const __m128d lo = _mm256_castpd256_pd128(m1);
		const __m128d hi = _mm256_extractf128_pd(m1, 1);
		const __m256d dup0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_unpacklo_pd(lo, lo)), _mm_unpackhi_pd(lo, lo), 1);
		const __m256d dup1 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_unpacklo_pd(hi, hi)), _mm_unpackhi_pd(hi, hi), 1);

		_mm256_storeu_pd(dst_c + 2 * n,     _mm256_fmadd_pd(_mm256_loadu_pd(src_c + 2 * n),     dup0, _mm256_loadu_pd(dst_c + 2 * n)));
		_mm256_storeu_pd(dst_c + 2 * n + 4, _mm256_fmadd_pd(_mm256_loadu_pd(src_c + 2 * n + 4), dup1, _mm256_loadu_pd(dst_c + 2 * n + 4)));
	}
	for (; n < n_pix; n++)
	{
		const RFLOAT wm = weight * Mctf_Minv[n];
		Fimg[n].real += Fimg_store[n].real * wm;
		Fimg[n].imag += Fimg_store[n].imag * wm;
		Fweight[n] += weight * Mctf2_Minv[n];
	}
#endif
}

__attribute__((noinline, unused, target("avx512f,avx512dq,avx512vl,fma")))
static void accumFimgFweightAvx512(
	Complex * __restrict__ Fimg,
	RFLOAT * __restrict__ Fweight,
	const Complex * __restrict__ Fimg_store,
	const RFLOAT * __restrict__ Mctf_Minv,
	const RFLOAT * __restrict__ Mctf2_Minv,
	RFLOAT weight,
	long int n_pix)
{
#ifdef RELION_SINGLE_PRECISION
	const __m512 vw = _mm512_set1_ps(weight);
	float * __restrict__ dst_c = reinterpret_cast<float *>(Fimg);
	const float * __restrict__ src_c = reinterpret_cast<const float *>(Fimg_store);
	const __m512i idx_lo = _mm512_setr_epi32(0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7);
	const __m512i idx_hi = _mm512_setr_epi32(8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15);
	long int n = 0;
	for (; n + 15 < n_pix; n += 16)
	{
		const __m512 m1 = _mm512_mul_ps(vw, _mm512_loadu_ps(Mctf_Minv + n));
		const __m512 m2 = _mm512_loadu_ps(Mctf2_Minv + n);
		_mm512_storeu_ps(Fweight + n, _mm512_fmadd_ps(vw, m2, _mm512_loadu_ps(Fweight + n)));

		const __m512 dup0 = _mm512_permutexvar_ps(idx_lo, m1);
		const __m512 dup1 = _mm512_permutexvar_ps(idx_hi, m1);
		_mm512_storeu_ps(dst_c + 2 * n,      _mm512_fmadd_ps(_mm512_loadu_ps(src_c + 2 * n),      dup0, _mm512_loadu_ps(dst_c + 2 * n)));
		_mm512_storeu_ps(dst_c + 2 * n + 16, _mm512_fmadd_ps(_mm512_loadu_ps(src_c + 2 * n + 16), dup1, _mm512_loadu_ps(dst_c + 2 * n + 16)));
	}
	for (; n < n_pix; n++)
	{
		const RFLOAT wm = weight * Mctf_Minv[n];
		Fimg[n].real += Fimg_store[n].real * wm;
		Fimg[n].imag += Fimg_store[n].imag * wm;
		Fweight[n] += weight * Mctf2_Minv[n];
	}
#else
	const __m512d vw = _mm512_set1_pd(weight);
	double * __restrict__ dst_c = reinterpret_cast<double *>(Fimg);
	const double * __restrict__ src_c = reinterpret_cast<const double *>(Fimg_store);
	const __m512i idx_lo = _mm512_setr_epi64(0,0,1,1,2,2,3,3);
	const __m512i idx_hi = _mm512_setr_epi64(4,4,5,5,6,6,7,7);
	long int n = 0;
	for (; n + 7 < n_pix; n += 8)
	{
		const __m512d m1 = _mm512_mul_pd(vw, _mm512_loadu_pd(Mctf_Minv + n));
		const __m512d m2 = _mm512_loadu_pd(Mctf2_Minv + n);
		_mm512_storeu_pd(Fweight + n, _mm512_fmadd_pd(vw, m2, _mm512_loadu_pd(Fweight + n)));

		const __m512d dup0 = _mm512_permutexvar_pd(idx_lo, m1);
		const __m512d dup1 = _mm512_permutexvar_pd(idx_hi, m1);
		_mm512_storeu_pd(dst_c + 2 * n,     _mm512_fmadd_pd(_mm512_loadu_pd(src_c + 2 * n),     dup0, _mm512_loadu_pd(dst_c + 2 * n)));
		_mm512_storeu_pd(dst_c + 2 * n + 8, _mm512_fmadd_pd(_mm512_loadu_pd(src_c + 2 * n + 8), dup1, _mm512_loadu_pd(dst_c + 2 * n + 8)));
	}
	for (; n < n_pix; n++)
	{
		const RFLOAT wm = weight * Mctf_Minv[n];
		Fimg[n].real += Fimg_store[n].real * wm;
		Fimg[n].imag += Fimg_store[n].imag * wm;
		Fweight[n] += weight * Mctf2_Minv[n];
	}
#endif
}
#endif

inline void accumFimgFweightSimd(
	Complex * __restrict__ Fimg,
	RFLOAT * __restrict__ Fweight,
	const Complex * __restrict__ Fimg_store,
	const RFLOAT * __restrict__ Mctf_Minv,
	const RFLOAT * __restrict__ Mctf2_Minv,
	RFLOAT weight,
	long int n_pix,
	cpu_sa::SimdTier tier)
{
#if RELION_CPU_SA_HAS_X86_DISPATCH
	if (tier == cpu_sa::SIMD_AVX512)
	{
		accumFimgFweightAvx512(Fimg, Fweight, Fimg_store, Mctf_Minv, Mctf2_Minv, weight, n_pix);
		return;
	}
	if (tier == cpu_sa::SIMD_AVX2)
	{
		accumFimgFweightAvx2(Fimg, Fweight, Fimg_store, Mctf_Minv, Mctf2_Minv, weight, n_pix);
		return;
	}
#else
	(void)tier;
#endif
	accumFimgFweightScalar(Fimg, Fweight, Fimg_store, Mctf_Minv, Mctf2_Minv, weight, n_pix);
}

// =========================================================================
// 5. Wave 3C: Exact O(N) Adaptive-Fraction Threshold Selection
// =========================================================================
// Matches Stock sorted_weight.sort() + descending scan BIT-FOR-BIT without O(N log N) full sort.
inline void findSignificantWeightLinear(
	std::vector<RFLOAT> &w,
	RFLOAT adaptive_fraction,
	RFLOAT exp_sum_weight,
	long int maximum_significants,
	RFLOAT &out_significant_weight,
	long int &out_nr_significant)
{
	const long int np = (long int)w.size();
	if (np <= 0)
	{
		out_significant_weight = (RFLOAT)0.;
		out_nr_significant = 0;
		return;
	}

	// Exact fallback lambda (bit-for-bit identical to Stock sorted_weight.sort() + descending scan)
	auto exactSortFallback = [&]()
	{
		std::sort(w.begin(), w.end());
		RFLOAT frac_weight = (RFLOAT)0.;
		RFLOAT my_sig = w.back();
		long int nr_sig = 0;
		for (long int i = np - 1; i >= 0; i--)
		{
			if (maximum_significants > 0)
			{
				if (nr_sig < maximum_significants)
				{
					nr_sig++;
					my_sig = w[(size_t)i];
				}
			}
			else
			{
				nr_sig++;
				my_sig = w[(size_t)i];
			}
			frac_weight += w[(size_t)i];
			if (frac_weight > adaptive_fraction * exp_sum_weight)
				break;
		}
		out_significant_weight = my_sig;
		out_nr_significant = nr_sig;
	};

	// For small arrays (<= 256), direct descending sort is already < 1 microsecond
	if (np <= 256)
	{
		exactSortFallback();
		return;
	}

	// Exact O(N) binary-partition descent using std::nth_element on descending order.
	const RFLOAT rfloat_target = adaptive_fraction * exp_sum_weight;
	const double target = (double)rfloat_target;
	long int lo = 0;
	long int hi = np;
	double prefix_sum = 0.0;

	while (hi - lo > 64)
	{
		const long int mid = lo + (hi - lo) / 2;
		std::nth_element(w.begin() + lo, w.begin() + mid, w.begin() + hi, std::greater<RFLOAT>());
		double half_sum = 0.0;
		for (long int i = lo; i < mid; i++)
			half_sum += (double)w[(size_t)i];
		if (prefix_sum + half_sum > target)
		{
			hi = mid;
		}
		else
		{
			prefix_sum += half_sum;
			lo = mid;
		}
	}

	// Sort only the tiny final bracket [lo, hi) (<= 64 elements) in descending order
	std::sort(w.begin() + lo, w.begin() + hi, std::greater<RFLOAT>());

	// Guard against RFLOAT summation drift (especially under DoublePrec_CPU=OFF) near the split boundary:
	// compute conservative drift bound on prefix [0, lo) so borderline cases fall back to exact Stock sort.
	const double eps_per_el = (sizeof(RFLOAT) == sizeof(float)) ? 1e-6 : 1e-14;
	const double drift_bound = (double)(lo + 1) * eps_per_el * std::max(1.0, std::fabs(prefix_sum)) +
	                           ((sizeof(RFLOAT) == sizeof(float)) ? 1e-5 : 1e-12) * std::max(1.0, std::fabs(target));
	if (lo > 0 && (prefix_sum + drift_bound >= target || (RFLOAT)prefix_sum > rfloat_target))
	{
		exactSortFallback();
		return;
	}

	// If maximum_significants > 0 and lo >= maximum_significants (and prefix_sum is safely below target),
	// Stock always hits maximum_significants before crossing target -> return exact M-th largest element.
	if (maximum_significants > 0 && lo >= maximum_significants)
	{
		std::nth_element(w.begin(), w.begin() + (maximum_significants - 1), w.begin() + lo, std::greater<RFLOAT>());
		out_significant_weight = w[(size_t)(maximum_significants - 1)];
		out_nr_significant = maximum_significants;
		return;
	}

	RFLOAT frac_weight = (RFLOAT)prefix_sum;
	RFLOAT my_sig = (lo > 0) ? w[(size_t)(lo - 1)] : w[0];
	long int nr_sig = lo;
	if (maximum_significants > 0 && nr_sig > maximum_significants)
		nr_sig = maximum_significants;

	bool crossed = false;
	for (long int i = lo; i < hi; i++)
	{
		if (maximum_significants > 0)
		{
			if (nr_sig < maximum_significants)
			{
				nr_sig++;
				my_sig = w[(size_t)i];
			}
		}
		else
		{
			nr_sig++;
			my_sig = w[(size_t)i];
		}
		frac_weight += w[(size_t)i];
		if (frac_weight > rfloat_target)
		{
			// If lo > 0 and crossing occurred within drift_bound of target (tie/float rounding), verify via exact sort
			if (lo > 0 && std::fabs((double)frac_weight - target) <= drift_bound)
			{
				exactSortFallback();
				return;
			}
			crossed = true;
			break;
		}
	}
	if (!crossed && hi < np)
	{
		exactSortFallback();
		return;
	}
	out_significant_weight = my_sig;
	out_nr_significant = nr_sig;
}

// =========================================================================
// 6. Wave 3C: 3-Tier Runtime SIMD Separable 2D/3D Fourier Phase Shift
// =========================================================================

inline void phaseMulRowScalar(
	const Complex * __restrict__ src,
	Complex * __restrict__ dst,
	const RFLOAT * __restrict__ cx,
	const RFLOAT * __restrict__ sx,
	RFLOAT cy, RFLOAT sy,
	long int nx)
{
	for (long int j = 0; j < nx; j++)
	{
		const RFLOAT a = cx[j] * cy - sx[j] * sy;
		const RFLOAT b = sx[j] * cy + cx[j] * sy;
		const RFLOAT c = src[j].real;
		const RFLOAT d = src[j].imag;
		dst[j].real = a * c - b * d;
		dst[j].imag = a * d + b * c;
	}
}

#if RELION_CPU_SA_HAS_X86_DISPATCH
__attribute__((noinline, unused, target("avx2,fma")))
static void phaseMulRowAvx2(
	const Complex * __restrict__ src,
	Complex * __restrict__ dst,
	const RFLOAT * __restrict__ cx,
	const RFLOAT * __restrict__ sx,
	RFLOAT cy, RFLOAT sy,
	long int nx)
{
#ifdef RELION_SINGLE_PRECISION
	const __m256 vcy = _mm256_set1_ps(cy);
	const __m256 vsy = _mm256_set1_ps(sy);
	long int j = 0;
	for (; j + 7 < nx; j += 8)
	{
		const __m256 vcx = _mm256_loadu_ps(cx + j);
		const __m256 vsx = _mm256_loadu_ps(sx + j);
		const __m256 va = _mm256_fmsub_ps(vcx, vcy, _mm256_mul_ps(vsx, vsy));
		const __m256 vb = _mm256_fmadd_ps(vsx, vcy, _mm256_mul_ps(vcx, vsy));
		alignas(32) float ar[8], br[8];
		_mm256_store_ps(ar, va);
		_mm256_store_ps(br, vb);
		for (int k = 0; k < 8; k++)
		{
			const float c = src[j + k].real;
			const float d = src[j + k].imag;
			dst[j + k].real = ar[k] * c - br[k] * d;
			dst[j + k].imag = ar[k] * d + br[k] * c;
		}
	}
	for (; j < nx; j++)
	{
		const float a = cx[j] * cy - sx[j] * sy;
		const float b = sx[j] * cy + cx[j] * sy;
		dst[j].real = a * src[j].real - b * src[j].imag;
		dst[j].imag = a * src[j].imag + b * src[j].real;
	}
#else
	const __m256d vcy = _mm256_set1_pd(cy);
	const __m256d vsy = _mm256_set1_pd(sy);
	const double * __restrict__ s_p = reinterpret_cast<const double *>(src);
	double * __restrict__ d_p = reinterpret_cast<double *>(dst);
	long int j = 0;
	for (; j + 3 < nx; j += 4)
	{
		const __m256d vcx = _mm256_loadu_pd(cx + j);
		const __m256d vsx = _mm256_loadu_pd(sx + j);
		const __m256d va = _mm256_fmsub_pd(vcx, vcy, _mm256_mul_pd(vsx, vsy));
		const __m256d vb = _mm256_fmadd_pd(vsx, vcy, _mm256_mul_pd(vcx, vsy));

		// Unpack interleaved complex pairs (c0,d0,c1,d1) and (c2,d2,c3,d3)
		const __m256d s0 = _mm256_loadu_pd(s_p + 2 * j);
		const __m256d s1 = _mm256_loadu_pd(s_p + 2 * j + 4);
		const __m256d s0_sw = _mm256_permute_pd(s0, 0x5); // (d0,c0,d1,c1)
		const __m256d s1_sw = _mm256_permute_pd(s1, 0x5);

		const __m128d alo = _mm256_castpd256_pd128(va), ahi = _mm256_extractf128_pd(va, 1);
		const __m128d blo = _mm256_castpd256_pd128(vb), bhi = _mm256_extractf128_pd(vb, 1);
		const __m256d va0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_unpacklo_pd(alo, alo)), _mm_unpackhi_pd(alo, alo), 1);
		const __m256d va1 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_unpacklo_pd(ahi, ahi)), _mm_unpackhi_pd(ahi, ahi), 1);
		const __m256d vb0 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_unpacklo_pd(blo, blo)), _mm_unpackhi_pd(blo, blo), 1);
		const __m256d vb1 = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_unpacklo_pd(bhi, bhi)), _mm_unpackhi_pd(bhi, bhi), 1);

		const __m256d r0 = _mm256_fmaddsub_pd(va0, s0, _mm256_mul_pd(vb0, s0_sw));
		const __m256d r1 = _mm256_fmaddsub_pd(va1, s1, _mm256_mul_pd(vb1, s1_sw));
		_mm256_storeu_pd(d_p + 2 * j,     r0);
		_mm256_storeu_pd(d_p + 2 * j + 4, r1);
	}
	for (; j < nx; j++)
	{
		const double a = cx[j] * cy - sx[j] * sy;
		const double b = sx[j] * cy + cx[j] * sy;
		dst[j].real = a * src[j].real - b * src[j].imag;
		dst[j].imag = a * src[j].imag + b * src[j].real;
	}
#endif
}

__attribute__((noinline, unused, target("avx512f,avx512dq,avx512vl,fma")))
static void phaseMulRowAvx512(
	const Complex * __restrict__ src,
	Complex * __restrict__ dst,
	const RFLOAT * __restrict__ cx,
	const RFLOAT * __restrict__ sx,
	RFLOAT cy, RFLOAT sy,
	long int nx)
{
#ifdef RELION_SINGLE_PRECISION
	phaseMulRowAvx2(src, dst, cx, sx, cy, sy, nx);
#else
	const __m512d vcy = _mm512_set1_pd(cy);
	const __m512d vsy = _mm512_set1_pd(sy);
	const __m512i idx_lo = _mm512_setr_epi64(0,0,1,1,2,2,3,3);
	const __m512i idx_hi = _mm512_setr_epi64(4,4,5,5,6,6,7,7);
	const double * __restrict__ s_p = reinterpret_cast<const double *>(src);
	double * __restrict__ d_p = reinterpret_cast<double *>(dst);
	long int j = 0;
	for (; j + 7 < nx; j += 8)
	{
		const __m512d vcx = _mm512_loadu_pd(cx + j);
		const __m512d vsx = _mm512_loadu_pd(sx + j);
		const __m512d va = _mm512_fmsub_pd(vcx, vcy, _mm512_mul_pd(vsx, vsy));
		const __m512d vb = _mm512_fmadd_pd(vsx, vcy, _mm512_mul_pd(vcx, vsy));

		const __m512d s0 = _mm512_loadu_pd(s_p + 2 * j);
		const __m512d s1 = _mm512_loadu_pd(s_p + 2 * j + 8);
		const __m512d s0_sw = _mm512_permute_pd(s0, 0x55);
		const __m512d s1_sw = _mm512_permute_pd(s1, 0x55);

		const __m512d va0 = _mm512_permutexvar_pd(idx_lo, va);
		const __m512d va1 = _mm512_permutexvar_pd(idx_hi, va);
		const __m512d vb0 = _mm512_permutexvar_pd(idx_lo, vb);
		const __m512d vb1 = _mm512_permutexvar_pd(idx_hi, vb);

		_mm512_storeu_pd(d_p + 2 * j,     _mm512_fmaddsub_pd(va0, s0, _mm512_mul_pd(vb0, s0_sw)));
		_mm512_storeu_pd(d_p + 2 * j + 8, _mm512_fmaddsub_pd(va1, s1, _mm512_mul_pd(vb1, s1_sw)));
	}
	for (; j < nx; j++)
	{
		const double a = cx[j] * cy - sx[j] * sy;
		const double b = sx[j] * cy + cx[j] * sy;
		dst[j].real = a * src[j].real - b * src[j].imag;
		dst[j].imag = a * src[j].imag + b * src[j].real;
	}
#endif
}
#endif

inline void phaseMulRowSimd(
	const Complex * __restrict__ src,
	Complex * __restrict__ dst,
	const RFLOAT * __restrict__ cx,
	const RFLOAT * __restrict__ sx,
	RFLOAT cy, RFLOAT sy,
	long int nx,
	cpu_sa::SimdTier tier)
{
#if RELION_CPU_SA_HAS_X86_DISPATCH
	if (tier == cpu_sa::SIMD_AVX512) { phaseMulRowAvx512(src, dst, cx, sx, cy, sy, nx); return; }
	if (tier == cpu_sa::SIMD_AVX2)   { phaseMulRowAvx2(src, dst, cx, sx, cy, sy, nx); return; }
#else
	(void)tier;
#endif
	phaseMulRowScalar(src, dst, cx, sx, cy, sy, nx);
}

} // namespace cpu_refine

#endif // CPU_REFINE_KERNELS_H_
