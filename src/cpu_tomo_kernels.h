/***************************************************************************
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 * Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
 *
 * RELION-5 Neon Wave 4: Portable 3-Tier Runtime SIMD Utility & Cryo-ET Kernels
 *
 * Strictly zero global -mavx* flags required: AVX-512 / AVX2+FMA kernels are
 * isolated in static __attribute__((noinline, unused, target(...))) helpers
 * dispatched at runtime via cpu_sa::selectSimdTier().
 *
 ***************************************************************************/
#ifndef CPU_TOMO_KERNELS_H_
#define CPU_TOMO_KERNELS_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "src/cpu_skip_align_kernels.h"

namespace cpu_util
{

// Wave 4 runtime toggles (all forced to 0 under RELION_STOCK_PARITY=1)
inline int autopickCpuOptMode() { return cpu_sa::readEnvMode("RELION_AUTOPICK_CPU_OPT", 1); }
inline int reconCpuOptMode()    { return cpu_sa::readEnvMode("RELION_RECON_CPU_OPT", 1); }
inline int localsymOptMode()    { return cpu_sa::readEnvMode("RELION_LOCALSYM_OPT", 1); }
inline int cpuUtilOptMode()     { return cpu_sa::readEnvMode("RELION_CPU_UTIL_OPT", 1); }

// Cache-line-padded 2x64 Z-slab lock array for lock-striped Cryo-ET particle reconstruction
// Guarantees 100% Gold-Standard half-set isolation (separate lock banks for half 0 and half 1).
struct TomoZSlabLocks
{
	static constexpr int N_SLABS = 64;
	struct alignas(64) PaddedLock
	{
#ifdef _OPENMP
		omp_lock_t lock;
		PaddedLock() { omp_init_lock(&lock); }
		~PaddedLock() { omp_destroy_lock(&lock); }
#else
		int dummy = 0;
		PaddedLock() = default;
		~PaddedLock() = default;
#endif
		PaddedLock(const PaddedLock &) = delete;
		PaddedLock &operator=(const PaddedLock &) = delete;
	};

	PaddedLock locks[2][N_SLABS];

	inline void acquire(int halfSet, int slab)
	{
#ifdef _OPENMP
		omp_set_lock(&locks[halfSet & 1][slab].lock);
#else
		(void)halfSet; (void)slab;
#endif
	}

	inline void release(int halfSet, int slab)
	{
#ifdef _OPENMP
		omp_unset_lock(&locks[halfSet & 1][slab].lock);
#else
		(void)halfSet; (void)slab;
#endif
	}
};

// Analytic 1D interval clipping for RealSpaceBackprojection::backproject x-row:
// Finds tight [x_begin, x_end) such that for all x in [x_begin, x_end):
//   0 <= pi_x0 + x*dx < sx  AND  0 <= pi_y0 + x*dy < sy
// Returns interior [in_begin, in_end) where floor(pi_x) in [0, sx-2] and floor(pi_y) in [0, sy-2]
// (zero clamping needed in interior SIMD fast path!).
inline void computeRealBackprojRowRanges(
	size_t nx,
	double pi_x0, double pi_y0,
	double dx, double dy,
	int sx, int sy,
	size_t &x_begin, size_t &x_end,
	size_t &in_begin, size_t &in_end)
{
	if (nx == 0 || sx <= 0 || sy <= 0)
	{
		x_begin = x_end = in_begin = in_end = 0;
		return;
	}

	double lo = 0.0;
	double hi = static_cast<double>(nx);

	auto intersectBound = [&](double p0, double dp, double bmin, double bmax) -> bool
	{
		if (dp == 0.0)
		{
			return (p0 >= bmin && p0 < bmax);
		}
		else if (dp > 0.0)
		{
			const double t0 = (bmin - p0) / dp;
			const double t1 = (bmax - p0) / dp;
			if (t0 > lo) lo = t0;
			if (t1 < hi) hi = t1;
		}
		else
		{
			const double t0 = (bmax - p0) / dp;
			const double t1 = (bmin - p0) / dp;
			if (t0 > lo) lo = t0;
			if (t1 < hi) hi = t1;
		}
		return lo <= hi + 1e-9;
	};

	if (!intersectBound(pi_x0, dx, 0.0, static_cast<double>(sx)) ||
	    !intersectBound(pi_y0, dy, 0.0, static_cast<double>(sy)))
	{
		x_begin = x_end = in_begin = in_end = 0;
		return;
	}

	// Pad by 1 voxel on each side to guarantee exact FP boundary check matches scalar
	const long int b = std::max<long int>(0L, static_cast<long int>(std::floor(lo)) - 1L);
	const long int e = std::min<long int>(static_cast<long int>(nx), static_cast<long int>(std::ceil(hi)) + 1L);
	if (b >= e)
	{
		x_begin = x_end = in_begin = in_end = 0;
		return;
	}
	x_begin = static_cast<size_t>(b);
	x_end = static_cast<size_t>(e);

	// Strict interior where x0 in [0, sx-2] and y0 in [0, sy-2] (safe unclamped bilinear gather)
	double ilo = static_cast<double>(x_begin);
	double ihi = static_cast<double>(x_end);
	const double sx_in = static_cast<double>(sx - 1) - 1e-6;
	const double sy_in = static_cast<double>(sy - 1) - 1e-6;
	auto intersectInterior = [&](double p0, double dp, double bmin, double bmax) -> bool
	{
		if (bmax <= bmin) return false;
		if (dp == 0.0) return (p0 >= bmin && p0 < bmax);
		if (dp > 0.0)
		{
			ilo = std::max(ilo, (bmin - p0) / dp);
			ihi = std::min(ihi, (bmax - p0) / dp);
		}
		else
		{
			ilo = std::max(ilo, (bmax - p0) / dp);
			ihi = std::min(ihi, (bmin - p0) / dp);
		}
		return ilo < ihi;
	};

	if (sx >= 2 && sy >= 2 &&
	    intersectInterior(pi_x0, dx, 1e-6, sx_in) &&
	    intersectInterior(pi_y0, dy, 1e-6, sy_in))
	{
		const long int ib = std::max<long int>(b, static_cast<long int>(std::ceil(ilo)) + 1L);
		const long int ie = std::min<long int>(e, static_cast<long int>(std::floor(ihi)) - 1L);
		if (ib < ie)
		{
			in_begin = static_cast<size_t>(ib);
			in_end = static_cast<size_t>(ie);
			return;
		}
	}
	in_begin = x_end;
	in_end = x_end;
}

// Scalar interior bilinear accumulation for float stack slice
inline void realBackprojLinearInteriorScalarF(
	const float * __restrict__ slice,
	int sx,
	double pi_x0, double pi_y0,
	double dx, double dy,
	size_t in_begin, size_t in_end,
	double * __restrict__ row_sum,
	double * __restrict__ row_wgh)
{
	double px = pi_x0 + static_cast<double>(in_begin) * dx;
	double py = pi_y0 + static_cast<double>(in_begin) * dy;
	for (size_t x = in_begin; x < in_end; x++, px += dx, py += dy)
	{
		const int x0 = static_cast<int>(std::floor(px));
		const int y0 = static_cast<int>(std::floor(py));
		const double xf = px - static_cast<double>(x0);
		const double yf = py - static_cast<double>(y0);
		const size_t base = static_cast<size_t>(y0) * static_cast<size_t>(sx) + static_cast<size_t>(x0);
		const float v00 = slice[base];
		const float v10 = slice[base + 1];
		const float v01 = slice[base + static_cast<size_t>(sx)];
		const float v11 = slice[base + static_cast<size_t>(sx) + 1];
		const float vx0 = static_cast<float>((1.0 - xf) * v00 + xf * v10);
		const float vx1 = static_cast<float>((1.0 - xf) * v01 + xf * v11);
		const float val = static_cast<float>((1.0 - yf) * vx0 + yf * vx1);
		row_sum[x] += static_cast<double>(val);
		row_wgh[x] += 1.0;
	}
}

#if RELION_CPU_SA_HAS_X86_DISPATCH
__attribute__((noinline, unused, target("avx2,fma")))
static void realBackprojLinearInteriorAvx2F(
	const float * __restrict__ slice,
	int sx,
	double pi_x0, double pi_y0,
	double dx, double dy,
	size_t in_begin, size_t in_end,
	double * __restrict__ row_sum,
	double * __restrict__ row_wgh)
{
	const __m256d vdx4 = _mm256_set1_pd(4.0 * dx);
	const __m256d vdy4 = _mm256_set1_pd(4.0 * dy);
	const __m256d v1 = _mm256_set1_pd(1.0);
	const __m128i vsx = _mm_set1_epi32(sx);
	const __m128i v1i = _mm_set1_epi32(1);

	const double pxb = pi_x0 + static_cast<double>(in_begin) * dx;
	const double pyb = pi_y0 + static_cast<double>(in_begin) * dy;
	__m256d vpx = _mm256_setr_pd(pxb, pxb + dx, pxb + 2.0 * dx, pxb + 3.0 * dx);
	__m256d vpy = _mm256_setr_pd(pyb, pyb + dy, pyb + 2.0 * dy, pyb + 3.0 * dy);

	size_t x = in_begin;
	for (; x + 3 < in_end; x += 4)
	{
		const __m256d fx0 = _mm256_floor_pd(vpx);
		const __m256d fy0 = _mm256_floor_pd(vpy);
		const __m256d vxf = _mm256_sub_pd(vpx, fx0);
		const __m256d vyf = _mm256_sub_pd(vpy, fy0);
		const __m256d vmxf = _mm256_sub_pd(v1, vxf);
		const __m256d vmyf = _mm256_sub_pd(v1, vyf);

		const __m128i ix0 = _mm256_cvttpd_epi32(fx0);
		const __m128i iy0 = _mm256_cvttpd_epi32(fy0);
		const __m128i base0 = _mm_add_epi32(_mm_mullo_epi32(iy0, vsx), ix0);
		const __m128i base1 = _mm_add_epi32(base0, vsx);

		const __m256d v00 = _mm256_cvtps_pd(_mm_i32gather_ps(slice, base0, 4));
		const __m256d v10 = _mm256_cvtps_pd(_mm_i32gather_ps(slice, _mm_add_epi32(base0, v1i), 4));
		const __m256d v01 = _mm256_cvtps_pd(_mm_i32gather_ps(slice, base1, 4));
		const __m256d v11 = _mm256_cvtps_pd(_mm_i32gather_ps(slice, _mm_add_epi32(base1, v1i), 4));

		const __m256d vx0 = _mm256_fmadd_pd(vxf, v10, _mm256_mul_pd(vmxf, v00));
		const __m256d vx1 = _mm256_fmadd_pd(vxf, v11, _mm256_mul_pd(vmxf, v01));
		const __m256d val = _mm256_fmadd_pd(vyf, vx1, _mm256_mul_pd(vmyf, vx0));

		_mm256_storeu_pd(row_sum + x, _mm256_add_pd(_mm256_loadu_pd(row_sum + x), val));
		_mm256_storeu_pd(row_wgh + x, _mm256_add_pd(_mm256_loadu_pd(row_wgh + x), v1));

		vpx = _mm256_add_pd(vpx, vdx4);
		vpy = _mm256_add_pd(vpy, vdy4);
	}
	if (x < in_end)
	{
		realBackprojLinearInteriorScalarF(slice, sx, pi_x0, pi_y0, dx, dy, x, in_end, row_sum, row_wgh);
	}
}

__attribute__((noinline, unused, target("avx512f,avx512dq,avx512vl,fma")))
static void realBackprojLinearInteriorAvx512F(
	const float * __restrict__ slice,
	int sx,
	double pi_x0, double pi_y0,
	double dx, double dy,
	size_t in_begin, size_t in_end,
	double * __restrict__ row_sum,
	double * __restrict__ row_wgh)
{
	const __m512d vdx8 = _mm512_set1_pd(8.0 * dx);
	const __m512d vdy8 = _mm512_set1_pd(8.0 * dy);
	const __m512d v1 = _mm512_set1_pd(1.0);
	const __m256i vsx = _mm256_set1_epi32(sx);
	const __m256i v1i = _mm256_set1_epi32(1);

	const double pxb = pi_x0 + static_cast<double>(in_begin) * dx;
	const double pyb = pi_y0 + static_cast<double>(in_begin) * dy;
	__m512d vpx = _mm512_setr_pd(
		pxb, pxb + dx, pxb + 2.0 * dx, pxb + 3.0 * dx,
		pxb + 4.0 * dx, pxb + 5.0 * dx, pxb + 6.0 * dx, pxb + 7.0 * dx);
	__m512d vpy = _mm512_setr_pd(
		pyb, pyb + dy, pyb + 2.0 * dy, pyb + 3.0 * dy,
		pyb + 4.0 * dy, pyb + 5.0 * dy, pyb + 6.0 * dy, pyb + 7.0 * dy);

	size_t x = in_begin;
	for (; x + 7 < in_end; x += 8)
	{
		const __m512d fx0 = _mm512_floor_pd(vpx);
		const __m512d fy0 = _mm512_floor_pd(vpy);
		const __m512d vxf = _mm512_sub_pd(vpx, fx0);
		const __m512d vyf = _mm512_sub_pd(vpy, fy0);
		const __m512d vmxf = _mm512_sub_pd(v1, vxf);
		const __m512d vmyf = _mm512_sub_pd(v1, vyf);

		const __m256i ix0 = _mm512_cvttpd_epi32(fx0);
		const __m256i iy0 = _mm512_cvttpd_epi32(fy0);
		const __m256i base0 = _mm256_add_epi32(_mm256_mullo_epi32(iy0, vsx), ix0);
		const __m256i base1 = _mm256_add_epi32(base0, vsx);

		const __m512d v00 = _mm512_cvtps_pd(_mm256_i32gather_ps(slice, base0, 4));
		const __m512d v10 = _mm512_cvtps_pd(_mm256_i32gather_ps(slice, _mm256_add_epi32(base0, v1i), 4));
		const __m512d v01 = _mm512_cvtps_pd(_mm256_i32gather_ps(slice, base1, 4));
		const __m512d v11 = _mm512_cvtps_pd(_mm256_i32gather_ps(slice, _mm256_add_epi32(base1, v1i), 4));

		const __m512d vx0 = _mm512_fmadd_pd(vxf, v10, _mm512_mul_pd(vmxf, v00));
		const __m512d vx1 = _mm512_fmadd_pd(vxf, v11, _mm512_mul_pd(vmxf, v01));
		const __m512d val = _mm512_fmadd_pd(vyf, vx1, _mm512_mul_pd(vmyf, vx0));

		_mm512_storeu_pd(row_sum + x, _mm512_add_pd(_mm512_loadu_pd(row_sum + x), val));
		_mm512_storeu_pd(row_wgh + x, _mm512_add_pd(_mm512_loadu_pd(row_wgh + x), v1));

		vpx = _mm512_add_pd(vpx, vdx8);
		vpy = _mm512_add_pd(vpy, vdy8);
	}
	if (x < in_end)
	{
		realBackprojLinearInteriorScalarF(slice, sx, pi_x0, pi_y0, dx, dy, x, in_end, row_sum, row_wgh);
	}
}
#endif

inline void realBackprojLinearInteriorSimdF(
	const float * __restrict__ slice,
	int sx, int sy,
	double pi_x0, double pi_y0,
	double dx, double dy,
	size_t in_begin, size_t in_end,
	double * __restrict__ row_sum,
	double * __restrict__ row_wgh,
	cpu_sa::SimdTier tier)
{
	if (in_begin >= in_end) return;
#if RELION_CPU_SA_HAS_X86_DISPATCH
	// 32-bit epi32 gather offsets require sx * sy <= INT32_MAX
	if (static_cast<int64_t>(sx) * static_cast<int64_t>(sy) <= static_cast<int64_t>(INT32_MAX))
	{
		if (tier == cpu_sa::SIMD_AVX512)
		{
			realBackprojLinearInteriorAvx512F(slice, sx, pi_x0, pi_y0, dx, dy, in_begin, in_end, row_sum, row_wgh);
			return;
		}
		if (tier == cpu_sa::SIMD_AVX2)
		{
			realBackprojLinearInteriorAvx2F(slice, sx, pi_x0, pi_y0, dx, dy, in_begin, in_end, row_sum, row_wgh);
			return;
		}
	}
#else
	(void)sy;
	(void)tier;
#endif
	realBackprojLinearInteriorScalarF(slice, sx, pi_x0, pi_y0, dx, dy, in_begin, in_end, row_sum, row_wgh);
}

} // namespace cpu_util

#endif // CPU_TOMO_KERNELS_H_
