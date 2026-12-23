// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
#include "catch2/catch.hpp"

#include <cmath>
#include <cstdlib>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "src/backprojector.h"
#include "src/cpu_tomo_kernels.h"
#include "src/local_symmetry.h"
#include "src/jaz/image/buffered_image.h"
#include "src/jaz/tomography/projection/real_backprojection.h"
#include "src/jaz/tomography/projection/Fourier_backprojection.h"

namespace
{
struct ScopedEnvW4
{
	std::string key;
	bool had_old = false;
	std::string old_val;
	ScopedEnvW4(const char *k, const char *v) : key(k)
	{
		const char *cur = std::getenv(k);
		if (cur != nullptr) { had_old = true; old_val = cur; }
		if (v != nullptr) setenv(k, v, 1);
		else unsetenv(k);
	}
	~ScopedEnvW4()
	{
		if (had_old) setenv(key.c_str(), old_val.c_str(), 1);
		else unsetenv(key.c_str());
	}
};
} // anonymous namespace

TEST_CASE("W4: RealSpaceBackprojection 3-tier SIMD (AVX-512/AVX2/Scalar) exact parity", "[v509][w4][tomo_cpu]")
{
	const int sx = 64, sy = 48, fc = 11;
	const int nx = 53, ny = 37, nz = 19; // deliberately odd/non-power-of-2!

	BufferedImage<float> stack(sx, sy, fc);
	std::mt19937 rng(424242);
	std::uniform_real_distribution<float> dist(-2.0f, 3.0f);
	for (int f = 0; f < fc; f++)
		for (int y = 0; y < sy; y++)
			for (int x = 0; x < sx; x++)
				stack(x, y, f) = dist(rng);

	std::vector<gravis::d4Matrix> proj(fc);
	for (int f = 0; f < fc; f++)
	{
		const double ang = (-50.0 + 10.0 * f) * PI / 180.0;
		const double c = std::cos(ang), s = std::sin(ang);
		proj[f] = gravis::d4Matrix(
			c, -0.05 * s, s, 12.3,
			0.07 * c, 0.95, -0.04 * s, 9.7,
			-s, 0.0, c, 0.0,
			0.0, 0.0, 0.0, 1.0);
	}

	const gravis::d3Vector origin(-10.5, -6.25, -4.5);
	const double spacing = 0.85;

	// Compute scalar reference directly via Interpolation::linearXY_clip
	BufferedImage<float> ref_vol(nx, ny, nz);
	ref_vol.fill(0.f);
	for (int z = 0; z < nz; z++)
	{
		const double wz = origin.z + z * spacing;
		for (int y = 0; y < ny; y++)
		{
			const double wy = origin.y + y * spacing;
			for (int x = 0; x < nx; x++)
			{
				const gravis::d4Vector pw(origin.x + x * spacing, wy, wz, 1.0);
				double sum = 0.0, wgh = 0.0;
				for (int f = 0; f < fc; f++)
				{
					const gravis::d4Vector pi = proj[f] * pw;
					if (pi.x >= 0.0 && pi.x < (double)sx && pi.y >= 0.0 && pi.y < (double)sy)
					{
						sum += Interpolation::linearXY_clip(stack, pi.x, pi.y, f);
						wgh += 1.0;
					}
				}
				if (wgh > 0.0) ref_vol(x, y, z) = (float)(sum / wgh);
			}
		}
	}

	// Verify all 3 SIMD tiers against scalar reference
	for (cpu_sa::SimdTier tier : {cpu_sa::SIMD_SCALAR, cpu_sa::SIMD_AVX2, cpu_sa::SIMD_AVX512})
	{
		if (tier == cpu_sa::SIMD_AVX2 && !cpu_sa::cpuSupportsAvx2Fma()) continue;
		if (tier == cpu_sa::SIMD_AVX512 && !cpu_sa::cpuSupportsAvx512()) continue;

		std::vector<double> row_sum((size_t)nx), row_wgh((size_t)nx);
		double max_err = 0.0;
		for (int z = 0; z < nz; z++)
		{
			const double wz = origin.z + z * spacing;
			for (int y = 0; y < ny; y++)
			{
				const double wy = origin.y + y * spacing;
				std::fill(row_sum.begin(), row_sum.end(), 0.0);
				std::fill(row_wgh.begin(), row_wgh.end(), 0.0);
				for (int f = 0; f < fc; f++)
				{
					const gravis::d4Matrix &P = proj[f];
					const double dx_f = P(0, 0) * spacing;
					const double dy_f = P(1, 0) * spacing;
					const double pi_x0 = P(0, 0) * origin.x + P(0, 1) * wy + P(0, 2) * wz + P(0, 3);
					const double pi_y0 = P(1, 0) * origin.x + P(1, 1) * wy + P(1, 2) * wz + P(1, 3);
					size_t xb = 0, xe = 0, ib = 0, ie = 0;
					cpu_util::computeRealBackprojRowRanges(nx, pi_x0, pi_y0, dx_f, dy_f, sx, sy, xb, xe, ib, ie);
					for (size_t x = xb; x < ib; x++)
					{
						const double px = pi_x0 + (double)x * dx_f;
						const double py = pi_y0 + (double)x * dy_f;
						if (px >= 0.0 && px < (double)sx && py >= 0.0 && py < (double)sy)
						{
							row_sum[x] += Interpolation::linearXY_clip(stack, px, py, f);
							row_wgh[x] += 1.0;
						}
					}
					const float *sl = stack.data + (size_t)f * (size_t)sx * (size_t)sy;
					cpu_util::realBackprojLinearInteriorSimdF(sl, sx, sy, pi_x0, pi_y0, dx_f, dy_f, ib, ie, row_sum.data(), row_wgh.data(), tier);
					for (size_t x = ie; x < xe; x++)
					{
						const double px = pi_x0 + (double)x * dx_f;
						const double py = pi_y0 + (double)x * dy_f;
						if (px >= 0.0 && px < (double)sx && py >= 0.0 && py < (double)sy)
						{
							row_sum[x] += Interpolation::linearXY_clip(stack, px, py, f);
							row_wgh[x] += 1.0;
						}
					}
				}
				for (int x = 0; x < nx; x++)
				{
					const float got = (row_wgh[(size_t)x] > 0.0) ? (float)(row_sum[(size_t)x] / row_wgh[(size_t)x]) : 0.f;
					max_err = std::max(max_err, std::fabs((double)got - (double)ref_vol(x, y, z)));
				}
			}
		}
		CHECK(max_err < 1e-5);
	}
}

TEST_CASE("W4: FourierBackprojection::backprojectSlice_backward_locked multi-thread Gold-Standard parity", "[v509][w4][tomo_cpu]")
{
	const int s = 32;
	const int sh = s / 2 + 1;
	const int n_slices = 24;

	std::vector<BufferedImage<fComplex>> slices(n_slices);
	std::vector<BufferedImage<float>> weights(n_slices);
	std::vector<gravis::d4Matrix> projs(n_slices);
	std::vector<int> halves(n_slices);

	for (int k = 0; k < n_slices; k++)
	{
		slices[k] = BufferedImage<fComplex>(sh, s);
		weights[k] = BufferedImage<float>(sh, s);
		for (int y = 0; y < s; y++)
		{
			for (int x = 0; x < sh; x++)
			{
				slices[k](x, y) = fComplex((float)std::sin(0.13 * x + 0.07 * y + k), (float)std::cos(0.11 * x - 0.09 * y + k));
				weights[k](x, y) = (float)(0.25 + 0.5 * std::fabs(std::sin(0.05 * x + 0.03 * y + k)));
			}
		}
		const double a = (k * 17.0) * PI / 180.0;
		const double b = (k * 11.0) * PI / 180.0;
		const double ca = std::cos(a), sa = std::sin(a), cb = std::cos(b), sb = std::sin(b);
		projs[k] = gravis::d4Matrix(
			ca, -sa * cb, sa * sb, 0.0,
			sa, ca * cb, -ca * sb, 0.0,
			0.0, sb, cb, 0.0,
			0.0, 0.0, 0.0, 1.0);
		halves[k] = k % 2;
	}

	// Reference serial backprojection
	std::vector<BufferedImage<dComplex>> refFS(2);
	std::vector<BufferedImage<double>> refCTF(2);
	std::vector<BufferedImage<dComplex>> optFS(2);
	std::vector<BufferedImage<double>> optCTF(2);
	for (int h = 0; h < 2; h++)
	{
		refFS[h] = BufferedImage<dComplex>(sh, s, s); refFS[h].fill(dComplex(0.0, 0.0));
		refCTF[h] = BufferedImage<double>(sh, s, s);  refCTF[h].fill(0.0);
		optFS[h] = BufferedImage<dComplex>(sh, s, s); optFS[h].fill(dComplex(0.0, 0.0));
		optCTF[h] = BufferedImage<double>(sh, s, s);  optCTF[h].fill(0.0);
	}

	for (int k = 0; k < n_slices; k++)
	{
		FourierBackprojection::backprojectSlice_backward(
			s / 2 - 1, slices[k], weights[k], projs[k], refFS[halves[k]], refCTF[halves[k]], 1);
	}

	// Multi-threaded Z-slab lock-striped backprojection
	cpu_util::TomoZSlabLocks locks;
	#pragma omp parallel for num_threads(4) schedule(dynamic, 1)
	for (int k = 0; k < n_slices; k++)
	{
		const int tid = omp_get_thread_num();
		FourierBackprojection::backprojectSlice_backward_locked(
			s / 2 - 1, slices[k], weights[k], projs[k], optFS[halves[k]], optCTF[halves[k]], locks, halves[k], tid);
	}

	for (int h = 0; h < 2; h++)
	{
		double max_d = 0.0, max_w = 0.0;
		for (int z = 0; z < s; z++)
			for (int y = 0; y < s; y++)
				for (int x = 0; x < sh; x++)
				{
					max_d = std::max(max_d, std::fabs(optFS[h](x, y, z).real - refFS[h](x, y, z).real));
					max_d = std::max(max_d, std::fabs(optFS[h](x, y, z).imag - refFS[h](x, y, z).imag));
					max_w = std::max(max_w, std::fabs(optCTF[h](x, y, z) - refCTF[h](x, y, z)));
				}
		CHECK(max_d < 1e-11);
		CHECK(max_w < 1e-11);
	}
}

TEST_CASE("W4: BPrefHybridContext::prepareSingle & mergeAllCoresSingle + LocalSymmetry OpenMP parity", "[v509][w4][cpu_util]")
{
	// 1) prepareSingle + mergeAllCoresSingle parity vs Stock BackProjector
	{
		const int ori = 24;
		BackProjector bp_stock(ori, 3, "C1", TRILINEAR, 2, 10, 0, 1.9, 15, 2, false);
		BackProjector bp_hyb(ori, 3, "C1", TRILINEAR, 2, 10, 0, 1.9, 15, 2, false);
		bp_stock.initZeros(ori);
		bp_hyb.initZeros(ori);

		BPrefHybridContext ctx;
		ctx.prepareSingle(4, bp_hyb);

		const int n_slices = 16;
		std::vector<MultidimArray<Complex>> imgs(n_slices);
		std::vector<MultidimArray<RFLOAT>> wts(n_slices);
		std::vector<Matrix2D<RFLOAT>> As(n_slices);
		for (int s = 0; s < n_slices; s++)
		{
			imgs[s].resize(ori, ori / 2 + 1);
			wts[s].resize(ori, ori / 2 + 1);
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(imgs[s])
			{
				imgs[s].data[n] = Complex((RFLOAT)std::sin(0.11 * n + s), (RFLOAT)std::cos(0.07 * n - s));
				wts[s].data[n] = (RFLOAT)(0.5 + 0.3 * std::fabs(std::sin(0.05 * n + s)));
			}
			Euler_angles2matrix((RFLOAT)(s * 21.0), (RFLOAT)(30.0 + s * 5.0), (RFLOAT)(s * 13.0), As[s], false);
			bp_stock.set2DFourierTransform(imgs[s], As[s], &wts[s]);
		}

		#pragma omp parallel for num_threads(4) schedule(static)
		for (int s = 0; s < n_slices; s++)
		{
			const int tid = omp_get_thread_num();
			REQUIRE(bp_hyb.set2DFourierTransformHybrid(0, imgs[s], As[s], &wts[s], &ctx, tid, false));
		}
		ctx.mergeAllCoresSingle(bp_hyb);

		const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-11 : 1e-4;
		double max_err = 0.0;
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(bp_stock.data)
		{
			max_err = std::max(max_err, std::fabs((double)bp_hyb.data.data[n].real - (double)bp_stock.data.data[n].real));
			max_err = std::max(max_err, std::fabs((double)bp_hyb.data.data[n].imag - (double)bp_stock.data.data[n].imag));
			max_err = std::max(max_err, std::fabs((double)bp_hyb.weight.data[n] - (double)bp_stock.weight.data[n]));
		}
		CHECK(max_err <= tol * 10.0);
	}

	// 2) calculateOperatorCC OpenMP parity vs Stock (RELION_LOCALSYM_OPT=0 vs 2)
	{
		const int N = 16;
		MultidimArray<RFLOAT> src(N, N, N), dst(N, N, N), mask(N, N, N);
		src.setXmippOrigin(); dst.setXmippOrigin(); mask.setXmippOrigin();
		FOR_ALL_ELEMENTS_IN_ARRAY3D(src)
		{
			const double r2 = (double)(k * k + i * i + j * j);
			A3D_ELEM(src, k, i, j) = (RFLOAT)std::exp(-r2 / 18.0) * (RFLOAT)std::cos(0.3 * i + 0.2 * j);
			A3D_ELEM(dst, k, i, j) = (RFLOAT)std::exp(-r2 / 18.0) * (RFLOAT)std::sin(0.25 * k - 0.3 * j);
			A3D_ELEM(mask, k, i, j) = (r2 <= 25.0) ? (RFLOAT)1.0 : (RFLOAT)0.0;
		}
		std::vector<Matrix1D<RFLOAT>> ops_ref(8), ops_opt(8);
		for (int o = 0; o < 8; o++)
		{
			ops_ref[o].initZeros(NR_LOCALSYM_PARAMETERS);
			VEC_ELEM(ops_ref[o], AA_POS) = (RFLOAT)(o * 15.0);
			VEC_ELEM(ops_ref[o], BB_POS) = (RFLOAT)(o * 7.0);
			VEC_ELEM(ops_ref[o], GG_POS) = (RFLOAT)(o * 11.0);
			VEC_ELEM(ops_ref[o], DX_POS) = (RFLOAT)(0.2 * (o - 4));
			VEC_ELEM(ops_ref[o], DY_POS) = (RFLOAT)(-0.15 * (o - 3));
			VEC_ELEM(ops_ref[o], DZ_POS) = (RFLOAT)(0.1 * (o - 2));
			ops_opt[o] = ops_ref[o];
		}
		{
			ScopedEnvW4 e("RELION_LOCALSYM_OPT", "0");
			calculateOperatorCC(src, dst, mask, ops_ref, true, false);
		}
		{
			ScopedEnvW4 e("RELION_LOCALSYM_OPT", "2");
			calculateOperatorCC(src, dst, mask, ops_opt, true, false);
		}
		const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-12 : 1e-5;
		for (int o = 0; o < 8; o++)
		{
			CHECK(std::fabs((double)VEC_ELEM(ops_opt[o], CC_POS) - (double)VEC_ELEM(ops_ref[o], CC_POS)) <= tol);
		}
	}

	// 3) RELION_STOCK_PARITY=1 forces all Wave 4 toggles to 0
	{
		ScopedEnvW4 sp("RELION_STOCK_PARITY", "1");
		ScopedEnvW4 t1("RELION_AUTOPICK_CPU_OPT", "1");
		ScopedEnvW4 t2("RELION_RECON_CPU_OPT", "1");
		ScopedEnvW4 t3("RELION_LOCALSYM_OPT", "1");
		ScopedEnvW4 t4("RELION_CPU_UTIL_OPT", "1");
		CHECK(cpu_util::autopickCpuOptMode() == 0);
		CHECK(cpu_util::reconCpuOptMode() == 0);
		CHECK(cpu_util::localsymOptMode() == 0);
		CHECK(cpu_util::cpuUtilOptMode() == 0);
	}

	// 4) Regression test for P1-1: computeRealBackprojRowRanges single-voxel boundary (lo == hi)
	{
		size_t xb = 0, xe = 0, ib = 0, ie = 0;
		cpu_util::computeRealBackprojRowRanges(20, 0.0, 0.0, -1.0, 0.0, 10, 10, xb, xe, ib, ie);
		CHECK(xb == 0);
		CHECK(xe >= 1); // x=0 must NOT be dropped!

		cpu_util::computeRealBackprojRowRanges(20, -10.0, 10.0, 1.0, -1.0, 10, 10, xb, xe, ib, ie);
		CHECK(xb <= 10);
		CHECK(xe > 10); // x=10 must NOT be dropped!
	}
}
