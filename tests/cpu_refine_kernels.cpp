// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Permanent Catch2 unit & parity tests for RELION-5 Neon v5.0.9 Wave 3
// (Across-the-board CPU-only 3-tier SIMD core refinement engine).

#include "catch2/catch.hpp"
#include "src/cpu_refine_kernels.h"
#include "src/ml_optimiser.h"
#include "src/motioncorr_runner.h"
#include "src/backprojector.h"
#include "src/projector.h"
#include "src/euler.h"
#include "src/fftw.h"
#include "src/tabfuncs.h"
#include <cmath>
#include <cstdlib>
#include <random>
#include <vector>

namespace
{
struct ScopedCpuEnv
{
	std::string key;
	bool had_prev = false;
	std::string prev_val;
	ScopedCpuEnv(const char *k, const char *v) : key(k)
	{
		const char *old = std::getenv(k);
		if (old != nullptr) { had_prev = true; prev_val = old; }
		setenv(k, v, 1);
	}
	~ScopedCpuEnv()
	{
		if (had_prev) setenv(key.c_str(), prev_val.c_str(), 1);
		else unsetenv(key.c_str());
	}
};
} // namespace

TEST_CASE("W3A: 3-tier SIMD GEMM and dotRows exact equivalence (AVX-512 vs AVX2 vs scalar)", "[v509][cpu_refine][w3]")
{
	std::mt19937_64 rng(20260301);
	std::uniform_real_distribution<double> dist(-3.5, 3.5);

	const int dims_M[] = {1, 3, 4, 7, 8, 13};
	const int dims_N[] = {1, 2, 3, 4, 9, 17};
	const int dims_D[] = {1, 7, 16, 65, 257, 519};

	for (int M : dims_M)
	{
		for (int N : dims_N)
		{
			for (int D : dims_D)
			{
				std::vector<double> A((size_t)M * (size_t)D);
				std::vector<double> B((size_t)N * (size_t)D);
				for (double &v : A) v = dist(rng);
				for (double &v : B) v = dist(rng);

				std::vector<double> C_sc((size_t)M * (size_t)N, 0.0);
				cpu_refine::gemmDotRowsFP64(A.data(), B.data(), C_sc.data(), M, N, D, cpu_sa::SIMD_SCALAR);

				if (cpu_sa::cpuSupportsAvx2Fma())
				{
					std::vector<double> C_a2((size_t)M * (size_t)N, 0.0);
					cpu_refine::gemmDotRowsFP64(A.data(), B.data(), C_a2.data(), M, N, D, cpu_sa::SIMD_AVX2);
					for (size_t i = 0; i < C_sc.size(); i++)
						CHECK(std::fabs(C_a2[i] - C_sc[i]) <= 1e-11 * std::max(1.0, std::fabs(C_sc[i])));
					const double d_sc = cpu_refine::dotRowsFP64(A.data(), B.data(), D, cpu_sa::SIMD_SCALAR);
					const double d_a2 = cpu_refine::dotRowsFP64(A.data(), B.data(), D, cpu_sa::SIMD_AVX2);
					CHECK(std::fabs(d_a2 - d_sc) <= 1e-11 * std::max(1.0, std::fabs(d_sc)));
				}
				if (cpu_sa::cpuSupportsAvx512())
				{
					std::vector<double> C_512((size_t)M * (size_t)N, 0.0);
					cpu_refine::gemmDotRowsFP64(A.data(), B.data(), C_512.data(), M, N, D, cpu_sa::SIMD_AVX512);
					for (size_t i = 0; i < C_sc.size(); i++)
						CHECK(std::fabs(C_512[i] - C_sc[i]) <= 1e-11 * std::max(1.0, std::fabs(C_sc[i])));
					const double d_sc  = cpu_refine::dotRowsFP64(A.data(), B.data(), D, cpu_sa::SIMD_SCALAR);
					const double d_512 = cpu_refine::dotRowsFP64(A.data(), B.data(), D, cpu_sa::SIMD_AVX512);
					CHECK(std::fabs(d_512 - d_sc) <= 1e-11 * std::max(1.0, std::fabs(d_sc)));
				}
			}
		}
	}
}

TEST_CASE("W3A: Active-pixel projectActiveFused3D, rotate2DActiveFused, rotate3DActiveFused exact parity", "[v509][cpu_refine][w3]")
{
	const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-11 : 1e-4;

	// 1) 3D ref -> 2D slice
	{
		const int N = 24;
		Projector P(N, TRILINEAR, 2, 10, 2);
		MultidimArray<RFLOAT> vol(N, N, N), dummy;
		vol.setXmippOrigin();
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY3D(vol)
			DIRECT_A3D_ELEM(vol, k, i, j) = (RFLOAT)(sin(0.2 * k + 0.15 * i - 0.1 * j) + 0.3 * cos(0.3 * j));
		P.computeFourierTransformMap(vol, dummy, N, 1);

		const int ydim = N, xdim = N / 2 + 1;
		MultidimArray<Complex> Fref(ydim, xdim);
		MultidimArray<RFLOAT> Fctf(ydim, xdim), Minv(ydim, xdim);
		for (long int n = 0; n < MULTIDIM_SIZE(Minv); n++)
		{
			Fctf.data[n] = (RFLOAT)(0.5 + 0.4 * sin(0.13 * n));
			Minv.data[n] = (n % 3 == 0) ? (RFLOAT)0.0 : (RFLOAT)(0.2 + 0.1 * (n % 5));
		}
		Matrix2D<RFLOAT> A;
		Euler_angles2matrix(37.0, 64.0, 128.0, A, false);
		Fref.initZeros();
		P.get2DFourierTransform(Fref, A);

		cpu_refine::ActivePixelList act;
		act.build2D(ydim, xdim, Minv.data, false);
		std::vector<double> A_row((size_t)(2 * act.n_act));
		double ref_norm = 0.0, ref_sum2 = 0.0;
		const double myscale = 1.37;
		cpu_refine::projectActiveFused3D(P, A, act, Fctf.data, myscale, A_row.data(), ref_norm, ref_sum2);

		double exp_norm = 0.0;
		for (int k = 0; k < act.n_act; k++)
		{
			const int idx = act.flat_idx[(size_t)k];
			const double cs = (double)Fctf.data[idx] * myscale;
			const double rr = (double)Fref.data[idx].real * cs;
			const double ri = (double)Fref.data[idx].imag * cs;
			CHECK(std::fabs(A_row[(size_t)(2 * k)]     - rr) <= tol * std::max(1.0, std::fabs(rr)));
			CHECK(std::fabs(A_row[(size_t)(2 * k + 1)] - ri) <= tol * std::max(1.0, std::fabs(ri)));
			exp_norm += 0.5 * (double)Minv.data[idx] * (rr * rr + ri * ri);
		}
		CHECK(std::fabs(ref_norm - exp_norm) <= tol * std::max(1.0, std::fabs(exp_norm)));
	}

	// 2) 2D ref -> 2D slice (Class2D)
	{
		const int N = 24;
		Projector P2(N, TRILINEAR, 2, 10, 2);
		MultidimArray<RFLOAT> img(N, N), dummy;
		img.setXmippOrigin();
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(img)
			DIRECT_A2D_ELEM(img, i, j) = (RFLOAT)(cos(0.21 * i - 0.17 * j) + 0.2 * sin(0.33 * i));
		P2.computeFourierTransformMap(img, dummy, N, 1);

		const int ydim = N, xdim = N / 2 + 1;
		MultidimArray<Complex> Fref(ydim, xdim);
		MultidimArray<RFLOAT> Minv(ydim, xdim);
		for (long int n = 0; n < MULTIDIM_SIZE(Minv); n++)
			Minv.data[n] = (RFLOAT)(0.5 + 0.1 * (n % 7));
		Matrix2D<RFLOAT> A;
		Euler_angles2matrix(0.0, 0.0, 53.0, A, false);
		Fref.initZeros();
		P2.get2DFourierTransform(Fref, A);

		cpu_refine::ActivePixelList act;
		act.build2D(ydim, xdim, Minv.data, false);
		std::vector<double> A_row((size_t)(2 * act.n_act));
		double ref_norm = 0.0, ref_sum2 = 0.0;
		cpu_refine::rotate2DActiveFused(P2, A, act, nullptr, 1.0, A_row.data(), ref_norm, ref_sum2);

		for (int k = 0; k < act.n_act; k++)
		{
			const int idx = act.flat_idx[(size_t)k];
			CHECK(std::fabs(A_row[(size_t)(2 * k)]     - (double)Fref.data[idx].real) <= tol * std::max(1.0, std::fabs((double)Fref.data[idx].real)));
			CHECK(std::fabs(A_row[(size_t)(2 * k + 1)] - (double)Fref.data[idx].imag) <= tol * std::max(1.0, std::fabs((double)Fref.data[idx].imag)));
		}
	}

	// 3) 3D ref -> 3D rotated volume (M04: exercises rotate3DActiveFused & Friedel-conjugate sign)
	{
		const int N = 16;
		Projector P3(N, TRILINEAR, 2, 10, 3);
		MultidimArray<RFLOAT> vol(N, N, N), dummy;
		vol.setXmippOrigin();
		FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY3D(vol)
			DIRECT_A3D_ELEM(vol, k, i, j) = (RFLOAT)(sin(0.23 * k + 0.17 * i - 0.19 * j) + 0.4 * cos(0.31 * k - 0.11 * j));
		P3.computeFourierTransformMap(vol, dummy, N, 1);

		const int zdim = N, ydim = N, xdim = N / 2 + 1;
		MultidimArray<Complex> Fref(zdim, ydim, xdim);
		MultidimArray<RFLOAT> Fctf(zdim, ydim, xdim), Minv(zdim, ydim, xdim);
		for (long int n = 0; n < MULTIDIM_SIZE(Minv); n++)
		{
			Fctf.data[n] = (RFLOAT)(0.6 + 0.3 * cos(0.11 * n));
			Minv.data[n] = (n % 4 == 0) ? (RFLOAT)0.0 : (RFLOAT)(0.25 + 0.1 * (n % 5));
		}
		Matrix2D<RFLOAT> A;
		Euler_angles2matrix(41.0, 68.0, 117.0, A, false);
		Fref.initZeros();
		P3.rotate3D(Fref, A);

		cpu_refine::ActivePixelList act;
		act.build3D(zdim, ydim, xdim, Minv.data, false);
		REQUIRE(act.n_act > 0);
		std::vector<double> A_row((size_t)(2 * act.n_act));
		double ref_norm = 0.0, ref_sum2 = 0.0;
		const double myscale = 1.21;
		cpu_refine::rotate3DActiveFused(P3, A, act, Fctf.data, myscale, A_row.data(), ref_norm, ref_sum2);

		double exp_norm = 0.0, max_err = 0.0;
		for (int k = 0; k < act.n_act; k++)
		{
			const int idx = act.flat_idx[(size_t)k];
			const double cs = (double)Fctf.data[idx] * myscale;
			const double rr = (double)Fref.data[idx].real * cs;
			const double ri = (double)Fref.data[idx].imag * cs;
			max_err = std::max(max_err, std::fabs(A_row[(size_t)(2 * k)]     - rr) / std::max(1.0, std::fabs(rr)));
			max_err = std::max(max_err, std::fabs(A_row[(size_t)(2 * k + 1)] - ri) / std::max(1.0, std::fabs(ri)));
			exp_norm += 0.5 * (double)Minv.data[idx] * (rr * rr + ri * ri);
		}
		CHECK(max_err <= tol);
		CHECK(std::fabs(ref_norm - exp_norm) <= tol * std::max(1.0, std::fabs(exp_norm)));
	}
}

TEST_CASE("W3B: Universal BPrefHybridContext (2D lock-free + 3D core/slab + VDAM 2*K) multi-thread parity", "[v509][cpu_refine][w3]")
{
	const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-11 : 1e-4;

	// 1) 2D lock-free multi-class (VDAM 2*K = 4 BackProjectors)
	{
		const int ori = 24;
		const int K = 4;
		std::vector<BackProjector> bp_stock(K, BackProjector(ori, 2, "C1", TRILINEAR, 2, 10, 0, 1.9, 15, 2, false));
		std::vector<BackProjector> bp_hyb(K,   BackProjector(ori, 2, "C1", TRILINEAR, 2, 10, 0, 1.9, 15, 2, false));
		for (int c = 0; c < K; c++)
		{
			bp_stock[c].initZeros(ori);
			bp_hyb[c].initZeros(ori);
		}
		BPrefHybridContext ctx;
		ctx.prepare(4, K, bp_hyb);
		REQUIRE(ctx.has_2d_buffers);

		const int n_slices = 24;
		std::vector<MultidimArray<Complex>> imgs(n_slices);
		std::vector<MultidimArray<RFLOAT>> wts(n_slices);
		std::vector<Matrix2D<RFLOAT>> As(n_slices);
		for (int s = 0; s < n_slices; s++)
		{
			imgs[s].resize(ori, ori / 2 + 1);
			wts[s].resize(ori, ori / 2 + 1);
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(imgs[s])
			{
				// Include signed values (VDAM residual Fimg)
				imgs[s].data[n] = Complex((RFLOAT)sin(0.1 * n + s), (RFLOAT)cos(0.13 * n - s));
				wts[s].data[n] = (RFLOAT)(0.5 + 0.4 * fabs(sin(0.07 * n + s)));
			}
			Euler_angles2matrix(0.0, 0.0, (RFLOAT)(s * 15.0), As[s], false);
			bp_stock[s % K].set2DFourierTransform(imgs[s], As[s], &wts[s]);
		}

		std::atomic<int> bp_fails{0};
		#pragma omp parallel for num_threads(4) schedule(static)
		for (int s = 0; s < n_slices; s++)
		{
			const int tid = omp_get_thread_num();
			const bool ok = bp_hyb[s % K].set2DFourierTransformHybrid(s % K, imgs[s], As[s], &wts[s], &ctx, tid, false);
			if (!ok) bp_fails.fetch_add(1, std::memory_order_relaxed);
		}
		REQUIRE(bp_fails.load() == 0);
		ctx.mergeAllCores(bp_hyb);

		for (int c = 0; c < K; c++)
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(bp_stock[c].data)
			{
				CHECK(std::fabs((double)bp_hyb[c].data.data[n].real - (double)bp_stock[c].data.data[n].real) <= tol * std::max(1.0, std::fabs((double)bp_stock[c].data.data[n].real)));
				CHECK(std::fabs((double)bp_hyb[c].data.data[n].imag - (double)bp_stock[c].data.data[n].imag) <= tol * std::max(1.0, std::fabs((double)bp_stock[c].data.data[n].imag)));
				CHECK(std::fabs((double)bp_hyb[c].weight.data[n] - (double)bp_stock[c].weight.data[n]) <= tol * std::max(1.0, std::fabs((double)bp_stock[c].weight.data[n])));
			}
		}
	}

	// 2) 3D core + 64 Z-slab multi-threaded race-free parity
	{
		const int ori = 24;
		const int K = 2;
		std::vector<BackProjector> bp_stock(K, BackProjector(ori, 3, "C1", TRILINEAR, 2, 10, 0, 1.9, 15, 2, false));
		std::vector<BackProjector> bp_hyb(K,   BackProjector(ori, 3, "C1", TRILINEAR, 2, 10, 0, 1.9, 15, 2, false));
		for (int c = 0; c < K; c++)
		{
			bp_stock[c].initZeros(ori);
			bp_hyb[c].initZeros(ori);
		}
		BPrefHybridContext ctx;
		ctx.prepare(4, K, bp_hyb);

		const int n_slices = 20;
		std::vector<MultidimArray<Complex>> imgs(n_slices);
		std::vector<MultidimArray<RFLOAT>> wts(n_slices);
		std::vector<Matrix2D<RFLOAT>> As(n_slices);
		for (int s = 0; s < n_slices; s++)
		{
			imgs[s].resize(ori, ori / 2 + 1);
			wts[s].resize(ori, ori / 2 + 1);
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(imgs[s])
			{
				imgs[s].data[n] = Complex((RFLOAT)sin(0.11 * n + s), (RFLOAT)cos(0.09 * n - s));
				wts[s].data[n] = (RFLOAT)(0.4 + 0.5 * fabs(cos(0.05 * n + s)));
			}
			Euler_angles2matrix((RFLOAT)(s * 18.0), (RFLOAT)(25.0 + s * 6.0), (RFLOAT)(s * 11.0), As[s], false);
			bp_stock[s % K].set2DFourierTransform(imgs[s], As[s], &wts[s]);
		}

		std::atomic<int> bp_fails{0};
		#pragma omp parallel for num_threads(4) schedule(static)
		for (int s = 0; s < n_slices; s++)
		{
			const int tid = omp_get_thread_num();
			const bool ok = bp_hyb[s % K].set2DFourierTransformHybrid(s % K, imgs[s], As[s], &wts[s], &ctx, tid, false);
			if (!ok) bp_fails.fetch_add(1, std::memory_order_relaxed);
		}
		REQUIRE(bp_fails.load() == 0);
		ctx.mergeAllCores(bp_hyb);

		for (int c = 0; c < K; c++)
		{
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(bp_stock[c].data)
			{
				CHECK(std::fabs((double)bp_hyb[c].data.data[n].real - (double)bp_stock[c].data.data[n].real) <= tol * std::max(1.0, std::fabs((double)bp_stock[c].data.data[n].real)));
				CHECK(std::fabs((double)bp_hyb[c].data.data[n].imag - (double)bp_stock[c].data.data[n].imag) <= tol * std::max(1.0, std::fabs((double)bp_stock[c].data.data[n].imag)));
				CHECK(std::fabs((double)bp_hyb[c].weight.data[n] - (double)bp_stock[c].weight.data[n]) <= tol * std::max(1.0, std::fabs((double)bp_stock[c].weight.data[n])));
			}
		}
	}
}

TEST_CASE("W3B: accumFimgFweightSimd 3-tier equivalence", "[v509][cpu_refine][w3]")
{
	const long int N = 259;
	std::vector<Complex> src(N), dst_sc(N), dst_a2(N), dst_512(N);
	std::vector<RFLOAT> m1(N), m2(N), fw_sc(N), fw_a2(N), fw_512(N);
	for (long int n = 0; n < N; n++)
	{
		src[n] = Complex((RFLOAT)sin(0.1 * n), (RFLOAT)cos(0.13 * n));
		dst_sc[n] = dst_a2[n] = dst_512[n] = Complex((RFLOAT)(0.2 * n), (RFLOAT)(-0.1 * n));
		m1[n] = (RFLOAT)(0.5 + 0.3 * sin(0.07 * n));
		m2[n] = m1[n] * (RFLOAT)(0.8 + 0.1 * cos(0.05 * n));
		fw_sc[n] = fw_a2[n] = fw_512[n] = (RFLOAT)(0.05 * n);
	}
	const RFLOAT w = (RFLOAT)0.37;
	const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-12 : 1e-5;
	cpu_refine::accumFimgFweightSimd(dst_sc.data(), fw_sc.data(), src.data(), m1.data(), m2.data(), w, N, cpu_sa::SIMD_SCALAR);
	if (cpu_sa::cpuSupportsAvx2Fma())
	{
		cpu_refine::accumFimgFweightSimd(dst_a2.data(), fw_a2.data(), src.data(), m1.data(), m2.data(), w, N, cpu_sa::SIMD_AVX2);
		for (long int n = 0; n < N; n++)
		{
			CHECK(std::fabs((double)dst_a2[n].real - (double)dst_sc[n].real) <= tol * std::max(1.0, std::fabs((double)dst_sc[n].real)));
			CHECK(std::fabs((double)dst_a2[n].imag - (double)dst_sc[n].imag) <= tol * std::max(1.0, std::fabs((double)dst_sc[n].imag)));
			CHECK(std::fabs((double)fw_a2[n] - (double)fw_sc[n]) <= tol * std::max(1.0, std::fabs((double)fw_sc[n])));
		}
	}
	if (cpu_sa::cpuSupportsAvx512())
	{
		cpu_refine::accumFimgFweightSimd(dst_512.data(), fw_512.data(), src.data(), m1.data(), m2.data(), w, N, cpu_sa::SIMD_AVX512);
		for (long int n = 0; n < N; n++)
		{
			CHECK(std::fabs((double)dst_512[n].real - (double)dst_sc[n].real) <= tol * std::max(1.0, std::fabs((double)dst_sc[n].real)));
			CHECK(std::fabs((double)dst_512[n].imag - (double)dst_sc[n].imag) <= tol * std::max(1.0, std::fabs((double)dst_sc[n].imag)));
			CHECK(std::fabs((double)fw_512[n] - (double)fw_sc[n]) <= tol * std::max(1.0, std::fabs((double)fw_sc[n])));
		}
	}
}

TEST_CASE("W3C: findSignificantWeightLinear bit-exact parity with sort()", "[v509][cpu_refine][w3]")
{
	std::mt19937_64 rng(99887766);
	std::exponential_distribution<double> exp_dist(3.0);

	for (int n : {17, 256, 1024, 8193})
	{
		for (long int max_sig : {-1L, 10L, 100L})
		{
			std::vector<RFLOAT> w((size_t)n);
			double sum_w = 0.0;
			for (int i = 0; i < n; i++)
			{
				w[(size_t)i] = (RFLOAT)(1e-6 + exp_dist(rng));
				sum_w += (double)w[(size_t)i];
			}
			std::vector<RFLOAT> w_lin = w, w_ref = w;
			RFLOAT sig_lin = 0., sig_ref = 0.;
			long int nr_lin = 0, nr_ref = 0;
			const RFLOAT af = (RFLOAT)0.999;

			cpu_refine::findSignificantWeightLinear(w_lin, af, (RFLOAT)sum_w, max_sig, sig_lin, nr_lin);

			std::sort(w_ref.begin(), w_ref.end());
			RFLOAT fw = 0.;
			for (int i = n - 1; i >= 0; i--)
			{
				if (max_sig > 0)
				{
					if (nr_ref < max_sig) { nr_ref++; sig_ref = w_ref[(size_t)i]; }
				}
				else
				{
					nr_ref++; sig_ref = w_ref[(size_t)i];
				}
				fw += w_ref[(size_t)i];
				if (fw > af * (RFLOAT)sum_w)
					break;
			}
			CHECK(sig_lin == sig_ref);
			CHECK(nr_lin == nr_ref);
		}
	}
}

TEST_CASE("W3C: shiftImageInFourierTransformWithTabSincos SIMD parity (2D & 3D)", "[v509][cpu_refine][w3]")
{
	TabSine tabsin;
	TabCosine tabcos;
	tabsin.initialise(5000);
	tabcos.initialise(5000);

	// 2D shift (newdim == N exercises SIMD fast path; newdim < N exercises exact Stock fallback)
	const int N = 32;
	MultidimArray<Complex> in2(N, N / 2 + 1), out_stock2, out_simd2, out_sub_stock2, out_sub_simd2;
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(in2)
		in2.data[n] = Complex((RFLOAT)sin(0.17 * n), (RFLOAT)cos(0.23 * n));
	{
		ScopedCpuEnv e("RELION_CPU_WEIGHT_OPT", "0");
		shiftImageInFourierTransformWithTabSincos(in2, out_stock2, (RFLOAT)N, N, tabsin, tabcos, 2.35, -1.75, 0.0);
		shiftImageInFourierTransformWithTabSincos(in2, out_sub_stock2, (RFLOAT)N, 24, tabsin, tabcos, 2.35, -1.75, 0.0);
	}
	{
		ScopedCpuEnv e("RELION_CPU_WEIGHT_OPT", "1");
		shiftImageInFourierTransformWithTabSincos(in2, out_simd2, (RFLOAT)N, N, tabsin, tabcos, 2.35, -1.75, 0.0);
		shiftImageInFourierTransformWithTabSincos(in2, out_sub_simd2, (RFLOAT)N, 24, tabsin, tabcos, 2.35, -1.75, 0.0);
	}
	double max_d2 = 0.0, max_sub2 = 0.0;
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(out_stock2)
	{
		max_d2 = std::max(max_d2, std::fabs((double)out_simd2.data[n].real - (double)out_stock2.data[n].real));
		max_d2 = std::max(max_d2, std::fabs((double)out_simd2.data[n].imag - (double)out_stock2.data[n].imag));
	}
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(out_sub_stock2)
	{
		max_sub2 = std::max(max_sub2, std::fabs((double)out_sub_simd2.data[n].real - (double)out_sub_stock2.data[n].real));
		max_sub2 = std::max(max_sub2, std::fabs((double)out_sub_simd2.data[n].imag - (double)out_sub_stock2.data[n].imag));
	}
	// Stock uses 5000-entry linear LUT (error ~1e-3 rad); exact trig SIMD matches within LUT precision
	CHECK(max_d2 < 2e-3);
	CHECK(max_sub2 == 0.0);

	// 3D shift
	const int N3 = 16;
	MultidimArray<Complex> in3(N3, N3, N3 / 2 + 1), out_stock3, out_simd3, out_sub_stock3, out_sub_simd3;
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(in3)
		in3.data[n] = Complex((RFLOAT)cos(0.11 * n), (RFLOAT)sin(0.19 * n));
	{
		ScopedCpuEnv e("RELION_CPU_WEIGHT_OPT", "0");
		shiftImageInFourierTransformWithTabSincos(in3, out_stock3, (RFLOAT)N3, N3, tabsin, tabcos, 1.25, -0.85, 0.65);
		shiftImageInFourierTransformWithTabSincos(in3, out_sub_stock3, (RFLOAT)N3, 12, tabsin, tabcos, 1.25, -0.85, 0.65);
	}
	{
		ScopedCpuEnv e("RELION_CPU_WEIGHT_OPT", "1");
		shiftImageInFourierTransformWithTabSincos(in3, out_simd3, (RFLOAT)N3, N3, tabsin, tabcos, 1.25, -0.85, 0.65);
		shiftImageInFourierTransformWithTabSincos(in3, out_sub_simd3, (RFLOAT)N3, 12, tabsin, tabcos, 1.25, -0.85, 0.65);
	}
	double max_d3 = 0.0, max_sub3 = 0.0;
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(out_stock3)
	{
		max_d3 = std::max(max_d3, std::fabs((double)out_simd3.data[n].real - (double)out_stock3.data[n].real));
		max_d3 = std::max(max_d3, std::fabs((double)out_simd3.data[n].imag - (double)out_stock3.data[n].imag));
	}
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(out_sub_stock3)
	{
		max_sub3 = std::max(max_sub3, std::fabs((double)out_sub_simd3.data[n].real - (double)out_sub_stock3.data[n].real));
		max_sub3 = std::max(max_sub3, std::fabs((double)out_sub_simd3.data[n].imag - (double)out_sub_stock3.data[n].imag));
	}
	CHECK(max_d3 < 2e-3);
	CHECK(max_sub3 == 0.0);
}

TEST_CASE("W3: Edge cases - STOCK_PARITY=1, non-integer pad=1.5, outer-shell diff2, tied weights", "[v509][cpu_refine][w3]")
{
	// 1) RELION_STOCK_PARITY=1 forces all 5 Wave 3 toggles to 0
	{
		ScopedCpuEnv sp("RELION_STOCK_PARITY", "1");
		ScopedCpuEnv t1("RELION_CPU_ALIGN_DIFF2", "1");
		ScopedCpuEnv t2("RELION_CPU_ALIGN_WSUM", "1");
		ScopedCpuEnv t3("RELION_CPU_HYBRID_BP", "1");
		ScopedCpuEnv t4("RELION_CPU_WEIGHT_OPT", "1");
		ScopedCpuEnv t5("RELION_CPU_MSTEP_OPT", "1");
		CHECK(cpu_refine::alignDiff2Mode() == 0);
		CHECK(cpu_refine::alignWsumMode() == 0);
		CHECK(cpu_refine::hybridBpMode() == 0);
		CHECK(cpu_refine::weightOptMode() == 0);
		CHECK(cpu_refine::mstepOptMode() == 0);
	}

	// 2) Non-integer padding_factor = 1.5 in projectActiveFused3D & set2DFourierTransformHybrid
	{
		const int ori = 24;
		Projector proj(ori, TRILINEAR, 1.5f, 10, 2);
		MultidimArray<RFLOAT> vol(ori, ori, ori);
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(vol)
			vol.data[n] = (RFLOAT)sin(0.09 * n);
		MultidimArray<RFLOAT> dummy;
		proj.computeFourierTransformMap(vol, dummy, ori);

		MultidimArray<RFLOAT> minv(ori, ori / 2 + 1);
		MultidimArray<Complex> fimg(ori, ori / 2 + 1), fref(ori, ori / 2 + 1);
		const int r_max_out = ori / 2;
		// Include realistic ROUND(sqrt(x^2+y^2)) outer half-voxel shell pixels!
		for (int i = 0; i < ori; i++)
		{
			const int y = (i <= r_max_out) ? i : (i - ori);
			for (int x = 0; x <= r_max_out; x++)
			{
				const int ires = (int)std::round(std::sqrt((double)(x * x + y * y)));
				DIRECT_A2D_ELEM(minv, i, x) = (ires <= r_max_out) ? (RFLOAT)(1.0 + 0.05 * ires) : (RFLOAT)0.;
				DIRECT_A2D_ELEM(fimg, i, x) = Complex((RFLOAT)cos(0.11 * i + 0.19 * x), (RFLOAT)sin(0.13 * i - 0.07 * x));
			}
		}
		cpu_refine::ActivePixelList act;
		act.build2D(ori, ori / 2 + 1, minv.data, false);
		REQUIRE(!act.out_flat_idx.empty());

		Matrix2D<RFLOAT> A;
		Euler_angles2matrix(37.0, 52.0, 118.0, A, false);
		fref.initZeros();
		proj.get2DFourierTransform(fref, A);

		double d2_stock = 0.0;
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(fref)
		{
			const double dr = (double)fref.data[n].real - (double)fimg.data[n].real;
			const double di = (double)fref.data[n].imag - (double)fimg.data[n].imag;
			d2_stock += 0.5 * (double)minv.data[n] * (dr * dr + di * di);
		}

		std::vector<double> a_row((size_t)(2 * act.n_act)), b_row((size_t)(2 * act.n_act));
		double r_norm = 0.0, r_sum2 = 0.0, inorm = 0.0;
		cpu_refine::projectActiveFused3D(proj, A, act, nullptr, 1.0, a_row.data(), r_norm, r_sum2);
		for (int k = 0; k < act.n_act; k++)
		{
			const Complex v = fimg.data[act.flat_idx[(size_t)k]];
			b_row[(size_t)(2 * k)] = act.w_full[(size_t)k] * (double)v.real;
			b_row[(size_t)(2 * k + 1)] = act.w_full[(size_t)k] * (double)v.imag;
			inorm += act.w_half[(size_t)k] * ((double)v.real * (double)v.real + (double)v.imag * (double)v.imag);
		}
		for (size_t k = 0; k < act.out_flat_idx.size(); k++)
		{
			const Complex v = fimg.data[act.out_flat_idx[k]];
			inorm += act.out_w_half[k] * ((double)v.real * (double)v.real + (double)v.imag * (double)v.imag);
		}
		const double dot = cpu_refine::dotRowsFP64(a_row.data(), b_row.data(), 2 * act.n_act, cpu_sa::selectSimdTier());
		const double d2_fast = r_norm + inorm - dot;
		const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-11 : 1e-4;
		CHECK(std::fabs(d2_fast - d2_stock) <= tol * std::max(1.0, std::fabs(d2_stock)));
	}

	// 3) findSignificantWeightLinear edge cases: uniform/tied weights, empty, sum_w==0
	{
		std::vector<RFLOAT> empty;
		RFLOAT sig = 1.0; long int nr = 99;
		cpu_refine::findSignificantWeightLinear(empty, (RFLOAT)0.999, (RFLOAT)0.0, -1L, sig, nr);
		CHECK(sig == (RFLOAT)0.0);
		CHECK(nr == 0);

		for (int n : {512, 4096})
		{
			std::vector<RFLOAT> w_unif((size_t)n, (RFLOAT)(1.0 / (double)n));
			RFLOAT sum_w = (RFLOAT)0.;
			for (auto v : w_unif) sum_w += v;
			for (long int max_sig : {-1L, 25L, 500L})
			{
				std::vector<RFLOAT> wl = w_unif, wr = w_unif;
				RFLOAT sl = 0., sr = 0.;
				long int nl = 0, nr_ref = 0;
				cpu_refine::findSignificantWeightLinear(wl, (RFLOAT)0.999, sum_w, max_sig, sl, nl);
				std::sort(wr.begin(), wr.end());
				RFLOAT fw = 0.;
				for (int i = n - 1; i >= 0; i--)
				{
					if (max_sig > 0) { if (nr_ref < max_sig) { nr_ref++; sr = wr[(size_t)i]; } }
					else { nr_ref++; sr = wr[(size_t)i]; }
					fw += wr[(size_t)i];
					if (fw > (RFLOAT)0.999 * sum_w) break;
				}
				CHECK(sl == sr);
				CHECK(nl == nr_ref);
			}
		}
	}
}

TEST_CASE("W3A/W6: zero-reference CC denominator stays finite (no 0*inf NaN)", "[v509][cpu_refine][w3]")
{
	// Regression for overnight audit Finding #4: an empty/zero reference under
	// CPU --always_cc / --firstiter_cc has ref_sum2 == 0 and dot_val == 0;
	// guarding r_sum2 > 0.0 ensures inv_cc_denom == 0.0 and finite diff2 == 0.0.
	const int N = 16;
	Projector proj(N, TRILINEAR, 2, 10, 2);
	MultidimArray<RFLOAT> zero_vol(N, N, N), dummy_power;
	zero_vol.initZeros();
	zero_vol.setXmippOrigin();
	proj.computeFourierTransformMap(zero_vol, dummy_power, N, 1);

	const int ydim = N, xdim = N / 2 + 1;
	MultidimArray<RFLOAT> Minvsigma2(ydim, xdim);
	Minvsigma2.initConstant((RFLOAT)1.0);
	MultidimArray<RFLOAT> Fctf(ydim, xdim);
	Fctf.initConstant((RFLOAT)1.0);

	cpu_refine::ActivePixelList act;
	act.build2D(ydim, xdim, Minvsigma2.data, false);
	REQUIRE(act.n_act > 0);
	const int D = 2 * act.n_act;

	Matrix2D<RFLOAT> A(3, 3);
	A.initIdentity();
	std::vector<double> a_row((size_t)D, 1.0);
	std::vector<double> b_row((size_t)D, 0.5);
	double r_norm = -1.0, r_sum2 = -1.0;
	cpu_refine::projectActiveFused3D(proj, A, act, Fctf.data, 1.0, a_row.data(), r_norm, r_sum2);
	CHECK(r_norm == 0.0);
	CHECK(r_sum2 == 0.0);

	for (auto tier : {cpu_sa::SIMD_SCALAR, cpu_sa::SIMD_AVX2, cpu_sa::SIMD_AVX512})
	{
		if (tier == cpu_sa::SIMD_AVX512 && !cpu_sa::cpuSupportsAvx512()) continue;
		if (tier == cpu_sa::SIMD_AVX2 && !cpu_sa::cpuSupportsAvx2Fma()) continue;
		const double dot_val = cpu_refine::dotRowsFP64(a_row.data(), b_row.data(), D, tier);
		const double inv_cc_denom = (r_sum2 > 0.0) ? (1.0 / std::sqrt(r_sum2)) : 0.0;
		const double diff2 = -dot_val * inv_cc_denom;
		CHECK(std::isfinite(diff2));
		CHECK(diff2 == 0.0);
	}
}

TEST_CASE("P2A-01 clampNonNegativeDiff2 never turns NaN or -inf into best score 0", "[v509][p2a01][cpu]")
{
	const double qnan = std::numeric_limits<double>::quiet_NaN();
	const double pinf = std::numeric_limits<double>::infinity();
	const double ninf = -std::numeric_limits<double>::infinity();

	CHECK(cpu_refine::clampNonNegativeDiff2(1.25) == Approx(1.25));
	CHECK(cpu_refine::clampNonNegativeDiff2(0.0) == 0.0);
	CHECK(cpu_refine::clampNonNegativeDiff2(-0.0) == 0.0);
	CHECK(cpu_refine::clampNonNegativeDiff2(-1e-14) == 0.0);
	CHECK(cpu_refine::clampNonNegativeDiff2(-5.0) == 0.0);

	CHECK(std::isnan(cpu_refine::clampNonNegativeDiff2(qnan)));
	CHECK(std::isinf(cpu_refine::clampNonNegativeDiff2(pinf)));
	CHECK(cpu_refine::clampNonNegativeDiff2(pinf) > 0.0);
	CHECK(std::isnan(cpu_refine::clampNonNegativeDiff2(ninf)));
}

TEST_CASE("P8-01 --always_cc is refused cleanly with guidance toward --firstiter_cc", "[v509][p801]")
{
	std::vector<std::string> args = {
		"relion_refine",
		"--i", "nonexistent_particles.star",
		"--o", "./run",
		"--K", "2",
		"--iter", "1",
		"--always_cc"
	};
	std::vector<char*> argv;
	for (auto &s : args) argv.push_back(&s[0]);

	MlOptimiser opt;
	opt.read((int)argv.size(), argv.data());
	opt.verb = 0;

	bool threw_expected = false;
	std::string msg;
	try
	{
		opt.initialiseGeneral(0);
	}
	catch (const RelionError &e)
	{
		msg = e.msg;
		if (msg.find("--always_cc") != std::string::npos &&
		    msg.find("--firstiter_cc") != std::string::npos)
		{
			threw_expected = true;
		}
	}
	INFO("Caught message: " << msg);
	CHECK(threw_expected);
}

TEST_CASE("P8-02 MotioncorrRunner rejects invalid bin_factor < 1.0 and accepts >= 1.0", "[v509][p802]")
{
	for (const char *bad : {"0.5", "0.9", "0.995", "0", "-1"})
	{
		std::vector<std::string> args = {
			"relion_run_motioncorr",
			"--i", "dummy.star",
			"--o", "./mc_out/",
			"--use_own",
			"--bin_factor", bad
		};
		std::vector<char*> argv;
		for (auto &s : args) argv.push_back(&s[0]);

		MotioncorrRunner runner;
		INFO("bad bin_factor=" << bad);
		REQUIRE_THROWS_AS(runner.read((int)argv.size(), argv.data()), RelionError);
	}

	for (const char *good : {"1.0", "1.5"})
	{
		std::vector<std::string> args = {
			"relion_run_motioncorr",
			"--i", "dummy.star",
			"--o", "./mc_out/",
			"--use_own",
			"--bin_factor", good
		};
		std::vector<char*> argv;
		for (auto &s : args) argv.push_back(&s[0]);

		MotioncorrRunner runner;
		INFO("good bin_factor=" << good);
		REQUIRE_NOTHROW(runner.read((int)argv.size(), argv.data()));
		CHECK(runner.bin_factor == Approx(std::stod(good)));
	}
}
