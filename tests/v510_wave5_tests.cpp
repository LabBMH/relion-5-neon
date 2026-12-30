// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Permanent Catch2 math-parity regression tests for RELION-5 Neon v5.1.0 Wave 5:
//   - PERF-09 (CPU): 3-tier runtime SIMD cpu_refine::projectActiveFused3D
//     (RELION_CPU_SIMD=scalar vs avx2 vs avx512) on 32^3 (pad=2) and 31^3 (pad=1)
//     synthetic 3D Projectors with random Fourier complex values, active pixels
//     spanning y < 0 and y >= 0, x >= 0 (exercising both xp >= 0 and xp < 0
//     Friedel-conjugate flips), CTF/invsigma2 weights, multiple Euler matrices,
//     and a fast scalar vs active-SIMD microbenchmark readout.
//   - Wave 5 neon_env_registry completeness check (RELION_MULTIBODY_BATCH,
//     RELION_MULTIBODY_STOCK_BUG_COMPAT, RELION_VDAM_GPU_MSTEP, RELION_CPU_SIMD).

#include "catch2/catch.hpp"

#include "src/backprojector.h"
#include "src/cpu_refine_kernels.h"
#include "src/euler.h"
#include "src/neon_env.h"
#include "src/neon_env_registry.h"
#include "src/acc/cuda/architecture_policy.h"
#include "src/projector.h"
#include "tests/test_helpers.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace
{

using ScopedWave5Env = neon_test::ScopedEnv;

double computePearsonCC(const std::vector<double> &a, const std::vector<double> &b)
{
	REQUIRE(a.size() == b.size());
	REQUIRE(!a.empty());
	const size_t n = a.size();
	double mean_a = 0.0;
	double mean_b = 0.0;
	for (size_t i = 0; i < n; i++)
	{
		mean_a += a[i];
		mean_b += b[i];
	}
	mean_a /= static_cast<double>(n);
	mean_b /= static_cast<double>(n);

	double num = 0.0;
	double da = 0.0;
	double db = 0.0;
	for (size_t i = 0; i < n; i++)
	{
		const double xa = a[i] - mean_a;
		const double xb = b[i] - mean_b;
		num += xa * xb;
		da += xa * xa;
		db += xb * xb;
	}
	const double denom = std::sqrt(da * db);
	return (denom > 0.0) ? (num / denom) : 0.0;
}

Projector buildRandomProjector3D(int box, float pad, uint64_t seed)
{
	Projector P(box, TRILINEAR, pad, 10, 2);
	P.ref_dim = 3;
	P.initialiseData(box);

	std::mt19937_64 rng(seed);
	std::uniform_real_distribution<double> dist(-2.5, 2.5);
	const size_t n_el = static_cast<size_t>(MULTIDIM_SIZE(P.data));
	for (size_t idx = 0; idx < n_el; idx++)
	{
		P.data.data[idx] = Complex(
			static_cast<RFLOAT>(dist(rng)),
			static_cast<RFLOAT>(dist(rng)));
	}
	return P;
}

const char *simdTierLabel(cpu_sa::SimdTier tier)
{
	switch (tier)
	{
		case cpu_sa::SIMD_AVX512: return "avx512";
		case cpu_sa::SIMD_AVX2:   return "avx2";
		default:                  return "scalar";
	}
}

} // namespace

TEST_CASE("Wave 5: neon_env_registry includes all Wave 5 runtime controls", "[v510][wave5][env]")
{
	std::size_t count = 0;
	const neon_env::RegistryEntry *entries = neon_env::registryEntries(count);
	REQUIRE(entries != nullptr);
	REQUIRE(count > 0);

	auto hasEntry = [&](const char *name) {
		for (std::size_t i = 0; i < count; ++i)
		{
			REQUIRE(entries[i].name != nullptr);
			if (std::strcmp(entries[i].name, name) == 0)
				return true;
		}
		return false;
	};

	CHECK(hasEntry("RELION_MULTIBODY_BATCH"));
	CHECK(hasEntry("RELION_MULTIBODY_STOCK_BUG_COMPAT"));
	CHECK(hasEntry("RELION_VDAM_GPU_MSTEP"));
	CHECK(hasEntry("RELION_CPU_SIMD"));
	CHECK(hasEntry("RELION_PASCAL_BP8"));
}

TEST_CASE("RELION_PASCAL_BP8 enables BP8 on compute capability 6.x only", "[pascal][bp8][env]")
{
	CHECK_FALSE(relion_cuda::allowsPascalBp8(6, 0));
	CHECK_FALSE(relion_cuda::allowsPascalBp8(6, -1));
	CHECK(relion_cuda::allowsPascalBp8(6, 1) == (relion_cuda::buildMajor == 0 || relion_cuda::buildMajor >= 6));
	CHECK(relion_cuda::allowsPascalBp8(6, 2) == relion_cuda::allowsPascalBp8(6, 1));
	CHECK_FALSE(relion_cuda::allowsPascalBp8(0, 1));
	CHECK_FALSE(relion_cuda::allowsPascalBp8(5, 1));
	CHECK_FALSE(relion_cuda::allowsPascalBp8(7, 1));
	CHECK_FALSE(relion_cuda::allowsPascalBp8(8, 1));
	CHECK_FALSE(relion_cuda::allowsVoltaPaths(6));

	{
		neon_test::ScopedEnv clear_sp("RELION_STOCK_PARITY", nullptr);
		neon_test::ScopedEnv unset_p("RELION_PASCAL_BP8", nullptr);
		CHECK(relion_cuda::pascalBp8Mode() == 1);
	}
	{
		neon_test::ScopedEnv clear_sp("RELION_STOCK_PARITY", nullptr);
		neon_test::ScopedEnv off_p("RELION_PASCAL_BP8", "0");
		CHECK(relion_cuda::pascalBp8Mode() == 0);
		CHECK_FALSE(relion_cuda::allowsPascalBp8(6, relion_cuda::pascalBp8Mode()));
	}
	{
		neon_test::ScopedEnv clear_sp("RELION_STOCK_PARITY", nullptr);
		neon_test::ScopedEnv chk_p("RELION_PASCAL_BP8", "2");
		CHECK(relion_cuda::pascalBp8Mode() == 2);
		CHECK(relion_cuda::allowsPascalBp8(6, relion_cuda::pascalBp8Mode()) ==
		      (relion_cuda::buildMajor == 0 || relion_cuda::buildMajor >= 6));
	}
	{
		neon_test::ScopedEnv sp("RELION_STOCK_PARITY", "1");
		neon_test::ScopedEnv chk_p("RELION_PASCAL_BP8", "2");
		CHECK(relion_cuda::pascalBp8Mode() == 0);
		CHECK_FALSE(relion_cuda::allowsPascalBp8(6, relion_cuda::pascalBp8Mode()));
	}
}

TEST_CASE("PERF-09: projectActiveFused3D scalar vs avx2 vs avx512 bit-tight parity & speedup", "[v510][wave5][perf09]")
{
	const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-12 : 1e-5;
	const double cc_tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-12 : 1e-5;

	struct CaseSpec
	{
		int box;
		float pad;
		uint64_t seed;
	};
	const CaseSpec specs[2] = {
		{32, 2.0f, 202605091ULL},
		{31, 1.0f, 202605092ULL}
	};

	struct EulerSpec
	{
		const char *label;
		double rot;
		double tilt;
		double psi;
	};
	const EulerSpec eulers[5] = {
		{"identity",  0.0,   0.0,   0.0},
		{"rot90",    90.0,  90.0,   0.0},
		{"flip180", 180.0,   0.0,   0.0},
		{"oblique1", 37.5,  64.25, 128.75},
		{"oblique2", -112.3, 131.7, 43.2}
	};

	ScopedWave5Env env_sp("RELION_STOCK_PARITY", "0");

	for (const CaseSpec &sp : specs)
	{
		const Projector P = buildRandomProjector3D(sp.box, sp.pad, sp.seed);
		const int ydim = sp.box;
		const int xdim = sp.box / 2 + 1;

		std::mt19937_64 rng(sp.seed ^ 0x9e3779b97f4a7c15ULL);
		std::uniform_real_distribution<double> ctf_dist(-1.25, 1.25);
		std::uniform_real_distribution<double> inv_dist(0.15, 3.5);
		std::uniform_int_distribution<int> drop_dist(0, 11);

		MultidimArray<RFLOAT> Fctf(ydim, xdim);
		MultidimArray<RFLOAT> Minv(ydim, xdim);
		const long int n_grid = MULTIDIM_SIZE(Minv);
		for (long int idx = 0; idx < n_grid; idx++)
		{
			Fctf.data[idx] = static_cast<RFLOAT>(ctf_dist(rng));
			Minv.data[idx] = (drop_dist(rng) == 0) ? static_cast<RFLOAT>(0.0)
			                                       : static_cast<RFLOAT>(inv_dist(rng));
		}

		cpu_refine::ActivePixelList act;
		act.build2D(ydim, xdim, Minv.data, /*include_all_inside_rmax=*/false);
		REQUIRE(act.n_act > 64);

		// Confirm active list spans y < 0, y > 0, and x >= 0
		bool has_neg_y = false, has_pos_y = false, has_zero_x = false, has_pos_x = false;
		for (int k = 0; k < act.n_act; k++)
		{
			if (act.py[k] < 0) has_neg_y = true;
			if (act.py[k] > 0) has_pos_y = true;
			if (act.px[k] == 0) has_zero_x = true;
			if (act.px[k] > 0) has_pos_x = true;
		}
		REQUIRE(has_neg_y);
		REQUIRE(has_pos_y);
		REQUIRE(has_zero_x);
		REQUIRE(has_pos_x);

		int total_pos_xp = 0;
		int total_neg_xp = 0;

		for (const EulerSpec &eu : eulers)
		{
			Matrix2D<RFLOAT> A;
			Euler_angles2matrix(
				static_cast<RFLOAT>(eu.rot),
				static_cast<RFLOAT>(eu.tilt),
				static_cast<RFLOAT>(eu.psi),
				A, false);

			// Count xp >= 0 and xp < 0 so we prove Friedel-conjugate flip path is exercised
			RFLOAT ainv[9];
			cpu_sa::computeScaledAinv3x3(A, static_cast<RFLOAT>(P.padding_factor), ainv);
			const double a00 = static_cast<double>(ainv[0]);
			const double a01 = static_cast<double>(ainv[1]);
			for (int k = 0; k < act.n_act; k++)
			{
				const double xp = a00 * static_cast<double>(act.px[k]) + a01 * static_cast<double>(act.py[k]);
				if (xp < 0.0) total_neg_xp++;
				else total_pos_xp++;
			}

			for (int use_ctf = 0; use_ctf < 2; use_ctf++)
			{
				const RFLOAT *fctf_ptr = use_ctf ? Fctf.data : nullptr;
				const double myscale = use_ctf ? 1.375 : 0.825;
				const size_t n_out = static_cast<size_t>(2 * act.n_act);

				std::vector<double> out_scalar(n_out, 0.0);
				double norm_scalar = -1.0, sum2_scalar = -1.0;
				{
					ScopedWave5Env env_simd("RELION_CPU_SIMD", "scalar");
					REQUIRE(cpu_sa::selectSimdTier() == cpu_sa::SIMD_SCALAR);
					cpu_refine::projectActiveFused3D(
						P, A, act, fctf_ptr, myscale,
						out_scalar.data(), norm_scalar, sum2_scalar);
				}
				REQUIRE(std::isfinite(norm_scalar));
				REQUIRE(std::isfinite(sum2_scalar));
				REQUIRE(sum2_scalar > 0.0);

				for (const char *tier_name : {"avx2", "avx512"})
				{
					std::vector<double> out_simd(n_out, 0.0);
					double norm_simd = -1.0, sum2_simd = -1.0;
					{
						ScopedWave5Env env_simd("RELION_CPU_SIMD", tier_name);
						cpu_refine::projectActiveFused3D(
							P, A, act, fctf_ptr, myscale,
							out_simd.data(), norm_simd, sum2_simd);
					}

					double max_abs_diff = 0.0;
					for (size_t i = 0; i < n_out; i++)
					{
						REQUIRE(std::isfinite(out_simd[i]));
						max_abs_diff = std::max(max_abs_diff, std::fabs(out_simd[i] - out_scalar[i]));
					}
					const double cc = computePearsonCC(out_scalar, out_simd);
					const double norm_diff = std::fabs(norm_simd - norm_scalar);
					const double sum2_diff = std::fabs(sum2_simd - sum2_scalar);

					INFO("box=" << sp.box << " pad=" << sp.pad << " euler=" << eu.label
					     << " ctf=" << use_ctf << " tier=" << tier_name
					     << " max_abs_diff=" << max_abs_diff << " cc=" << cc
					     << " norm_diff=" << norm_diff << " sum2_diff=" << sum2_diff);
					CHECK(max_abs_diff < tol);
					CHECK(cc == Approx(1.0).margin(cc_tol));
					CHECK(norm_diff <= tol * std::max(1.0, std::fabs(norm_scalar)));
					CHECK(sum2_diff <= tol * std::max(1.0, std::fabs(sum2_scalar)));
				}
			}
		}

		REQUIRE(total_pos_xp > 0);
		REQUIRE(total_neg_xp > 0);
	}

	// Quick timing microbenchmark printout: scalar vs active auto SIMD tier
	{
		const int N = 32;
		const Projector P = buildRandomProjector3D(N, 2.0f, 202605099ULL);
		const int ydim = N;
		const int xdim = N / 2 + 1;
		MultidimArray<RFLOAT> Fctf(ydim, xdim), Minv(ydim, xdim);
		for (long int idx = 0; idx < MULTIDIM_SIZE(Minv); idx++)
		{
			Fctf.data[idx] = static_cast<RFLOAT>(0.6 + 0.35 * std::sin(0.11 * static_cast<double>(idx)));
			Minv.data[idx] = static_cast<RFLOAT>(0.5 + 0.25 * std::cos(0.07 * static_cast<double>(idx)));
		}
		cpu_refine::ActivePixelList act;
		act.build2D(ydim, xdim, Minv.data, false);
		Matrix2D<RFLOAT> A;
		Euler_angles2matrix(37.5, 64.25, 128.75, A, false);

		std::vector<double> buf(static_cast<size_t>(2 * act.n_act), 0.0);
		constexpr int kWarmup = 20;
		constexpr int kReps = 500;
		volatile double sink = 0.0;

		double scalar_ms = 0.0;
		{
			ScopedWave5Env env_simd("RELION_CPU_SIMD", "scalar");
			double rn = 0.0, rs = 0.0;
			for (int r = 0; r < kWarmup; r++)
				cpu_refine::projectActiveFused3D(P, A, act, Fctf.data, 1.25, buf.data(), rn, rs);
			const auto t0 = std::chrono::steady_clock::now();
			double acc = 0.0;
			for (int r = 0; r < kReps; r++)
			{
				cpu_refine::projectActiveFused3D(P, A, act, Fctf.data, 1.25, buf.data(), rn, rs);
				acc += rn + rs;
			}
			const auto t1 = std::chrono::steady_clock::now();
			scalar_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
			sink = acc;
		}

		double active_simd_ms = 0.0;
		cpu_sa::SimdTier active_tier = cpu_sa::SIMD_SCALAR;
		{
			ScopedWave5Env env_simd("RELION_CPU_SIMD", nullptr);
			active_tier = cpu_sa::selectSimdTier();
			double rn = 0.0, rs = 0.0;
			for (int r = 0; r < kWarmup; r++)
				cpu_refine::projectActiveFused3D(P, A, act, Fctf.data, 1.25, buf.data(), rn, rs);
			const auto t0 = std::chrono::steady_clock::now();
			double acc = 0.0;
			for (int r = 0; r < kReps; r++)
			{
				cpu_refine::projectActiveFused3D(P, A, act, Fctf.data, 1.25, buf.data(), rn, rs);
				acc += rn + rs;
			}
			const auto t1 = std::chrono::steady_clock::now();
			active_simd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
			sink = sink + acc;
		}

		const double speedup = (active_simd_ms > 0.0) ? (scalar_ms / active_simd_ms) : 1.0;
		std::printf(
			"[PERF-09] projectActiveFused3D microbench (N=%d, pad=2, n_act=%d, reps=%d): "
			"scalar_ms=%.3f ms, active_simd_ms(%s)=%.3f ms (speedup=%.2fx)\n",
			N, act.n_act, kReps, scalar_ms, simdTierLabel(active_tier), active_simd_ms, speedup);
		std::fflush(stdout);
		CHECK(std::isfinite(static_cast<double>(sink)));
	}
}

TEST_CASE("PERF-09: projectActiveFused3D edge cases (n_act in {0,1,3,5,7}, pad=1.5, STOCK_PARITY=1)", "[v510][wave5][perf09]")
{
	const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-12 : 1e-5;
	const int box = 24;
	const float pad = 1.5f;
	const Projector P = buildRandomProjector3D(box, pad, 202605195ULL);
	const int ydim = box;
	const int xdim = box / 2 + 1;

	std::mt19937_64 rng(202605196ULL);
	std::uniform_real_distribution<double> ctf_dist(-1.5, 1.5);
	std::uniform_real_distribution<double> inv_dist(0.2, 2.5);

	MultidimArray<RFLOAT> Fctf(ydim, xdim);
	MultidimArray<RFLOAT> Minv(ydim, xdim);
	for (long int idx = 0; idx < MULTIDIM_SIZE(Minv); idx++)
	{
		Fctf.data[idx] = static_cast<RFLOAT>(ctf_dist(rng));
		Minv.data[idx] = static_cast<RFLOAT>(inv_dist(rng));
	}

	cpu_refine::ActivePixelList full_act;
	full_act.build2D(ydim, xdim, Minv.data, /*include_all_inside_rmax=*/false);
	REQUIRE(full_act.n_act >= 64);

	Matrix2D<RFLOAT> A;
	Euler_angles2matrix(37.5, 64.25, 128.75, A, false);

	// 1) RELION_STOCK_PARITY=1 must force cpu_refine::simdTier() == SIMD_SCALAR regardless of RELION_CPU_SIMD
	{
		ScopedWave5Env env_sp("RELION_STOCK_PARITY", "1");
		for (const char *req : {"avx512", "avx2", "scalar"})
		{
			ScopedWave5Env env_simd("RELION_CPU_SIMD", req);
			CHECK(cpu_refine::simdTier() == cpu_sa::SIMD_SCALAR);
		}
		{
			ScopedWave5Env env_simd("RELION_CPU_SIMD", nullptr);
			CHECK(cpu_refine::simdTier() == cpu_sa::SIMD_SCALAR);
		}

		// Verify 8-arg projectActiveFused3D under STOCK_PARITY=1 matches explicit scalar bit-for-bit
		ScopedWave5Env env_simd("RELION_CPU_SIMD", "avx512");
		std::vector<double> out_sp(static_cast<size_t>(2 * full_act.n_act), 0.0);
		std::vector<double> out_sc(static_cast<size_t>(2 * full_act.n_act), 0.0);
		double norm_sp = -1.0, sum2_sp = -1.0, norm_sc = -1.0, sum2_sc = -1.0;
		cpu_refine::projectActiveFused3D(P, A, full_act, Fctf.data, 1.125, out_sp.data(), norm_sp, sum2_sp);
		cpu_refine::projectActiveFused3DScalar(P, A, full_act, Fctf.data, 1.125, out_sc.data(), norm_sc, sum2_sc);
		CHECK(norm_sp == norm_sc);
		CHECK(sum2_sp == sum2_sc);
		for (size_t i = 0; i < out_sp.size(); i++)
			CHECK(out_sp[i] == out_sc[i]);
	}

	// 2) Full active list with non-integer pad=1.5f across scalar vs avx2 vs avx512
	{
		ScopedWave5Env env_sp("RELION_STOCK_PARITY", "0");
		const size_t n_out = static_cast<size_t>(2 * full_act.n_act);
		for (int use_ctf = 0; use_ctf < 2; use_ctf++)
		{
			const RFLOAT *fctf_ptr = use_ctf ? Fctf.data : nullptr;
			const double myscale = use_ctf ? 1.3 : 0.75;
			std::vector<double> out_sc(n_out, 0.0);
			double norm_sc = -1.0, sum2_sc = -1.0;
			cpu_refine::projectActiveFused3D(
				P, A, full_act, fctf_ptr, myscale,
				out_sc.data(), norm_sc, sum2_sc, cpu_sa::SIMD_SCALAR);
			REQUIRE(std::isfinite(norm_sc));
			REQUIRE(sum2_sc > 0.0);

			for (cpu_sa::SimdTier tier : {cpu_sa::SIMD_AVX2, cpu_sa::SIMD_AVX512})
			{
				std::vector<double> out_t(n_out, 0.0);
				double norm_t = -1.0, sum2_t = -1.0;
				cpu_refine::projectActiveFused3D(
					P, A, full_act, fctf_ptr, myscale,
					out_t.data(), norm_t, sum2_t, tier);
				double max_abs_diff = 0.0;
				for (size_t i = 0; i < n_out; i++)
				{
					REQUIRE(std::isfinite(out_t[i]));
					max_abs_diff = std::max(max_abs_diff, std::fabs(out_t[i] - out_sc[i]));
				}
				INFO("pad=1.5f full n_act=" << full_act.n_act << " ctf=" << use_ctf
				     << " tier=" << simdTierLabel(tier) << " max_abs_diff=" << max_abs_diff);
				CHECK(max_abs_diff < tol);
				CHECK(std::fabs(norm_t - norm_sc) <= tol * std::max(1.0, std::fabs(norm_sc)));
				CHECK(std::fabs(sum2_t - sum2_sc) <= tol * std::max(1.0, std::fabs(sum2_sc)));
			}
		}
	}

	// 3) Tail-only & empty active pixel counts: n_act in {0, 1, 3, 5, 7} on pad=1.5f
	{
		ScopedWave5Env env_sp("RELION_STOCK_PARITY", "0");

		// Select 7 representative indices spanning y < 0, y > 0, and both xp < 0 and xp >= 0
		std::vector<int> picked;
		RFLOAT ainv[9];
		cpu_sa::computeScaledAinv3x3(A, static_cast<RFLOAT>(P.padding_factor), ainv);
		const double a00 = static_cast<double>(ainv[0]);
		const double a01 = static_cast<double>(ainv[1]);
		int neg_cnt = 0, pos_cnt = 0;
		for (int k = 0; k < full_act.n_act && (int)picked.size() < 7; k++)
		{
			const double xp = a00 * static_cast<double>(full_act.px[k]) + a01 * static_cast<double>(full_act.py[k]);
			if (xp < 0.0 && neg_cnt < 4)
			{
				picked.push_back(k);
				neg_cnt++;
			}
			else if (xp >= 0.0 && pos_cnt < 3)
			{
				picked.push_back(k);
				pos_cnt++;
			}
		}
		REQUIRE(picked.size() == 7);

		const int counts[5] = {0, 1, 3, 5, 7};
		for (int n_sub : counts)
		{
			cpu_refine::ActivePixelList sub_act;
			sub_act.f_zdim = 1;
			sub_act.f_ydim = ydim;
			sub_act.f_xdim = xdim;
			sub_act.n_act = n_sub;
			for (int i = 0; i < n_sub; i++)
			{
				const int src = picked[static_cast<size_t>(i)];
				sub_act.flat_idx.push_back(full_act.flat_idx[src]);
				sub_act.px.push_back(full_act.px[src]);
				sub_act.py.push_back(full_act.py[src]);
				sub_act.w_full.push_back(full_act.w_full[src]);
				sub_act.w_half.push_back(full_act.w_half[src]);
			}

			for (int use_ctf = 0; use_ctf < 2; use_ctf++)
			{
				const RFLOAT *fctf_ptr = use_ctf ? Fctf.data : nullptr;
				const double myscale = use_ctf ? 1.25 : 0.9;
				const size_t n_out = static_cast<size_t>(2 * n_sub);
				constexpr double kGuard = -98765.4321;

				std::vector<double> out_sc(n_out + 2, kGuard);
				double norm_sc = 123.0, sum2_sc = 456.0;
				cpu_refine::projectActiveFused3D(
					P, A, sub_act, fctf_ptr, myscale,
					(n_sub > 0) ? out_sc.data() : nullptr,
					norm_sc, sum2_sc, cpu_sa::SIMD_SCALAR);

				if (n_sub == 0)
				{
					CHECK(norm_sc == 0.0);
					CHECK(sum2_sc == 0.0);
				}

				for (cpu_sa::SimdTier tier : {cpu_sa::SIMD_AVX2, cpu_sa::SIMD_AVX512})
				{
					std::vector<double> out_t(n_out + 2, kGuard);
					double norm_t = 123.0, sum2_t = 456.0;
					cpu_refine::projectActiveFused3D(
						P, A, sub_act, fctf_ptr, myscale,
						(n_sub > 0) ? out_t.data() : nullptr,
						norm_t, sum2_t, tier);

					INFO("edge n_act=" << n_sub << " pad=1.5f ctf=" << use_ctf
					     << " tier=" << simdTierLabel(tier));
					if (n_sub == 0)
					{
						CHECK(norm_t == 0.0);
						CHECK(sum2_t == 0.0);
					}
					else
					{
						double max_abs_diff = 0.0;
						for (size_t i = 0; i < n_out; i++)
						{
							REQUIRE(std::isfinite(out_t[i]));
							max_abs_diff = std::max(max_abs_diff, std::fabs(out_t[i] - out_sc[i]));
						}
						CHECK(max_abs_diff < tol);
						CHECK(std::fabs(norm_t - norm_sc) <= tol * std::max(1.0, std::fabs(norm_sc)));
						CHECK(std::fabs(sum2_t - sum2_sc) <= tol * std::max(1.0, std::fabs(sum2_sc)));
						// Guard elements past 2*n_act must remain untouched
						CHECK(out_t[n_out] == kGuard);
						CHECK(out_t[n_out + 1] == kGuard);
					}
				}
			}
		}
	}
}

TEST_CASE("PERF-04: BackProjector::getSecondMoment handles empty data_other without SIGSEGV", "[v510][wave5][perf04]")
{
	BackProjector bp(16, 3, "C1", TRILINEAR, 2, 10, 0, 1.9, 15, 2, false);
	bp.initZeros(8);

	MultidimArray<Complex> mom(bp.data);
	MultidimArray<Complex> data_other(bp.data);
	std::mt19937_64 rng(202605041ULL);
	std::uniform_real_distribution<double> dist(-2.0, 2.0);
	std::uniform_real_distribution<double> pdist(0.1, 3.0);

	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(bp.data)
	{
		DIRECT_MULTIDIM_ELEM(bp.data, n) = Complex(static_cast<RFLOAT>(dist(rng)), static_cast<RFLOAT>(dist(rng)));
		DIRECT_MULTIDIM_ELEM(data_other, n) = Complex(static_cast<RFLOAT>(dist(rng)), static_cast<RFLOAT>(dist(rng)));
		DIRECT_MULTIDIM_ELEM(mom, n) = Complex(static_cast<RFLOAT>(pdist(rng)), static_cast<RFLOAT>(0.0));
	}
	MultidimArray<Complex> mom_init = mom;

	// 1. Empty dummy data_other (serial single-set fallback): must NOT SIGSEGV and must match norm(d)
	const RFLOAT lam = static_cast<RFLOAT>(0.999);
	MultidimArray<Complex> empty_other;
	REQUIRE(empty_other.data == nullptr);
	bp.getSecondMoment(mom, empty_other, lam, 1);

	const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-12 : 1e-5;
	int checked_inside = 0;
	FOR_ALL_ELEMENTS_IN_ARRAY3D(bp.data)
	{
		if (k * k + i * i + j * j < bp.r_max * bp.r_max * bp.padding_factor * bp.padding_factor)
		{
			const Complex d = A3D_ELEM(bp.data, k, i, j);
			const double expected = (double)lam * (double)A3D_ELEM(mom_init, k, i, j).real
			                      + (1.0 - (double)lam) * ((double)d.real * (double)d.real + (double)d.imag * (double)d.imag);
			CHECK(std::fabs((double)A3D_ELEM(mom, k, i, j).real - expected) <= tol * std::max(1.0, std::fabs(expected)));
			CHECK(A3D_ELEM(mom, k, i, j).imag == static_cast<RFLOAT>(0.0));
			checked_inside++;
		}
	}
	REQUIRE(checked_inside > 100);

	// 2. Non-empty data_other (paired half-set): must match norm(o - d) / (norm((o + d)/2) + 1e-12)
	mom = mom_init;
	bp.getSecondMoment(mom, data_other, lam, 1);
	FOR_ALL_ELEMENTS_IN_ARRAY3D(bp.data)
	{
		if (k * k + i * i + j * j < bp.r_max * bp.r_max * bp.padding_factor * bp.padding_factor)
		{
			const Complex d = A3D_ELEM(bp.data, k, i, j);
			const Complex o = A3D_ELEM(data_other, k, i, j);
			const double nr = (double)o.real - (double)d.real;
			const double ni = (double)o.imag - (double)d.imag;
			const double sr = 0.5 * ((double)o.real + (double)d.real);
			const double si = 0.5 * ((double)o.imag + (double)d.imag);
			const double expected = (double)lam * (double)A3D_ELEM(mom_init, k, i, j).real
			                      + (1.0 - (double)lam) * ((nr * nr + ni * ni) / (sr * sr + si * si + 1e-12));
			CHECK(std::fabs((double)A3D_ELEM(mom, k, i, j).real - expected) <= tol * std::max(1.0, std::fabs(expected)));
			CHECK(A3D_ELEM(mom, k, i, j).imag == static_cast<RFLOAT>(0.0));
		}
	}
}
