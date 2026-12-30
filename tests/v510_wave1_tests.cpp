// SPDX-License-Identifier: GPL-2.0-or-later
// Permanent Catch2 unit regression tests for RELION-5 Neon v5.1.0 Wave 1B & 1C fixes.

#include "catch2/catch.hpp"
#include "src/float16.h"
#include "src/fftw.h"
#include "src/mrcs_writer.h"
#include "src/pool_prefetch.h"
#include "src/sys_ram_util.h"
#include "src/ctf.h"
#include "src/jaz/math/fft.h"
#include "src/jaz/tomography/prediction.h"
#include "src/jaz/tomography/tomogram.h"
#include "tests/test_helpers.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace
{
using ScopedEnvVar = neon_test::ScopedEnv;
} // anonymous namespace

TEST_CASE("v510 float16 subnormals and AVX2+F16C bulk equivalence", "[v510][wave1][float16]")
{
	// 1. Exhaustively test ALL 65,536 binary16 bit patterns for half2float (including all 2046 subnormals!)
	std::vector<float16> all_h(65536);
	for (uint32_t bits = 0; bits < 65536; ++bits)
	{
		uint16_t b16 = static_cast<uint16_t>(bits);
		std::memcpy(&all_h[bits], &b16, sizeof(b16));
	}

	std::vector<float> bulk_f(65536, 0.0f);
	convertHalfToFloat(all_h.data(), bulk_f.data(), 65536);

	int nonzero_subnormals = 0;
	for (uint32_t bits = 0; bits < 65536; ++bits)
	{
		const float scalar_v = half2float(all_h[bits]);
		const float bulk_v = bulk_f[bits];
		const uint32_t exp_bits = (bits >> 10) & 0x1Fu;
		const uint32_t frac_bits = bits & 0x3FFu;
		if (exp_bits == 0 && frac_bits != 0)
		{
			// Exact IEEE-754 binary16 subnormal: (-1)^sign * frac * 2^-24
			const float expected = ((bits & 0x8000u) ? -1.0f : 1.0f) * std::ldexp(static_cast<float>(frac_bits), -24);
			REQUIRE(scalar_v == expected);
			REQUIRE(bulk_v == expected);
			nonzero_subnormals++;
		}
		else if (exp_bits == 0x1Fu && frac_bits != 0)
		{
			REQUIRE(std::isnan(scalar_v));
			REQUIRE(std::isnan(bulk_v));
		}
		else
		{
			uint32_t sb = 0, bb = 0;
			std::memcpy(&sb, &scalar_v, 4);
			std::memcpy(&bb, &bulk_v, 4);
			REQUIRE(sb == bb);
		}
	}
	REQUIRE(nonzero_subnormals == 2046);

	// 2. Test float -> half round-trip on subnormals, normals, overflow clamp (+/-65504), +/-0, +/-Inf, NaN
	std::vector<float> test_f = {
		0.0f, -0.0f,
		std::ldexp(1.0f, -24), -std::ldexp(1.0f, -24),         // min subnormal
		std::ldexp(1023.0f, -24), -std::ldexp(1023.0f, -24),   // max subnormal
		std::ldexp(1.0f, -14), -std::ldexp(1.0f, -14),         // min normal
		std::ldexp(0.5f, -24),                                 // tie-to-even -> 0
		std::ldexp(1.5f, -24),                                 // tie-to-even -> 2 * 2^-24
		1.0f, -1.0f, 3.1415926f, -42.5f,
		65504.0f, -65504.0f,
		65520.0f, -65520.0f, 100000.0f, -1e20f,                // finite overflow -> clamped +/-65504
		std::numeric_limits<float>::infinity(),
		-std::numeric_limits<float>::infinity(),
		std::numeric_limits<float>::quiet_NaN()
	};
	// Pad to >32 elements so AVX2+F16C vector loop + tail loop both execute
	for (int i = 0; i < 40; ++i)
		test_f.push_back(std::ldexp(static_cast<float>(i + 1), -24));

	std::vector<float16> bulk_h(test_f.size());
	convertFloatToHalf(test_f.data(), bulk_h.data(), test_f.size());
	for (size_t i = 0; i < test_f.size(); ++i)
	{
		float16 sh = float2half(test_f[i]);
		if (std::isnan(test_f[i]))
		{
			REQUIRE(std::isnan(half2float(sh)));
			REQUIRE(std::isnan(half2float(bulk_h[i])));
		}
		else
		{
			uint16_t sb = 0, bb = 0;
			std::memcpy(&sb, &sh, 2);
			std::memcpy(&bb, &bulk_h[i], 2);
			REQUIRE(sb == bb);
			if (std::isfinite(test_f[i]) && std::fabs(test_f[i]) > 65504.0f)
			{
				REQUIRE(std::fabs(half2float(bulk_h[i])) == 65504.0f);
			}
		}
	}
}

TEST_CASE("v510 float16 convertDoubleToHalf and convertHalfToDouble FP64 clamp and AVX2 parity", "[v510][wave1][float16]")
{
	// 1. Exhaustive half -> double equivalence across all 65,536 binary16 patterns
	std::vector<float16> all_h(65536);
	for (uint32_t bits = 0; bits < 65536; ++bits)
		all_h[bits] = static_cast<float16>(bits);

	std::vector<double> bulk_d(65536, 0.0);
	convertHalfToDouble(all_h.data(), bulk_d.data(), 65536);

	for (uint32_t bits = 0; bits < 65536; ++bits)
	{
		const double scalar_v = static_cast<double>(half2float(all_h[bits]));
		const double bulk_v = bulk_d[bits];
		if (std::isnan(scalar_v))
		{
			REQUIRE(std::isnan(bulk_v));
		}
		else
		{
			uint64_t sb = 0, bb = 0;
			std::memcpy(&sb, &scalar_v, 8);
			std::memcpy(&bb, &bulk_v, 8);
			REQUIRE(sb == bb);
		}
	}

	// 2. double -> half FP64 finite clamp (+/-1e100, +/-1e308, +/-65536 -> +/-65504 [0x7bff/0xfbff]),
	//    +/-Inf preserved, NaN preserved, -0.0 preserved (0x8000), subnormals bit-exact.
	//    Length is non-multiple of 8 (>32) so both AVX2+F16C vector loop AND scalar tail execute!
	std::vector<double> test_d = {
		0.0, -0.0,
		std::ldexp(1.0, -24), -std::ldexp(1.0, -24),         // min subnormal (0x0001 / 0x8001)
		std::ldexp(1.0, -25), -std::ldexp(1.0, -25),         // half of min subnormal -> tie-to-even 0
		std::ldexp(1.5, -24), -std::ldexp(1.5, -24),         // tie-to-even -> 2 * 2^-24 (0x0002 / 0x8002)
		std::ldexp(1.0, -15), -std::ldexp(1.0, -15),         // mid subnormal (0x0200 / 0x8200)
		std::ldexp(1023.0, -24), -std::ldexp(1023.0, -24),   // max subnormal (0x03ff / 0x83ff)
		std::ldexp(1.0, -14), -std::ldexp(1.0, -14),         // min normal (0x0400 / 0x8400)
		1.0, -1.0, 3.141592653589793, -42.5,
		65504.0, -65504.0,
		65504.5, -65504.5,
		65536.0, -65536.0,
		1e100, -1e100,
		1e308, -1e308,
		std::numeric_limits<double>::infinity(),
		-std::numeric_limits<double>::infinity(),
		std::numeric_limits<double>::quiet_NaN()
	};
	// Append extra elements (including finite FP64 overflows and -0.0 in the scalar tail!)
	for (int i = 0; i < 10; ++i)
		test_d.push_back(std::ldexp(static_cast<double>(i + 1), -24));
	test_d.push_back(1e100);
	test_d.push_back(-1e308);
	test_d.push_back(-0.0);
	REQUIRE((test_d.size() % 8) != 0);
	REQUIRE(test_d.size() > 32);

	std::vector<float16> bulk_h(test_d.size(), 0);
	std::vector<float16> via_t_h(test_d.size(), 0);
	convertDoubleToHalf(test_d.data(), bulk_h.data(), test_d.size());
	convertTToHalf(test_d.data(), via_t_h.data(), test_d.size());

	for (size_t i = 0; i < test_d.size(); ++i)
	{
		const double d = test_d[i];
		const float16 sh = double2half(d);
		if (std::isnan(d))
		{
			REQUIRE(std::isnan(half2float(sh)));
			REQUIRE(std::isnan(half2float(bulk_h[i])));
			REQUIRE(std::isnan(half2float(via_t_h[i])));
		}
		else
		{
			REQUIRE(bulk_h[i] == sh);
			REQUIRE(via_t_h[i] == sh);
			if (std::isinf(d))
			{
				REQUIRE(bulk_h[i] == (d > 0 ? static_cast<float16>(0x7c00u) : static_cast<float16>(0xfc00u)));
			}
			else if (d > 65504.0)
			{
				REQUIRE(bulk_h[i] == static_cast<float16>(0x7bffu));
			}
			else if (d < -65504.0)
			{
				REQUIRE(bulk_h[i] == static_cast<float16>(0xfbffu));
			}
		}
	}
	// Spot-check exact bit patterns for -0.0 and subnormals
	REQUIRE(bulk_h[0] == static_cast<float16>(0x0000u));
	REQUIRE(bulk_h[1] == static_cast<float16>(0x8000u));
	REQUIRE(bulk_h[2] == static_cast<float16>(0x0001u));
	REQUIRE(bulk_h[4] == static_cast<float16>(0x0000u));
	REQUIRE(bulk_h[8] == static_cast<float16>(0x0200u));
	REQUIRE(bulk_h.back() == static_cast<float16>(0x8000u));
}

TEST_CASE("v510 float16 cpuSupportsAvx2F16c honors CPUID detection, RELION_STOCK_PARITY, and RELION_CPU_SIMD", "[v510][wave1][float16]")
{
	{
		ScopedEnvVar parity("RELION_STOCK_PARITY", "1");
		ScopedEnvVar simd("RELION_CPU_SIMD", "avx2");
		CHECK_FALSE(relion_f16::cpuSupportsAvx2F16c());
	}
	for (const char *mode : {"0", "scalar", "SCALAR"})
	{
		ScopedEnvVar parity("RELION_STOCK_PARITY", "0");
		ScopedEnvVar simd("RELION_CPU_SIMD", mode);
		CHECK_FALSE(relion_f16::cpuSupportsAvx2F16c());
	}
#if RELION_FLOAT16_HAS_X86_DISPATCH && defined(__linux__)
	{
		ScopedEnvVar parity("RELION_STOCK_PARITY", nullptr);
		ScopedEnvVar simd("RELION_CPU_SIMD", nullptr);
		std::ifstream cpuinfo("/proc/cpuinfo");
		std::string line;
		bool seen_flags = false;
		bool has_avx = false;
		bool has_avx2 = false;
		bool has_f16c = false;
		while (std::getline(cpuinfo, line))
		{
			if (line.compare(0, 5, "flags") == 0)
			{
				seen_flags = true;
				std::istringstream iss(line);
				std::string tok;
				while (iss >> tok)
				{
					if (tok == "avx")  has_avx = true;
					if (tok == "avx2") has_avx2 = true;
					if (tok == "f16c") has_f16c = true;
				}
				break;
			}
		}
		if (seen_flags)
			CHECK(relion_f16::cpuSupportsAvx2F16c() == (has_avx && has_avx2 && has_f16c));
	}
#endif
}

TEST_CASE("v510 lowPassFilterMap filter_edge_width=0 produces finite sharp step", "[v510][wave1][fftw]")
{
	MultidimArray<RFLOAT> vol(16, 16, 16);
	vol.setXmippOrigin();
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(vol)
	{
		DIRECT_MULTIDIM_ELEM(vol, n) = std::sin(0.3 * (double)n) + std::cos(0.7 * (double)n);
	}
	// Previously divided 0.0 / 0.0 = NaN on 100% of voxels when filter_edge_width == 0
	lowPassFilterMap(vol, 8.0, 2.0, 0);
	int nan_cnt = 0;
	double energy = 0.0;
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(vol)
	{
		RFLOAT v = DIRECT_MULTIDIM_ELEM(vol, n);
		if (!std::isfinite(v)) nan_cnt++;
		energy += (double)v * (double)v;
	}
	REQUIRE(nan_cnt == 0);
	REQUIRE(energy > 0.0);
}

TEST_CASE("v510 Prediction::computeCroppedCCs odd s_act guard and opt=1 vs opt=0 parity", "[v510][wave1][tomo]")
{
	ScopedEnvVar tomo_opt_guard("RELION_TOMO_CPU_OPT");

	auto runCroppedCC = [&](int boxSize, double paddingFactor, int maxRange, int optMode) {
		tomo_opt_guard.set(optMode ? "1" : "0");

		const int s = boxSize;
		const int sh = s / 2 + 1;
		const double angpix = 2.0;

		ParticleSet ds;
		ds.hasMotion = false;
		ds.optTable.addObject();
		ds.optTable.setValue(EMDL_IMAGE_OPTICS_GROUP, 1);
		ds.optTable.setValue(EMDL_TOMO_TILT_SERIES_PIXEL_SIZE, angpix);

		ds.partTable.addObject();
		ds.partTable.setValue(EMDL_IMAGE_OPTICS_GROUP, 1);
		ds.partTable.setValue(EMDL_PARTICLE_RANDOM_SUBSET, 1);
		ds.partTable.setValue(EMDL_IMAGE_COORD_X, 32.0);
		ds.partTable.setValue(EMDL_IMAGE_COORD_Y, 32.0);
		ds.partTable.setValue(EMDL_IMAGE_COORD_Z, 32.0);
		ds.partTable.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, 0.0);
		ds.partTable.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, 0.0);
		ds.partTable.setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, 0.0);
		ds.partTable.setValue(EMDL_ORIENT_ROT, 15.0);
		ds.partTable.setValue(EMDL_ORIENT_TILT, 25.0);
		ds.partTable.setValue(EMDL_ORIENT_PSI, 35.0);

		Tomogram tomo;
		tomo.hasOptics = true;
		tomo.hasImage = true;
		tomo.hasDeformations = false;
		tomo.hasMatrices = true;
		tomo.optics.pixelSize = angpix;
		tomo.imageSize = gravis::i2Vector(64, 64);
		tomo.w0 = 64;
		tomo.h0 = 64;
		tomo.d0 = 64;
		tomo.centre = gravis::d3Vector(32.0, 32.0, 32.0);
		tomo.frameCount = 1;
		tomo.handedness = -1.0;
		tomo.fractionalDose = 1.0;
		tomo.BfactorPerElectronDose = 0.0;
		tomo.defocusSlope = 0.0;
		tomo.stack = BufferedImage<float>(64, 64, 1);
		for (int y = 0; y < 64; ++y)
		{
			for (int x = 0; x < 64; ++x)
			{
				const double dx = x - 32.0;
				const double dy = y - 32.0;
				tomo.stack(x, y, 0) = static_cast<float>(
					std::exp(-(dx * dx + dy * dy) / 18.0) + 0.3 * std::cos(0.4 * dx + 0.3 * dy));
			}
		}
		tomo.projectionMatrices.resize(1);
		tomo.setProjectionMatrix(0, 0.0, 0.0, 0.0, 0.0, 0.0);
		tomo.centralCTFs.resize(1);
		tomo.centralCTFs[0].setValues(15000.0, 14500.0, 20.0, 300.0, 2.7, 0.07, 0.0, 1.0, 0.0);

		AberrationsCache abCache(ds.optTable, s, angpix);

		TomoReferenceMap refMap;
		refMap.image_real.resize(2);
		refMap.image_FS.resize(2);
		for (int h = 0; h < 2; ++h)
		{
			refMap.image_real[h] = BufferedImage<float>(s, s, s);
			const double c = s / 2.0;
			for (int z = 0; z < s; ++z)
			for (int y = 0; y < s; ++y)
			for (int x = 0; x < s; ++x)
			{
				const double r2 = (x - c) * (x - c) + (y - c) * (y - c) + (z - c) * (z - c);
				refMap.image_real[h](x, y, z) = static_cast<float>(
					std::exp(-r2 / 12.0) + 0.25 * std::exp(-((x - c + 2.0) * (x - c + 2.0) + (y - c - 1.5) * (y - c - 1.5) + (z - c) * (z - c)) / 6.0));
			}
			FFT::FourierTransform(refMap.image_real[h], refMap.image_FS[h], FFT::Both);
		}

		BufferedImage<float> freqWeights(sh, s, 1);
		BufferedImage<float> doseWeights(sh, s, 1);
		freqWeights.fill(1.0f);
		doseWeights.fill(1.0f);
		BufferedImage<int> xRanges(s, 1);
		xRanges.fill(sh);

		std::vector<ParticleIndex> partIndices = { ParticleIndex(0) };
		std::vector<int> sequence = { 0 };
		return Prediction::computeCroppedCCs(
			ds, partIndices, tomo, abCache, refMap,
			freqWeights, doseWeights, sequence, xRanges,
			maxRange, /*flip_value=*/false, /*num_threads=*/1,
			paddingFactor, Prediction::OwnHalf, /*verbose=*/false);
	};

	// 1. Even s_act = 24 (boxSize=16, paddingFactor=1.5, maxRange=2 -> diam=12, border=6):
	//    Verify RELION_TOMO_CPU_OPT=1 fused crop matches stock RELION_TOMO_CPU_OPT=0.
	auto cc_even_opt = runCroppedCC(16, 1.5, 2, 1);
	auto cc_even_ref = runCroppedCC(16, 1.5, 2, 0);
	REQUIRE(cc_even_opt.size() == 1);
	REQUIRE(cc_even_opt[0].xdim == 12);
	REQUIRE(cc_even_opt[0].ydim == 12);
	double max_diff = 0.0;
	double energy_even = 0.0;
	for (int y = 0; y < 12; ++y)
	{
		for (int x = 0; x < 12; ++x)
		{
			const double vo = cc_even_opt[0](x, y, 0);
			const double vr = cc_even_ref[0](x, y, 0);
			REQUIRE(std::isfinite(vo));
			REQUIRE(std::isfinite(vr));
			if (x < 3 || x >= 9 || y < 3 || y >= 9)
			{
				REQUIRE(vo == 0.0);
				REQUIRE(vr == 0.0);
			}
			else
			{
				energy_even += vo * vo;
			}
			max_diff = std::max(max_diff, std::fabs(vo - vr));
		}
	}
	REQUIRE(energy_even > 0.0);
	REQUIRE(max_diff < 1e-4);

	// 2. Odd s_act = 27 (boxSize=18, paddingFactor=1.5, maxRange=2 -> diam=12, border=7, w0=13 != diam):
	//    Exercises the NEON-S1-05 fallback branch cleanly without out-of-bounds access.
	auto cc_odd_fallback = runCroppedCC(18, 1.5, 2, 1);
	REQUIRE(cc_odd_fallback.size() == 1);
	REQUIRE(cc_odd_fallback[0].xdim == 12);
	REQUIRE(cc_odd_fallback[0].ydim == 12);
	double energy_odd_fb = 0.0;
	for (int y = 0; y < 12; ++y)
	{
		for (int x = 0; x < 12; ++x)
		{
			const double v = cc_odd_fallback[0](x, y, 0);
			REQUIRE(std::isfinite(v));
			if (x < 3 || x >= 9 || y < 3 || y >= 9)
				REQUIRE(v == 0.0);
			else
				energy_odd_fb += v * v;
		}
	}
	REQUIRE(energy_odd_fb > 0.0);

	// 3. Odd s_act = 27 with exact w0 == diam (boxSize=18, paddingFactor=1.5, maxRange=1 -> diam=9, border=9):
	auto cc_odd_fast = runCroppedCC(18, 1.5, 1, 1);
	REQUIRE(cc_odd_fast.size() == 1);
	REQUIRE(cc_odd_fast[0].xdim == 9);
	REQUIRE(cc_odd_fast[0].ydim == 9);
	double energy_odd_fast = 0.0;
	for (int y = 0; y < 9; ++y)
	{
		for (int x = 0; x < 9; ++x)
		{
			const double v = cc_odd_fast[0](x, y, 0);
			REQUIRE(std::isfinite(v));
			if (x < 3 || x >= 6 || y < 3 || y >= 6)
				REQUIRE(v == 0.0);
			else
				energy_odd_fast += v * v;
		}
	}
	REQUIRE(energy_odd_fast > 0.0);
}

TEST_CASE("v510 RAM query honors SLURM_MEM_PER_NODE cap", "[v510][wave1][ram]")
{
	ScopedEnvVar g_node("SLURM_MEM_PER_NODE");
	ScopedEnvVar g_cpu("SLURM_MEM_PER_CPU");
	ScopedEnvVar g_on_node("SLURM_CPUS_ON_NODE");
	ScopedEnvVar g_per_task("SLURM_CPUS_PER_TASK");
	ScopedEnvVar g_ntasks("SLURM_NTASKS_PER_NODE");

	g_node.set("128"); // 128 MiB
	g_cpu.set(nullptr);
	const size_t avail_w = relion_io::getAvailableRamBytes();
	const size_t avail_p = PoolPrefetch::queryAvailableRamBytes();

	REQUIRE(avail_w > 0);
	REQUIRE(avail_w <= 128ULL * 1024ULL * 1024ULL);
	REQUIRE(avail_p > 0);
	REQUIRE(avail_p <= 128ULL * 1024ULL * 1024ULL);
}

TEST_CASE("v510 relion_sys_ram querySlurmAvailBytes computes node-wide SLURM_MEM_PER_CPU", "[v510][wave1][ram]")
{
	ScopedEnvVar g_node("SLURM_MEM_PER_NODE");
	ScopedEnvVar g_cpu("SLURM_MEM_PER_CPU");
	ScopedEnvVar g_on_node("SLURM_CPUS_ON_NODE");
	ScopedEnvVar g_per_task("SLURM_CPUS_PER_TASK");
	ScopedEnvVar g_ntasks("SLURM_NTASKS_PER_NODE");

	constexpr uint64_t kMiB = 1024ULL * 1024ULL;

	// 1. SLURM_CPUS_ON_NODE takes precedence over SLURM_CPUS_PER_TASK (node-wide allocation)
	g_node.set(nullptr);
	g_cpu.set("2000");
	g_on_node.set("16");
	g_per_task.set("4");
	g_ntasks.set(nullptr);
	REQUIRE(relion_sys_ram::querySlurmAvailBytes() == 16ULL * 2000ULL * kMiB);

	// 2. When SLURM_CPUS_ON_NODE is unset, fall back to SLURM_CPUS_PER_TASK * leading int(SLURM_NTASKS_PER_NODE)
	g_on_node.set(nullptr);
	g_per_task.set("4");
	g_ntasks.set("3(x2)");
	REQUIRE(relion_sys_ram::querySlurmAvailBytes() == 12ULL * 2000ULL * kMiB);

	// 3. When both SLURM_CPUS_ON_NODE and SLURM_NTASKS_PER_NODE are unset, use SLURM_CPUS_PER_TASK
	g_ntasks.set(nullptr);
	REQUIRE(relion_sys_ram::querySlurmAvailBytes() == 4ULL * 2000ULL * kMiB);
}
