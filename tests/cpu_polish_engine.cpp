// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
// CPU polishing engine: worker-count policy, RAM-budget capping, socket/core
// placement planner, cropped-CC cubic eval safety, and TIFF format probing.
#include <catch2/catch.hpp>
#include "src/jaz/single_particle/interpolation.h"
#include "src/jaz/single_particle/motion/m11_affinity.h"
#include "src/jaz/single_particle/motion/m11_fit_loader.h"
#include "src/jaz/single_particle/motion/m11_gp_motion_fit.h"
#include "src/jaz/single_particle/motion/motion_estimator.h"
#include "src/jaz/single_particle/motion/frame_recombiner.h"

#include <tiffio.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace
{
	struct TempDirGuard
	{
		std::string path;
		explicit TempDirGuard(std::string p) : path(std::move(p))
		{
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
			std::filesystem::create_directories(path, ec);
		}
		~TempDirGuard()
		{
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	};

	void cpeMkdirs(const std::string& p)
	{
		std::error_code ec;
		std::filesystem::create_directories(p, ec);
	}

	void cpePut(const std::string& path, const std::string& v)
	{
		std::ofstream(path.c_str()) << v << "\n";
	}

	// sockets x cores x smt, Linux numbering: cpu = smt*sockets*cores + socket*cores + core
	std::string cpeMakeNode(const std::string& root, int sockets, int cores, int smt, bool hybrid = false)
	{
		const int n = sockets * cores * smt;
		cpeMkdirs(root);
		cpePut(root + "/online", "0-" + std::to_string(n - 1));
		for (int t = 0; t < smt; t++)
		for (int s = 0; s < sockets; s++)
		for (int c = 0; c < cores; c++)
		{
			const int cpu = t * sockets * cores + s * cores + c;
			const std::string d = root + "/cpu" + std::to_string(cpu);
			cpeMkdirs(d + "/topology");
			cpeMkdirs(d + "/cpufreq");
			cpePut(d + "/topology/physical_package_id", std::to_string(s));
			cpePut(d + "/topology/core_id", std::to_string(c));
			cpePut(d + "/cpufreq/cpuinfo_max_freq", (hybrid && c >= cores / 2) ? "2000000" : "3300000");
		}
		return root;
	}

	std::vector<int> cpeRange(int a, int b)
	{
		std::vector<int> v;
		for (int i = a; i <= b; i++) v.push_back(i);
		return v;
	}

	bool writeSyntheticTiff(
		const std::string& fn, uint32_t w, uint32_t h, int frames,
		uint16_t bits, uint16_t compression, uint32_t rowsPerStrip)
	{
		TIFF* t = TIFFOpen(fn.c_str(), "w");
		if (!t) return false;
		const size_t rowBytes = static_cast<size_t>(w) * (bits / 8);
		std::vector<unsigned char> row(rowBytes, 0);
		for (int f = 0; f < frames; f++)
		{
			TIFFSetField(t, TIFFTAG_IMAGEWIDTH, w);
			TIFFSetField(t, TIFFTAG_IMAGELENGTH, h);
			TIFFSetField(t, TIFFTAG_SAMPLESPERPIXEL, 1);
			TIFFSetField(t, TIFFTAG_BITSPERSAMPLE, bits);
			TIFFSetField(t, TIFFTAG_SAMPLEFORMAT, SAMPLEFORMAT_UINT);
			TIFFSetField(t, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG);
			TIFFSetField(t, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK);
			TIFFSetField(t, TIFFTAG_COMPRESSION, compression);
			TIFFSetField(t, TIFFTAG_ROWSPERSTRIP, rowsPerStrip);
			for (uint32_t y = 0; y < h; y++)
			{
				if (bits == 8)
				{
					for (uint32_t x = 0; x < w; x++) row[x] = static_cast<unsigned char>((x + y + f) & 0xFF);
				}
				else
				{
					uint16_t* r16 = reinterpret_cast<uint16_t*>(row.data());
					for (uint32_t x = 0; x < w; x++) r16[x] = static_cast<uint16_t>((x * 7 + y * 3 + f * 13) & 0xFFFF);
				}
				if (TIFFWriteScanline(t, row.data(), y, 0) < 0)
				{
					TIFFClose(t);
					return false;
				}
			}
			if (!TIFFWriteDirectory(t))
			{
				TIFFClose(t);
				return false;
			}
		}
		TIFFClose(t);
		return true;
	}
}

TEST_CASE("CPU polishing engine: worker count policy", "[polish][cpu]")
{
	unsetenv("RELION_POL_MG_WORKERS");
	// auto: one rank per node with a large thread budget -> concurrent movies
	REQUIRE(MotionEstimator::resolveWorkerCount(0, 40, 1, 100) == 4);
	REQUIRE(MotionEstimator::resolveWorkerCount(0, 20, 1, 100) == 4);
	REQUIRE(MotionEstimator::resolveWorkerCount(0, 12, 1, 100) == 2);
	REQUIRE(MotionEstimator::resolveWorkerCount(0, 4, 1, 100) == 1);
	// several ranks per node: the node is already split
	REQUIRE(MotionEstimator::resolveWorkerCount(0, 40, 2, 100) == 1);
	// explicit values are capped by the movies and the threads
	REQUIRE(MotionEstimator::resolveWorkerCount(4, 20, 1, 3) == 3);
	REQUIRE(MotionEstimator::resolveWorkerCount(8, 4, 1, 100) == 4);
	REQUIRE(MotionEstimator::resolveWorkerCount(1, 40, 1, 100) == 1);
}

TEST_CASE("CPU polishing engine: env toggle modes", "[polish][cpu]")
{
	unsetenv("RELION_M11_LOADER");
	unsetenv("RELION_POLISH_CPU_ENGINE");
	REQUIRE(MotionEstimator::cpuEngineMode() == 1);
	REQUIRE(MotionEstimator::cpuEngineEnabled());

	setenv("RELION_POLISH_CPU_ENGINE", "0", 1);
	REQUIRE(MotionEstimator::cpuEngineMode() == 0);
	REQUIRE_FALSE(MotionEstimator::cpuEngineEnabled());

	setenv("RELION_POLISH_CPU_ENGINE", "neon", 1);
	REQUIRE(MotionEstimator::cpuEngineMode() == 0);
	REQUIRE_FALSE(MotionEstimator::cpuEngineEnabled());

	setenv("RELION_POLISH_CPU_ENGINE", "2", 1);
	REQUIRE(MotionEstimator::cpuEngineMode() == 2);
	REQUIRE(MotionEstimator::cpuEngineEnabled());

	unsetenv("RELION_POLISH_CPU_ENGINE");
}

TEST_CASE("CPU polishing engine: RAM budget worker capping and --sbs", "[polish][cpu]")
{
	const uint64_t GiB = 1ULL << 30;

	// Large K3 box 512 job on a 62 GiB node (~48 GiB available after shared 3D projectors)
	MotionEstimator::CpuPolishRamParams p512;
	p512.max_pc = 300;
	p512.fc = 40;
	p512.box_s = 512;
	p512.sqMg = 512;
	p512.frame_w = 5760;
	p512.frame_h = 4092;
	p512.crop_radius = 64;
	p512.threads_total = 32;
	p512.is_recombine = false;

	const int capped512 = MotionEstimator::capWorkersByRamBudget(4, p512, 48 * GiB, false);
	REQUIRE(capped512 < 4);
	REQUIRE(capped512 >= 1);
	const uint64_t totalUsed512 = static_cast<uint64_t>(capped512)
		* MotionEstimator::estimatePerWorkerPeakRamBytes(p512, capped512);
	if (capped512 > 1)
	{
		REQUIRE(totalUsed512 <= static_cast<uint64_t>(48 * GiB * 0.75));
	}

	// Large K3 box 384 job on tight 24 GiB available RAM -> caps below 4
	MotionEstimator::CpuPolishRamParams p384 = p512;
	p384.box_s = 384;
	p384.sqMg = 384;
	const int capped384 = MotionEstimator::capWorkersByRamBudget(4, p384, 24 * GiB, false);
	REQUIRE(capped384 < 4);
	REQUIRE(capped384 >= 1);

	// Ample 256 GiB node allows full K=4
	REQUIRE(MotionEstimator::capWorkersByRamBudget(4, p384, 256 * GiB, false) == 4);

	// --sbs (saveMem=true) ALWAYS forces K=1 even with abundant RAM
	REQUIRE(MotionEstimator::capWorkersByRamBudget(4, p384, 512 * GiB, true) == 1);
}

TEST_CASE("CPU polishing engine: worker placement", "[polish][cpu]")
{
	TempDirGuard tmp("/tmp/relion_cpu_polish_affinity_" + std::to_string(getpid()));
	const std::string& base = tmp.path;
	const std::string r430 = cpeMakeNode(base + "/r430", 2, 10, 2);  // 2 x 10 cores, SMT
	const std::string one = cpeMakeNode(base + "/one", 1, 6, 2);
	const std::string hyb = cpeMakeNode(base + "/hyb", 2, 8, 2, true);
	std::string note;

	SECTION("empty allowed mask returns empty without UB")
	{
		std::vector<int> emptyAllowed;
		REQUIRE(m11::detail::planFromTopology(r430, emptyAllowed, 2, 4, 1, 0, false, note).empty());
	}
	SECTION("two sockets, K=4, 10 threads each: workers alternate sockets")
	{
		auto p = m11::detail::planFromTopology(r430, cpeRange(0, 39), 4, 10, 1, 0, false, note);
		std::vector<int> s0 = cpeRange(0, 9), s1 = cpeRange(10, 19);
		for (int c = 20; c <= 29; c++) s0.push_back(c);
		for (int c = 30; c <= 39; c++) s1.push_back(c);
		REQUIRE(p.size() == 4);
		REQUIRE(p[0].cpus == s0);
		REQUIRE(p[1].cpus == s1);
		REQUIRE(p[2].cpus == s0);
		REQUIRE(p[3].cpus == s1);
	}
	SECTION("K not a multiple of the socket count: no binding")
	{
		REQUIRE(m11::detail::planFromTopology(r430, cpeRange(0, 39), 3, 13, 1, 0, false, note).empty());
	}
	SECTION("oversubscribed sockets: no binding")
	{
		REQUIRE(m11::detail::planFromTopology(r430, cpeRange(0, 39), 4, 12, 1, 0, false, note).empty());
	}
	SECTION("single socket: none in auto mode, disjoint cores in cores mode")
	{
		REQUIRE(m11::detail::planFromTopology(one, cpeRange(0, 11), 2, 6, 1, 0, false, note).empty());
		auto q = m11::detail::planFromTopology(one, cpeRange(0, 11), 2, 6, 1, 0, true, note);
		REQUIRE(q.size() == 2);
		REQUIRE(q[0].cores == 3);
		REQUIRE(q[0].cpus.size() == 6);
	}
	SECTION("hybrid cores: no binding")
	{
		REQUIRE(m11::detail::planFromTopology(hyb, cpeRange(0, 31), 4, 8, 1, 0, false, note).empty());
	}
	SECTION("two local MPI ranks on a shared node: one socket each")
	{
		auto p0 = m11::detail::planFromTopology(r430, cpeRange(0, 39), 2, 10, 2, 0, false, note);
		auto p1 = m11::detail::planFromTopology(r430, cpeRange(0, 39), 2, 10, 2, 1, false, note);
		REQUIRE(p0.size() == 2);
		REQUIRE(p1.size() == 2);
		REQUIRE(p0[0].socket == 0);
		REQUIRE(p1[0].socket == 1);
		REQUIRE(p0[0].cpus.size() == 20);
	}
	SECTION("partial-node shared cgroup with two local MPI ranks gets disjoint slices")
	{
		// 20 CPUs (10 physical cores across both sockets) shared by 2 ranks, each K=2 T=5 (10 threads/rank)
		std::vector<int> partial;
		for (int c = 0; c < 5; c++) partial.push_back(c);
		for (int c = 10; c < 15; c++) partial.push_back(c);
		for (int c = 20; c < 25; c++) partial.push_back(c);
		for (int c = 30; c < 35; c++) partial.push_back(c);

		auto p0 = m11::detail::planFromTopology(r430, partial, 2, 5, 2, 0, false, note);
		auto p1 = m11::detail::planFromTopology(r430, partial, 2, 5, 2, 1, false, note);
		REQUIRE(p0.size() == 2);
		REQUIRE(p1.size() == 2);
		REQUIRE(p0[0].socket == 0);
		REQUIRE(p1[0].socket == 1);
		REQUIRE(p0[0].cpus.size() == 10);
		REQUIRE(p1[0].cpus.size() == 10);
		REQUIRE(p0[0].cpus != p1[0].cpus);
	}
}

TEST_CASE("CPU polishing engine: cropped-CC cubic eval & extreme coords safety", "[polish][cpu]")
{
	const int fullDim = 32;
	const int ox = 5, oy = 7;
	const int cropDim = 13;

	Image<double> fullD(fullDim, fullDim), cropD(cropDim, cropDim);
	Image<float> cropF(cropDim, cropDim);
	for (int y = 0; y < fullDim; y++)
	for (int x = 0; x < fullDim; x++)
	{
		const double v = std::sin(0.3 * x + 0.2 * y) + 0.5 * std::cos(0.4 * y - 0.1 * x);
		fullD(y, x) = v;
	}
	for (int ly = 0; ly < cropDim; ly++)
	for (int lx = 0; lx < cropDim; lx++)
	{
		const double v = fullD(INTERPOL_WRAP(oy + ly, fullDim), INTERPOL_WRAP(ox + lx, fullDim));
		cropD(ly, lx) = v;
		cropF(ly, lx) = static_cast<float>(v);
	}

	// Interior point: exact parity with Interpolation::cubicXY / cubicXYgrad, oob stays false
	{
		std::atomic<bool> oobD(false), oobF(false);
		const double x = 10.37, y = 12.61;
		const double refVal = Interpolation::cubicXY(fullD, x, y, 0, 0, true);
		const gravis::d2Vector refGrad = Interpolation::cubicXYgrad(fullD, x, y, 0, 0, true);

		const double gotValD = M11GpMotionFit::evalCubicCroppedSafe(cropD, x, y, ox, oy, oobD);
		const gravis::d2Vector gotGradD = M11GpMotionFit::evalCubicGradCroppedSafe(cropD, x, y, ox, oy, oobD);
		REQUIRE_FALSE(oobD.load());
		REQUIRE(std::abs(gotValD - refVal) < 1e-12);
		REQUIRE(std::abs(gotGradD.x - refGrad.x) < 1e-12);
		REQUIRE(std::abs(gotGradD.y - refGrad.y) < 1e-12);

		const double gotValF = M11GpMotionFit::evalCubicCroppedSafe(cropF, x, y, ox, oy, oobF);
		const gravis::d2Vector gotGradF = M11GpMotionFit::evalCubicGradCroppedSafe(cropF, x, y, ox, oy, oobF);
		REQUIRE_FALSE(oobF.load());
		REQUIRE(std::abs(gotValF - refVal) < 1e-5);
		REQUIRE(std::abs(gotGradF.x - refGrad.x) < 1e-5);
		REQUIRE(std::abs(gotGradF.y - refGrad.y) < 1e-5);
	}

	// Out-of-bounds stencil sets oob=true without crashing
	{
		std::atomic<bool> oob(false);
		const double v = M11GpMotionFit::evalCubicCroppedSafe(cropD, ox + cropDim - 0.5, oy + 4.2, ox, oy, oob);
		REQUIRE(oob.load());
		REQUIRE(std::isfinite(v));
	}

	// Extreme coordinates (1e16, -1e16, NaN, Inf) must NOT trigger int overflow UB
	const double nanV = std::numeric_limits<double>::quiet_NaN();
	const double infV = std::numeric_limits<double>::infinity();
	const double extremes[] = { 1e16, -1e16, 1e30, nanV, infV, -infV };
	for (double bad : extremes)
	{
		std::atomic<bool> oob1(false), oob2(false);
		const double v = M11GpMotionFit::evalCubicCroppedSafe(cropD, bad, 10.0, ox, oy, oob1);
		const gravis::d2Vector g = M11GpMotionFit::evalCubicGradCroppedSafe(cropF, 10.0, bad, ox, oy, oob2);
		REQUIRE(oob1.load());
		REQUIRE(oob2.load());
		REQUIRE(std::isnan(v));
		REQUIRE(std::isnan(g.x));
		REQUIRE(std::isnan(g.y));
	}
}

TEST_CASE("CPU polishing engine: TIFF format probing (uint16 DEFLATE, uint8 LZW, NONE, rps=1)", "[polish][cpu]")
{
	TempDirGuard tmp("/tmp/relion_cpu_polish_tiff_" + std::to_string(getpid()));
	const std::string fn16Def = tmp.path + "/u16_deflate_rps1.tif";
	const std::string fn8Lzw  = tmp.path + "/u8_lzw_rps16.tif";
	const std::string fn16Raw = tmp.path + "/u16_none_rps8.tif";

	REQUIRE(writeSyntheticTiff(fn16Def, 64, 64, 4, 16, COMPRESSION_ADOBE_DEFLATE, 1));
	REQUIRE(writeSyntheticTiff(fn8Lzw,  64, 64, 4, 8,  COMPRESSION_LZW, 16));
	REQUIRE(writeSyntheticTiff(fn16Raw, 64, 64, 4, 16, COMPRESSION_NONE, 8));

	long w = 0, h = 0;
	int nf = 0;
	uint16_t bits = 0, comp = 0;

	REQUIRE(M11FitLoader::probeTiffFile(fn16Def, w, h, nf, &bits, &comp));
	REQUIRE(w == 64); REQUIRE(h == 64); REQUIRE(nf == 4);
	REQUIRE(bits == 16); REQUIRE(comp == COMPRESSION_ADOBE_DEFLATE);

	REQUIRE(M11FitLoader::probeTiffFile(fn8Lzw, w, h, nf, &bits, &comp));
	REQUIRE(w == 64); REQUIRE(h == 64); REQUIRE(nf == 4);
	REQUIRE(bits == 8); REQUIRE(comp == COMPRESSION_LZW);

	REQUIRE(M11FitLoader::probeTiffFile(fn16Raw, w, h, nf, &bits, &comp));
	REQUIRE(w == 64); REQUIRE(h == 64); REQUIRE(nf == 4);
	REQUIRE(bits == 16); REQUIRE(comp == COMPRESSION_NONE);
}

TEST_CASE("CPU polishing engine: MPI-reduced fit and recombination summary formatting (Issue #5)", "[polish][cpu][mpi]")
{
	SECTION("Fit summary single-rank vs full-MPI vs partial-MPI")
	{
		MotionEstimator::CpuFitSummary s;
		s.used = true;
		s.movies = 23460;
		s.particles = 537058;
		s.evals = 912345;
		s.retries = 12;
		s.wall_sec = 12770.31;
		s.cpu_sec = 23460.0 * 67.4;
		for (int i = 0; i < MotionEstimator::CpuFitSummary::kNumPhases; i++)
			s.phase_sec[i] = 23460.0 * 0.25 * (i + 1);

		std::string l1, l2;
		MotionEstimator::formatCpuFitSummary(s, 1, 1, l1, l2);
		REQUIRE(l1.find("23460 movies, 537058 particles") != std::string::npos);
		REQUIRE(l1.find("wall 12770.31 s (0.54 s/movie), cpu 67.4 s/movie") != std::string::npos);
		REQUIRE(l1.find("L-BFGS evals 912345, full-CC retries 12") != std::string::npos);
		REQUIRE(l1.find("MPI ranks") == std::string::npos);
		REQUIRE(l2.find("load 0.250") != std::string::npos);
		REQUIRE(l2.find("write 4.000") != std::string::npos);

		MotionEstimator::formatCpuFitSummary(s, 4, 4, l1, l2);
		REQUIRE(l1.find("23460 movies, 537058 particles") != std::string::npos);
		REQUIRE(l1.find("(0.54 s/movie, 4 MPI ranks)") != std::string::npos);
		REQUIRE(l1.find("cpu 67.4 s/movie") != std::string::npos);

		MotionEstimator::formatCpuFitSummary(s, 4, 2, l1, l2);
		REQUIRE(l1.find("(0.54 s/movie, 2/4 MPI ranks)") != std::string::npos);
	}

	SECTION("Recombination summary single-rank vs full-MPI vs partial-MPI")
	{
		FrameRecombiner::CpuRecombineSummary s;
		s.used = true;
		s.movies = 23460;
		s.fast_movies = 23460;
		s.particles = 537058;
		s.wall_sec = 12314.53;
		s.cpu_sec = 23460.0 * 64.3;
		for (int i = 0; i < FrameRecombiner::CpuRecombineSummary::kNumPhases; i++)
			s.phase_sec[i] = 23460.0 * 0.5 * (i + 1);

		std::string l1, l2;
		FrameRecombiner::formatCpuRecombineSummary(s, 1, 1, l1, l2);
		REQUIRE(l1.find("23460 movies (23460 fast), 537058 particles") != std::string::npos);
		REQUIRE(l1.find("wall 12314.53 s (0.52 s/movie), cpu 64.3 s/movie") != std::string::npos);
		REQUIRE(l1.find("MPI ranks") == std::string::npos);
		REQUIRE(l2.find("decode 0.500") != std::string::npos);
		REQUIRE(l2.find("write 3.500") != std::string::npos);

		FrameRecombiner::formatCpuRecombineSummary(s, 4, 4, l1, l2);
		REQUIRE(l1.find("(0.52 s/movie, 4 MPI ranks)") != std::string::npos);

		FrameRecombiner::formatCpuRecombineSummary(s, 4, 1, l1, l2);
		REQUIRE(l1.find("(0.52 s/movie, 1/4 MPI ranks)") != std::string::npos);
	}

	SECTION("MotionEstimator MPI context and summary reset")
	{
		MotionEstimator est;
		REQUIRE(est.getMpiRank() == 0);
		REQUIRE(est.getMpiSize() == 1);
		est.setMpiContext(2, 4);
		REQUIRE(est.getMpiRank() == 2);
		REQUIRE(est.getMpiSize() == 4);
		est.resetCpuFitSummary();
		REQUIRE_FALSE(est.getCpuFitSummary().used);
		REQUIRE(est.getCpuFitSummary().movies == 0);
	}
}
