// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Permanent Catch2 regression tests for RELION-5 Neon v5.1.0 Wave 3 upstream Stock 5.1.1 fixes:
//   - STOCK-S0-03 & STOCK-S3-04b: SymList::read_sym_file("D2") with ./D2 subdir & C0/D0 guard
//   - STOCK-S1-11: Image<RFLOAT>::write("") uses this->filename (not hidden CWD .spi)
//   - STOCK-S1-22 & STOCK-S3-05: RelionJob::initialise(PROC_3DAUTO) sets label & int qsub defaults
//   - STOCK-S1-23: Log::readParams with unset HOME does not throw std::logic_error / SIGABRT
//   - STOCK-S1-26: Fourier2DDeformation 3x3 (12-coeff) constructor does not read OOB
//   - STOCK-S1-33: FileName::replaceAllSubstrings("", "") terminates without hanging
//   - STOCK-S2-04: locale-independent textToFloat/textToDouble and MetaDataTable::write
//   - STOCK-S1-09b: MetaDataTable::columnHistogram & softMaskOutsideMap/raisedCosineMask zero-sum guards
//   - STOCK-S3-01: Float16 MRC header amax clamped to <= 65504.0
//   - STOCK-S1-24: Odd-box (31^3 & 31x31) FFT/gridding exact round-trip & fftwHalfToHumanFull 31^3 sizing
//   - STOCK-S0-02: Falcon .gain TIFF EER round-trip & --gain_rot 2 exact amplitude preservation

#include "catch2/catch.hpp"

#include "src/args.h"
#include "src/error.h"
#include "src/filename.h"
#include "src/image.h"
#include "src/jaz/image/buffered_image.h"
#include "src/jaz/image/centering.h"
#include "src/jaz/image/stack_helper.h"
#include "src/jaz/math/fft.h"
#include "src/jaz/tomography/motion/Fourier_2D_deformation.h"
#include "src/jaz/tomography/reconstruction.h"
#include "src/jaz/util/log.h"
#include "src/mask.h"
#include "src/metadata_table.h"
#include "src/motioncorr_runner.h"
#include "src/pipeline_jobs.h"
#include "src/renderEER.h"
#include "src/strings.h"
#include "src/symmetries.h"

#include <tiffio.h>

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <sys/mman.h>
#include <unistd.h>

namespace
{

struct ScopedWave3Env
{
	std::string name;
	bool had = false;
	std::string old;

	ScopedWave3Env(const char *n, const char *v) : name(n)
	{
		const char *cur = std::getenv(n);
		if (cur != nullptr)
		{
			had = true;
			old = cur;
		}
		if (v != nullptr)
			setenv(n, v, 1);
		else
			unsetenv(n);
	}

	~ScopedWave3Env()
	{
		if (had)
			setenv(name.c_str(), old.c_str(), 1);
		else
			unsetenv(name.c_str());
	}
};

struct ScopedTempDirW3
{
	std::string path;

	explicit ScopedTempDirW3(const char *prefix)
	{
		const char *tmp_base = std::getenv("TMPDIR");
		if (tmp_base == nullptr || tmp_base[0] == '\0')
			tmp_base = "/tmp";
		std::string tmpl = std::string(tmp_base) + "/" + prefix + "_XXXXXX";
		std::vector<char> buf(tmpl.begin(), tmpl.end());
		buf.push_back('\0');
		char *d = ::mkdtemp(buf.data());
		REQUIRE(d != nullptr);
		path = d;
	}

	~ScopedTempDirW3()
	{
		if (!path.empty())
		{
			std::error_code ec;
			std::filesystem::remove_all(path, ec);
		}
	}
};

struct ScopedCwdW3
{
	std::string saved;

	explicit ScopedCwdW3(const std::string &target)
	{
		char *cur = ::getcwd(nullptr, 0);
		REQUIRE(cur != nullptr);
		saved = cur;
		std::free(cur);
		REQUIRE(::chdir(target.c_str()) == 0);
	}

	~ScopedCwdW3()
	{
		if (!saved.empty())
		{
			const int rc = ::chdir(saved.c_str());
			(void)rc;
		}
	}
};

struct ScopedNumericLocaleW3
{
	std::string saved;
	bool switched_comma_locale = false;

	ScopedNumericLocaleW3()
	{
		const char *cur = std::setlocale(LC_NUMERIC, nullptr);
		saved = (cur != nullptr) ? std::string(cur) : std::string("C");
		const char *candidates[] = {"sv_SE.UTF-8", "sv_SE.utf8", "de_DE.UTF-8", "fr_FR.UTF-8"};
		for (const char *loc : candidates)
		{
			if (std::setlocale(LC_NUMERIC, loc) != nullptr)
			{
				switched_comma_locale = true;
				break;
			}
		}
	}

	~ScopedNumericLocaleW3()
	{
		std::setlocale(LC_NUMERIC, saved.c_str());
	}
};

struct GuardPageBufferW3
{
	unsigned char *base = nullptr;
	std::size_t total_len = 0;
	std::size_t page_size = 0;

	GuardPageBufferW3()
	{
		long ps = ::sysconf(_SC_PAGESIZE);
		page_size = (ps > 0) ? static_cast<std::size_t>(ps) : 4096U;
		total_len = 2 * page_size;
		void *p = ::mmap(nullptr, total_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		REQUIRE(p != MAP_FAILED);
		base = static_cast<unsigned char *>(p);
		REQUIRE(::mprotect(base + page_size, page_size, PROT_NONE) == 0);
	}

	~GuardPageBufferW3()
	{
		if (base != nullptr)
			::munmap(base, total_len);
	}

	double *tailDoubles(std::size_t count) const
	{
		const std::size_t bytes = count * sizeof(double);
		REQUIRE(bytes <= page_size);
		return reinterpret_cast<double *>(base + page_size - bytes);
	}
};

} // anonymous namespace

TEST_CASE("STOCK-S0-03 & STOCK-S3-04b: SymList::read_sym_file ignores ./D2 directory and rejects C0/D0", "[v510][wave3][symmetries]")
{
	ScopedTempDirW3 tmp("relion_w3_sym");
	std::filesystem::create_directory(tmp.path + "/D2");

	{
		ScopedCwdW3 cwd_guard(tmp.path);
		SymList sl;
		REQUIRE_NOTHROW(sl.read_sym_file("D2"));
		CHECK(sl.SymsNo() == 3);

		for (int i = 0; i < sl.SymsNo(); ++i)
		{
			Matrix2D<RFLOAT> L, R;
			sl.get_matrices(i, L, R);
			REQUIRE(MAT_YSIZE(L) == 4);
			REQUIRE(MAT_XSIZE(L) == 4);
			for (int r = 0; r < 4; ++r)
			{
				for (int c = 0; c < 4; ++c)
				{
					CHECK(std::isfinite(static_cast<double>(L(r, c))));
					CHECK(std::isfinite(static_cast<double>(R(r, c))));
				}
			}
		}
	}

	// STOCK-S3-04b: Zero-order groups C0 / D0 must not be accepted (prevents 360/0 = +Inf)
	for (const char *bad_sym : {"C0", "D0"})
	{
		SymList sl_bad;
		int pgGroup = 0, pgOrder = 0;
		bool recognized = false;
		bool threw = false;
		try
		{
			recognized = sl_bad.isSymmetryGroup(bad_sym, pgGroup, pgOrder);
		}
		catch (const RelionError &)
		{
			threw = true;
		}
		CHECK((!recognized || threw));
		CHECK_THROWS_AS(sl_bad.read_sym_file(bad_sym), RelionError);
	}
}

TEST_CASE("STOCK-S1-11: Image<RFLOAT>::write(\"\") writes to this->filename and never creates hidden CWD .spi", "[v510][wave3][image]")
{
	ScopedTempDirW3 tmp("relion_w3_imgwrite");
	ScopedCwdW3 cwd_guard(tmp.path);

	const std::string target = tmp.path + "/empty_name_roundtrip.mrc";
	Image<RFLOAT> img(8, 8);
	img().initZeros();
	DIRECT_A2D_ELEM(img(), 0, 0) = 42.0;
	DIRECT_A2D_ELEM(img(), 3, 5) = -7.5;
	img.setName(target);

	REQUIRE_NOTHROW(img.write(""));
	REQUIRE(std::filesystem::exists(target));

	// Verify no spurious hidden .spi (or other unexpected file) was created in CWD
	std::vector<std::string> entries;
	for (const auto &entry : std::filesystem::directory_iterator(tmp.path))
		entries.push_back(entry.path().filename().string());
	REQUIRE(entries.size() == 1);
	CHECK(entries[0] == "empty_name_roundtrip.mrc");

	Image<RFLOAT> back;
	REQUIRE(back.read(target) >= 0);
	CHECK(XSIZE(back()) == 8);
	CHECK(YSIZE(back()) == 8);
	CHECK(DIRECT_A2D_ELEM(back(), 0, 0) == Approx(42.0).margin(1e-5));
	CHECK(DIRECT_A2D_ELEM(back(), 3, 5) == Approx(-7.5).margin(1e-5));
}

TEST_CASE("STOCK-S1-22 & STOCK-S3-05: RelionJob::initialise(PROC_3DAUTO) sets label and preserves >=128 qsub MPI/threads", "[v510][wave3][pipeline_jobs]")
{
	ScopedTempDirW3 tmp("relion_w3_job");

	// STOCK-S1-22: initialise(PROC_3DAUTO) sets label == "relion.refine3d" so write/read round-trips cleanly
	{
		RelionJob job;
		job.setTomo(false);
		job.initialise(PROC_3DAUTO);
		CHECK(job.type == PROC_3DAUTO);
		CHECK(std::string(job.label) == "relion.refine3d");

		const std::string star_path = tmp.path + "/refine3d_job.star";
		REQUIRE_NOTHROW(job.write(star_path));

		RelionJob job_read;
		bool is_cont = false;
		REQUIRE(job_read.read(star_path, is_cont, /*do_initialise=*/true));
		CHECK(job_read.type == PROC_3DAUTO);
		CHECK(std::string(job_read.label) == "relion.refine3d");
	}

	// STOCK-S3-05: RELION_QSUB_NRMPI=128 / RELION_QSUB_NRTHREADS=128 must not overflow signed char to -128
	{
		ScopedWave3Env env_mpi("RELION_QSUB_NRMPI", "128");
		ScopedWave3Env env_thr("RELION_QSUB_NRTHREADS", "128");

		RelionJob job;
		job.setTomo(false);
		job.initialise(PROC_3DAUTO);
		REQUIRE(job.joboptions.count("nr_mpi") == 1);
		REQUIRE(job.joboptions.count("nr_threads") == 1);
		CHECK(job.joboptions["nr_mpi"].getString() == "128");
		CHECK(job.joboptions["nr_threads"].getString() == "128");
		CHECK(job.joboptions["nr_mpi"].getString() != "-128");
		CHECK(job.joboptions["nr_threads"].getString() != "-128");
	}
}

TEST_CASE("STOCK-S1-23: Log::readParams does not throw or abort when HOME is unset", "[v510][wave3][log]")
{
	ScopedWave3Env unset_home("HOME", nullptr);

	IOParser parser;
	char arg0[] = "relion_wave3_log_test";
	char *argv[] = {arg0};
	parser.setCommandLine(1, argv);

	REQUIRE_NOTHROW(Log::readParams(parser));
}

TEST_CASE("STOCK-S1-26: Fourier2DDeformation 3x3 (12-coefficient) constructor does not read out-of-bounds", "[v510][wave3][tomo]")
{
	// Place exactly 12 doubles flush against a PROT_NONE guard page so any OOB read crashes deterministically
	GuardPageBufferW3 guard;
	double *coeffs = guard.tailDoubles(12);
	for (int i = 0; i < 12; ++i)
		coeffs[i] = 0.1 * static_cast<double>(i + 1) * ((i % 2 == 0) ? 1.0 : -0.5);

	const gravis::i2Vector imageSize(64, 64);
	const gravis::i2Vector gridSize(3, 3);
	Fourier2DDeformation def(imageSize, gridSize, coeffs);

	REQUIRE(def.deformationModel.getParameterCount() == 12);

	const double *stored = def.getCoefficients();
	REQUIRE(stored != nullptr);
	for (int i = 0; i < 12; ++i)
		CHECK(stored[i] == Approx(coeffs[i]).margin(1e-12));

	const gravis::d2Vector pt(13.5, 27.25);
	const gravis::d2Vector got = def.apply(pt);
	const gravis::d2Vector expected = pt + def.deformationModel.computeShift(pt, coeffs);
	CHECK(got.x == Approx(expected.x).margin(1e-12));
	CHECK(got.y == Approx(expected.y).margin(1e-12));
}

TEST_CASE("STOCK-S1-33: FileName::replaceAllSubstrings with empty 'from' returns immediately", "[v510][wave3][filename]")
{
	FileName fn1("tomo_001.txt");
	fn1.replaceAllSubstrings("", "");
	CHECK(std::string(fn1) == "tomo_001.txt");

	FileName fn2("tomo_001.txt");
	fn2.replaceAllSubstrings("", "PREFIX");
	CHECK(std::string(fn2) == "tomo_001.txt");

	FileName fn3("foo_bar_foo");
	fn3.replaceAllSubstrings("foo", "foobar");
	CHECK(std::string(fn3) == "foobar_bar_foobar");
}

TEST_CASE("STOCK-S2-04: textToFloat/textToDouble and MetaDataTable::write remain dot-decimal under comma LC_NUMERIC", "[v510][wave3][locale]")
{
	ScopedTempDirW3 tmp("relion_w3_locale");
	ScopedNumericLocaleW3 locale_guard;

	CHECK(textToFloat("1.25") == Approx(1.25f).margin(1e-6f));
	CHECK(textToDouble("1.25") == Approx(1.25).margin(1e-12));
	CHECK(textToDouble("-3.75e-2") == Approx(-0.0375).margin(1e-12));

	MetaDataTable md;
	md.setName("particles");
	md.addObject();
	md.setValue(EMDL_CTF_DEFOCUSU, static_cast<RFLOAT>(1.25));

	std::ostringstream oss;
	md.write(oss);
	const std::string text = oss.str();
	CHECK(text.find("1.25") != std::string::npos);
	CHECK(text.find("1,25") == std::string::npos);

	const std::string star_path = tmp.path + "/locale_roundtrip.star";
	md.write(star_path);
	MetaDataTable md_back;
	REQUIRE(md_back.read(star_path, "particles") == 1);
	CHECK(md_back.getDouble(EMDL_CTF_DEFOCUSU, 0) == Approx(1.25).margin(1e-6));
}

TEST_CASE("STOCK-S1-09b: MetaDataTable::columnHistogram on an empty table does not SIGSEGV", "[v510][wave3][metadata_table]")
{
	MetaDataTable empty_md;
	empty_md.addLabel(EMDL_CTF_DEFOCUSU);
	REQUIRE(empty_md.numberOfObjects() == 0);

	std::vector<RFLOAT> histX, histY;
	bool threw_cleanly = false;
	try
	{
		empty_md.columnHistogram(EMDL_CTF_DEFOCUSU, histX, histY, /*verb=*/1);
	}
	catch (const RelionError &)
	{
		threw_cleanly = true;
	}

	if (!threw_cleanly)
	{
		CHECK(histX.empty());
		CHECK(histY.empty());
	}
}

TEST_CASE("STOCK-S3-01: Float16 MRC writer clamps header amax to <= 65504.0", "[v510][wave3][mrc][float16]")
{
	ScopedTempDirW3 tmp("relion_w3_f16");
	const std::string mrc_path = tmp.path + "/f16_overflow.mrc";

	Image<RFLOAT> img(4, 4);
	img().initZeros();
	DIRECT_A2D_ELEM(img(), 0, 0) = static_cast<RFLOAT>(100000.0);
	DIRECT_A2D_ELEM(img(), 0, 1) = static_cast<RFLOAT>(-100000.0);
	DIRECT_A2D_ELEM(img(), 1, 0) = static_cast<RFLOAT>(12.5);

	REQUIRE_NOTHROW(img.write(mrc_path, -1, false, WRITE_OVERWRITE, Float16));

	// Inspect raw 1024-byte MRC header fields directly
	std::ifstream ifs(mrc_path.c_str(), std::ios::binary);
	REQUIRE(ifs.good());
	unsigned char hdr[1024];
	ifs.read(reinterpret_cast<char *>(hdr), 1024);
	REQUIRE(ifs.gcount() == 1024);

	int32_t mode = 0;
	float amin = 0.0f, amax = 0.0f;
	std::memcpy(&mode, hdr + 12, sizeof(int32_t));
	std::memcpy(&amin, hdr + 76, sizeof(float));
	std::memcpy(&amax, hdr + 80, sizeof(float));

	CHECK(mode == 12);
	CHECK(std::isfinite(amax));
	CHECK(amax <= 65504.0f);
	CHECK(amax > 0.0f);
	CHECK(std::isfinite(amin));
	CHECK(amin >= -65504.0f);

	// Also verify via Image header read-back
	Image<RFLOAT> back;
	REQUIRE(back.read(mrc_path, false) >= 0);
	RFLOAT hdr_max = 0.0;
	REQUIRE(back.MDMainHeader.getValue(EMDL_IMAGE_STATS_MAX, hdr_max));
	CHECK(std::isfinite(static_cast<double>(hdr_max)));
	CHECK(hdr_max <= 65504.0);
}

TEST_CASE("STOCK-S1-24: Odd-box 31^3 & 31x31 exact FFT/gridding round-trip and fftwHalfToHumanFull sizing", "[v510][wave3][tomo][odd_box]")
{
	constexpr int N = 31;
	constexpr int NH = N / 2 + 1; // 16
	constexpr int MID = N / 2;    // 15

	// 1. 3D odd-box unit impulse at (15, 15, 15) -> human->fftw -> FFT -> griddingCorrect3D / griddingCorrect3D_sinc2
	BufferedImage<double> imp_rs(N, N, N);
	imp_rs.fill(0.0);
	imp_rs(MID, MID, MID) = 1.0;

	BufferedImage<double> imp_fftw = Centering::humanFullToFftwFull(imp_rs);
	BufferedImage<dComplex> imp_fs;
	FFT::FourierTransform(imp_fftw, imp_fs, FFT::Both);
	REQUIRE(imp_fs.xdim == NH);
	REQUIRE(imp_fs.ydim == N);
	REQUIRE(imp_fs.zdim == N);

	// 1a. Direct inverseFourierTransformExactSize + Centering::fftwFullToHumanFull round-trip
	BufferedImage<double> imp_back(N, N, N);
	Reconstruction::inverseFourierTransformExactSize(imp_fs, imp_back, N, N, N, FFT::Both, true, 1);
	imp_back = Centering::fftwFullToHumanFull(imp_back);
	REQUIRE(imp_back.xdim == N);
	REQUIRE(imp_back.ydim == N);
	REQUIRE(imp_back.zdim == N);
	CHECK(imp_back(MID, MID, MID) == Approx(1.0).margin(1e-6));
	CHECK(imp_back(MID + 1, MID, MID) == Approx(0.0).margin(1e-6));
	CHECK(imp_back(0, 0, 0) == Approx(0.0).margin(1e-6));

	// 1b. griddingCorrect3D_sinc2 with center=true must preserve peak == 1.0 (NOT ~0.6368 half-pixel smear)
	BufferedImage<dComplex> imp_fs_sinc2 = imp_fs;
	BufferedImage<double> imp_sinc2(N, N, N);
	Reconstruction::griddingCorrect3D_sinc2(imp_fs_sinc2, imp_sinc2, /*center=*/true, 1);
	REQUIRE(imp_sinc2.xdim == N);
	REQUIRE(imp_sinc2.ydim == N);
	REQUIRE(imp_sinc2.zdim == N);
	CHECK(imp_sinc2(MID, MID, MID) == Approx(1.0).margin(1e-6));
	CHECK(imp_sinc2(MID - 1, MID, MID) == Approx(0.0).margin(1e-6));
	CHECK(imp_sinc2(MID + 1, MID, MID) == Approx(0.0).margin(1e-6));

	// 1c. griddingCorrect3D with unit-envelope PSF (dataEnv == 1.0 everywhere) preserves impulse & pure-Y cosine
	BufferedImage<double> psf_fs(NH, N, N);
	psf_fs.fill(0.0);
	psf_fs(0, 0, 0) = std::sqrt(static_cast<double>(N) * N * N);

	BufferedImage<dComplex> imp_fs_grid = imp_fs;
	BufferedImage<double> imp_grid(N, N, N);
	Reconstruction::griddingCorrect3D(imp_fs_grid, psf_fs, imp_grid, /*center=*/true, 1);
	REQUIRE(imp_grid.xdim == N);
	REQUIRE(imp_grid.ydim == N);
	REQUIRE(imp_grid.zdim == N);
	CHECK(imp_grid(MID, MID, MID) == Approx(1.0).margin(1e-6));

	// 2. Pure-Y cosine wave cos(2*pi*y/31) lives purely on k_x == 0 plane (zeroed if Fourier sign-flip applied!)
	BufferedImage<double> cos_rs(N, N, N);
	for (int z = 0; z < N; ++z)
	for (int y = 0; y < N; ++y)
	{
		const double val = std::cos(2.0 * PI * static_cast<double>(y) / static_cast<double>(N));
		for (int x = 0; x < N; ++x)
			cos_rs(x, y, z) = val;
	}
	BufferedImage<double> cos_fftw = Centering::humanFullToFftwFull(cos_rs);
	BufferedImage<dComplex> cos_fs;
	FFT::FourierTransform(cos_fftw, cos_fs, FFT::Both);

	BufferedImage<dComplex> cos_fs_grid = cos_fs;
	BufferedImage<double> cos_grid(N, N, N);
	Reconstruction::griddingCorrect3D(cos_fs_grid, psf_fs, cos_grid, /*center=*/true, 1);
	REQUIRE(cos_grid.xdim == N);
	REQUIRE(cos_grid.ydim == N);
	REQUIRE(cos_grid.zdim == N);
	double max_cos_err = 0.0;
	double max_cos_amp = 0.0;
	for (int z = 0; z < N; ++z)
	for (int y = 0; y < N; ++y)
	for (int x = 0; x < N; ++x)
	{
		const double got = cos_grid(x, y, z);
		const double ref = cos_rs(x, y, z);
		max_cos_err = std::max(max_cos_err, std::abs(got - ref));
		max_cos_amp = std::max(max_cos_amp, std::abs(got));
	}
	CHECK(max_cos_amp == Approx(1.0).margin(1e-6));
	CHECK(max_cos_err < 1e-6);

	// Also verify griddingCorrect3D_sinc2 preserves pure-Y cosine at the box center (where sinc^2 == 1.0)
	BufferedImage<dComplex> cos_fs_sinc2 = cos_fs;
	BufferedImage<double> cos_sinc2(N, N, N);
	Reconstruction::griddingCorrect3D_sinc2(cos_fs_sinc2, cos_sinc2, /*center=*/true, 1);
	CHECK(cos_sinc2(MID, MID, MID) == Approx(cos_rs(MID, MID, MID)).margin(1e-6));

	// 3. 2D odd-box 31x31 stack exact round-trip (NewStackHelper::FourierTransformStack -> unshifted IFFT + fftwFullToHumanFull)
	BufferedImage<float> stack2d(N, N, 2);
	stack2d.fill(0.0f);
	stack2d(MID, MID, 0) = 1.0f;
	for (int y = 0; y < N; ++y)
	{
		const float val = static_cast<float>(std::cos(2.0 * PI * static_cast<double>(y) / static_cast<double>(N)));
		for (int x = 0; x < N; ++x)
			stack2d(x, y, 1) = val;
	}
	BufferedImage<fComplex> stack2d_fs = NewStackHelper::FourierTransformStack(stack2d);
	FFT::FloatPlan plan2d(N, N, 1);
	BufferedImage<fComplex> slice_fs(NH, N);
	BufferedImage<float> slice_rs(N, N);

	slice_fs.copyFrom(stack2d_fs.getConstSliceRef(0));
	FFT::inverseFourierTransform(slice_fs, slice_rs, plan2d, FFT::Both, false);
	BufferedImage<float> slice0_back = Centering::fftwFullToHumanFull(slice_rs);
	CHECK(slice0_back(MID, MID) == Approx(1.0f).margin(1e-5f));
	CHECK(slice0_back(MID + 1, MID) == Approx(0.0f).margin(1e-5f));

	slice_fs.copyFrom(stack2d_fs.getConstSliceRef(1));
	FFT::inverseFourierTransform(slice_fs, slice_rs, plan2d, FFT::Both, false);
	BufferedImage<float> slice1_back = Centering::fftwFullToHumanFull(slice_rs);
	float max_2d_err = 0.0f;
	for (int y = 0; y < N; ++y)
	for (int x = 0; x < N; ++x)
		max_2d_err = std::max(max_2d_err, std::abs(slice1_back(x, y) - stack2d(x, y, 1)));
	CHECK(max_2d_err < 1e-5f);

	// 4. Centering::fftwHalfToHumanFull on (16, 31, 31) and (16, 31, 1) must output exact 31x31x31 / 31x31x1 (NOT 30x31x31)
	BufferedImage<float> half3d(NH, N, N);
	half3d.fill(0.0f);
	half3d(0, 0, 0) = 7.0f;
	half3d(1, 0, 0) = 3.0f;
	half3d(15, 0, 0) = 5.0f;

	BufferedImage<float> full3d = Centering::fftwHalfToHumanFull(half3d);
	REQUIRE(full3d.xdim == N);
	REQUIRE(full3d.ydim == N);
	REQUIRE(full3d.zdim == N);
	CHECK(full3d(MID, MID, MID) == Approx(7.0f).margin(1e-6f));
	CHECK(full3d(MID + 1, MID, MID) == Approx(3.0f).margin(1e-6f));
	CHECK(full3d(MID - 1, MID, MID) == Approx(3.0f).margin(1e-6f));
	CHECK(full3d(N - 1, MID, MID) == Approx(5.0f).margin(1e-6f));
	CHECK(full3d(0, MID, MID) == Approx(5.0f).margin(1e-6f));

	BufferedImage<float> half2d(NH, N, 1);
	half2d.fill(0.0f);
	half2d(0, 0, 0) = 9.0f;
	half2d(15, 0, 0) = 4.0f;
	BufferedImage<float> full2d = Centering::fftwHalfToHumanFull(half2d);
	REQUIRE(full2d.xdim == N);
	REQUIRE(full2d.ydim == N);
	REQUIRE(full2d.zdim == 1);
	CHECK(full2d(MID, MID, 0) == Approx(9.0f).margin(1e-6f));
	CHECK(full2d(0, MID, 0) == Approx(4.0f).margin(1e-6f));
	CHECK(full2d(N - 1, MID, 0) == Approx(4.0f).margin(1e-6f));
}

TEST_CASE("STOCK-S1-09b: softMaskOutsideMap and raisedCosineMask with radius_p beyond box corners produce zero NaNs", "[v510][wave3][mask]")
{
	constexpr int S = 8;

	// 1. softMaskOutsideMap with radius_p larger than all box corners and Mnoise == NULL (zero background weight sum)
	MultidimArray<RFLOAT> vol(S, S, S);
	vol.initConstant(static_cast<RFLOAT>(1.5));
	softMaskOutsideMap(vol, /*radius=*/static_cast<RFLOAT>(100.0), /*cosine_width=*/static_cast<RFLOAT>(3.0), /*Mnoise=*/nullptr);
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(vol)
	{
		const RFLOAT v = DIRECT_MULTIDIM_ELEM(vol, n);
		REQUIRE(std::isfinite(static_cast<double>(v)));
		CHECK(v == Approx(1.5).margin(1e-6));
	}

	// 2. softMaskOutsideMap(vol, all_ones_msk) where solvent weight sum == 0 must not inject NaN via 0 * NaN
	MultidimArray<RFLOAT> vol_m(S, S, S);
	vol_m.initConstant(static_cast<RFLOAT>(2.25));
	MultidimArray<RFLOAT> msk(S, S, S);
	msk.initConstant(static_cast<RFLOAT>(1.0));
	softMaskOutsideMap(vol_m, msk, /*invert_mask=*/false);
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(vol_m)
	{
		const RFLOAT v = DIRECT_MULTIDIM_ELEM(vol_m, n);
		REQUIRE(std::isfinite(static_cast<double>(v)));
		CHECK(v == Approx(2.25).margin(1e-6));
	}

	// 3. raisedCosineMask with radius and radius_p larger than all box corners produces finite 1.0 everywhere
	MultidimArray<RFLOAT> rc_mask(S, S, S);
	rc_mask.initZeros();
	raisedCosineMask(rc_mask, /*radius=*/static_cast<RFLOAT>(100.0), /*radius_p=*/static_cast<RFLOAT>(103.0), 0, 0, 0);
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(rc_mask)
	{
		const RFLOAT v = DIRECT_MULTIDIM_ELEM(rc_mask, n);
		REQUIRE(std::isfinite(static_cast<double>(v)));
		CHECK(v == Approx(1.0).margin(1e-6));
	}
}

TEST_CASE("STOCK-S0-02: Falcon .gain TIFF loadEERGain and MotioncorrRunner::prepareGainReference --gain_rot 2 preserve exact amplitude", "[v510][wave3][eer][gain]")
{
	ScopedTempDirW3 tmp("relion_w3_eergain");
	constexpr uint32_t DIM = 2048; // EER_2K: smallest valid detector size accepted by EERRenderer::read

	// Write a minimal 1-frame 2048x2048 synthetic EER TIFF (header-only; loadEERGain only needs detector dims)
	const std::string eer_path = tmp.path + "/synth_2k.eer";
	{
		std::ofstream ofs(eer_path.c_str(), std::ios::binary);
		REQUIRE(ofs.good());
		auto write_u16 = [&](uint16_t v) { ofs.write(reinterpret_cast<const char *>(&v), 2); };
		auto write_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char *>(&v), 4); };
		auto write_entry = [&](uint16_t tag, uint16_t type, uint32_t count, uint32_t val) {
			write_u16(tag);
			write_u16(type);
			write_u32(count);
			write_u32(val);
		};
		const uint32_t data_off = 8U + 2U + 6U * 12U + 4U; // 86
		ofs.write("II", 2);
		write_u16(42U);
		write_u32(8U);
		write_u16(6U);
		write_entry(256U, 4U, 1U, DIM);   // ImageWidth
		write_entry(257U, 4U, 1U, DIM);   // ImageLength
		write_entry(259U, 3U, 1U, 65000U); // TIFF_COMPRESSION_EER8bit
		write_entry(273U, 4U, 1U, data_off);
		write_entry(278U, 4U, 1U, DIM);   // RowsPerStrip
		write_entry(279U, 4U, 1U, 4U);    // StripByteCounts
		write_u32(0U);                    // next IFD = 0
		write_u32(0U);                    // 4-byte dummy strip
		REQUIRE(ofs.good());
	}

	// Write a 2048x2048 float32 Falcon .gain TIFF via libtiff: top half (y < 1024) = 2.0f, bottom half = 4.0f
	const std::string gain_path = tmp.path + "/test.gain";
	{
		TIFF *tif = TIFFOpen(gain_path.c_str(), "w");
		REQUIRE(tif != nullptr);
		TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, DIM);
		TIFFSetField(tif, TIFFTAG_IMAGELENGTH, DIM);
		TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, static_cast<uint16_t>(1));
		TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, static_cast<uint16_t>(32));
		TIFFSetField(tif, TIFFTAG_SAMPLEFORMAT, static_cast<uint16_t>(SAMPLEFORMAT_IEEEFP));
		TIFFSetField(tif, TIFFTAG_COMPRESSION, static_cast<uint16_t>(COMPRESSION_NONE));
		TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, static_cast<uint16_t>(PHOTOMETRIC_MINISBLACK));
		TIFFSetField(tif, TIFFTAG_PLANARCONFIG, static_cast<uint16_t>(PLANARCONFIG_CONTIG));
		TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, DIM);

		std::vector<float> row_top(DIM, 2.0f);
		std::vector<float> row_bot(DIM, 4.0f);
		for (uint32_t y = 0; y < DIM; ++y)
		{
			float *buf = (y < DIM / 2) ? row_top.data() : row_bot.data();
			REQUIRE(TIFFWriteScanline(tif, buf, y, 0) == 1);
		}
		TIFFClose(tif);
	}

	// 1. Direct EERRenderer::loadEERGain must return exact 2.0 (top) and 4.0 (bottom)
	EERRenderer ren;
	REQUIRE_NOTHROW(ren.read(eer_path, 1));

	MultidimArray<float> gain_orig;
	REQUIRE_NOTHROW(ren.loadEERGain(gain_path, gain_orig));
	REQUIRE(XSIZE(gain_orig) == static_cast<long int>(DIM));
	REQUIRE(YSIZE(gain_orig) == static_cast<long int>(DIM));
	CHECK(DIRECT_A2D_ELEM(gain_orig, 0, 0) == Approx(2.0f).margin(1e-5f));
	CHECK(DIRECT_A2D_ELEM(gain_orig, DIM / 2 - 1, DIM - 1) == Approx(2.0f).margin(1e-5f));
	CHECK(DIRECT_A2D_ELEM(gain_orig, DIM / 2, 0) == Approx(4.0f).margin(1e-5f));
	CHECK(DIRECT_A2D_ELEM(gain_orig, DIM - 1, DIM - 1) == Approx(4.0f).margin(1e-5f));

	// 2. MotioncorrRunner::prepareGainReference with --gain_rot 2 must produce a .gain TIFF
	//    whose EERRenderer::loadEERGain returns exact 4.0 (top) and 2.0 (bottom) (NOT 1.50 / 0.75!)
	MotioncorrRunner runner;
	runner.fn_out = tmp.path + "/mc_out/";
	std::filesystem::create_directories(std::string(runner.fn_out));
	runner.fn_gain_reference = gain_path;
	runner.gain_rotation = 2;
	runner.gain_flip = 0;
	runner.fn_ori_micrographs.push_back(eer_path);

	REQUIRE_NOTHROW(runner.prepareGainReference(true));
	CHECK(runner.fn_gain_reference.getExtension() == "gain");
	REQUIRE(std::filesystem::exists(std::string(runner.fn_gain_reference)));

	MultidimArray<float> gain_rot2;
	REQUIRE_NOTHROW(ren.loadEERGain(runner.fn_gain_reference, gain_rot2));
	REQUIRE(XSIZE(gain_rot2) == static_cast<long int>(DIM));
	REQUIRE(YSIZE(gain_rot2) == static_cast<long int>(DIM));
	CHECK(DIRECT_A2D_ELEM(gain_rot2, 0, 0) == Approx(4.0f).margin(1e-5f));
	CHECK(DIRECT_A2D_ELEM(gain_rot2, DIM / 2 - 1, DIM - 1) == Approx(4.0f).margin(1e-5f));
	CHECK(DIRECT_A2D_ELEM(gain_rot2, DIM / 2, 0) == Approx(2.0f).margin(1e-5f));
	CHECK(DIRECT_A2D_ELEM(gain_rot2, DIM - 1, DIM - 1) == Approx(2.0f).margin(1e-5f));
}
