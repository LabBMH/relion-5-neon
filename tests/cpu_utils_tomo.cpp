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
#include "src/ctf.h"
#include "src/local_symmetry.h"
#include "src/motioncorr_runner.h"
#include "src/jaz/image/buffered_image.h"
#include "src/jaz/math/Zernike_helper.h"
#include "src/jaz/optimization/lbfgs.h"
#include "src/jaz/single_particle/ctf/tilt_helper.h"
#include "src/jaz/single_particle/obs_model.h"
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

		std::atomic<int> bp_fails{0};
		#pragma omp parallel for num_threads(4) schedule(static)
		for (int s = 0; s < n_slices; s++)
		{
			const int tid = omp_get_thread_num();
			if (!bp_hyb.set2DFourierTransformHybrid(0, imgs[s], As[s], &wts[s], &ctx, tid, false))
				bp_fails.fetch_add(1, std::memory_order_relaxed);
		}
		REQUIRE(bp_fails.load() == 0);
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

TEST_CASE("MAIN-01 LBFGS::optimize reports negative status_out on line-search failure", "[v5011][main01][tomo]")
{
	struct BadGradOpt : public FastDifferentiableOptimization
	{
		double gradAndValue(const std::vector<double>& x, std::vector<double>& g) const override
		{
			// Return a deliberately wrong-sign gradient so More-Thuente line search cannot decrease f
			g[0] = -1.0;
			return (x[0] - 1.0) * (x[0] - 1.0) + 10.0 * std::fabs(x[0]);
		}
	};

	BadGradOpt prob;
	int status = LBFGS_SUCCESS;
	std::vector<double> sol = LBFGS::optimize({0.0}, prob, 0, 20, 1e-6, 1e-4, &status);
	CHECK(sol.size() == 1);
	CHECK(status < 0);
	CHECK_FALSE(LBFGS::decodeStatus(status).empty());
}

TEST_CASE("P4B-01 ObservationModel default-initializes all boolean flags safely", "[v5011][p4b01]")
{
	// Placement-new over non-zero sentinel bytes catches any uninitialized bool member
	alignas(ObservationModel) unsigned char buf[sizeof(ObservationModel)];
	std::memset(buf, 0xA5, sizeof(buf));
	ObservationModel *om = new (buf) ObservationModel();
	CHECK_FALSE(om->hasEvenZernike);
	CHECK_FALSE(om->hasOddZernike);
	CHECK_FALSE(om->hasMagMatrices);
	CHECK_FALSE(om->hasBoxSizes);
	CHECK_FALSE(om->hasMultipleMtfs);
	CHECK_FALSE(om->isTomoStack2D);
	om->~ObservationModel();
}

TEST_CASE("P4A-02 CTF::getFftwImage supports do_ctf_padding with even-Zernike aberrations", "[v5011][p4a02]")
{
	const int box = 64;
	const double apix = 1.5;
	MetaDataTable opt;
	opt.setName("optics");
	opt.addObject();
	opt.setValue(EMDL_IMAGE_OPTICS_GROUP, 1);
	opt.setValue(EMDL_IMAGE_OPTICS_GROUP_NAME, std::string("og1"));
	opt.setValue(EMDL_CTF_VOLTAGE, 300.0);
	opt.setValue(EMDL_CTF_CS, 2.7);
	opt.setValue(EMDL_CTF_Q0, 0.1);
	opt.setValue(EMDL_IMAGE_PIXEL_SIZE, apix);
	opt.setValue(EMDL_IMAGE_SIZE, box);
	opt.setValue(EMDL_IMAGE_DIMENSIONALITY, 2);
	std::vector<double> even_z = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 4.0}; // 4-fold spherical Zernike term
	opt.setValue(EMDL_IMAGE_EVEN_ZERNIKE_COEFFS, even_z);

	ObservationModel obs(opt);
	REQUIRE(obs.hasEvenZernike);

	// Directly verify padded gammaOffset uses real-space spacing 1/(angpix * 2*box):
	// frequency index (2*x, 2*y) in the 2*box padded table MUST equal index (x, y) in the unpadded box table!
	const BufferedImage<RFLOAT>& g_unpad = obs.getGammaOffset(0, box);
	const BufferedImage<RFLOAT>& g_pad2 = obs.getGammaOffsetPadded(0, 2 * box);
	REQUIRE(g_pad2.xdim == box + 1);
	REQUIRE(g_pad2.ydim == 2 * box);
	for (int y = 0; y < box / 2; y++)
	for (int x = 0; x < box / 2; x++)
	{
		CHECK(std::fabs((double)g_pad2(2 * x, 2 * y) - (double)g_unpad(x, y)) < 1e-6);
	}

	CTF ctf;
	ctf.setValuesByGroup(&obs, 0, 5000.0, 4800.0, 30.0);

	MultidimArray<RFLOAT> unpad(box, box / 2 + 1), padded(box, box / 2 + 1);
	REQUIRE_NOTHROW(ctf.getFftwImage(unpad, box, box, apix, false, false, false, false, false));
	REQUIRE_NOTHROW(ctf.getFftwImage(padded, box, box, apix, false, false, false, false, true));

	// Low-frequency pixels (weakly aliased at 5000 A defocus in 96 A box) must closely agree
	double max_low_diff = 0.0;
	for (int y = 0; y <= 3; y++)
	for (int x = 0; x <= 3; x++)
	{
		REQUIRE(std::isfinite((double)DIRECT_A2D_ELEM(padded, y, x)));
		max_low_diff = std::max(max_low_diff, std::fabs((double)DIRECT_A2D_ELEM(padded, y, x) - (double)DIRECT_A2D_ELEM(unpad, y, x)));
	}
	CHECK(max_low_diff < 0.05);
}

TEST_CASE("P4A-05 MotioncorrRunner::fillDefectMask handles comments and blank lines without hanging", "[v5011][p4a05]")
{
	char tmpl[] = "/tmp/relion_p4a05_XXXXXX";
	char *dir = ::mkdtemp(tmpl);
	REQUIRE(dir != nullptr);
	const std::string root(dir);
	const std::string def_fn = root + "/defects.txt";
	{
		std::ofstream ofs(def_fn);
		ofs << "# UCSF defect file comment\n"
		    << "\n"
		    << "  // another comment\n"
		    << "4 5 2 3 # inline comment\n";
	}

	MultidimArray<bool> bBad(16, 16);
	bBad.initZeros();
	REQUIRE_NOTHROW(MotioncorrRunner::fillDefectMask(bBad, def_fn, 1));

	int masked = 0;
	for (int y = 0; y < 16; y++)
	for (int x = 0; x < 16; x++)
	{
		const bool expected = (x >= 4 && x < 6 && y >= 5 && y < 8);
		CHECK(DIRECT_A2D_ELEM(bBad, y, x) == expected);
		if (DIRECT_A2D_ELEM(bBad, y, x)) masked++;
	}
	CHECK(masked == 6);

	// Malformed line MUST throw cleanly instead of hanging
	const std::string bad_fn = root + "/bad_defects.txt";
	{
		std::ofstream ofs(bad_fn);
		ofs << "not_a_number 1 2 3\n";
	}
	CHECK_THROWS_AS(MotioncorrRunner::fillDefectMask(bBad, bad_fn, 1), RelionError);

	REQUIRE(::system(("rm -rf " + root).c_str()) == 0);
}

TEST_CASE("P4A-07 TiltHelper::fitBasisLin solves ill-conditioned even-Zernike normal equations in double precision", "[v5011][p4a07]")
{
	const int s = 64;
	const int sh = s / 2 + 1;
	const double apix = 1.5;
	const double as = apix * s;
	const int ncoeffs = 9; // even Zernike up to radial order 4

	std::vector<Image<RFLOAT>> basis(ncoeffs);
	for (int c = 0; c < ncoeffs; c++)
	{
		int m = 0, n = 0;
		Zernike::evenIndexToMN(c, m, n);
		basis[c] = Image<RFLOAT>(sh, s);
		for (int y = 0; y < s; y++)
		{
			const double yy = (y < sh - 1 ? y : (y - s)) / as;
			for (int x = 0; x < sh; x++)
			{
				const double xx = x / as;
				basis[c](y, x) = static_cast<RFLOAT>(Zernike::Z_cart(m, n, xx, yy));
			}
		}
	}

	const std::vector<double> truth = {0.2, -1.5, 0.8, 2.5, -1.2, 3.0, -0.7, 1.4, 4.0};
	Image<RFLOAT> phase(sh, s), weight(sh, s);
	for (int y = 0; y < s; y++)
	{
		const double yy = (y < sh - 1 ? y : (y - s)) / as;
		for (int x = 0; x < sh; x++)
		{
			const double xx = x / as;
			const double r = std::hypot(xx, yy);
			const double w = (r > 0.02 && r < 0.25) ? 1.0 : 0.0; // narrow low-freq ring -> ill-conditioned Gram matrix
			double p = 0.0;
			for (int c = 0; c < ncoeffs; c++) p += truth[c] * static_cast<double>(basis[c](y, x));
			phase(y, x) = static_cast<RFLOAT>(p);
			weight(y, x) = static_cast<RFLOAT>(w);
		}
	}

	const std::vector<double> fitted = TiltHelper::fitBasisLin(phase, weight, basis);
	REQUIRE(fitted.size() == static_cast<size_t>(ncoeffs));
	double sq_err = 0.0, w_sum = 0.0;
	for (int y = 0; y < s; y++)
	for (int x = 0; x < sh; x++)
	{
		const double w = static_cast<double>(weight(y, x));
		if (w <= 0.0) continue;
		double pred = 0.0;
		for (int c = 0; c < ncoeffs; c++) pred += fitted[c] * static_cast<double>(basis[c](y, x));
		const double d = pred - static_cast<double>(phase(y, x));
		sq_err += w * d * d;
		w_sum += w;
	}
	const double rms = std::sqrt(sq_err / w_sum);
	CHECK(rms < 0.01);
}
