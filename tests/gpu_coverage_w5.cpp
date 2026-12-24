// SPDX-License-Identifier: GPL-2.0-or-later
// Wave 5 (v5.0.9) Catch2 parity & regression tests:
//   - Device-resident point-group symmetrisation (non-C1 VDAM InitialModel)
//   - AutoPick --LoG --gpu exact FP64 cuFFT vs CPU FFTW3 (with & without CTF)
//   - AutoPick --LoG --gpu RelionJob command-line & job.star compatibility
//   - relion_tomo_align --gpu --def_model Fourier (specialized & legacy GPU vs CPU)
//   - Postprocessing::correctRadialAmplitudeDistribution OpenMP parity

#include "catch2/catch.hpp"

#include <cmath>
#include <cstring>
#include <random>
#include <vector>
#include <fftw3.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "src/macros.h"
#include "src/complex.h"
#include "src/multidim_array.h"
#include "src/backprojector.h"
#include "src/pipeline_jobs.h"
#include "src/postprocessing.h"
#include "src/jaz/tomography/motion/modular_alignment/Fourier_2D_deformation_model.h"
#include "src/jaz/math/Tait_Bryan_angles.h"
#include "src/jaz/cuda/tomo_align_gpu.h"
#ifdef _CUDA_ENABLED
#include <cuda_runtime.h>
#include "src/acc/cuda/cuda_reconstruct.h"
#include "src/acc/cuda/vdam_gpu_mstep.h"
#endif

TEST_CASE("Wave5 AutoPick LoG job.star GPU command generation", "[v509][w5]")
{
	RelionJob job;
	job.initialise(PROC_AUTOPICK);
	job.joboptions["fn_input_autopick"].setString("CtfFind/job003/micrographs_ctf.star");
	job.joboptions["do_log"].setString("Yes");
	job.joboptions["do_refs"].setString("No");
	job.joboptions["do_topaz_train"].setString("No");
	job.joboptions["do_topaz_extract"].setString("No");
	job.joboptions["use_gpu"].setString("Yes");
	job.joboptions["gpu_ids"].setString("0");

	std::string out_dir = "AutoPick/job005/";
	std::string final_cmd;
	std::vector<std::string> cmds;
	std::string err;
	bool ok = job.getCommands(out_dir, cmds, final_cmd, false, 1, err);
#ifdef _CUDA_ENABLED
	REQUIRE(ok);
	REQUIRE(err.empty());
	REQUIRE(!cmds.empty());
	CHECK(cmds[0].find("--LoG") != std::string::npos);
	CHECK(cmds[0].find("--gpu") != std::string::npos);
#else
	CHECK(!ok);
#endif
}

TEST_CASE("Wave5 Postprocessing correctRadialAmplitudeDistribution OpenMP parity", "[v509][w5]")
{
	// N=64 => FT size 64*64*33 = 135,168 > 65,536 threshold, ensuring OpenMP paths actually execute
	const int N = 64;
	MultidimArray<RFLOAT> vol1(N, N, N), vol2(N, N, N);
	std::mt19937 rng(50911);
	std::normal_distribution<double> dist(0.0, 1.0);
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(vol1)
	{
		const RFLOAT v = static_cast<RFLOAT>(dist(rng));
		DIRECT_MULTIDIM_ELEM(vol1, n) = v;
		DIRECT_MULTIDIM_ELEM(vol2, n) = v;
	}
	vol1.setXmippOrigin();
	vol2.setXmippOrigin();

	Postprocessing pp1, pp2;
	pp1.angpix = 1.5;
	pp1.fit_minres = 10.0;
	pp2.angpix = 1.5;
	pp2.fit_minres = 10.0;

#ifdef _OPENMP
	const int prev_thr = omp_get_max_threads();
	omp_set_num_threads(1);
#endif
	pp1.correctRadialAmplitudeDistribution(vol1);
#ifdef _OPENMP
	omp_set_num_threads(std::min(4, std::max(2, prev_thr)));
#endif
	pp2.correctRadialAmplitudeDistribution(vol2);
#ifdef _OPENMP
	omp_set_num_threads(prev_thr);
#endif

	double max_err = 0.0, max_ref = 1e-12;
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(vol1)
	{
		const double e = std::fabs((double)DIRECT_MULTIDIM_ELEM(vol1, n) - (double)DIRECT_MULTIDIM_ELEM(vol2, n));
		const double r = std::fabs((double)DIRECT_MULTIDIM_ELEM(vol1, n));
		if (e > max_err) max_err = e;
		if (r > max_ref) max_ref = r;
	}
	const double tol = (sizeof(RFLOAT) == sizeof(float)) ? 1e-5 : 1e-11;
	CHECK(max_err / max_ref < tol);
}

#ifdef _CUDA_ENABLED
static bool hasUsableCudaDeviceW5()
{
	int count = 0;
	if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
	{
		cudaGetLastError();
		return false;
	}
	return true;
}

TEST_CASE("Wave5 Device-resident 3D point-group symmetry parity across C2 D2 D7 O I1", "[v509][w5]")
{
	if (!hasUsableCudaDeviceW5())
		return;
	if (sizeof(RFLOAT) != sizeof(double))
		return;

	const std::vector<std::string> syms = {"C2", "D2", "D7", "O", "I1"};
	const int ori_size = 24;
	const int r_max = 10;
	const RFLOAT pad = 2.0;

	for (const std::string &sym : syms)
	{
		BackProjector bp_cpu(ori_size, 3, sym, TRILINEAR, pad, 10, 0, 1.9, 15, 2, false);
		bp_cpu.initZeros(r_max);

		std::mt19937 rng(50920 + static_cast<unsigned>(sym[0]));
		std::normal_distribution<double> dist(0.0, 1.0);
		FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(bp_cpu.data)
		{
			DIRECT_MULTIDIM_ELEM(bp_cpu.data, n) = Complex(dist(rng), dist(rng));
			DIRECT_MULTIDIM_ELEM(bp_cpu.weight, n) = std::fabs(dist(rng)) + 0.1;
		}
		bp_cpu.enforceHermitianSymmetry(1);

		BackProjector bp_gpu = bp_cpu;
		// Run exact CPU reference
		bp_cpu.applyPointGroupSymmetry(1, false, -1, 0);

		const int nsym = bp_gpu.SL.SymsNo();
		REQUIRE(nsym > 0);
		std::vector<double> h_R((size_t)nsym * 9ULL);
		Matrix2D<RFLOAT> L(4, 4), R(4, 4);
		for (int isym = 0; isym < nsym; isym++)
		{
			bp_gpu.SL.get_matrices(isym, L, R);
			h_R[9 * isym + 0] = (double)R(0, 0); h_R[9 * isym + 1] = (double)R(0, 1); h_R[9 * isym + 2] = (double)R(0, 2);
			h_R[9 * isym + 3] = (double)R(1, 0); h_R[9 * isym + 4] = (double)R(1, 1); h_R[9 * isym + 5] = (double)R(1, 2);
			h_R[9 * isym + 6] = (double)R(2, 0); h_R[9 * isym + 7] = (double)R(2, 1); h_R[9 * isym + 8] = (double)R(2, 2);
		}

		const int bx = (int)XSIZE(bp_gpu.data);
		const int by = (int)YSIZE(bp_gpu.data);
		const int bz = (int)ZSIZE(bp_gpu.data);
		const size_t n = (size_t)bx * (size_t)by * (size_t)bz;
		const int rmax2 = ROUND(bp_gpu.r_max * bp_gpu.padding_factor) * ROUND(bp_gpu.r_max * bp_gpu.padding_factor);

		double2 *d_data = nullptr, *d_sdata = nullptr;
		double *d_weight = nullptr, *d_sweight = nullptr, *d_R = nullptr;
		int *d_err = nullptr;
		REQUIRE(cudaSetDevice(0) == cudaSuccess);
		REQUIRE(cudaMalloc(&d_data, n * sizeof(double2)) == cudaSuccess);
		REQUIRE(cudaMalloc(&d_sdata, n * sizeof(double2)) == cudaSuccess);
		REQUIRE(cudaMalloc(&d_weight, n * sizeof(double)) == cudaSuccess);
		REQUIRE(cudaMalloc(&d_sweight, n * sizeof(double)) == cudaSuccess);
		REQUIRE(cudaMalloc(&d_R, h_R.size() * sizeof(double)) == cudaSuccess);
		REQUIRE(cudaMalloc(&d_err, sizeof(int)) == cudaSuccess);
		REQUIRE(cudaMemcpy(d_data, MULTIDIM_ARRAY(bp_gpu.data), n * sizeof(double2), cudaMemcpyHostToDevice) == cudaSuccess);
		REQUIRE(cudaMemcpy(d_weight, MULTIDIM_ARRAY(bp_gpu.weight), n * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess);
		REQUIRE(cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess);
		REQUIRE(cudaMemset(d_err, 0, sizeof(int)) == cudaSuccess);

		REQUIRE(cudaApplyPointGroupSymmetry3DDevice(
			d_data, d_weight, d_sdata, d_sweight,
			bx, by, bz, STARTINGY(bp_gpu.data), STARTINGZ(bp_gpu.data),
			rmax2, d_R, nsym, d_err, nullptr));

		int h_err = -1;
		REQUIRE(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess);
		REQUIRE(h_err == 0);
		REQUIRE(cudaMemcpy(MULTIDIM_ARRAY(bp_gpu.data), d_sdata, n * sizeof(double2), cudaMemcpyDeviceToHost) == cudaSuccess);
		REQUIRE(cudaMemcpy(MULTIDIM_ARRAY(bp_gpu.weight), d_sweight, n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);

		cudaFree(d_err);
		cudaFree(d_R);
		cudaFree(d_sweight);
		cudaFree(d_weight);
		cudaFree(d_sdata);
		cudaFree(d_data);

		double max_d = 0.0, ref_d = 1e-12, max_w = 0.0, ref_w = 1e-12;
		for (size_t i = 0; i < n; i++)
		{
			const Complex &cd = MULTIDIM_ARRAY(bp_cpu.data)[i];
			const Complex &gd = MULTIDIM_ARRAY(bp_gpu.data)[i];
			const double dd = std::hypot((double)cd.real - (double)gd.real, (double)cd.imag - (double)gd.imag);
			const double rd = std::hypot((double)cd.real, (double)cd.imag);
			if (dd > max_d) max_d = dd;
			if (rd > ref_d) ref_d = rd;
			const double dw = std::fabs((double)MULTIDIM_ARRAY(bp_cpu.weight)[i] - (double)MULTIDIM_ARRAY(bp_gpu.weight)[i]);
			const double rw = std::fabs((double)MULTIDIM_ARRAY(bp_cpu.weight)[i]);
			if (dw > max_w) max_w = dw;
			if (rw > ref_w) ref_w = rw;
		}
		CHECK(max_d / ref_d < 1e-12);
		CHECK(max_w / ref_w < 1e-12);
	}
}

TEST_CASE("Wave5 AutoPick LoG GPU vs CPU FFTW3 parity (with and without CTF)", "[v509][w5]")
{
	if (!hasUsableCudaDeviceW5())
		return;

	const int mic_size = 256;
	const int work_size = 128;
	const int mic_fx = mic_size / 2 + 1;
	const int work_fx = work_size / 2 + 1;
	const size_t mic_npix = (size_t)mic_size * (size_t)mic_size;
	const size_t work_npix = (size_t)work_size * (size_t)work_size;
	const size_t work_fsize = (size_t)work_size * (size_t)work_fx;

	std::mt19937 rng(50931);
	std::normal_distribution<double> dist(0.0, 1.0);
	std::vector<RFLOAT> h_mic(mic_npix);
	for (size_t i = 0; i < mic_npix; i++) h_mic[i] = static_cast<RFLOAT>(dist(rng));

	const std::vector<RFLOAT> diams = {40.0, 60.0, 80.0, 100.0, 120.0};
	std::vector<std::vector<RFLOAT> > weights(diams.size(), std::vector<RFLOAT>(work_fsize));
	for (size_t d = 0; d < diams.size(); d++)
	{
		const double sigma = (double)diams[d] / 25.0;
		for (int i = 0; i < work_size; i++)
		{
			const int ip = (i < work_fx) ? i : (i - work_size);
			for (int j = 0; j < work_fx; j++)
			{
				const double r2 = (double)(ip * ip + j * j) / (double)(work_size * work_size);
				weights[d][(size_t)i * (size_t)work_fx + (size_t)j] =
					static_cast<RFLOAT>(r2 * std::exp(-2.0 * PI * PI * sigma * sigma * r2));
			}
		}
	}

	std::vector<RFLOAT> h_fctf(work_fsize);
	for (size_t i = 0; i < work_fsize; i++)
		h_fctf[i] = static_cast<RFLOAT>(0.5 + 0.5 * std::cos(0.01 * (double)i));

	for (int use_ctf = 0; use_ctf <= 1; use_ctf++)
	{
		// Exact CPU FFTW3 reference
		std::vector<double> mic_r(mic_npix);
		for (size_t i = 0; i < mic_npix; i++) mic_r[i] = (double)h_mic[i];
		std::vector<fftw_complex> mic_f((size_t)mic_size * (size_t)mic_fx);
		fftw_plan p_r2c = fftw_plan_dft_r2c_2d(mic_size, mic_size, mic_r.data(), mic_f.data(), FFTW_ESTIMATE);
		fftw_execute(p_r2c);
		fftw_destroy_plan(p_r2c);

		std::vector<double> fmic_re(work_fsize), fmic_im(work_fsize);
		const double inv_n = 1.0 / (double)mic_npix;
		for (int i = 0; i < work_size; i++)
		{
			const int ip = (i < work_fx) ? i : (i - work_size);
			const int ii = (ip < 0) ? (ip + mic_size) : ip;
			for (int j = 0; j < work_fx; j++)
			{
				const size_t idx = (size_t)i * (size_t)work_fx + (size_t)j;
				const size_t sidx = (size_t)ii * (size_t)mic_fx + (size_t)j;
				double re = mic_f[sidx][0] * inv_n;
				double im = mic_f[sidx][1] * inv_n;
				if (use_ctf) { re /= (double)h_fctf[idx]; im /= (double)h_fctf[idx]; }
				fmic_re[idx] = re;
				fmic_im[idx] = im;
			}
		}

		std::vector<float> cpu_fom(work_npix, -999.f), cpu_size(work_npix, -999.f);
		std::vector<fftw_complex> wf(work_fsize);
		std::vector<double> wr(work_npix);
		fftw_plan p_c2r = fftw_plan_dft_c2r_2d(work_size, work_size, wf.data(), wr.data(), FFTW_ESTIMATE);
		for (size_t d = 0; d < diams.size(); d++)
		{
			for (size_t i = 0; i < work_fsize; i++)
			{
				wf[i][0] = fmic_re[i] * (double)weights[d][i];
				wf[i][1] = fmic_im[i] * (double)weights[d][i];
			}
			fftw_execute(p_c2r);
			for (size_t i = 0; i < work_npix; i++)
			{
				if (wr[i] > (double)cpu_fom[i])
				{
					cpu_fom[i] = (float)wr[i];
					cpu_size[i] = (float)diams[d];
				}
			}
		}
		fftw_destroy_plan(p_c2r);

		std::vector<float> gpu_fom(work_npix, -999.f), gpu_size(work_npix, -999.f);
		REQUIRE(cudaAutoPickLoGComputeBestFomSize(
			h_mic.data(), mic_size, work_size,
			use_ctf ? h_fctf.data() : nullptr,
			diams, weights,
			gpu_fom.data(), gpu_size.data(), 0));

		double max_err = 0.0, max_ref = 1e-12;
		int size_mismatches = 0;
		for (size_t i = 0; i < work_npix; i++)
		{
			const double e = std::fabs((double)gpu_fom[i] - (double)cpu_fom[i]);
			const double r = std::fabs((double)cpu_fom[i]);
			if (e > max_err) max_err = e;
			if (r > max_ref) max_ref = r;
			if (gpu_size[i] != cpu_size[i]) size_mismatches++;
		}
		CHECK(max_err / max_ref < 1e-6);
		CHECK(size_mismatches == 0);
	}
}

TEST_CASE("Wave5 TomoAlign GPU Fourier 2D deformation specialized and legacy parity vs CPU", "[v509][w5]")
{
	if (!hasUsableCudaDeviceW5())
		return;

	const int pc = 24;
	const int fc = 5;
	const int diam = 21;
	const int maxRange = 6;
	const double paddingFactor = 1.0;

	Deformation2D::Parameters defParams;
	defParams.grid_width = 3;
	defParams.grid_height = 3;
	Fourier2DDeformationModel fmodel(defParams, gravis::i2Vector(1024, 1024));
	const int K = (int)fmodel.spatialFrequencies.size();
	REQUIRE(K > 0);
	const int dc = fmodel.getParameterCount();
	REQUIRE(dc == 4 * K);

	std::mt19937 rng(50941);
	std::uniform_real_distribution<double> udist(-1.0, 1.0);

	std::vector<BufferedImage<double>> CCs((size_t)pc);
	for (int p = 0; p < pc; p++)
	{
		CCs[p] = BufferedImage<double>(diam, diam, fc);
		for (int f = 0; f < fc; f++)
		for (int y = 0; y < diam; y++)
		for (int x = 0; x < diam; x++)
		{
			const double dx = (double)(x - diam / 2);
			const double dy = (double)(y - diam / 2);
			CCs[p](x, y, f) = std::exp(-0.08 * (dx * dx + dy * dy)) + 0.05 * udist(rng);
		}
	}

	std::vector<gravis::d3Vector> initPos((size_t)pc);
	std::vector<gravis::d2Vector> orig2D((size_t)pc * (size_t)fc);
	std::vector<gravis::d4Matrix> frameProj((size_t)fc);
	gravis::d4Matrix minusCentre, plusCentre;
	minusCentre.loadIdentity();
	plusCentre.loadIdentity();

	for (int f = 0; f < fc; f++)
	{
		frameProj[f].loadIdentity();
		frameProj[f](0, 3) = 512.0 + 3.0 * f;
		frameProj[f](1, 3) = 512.0 - 2.0 * f;
	}
	for (int p = 0; p < pc; p++)
	{
		initPos[p] = gravis::d3Vector(120.0 * udist(rng), 120.0 * udist(rng), 60.0 * udist(rng));
		for (int f = 0; f < fc; f++)
		{
			const gravis::d4Vector pr = frameProj[f] * gravis::d4Vector(initPos[p].x, initPos[p].y, initPos[p].z, 1.0);
			orig2D[(size_t)p * (size_t)fc + (size_t)f] = gravis::d2Vector(pr.x + 0.4 * udist(rng), pr.y + 0.4 * udist(rng));
		}
	}

	for (int per_frame = 0; per_frame <= 1; per_frame++)
	{
		relion_tomo::AlignGpuLbfgsConfig cfg;
		cfg.pc = pc;
		cfg.fc = fc;
		cfg.diam = diam;
		cfg.firstFrame = 0;
		cfg.lastFrame = fc - 1;
		cfg.fs = 5;
		cfg.posBlock = fc * cfg.fs;
		cfg.motBlock = cfg.posBlock + 3 * pc;
		cfg.defBlock = cfg.motBlock;
		cfg.mpc = 0;
		cfg.dc = dc;
		cfg.xs = cfg.defBlock + (per_frame ? (fc * dc) : dc);
		cfg.constParticles = false;
		cfg.constAngles = false;
		cfg.constShifts = false;
		cfg.perFrame2DDeformation = (per_frame != 0);
		cfg.alignFirstFrame = true;
		cfg.maxRange = maxRange;
		cfg.paddingFactor = paddingFactor;
		cfg.rangeRegulariser = 0.01;
		cfg.angleScale = 0.001;
		cfg.deform.type = relion_tomo::AlignGpuDeformType::Fourier;
		cfg.deform.numSpatialFreqs = K;
		cfg.deform.spatialFreqs.resize((size_t)K * 2ULL);
		for (int i = 0; i < K; i++)
		{
			cfg.deform.spatialFreqs[2 * i] = fmodel.spatialFrequencies[i].x;
			cfg.deform.spatialFreqs[2 * i + 1] = fmodel.spatialFrequencies[i].y;
		}

		relion_tomo::TomoAlignLbfgsGpuContext ctx;
		REQUIRE(ctx.init(cfg, CCs, initPos, orig2D, frameProj, minusCentre, plusCentre, false));

		std::vector<double> x((size_t)cfg.xs, 0.0);
		for (int f = 0; f < fc; f++)
		{
			x[f * 5 + 0] = 0.2 * udist(rng);
			x[f * 5 + 1] = 0.2 * udist(rng);
			x[f * 5 + 2] = 0.2 * udist(rng);
			x[f * 5 + 3] = 0.3 * udist(rng);
			x[f * 5 + 4] = 0.3 * udist(rng);
		}
		for (int i = cfg.defBlock; i < cfg.xs; i++)
			x[i] = 0.05 * udist(rng);

		std::vector<double> g_fast((size_t)cfg.xs, 0.0);
		const double c_fast = ctx.evalDataTerm(x, g_fast);

		// Also verify legacy 6-argument evalDataTerm matches specialized kernel bit-for-bit (< 1e-12)
		std::vector<gravis::d4Matrix> P(fc), P_phi(fc), P_theta(fc), P_psi(fc);
		for (int f = 0; f < fc; f++)
		{
			const double phi   = cfg.angleScale * x[f * 5 + 0];
			const double theta = cfg.angleScale * x[f * 5 + 1];
			const double psi   = cfg.angleScale * x[f * 5 + 2];
			const double dx    = x[f * 5 + 3];
			const double dy    = x[f * 5 + 4];
			const gravis::d4Matrix Q = TaitBryan::anglesToMatrix4(phi, theta, psi);
			const gravis::t4Vector<gravis::d3Matrix> dQ = TaitBryan::anglesToMatrixAndDerivatives(phi, theta, psi);
			gravis::d4Matrix Q_phi(dQ[0]), Q_theta(dQ[1]), Q_psi(dQ[2]);
			Q_phi(3, 3) = Q_theta(3, 3) = Q_psi(3, 3) = 0.0;
			gravis::d4Matrix centProj = minusCentre * frameProj[f];
			P[f] = plusCentre * Q * centProj;
			P[f](0, 3) += dx;
			P[f](1, 3) += dy;
			P_phi[f]   = Q_phi   * centProj;
			P_theta[f] = Q_theta * centProj;
			P_psi[f]   = Q_psi   * centProj;
		}
		std::vector<double> g_legacy((size_t)cfg.xs, 0.0);
		const double c_legacy = ctx.evalDataTerm(x, P, P_phi, P_theta, P_psi, g_legacy);
		CHECK(std::fabs(c_fast - c_legacy) / std::max(1.0, std::fabs(c_legacy)) < 1e-12);
		double max_leg_g = 0.0, ref_leg_g = 1e-12;
		for (int i = 0; i < cfg.xs; i++)
		{
			max_leg_g = std::max(max_leg_g, std::fabs(g_fast[i] - g_legacy[i]));
			ref_leg_g = std::max(ref_leg_g, std::fabs(g_legacy[i]));
		}
		CHECK(max_leg_g / ref_leg_g < 1e-12);

		// Finite-difference check across ALL parameter blocks (frame angles/shifts, particle positions, AND Fourier deformation!)
		const double eps = 1e-6;
		double max_fd_err = 0.0;
		for (int i = 0; i < cfg.xs; i++)
		{
			std::vector<double> xp = x, xm = x, dummy((size_t)cfg.xs, 0.0);
			xp[i] += eps;
			xm[i] -= eps;
			const double cp = ctx.evalDataTerm(xp, dummy);
			const double cm = ctx.evalDataTerm(xm, dummy);
			const double fd = (cp - cm) / (2.0 * eps);
			const double err = std::fabs(g_fast[i] - fd) / std::max(1.0, std::fabs(fd));
			if (err > max_fd_err) max_fd_err = err;
		}
		CHECK(std::isfinite(c_fast));
		CHECK(max_fd_err < 1e-6);
	}
}

TEST_CASE("P1A-02 VdamGpuState releases stale clean GPU state on failed ingest", "[v509][p1a02][gpu]")
{
	int dev_count = 0;
	if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0)
		return;

	const int K = 2;
	const int ori = 16;
	const int ig_z = 16, ig_y = 16, ig_x = 9;
	const size_t ref_elems = (size_t)ori * ori * ori;
	const size_t ig_elems  = (size_t)ig_z * ig_y * ig_x;

	std::vector<std::vector<RFLOAT>> iref_v1(K, std::vector<RFLOAT>(ref_elems, 1.25));
	std::vector<std::vector<RFLOAT>> iref_v2(K, std::vector<RFLOAT>(ref_elems, 7.50));
	std::vector<std::vector<Complex>> ig1(2 * K, std::vector<Complex>(ig_elems, Complex(0.0, 0.0)));
	std::vector<std::vector<Complex>> ig2(K, std::vector<Complex>(ig_elems, Complex(1.0, 0.0)));

	std::vector<const RFLOAT*> h_iref_v1(K), h_iref_v2(K);
	std::vector<const Complex*> h_ig1(2 * K), h_ig2(K);
	for (int c = 0; c < K; c++)
	{
		h_iref_v1[c] = iref_v1[c].data();
		h_iref_v2[c] = iref_v2[c].data();
		h_ig2[c] = ig2[c].data();
	}
	for (int j = 0; j < 2 * K; j++)
		h_ig1[j] = ig1[j].data();

	vdam_mstep::VdamGpuState st;
	REQUIRE(st.ensureInitializedFromHost(
		/*ref_dim=*/3, K, /*pseudo_halfsets=*/true, ori, ig_z, ig_y, ig_x,
		{0}, h_iref_v1, h_ig1, h_ig2, /*min_free_bytes=*/0));
	REQUIRE(st.isActive());
	REQUIRE(!st.isDirtyHost());

	// Trigger an ingest failure while host is clean (e.g. empty/mismatched backproj views)
	std::vector<vdam_mstep::BackprojDeviceView> bad_views;
	vdam_mstep::BackprojDeviceView bv;
	bv.device_id = 0; // empty d_real/d_imag/d_weight -> guaranteed ingest failure
	bad_views.push_back(bv);
	REQUIRE(!st.ingestBackprojectorsFromGpu(bad_views, ori, ig_z, ig_y, ig_x, -ig_z / 2, -ig_y / 2));

	// Invariant (P1A-02): a failed ingest while !isDirtyHost() MUST NOT leave stale GPU Iref_v1 active!
	CHECK(!st.isActive());

	// Host M-step now updates Iref from v1 -> v2; next iter calls ensureInitializedFromHost(v2)
	REQUIRE(st.ensureInitializedFromHost(
		/*ref_dim=*/3, K, /*pseudo_halfsets=*/true, ori, ig_z, ig_y, ig_x,
		{0}, h_iref_v2, h_ig1, h_ig2, /*min_free_bytes=*/0));
	std::vector<std::vector<RFLOAT>> readback(K, std::vector<RFLOAT>(ref_elems, 0.0));
	std::vector<RFLOAT*> h_out(K);
	for (int c = 0; c < K; c++) h_out[c] = readback[c].data();
	REQUIRE(st.syncToHost(h_out));
	CHECK(readback[0][0] == Approx(7.50).margin(1e-12));
	CHECK(readback[1][ref_elems - 1] == Approx(7.50).margin(1e-12));
	st.release();
}
#endif
