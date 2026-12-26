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
#include "src/ml_optimiser.h"
#include "src/multidim_array.h"
#include "src/backprojector.h"
#include "src/pipeline_jobs.h"
#include "src/postprocessing.h"
#include "tests/test_helpers.h"
#include "src/jaz/tomography/motion/modular_alignment/Fourier_2D_deformation_model.h"
#include "src/jaz/math/Tait_Bryan_angles.h"
#include "src/jaz/cuda/tomo_align_gpu.h"
#ifdef _CUDA_ENABLED
#include <cuda_runtime.h>
#include "src/acc/cuda/custom_allocator.cuh"
#include "src/acc/cuda/cuda_reconstruct.h"
#include "src/acc/cuda/vdam_gpu_mstep.h"
#include "src/acc/cuda/cuda_motion_refine.h"
#include "src/acc/cuda/cuda_ml_optimiser.h"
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

TEST_CASE("Wave5 Device-resident 3D point-group symmetry parity across C2 D2 D7 O I1", "[v509][w5][gpu]")
{
	REQUIRE(hasUsableCudaDeviceW5());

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

		std::vector<double2> h_data(n);
		std::vector<double> h_weight(n);
		for (size_t i = 0; i < n; i++)
		{
			h_data[i].x = (double)MULTIDIM_ARRAY(bp_gpu.data)[i].real;
			h_data[i].y = (double)MULTIDIM_ARRAY(bp_gpu.data)[i].imag;
			h_weight[i] = (double)MULTIDIM_ARRAY(bp_gpu.weight)[i];
		}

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
		REQUIRE(cudaMemcpy(d_data, h_data.data(), n * sizeof(double2), cudaMemcpyHostToDevice) == cudaSuccess);
		REQUIRE(cudaMemcpy(d_weight, h_weight.data(), n * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess);
		REQUIRE(cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(double), cudaMemcpyHostToDevice) == cudaSuccess);
		REQUIRE(cudaMemset(d_err, 0, sizeof(int)) == cudaSuccess);

		REQUIRE(cudaApplyPointGroupSymmetry3DDevice(
			d_data, d_weight, d_sdata, d_sweight,
			bx, by, bz, STARTINGY(bp_gpu.data), STARTINGZ(bp_gpu.data),
			rmax2, d_R, nsym, d_err, nullptr));

		int h_err = -1;
		REQUIRE(cudaMemcpy(&h_err, d_err, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess);
		REQUIRE(h_err == 0);
		REQUIRE(cudaMemcpy(h_data.data(), d_sdata, n * sizeof(double2), cudaMemcpyDeviceToHost) == cudaSuccess);
		REQUIRE(cudaMemcpy(h_weight.data(), d_sweight, n * sizeof(double), cudaMemcpyDeviceToHost) == cudaSuccess);

		cudaFree(d_err);
		cudaFree(d_R);
		cudaFree(d_sweight);
		cudaFree(d_weight);
		cudaFree(d_sdata);
		cudaFree(d_data);

		const double sym_tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-12 : 1e-5;
		double max_d = 0.0, ref_d = 1e-12, max_w = 0.0, ref_w = 1e-12;
		for (size_t i = 0; i < n; i++)
		{
			const Complex &cd = MULTIDIM_ARRAY(bp_cpu.data)[i];
			const double dd = std::hypot((double)cd.real - h_data[i].x, (double)cd.imag - h_data[i].y);
			const double rd = std::hypot((double)cd.real, (double)cd.imag);
			if (dd > max_d) max_d = dd;
			if (rd > ref_d) ref_d = rd;
			const double dw = std::fabs((double)MULTIDIM_ARRAY(bp_cpu.weight)[i] - h_weight[i]);
			const double rw = std::fabs((double)MULTIDIM_ARRAY(bp_cpu.weight)[i]);
			if (dw > max_w) max_w = dw;
			if (rw > ref_w) ref_w = rw;
		}
		CHECK(max_d / ref_d < sym_tol);
		CHECK(max_w / ref_w < sym_tol);
	}
}

TEST_CASE("Wave5 AutoPick LoG GPU vs CPU FFTW3 parity (with and without CTF)", "[v509][w5][gpu]")
{
	REQUIRE(hasUsableCudaDeviceW5());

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

TEST_CASE("Wave5 TomoAlign GPU Fourier 2D deformation specialized and legacy parity vs CPU", "[v509][w5][gpu]")
{
	REQUIRE(hasUsableCudaDeviceW5());

	const int pc = 24;
	const int fc = 5;
	const int diam = 21;
	const int maxRange = 6;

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

	for (double paddingFactor : {1.0, 2.0})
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

#ifndef RELION_SINGLE_PRECISION
TEST_CASE("P1A-02 VdamGpuState releases stale clean GPU state on failed ingest", "[v509][p1a02][gpu]")
{
	REQUIRE(hasUsableCudaDeviceW5());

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

TEST_CASE("P4A-01 GPU polishing Stage1d has no h_params_pin staging race for >64 particles", "[v509][p4a01][gpu]")
{
	REQUIRE(hasUsableCudaDeviceW5());

	const int s = 64;
	const int sh = s / 2 + 1;
	const int sqMg = 64;
	const int fc = 12;
	const int pc = 192; // > 64 (3 batches of 64)
	const int vol_x = sh, vol_y = s, vol_z = s;
	const size_t vol_elems = (size_t)vol_x * vol_y * vol_z;

	std::mt19937 rng(42);
	std::uniform_real_distribution<double> dist(-1.0, 1.0);
	std::vector<Complex> proj0(vol_elems), proj1(vol_elems);
	for (size_t i = 0; i < vol_elems; i++)
	{
		proj0[i] = Complex(dist(rng), dist(rng));
		proj1[i] = Complex(dist(rng), dist(rng));
	}

	CudaMotionPass1Config cfg{};
	cfg.gpu_dev_id = 0;
	cfg.min_free_bytes = 0;
	cfg.sqMg = sqMg;
	cfg.box_size = s;
	cfg.cc_size = s;
	cfg.fc = fc;
	cfg.vol_xdim = vol_x;
	cfg.vol_ydim = vol_y;
	cfg.vol_zdim = vol_z;
	cfg.vol_start_y = -(s / 2);
	cfg.vol_start_z = -(s / 2);
	cfg.r_max_ref_2 = (s / 2 - 2) * (s / 2 - 2);

	CudaMotionOpticsHost opt{};
	opt.gamma_offset = nullptr;
	opt.phase_corr = nullptr;
	opt.mtf_img = nullptr;
	opt.has_mag = 0;
	opt.m00 = 1.0; opt.m01 = 0.0; opt.m10 = 0.0; opt.m11 = 1.0;

	int batch_p = 0;
	std::string fail_reason;
	CudaMotionPass1Context *ctx = cudaMotionPass1Create(
		cfg, proj0.data(), proj1.data(), &opt, 1, batch_p, fail_reason);
	REQUIRE(ctx != nullptr);
	REQUIRE(batch_p <= 64);

	// Distinct per-particle parameters across batches 0 (0..63), 1 (64..127), 2 (128..191)
	std::vector<CudaMotionParticleParams> params((size_t)pc);
	for (int p = 0; p < pc; p++)
	{
		const double ang = 0.07 * (double)p;
		const double c = std::cos(ang), sn = std::sin(ang);
		auto &pr = params[(size_t)p];
		std::memset(&pr, 0, sizeof(pr));
		pr.a00 = c;   pr.a01 = -sn;
		pr.a10 = sn;  pr.a11 = c;
		pr.a20 = 0.0; pr.a21 = 0.0;
		pr.twopi_xshift = 0.05 * (double)(p % 17);
		pr.twopi_yshift = -0.04 * (double)(p % 13);
		pr.has_shift = 1;
		pr.half_idx = (p / 64) % 2; // flips half-map between batch 0, 1, 2!
		pr.og_idx = 0;
		pr.ctf_corrected = 1;
		pr.ctf_premultiplied = 0;
		pr.K1_Axx = 1e4 + 50.0 * p;
		pr.K1_2Axy = 0.0;
		pr.K1_Ayy = 1e4 + 50.0 * p;
		pr.K2 = 0.0;
		pr.gamma_const = 0.0;
		pr.K4 = -0.07;
		pr.scale = 1.0 + 0.01 * (p % 10);
		pr.dose = 1.0;
		pr.inv_s_angpix = 1.0 / (double)s;
	}
	std::vector<double> tracks((size_t)pc * fc * 2, 0.0);
	for (size_t i = 0; i < tracks.size(); i++)
		tracks[i] = 0.2 * dist(rng);

	std::vector<float> patches((size_t)pc * fc * sqMg * sqMg);
	for (size_t i = 0; i < patches.size(); i++)
		patches[i] = (float)dist(rng);

	const size_t n2d = (size_t)s * sh;
	const size_t fcc_elems = (size_t)fc * sh;
	std::vector<Complex> host_movie((size_t)pc * fc * n2d);
	std::vector<double> fcc_cc_host(fcc_elems, 0.0), fcc_w0_host(fcc_elems, 0.0), fcc_w1_host(fcc_elems, 0.0);
	std::vector<double> fcc_cc_vram(fcc_elems, 0.0), fcc_w0_vram(fcc_elems, 0.0), fcc_w1_vram(fcc_elems, 0.0);

	// Reference run: force_host_movie = true (syncs per frame, no h_params_pin race)
	bool use_vram = true;
	REQUIRE(cudaMotionPass1BeginMicrograph(ctx, pc, fc, /*force_host_movie=*/true, use_vram));
	REQUIRE(!use_vram);
	for (int f = 0; f < fc; f++)
	{
		for (int p0 = 0; p0 < pc; p0 += batch_p)
		{
			const int n_p = std::min(batch_p, pc - p0);
			float *dst = cudaMotionPass1AcquirePatchBuf(ctx);
			for (int b = 0; b < n_p; b++)
				std::memcpy(dst + (size_t)b * sqMg * sqMg,
				            patches.data() + ((size_t)(p0 + b) * fc + f) * sqMg * sqMg,
				            (size_t)sqMg * sqMg * sizeof(float));
			REQUIRE(cudaMotionPass1Stage1aBatch(ctx, f, p0, n_p, host_movie.data()));
		}
	}
	REQUIRE(cudaMotionPass1FinishStage1a(ctx, /*no_whitening=*/false, nullptr, nullptr));
	REQUIRE(cudaMotionPass1RunStage1d(ctx, params.data(), tracks.data(), 1.0, sh, false,
	                                  host_movie.data(), fcc_cc_host.data(), fcc_w0_host.data(), fcc_w1_host.data()));

	// Test run: use_vram = true (repeat 5 times to catch async DMA race deterministically)
	REQUIRE(cudaMotionPass1BeginMicrograph(ctx, pc, fc, /*force_host_movie=*/false, use_vram));
	REQUIRE(use_vram);
	for (int f = 0; f < fc; f++)
	{
		for (int p0 = 0; p0 < pc; p0 += batch_p)
		{
			const int n_p = std::min(batch_p, pc - p0);
			float *dst = cudaMotionPass1AcquirePatchBuf(ctx);
			for (int b = 0; b < n_p; b++)
				std::memcpy(dst + (size_t)b * sqMg * sqMg,
				            patches.data() + ((size_t)(p0 + b) * fc + f) * sqMg * sqMg,
				            (size_t)sqMg * sqMg * sizeof(float));
			REQUIRE(cudaMotionPass1Stage1aBatch(ctx, f, p0, n_p, nullptr));
		}
	}
	REQUIRE(cudaMotionPass1FinishStage1a(ctx, /*no_whitening=*/false, nullptr, nullptr));

	double max_rel = 0.0;
	for (int rep = 0; rep < 5; rep++)
	{
		REQUIRE(cudaMotionPass1RunStage1d(ctx, params.data(), tracks.data(), 1.0, sh, false,
		                                  nullptr, fcc_cc_vram.data(), fcc_w0_vram.data(), fcc_w1_vram.data()));
		for (size_t i = 0; i < fcc_elems; i++)
		{
			const double denom = std::max(1e-12, std::fabs(fcc_cc_host[i]));
			max_rel = std::max(max_rel, std::fabs(fcc_cc_vram[i] - fcc_cc_host[i]) / denom);
			const double d0 = std::max(1e-12, std::fabs(fcc_w0_host[i]));
			max_rel = std::max(max_rel, std::fabs(fcc_w0_vram[i] - fcc_w0_host[i]) / d0);
			const double d1 = std::max(1e-12, std::fabs(fcc_w1_host[i]));
			max_rel = std::max(max_rel, std::fabs(fcc_w1_vram[i] - fcc_w1_host[i]) / d1);
		}
	}
	cudaMotionPass1Destroy(ctx);
	const double tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-10 : 1e-5;
	CHECK(max_rel < tol);
}

TEST_CASE("P1B-01 skip_align wavg_bp warp reduction matches sigma2 sum for all nr_shells", "[v509][p1b01][gpu]")
{
	REQUIRE(hasUsableCudaDeviceW5());

	for (int ref_dim : {2, 3})
	{
		for (int nr_shells : {27, 32, 33, 52, 64, 65, 129, 520})
		{
			const int box = (nr_shells > 128) ? 64 : ((nr_shells - 1) * 2 > 16 ? (nr_shells - 1) * 2 : 32);
			double sum_s2 = 0.0, norm_gpu = 0.0, xa_gpu = 0.0, aa_gpu = 0.0;
			double norm_ref = 0.0, xa_ref = 0.0, aa_ref = 0.0;
			REQUIRE(cudaSkipAlignTestWavgBpReduction(
				ref_dim, box, nr_shells,
				sum_s2, norm_gpu, xa_gpu, aa_gpu,
				norm_ref, xa_ref, aa_ref));
			INFO("ref_dim=" << ref_dim << " nr_shells=" << nr_shells
			     << " sum_s2=" << sum_s2 << " norm_gpu=" << norm_gpu << " norm_ref=" << norm_ref);
			CHECK(std::fabs(norm_gpu - sum_s2) / std::max(1.0, std::fabs(sum_s2)) < 1e-11);
			CHECK(std::fabs(norm_gpu - norm_ref) / std::max(1.0, std::fabs(norm_ref)) < 1e-5);
			CHECK(std::fabs(xa_gpu - xa_ref) / std::max(1.0, std::fabs(xa_ref)) < 1e-5);
			CHECK(std::fabs(aa_gpu - aa_ref) / std::max(1.0, std::fabs(aa_ref)) < 1e-5);
		}
	}
}

TEST_CASE("Wave4 CudaCustomAllocator 8-thread multi-stream stress & cross-stream sentinel integrity", "[v5011][alloc][gpu]")
{
	REQUIRE(hasUsableCudaDeviceW5());
	REQUIRE(cudaSetDevice(0) == cudaSuccess);

	// Verify RELION_STOCK_PARITY=1 disables RELION_ALLOC_OPT cleanly
	{
		neon_test::ScopedEnv sp("RELION_STOCK_PARITY", "1");
		neon_test::ScopedEnv ao("RELION_ALLOC_OPT", "1");
		CHECK(!neon_env::flag("RELION_ALLOC_OPT", true));
	}

	for (int opt_mode : {1, 0})
	{
		neon_test::ScopedEnv sp("RELION_STOCK_PARITY", nullptr);
		neon_test::ScopedEnv ao("RELION_ALLOC_OPT", opt_mode ? "1" : "0");

		CudaCustomAllocator alloc(0, 256, 0);
		alloc.enableDynamicMode(0, 0, (size_t)256 << 20, 1, false, 0, 8);

		constexpr int kThreads = 8;
		constexpr int kIters = 150;
		const size_t sizes[] = {512, 512, 1024, 4096, 16384, 65536, 262144, 1048576};
		constexpr int kNumSizes = (int)(sizeof(sizes) / sizeof(sizes[0]));

		std::atomic<int> corrupt_count{0};
		std::atomic<int> cuda_err_count{0};

		std::vector<std::thread> workers;
		workers.reserve(kThreads);
		for (int t = 0; t < kThreads; t++)
		{
			workers.emplace_back([&, t]() {
				if (cudaSetDevice(0) != cudaSuccess) { cuda_err_count.fetch_add(1); return; }
				cudaStream_t st[2];
				if (cudaStreamCreateWithFlags(&st[0], cudaStreamNonBlocking) != cudaSuccess ||
				    cudaStreamCreateWithFlags(&st[1], cudaStreamNonBlocking) != cudaSuccess)
				{
					cuda_err_count.fetch_add(1);
					return;
				}
				struct PendingCheck {
					void *hptr = nullptr;
					size_t hbytes = 0;
					bool pinned = false;
					size_t checkBytes = 0;
					unsigned char sentinel = 0;
					cudaStream_t stream = 0;
				};
				std::vector<PendingCheck> checks;
				checks.reserve(4);

				for (int it = 0; it < kIters; it++)
				{
					const int sid = (it + t) & 1;
					const size_t sz = sizes[(it * 3 + t) % kNumSizes];
					const unsigned char sentinel = (unsigned char)(((t + 1) * 29 + it * 7 + sid * 3) & 0xFF);

					CudaCustomAllocator::Alloc *a = (it % 3 == 0)
						? alloc.allocScratch(sz, st[sid])
						: alloc.allocCached(sz, st[sid]);
					if (a == NULL || a->getPtr() == NULL)
					{
						cuda_err_count.fetch_add(1);
						break;
					}
					if (cudaMemsetAsync(a->getPtr(), (int)sentinel, sz, st[sid]) != cudaSuccess)
					{
						cuda_err_count.fetch_add(1);
						alloc.free(a);
						break;
					}

					if ((it & 3) == 0)
					{
						bool isPin = false;
						size_t hAllocBytes = 0;
						const size_t csz = std::min<size_t>(sz, 16384);
						void *hp = alloc.hostAlloc(csz, isPin, hAllocBytes);
						if (hp != NULL && isPin)
						{
							if (cudaMemcpyAsync(hp, a->getPtr(), csz, cudaMemcpyDeviceToHost, st[sid]) != cudaSuccess)
							{
								cuda_err_count.fetch_add(1);
								alloc.hostFreeWhenReady(hp, hAllocBytes, st[sid]);
							}
							else
							{
								checks.push_back({hp, hAllocBytes, isPin, csz, sentinel, st[sid]});
							}
						}
					}

					if (it % 3 == 0)
						alloc.freeScratch(a, st[sid], false);
					else
						alloc.deferFreeCached(a, st[sid]);

					if (checks.size() >= 4)
					{
						for (const auto &c : checks)
						{
							if (cudaStreamSynchronize(c.stream) != cudaSuccess)
								cuda_err_count.fetch_add(1);
							const unsigned char *bytes = reinterpret_cast<const unsigned char*>(c.hptr);
							if (bytes[0] != c.sentinel || bytes[c.checkBytes / 2] != c.sentinel || bytes[c.checkBytes - 1] != c.sentinel)
								corrupt_count.fetch_add(1);
							alloc.hostFreeWhenReady(c.hptr, c.hbytes, c.stream);
						}
						checks.clear();
					}
				}

				for (const auto &c : checks)
				{
					if (cudaStreamSynchronize(c.stream) != cudaSuccess)
						cuda_err_count.fetch_add(1);
					const unsigned char *bytes = reinterpret_cast<const unsigned char*>(c.hptr);
					if (bytes[0] != c.sentinel || bytes[c.checkBytes / 2] != c.sentinel || bytes[c.checkBytes - 1] != c.sentinel)
						corrupt_count.fetch_add(1);
					alloc.hostFreeWhenReady(c.hptr, c.hbytes, c.stream);
				}
				alloc.flushThreadCache();
				cudaStreamSynchronize(st[0]);
				cudaStreamSynchronize(st[1]);
				cudaStreamDestroy(st[0]);
				cudaStreamDestroy(st[1]);
			});
		}
		for (auto &w : workers)
			w.join();

		alloc.syncReadyEvents();
		alloc.freeReadyAllocs();

		INFO("opt_mode=" << opt_mode << " corrupt=" << corrupt_count.load() << " cuda_err=" << cuda_err_count.load()
		     << " remaining_allocs=" << alloc.getNumberOfAllocs());
		CHECK(cuda_err_count.load() == 0);
		CHECK(corrupt_count.load() == 0);
		CHECK(alloc.getNumberOfAllocs() == 0);
	}

	// Regression test for Wave 4 P0 #1 (free(a) racing out-of-lock sweep) & P0 #2 (concurrent resize/flush)
	{
		neon_test::ScopedEnv sp("RELION_STOCK_PARITY", nullptr);
		neon_test::ScopedEnv ao("RELION_ALLOC_OPT", "1");

		CudaCustomAllocator alloc(0, 256, 0);
		alloc.enableDynamicMode(0, 0, (size_t)256 << 20, 1, false, 0, 4);

		// 1) Hammer free(a) concurrently with freeReadyAllocs() out-of-lock sweep
		std::atomic<bool> stopSweep{false};
		std::thread sweeper([&]() {
			cudaSetDevice(0);
			while (!stopSweep.load(std::memory_order_relaxed))
				alloc.freeReadyAllocs();
		});
		cudaStream_t st = 0;
		REQUIRE(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess);
		for (int i = 0; i < 200; i++)
		{
			CudaCustomAllocator::Alloc *a = alloc.alloc(4096, st, false);
			REQUIRE(a != NULL);
			REQUIRE(cudaMemsetAsync(a->getPtr(), 0x5A, 4096, st) == cudaSuccess);
			alloc.freeWhenReady(a, st);
			// Synchronize stream and immediately call explicit free(a) while sweeper may have `a` in-flight
			REQUIRE(cudaStreamSynchronize(st) == cudaSuccess);
			alloc.free(a);
		}
		stopSweep.store(true, std::memory_order_relaxed);
		sweeper.join();
		alloc.syncReadyEvents();
		alloc.freeReadyAllocs();
		CHECK(alloc.getNumberOfAllocs() == 0);

		// 2) Concurrent flushThreadCache() / ~H8TCache() thread-exit racing resize()/enableDynamicMode()
		for (int i = 0; i < 10; i++)
		{
			cudaStream_t wst = 0;
			REQUIRE(cudaStreamCreateWithFlags(&wst, cudaStreamNonBlocking) == cudaSuccess);
			std::atomic<bool> cachedReady{false};
			std::atomic<bool> goRace{false};
			std::thread worker([&, i, wst]() {
				cudaSetDevice(0);
				CudaCustomAllocator::Alloc *a = alloc.allocCached(4096, wst);
				if (a != NULL)
					alloc.deferFreeCached(a, wst);
				cudaStreamSynchronize(wst);
				cachedReady.store(true, std::memory_order_release);
				while (!goRace.load(std::memory_order_acquire))
					std::this_thread::yield();
				if (i & 1)
					alloc.flushThreadCache();
				// On even iterations, thread exits directly, triggering ~H8TCache() -> _h8ReturnEntriesLocked()
			});
			while (!cachedReady.load(std::memory_order_acquire))
				std::this_thread::yield();
			goRace.store(true, std::memory_order_release);
			alloc.resize((size_t)16 << 20);
			alloc.enableDynamicMode(0, 0, (size_t)256 << 20, 1, false, 0, 4);
			worker.join();
			REQUIRE(cudaStreamDestroy(wst) == cudaSuccess);
		}
		REQUIRE(cudaStreamDestroy(st) == cudaSuccess);
		alloc.syncReadyEvents();
		alloc.freeReadyAllocs();
		CHECK(alloc.getNumberOfAllocs() == 0);
	}
}

TEST_CASE("D10/E1 multi-tilt cryo-ET FP64 best_e and dense weights_exponent_coarse avoid FP32 cancellation", "[gpu][d10][multitilt]")
{
	REQUIRE(hasUsableCudaDeviceW5());

	std::string err;
	// SPA scale (d2 ~ 100)
	INFO("d2_base=100.0f");
	REQUIRE(cudaD10TestMultiTiltFp64Precision(1024, 25, 100.0f, err));
	CHECK(err.empty());

	// 17-41 tilt cryo-ET scale (d2 ~ 2.5e5, where FP32 ULP is 0.015625)
	INFO("d2_base=250000.0f");
	REQUIRE(cudaD10TestMultiTiltFp64Precision(2048, 25, 250000.0f, err));
	CHECK(err.empty());

	// Extreme 61-tilt cryo-ET scale (d2 ~ 5.0e6, where FP32 ULP is 0.5)
	INFO("d2_base=5000000.0f");
	REQUIRE(cudaD10TestMultiTiltFp64Precision(2048, 25, 5000000.0f, err));
	CHECK(err.empty());
}
#endif

TEST_CASE("v5013 formatExternalGpuSpec preserves CUDA devices on CPU fallback without SYCL leak", "[v5013][gpu_fallback]")
{
	MlOptimiser opt;
	opt.do_gpu = false;
	opt.has_cuda_gpu_devices = false;
	opt.gpuDevices.clear();
	CHECK(opt.formatExternalGpuSpec().empty());

	// Simulated SYCL-only or non-CUDA device list: has_cuda_gpu_devices stays false
	opt.gpuDevices = {0, 1};
	CHECK(opt.formatExternalGpuSpec().empty());

	// CUDA devices were parsed (--gpu 0:1), then do_gpu fell back to false (e.g. --skip_align fallback):
	// external tasks (Blush / external_reconstruct) must still receive colon-separated CUDA device IDs.
	opt.has_cuda_gpu_devices = true;
	CHECK(opt.formatExternalGpuSpec() == "0:1");

	// Negative sentinel IDs are skipped
	opt.gpuDevices = {-1, 1, 0};
	CHECK(opt.formatExternalGpuSpec() == "1:0");
}
