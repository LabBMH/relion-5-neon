// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Permanent Catch2 math-parity regression tests for RELION-5 Neon v5.1.0 Wave 4 performance engines:
//   - PERF-02 ([gpu]): Multi-block cudaSoftMaskOutsideMapForHelix (2D 128x128 & 3D 64x64x64),
//     cudaImposeHelicalSymmetryInRealSpaceFP64, and cudaCalcCCofHelicalSymmetryBatchFP64
//     (repeated batch calls exercising persistent pinned/device buffers + single-upload search)
//     vs CPU (RELION_HELIX_GPU_OPT=0).
//   - PERF-08 ([gpu]): relion_tomo::tomoAlignOzakiGemmSelfTest(512, 512, 96, &max_rel_err) < 1e-10.
//   - PERF-18 (CPU): Tapering::taper (32x32x32, exactMean=false/true) & taper2D default
//     (RELION_STOCK_PARITY=0) vs RELION_STOCK_PARITY=1.

#include "catch2/catch.hpp"

#include "src/acc/cuda/cuda_helix.h"
#include "src/ctf.h"
#include "src/euler.h"
#include "src/helix.h"
#include "src/jaz/cuda/tomo_align_gpu.h"
#include "src/jaz/cuda/tomo_reconstruct_tomogram_gpu.h"
#include "src/jaz/image/buffered_image.h"
#include "src/jaz/image/tapering.h"
#include "src/mask.h"
#include "src/multidim_array.h"
#include "src/neon_env.h"

#ifdef _CUDA_ENABLED
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

namespace
{

struct ScopedWave4Env
{
	std::string name;
	bool had = false;
	std::string old;

	ScopedWave4Env(const char *n, const char *v) : name(n)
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
		neon_env::invalidateCache();
	}

	~ScopedWave4Env()
	{
		if (had)
			setenv(name.c_str(), old.c_str(), 1);
		else
			unsetenv(name.c_str());
		neon_env::invalidateCache();
	}
};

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

#ifdef _CUDA_ENABLED
bool hasUsableCudaDevice()
{
	int count = 0;
	if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
	{
		cudaGetLastError();
		return false;
	}
	return true;
}

struct ScopedCudaStreamW4
{
	cudaStream_t stream = nullptr;
	ScopedCudaStreamW4()
	{
		REQUIRE(cudaStreamCreate(&stream) == cudaSuccess);
	}
	~ScopedCudaStreamW4()
	{
		if (stream != nullptr)
			cudaStreamDestroy(stream);
	}
};

template <typename T>
struct ScopedCudaBufW4
{
	T *ptr = nullptr;
	explicit ScopedCudaBufW4(size_t count)
	{
		if (count > 0)
			REQUIRE(cudaMalloc(&ptr, count * sizeof(T)) == cudaSuccess);
	}
	~ScopedCudaBufW4()
	{
		if (ptr != nullptr)
			cudaFree(ptr);
	}
};

void buildHelixMaskMatrix9(double tilt_deg, double psi_deg, double a9[9])
{
	Matrix2D<RFLOAT> A;
	Euler_angles2matrix((RFLOAT)0.0, (RFLOAT)tilt_deg, (RFLOAT)psi_deg, A, false);
	A = A.transpose();
	a9[0] = static_cast<double>(MAT_ELEM(A, 0, 0));
	a9[1] = static_cast<double>(MAT_ELEM(A, 0, 1));
	a9[2] = static_cast<double>(MAT_ELEM(A, 0, 2));
	a9[3] = static_cast<double>(MAT_ELEM(A, 1, 0));
	a9[4] = static_cast<double>(MAT_ELEM(A, 1, 1));
	a9[5] = static_cast<double>(MAT_ELEM(A, 1, 2));
	a9[6] = static_cast<double>(MAT_ELEM(A, 2, 0));
	a9[7] = static_cast<double>(MAT_ELEM(A, 2, 1));
	a9[8] = static_cast<double>(MAT_ELEM(A, 2, 2));
}

template <typename T>
void verifySoftMaskHelixParity(
	int xdim, int ydim, int zdim,
	double psi_deg, double tilt_deg,
	double R1, double D1, double cosine_width,
	bool with_noise,
	cudaStream_t stream,
	double *d_partials_ext = nullptr)
{
	const bool is_3d = (zdim > 1);
	MultidimArray<RFLOAT> vol_in, noise_in;
	if (is_3d)
		vol_in.resize(zdim, ydim, xdim);
	else
		vol_in.resize(ydim, xdim);
	vol_in.setXmippOrigin();

	const size_t nvox = static_cast<size_t>(xdim) * static_cast<size_t>(ydim) * static_cast<size_t>(zdim);
	for (size_t idx = 0; idx < nvox; idx++)
	{
		const int zi = is_3d ? static_cast<int>(idx / (static_cast<size_t>(xdim) * static_cast<size_t>(ydim))) : 0;
		const size_t rem = idx - static_cast<size_t>(zi) * static_cast<size_t>(xdim) * static_cast<size_t>(ydim);
		const int yi = static_cast<int>(rem / static_cast<size_t>(xdim));
		const int xi = static_cast<int>(rem - static_cast<size_t>(yi) * static_cast<size_t>(xdim));
		const double fx = static_cast<double>(xi) * 0.13;
		const double fy = static_cast<double>(yi) * 0.17;
		const double fz = static_cast<double>(zi) * 0.11;
		const double val = 0.35 + 0.65 * std::sin(fx + 0.5 * fy - fz)
		                 + 0.30 * std::cos(0.7 * fx - 0.9 * fy + 0.4 * fz);
		MULTIDIM_ARRAY(vol_in)[idx] = static_cast<RFLOAT>(val);
	}

	if (with_noise)
	{
		noise_in.reshape(vol_in);
		for (size_t idx = 0; idx < nvox; idx++)
		{
			const double nv = -0.20 + 0.40 * std::sin(static_cast<double>(idx) * 0.037 + 0.5);
			MULTIDIM_ARRAY(noise_in)[idx] = static_cast<RFLOAT>(nv);
		}
	}

	// CPU baseline with GPU optimization disabled
	MultidimArray<RFLOAT> vol_cpu = vol_in;
	{
		ScopedWave4Env e_gpu("RELION_HELIX_GPU_OPT", "0");
		ScopedWave4Env e_opt("RELION_HELIX_OPT", "0");
		softMaskOutsideMapForHelix(
			vol_cpu,
			static_cast<RFLOAT>(psi_deg),
			static_cast<RFLOAT>(is_3d ? tilt_deg : 0.0),
			static_cast<RFLOAT>(R1),
			static_cast<RFLOAT>(D1),
			static_cast<RFLOAT>(cosine_width),
			with_noise ? &noise_in : nullptr);
	}

	// GPU multi-block invocation
	std::vector<T> h_img(nvox), h_rand;
	for (size_t idx = 0; idx < nvox; idx++)
		h_img[idx] = static_cast<T>(MULTIDIM_ARRAY(vol_in)[idx]);
	if (with_noise)
	{
		h_rand.resize(nvox);
		for (size_t idx = 0; idx < nvox; idx++)
			h_rand[idx] = static_cast<T>(MULTIDIM_ARRAY(noise_in)[idx]);
	}

	ScopedCudaBufW4<T> d_img(nvox);
	ScopedCudaBufW4<T> d_rand(with_noise ? nvox : 0);
	REQUIRE(cudaMemcpyAsync(d_img.ptr, h_img.data(), nvox * sizeof(T), cudaMemcpyHostToDevice, stream) == cudaSuccess);
	if (with_noise)
		REQUIRE(cudaMemcpyAsync(d_rand.ptr, h_rand.data(), nvox * sizeof(T), cudaMemcpyHostToDevice, stream) == cudaSuccess);

	double a9[9];
	buildHelixMaskMatrix9(is_3d ? tilt_deg : 0.0, psi_deg, a9);

	const int startx = static_cast<int>(STARTINGX(vol_in));
	const int starty = static_cast<int>(STARTINGY(vol_in));
	const int startz = is_3d ? static_cast<int>(STARTINGZ(vol_in)) : 0;

	const bool ok = relion_helix::cudaSoftMaskOutsideMapForHelix(
		d_img.ptr,
		with_noise ? d_rand.ptr : nullptr,
		xdim, ydim, zdim,
		startx, starty, startz,
		a9,
		R1, R1 + cosine_width,
		D1, D1 + cosine_width,
		cosine_width,
		&stream,
		d_partials_ext);
	REQUIRE(ok);
	REQUIRE(cudaMemcpyAsync(h_img.data(), d_img.ptr, nvox * sizeof(T), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
	REQUIRE(cudaStreamSynchronize(stream) == cudaSuccess);

	std::vector<double> v_cpu(nvox), v_gpu(nvox);
	double max_abs_diff = 0.0;
	for (size_t idx = 0; idx < nvox; idx++)
	{
		const double c = static_cast<double>(MULTIDIM_ARRAY(vol_cpu)[idx]);
		const double g = static_cast<double>(h_img[idx]);
		REQUIRE(std::isfinite(g));
		v_cpu[idx] = c;
		v_gpu[idx] = g;
		max_abs_diff = std::max(max_abs_diff, std::fabs(c - g));
	}
	const double cc = computePearsonCC(v_cpu, v_gpu);
	INFO("dim=" << (is_3d ? "3D" : "2D") << " sizeof(T)=" << sizeof(T)
	     << " with_noise=" << with_noise << " max_abs_diff=" << max_abs_diff << " cc=" << cc);
	CHECK(max_abs_diff < 1e-5);
	CHECK(cc >= 0.999999);
}

MultidimArray<RFLOAT> makeHelicalTestVolume(int N, double rise_true, double twist_true, double phase_shift = 0.0)
{
	MultidimArray<RFLOAT> vol(N, N, N);
	vol.setXmippOrigin();
	const double r_center = static_cast<double>(N) * 0.20;
	const double r_sigma = static_cast<double>(N) * 0.06;
	for (long int k = STARTINGZ(vol); k <= FINISHINGZ(vol); k++)
	{
		for (long int i = STARTINGY(vol); i <= FINISHINGY(vol); i++)
		{
			for (long int j = STARTINGX(vol); j <= FINISHINGX(vol); j++)
			{
				const double r = std::sqrt(static_cast<double>(i * i + j * j));
				const double theta = std::atan2(static_cast<double>(i), static_cast<double>(j));
				const double phase = theta - DEG2RAD(twist_true) * (static_cast<double>(k) / rise_true) + phase_shift;
				const double dr = (r - r_center) / r_sigma;
				const double env_r = std::exp(-0.5 * dr * dr);
				const double axial = 1.0 + 0.45 * std::cos(2.0 * PI * static_cast<double>(k) / rise_true);
				const double val = env_r * axial * (1.0 + 0.55 * std::cos(phase) + 0.25 * std::sin(2.0 * phase));
				A3D_ELEM(vol, k, i, j) = static_cast<RFLOAT>(val);
			}
		}
	}
	return vol;
}
#endif // _CUDA_ENABLED

} // namespace

#ifdef _CUDA_ENABLED

TEST_CASE("PERF-02: multi-block cudaSoftMaskOutsideMapForHelix 2D 128x128 & 3D 64x64x64 vs CPU", "[v510][wave4][perf02][gpu]")
{
	REQUIRE(hasUsableCudaDevice());
	ScopedWave4Env env_sp("RELION_STOCK_PARITY", "0");
	ScopedWave4Env env_gopt("RELION_HELIX_GPU_OPT", "1");
	ScopedCudaStreamW4 st;

	// 2D 128x128: both zero-mask (2-pass reduction) and random-noise (1-pass), F32 and F64
	verifySoftMaskHelixParity<float>(128, 128, 1, 37.5, 0.0, 48.0, 26.0, 6.0, false, st.stream);
	verifySoftMaskHelixParity<float>(128, 128, 1, 37.5, 0.0, 48.0, 26.0, 6.0, true,  st.stream);
	verifySoftMaskHelixParity<double>(128, 128, 1, -52.0, 0.0, 48.0, 26.0, 6.0, false, st.stream);
	verifySoftMaskHelixParity<double>(128, 128, 1, -52.0, 0.0, 48.0, 26.0, 6.0, true,  st.stream);

	// 3D 64x64x64: both zero-mask (multi-block 2-pass) and random-noise (1-pass), F32 and F64
	verifySoftMaskHelixParity<float>(64, 64, 64, -27.5, 78.0, 24.0, 14.0, 4.0, false, st.stream);
	verifySoftMaskHelixParity<float>(64, 64, 64, -27.5, 78.0, 24.0, 14.0, 4.0, true,  st.stream);
	verifySoftMaskHelixParity<double>(64, 64, 64, 41.0, 84.5, 24.0, 14.0, 4.0, false, st.stream);
	verifySoftMaskHelixParity<double>(64, 64, 64, 41.0, 84.5, 24.0, 14.0, 4.0, true,  st.stream);

	// Repeat 2D zero-mask after 3D to confirm persistent reduction scratch has no cross-call corruption
	verifySoftMaskHelixParity<double>(128, 128, 1, 19.0, 0.0, 46.0, 24.0, 5.0, false, st.stream);

	// Also exercise caller-supplied external partials buffer (zero internal cache / zero cudaMalloc)
	{
		ScopedCudaBufW4<double> d_partials_ext(relion_helix::kHelixMaskPartialsCount);
		verifySoftMaskHelixParity<float>(128, 128, 1, 37.5, 0.0, 48.0, 26.0, 6.0, false, st.stream, d_partials_ext.ptr);
		verifySoftMaskHelixParity<double>(64, 64, 64, 41.0, 84.5, 24.0, 14.0, 4.0, false, st.stream, d_partials_ext.ptr);
	}

	relion_helix::releaseHelixDeviceCaches(-1);
}

TEST_CASE("PERF-02: cudaImposeHelicalSymmetryInRealSpaceFP64 & cudaCalcCCofHelicalSymmetryBatchFP64 repeated calls vs CPU", "[v510][wave4][perf02][gpu]")
{
	REQUIRE(hasUsableCudaDevice());

	const double rise_true = 2.5;
	const double twist_true = 22.0;
	const MultidimArray<RFLOAT> vol49 = makeHelicalTestVolume(49, rise_true, twist_true, 0.0);
	const MultidimArray<RFLOAT> vol64 = makeHelicalTestVolume(64, rise_true, twist_true, 0.35);

	// Part A: cudaImposeHelicalSymmetryInRealSpaceFP64 on 49^3 and 64^3 (tests buffer resize & reuse)
	struct ImposeSpec
	{
		const MultidimArray<RFLOAT> *vol;
		double sphere_r;
		double cyl_in;
		double cyl_out;
		double z_pct;
		double cw;
	};
	const ImposeSpec specs[2] = {
		{ &vol49, 22.0, 4.0, 18.0, 0.30, 4.0 },
		{ &vol64, 26.0, 4.0, 20.0, 0.30, 4.0 }
	};

	for (const ImposeSpec &sp : specs)
	{
		const MultidimArray<RFLOAT> &vin = *sp.vol;
		MultidimArray<RFLOAT> v_cpu = vin;
		{
			ScopedWave4Env e_sp("RELION_STOCK_PARITY", "0");
			ScopedWave4Env e_gopt("RELION_HELIX_GPU_OPT", "0");
			ScopedWave4Env e_sgpu("RELION_HELIX_SYM_GPU", "0");
			ScopedWave4Env e_copt("RELION_HELIX_CPU_OPT", "0");
			imposeHelicalSymmetryInRealSpace(
				v_cpu, 1.0, sp.sphere_r, sp.cyl_in, sp.cyl_out,
				sp.z_pct, rise_true, twist_true, sp.cw, false, -1);
		}

		double z_max = static_cast<double>(ZSIZE(vin)) * sp.z_pct * 0.5;
		if (z_max > static_cast<double>(FINISHINGZ(vin)) - 1.0)
			z_max = static_cast<double>(FINISHINGZ(vin)) - 1.0;
		double z_min = -z_max;
		if (z_min < static_cast<double>(STARTINGZ(vin)) + 1.0)
			z_min = static_cast<double>(STARTINGZ(vin)) + 1.0;

		MultidimArray<RFLOAT> v_gpu;
		v_gpu.reshape(vin);
		{
			ScopedWave4Env e_sp("RELION_STOCK_PARITY", "0");
			ScopedWave4Env e_gopt("RELION_HELIX_GPU_OPT", "1");
			const bool ok = relion_helix::cudaImposeHelicalSymmetryInRealSpaceFP64(
				MULTIDIM_ARRAY(vin), MULTIDIM_ARRAY(v_gpu),
				static_cast<int>(XSIZE(vin)), static_cast<int>(YSIZE(vin)), static_cast<int>(ZSIZE(vin)),
				static_cast<int>(STARTINGX(vin)), static_cast<int>(STARTINGY(vin)), static_cast<int>(STARTINGZ(vin)),
				sp.sphere_r, sp.sphere_r + sp.cw,
				sp.cyl_in - sp.cw, sp.cyl_in,
				sp.cyl_out, sp.cyl_out + sp.cw,
				z_min, z_max,
				rise_true, twist_true, sp.cw, /*gpu_dev_id=*/0);
			REQUIRE(ok);
		}

		const size_t nvox = static_cast<size_t>(MULTIDIM_SIZE(vin));
		std::vector<double> a_cpu(nvox), a_gpu(nvox);
		double max_abs_diff = 0.0;
		for (size_t idx = 0; idx < nvox; idx++)
		{
			const double c = static_cast<double>(MULTIDIM_ARRAY(v_cpu)[idx]);
			const double g = static_cast<double>(MULTIDIM_ARRAY(v_gpu)[idx]);
			REQUIRE(std::isfinite(g));
			a_cpu[idx] = c;
			a_gpu[idx] = g;
			max_abs_diff = std::max(max_abs_diff, std::fabs(c - g));
		}
		const double cc = computePearsonCC(a_cpu, a_gpu);
		INFO("impose N=" << XSIZE(vin) << " max_abs_diff=" << max_abs_diff << " cc=" << cc);
		CHECK(max_abs_diff < 1e-5);
		CHECK(cc >= 0.999999);
	}

	// Part B: Repeated cudaCalcCCofHelicalSymmetryBatchFP64 calls across varying batch sizes & volumes
	auto runBatchCheck = [&](const MultidimArray<RFLOAT> &vol, double r_min, double r_max, double z_pct,
	                         const std::vector<double> &rises, const std::vector<double> &twists)
	{
		const int n_cand = static_cast<int>(rises.size());
		REQUIRE(twists.size() == rises.size());

		int startZ_g = FLOOR((-1.0) * (static_cast<RFLOAT>(ZSIZE(vol)) * static_cast<RFLOAT>(z_pct) * static_cast<RFLOAT>(0.5)));
		int finishZ_g = CEIL(static_cast<RFLOAT>(ZSIZE(vol)) * static_cast<RFLOAT>(z_pct) * static_cast<RFLOAT>(0.5));
		if (startZ_g <= STARTINGZ(vol)) startZ_g = static_cast<int>(STARTINGZ(vol)) + 1;
		if (finishZ_g >= FINISHINGZ(vol)) finishZ_g = static_cast<int>(FINISHINGZ(vol)) - 1;

		std::vector<double> gpu_dev(n_cand, -1.0);
		std::vector<int> gpu_nvox(n_cand, 0);
		{
			ScopedWave4Env e_sp("RELION_STOCK_PARITY", "0");
			ScopedWave4Env e_gopt("RELION_HELIX_GPU_OPT", "1");
			const bool ok = relion_helix::cudaCalcCCofHelicalSymmetryBatchFP64(
				MULTIDIM_ARRAY(vol),
				static_cast<int>(XSIZE(vol)), static_cast<int>(YSIZE(vol)), static_cast<int>(ZSIZE(vol)),
				static_cast<int>(STARTINGX(vol)), static_cast<int>(STARTINGY(vol)), static_cast<int>(STARTINGZ(vol)),
				r_min, r_max, startZ_g, finishZ_g,
				rises.data(), twists.data(), n_cand,
				gpu_dev.data(), gpu_nvox.data(), /*gpu_dev_id=*/0);
			REQUIRE(ok);
		}

		std::vector<double> cpu_dev(n_cand, 0.0);
		double max_abs_diff = 0.0;
		{
			ScopedWave4Env e_gopt("RELION_HELIX_GPU_OPT", "0");
			ScopedWave4Env e_sgpu("RELION_HELIX_SYM_GPU", "0");
			for (int c = 0; c < n_cand; c++)
			{
				RFLOAT dev = 0.0;
				int nv = 0;
				REQUIRE(calcCCofHelicalSymmetry(vol, r_min, r_max, z_pct, rises[c], twists[c], dev, nv));
				cpu_dev[c] = static_cast<double>(dev);
				REQUIRE(std::isfinite(gpu_dev[c]));
				CHECK(gpu_nvox[c] == nv);
				const double abs_d = std::fabs(gpu_dev[c] - cpu_dev[c]);
				const double rel_d = abs_d / std::max(1.0, std::fabs(cpu_dev[c]));
				max_abs_diff = std::max(max_abs_diff, abs_d);
				const double cc_rel_tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-5 : 1e-3;
				CHECK(rel_d < cc_rel_tol);
			}
		}
		if (n_cand >= 3)
		{
			const double cc = computePearsonCC(cpu_dev, gpu_dev);
			const double cc_min = (sizeof(RFLOAT) == sizeof(double)) ? 0.999999 : 0.999;
			INFO("batch N=" << XSIZE(vol) << " n_cand=" << n_cand << " max_abs_diff=" << max_abs_diff << " cc=" << cc);
			CHECK(cc >= cc_min);
		}
	};

	// Batch 1 (4 cands on 49^3) -> Batch 2 (9 cands on 49^3, grow cand buffers) ->
	// Batch 3 (5 cands on 64^3, grow volume buffer) -> Batch 4 (4 cands on 49^3, reuse buffers without stale volume)
	runBatchCheck(vol49, 4.0, 18.0, 0.30,
	              {2.2, 2.5, 2.8, 3.1},
	              {20.0, 22.0, 24.0, 18.5});
	runBatchCheck(vol49, 4.0, 18.0, 0.30,
	              {2.1, 2.25, 2.4, 2.5, 2.6, 2.75, 2.9, 3.0, 3.2},
	              {19.0, 20.5, 21.5, 22.0, 22.5, 23.0, 24.0, 25.0, 26.0});
	runBatchCheck(vol64, 4.0, 20.0, 0.30,
	              {2.2, 2.4, 2.5, 2.7, 3.0},
	              {20.0, 21.0, 22.0, 23.0, 25.0});
	runBatchCheck(vol49, 4.0, 18.0, 0.30,
	              {2.2, 2.5, 2.8, 3.1},
	              {20.0, 22.0, 24.0, 18.5});

	// Part C: End-to-end localSearchHelicalSymmetry (single-upload GPU search vs CPU)
	RFLOAT r_cpu = 0.0, t_cpu = 0.0, r_gpu = 0.0, t_gpu = 0.0;
	{
		ScopedWave4Env e_gopt("RELION_HELIX_GPU_OPT", "0");
		ScopedWave4Env e_sgpu("RELION_HELIX_SYM_GPU", "0");
		ScopedWave4Env e_copt("RELION_HELIX_CPU_OPT", "0");
		localSearchHelicalSymmetry(
			vol49, 1.0, 22.0, 4.0, 18.0, 0.30,
			2.2, 2.8, 0.15, r_cpu,
			20.0, 24.0, 1.0, t_cpu,
			nullptr, /*do_gpu=*/false, -1);
	}
	{
		ScopedWave4Env e_sp("RELION_STOCK_PARITY", "0");
		ScopedWave4Env e_gopt("RELION_HELIX_GPU_OPT", "1");
		ScopedWave4Env e_sgpu("RELION_HELIX_SYM_GPU", "1");
		localSearchHelicalSymmetry(
			vol49, 1.0, 22.0, 4.0, 18.0, 0.30,
			2.2, 2.8, 0.15, r_gpu,
			20.0, 24.0, 1.0, t_gpu,
			nullptr, /*do_gpu=*/true, /*gpu_dev_id=*/0);
	}
	const double param_tol = (sizeof(RFLOAT) == sizeof(double)) ? 1e-5 : 2e-3;
	CHECK(std::fabs(static_cast<double>(r_gpu) - static_cast<double>(r_cpu)) < param_tol);
	CHECK(std::fabs(static_cast<double>(t_gpu) - static_cast<double>(t_cpu)) < param_tol);

	relion_helix::releaseHelixDeviceCaches(-1);
}

TEST_CASE("PERF-13b: TomoReconGpuSession --Fc FourierCrop & applyCtfResident on odd tilt counts + cache release", "[v510][wave4][perf13b][gpu]")
{
	REQUIRE(hasUsableCudaDevice());
	ScopedWave4Env env_sp("RELION_STOCK_PARITY", "0");

	struct ScopedTomoCacheCleanup
	{
		~ScopedTomoCacheCleanup()
		{
			relion_tomo::tomoGpuReleaseDeviceCache(-1);
		}
	} cache_cleanup;

	auto buildCtfs = [](int fc)
	{
		std::vector<relion_tomo::TomoReconCtfParams> ctfs(static_cast<size_t>(fc));
		for (int f = 0; f < fc; f++)
		{
			CTF ctf;
			const RFLOAT defU = 22000.0 + 1800.0 * static_cast<RFLOAT>(f - fc / 2);
			const RFLOAT defV = defU + 600.0;
			const RFLOAT defAng = 15.0 * static_cast<RFLOAT>(f);
			ctf.setValues(defU, defV, defAng, 300.0, 2.7, 0.1, 0.0, 1.0);
			ctf.initialise();
			relion_tomo::TomoReconCtfParams &p = ctfs[static_cast<size_t>(f)];
			p.K1 = ctf.getK1();
			p.K2 = ctf.getK2();
			p.K3 = ctf.getK3();
			p.K5 = ctf.getK5();
			p.Axx = ctf.getAxx();
			p.Axy = ctf.getAxy();
			p.Ayy = ctf.getAyy();
			p.scale = ctf.scale;
			bool hasMag = false;
			RFLOAT m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
			ctf.getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);
			p.has_mag = hasMag ? 1 : 0;
			p._pad = 0;
			p.m00 = m00; p.m01 = m01; p.m10 = m10; p.m11 = m11;
		}
		return ctfs;
	};

	const double factor = 2.0;
	const double pixelSizeAct = 4.0;

	// Exercise fc = 5 and a second small odd tilt count fc = 3 (plan & pool reuse across odd counts)
	for (int fc : {5, 3})
	{
		const int w = 64, h = 64;
		int w_out = 0, h_out = 0;
		relion_tomo::tomoResample2DOutputDims(w, h, /*do_resample=*/true, factor, /*keep_size_even=*/true, w_out, h_out);
		REQUIRE(w_out == 32);
		REQUIRE(h_out == 32);

		const size_t in_vox = static_cast<size_t>(w) * static_cast<size_t>(h) * static_cast<size_t>(fc);
		const size_t out_vox = static_cast<size_t>(w_out) * static_cast<size_t>(h_out) * static_cast<size_t>(fc);
		std::vector<float> h_in(in_vox);
		for (int f = 0; f < fc; f++)
		{
			const double dc = 1.5 + 0.6 * static_cast<double>(f);
			for (int y = 0; y < h; y++)
			{
				for (int x = 0; x < w; x++)
				{
					const size_t idx = (static_cast<size_t>(f) * static_cast<size_t>(h) + static_cast<size_t>(y)) * static_cast<size_t>(w) + static_cast<size_t>(x);
					const double dx = (static_cast<double>(x) - 32.0 + 1.2 * (f - fc / 2)) / 10.0;
					const double dy = (static_cast<double>(y) - 32.0 - 0.9 * (f - fc / 2)) / 10.0;
					h_in[idx] = static_cast<float>(
						dc
						+ 2.0 * std::exp(-0.5 * (dx * dx + dy * dy))
						+ 0.35 * std::sin(0.21 * x + 0.17 * y + 0.5 * f)
						+ 0.25 * std::cos(0.15 * x - 0.23 * y));
				}
			}
		}

		const std::vector<relion_tomo::TomoReconCtfParams> h_ctfs = buildCtfs(fc);

		// Optimized pooled/cached TomoReconGpuSession path (RELION_TOMO_RECON_GPU_OPT=1)
		std::vector<float> opt_stack(out_vox, 0.0f);
		std::vector<float> opt_psf(out_vox, 0.0f);
		{
			ScopedWave4Env env_opt("RELION_TOMO_RECON_GPU_OPT", "1");
			relion_tomo::TomoReconGpuSession session;
			std::string fail_reason;
			const bool ok_res = session.runZeroDcAndResample2DResident(
				h_in.data(), w, h, fc,
				/*do_zero_dc=*/true,
				/*do_resample=*/true,
				/*fourier_crop=*/true,
				factor,
				/*keep_size_even=*/true,
				w_out, h_out,
				/*reserve_psf_stack=*/true,
				/*gpu_dev_id=*/0,
				/*min_free_gpu_bytes=*/0,
				&fail_reason);
			INFO("runZeroDcAndResample2DResident(--Fc, fc=" << fc << ") fail_reason=" << fail_reason);
			REQUIRE(ok_res);
			REQUIRE(session.hasResidentStack());

			const bool ok_ctf = session.runApplyCtfResident(
				/*do_psf=*/true, pixelSizeAct, h_ctfs.data(), &fail_reason);
			INFO("runApplyCtfResident(fc=" << fc << ") fail_reason=" << fail_reason);
			REQUIRE(ok_ctf);
			REQUIRE(session.hasResidentPsfStack());

			REQUIRE(session.copyStackToHost(opt_stack.data()));
			REQUIRE(session.copyPsfStackToHost(opt_psf.data()));
			session.release();
		}

		// Reference non-pooled host-staged path (RELION_TOMO_RECON_GPU_OPT=0)
		std::vector<float> ref_stack(out_vox, 0.0f);
		std::vector<float> ref_psf(out_vox, 0.0f);
		{
			ScopedWave4Env env_opt("RELION_TOMO_RECON_GPU_OPT", "0");
			std::string fail_reason;
			REQUIRE(relion_tomo::tomoGpuZeroDcAndResample2D(
				h_in.data(), w, h, fc,
				/*do_zero_dc=*/true,
				/*do_resample=*/true,
				/*fourier_crop=*/true,
				factor,
				/*keep_size_even=*/true,
				ref_stack.data(), w_out, h_out,
				/*gpu_dev_id=*/0,
				/*min_free_gpu_bytes=*/0,
				&fail_reason));
			REQUIRE(relion_tomo::tomoGpuApplyCtf(
				ref_stack.data(), ref_psf.data(),
				w_out, h_out, fc, pixelSizeAct,
				h_ctfs.data(),
				/*gpu_dev_id=*/0,
				/*min_free_gpu_bytes=*/0,
				&fail_reason));
		}

		std::vector<double> d_opt_s(out_vox), d_ref_s(out_vox);
		std::vector<double> d_opt_p(out_vox), d_ref_p(out_vox);
		double max_diff_s = 0.0, max_diff_p = 0.0;
		for (size_t i = 0; i < out_vox; i++)
		{
			REQUIRE(std::isfinite(opt_stack[i]));
			REQUIRE(std::isfinite(opt_psf[i]));
			d_opt_s[i] = static_cast<double>(opt_stack[i]);
			d_ref_s[i] = static_cast<double>(ref_stack[i]);
			d_opt_p[i] = static_cast<double>(opt_psf[i]);
			d_ref_p[i] = static_cast<double>(ref_psf[i]);
			max_diff_s = std::max(max_diff_s, std::fabs(d_opt_s[i] - d_ref_s[i]));
			max_diff_p = std::max(max_diff_p, std::fabs(d_opt_p[i] - d_ref_p[i]));
		}
		INFO("PERF-13b fc=" << fc << " stack max_diff=" << max_diff_s << " psf max_diff=" << max_diff_p);
		CHECK(max_diff_s < 1e-5);
		CHECK(max_diff_p < 1e-5);
		CHECK(computePearsonCC(d_opt_s, d_ref_s) >= 0.999999);
		CHECK(computePearsonCC(d_opt_p, d_ref_p) >= 0.999999);
	}

	// Partial tail-batch self-test (fc=5 with forced_batch=2 -> 2 + 2 + 1 tail batch)
	{
		ScopedWave4Env env_opt("RELION_TOMO_RECON_GPU_OPT", "1");
		CHECK(relion_tomo::tomoReconTailBatchSelfTest(64, 64, 5, 2));
	}

	relion_tomo::tomoGpuReleaseDeviceCache(-1);
}

TEST_CASE("PERF-08: tomoAlignOzakiGemmSelfTest FP64 accuracy < 1e-10", "[v510][wave4][perf08][gpu]")
{
	REQUIRE(hasUsableCudaDevice());
	ScopedWave4Env env_sp("RELION_STOCK_PARITY", "0");

	double max_rel_err = 1.0;
	const bool ok = relion_tomo::tomoAlignOzakiGemmSelfTest(512, 512, 96, &max_rel_err);
	REQUIRE(ok);
	REQUIRE(std::isfinite(max_rel_err));
	INFO("tomoAlignOzakiGemmSelfTest(512, 512, 96) max_rel_err=" << max_rel_err);
	CHECK(max_rel_err < 1e-10);
}

#endif // _CUDA_ENABLED

TEST_CASE("PERF-18: Tapering::taper (32x32x32) & taper2D default vs RELION_STOCK_PARITY=1 parity", "[v510][wave4][perf18]")
{
	const int W = 32, H = 32, D = 32;
	const size_t nvox = static_cast<size_t>(W) * static_cast<size_t>(H) * static_cast<size_t>(D);

	BufferedImage<float> base_f(W, H, D);
	BufferedImage<double> base_d(W, H, D);
	for (int z = 0; z < D; z++)
	{
		for (int y = 0; y < H; y++)
		{
			for (int x = 0; x < W; x++)
			{
				const double val = 1.25
				                 + 0.80 * std::sin(0.21 * x + 0.13 * y - 0.17 * z)
				                 + 0.45 * std::cos(0.11 * x - 0.29 * y + 0.19 * z);
				base_f(x, y, z) = static_cast<float>(val);
				base_d(x, y, z) = val;
			}
		}
	}

	for (bool exact_mean : {false, true})
	{
		// float 32x32x32
		BufferedImage<float> fast_f = base_f;
		BufferedImage<float> stock_f = base_f;
		{
			ScopedWave4Env env_sp("RELION_STOCK_PARITY", "0");
			Tapering::taper(fast_f, 6.0, /*num_threads=*/2, exact_mean);
		}
		{
			ScopedWave4Env env_sp("RELION_STOCK_PARITY", "1");
			Tapering::taper(stock_f, 6.0, /*num_threads=*/2, exact_mean);
		}
		double max_abs_f = 0.0;
		std::vector<double> vf_fast(nvox), vf_stock(nvox);
		for (size_t idx = 0; idx < nvox; idx++)
		{
			const double a = static_cast<double>(fast_f[idx]);
			const double b = static_cast<double>(stock_f[idx]);
			REQUIRE(std::isfinite(a));
			REQUIRE(std::isfinite(b));
			vf_fast[idx] = a;
			vf_stock[idx] = b;
			max_abs_f = std::max(max_abs_f, std::fabs(a - b));
		}
		INFO("Tapering::taper<float> exactMean=" << exact_mean << " max_abs_diff=" << max_abs_f);
		CHECK(max_abs_f < 1e-6);
		CHECK(computePearsonCC(vf_fast, vf_stock) >= 0.999999);

		// double 32x32x32
		BufferedImage<double> fast_d = base_d;
		BufferedImage<double> stock_d = base_d;
		{
			ScopedWave4Env env_sp("RELION_STOCK_PARITY", "0");
			Tapering::taper(fast_d, 6.0, /*num_threads=*/2, exact_mean);
		}
		{
			ScopedWave4Env env_sp("RELION_STOCK_PARITY", "1");
			Tapering::taper(stock_d, 6.0, /*num_threads=*/2, exact_mean);
		}
		double max_abs_d = 0.0;
		for (size_t idx = 0; idx < nvox; idx++)
		{
			REQUIRE(std::isfinite(fast_d[idx]));
			REQUIRE(std::isfinite(stock_d[idx]));
			max_abs_d = std::max(max_abs_d, std::fabs(fast_d[idx] - stock_d[idx]));
		}
		INFO("Tapering::taper<double> exactMean=" << exact_mean << " max_abs_diff=" << max_abs_d);
		CHECK(max_abs_d < 1e-6);
	}

	// Also verify Tapering::taper2D on a 64x64 image
	const int W2 = 64, H2 = 64;
	const size_t npix2 = static_cast<size_t>(W2) * static_cast<size_t>(H2);
	BufferedImage<float> base2d(W2, H2);
	for (int y = 0; y < H2; y++)
	{
		for (int x = 0; x < W2; x++)
		{
			base2d(x, y) = static_cast<float>(0.75 + 0.5 * std::sin(0.15 * x - 0.19 * y));
		}
	}
	for (bool exact_mean : {false, true})
	{
		BufferedImage<float> fast2d = base2d;
		BufferedImage<float> stock2d = base2d;
		{
			ScopedWave4Env env_sp("RELION_STOCK_PARITY", "0");
			Tapering::taper2D(fast2d, 8.0, /*num_threads=*/2, exact_mean);
		}
		{
			ScopedWave4Env env_sp("RELION_STOCK_PARITY", "1");
			Tapering::taper2D(stock2d, 8.0, /*num_threads=*/2, exact_mean);
		}
		double max_abs_2d = 0.0;
		for (size_t idx = 0; idx < npix2; idx++)
		{
			REQUIRE(std::isfinite(fast2d[idx]));
			max_abs_2d = std::max(max_abs_2d, std::fabs(static_cast<double>(fast2d[idx]) - static_cast<double>(stock2d[idx])));
		}
		INFO("Tapering::taper2D<float> exactMean=" << exact_mean << " max_abs_diff=" << max_abs_2d);
		CHECK(max_abs_2d < 1e-6);
	}
}
