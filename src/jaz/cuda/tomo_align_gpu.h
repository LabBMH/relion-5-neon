// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
#ifndef RELION_TOMO_ALIGN_GPU_H
#define RELION_TOMO_ALIGN_GPU_H

#include <cstdlib>
#include <vector>
#include <src/jaz/image/buffered_image.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/gravis/t3Vector.h>
#include <src/jaz/gravis/t4Matrix.h>
#include <src/jaz/tomography/prediction.h>
#include "src/neon_env.h"

class Tomogram;
class ParticleSet;
class ParticleIndex;
class AberrationsCache;
class TomoReferenceMap;

namespace relion_tomo
{

enum class AlignGpuDeformType : int
{
	None = 0,
	Linear = 1,
	Spline = 2,
	Fourier = 3
};

struct AlignGpuMotionDesc
{
	bool hasMotion = false;
	int bc = 0;
	const double* basis = nullptr; // pc x bc row-major FP64
};

struct AlignGpuDeformDesc
{
	AlignGpuDeformType type = AlignGpuDeformType::None;
	double imageCentreX = 0.0;
	double imageCentreY = 0.0;
	int gridWidth = 0;
	int gridHeight = 0;
	double gridSpacingX = 1.0;
	double gridSpacingY = 1.0;
	int numSpatialFreqs = 0;
	std::vector<double> spatialFreqs; // [2 * numSpatialFreqs]: (fx, fy) pairs for Fourier 2D deformation
};

struct AlignGpuLbfgsConfig
{
	int pc = 0;
	int fc = 0;
	int diam = 0;
	int firstFrame = 0;
	int lastFrame = -1;
	int fs = 0;
	int xs = 0;
	int posBlock = 0;
	int motBlock = 0;
	int defBlock = 0;
	int mpc = 0;
	int dc = 0;

	bool constParticles = false;
	bool constAngles = false;
	bool constShifts = false;
	bool perFrame2DDeformation = false;
	bool alignFirstFrame = true;

	int maxRange = 0;
	double paddingFactor = 1.0;
	double rangeRegulariser = 0.0;
	double angleScale = 0.001;

	AlignGpuMotionDesc motion;
	AlignGpuDeformDesc deform;
};

// STA-2 Phase B GPU optimization toggle:
// 0 = legacy unspecialized Phase B GPU kernel + host frameMats
// 1 = optimized specialized kernel + 2-stage deterministic reduction + GPU frameMats + CUDA Graph (default)
// 2 = live self-check of optimized path vs legacy Phase B GPU path (evals 0, 1, 2 and every 64th)
// Forced to 0 under RELION_STOCK_PARITY=1 or RELION_TOMO_ALIGN_GPU=0.
inline int tomoAlignGpuOptMode()
{
	if (neon_env::stockParity())
		return 0;
	if (!neon_env::flag("RELION_TOMO_ALIGN_GPU", true, /*honor_parity=*/false))
		return 0;
	return neon_env::mode("RELION_TOMO_ALIGN_GPU_OPT", 1, 2);
}

// PERF-08: Dense STA Phase B L-BFGS GP motion GEMM Ozaki FP32-split toggle:
// 0 = exact cublasDgemm
// 1 = Ozaki 5-slice IEEE FP32 cublasSgemmBatched (CUBLAS_PEDANTIC_MATH) when M*N*K >= 128M (default)
// 2 = live self-check of Ozaki vs exact cublasDgemm on evals 0, 1, 2 and every 64th eval
// Forced to 0 under RELION_STOCK_PARITY=1 or RELION_TOMO_STOCK_BUG_COMPAT=1.
// When RELION_TOMO_ALIGN_OZAKI is not explicitly set, also returns 0 whenever
// RELION_TOMO_ALIGN_GPU_OPT=2 or RELION_TOMO_ALIGN_GPU=2 strict FP64 self-checks are active.
inline int tomoAlignOzakiMode()
{
	if (neon_env::stockParity() ||
	    neon_env::flag("RELION_TOMO_STOCK_BUG_COMPAT", false, /*honor_parity=*/false))
		return 0;
	const char* explicit_env = std::getenv("RELION_TOMO_ALIGN_OZAKI");
	if (explicit_env == nullptr || explicit_env[0] == '\0')
	{
		if (tomoAlignGpuOptMode() == 2 ||
		    neon_env::mode("RELION_TOMO_ALIGN_GPU", 1, 2) == 2)
			return 0;
	}
	return NEON_ENV_CACHED_MODE("RELION_TOMO_ALIGN_OZAKI", 1, 2);
}

#ifdef _CUDA_ENABLED

// Unit-test hook for PERF-08 Ozaki FP32-split GEMM vs exact cublasDgemm.
// Computes row-major C(M x N) = A(M x K) * B(K x N) on GPU using both paths,
// writes max relative error to *max_rel_err_out (if non-null), and returns true
// iff all outputs are finite and max_rel_err <= 1e-8.
bool tomoAlignOzakiGemmSelfTest(int M, int N, int K, double* max_rel_err_out);

// Phase A: GPU-accelerated Prediction::computeCroppedCCs.
// Strictly enforces gold-standard half-set isolation (referenceMap.image_FS[hs]).
// Returns true on success (output written to outCCs).
// Returns false on clean pre-flight fallback (e.g. VRAM headroom) without mutating outCCs.
// Reports fatal error via REPORT_ERROR_STR on post-mutation CUDA/cuFFT failures.
bool gpuComputeCroppedCCs(
		const ParticleSet& dataSet,
		const std::vector<ParticleIndex>& partIndices,
		const Tomogram& tomogram,
		const AberrationsCache& aberrationsCache,
		const TomoReferenceMap& referenceMap,
		const BufferedImage<float>& freqWeights,
		const BufferedImage<float>& doseWeights,
		const std::vector<int>& sequence,
		const BufferedImage<int>& xRanges,
		int maxRange,
		bool flip_value,
		int num_threads,
		double paddingFactor,
		Prediction::HalfSet halfSet,
		std::vector<BufferedImage<double>>& outCCs,
		bool verbose);

// Phase B: GPU-resident FP64 ModularAlignment::gradAndValue evaluator.
// Uploads CCs and optional GP motion basis once before LBFGS::optimize.
// Evaluates data-term cost and data-term gradient in FP64 on GPU;
// caller adds motion and deformation priors identically on host.
class TomoAlignLbfgsGpuContext
{
	public:
		TomoAlignLbfgsGpuContext();
		~TomoAlignLbfgsGpuContext();

		TomoAlignLbfgsGpuContext(const TomoAlignLbfgsGpuContext&) = delete;
		TomoAlignLbfgsGpuContext& operator=(const TomoAlignLbfgsGpuContext&) = delete;

		// Pre-flight VRAM check (<= 60% live free VRAM for d_CCs) and one-time upload.
		// Returns false cleanly on insufficient VRAM or unsupported model configuration.
		bool init(
				const AlignGpuLbfgsConfig& cfg,
				const std::vector<BufferedImage<double>>& CCs,
				const std::vector<gravis::d3Vector>& initialPos,
				const std::vector<gravis::d2Vector>& original2DPos,
				const std::vector<gravis::d4Matrix>& frameProj,
				const gravis::d4Matrix& minusCentre,
				const gravis::d4Matrix& plusCentre,
				bool verbose);

		void release();
		bool isInitialized() const;

		// Fast STA-2 path: constructs frame projection matrices on GPU from persistent
		// centProj + x, runs specialized low-register kernel + deterministic 2-stage
		// block reduction inside a lazily-captured CUDA Graph on a dedicated stream.
		// Reports fatal error via REPORT_ERROR_STR on CUDA/cuBLAS execution failures.
		double evalDataTerm(
				const std::vector<double>& x,
				std::vector<double>& gradDest) const;

		// Legacy Phase B path: accepts host-computed frame matrices and runs unspecialized kernel.
		// Used when RELION_TOMO_ALIGN_GPU_OPT=0 and for RELION_TOMO_ALIGN_GPU_OPT=2 self-check.
		double evalDataTerm(
				const std::vector<double>& x,
				const std::vector<gravis::d4Matrix>& P,
				const std::vector<gravis::d4Matrix>& P_phi,
				const std::vector<gravis::d4Matrix>& P_theta,
				const std::vector<gravis::d4Matrix>& P_psi,
				std::vector<double>& gradDest) const;

	private:
		struct Impl;
		Impl* impl_;
};

#endif // _CUDA_ENABLED

} // namespace relion_tomo

#endif // RELION_TOMO_ALIGN_GPU_H
