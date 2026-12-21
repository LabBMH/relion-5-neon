#ifndef RELION_TOMO_CTF_REFINE_GPU_H
#define RELION_TOMO_CTF_REFINE_GPU_H

#include <vector>
#include <src/jaz/image/buffered_image.h>
#include <src/jaz/optics/aberration_fit.h>

class Tomogram;
class ParticleSet;
class ParticleIndex;
class AberrationsCache;

namespace relion_tomo
{

#ifdef _CUDA_ENABLED

// Manages GPU-resident reference half-maps (strictly isolated OwnHalf),
// aberration caches, per-tomogram tilt stack (or streaming fallback for
// 11-12 GiB GPUs), and batched FP64 accumulation for relion_tomo_refine_ctf[_mpi].
class TomoCtfRefineGpuContext
{
	public:
		TomoCtfRefineGpuContext();
		~TomoCtfRefineGpuContext();

		TomoCtfRefineGpuContext(const TomoCtfRefineGpuContext&) = delete;
		TomoCtfRefineGpuContext& operator=(const TomoCtfRefineGpuContext&) = delete;

		// Upload both half-set Fourier reference maps (image_FS[0] and image_FS[1])
		// and aberration caches (symmetrical / phaseShift) once per run.
		// Returns false if live free VRAM is insufficient (caller falls back to CPU).
		bool init(
				const std::vector<BufferedImage<fComplex>>& referenceFS,
				const AberrationsCache& aberrationsCache,
				int boxSize,
				int opticsGroupCount,
				bool verbose);

		// Release all persistent and per-tomogram GPU allocations.
		void release();

		bool isInitialized() const;

		// Upload per-tomogram auxiliary tables (doseWeights, freqWeights, xRanges)
		// and upload tomogram.stack (FP32) if it fits within 60% of live free VRAM
		// (otherwise streams extracted squares per batch so 11-12 GiB GPUs never OOM).
		// Returns false if VRAM is insufficient for auxiliary tables (caller falls back to CPU).
		bool beginTomogram(
				const Tomogram& tomogram,
				const BufferedImage<float>& freqWeights,
				const BufferedImage<float>& doseWeights,
				const BufferedImage<int>& xRanges,
				bool verbose);

		// Release per-tomogram GPU allocations while keeping reference maps & aberration caches.
		void endTomogram();

		bool isTomogramReady() const;
		bool isStackOnGpu() const;

		// Stage 1 (refineDefocus): Exact GPU extraction + batched 2D R2C cuFFT +
		// FP64 Fourier phase shift + 3D OwnHalf trilinear forward projection +
		// FP64 EvenData accumulation per frame (sh x s x fc).
		// Returns false ONLY on pre-flight VRAM/plan failure (before accumulation starts);
		// runtime CUDA/cuFFT failures during accumulation clean up and call REPORT_ERROR.
		bool accumulateDefocus(
				const Tomogram& tomogram,
				const ParticleSet& particleSet,
				const std::vector<ParticleIndex>& tomoParticles,
				int f0, int f1,
				int cpu_threads,
				BufferedImage<aberration::EvenData>& evenData,
				bool verbose);

		// Stage 2 (updateScale): Exact GPU extraction + batched 2D R2C cuFFT +
		// FP64 Fourier phase shift + 3D OwnHalf trilinear forward projection +
		// unscaled AmplitudeModulated CTF + doseWeight + FP64 sum_prdObs_f / sum_prdSqr_f.
		// Returns false ONLY on pre-flight VRAM/plan failure; runtime errors call REPORT_ERROR.
		bool accumulateScale(
				const Tomogram& tomogram,
				const ParticleSet& particleSet,
				const std::vector<ParticleIndex>& tomoParticles,
				int f0, int f1,
				int cpu_threads,
				std::vector<double>& sum_prdObs_f,
				std::vector<double>& sum_prdSqr_f,
				bool verbose);

		// Stage 3 (updateAberrations): Exact GPU extraction + batched 2D R2C cuFFT +
		// FP64 Fourier phase shift + 3D OwnHalf trilinear forward projection +
		// FP64 EvenData & OddData accumulation per optics group (sh x s per group).
		// Returns false ONLY on pre-flight VRAM/plan failure; runtime errors call REPORT_ERROR.
		bool accumulateAberrations(
				const Tomogram& tomogram,
				const ParticleSet& particleSet,
				const std::vector<ParticleIndex>& tomoParticles,
				int f0, int f1,
				int cpu_threads,
				std::vector<BufferedImage<aberration::EvenData>>& evenData_perGroup,
				std::vector<BufferedImage<aberration::OddData>>& oddData_perGroup,
				bool verbose);

	private:
		struct Impl;
		Impl* impl_;
};

#endif // _CUDA_ENABLED

} // namespace relion_tomo

#endif // RELION_TOMO_CTF_REFINE_GPU_H
