#ifndef ACC_SETTINGS_H_
#define ACC_SETTINGS_H_

#include "src/macros.h"
#include <cstdlib>

// Runtime toggle for VDAM / E-step host-pipeline optimizations:
//   0 = legacy behavior (per-particle syncs, per-iter cuFFT clear, single-shard CTF cache, per-iter scratch free)
//   1 = optimized (GPU-fused softmask bg, sync-free h7s10 FFT, pinned H2D ring, sharded/auto-bypass CTF cache, persistent cuFFT & VDAM scratch) [default]
//   2 = optimized + live end-to-end numerical self-check against reference host/CUB path
inline int getVdamPipeOptMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_VDAM_PIPE_OPT");
		if (env == NULL || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Runtime toggle for Refine3D thread-scaling & persistent MPI BPref staging:
//   0 = legacy behavior (all --j threads share 1 GPU, per-iter pinned BPref alloc/free)
//   1 = optimized (cap concurrent 3D GPU E-step workers per GPU to RELION_MAX_GPU_SCORERS=8 while
//       retaining full --j for CPU/FFTW/M-step/IO, plus persistent pinned BPref staging) [default]
//   2 = optimized + live self-check of persistent pinned BPref transfer & thread cap diagnostics
inline int getRefineThrOptMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_REFINE_THR_OPT");
		if (env == NULL || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

inline int getMaxGpuScorers()
{
	static const int cap = []() -> int {
		const char *env = std::getenv("RELION_MAX_GPU_SCORERS");
		if (env == NULL || env[0] == '\0')
			return 8;
		int v = std::atoi(env);
		if (v < 1) return 1;
		if (v > 32) return 32;
		return v;
	}();
	return cap;
}

// Runtime toggle for large-box FP64 2D-XY + 1D-Z slab/pencil GPU M-step reconstruction:
//   0 = legacy single-call 3D cuFFT only (falls back to CPU FFTW when 3D workspace overflows VRAM)
//   1 = slab/pencil FP64 cuFFT + slab-streamed upload when 3D single-call exceeds VRAM [default]
//   2 = live self-check comparing slab/pencil FP64 output against reference 3D cuFFT (tol < 1e-11)
inline int getReconSlabGpuMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_RECON_SLAB_GPU");
		if (env == NULL || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Runtime toggle for Wave 4A CtfRefine regularization & GPU L-BFGS acceleration
// (RELION_CTF_REG_FAST):
//   0 = off (legacy CPU diagnostics/basin-escape and fp64_ratio <= 4 GPU L-BFGS gate)
//   1 = on  (default: zero-redundancy Stage 3A, fused GPU diagnostics/1D-cost & L-BFGS)
//   2 = live self-check against stock CPU path (aborts on mismatch)
inline int getCtfRegFastMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_CTF_REG_FAST");
		if (env == nullptr || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Runtime toggle for Wave 4B Bayesian Polishing GPU async TIFF/ring H2D pipeline
// (RELION_POLISH_GPU_ASYNC):
//   0 = off (legacy synchronous patch upload/sync per batch)
//   1 = on  (default: hoisted buffers, persistent strip-parallel TIFF, 2-slot pinned ring + events)
//   2 = live self-check against synchronous FP64 path
inline int getPolishGpuAsyncMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_POLISH_GPU_ASYNC");
		if (env == nullptr || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Strictly opt-in FP32 precision mode for Bayesian Polishing GPU FFT/correlation
// (RELION_POLISH_GPU_FP32):
//   0 = off (default: exact IEEE-754 FP64 math matching Stock RELION 5.1.1)
//   1 = on  (opt-in FP32 cuFFT/correlation acceleration on consumer GPUs)
//   2 = live self-check comparing FP32 vs exact FP64 per micrograph
inline int getPolishGpuFp32Mode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_POLISH_GPU_FP32");
		if (env == nullptr || env[0] == '\0')
			return 0;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Runtime toggle for Wave 5A small-L2 (4-6 MB L2) 3D E-step texture locality
// (RELION_SMALL_L2_OPT):
//   0 = off (legacy CTA grid order and ksplit cap)
//   1 = on  (default: L2-aware shell-outer CTA swizzling & shell cap when l2Bytes < 32 MiB)
//   2 = live self-check comparing swizzled vs unswizzled diff2 output
inline int getSmallL2OptMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_SMALL_L2_OPT");
		if (env == nullptr || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

// Runtime toggle for Wave 5B MPI Class3D Blush multi-GPU work-stealing
// (RELION_BLUSH_MPI_PARALLEL):
//   0 = off (legacy serial per-follower class loop)
//   1 = on  (default: OpenMP parallel per-follower class submission to shared multi-GPU Blush daemon)
//   2 = live self-check verifying parallel vs serial Blush output parity on first owned class
inline int getBlushMpiParallelMode()
{
	static const int mode = []() -> int {
		const char *env = std::getenv("RELION_BLUSH_MPI_PARALLEL");
		if (env == nullptr || env[0] == '\0')
			return 1;
		int v = std::atoi(env);
		if (v < 0) return 0;
		if (v > 2) return 2;
		return v;
	}();
	return mode;
}

#ifdef ACC_DOUBLE_PRECISION
	#define XFLOAT double
	#if !defined(_CUDA_ENABLED) && !defined(_HIP_ENABLED)
		typedef struct{ XFLOAT x; XFLOAT y;} double2;
	#endif
	#define ACCCOMPLEX double2
#else
	#define XFLOAT float
	#if !defined(_CUDA_ENABLED) && !defined(_HIP_ENABLED)
		typedef struct{ XFLOAT x; XFLOAT y;} float2;
	#endif
	#define ACCCOMPLEX float2
#endif

#ifdef _CUDA_ENABLED
	#define accGPUGetDeviceCount cudaGetDeviceCount
	#define accGPUDeviceProp cudaDeviceProp
	#define accGPUGetDeviceProperties cudaGetDeviceProperties
	#define accGPUDeviceSynchronize cudaDeviceSynchronize
	#define accGPUSetDevice cudaSetDevice
	#define accGPUMemGetInfo cudaMemGetInfo
	#define MlOptimiserAccGPU MlOptimiserCuda
	#define AutoPickerAccGPU AutoPickerCuda
#elif _HIP_ENABLED
	#define accGPUGetDeviceCount hipGetDeviceCount
	#define accGPUDeviceProp hipDeviceProp_t
	#define accGPUGetDeviceProperties hipGetDeviceProperties
	#define accGPUDeviceSynchronize hipDeviceSynchronize
	#define accGPUSetDevice hipSetDevice
	#define accGPUMemGetInfo hipMemGetInfo
	#define MlOptimiserAccGPU MlOptimiserHip
	#define AutoPickerAccGPU AutoPickerHip
#elif _SYCL_ENABLED
	#define MlOptimiserAccGPU MlOptimiserSYCL
#endif

#endif /* ACC_SETTINGS_H_ */
