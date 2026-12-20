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
