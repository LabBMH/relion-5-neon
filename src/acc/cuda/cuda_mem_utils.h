#ifndef CUDA_DEVICE_MEM_UTILS_H_
#define CUDA_DEVICE_MEM_UTILS_H_

#ifdef _CUDA_ENABLED
#include <cuda_runtime.h>
#include <curand.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include "src/neon_env.h"
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/cuda/custom_allocator.cuh"
#endif


#include <signal.h>
#include <fstream>
#include <iostream>
#include <vector>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "src/complex.h"

// Forward definition
template <typename T>  class AccPtr;

/**
 * Print cuda device memory info
 */
static void cudaPrintMemInfo()
{
	size_t free;
	size_t total;
	DEBUG_HANDLE_ERROR(cudaMemGetInfo( &free, &total ));
	float free_hr(free/(1024.*1024.));
	float total_hr(total/(1024.*1024.));
    printf( "free %.2fMiB, total %.2fMiB, used %.2fMiB\n",
    		free_hr, total_hr, total_hr - free_hr);
}

template< typename T>
static inline
void cudaCpyHostToDevice( T *h_ptr, T *d_ptr, size_t size)
{
	DEBUG_HANDLE_ERROR(cudaMemcpy( d_ptr, h_ptr, size * sizeof(T), cudaMemcpyHostToDevice));
};

template< typename T>
static inline
void cudaCpyHostToDevice( T *h_ptr, T *d_ptr, size_t size, cudaStream_t &stream)
{
	DEBUG_HANDLE_ERROR(cudaMemcpyAsync( d_ptr, h_ptr, size * sizeof(T), cudaMemcpyHostToDevice, stream));
};

template< typename T>
static inline
void cudaCpyDeviceToHost( T *d_ptr, T *h_ptr, size_t size)
{
	DEBUG_HANDLE_ERROR(cudaMemcpy( h_ptr, d_ptr, size * sizeof(T), cudaMemcpyDeviceToHost));
};

template< typename T>
static inline
void cudaCpyDeviceToHost( T *d_ptr, T *h_ptr, size_t size, cudaStream_t &stream)
{
	DEBUG_HANDLE_ERROR(cudaMemcpyAsync( h_ptr, d_ptr, size * sizeof(T), cudaMemcpyDeviceToHost, stream));
};

template< typename T>
static inline
void cudaCpyDeviceToDevice( T *src, T *des, size_t size, cudaStream_t stream)
{
	DEBUG_HANDLE_ERROR(cudaMemcpyAsync( des, src, size * sizeof(T), cudaMemcpyDeviceToDevice, stream));
};

template< typename T>
static inline
void cudaMemInit( T *ptr, T value, size_t size)
{
	DEBUG_HANDLE_ERROR(cudaMemset( ptr, value, size * sizeof(T)));
};

template< typename T>
static inline
void cudaMemInit( T *ptr, T value, size_t size, cudaStream_t &stream)
{
	DEBUG_HANDLE_ERROR(cudaMemsetAsync( ptr, value, size * sizeof(T), stream));
};

#ifdef _CUDA_ENABLED
namespace relion_cuda {

/**
 * RAII helper to switch to a target CUDA device and restore the previous device on exit.
 * - When enable == false: touches zero CUDA APIs and ok() returns true.
 * - When dev_id < 0: fails safely (ok() == false) unless allow_current_on_neg is true,
 *   in which case the currently active CUDA device is verified and kept.
 */
class ScopedCudaDevice
{
public:
	ScopedCudaDevice(bool enable, int dev_id, bool allow_current_on_neg = false)
		: enabled_(enable), has_prev_(false), switched_(false), prev_dev_(-1), ok_(true)
	{
		if (!enabled_)
			return;
		if (dev_id < 0)
		{
			if (!allow_current_on_neg)
			{
				ok_ = false;
				return;
			}
			int count = 0;
			if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0 ||
			    cudaGetDevice(&prev_dev_) != cudaSuccess)
			{
				cudaGetLastError();
				ok_ = false;
				return;
			}
			has_prev_ = true;
			return;
		}
		if (cudaGetDevice(&prev_dev_) == cudaSuccess)
		{
			has_prev_ = true;
			if (prev_dev_ == dev_id)
				return;
		}
		else
		{
			cudaGetLastError();
			prev_dev_ = -1;
		}
		if (cudaSetDevice(dev_id) != cudaSuccess)
		{
			cudaGetLastError();
			ok_ = false;
			return;
		}
		switched_ = true;
	}

	explicit ScopedCudaDevice(int dev_id, bool allow_current_on_neg = false)
		: ScopedCudaDevice(true, dev_id, allow_current_on_neg) {}

	~ScopedCudaDevice()
	{
		if (enabled_ && switched_ && has_prev_ && prev_dev_ >= 0)
		{
			if (cudaSetDevice(prev_dev_) != cudaSuccess)
				cudaGetLastError();
		}
	}

	ScopedCudaDevice(const ScopedCudaDevice &) = delete;
	ScopedCudaDevice &operator=(const ScopedCudaDevice &) = delete;

	bool ok() const { return ok_; }

private:
	bool enabled_;
	bool has_prev_;
	bool switched_;
	int prev_dev_;
	bool ok_;
};

/**
 * Thread-safe, process-wide CUDA peer access validator (dev_dst <- dev_src).
 * Lazily enables peer access and runs a one-time 256-byte loopback integrity probe to
 * catch silent P2P DMA drops under PCIe ACS / IOMMU or mixed-arch multi-GPU setups.
 * Disables peer access and returns false on probe mismatch so callers fall back cleanly
 * to verified pinned-host staging.
 */
inline bool verifyAndEnablePeerAccess(int dev_dst, int dev_src)
{
	if (dev_dst == dev_src || dev_dst < 0 || dev_src < 0)
		return false;
	if (!neon_env::flag("RELION_CUDA_P2P", true))
		return false;

	static std::mutex mu;
	static std::unordered_map<uint64_t, int> state; // 1 = verified enabled, 0 = unavailable/broken
	const uint64_t key = (static_cast<uint64_t>(static_cast<uint32_t>(dev_dst)) << 32) |
	                     static_cast<uint32_t>(dev_src);
	std::lock_guard<std::mutex> lk(mu);
	auto it = state.find(key);
	if (it != state.end())
		return it->second == 1;

	int can = 0;
	bool verified = false;
	bool peer_enabled = false;
	if (cudaDeviceCanAccessPeer(&can, dev_dst, dev_src) == cudaSuccess && can != 0)
	{
		ScopedCudaDevice gd(dev_dst);
		if (gd.ok())
		{
			cudaError_t err = cudaDeviceEnablePeerAccess(dev_src, 0);
			if (err == cudaSuccess || err == cudaErrorPeerAccessAlreadyEnabled)
			{
				if (err == cudaErrorPeerAccessAlreadyEnabled)
					cudaGetLastError();
				peer_enabled = true;
			}
			else
			{
				cudaGetLastError();
			}
		}
	}
	else
	{
		cudaGetLastError();
	}

	if (peer_enabled)
	{
		constexpr size_t kProbeWords = 64;
		constexpr size_t kProbeBytes = kProbeWords * sizeof(uint32_t);
		uint32_t h_src[kProbeWords];
		uint32_t h_init[kProbeWords];
		uint32_t h_out[kProbeWords];
		for (size_t i = 0; i < kProbeWords; i++)
		{
			h_src[i]  = 0xA55A1234u ^ (static_cast<uint32_t>(i) * 0x9E3779B9u);
			h_init[i] = ~h_src[i];
			h_out[i]  = 0u;
		}
		uint32_t *d_dst = nullptr;
		uint32_t *d_src = nullptr;
		cudaStream_t probe_st = nullptr;
		bool setup_ok = false;

		{
			ScopedCudaDevice gs(dev_src);
			if (gs.ok() &&
			    cudaMalloc(reinterpret_cast<void **>(&d_src), kProbeBytes) == cudaSuccess &&
			    cudaMemcpy(d_src, h_src, kProbeBytes, cudaMemcpyHostToDevice) == cudaSuccess &&
			    cudaDeviceSynchronize() == cudaSuccess)
			{
				ScopedCudaDevice gd(dev_dst);
				if (gd.ok() &&
				    cudaMalloc(reinterpret_cast<void **>(&d_dst), kProbeBytes) == cudaSuccess &&
				    cudaMemcpy(d_dst, h_init, kProbeBytes, cudaMemcpyHostToDevice) == cudaSuccess &&
				    cudaStreamCreateWithFlags(&probe_st, cudaStreamNonBlocking) == cudaSuccess &&
				    cudaDeviceSynchronize() == cudaSuccess)
				{
					setup_ok = true;
				}
			}
			if (!setup_ok)
				cudaGetLastError();
		}

		if (setup_ok)
		{
			ScopedCudaDevice gd(dev_dst);
			if (gd.ok() &&
			    cudaMemcpyPeerAsync(d_dst, dev_dst, d_src, dev_src, kProbeBytes, probe_st) == cudaSuccess &&
			    cudaStreamSynchronize(probe_st) == cudaSuccess &&
			    cudaMemcpy(h_out, d_dst, kProbeBytes, cudaMemcpyDeviceToHost) == cudaSuccess)
			{
				if (std::memcmp(h_out, h_src, kProbeBytes) == 0)
				{
					verified = true;
				}
				else
				{
					std::fprintf(stderr,
						"[RELION-Neon] WARNING: CUDA P2P (%d <- %d) reported supported by driver "
						"but failed 256-byte integrity probe (likely PCIe ACS / IOMMU); "
						"disabling P2P and falling back to verified pinned-host staging.\n",
						dev_dst, dev_src);
				}
			}
			else
			{
				cudaGetLastError();
			}
		}

		if (probe_st != nullptr) { ScopedCudaDevice gd(dev_dst); if (gd.ok()) { cudaStreamDestroy(probe_st); cudaGetLastError(); } }
		if (d_dst != nullptr)    { ScopedCudaDevice gd(dev_dst); if (gd.ok()) { cudaFree(d_dst); cudaGetLastError(); } }
		if (d_src != nullptr)    { ScopedCudaDevice gs(dev_src); if (gs.ok()) { cudaFree(d_src); cudaGetLastError(); } }
		if (!verified)
		{
			ScopedCudaDevice gd(dev_dst);
			if (gd.ok())
			{
				cudaDeviceDisablePeerAccess(dev_src);
				cudaGetLastError();
			}
		}
	}

	state[key] = verified ? 1 : 0;
	return verified;
}

} // namespace relion_cuda
#endif

#endif
