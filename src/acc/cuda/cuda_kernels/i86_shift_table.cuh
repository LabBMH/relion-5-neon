// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef I86_SHIFT_TABLE_CUH_
#define I86_SHIFT_TABLE_CUH_
/*
 * I86 translated-image tables for wavg_tiled/wavg_tiled_grp and backproject3D_bp8
 * (adapted from genisvalentin/relion relion-opt-v16, GPLv2).
 *
 * Precomputes translatePixel(x, y, tx, ty, img_r, img_i) once per (pixel, translation)
 * for an image instead of recomputing sincosf per significant (orientation, pixel, translation).
 *
 * Runtime controls:
 *   RELION_I86_TAB       : unset/1 = on (default), 0 = off, 2 = bitwise self-check
 *   RELION_I86_TAB_MAXMB : max MB per image for tables (default 128)
 *   RELION_I86_BP8COL    : 0 = global bp table, 1 = per-thread smem column,
 *                          2 = smem column + packed float2 pairs (default, T <= 40)
 */
#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include "src/acc/cuda/cuda_kernels/cuda_device_utils.cuh"

namespace i86tab {

struct Ctx
{
	const float2 *wavg = nullptr;
	const float2 *bp = nullptr;
	const XFLOAT *src_wavg = nullptr;
	const XFLOAT *src_bp = nullptr;
	const XFLOAT *trans_x = nullptr;
	int wavg_imgX = 0, wavg_imgY = 0, wavg_maxR = 0;
	unsigned long T = 0;
	unsigned long np = 0;
	unsigned long long *chk = nullptr;
	bool bp_col = false;
};

inline Ctx &ctx() { static thread_local Ctx c; return c; }

// RAII guard ensures thread-local i86tab::ctx() is always cleared on scope exit.
struct CtxGuard
{
	CtxGuard() { ctx() = Ctx(); }
	~CtxGuard() { ctx() = Ctx(); }
	CtxGuard(const CtxGuard &) = delete;
	CtxGuard &operator=(const CtxGuard &) = delete;
};

inline int mode()
{
	static const int m = [] {
		const char *e = std::getenv("RELION_I86_TAB");
		return (e && *e) ? std::atoi(e) : 1;
	}();
	return m;
}

constexpr size_t kMaxDynSmem = 47 * 1024;
constexpr unsigned long kBp8MaxT = 512;
inline bool wavgTabFits(unsigned long T) { return (size_t)4 * T * sizeof(XFLOAT) <= kMaxDynSmem; }

inline int bp8Col()
{
	static const int m = [] {
		const char *e = std::getenv("RELION_I86_BP8COL");
		return (e && *e) ? std::atoi(e) : 2;
	}();
	return m;
}
constexpr unsigned long kBp8ColMaxBytes = 38 * 1024;
inline bool bp8ColFits(unsigned long T) { return T * 128 * 8 <= kBp8ColMaxBytes; }

inline size_t maxBytes()
{
	static const size_t b = [] {
		const char *e = std::getenv("RELION_I86_TAB_MAXMB");
		return (size_t)((e && *e) ? std::atol(e) : 128) << 20;
	}();
	return b;
}

struct Totals
{
	std::atomic<unsigned long long> images{0}, skipped{0}, mism{0}, cmp{0};
	~Totals()
	{
		if (mode() == 2 && cmp.load() > 0)
			std::fprintf(stderr, "I86_TAB_CHECK %s comparisons %llu mismatches %llu\n",
					mism.load() ? "mismatch" : "ok", cmp.load(), mism.load());
	}
};
inline Totals &totals() { static Totals t; return t; }

// Multi-GPU-safe per-thread check buffer on the current device and given stream.
inline unsigned long long *chkBuffer(cudaStream_t stream)
{
	static thread_local unsigned long long *b = nullptr;
	static thread_local int b_dev = -1;
	int cur_dev = 0;
	if (cudaGetDevice(&cur_dev) != cudaSuccess)
		return nullptr;
	if (b != nullptr && b_dev != cur_dev)
	{
		int prev = cur_dev;
		if (cudaSetDevice(b_dev) == cudaSuccess)
			cudaFree(b);
		cudaSetDevice(prev);
		b = nullptr;
		b_dev = -1;
	}
	if (b == nullptr)
	{
		if (cudaMalloc((void **)&b, 2 * sizeof(unsigned long long)) != cudaSuccess)
		{
			b = nullptr;
			return nullptr;
		}
		b_dev = cur_dev;
	}
	cudaMemsetAsync(b, 0, 2 * sizeof(unsigned long long), stream);
	return b;
}

inline void collect(unsigned long long *b)
{
	if (b == nullptr) return;
	unsigned long long h[2] = {0, 0};
	if (cudaMemcpy(h, b, sizeof(h), cudaMemcpyDeviceToHost) == cudaSuccess)
	{
		totals().mism += h[0];
		totals().cmp += h[1];
	}
}

// MAP 0: cuda_kernel_backproject3D_bp8 (y > img_y/2 -> y - img_y).
// MAP 1: cuda_kernel_wavg_tiled with projector (imgX, imgY, maxR).
template <int MAP>
__global__ void cuda_kernel_i86_shift_table(
		const XFLOAT * __restrict__ g_img_real,
		const XFLOAT * __restrict__ g_img_imag,
		const XFLOAT * __restrict__ g_trans_x,
		const XFLOAT * __restrict__ g_trans_y,
		float2 * __restrict__ g_tab,
		unsigned image_size,
		unsigned img_x,
		unsigned img_y,
		int maxR)
{
	const unsigned pixel = blockIdx.x * blockDim.x + threadIdx.x;
	const unsigned itrans = blockIdx.y;
	if (pixel >= image_size)
		return;
	int x, y;
	if (MAP == 0)
	{
		x = pixel % img_x;
		y = pixel / img_x;
		if (y > (int)(img_y / 2))
			y = y - img_y;
	}
	else
	{
		const int imgX = (int)img_x, imgY = (int)img_y;
		x = pixel % imgX;
		y = pixel / imgX;
		if (y > maxR)
		{
			if (y >= imgY - maxR)
				y = y - imgY;
			else
				x = maxR;
		}
	}
	XFLOAT img_real = g_img_real[pixel], img_imag = g_img_imag[pixel];
	XFLOAT tr, ti;
	translatePixel(x, y, g_trans_x[itrans], g_trans_y[itrans], img_real, img_imag, tr, ti);
	g_tab[(size_t)itrans * image_size + pixel] = make_float2((float)tr, (float)ti);
}

} // namespace i86tab

#endif /* I86_SHIFT_TABLE_CUH_ */
