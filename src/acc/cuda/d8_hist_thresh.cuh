// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from ideas in moritztng/tt-cryo (Moritz Thüning & contributors, GPL-2.0/MIT)
// Implemented and modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef D8_HIST_THRESH_CUH_
#define D8_HIST_THRESH_CUH_

/*
 * Wave 14C (D8): Single-pass GPU IEEE-754 top-bit histogram thresholding + fused ArgMax.
 * Concept adapted from moritztng/tt-cryo (relion5-fine-sort-fast.patch, relion5-cand-sig-fast.patch, GPL-2.0)
 * and engineered for NVIDIA CUDA (sm_75..sm_120) to replace:
 *   SelectIf + CUB::DeviceRadixSort + CUB::DeviceScan::InclusiveSum + extractThresholdAndSumOnDevice + getArgMaxOnDevice
 * with zero filtered/sorted/cumulative_sum allocations and exact FP64 cumulative sums.
 *
 * Runtime controls:
 *   RELION_D8_HIST_THRESH = 1 (default): enable GPU histogram thresholding (FP32 ACC)
 *                         = 0          : disable (use stock CUB sort + scan)
 *                         = 2          : enable + self-check against CUB sort + scan
 */

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <limits>
#include <string>
#include <vector>
#include "src/neon_env.h"
#include "src/acc/acc_ptr.h"
#include "src/acc/cuda/cuda_settings.h"

namespace d8hist {

inline int mode()
{
	return neon_env::mode("RELION_D8_HIST_THRESH", 1, 2);
}

// SPA-2 runtime toggle for device-chained single-particle d10/d8:
//   RELION_D10_CHAIN = 0 : fall back to stock CUB sort + scan (forced under RELION_STOCK_PARITY=1)
//                    = 1 : device-chained 2-sync d10 / 1-sync d8 with maxb-tie fast-exit (default)
//                    = 2 : chained path + live verification against exact FP64 host reference
inline int chainMode()
{
	return neon_env::mode("RELION_D10_CHAIN", 1, 2);
}

constexpr int kBins1 = 2048;
constexpr int kBinsSub = 1024;
constexpr int kMaxBlocks = 128;
constexpr int kThreads = 256;

struct D8Pass1Global
{
	uint32_t cnt[kBins1];
	double   sum[kBins1];
	uint32_t minb[kBins1];
	uint32_t zcnt;
	uint32_t nonfinite;
	uint32_t nblocks;
	uint32_t pad;
	float    blk_maxv[kMaxBlocks];
	uint64_t blk_maxi[kMaxBlocks];
};

struct D8SubGlobal
{
	uint32_t cnt[kBinsSub];
	double   sum[kBinsSub];
	uint32_t minb[kBinsSub];
};

struct D8Pass1ChainedGlobal
{
	uint32_t cnt[kBins1];
	double   sum[kBins1];
	uint32_t minb[kBins1];
	uint32_t maxb[kBins1];
	uint32_t zcnt;
	uint32_t nonfinite;
	uint32_t nblocks;
	uint32_t pad;
	float    blk_maxv[kMaxBlocks];
	uint64_t blk_maxi[kMaxBlocks];
};

struct D8SubChainedGlobal
{
	uint32_t cnt[kBinsSub];
	double   sum[kBinsSub];
	uint32_t minb[kBinsSub];
	uint32_t maxb[kBinsSub];
};

struct D8DeviceState
{
	uint32_t ok;
	uint32_t done;
	uint32_t need_sub;
	uint32_t rank_mode;
	uint32_t filter_gt_zero;
	uint32_t prefix_mask;
	uint32_t prefix_val;
	uint32_t final_bits;
	uint32_t zcnt;
	uint32_t pad;
	uint64_t n;
	uint64_t filtered_size;
	uint64_t cum_cnt;
	uint64_t min_idx_cap;
	uint64_t threshold_idx;
	uint64_t nr_significant;
	uint64_t max_idx;
	double   sum_weight;
	double   cum_sum;
	double   target;
	float    significant_weight;
	float    max_val;
};

struct D8Result
{
	bool   ok;
	size_t filtered_size;
	size_t zero_count;
	size_t threshold_idx;
	size_t nr_significant;
	double sum_weight;
	float  significant_weight;
	float  max_val;
	size_t max_idx;
};

struct D8ThreadScratch
{
	D8DeviceState *h_state = nullptr;
	int dev = -1;

	void ensure(int cur_dev)
	{
		if (h_state != nullptr && dev == cur_dev)
			return;
		release();
		dev = cur_dev;
		if (cudaHostAlloc((void **)&h_state, sizeof(D8DeviceState), cudaHostAllocDefault) != cudaSuccess)
		{
			cudaGetLastError();
			h_state = nullptr;
			dev = -1;
		}
	}

	void release()
	{
		if (h_state)
		{
			int prev_dev = -1;
			cudaError_t derr = cudaGetDevice(&prev_dev);
			if (derr != cudaErrorCudartUnloading)
			{
				if (dev >= 0 && dev != prev_dev) cudaSetDevice(dev);
				cudaFreeHost(h_state);
				if (dev >= 0 && prev_dev >= 0 && dev != prev_dev) cudaSetDevice(prev_dev);
			}
			h_state = nullptr;
		}
		dev = -1;
	}

	~D8ThreadScratch() { release(); }
};

inline D8ThreadScratch &tlsScratch()
{
	static thread_local D8ThreadScratch s;
	return s;
}

inline float uintBitsToFloat(uint32_t u)
{
	float f;
	std::memcpy(&f, &u, sizeof(float));
	return f;
}

// ---------------------------------------------------------------------------
// SPA-2 Device-Chained D8 Kernels (zero intermediate host syncs + maxb-tie fast-exit)
// ---------------------------------------------------------------------------

static __global__ void d8_init_pass1_chained_kernel(
	D8Pass1ChainedGlobal * __restrict__ g,
	D8DeviceState * __restrict__ st,
	uint32_t nblocks)
{
	const int tid = threadIdx.x;
	for (int b = tid; b < kBins1; b += blockDim.x)
	{
		g->cnt[b]  = 0u;
		g->sum[b]  = 0.0;
		g->minb[b] = 0xFFFFFFFFu;
		g->maxb[b] = 0u;
	}
	if (tid == 0)
	{
		g->zcnt      = 0u;
		g->nonfinite = 0u;
		g->nblocks   = nblocks;
		g->pad       = 0u;
		if (st != nullptr)
		{
			st->ok                 = 0u;
			st->done               = 1u;
			st->need_sub           = 0u;
			st->rank_mode          = 0u;
			st->filter_gt_zero     = 0u;
			st->prefix_mask        = 0u;
			st->prefix_val         = 0u;
			st->final_bits         = 0u;
			st->zcnt               = 0u;
			st->pad                = 0u;
			st->n                  = 0ULL;
			st->filtered_size      = 0ULL;
			st->cum_cnt            = 0ULL;
			st->min_idx_cap        = 0ULL;
			st->threshold_idx      = 0ULL;
			st->nr_significant     = 0ULL;
			st->max_idx            = 0ULL;
			st->sum_weight         = 0.0;
			st->cum_sum            = 0.0;
			st->target             = 0.0;
			st->significant_weight = 0.0f;
			st->max_val            = 0.0f;
		}
	}
	if (tid < kMaxBlocks)
	{
		g->blk_maxv[tid] = -INFINITY;
		g->blk_maxi[tid] = 0ULL;
	}
}

static __global__ void __launch_bounds__(kThreads)
d8_pass1_chained_kernel(
	const float * __restrict__ weights,
	const uint32_t * __restrict__ d_n_ptr,
	uint32_t n_cap,
	size_t n_const,
	D8Pass1ChainedGlobal * __restrict__ g)
{
	size_t n = n_const;
	if (d_n_ptr != nullptr)
	{
		const uint32_t cnt = *d_n_ptr;
		if (cnt == 0u || (n_cap > 0u && cnt > n_cap))
			return;
		n = (size_t)cnt;
	}
	if (n == 0 || (size_t)blockIdx.x * (size_t)kThreads >= n)
		return;

	__shared__ uint32_t s_cnt[kBins1];
	__shared__ double   s_sum[kBins1];
	__shared__ uint32_t s_minb[kBins1];
	__shared__ uint32_t s_maxb[kBins1];
	__shared__ uint32_t s_zcnt;
	__shared__ uint32_t s_nonfinite;
	__shared__ float    s_wmaxv[kThreads / 32];
	__shared__ uint64_t s_wmaxi[kThreads / 32];

	const int tid = threadIdx.x;
	for (int b = tid; b < kBins1; b += kThreads)
	{
		s_cnt[b]  = 0u;
		s_sum[b]  = 0.0;
		s_minb[b] = 0xFFFFFFFFu;
		s_maxb[b] = 0u;
	}
	if (tid == 0)
	{
		s_zcnt = 0u;
		s_nonfinite = 0u;
	}
	__syncthreads();

	float best_v = -INFINITY;
	uint64_t best_i = 0ULL;
	uint32_t local_z = 0u;
	uint32_t local_nf = 0u;

	uint32_t prev_bin = 0xFFFFFFFFu;
	uint32_t run_c = 0u;
	double   run_s = 0.0;
	uint32_t run_minb = 0xFFFFFFFFu;
	uint32_t run_maxb = 0u;

	const size_t stride = (size_t)gridDim.x * (size_t)kThreads;
	for (size_t i = (size_t)blockIdx.x * (size_t)kThreads + (size_t)tid; i < n; i += stride)
	{
		const float w = weights[i];
		if (!isfinite(w) || w < 0.0f)
		{
			local_nf = 1u;
			continue;
		}
		if (w > best_v || (w == best_v && (uint64_t)i < best_i))
		{
			best_v = w;
			best_i = (uint64_t)i;
		}
		if (w > 0.0f)
		{
			const uint32_t bits = __float_as_uint(w);
			const uint32_t bin = bits >> 20;
			if (bin == prev_bin)
			{
				run_c++;
				run_s += (double)w;
				if (bits < run_minb) run_minb = bits;
				if (bits > run_maxb) run_maxb = bits;
			}
			else
			{
				if (run_c > 0u)
				{
					atomicAdd(&s_cnt[prev_bin], run_c);
					atomicAdd(&s_sum[prev_bin], run_s);
					atomicMin(&s_minb[prev_bin], run_minb);
					atomicMax(&s_maxb[prev_bin], run_maxb);
				}
				prev_bin = bin;
				run_c = 1u;
				run_s = (double)w;
				run_minb = bits;
				run_maxb = bits;
			}
		}
		else
		{
			local_z++;
		}
	}
	if (run_c > 0u)
	{
		atomicAdd(&s_cnt[prev_bin], run_c);
		atomicAdd(&s_sum[prev_bin], run_s);
		atomicMin(&s_minb[prev_bin], run_minb);
		atomicMax(&s_maxb[prev_bin], run_maxb);
	}
	if (local_z > 0u) atomicAdd(&s_zcnt, local_z);
	if (local_nf > 0u) atomicOr(&s_nonfinite, 1u);

	__syncthreads();
	const int lane = tid & 31;
	const int warp = tid >> 5;
	for (int off = 16; off > 0; off >>= 1)
	{
		const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
		const uint64_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
		if (ov > best_v || (ov == best_v && oi < best_i))
		{
			best_v = ov;
			best_i = oi;
		}
	}
	if (lane == 0)
	{
		s_wmaxv[warp] = best_v;
		s_wmaxi[warp] = best_i;
	}
	__syncthreads();

	if (tid == 0)
	{
		float bv = s_wmaxv[0];
		uint64_t bi = s_wmaxi[0];
		for (int w = 1; w < kThreads / 32; w++)
		{
			if (s_wmaxv[w] > bv || (s_wmaxv[w] == bv && s_wmaxi[w] < bi))
			{
				bv = s_wmaxv[w];
				bi = s_wmaxi[w];
			}
		}
		g->blk_maxv[blockIdx.x] = bv;
		g->blk_maxi[blockIdx.x] = bi;
		if (s_zcnt > 0u) atomicAdd(&g->zcnt, s_zcnt);
		if (s_nonfinite > 0u) atomicOr(&g->nonfinite, 1u);
	}

	for (int b = tid; b < kBins1; b += kThreads)
	{
		const uint32_t c = s_cnt[b];
		if (c > 0u)
		{
			atomicAdd(&g->cnt[b], c);
			atomicAdd(&g->sum[b], s_sum[b]);
			atomicMin(&g->minb[b], s_minb[b]);
			atomicMax(&g->maxb[b], s_maxb[b]);
		}
	}
}

static __global__ void d8_resolve_pass1_kernel(
	const D8Pass1ChainedGlobal * __restrict__ g,
	const uint32_t * __restrict__ d_n_ptr,
	uint32_t n_cap,
	size_t n_const,
	int filter_gt_zero,
	double adaptive_fraction,
	long int maximum_significants,
	D8DeviceState * __restrict__ st)
{
	if (blockIdx.x != 0 || threadIdx.x != 0)
		return;

	st->ok                 = 0u;
	st->done               = 1u;
	st->need_sub           = 0u;
	st->rank_mode          = 0u;
	st->filter_gt_zero     = filter_gt_zero ? 1u : 0u;
	st->prefix_mask        = 0u;
	st->prefix_val         = 0u;
	st->final_bits         = 0u;
	st->zcnt               = 0u;
	st->n                  = 0ULL;
	st->filtered_size      = 0ULL;
	st->cum_cnt            = 0ULL;
	st->min_idx_cap        = 0ULL;
	st->threshold_idx      = 0ULL;
	st->nr_significant     = 0ULL;
	st->max_idx            = 0ULL;
	st->sum_weight         = 0.0;
	st->cum_sum            = 0.0;
	st->target             = 0.0;
	st->significant_weight = 0.0f;
	st->max_val            = 0.0f;

	uint64_t n = (uint64_t)n_const;
	if (d_n_ptr != nullptr)
	{
		const uint32_t cnt = *d_n_ptr;
		if (cnt == 0u || (n_cap > 0u && cnt > n_cap))
			return;
		n = (uint64_t)cnt;
	}
	if (n == 0ULL || g->nonfinite != 0u)
		return;
	st->n = n;

	const uint32_t nblocks = (g->nblocks < (uint32_t)kMaxBlocks) ? g->nblocks : (uint32_t)kMaxBlocks;
	if (nblocks == 0u)
		return;

	float best_v = g->blk_maxv[0];
	uint64_t best_i = g->blk_maxi[0];
	for (uint32_t b = 1u; b < nblocks; b++)
	{
		const float bv = g->blk_maxv[b];
		const uint64_t bi = g->blk_maxi[b];
		if (bv > best_v || (bv == best_v && bi < best_i))
		{
			best_v = bv;
			best_i = bi;
		}
	}
	st->max_val = best_v;
	st->max_idx = best_i;
	st->zcnt = g->zcnt;

	uint64_t pos_count = 0ULL;
	double total_sum = 0.0;
	int first_pos_bin = -1;
	for (int b = 0; b < kBins1; b++)
	{
		const uint32_t c = g->cnt[b];
		if (c > 0u)
		{
			if (first_pos_bin < 0) first_pos_bin = b;
			pos_count += (uint64_t)c;
			total_sum += g->sum[b];
		}
	}

	const uint64_t filtered_size = filter_gt_zero ? pos_count : n;
	st->filtered_size = filtered_size;
	st->sum_weight = total_sum;

	if ((filter_gt_zero && pos_count == 0ULL) || (!filter_gt_zero && total_sum == 0.0))
	{
		st->ok = 1u;
		return;
	}

	const double target = (1.0 - adaptive_fraction) * total_sum;
	const uint64_t min_idx_cap = (maximum_significants > 0 && filtered_size > (uint64_t)maximum_significants)
		? (filtered_size - (uint64_t)maximum_significants)
		: 0ULL;
	st->target = target;
	st->min_idx_cap = min_idx_cap;

	bool rank_mode = false;
	const uint64_t target_rank = min_idx_cap;
	if (target >= total_sum)
	{
		if (min_idx_cap == 0ULL)
		{
			st->threshold_idx = 0ULL;
			st->nr_significant = filtered_size;
			st->significant_weight = (!filter_gt_zero && g->zcnt > 0u)
				? 0.0f
				: __uint_as_float(g->minb[first_pos_bin]);
			st->ok = 1u;
			return;
		}
		rank_mode = true;
	}

	if (rank_mode && !filter_gt_zero && min_idx_cap < (uint64_t)g->zcnt)
	{
		st->threshold_idx = min_idx_cap;
		st->nr_significant = filtered_size - min_idx_cap;
		st->significant_weight = 0.0f;
		st->ok = 1u;
		return;
	}

	uint64_t cum_cnt = filter_gt_zero ? 0ULL : (uint64_t)g->zcnt;
	double cum_sum = 0.0;
	int b_star = -1;
	for (int b = 0; b < kBins1; b++)
	{
		const uint32_t c = g->cnt[b];
		if (c == 0u) continue;
		const uint64_t next_cnt = cum_cnt + (uint64_t)c;
		const double next_sum = cum_sum + g->sum[b];
		if (!rank_mode && next_sum > target)
		{
			b_star = b;
			break;
		}
		if (rank_mode && next_cnt > target_rank)
		{
			b_star = b;
			break;
		}
		cum_cnt = next_cnt;
		cum_sum = next_sum;
	}

	if (!rank_mode && b_star >= 0)
	{
		const uint64_t b_end = cum_cnt + (uint64_t)g->cnt[b_star];
		if (min_idx_cap >= b_end)
		{
			rank_mode = true;
			b_star = -1;
			cum_cnt = filter_gt_zero ? 0ULL : (uint64_t)g->zcnt;
			cum_sum = 0.0;
			for (int b = 0; b < kBins1; b++)
			{
				const uint32_t c = g->cnt[b];
				if (c == 0u) continue;
				if (cum_cnt + (uint64_t)c > min_idx_cap)
				{
					b_star = b;
					break;
				}
				cum_cnt += (uint64_t)c;
				cum_sum += g->sum[b];
			}
		}
	}

	if (b_star < 0)
		return;

	const uint32_t c_star = g->cnt[b_star];
	const uint32_t minb_star = g->minb[b_star];
	const uint32_t maxb_star = g->maxb[b_star];

	if (c_star == 1u ||
	    (rank_mode && cum_cnt == min_idx_cap) ||
	    (!rank_mode && target <= cum_sum && min_idx_cap <= cum_cnt))
	{
		st->threshold_idx = cum_cnt;
		st->nr_significant = filtered_size - cum_cnt;
		st->significant_weight = __uint_as_float(minb_star);
		st->ok = 1u;
		return;
	}

	// Fast-exit when every element in straddling bin has identical float32 bit pattern (minb == maxb)
	if (minb_star == maxb_star)
	{
		uint64_t idx_in_bin = 0ULL;
		if (rank_mode)
		{
			idx_in_bin = (min_idx_cap > cum_cnt) ? (min_idx_cap - cum_cnt) : 0ULL;
		}
		else
		{
			const double val = (double)__uint_as_float(minb_star);
			if (val > 0.0 && target > cum_sum)
			{
				const uint64_t skip = (uint64_t)floor((target - cum_sum) / val);
				idx_in_bin = (skip < (uint64_t)c_star - 1ULL) ? skip : ((uint64_t)c_star - 1ULL);
				while (idx_in_bin > 0ULL && cum_sum + (double)idx_in_bin * val > target)
					idx_in_bin--;
				while (idx_in_bin + 1ULL < (uint64_t)c_star &&
				       cum_sum + (double)(idx_in_bin + 1ULL) * val <= target)
					idx_in_bin++;
			}
			if (min_idx_cap > cum_cnt + idx_in_bin)
			{
				const uint64_t cap_off = min_idx_cap - cum_cnt;
				idx_in_bin = (cap_off < (uint64_t)c_star - 1ULL) ? cap_off : ((uint64_t)c_star - 1ULL);
			}
		}
		st->threshold_idx = cum_cnt + idx_in_bin;
		st->nr_significant = filtered_size - st->threshold_idx;
		st->significant_weight = __uint_as_float(minb_star);
		st->ok = 1u;
		return;
	}

	st->done = 0u;
	st->need_sub = 1u;
	st->rank_mode = rank_mode ? 1u : 0u;
	st->cum_cnt = cum_cnt;
	st->cum_sum = cum_sum;
	st->prefix_mask = 0xFFF00000u;
	st->prefix_val = ((uint32_t)b_star) << 20;
	st->final_bits = minb_star;
}

static __global__ void d8_init_sub_chained_kernel(
	const D8DeviceState * __restrict__ st,
	D8SubChainedGlobal * __restrict__ g)
{
	if (!st->need_sub)
		return;
	for (int b = threadIdx.x; b < kBinsSub; b += blockDim.x)
	{
		g->cnt[b]  = 0u;
		g->sum[b]  = 0.0;
		g->minb[b] = 0xFFFFFFFFu;
		g->maxb[b] = 0u;
	}
}

static __global__ void __launch_bounds__(kThreads)
d8_subhist_chained_kernel(
	const float * __restrict__ weights,
	const D8DeviceState * __restrict__ st,
	int shift,
	D8SubChainedGlobal * __restrict__ g)
{
	if (!st->need_sub)
		return;
	const size_t n = (size_t)st->n;
	if (n == 0 || (size_t)blockIdx.x * (size_t)kThreads >= n)
		return;

	__shared__ uint32_t s_cnt[kBinsSub];
	__shared__ double   s_sum[kBinsSub];
	__shared__ uint32_t s_minb[kBinsSub];
	__shared__ uint32_t s_maxb[kBinsSub];

	const int tid = threadIdx.x;
	for (int b = tid; b < kBinsSub; b += kThreads)
	{
		s_cnt[b]  = 0u;
		s_sum[b]  = 0.0;
		s_minb[b] = 0xFFFFFFFFu;
		s_maxb[b] = 0u;
	}
	__syncthreads();

	const uint32_t prefix_mask = st->prefix_mask;
	const uint32_t prefix_val  = st->prefix_val;

	uint32_t prev_bin = 0xFFFFFFFFu;
	uint32_t run_c = 0u;
	double   run_s = 0.0;
	uint32_t run_minb = 0xFFFFFFFFu;
	uint32_t run_maxb = 0u;

	const size_t stride = (size_t)gridDim.x * (size_t)kThreads;
	for (size_t i = (size_t)blockIdx.x * (size_t)kThreads + (size_t)tid; i < n; i += stride)
	{
		const float w = weights[i];
		if (w > 0.0f)
		{
			const uint32_t bits = __float_as_uint(w);
			if ((bits & prefix_mask) == prefix_val)
			{
				const uint32_t bin = (bits >> shift) & 1023u;
				if (bin == prev_bin)
				{
					run_c++;
					run_s += (double)w;
					if (bits < run_minb) run_minb = bits;
					if (bits > run_maxb) run_maxb = bits;
				}
				else
				{
					if (run_c > 0u)
					{
						atomicAdd(&s_cnt[prev_bin], run_c);
						atomicAdd(&s_sum[prev_bin], run_s);
						atomicMin(&s_minb[prev_bin], run_minb);
						atomicMax(&s_maxb[prev_bin], run_maxb);
					}
					prev_bin = bin;
					run_c = 1u;
					run_s = (double)w;
					run_minb = bits;
					run_maxb = bits;
				}
			}
		}
	}
	if (run_c > 0u)
	{
		atomicAdd(&s_cnt[prev_bin], run_c);
		atomicAdd(&s_sum[prev_bin], run_s);
		atomicMin(&s_minb[prev_bin], run_minb);
		atomicMax(&s_maxb[prev_bin], run_maxb);
	}
	__syncthreads();

	for (int b = tid; b < kBinsSub; b += kThreads)
	{
		const uint32_t c = s_cnt[b];
		if (c > 0u)
		{
			atomicAdd(&g->cnt[b], c);
			atomicAdd(&g->sum[b], s_sum[b]);
			atomicMin(&g->minb[b], s_minb[b]);
			atomicMax(&g->maxb[b], s_maxb[b]);
		}
	}
}

static __global__ void d8_resolve_sub_kernel(
	const D8SubChainedGlobal * __restrict__ sub,
	int stage,
	int shift,
	uint32_t next_mask,
	D8DeviceState * __restrict__ st)
{
	if (blockIdx.x != 0 || threadIdx.x != 0 || !st->need_sub)
		return;

	bool rank_mode = (st->rank_mode != 0u);
	uint64_t cum_cnt = st->cum_cnt;
	double cum_sum = st->cum_sum;
	const double target = st->target;
	const uint64_t min_idx_cap = st->min_idx_cap;

	int sb_star = -1;
	for (int sb = 0; sb < kBinsSub; sb++)
	{
		const uint32_t c = sub->cnt[sb];
		if (c == 0u) continue;
		const uint64_t next_cnt = cum_cnt + (uint64_t)c;
		const double next_sum = cum_sum + sub->sum[sb];
		if (!rank_mode && next_sum > target)
		{
			sb_star = sb;
			break;
		}
		if (rank_mode && next_cnt > min_idx_cap)
		{
			sb_star = sb;
			break;
		}
		cum_cnt = next_cnt;
		cum_sum = next_sum;
	}
	if (sb_star < 0)
	{
		st->ok = 0u;
		st->done = 1u;
		st->need_sub = 0u;
		return;
	}

	if (!rank_mode && min_idx_cap >= cum_cnt + (uint64_t)sub->cnt[sb_star])
	{
		rank_mode = true;
		cum_cnt += (uint64_t)sub->cnt[sb_star];
		cum_sum += sub->sum[sb_star];
		int next_sb = -1;
		for (int sb = sb_star + 1; sb < kBinsSub; sb++)
		{
			const uint32_t c = sub->cnt[sb];
			if (c == 0u) continue;
			if (cum_cnt + (uint64_t)c > min_idx_cap)
			{
				next_sb = sb;
				break;
			}
			cum_cnt += (uint64_t)c;
			cum_sum += sub->sum[sb];
		}
		if (next_sb < 0)
		{
			st->ok = 0u;
			st->done = 1u;
			st->need_sub = 0u;
			return;
		}
		sb_star = next_sb;
	}

	const uint32_t c_star = sub->cnt[sb_star];
	const uint32_t minb_star = sub->minb[sb_star];
	const uint32_t maxb_star = sub->maxb[sb_star];
	st->final_bits = minb_star;

	if (c_star == 1u || stage == 1 || minb_star == maxb_star)
	{
		uint64_t idx_in_bin = 0ULL;
		if (rank_mode)
		{
			idx_in_bin = (min_idx_cap > cum_cnt) ? (min_idx_cap - cum_cnt) : 0ULL;
		}
		else if (c_star > 1u && (stage == 1 || minb_star == maxb_star))
		{
			const double val = (double)__uint_as_float(minb_star);
			if (val > 0.0 && target > cum_sum)
			{
				const uint64_t skip = (uint64_t)floor((target - cum_sum) / val);
				idx_in_bin = (skip < (uint64_t)c_star - 1ULL) ? skip : ((uint64_t)c_star - 1ULL);
				while (idx_in_bin > 0ULL && cum_sum + (double)idx_in_bin * val > target)
					idx_in_bin--;
				while (idx_in_bin + 1ULL < (uint64_t)c_star &&
				       cum_sum + (double)(idx_in_bin + 1ULL) * val <= target)
					idx_in_bin++;
			}
			if (min_idx_cap > cum_cnt + idx_in_bin)
			{
				const uint64_t cap_off = min_idx_cap - cum_cnt;
				idx_in_bin = (cap_off < (uint64_t)c_star - 1ULL) ? cap_off : ((uint64_t)c_star - 1ULL);
			}
		}
		st->threshold_idx = cum_cnt + idx_in_bin;
		st->nr_significant = st->filtered_size - st->threshold_idx;
		st->significant_weight = __uint_as_float(minb_star);
		st->ok = 1u;
		st->done = 1u;
		st->need_sub = 0u;
		return;
	}

	st->rank_mode = rank_mode ? 1u : 0u;
	st->cum_cnt = cum_cnt;
	st->cum_sum = cum_sum;
	st->prefix_mask = next_mask;
	st->prefix_val |= ((uint32_t)sb_star) << shift;
	st->need_sub = 1u;
}

inline D8Result computeThresholdAndArgMaxChained(
	AccPtr<float> &weights,
	bool filter_gt_zero,
	double adaptive_fraction,
	long int maximum_significants)
{
	D8Result res;
	res.ok = false;
	res.filtered_size = 0;
	res.zero_count = 0;
	res.threshold_idx = 0;
	res.nr_significant = 0;
	res.sum_weight = 0.0;
	res.significant_weight = 0.0f;
	res.max_val = 0.0f;
	res.max_idx = 0;

	const size_t n = weights.getSize();
	if (n == 0)
		return res;

	cudaStream_t stream = weights.getStream();
	int cur_dev = 0;
	cudaGetDevice(&cur_dev);
	D8ThreadScratch &sc = tlsScratch();
	sc.ensure(cur_dev);
	if (!sc.h_state)
		return res;

	const uint32_t grid = (uint32_t)std::min<size_t>((size_t)kMaxBlocks, (n + kThreads - 1) / kThreads);
	const size_t off_p1    = 0;
	const size_t off_sub   = (off_p1  + sizeof(D8Pass1ChainedGlobal) + 15ul) & ~size_t(15);
	const size_t off_state = (off_sub + sizeof(D8SubChainedGlobal)   + 15ul) & ~size_t(15);
	const size_t dev_bytes = off_state + sizeof(D8DeviceState);

	CudaCustomAllocator::Alloc *alloc = weights.getAllocator()->allocScratch(dev_bytes, stream);
	char *base = reinterpret_cast<char *>(alloc->getPtr());
	D8Pass1ChainedGlobal *d_p1    = reinterpret_cast<D8Pass1ChainedGlobal *>(base + off_p1);
	D8SubChainedGlobal   *d_sub   = reinterpret_cast<D8SubChainedGlobal *>(base + off_sub);
	D8DeviceState        *d_state = reinterpret_cast<D8DeviceState *>(base + off_state);

	d8_init_pass1_chained_kernel<<<1, 256, 0, stream>>>(d_p1, d_state, grid);
	d8_pass1_chained_kernel<<<grid, kThreads, 0, stream>>>(~weights, nullptr, 0u, n, d_p1);
	d8_resolve_pass1_kernel<<<1, 1, 0, stream>>>(
		d_p1, nullptr, 0u, n, filter_gt_zero ? 1 : 0, adaptive_fraction, maximum_significants, d_state);
	d8_init_sub_chained_kernel<<<1, 256, 0, stream>>>(d_state, d_sub);
	d8_subhist_chained_kernel<<<grid, kThreads, 0, stream>>>(~weights, d_state, 10, d_sub);
	d8_resolve_sub_kernel<<<1, 1, 0, stream>>>(d_sub, 0, 10, 0xFFFFFC00u, d_state);
	d8_init_sub_chained_kernel<<<1, 256, 0, stream>>>(d_state, d_sub);
	d8_subhist_chained_kernel<<<grid, kThreads, 0, stream>>>(~weights, d_state, 0, d_sub);
	d8_resolve_sub_kernel<<<1, 1, 0, stream>>>(d_sub, 1, 0, 0xFFFFFFFFu, d_state);

	cudaError_t ce = cudaGetLastError();
	if (ce == cudaSuccess)
		ce = cudaMemcpyAsync(sc.h_state, d_state, sizeof(D8DeviceState), cudaMemcpyDeviceToHost, stream);
	if (ce == cudaSuccess)
		ce = cudaStreamSynchronize(stream);
	if (ce != cudaSuccess)
	{
		cudaStreamSynchronize(stream);
		cudaGetLastError();
		weights.getAllocator()->freeScratch(alloc, stream, false);
		return res;
	}
	weights.getAllocator()->freeScratch(alloc, stream, true);

	const D8DeviceState &st = *sc.h_state;
	res.ok                 = (st.ok != 0u);
	res.filtered_size      = (size_t)st.filtered_size;
	res.zero_count         = (size_t)st.zcnt;
	res.threshold_idx      = (size_t)st.threshold_idx;
	res.nr_significant     = (size_t)st.nr_significant;
	res.sum_weight         = st.sum_weight;
	res.significant_weight = st.significant_weight;
	res.max_val            = st.max_val;
	res.max_idx            = (size_t)st.max_idx;
	return res;
}

// Exact FP64 sorted host reference used exclusively for RELION_D10_CHAIN=2 self-check.
inline D8Result computeThresholdAndArgMaxHostRef(
	AccPtr<float> &weights,
	bool filter_gt_zero,
	double adaptive_fraction,
	long int maximum_significants)
{
	D8Result res{false, 0, 0, 0, 0, 0.0, 0.0f, 0.0f, 0};
	const size_t n = weights.getSize();
	if (n == 0)
		return res;

	cudaStream_t stream = weights.getStream();
	std::vector<float> h_w(n);
	if (cudaMemcpyAsync(h_w.data(), ~weights, n * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
	    cudaStreamSynchronize(stream) != cudaSuccess)
	{
		cudaGetLastError();
		return res;
	}

	float best_v = -std::numeric_limits<float>::infinity();
	size_t best_i = 0;
	size_t zcnt = 0;
	std::vector<float> vals;
	vals.reserve(n);
	for (size_t i = 0; i < n; i++)
	{
		const float w = h_w[i];
		if (!std::isfinite(w) || w < 0.0f)
			return res;
		if (w > best_v || (w == best_v && i < best_i))
		{
			best_v = w;
			best_i = i;
		}
		if (w > 0.0f)
		{
			vals.push_back(w);
		}
		else
		{
			zcnt++;
			if (!filter_gt_zero)
				vals.push_back(0.0f);
		}
	}

	res.max_val = best_v;
	res.max_idx = best_i;
	res.zero_count = zcnt;
	res.filtered_size = vals.size();

	std::sort(vals.begin(), vals.end());
	double total_sum = 0.0;
	for (float w : vals)
		total_sum += (double)w;
	res.sum_weight = total_sum;

	if ((filter_gt_zero && vals.empty()) || (!filter_gt_zero && total_sum == 0.0))
	{
		res.ok = true;
		return res;
	}

	const double target = (1.0 - adaptive_fraction) * total_sum;
	const size_t min_idx_cap = (maximum_significants > 0 && vals.size() > (size_t)maximum_significants)
		? (vals.size() - (size_t)maximum_significants)
		: 0;

	size_t thresh_idx = 0;
	if (target >= total_sum)
	{
		thresh_idx = min_idx_cap;
	}
	else
	{
		double cum = 0.0;
		thresh_idx = vals.size() - 1;
		for (size_t i = 0; i < vals.size(); i++)
		{
			cum += (double)vals[i];
			if (cum > target)
			{
				thresh_idx = i;
				break;
			}
		}
		if (thresh_idx < min_idx_cap)
			thresh_idx = min_idx_cap;
	}

	res.threshold_idx = thresh_idx;
	res.nr_significant = vals.size() - thresh_idx;
	res.significant_weight = vals[thresh_idx];
	res.ok = true;
	return res;
}

inline D8Result computeThresholdAndArgMax(
	AccPtr<float> &weights,
	bool filter_gt_zero,
	double adaptive_fraction,
	long int maximum_significants)
{
	const int cm = chainMode();
	if (cm == 0)
		return D8Result{false, 0, 0, 0, 0, 0.0, 0.0f, 0.0f, 0};

	D8Result res = computeThresholdAndArgMaxChained(weights, filter_gt_zero, adaptive_fraction, maximum_significants);
	if (cm == 2)
	{
		D8Result ref = computeThresholdAndArgMaxHostRef(weights, filter_gt_zero, adaptive_fraction, maximum_significants);
		if (res.ok != ref.ok)
			REPORT_ERROR("RELION_D10_CHAIN=2 D8 self-check FAILED: ok mismatch (chained=" +
			             std::to_string(res.ok ? 1 : 0) + " vs ref=" + std::to_string(ref.ok ? 1 : 0) + ")");
		if (res.ok)
		{
			const double d_thresh = std::fabs((double)res.significant_weight - (double)ref.significant_weight);
			const double d_max    = std::fabs((double)res.max_val - (double)ref.max_val);
			const double d_sum    = std::fabs(res.sum_weight - ref.sum_weight);
			const double sum_tol  = 1e-11 * std::max(1.0, std::fabs(ref.sum_weight));
			const size_t idx_diff = (res.threshold_idx >= ref.threshold_idx)
				? (res.threshold_idx - ref.threshold_idx)
				: (ref.threshold_idx - res.threshold_idx);
			const bool idx_ok = (idx_diff == 0) || (idx_diff == 1 && d_thresh == 0.0);
			if (res.filtered_size != ref.filtered_size ||
			    res.zero_count != ref.zero_count ||
			    !idx_ok ||
			    res.max_idx != ref.max_idx ||
			    !std::isfinite(d_thresh) || d_thresh > 1e-6 * std::max(1.0, std::fabs((double)ref.significant_weight)) ||
			    !std::isfinite(d_max) || d_max > 1e-6 * std::max(1.0, std::fabs((double)ref.max_val)) ||
			    !std::isfinite(d_sum) || d_sum > sum_tol)
			{
				REPORT_ERROR("RELION_D10_CHAIN=2 D8 self-check FAILED: thresh_diff=" + std::to_string(d_thresh) +
				             " max_diff=" + std::to_string(d_max) +
				             " sum_diff=" + std::to_string(d_sum) +
				             " nr_sig=" + std::to_string(res.nr_significant) + "/" + std::to_string(ref.nr_significant) +
				             " max_idx=" + std::to_string(res.max_idx) + "/" + std::to_string(ref.max_idx));
			}
		}
	}
	return res;
}

} // namespace d8hist

#endif // D8_HIST_THRESH_CUH_
