// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef I93_ACT_CUH_
#define I93_ACT_CUH_
/*
 * I93-P1: active-pixel lists. (1) Coarse: active-pixel list for the register-tiled coarse diff2 (d2c_tiled v3 kernel, 3D reference, 2D data).
 *
 * About 21.5% of every N x (N/2+1) Fourier window has Minvsigma2 = 0 (outside the resolution circle, plus the
 * duplicated x = 0, y < 0 half-column). There corr_img = Minvsigma2 * ctf^2 * scale^2 = 0, so the preparation kernel
 * scales the translated image and the projected reference by f = sqrt(corr/2) = 0 (direct form) or c = 0 (expanded
 * form) and the pixel adds exactly +0 to every (orientation, translation) sum. The tiled kernel still projects and
 * multiplies it. With the list, the preparation kernel writes only the active pixels, packed in increasing pixel order
 * (img_t, fp, pxy), and the tiled kernel runs over P' < P pixels; it reads coordinates from pxy, so it needs no change.
 *
 * Exactness class: every term that remains is computed exactly as before; the pixel-to-(group, split) assignment of the
 * remaining terms changes, so sums are re-associated. The kernel already adds split partial sums with atomics (run-to-run
 * association), so this is the split-K class, not bitwise.
 *
 * RELION_I93_D2CACT = 0 off (stock pixel grid) | 1 on (default) | 2 check: also run the stock tiled kernel on a copy of
 * the scores and report the deviation at exit (|d(diff2 - min)| where diff2 - min < 30, the weights' range).
 *
 * I93-P1 (wavg): cuda_kernel_wavg_tiled / _grp compute per-pixel weighted sums (parts, AA, XA) that storeWeightedSums
 * reads only where Mresol_fine > -1 (host loops and the H14-S2 shell sums alike). With the list, blocks cover only those
 * pixels; each computed pixel's per-orientation sums are formed exactly as before (bitwise), the other outputs stay at
 * their initial zero and are never read. Cross-orientation sums were already atomic (unordered).
 * RELION_I93_WAVGACT = 0 off | 1 on (default) | 2 check: also run the full-grid kernel on copies of the outputs and
 * compare the consumed pixels (bitwise-equal count, max relative deviation) and the untouched ones.
 *
 * Lists are built on the host from the pass's own arrays (a content key: kind, size, row length and a hash of the active
 * indices), cached for the life of the process (<= 4 bytes per pixel each, at most 256 lists per kind), uploaded once.
 */
#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>
#include <algorithm>
#include <cstring>
#include "src/neon_env.h"

namespace i93act {

inline int d2cMode()
{
	return neon_env::mode("RELION_I93_D2CACT", 1, 2);
}

inline int wavgMode()
{
	return neon_env::mode("RELION_I93_WAVGACT", 1, 2);
}

inline bool statsLogOn()
{
	return neon_env::flag("RELION_NEON_STATS", false, /*honor_parity=*/false)
	    || (neon_env::intVal("RELION_A2_VERBOSE", 0, 0, 100, false) > 0);
}

struct List { const unsigned *d = nullptr; int n = 0; };

struct Cache
{
	const char *name;
	int (*modefn)();
	explicit Cache(const char *n, int (*m)()) : name(n), modefn(m) {}
	std::mutex mu;
	std::atomic<uint64_t> epoch{1};
	std::map<std::tuple<int, size_t, size_t, int, uint64_t, uint64_t>, List> lists;
	std::atomic<unsigned long long> calls{0}, px_full{0}, px_active{0}, bypass{0};
	// check mode
	unsigned long long ccalls = 0, cvalues = 0;
	double cmax_sig = 0, cmax_rel = 0, cmax_all = 0;
	unsigned long long cequal = 0, cuntouched = 0, cequal2 = 0;
	double cmax_rel2 = 0, fmax_sig = 0, fmax_rel = 0;
	void releaseDevice(int dev)
	{
		int cur_dev = -1;
		cudaError_t err = cudaGetDevice(&cur_dev);
		if (err == cudaErrorCudartUnloading)
		{
			std::lock_guard<std::mutex> lk(mu);
			for (auto it = lists.begin(); it != lists.end(); )
			{
				if (dev < 0 || std::get<0>(it->first) == dev)
					it = lists.erase(it);
				else
					++it;
			}
			epoch.fetch_add(1, std::memory_order_acq_rel);
			return;
		}
		if (err != cudaSuccess)
		{
			cudaGetLastError();
			cur_dev = -1;
		}
		std::lock_guard<std::mutex> lk(mu);
		for (auto it = lists.begin(); it != lists.end(); )
		{
			const int entry_dev = std::get<0>(it->first);
			if (dev < 0 || entry_dev == dev)
			{
				if (it->second.d != nullptr)
				{
					bool switched = false;
					if (entry_dev >= 0 && entry_dev != cur_dev)
					{
						if (cudaSetDevice(entry_dev) == cudaSuccess)
							switched = true;
						else
							cudaGetLastError();
					}
					(void)cudaFree(const_cast<unsigned *>(it->second.d));
					cudaGetLastError();
					if (switched && cur_dev >= 0)
					{
						(void)cudaSetDevice(cur_dev);
						cudaGetLastError();
					}
				}
				it = lists.erase(it);
			}
			else
			{
				++it;
			}
		}
		epoch.fetch_add(1, std::memory_order_acq_rel);
	}

	~Cache()
	{
		const unsigned long long c_calls = calls.load(std::memory_order_relaxed);
		const unsigned long long c_bypass = bypass.load(std::memory_order_relaxed);
		const unsigned long long c_full = px_full.load(std::memory_order_relaxed);
		const unsigned long long c_act = px_active.load(std::memory_order_relaxed);
		if (c_calls + c_bypass > 0 && statsLogOn())
			std::fprintf(stderr, "I93_%s mode=%d calls=%llu pixels_full=%llu pixels_active=%llu (%.1f%%) lists=%zu bypass=%llu\n",
			             name, modefn(), c_calls, c_full, c_act, c_full ? 100.0 * (double)c_act / (double)c_full : 0.0,
			             lists.size(), c_bypass);
		if (ccalls > 0 && modefn == d2cMode)
			std::fprintf(stderr, "I93_%s_CHECK calls=%llu values=%llu max_abs(d2-min | d2-min<30)=%.6g max_abs(d2-min)=%.6g max_rel=%.6g"
			             " floor(stock vs stock): max_abs(d2-min | d2-min<30)=%.6g max_rel=%.6g\n",
			             name, ccalls, cvalues, cmax_sig, cmax_all, cmax_rel, fmax_sig, fmax_rel);
		if (ccalls > 0 && modefn != d2cMode)
			std::fprintf(stderr, "I93_%s_CHECK calls=%llu consumed_values=%llu bitwise_equal=%llu max_dev/max=%.6g untouched_nonzero=%llu"
			             " floor(full vs full): bitwise_equal=%llu max_dev/max=%.6g\n",
			             name, ccalls, cvalues, cequal, cmax_rel, cuntouched, cequal2, cmax_rel2);
		releaseDevice(-1);
	}
};
inline Cache &cache() { static Cache c("D2CACT", d2cMode); return c; }
inline Cache &wcache() { static Cache c("WAVGACT", wavgMode); return c; }

inline void releaseDevice(int dev)
{
	cache().releaseDevice(dev);
	wcache().releaseDevice(dev);
}

struct TlsCacheSlot
{
	const Cache *cache_ptr = nullptr;
	uint64_t epoch = 0;
	int dev = -1;
	size_t P = 0;
	size_t xdim = 0;
	size_t active_n = 0;
	uint64_t h1 = 0;
	uint64_t h2 = 0;
	List list{};
};

struct TlsCache
{
	static constexpr int kSlots = 8;
	TlsCacheSlot slots[kSlots];
	int count = 0;

	const List *find(const Cache *cp, uint64_t ep, int dev, size_t P, size_t xdim, size_t n, uint64_t h1, uint64_t h2)
	{
		for (int i = 0; i < count; i++)
		{
			const TlsCacheSlot &s = slots[i];
			if (s.cache_ptr == cp && s.epoch == ep && s.dev == dev &&
			    s.P == P && s.xdim == xdim && s.active_n == n &&
			    s.h1 == h1 && s.h2 == h2)
			{
				if (i > 0)
				{
					TlsCacheSlot hit = slots[i];
					for (int j = i; j > 0; j--)
						slots[j] = slots[j - 1];
					slots[0] = hit;
				}
				return &slots[0].list;
			}
		}
		return nullptr;
	}

	const List *insert(const Cache *cp, uint64_t ep, int dev, size_t P, size_t xdim, size_t n, uint64_t h1, uint64_t h2, const List &l)
	{
		const int limit = (count < kSlots) ? count : (kSlots - 1);
		for (int j = limit; j > 0; j--)
			slots[j] = slots[j - 1];
		slots[0] = TlsCacheSlot{cp, ep, dev, P, xdim, n, h1, h2, l};
		if (count < kSlots)
			count++;
		return &slots[0].list;
	}
};

inline TlsCache &tlsCache()
{
	static thread_local TlsCache tc;
	return tc;
}

// Active pixels {i < P : act(arr[i])}, packed in increasing order. Returns nullptr when compaction does not apply.
template <typename R, typename Pred>
inline const List *activeList(Cache &c, const R *arr, size_t P, size_t xdim, Pred act)
{
	if (c.modefn() <= 0 || arr == nullptr || P == 0)
		return nullptr;

	// Branchless 64-element bitmask packing + dual-lane 128-bit word hash (64x shorter dependency chain than per-pixel FNV-1a).
	uint64_t h1 = 1469598103934665603ULL;
	uint64_t h2 = 0x9e3779b97f4a7c15ULL;
	size_t n = 0;
	size_t i = 0;
	for (; i + 64 <= P; i += 64)
	{
		uint64_t w = 0;
		for (size_t b = 0; b < 64; b++)
			w |= static_cast<uint64_t>(act(arr[i + b]) ? 1ULL : 0ULL) << b;
		n += static_cast<size_t>(__builtin_popcountll(w));
		h1 = (h1 ^ w) * 1099511628211ULL;
		h2 = (h2 ^ (w + 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
	}
	if (i < P)
	{
		uint64_t w = 0;
		for (size_t b = 0; i + b < P; b++)
			w |= static_cast<uint64_t>(act(arr[i + b]) ? 1ULL : 0ULL) << b;
		n += static_cast<size_t>(__builtin_popcountll(w));
		h1 = (h1 ^ w) * 1099511628211ULL;
		h2 = (h2 ^ (w + 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL;
	}

	const bool log_stats = statsLogOn();
	if (n == 0 || n == P)
	{
		if (log_stats)
			c.bypass.fetch_add(1, std::memory_order_relaxed);
		return nullptr;
	}

	int dev = 0;
	cudaGetDevice(&dev);
	const uint64_t cur_epoch = c.epoch.load(std::memory_order_acquire);
	TlsCache &tc = tlsCache();
	if (const List *hit = tc.find(&c, cur_epoch, dev, P, xdim, n, h1, h2))
	{
		if (log_stats)
		{
			c.calls.fetch_add(1, std::memory_order_relaxed);
			c.px_full.fetch_add(P, std::memory_order_relaxed);
			c.px_active.fetch_add(n, std::memory_order_relaxed);
		}
		return hit;
	}

	const auto key = std::make_tuple(dev, P, xdim, (int)n, h1, h2);
	List out_val{};
	uint64_t locked_epoch = cur_epoch;
	{
		std::lock_guard<std::mutex> lk(c.mu);
		locked_epoch = c.epoch.load(std::memory_order_relaxed);
		auto it = c.lists.find(key);
		if (it == c.lists.end())
		{
			if (c.lists.size() >= 256)
			{
				if (log_stats)
					c.bypass.fetch_add(1, std::memory_order_relaxed);
				return nullptr;
			}
			std::vector<unsigned> v;
			v.reserve(n);
			for (size_t k = 0; k < P; k++)
				if (act(arr[k]))
					v.push_back((unsigned)k);
			// The list is published to other threads' streams as soon as this returns, so the upload must have landed:
			// a pageable cudaMemcpy H2D may return before its DMA completes (CUDA runtime API, "API synchronization
			// behavior"), hence the explicit async copy + stream synchronisation.
			unsigned *d = nullptr;
			if (cudaMalloc(&d, n * sizeof(unsigned)) != cudaSuccess ||
			    cudaMemcpyAsync(d, v.data(), n * sizeof(unsigned), cudaMemcpyHostToDevice, cudaStreamPerThread) != cudaSuccess ||
			    cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess)
			{
				cudaGetLastError();
				if (d) cudaFree(d);
				if (log_stats)
					c.bypass.fetch_add(1, std::memory_order_relaxed);
				return nullptr;
			}
			List l;
			l.d = d;
			l.n = (int)n;
			if (c.lists.empty() && log_stats)
				std::fprintf(stderr, "I93: %s active-pixel list on (first: %zu of %zu pixels, row %zu) "
				             "[opt-out: RELION_I93_%s=0]\n", c.modefn == d2cMode ? "coarse diff2" : "weighted-average (wavg)",
				             n, P, xdim, c.name);
			it = c.lists.emplace(key, l).first;
		}
		out_val = it->second;
	}
	const List *out_ptr = tc.insert(&c, locked_epoch, dev, P, xdim, n, h1, h2, out_val);
	if (log_stats)
	{
		c.calls.fetch_add(1, std::memory_order_relaxed);
		c.px_full.fetch_add(P, std::memory_order_relaxed);
		c.px_active.fetch_add(n, std::memory_order_relaxed);
	}
	return out_ptr;
}

// coarse pass: pixels with Minvsigma2 != 0 (host array of the pass)
template <typename R>
inline const List *coarseList(const R *minv, size_t P, size_t xdim)
{
	return activeList(cache(), minv, P, xdim, [](R v) { return v != (R)0; });
}

// weighted sums: pixels with Mresol_fine > -1 (the only ones storeWeightedSums reads)
inline const List *wavgList(const int *mresol, size_t P, size_t xdim)
{
	return activeList(wcache(), mresol, P, xdim, [](int v) { return v > -1; });
}

// wavg check mode: ref = full-grid outputs, out = list outputs, pre = outputs before both calls; 3 arrays of P each
// d_ref2: a second full-grid run (same inputs): the same statistics against d_ref give the atomic-order floor.
// Relative deviations are taken against the largest |value| of the same array (parts, AA, XA), because single sums can
// cancel to near zero.
template <typename F>
inline void compareWavg(const F *d_ref, const F *d_out, const F *d_pre, size_t P, const List &l,
		cudaStream_t stream, const F *d_ref2)
{
	std::vector<F> a(3 * P), b(3 * P), z(3 * P), a2(3 * P);
	for (int k = 0; k < 3; k++)
	{
		cudaMemcpyAsync(&a[k * P], d_ref + k * P, P * sizeof(F), cudaMemcpyDeviceToHost, stream);
		cudaMemcpyAsync(&b[k * P], d_out + k * P, P * sizeof(F), cudaMemcpyDeviceToHost, stream);
		cudaMemcpyAsync(&z[k * P], d_pre + k * P, P * sizeof(F), cudaMemcpyDeviceToHost, stream);
		cudaMemcpyAsync(&a2[k * P], d_ref2 + k * P, P * sizeof(F), cudaMemcpyDeviceToHost, stream);
	}
	cudaStreamSynchronize(stream);
	std::vector<unsigned> h(l.n);
	cudaMemcpy(h.data(), l.d, l.n * sizeof(unsigned), cudaMemcpyDeviceToHost);
	std::vector<char> on(P, 0);
	for (unsigned i : h) on[i] = 1;
	unsigned long long vals = 0, eq = 0, eq2 = 0, untouched = 0;
	double mrel = 0, mrel2 = 0;
	for (int k = 0; k < 3; k++)
	{
		double amax = 0;
		for (size_t i = 0; i < P; i++)
			if (on[i]) amax = std::max(amax, std::fabs((double)a[k * P + i] - (double)z[k * P + i]));
		for (size_t i = 0; i < P; i++)
		{
			const F x = a[k * P + i], y = b[k * P + i], x2 = a2[k * P + i];
			if (on[i])
			{
				vals++;
				if (std::memcmp(&x, &y, sizeof(F)) == 0) eq++;
				else if (amax > 0) mrel = std::max(mrel, std::fabs((double)x - (double)y) / amax);
				if (std::memcmp(&x, &x2, sizeof(F)) == 0) eq2++;
				else if (amax > 0) mrel2 = std::max(mrel2, std::fabs((double)x - (double)x2) / amax);
			}
			else if (std::memcmp(&y, &z[k * P + i], sizeof(F)) != 0)
				untouched++;
		}
	}
	Cache &c = wcache();
	std::lock_guard<std::mutex> lk(c.mu);
	c.ccalls++;
	c.cvalues += vals;
	c.cequal += eq;
	c.cequal2 += eq2;
	c.cmax_rel = std::max(c.cmax_rel, mrel);
	c.cmax_rel2 = std::max(c.cmax_rel2, mrel2);
	c.cuntouched += untouched;
}

// check mode: d_ref = stock tiled scores, d_new = compacted scores (same pre-initialised values)
template <typename F>
inline void compare(const F *d_ref, const F *d_new, size_t n, cudaStream_t stream, bool floor = false)
{
	std::vector<F> a(n), b(n);
	cudaMemcpyAsync(a.data(), d_ref, n * sizeof(F), cudaMemcpyDeviceToHost, stream);
	cudaMemcpyAsync(b.data(), d_new, n * sizeof(F), cudaMemcpyDeviceToHost, stream);
	cudaStreamSynchronize(stream);
	double mina = 1e300, minb = 1e300;
	for (size_t i = 0; i < n; i++) { mina = std::min(mina, (double)a[i]); minb = std::min(minb, (double)b[i]); }
	double msig = 0, mall = 0, mrel = 0;
	for (size_t i = 0; i < n; i++)
	{
		const double dm = std::fabs(((double)a[i] - mina) - ((double)b[i] - minb));
		mall = std::max(mall, dm);
		if ((double)a[i] - mina < 30.) msig = std::max(msig, dm);
		if (a[i] != 0) mrel = std::max(mrel, std::fabs((double)a[i] - (double)b[i]) / std::fabs((double)a[i]));
	}
	Cache &c = cache();
	std::lock_guard<std::mutex> lk(c.mu);
	if (floor)
	{
		c.fmax_sig = std::max(c.fmax_sig, msig);
		c.fmax_rel = std::max(c.fmax_rel, mrel);
		return;
	}
	c.ccalls++;
	c.cvalues += n;
	c.cmax_sig = std::max(c.cmax_sig, msig);
	c.cmax_all = std::max(c.cmax_all, mall);
	c.cmax_rel = std::max(c.cmax_rel, mrel);
}

} // namespace i93act
#endif
