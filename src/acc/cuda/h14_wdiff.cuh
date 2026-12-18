// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef H14_WDIFF_CUH_
#define H14_WDIFF_CUH_
// H14-S2: per-shell sums of the weighted-sum difference arrays on the device.
//
// storeWeightedSums downloads wdiff2s for every particle (per pixel: AA and XA for every class with entries, and the
// summed weighted squared difference; FIX-BG-L3 local loop ~250 KB per particle, about 65% of the D2H bytes) only to
// add them up by resolution shell on the host (sigma2_noise, norm correction, scale correction). Here one warp per
// (quantity, shell) sums the shell's pixels on the device in double, in a fixed order (lane l takes the shell's pixels
// l, l+32, ... in pixel order, then a fixed shuffle tree), and the host adds ~100 per-shell sums per quantity. The sums
// are deterministic; they differ from the host's pixel-order sums only by rounding (the E-step's sigma2_noise thread
// sums already depend on the dynamic particle-to-thread assignment).
// RELION_H14_WDIFF=0 restores the download; =2 downloads as well, keeps the host sums and aborts unless every device
// sum matches the host one within 1e-10 of the sum of magnitudes.

#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/acc_ptr.h"

namespace h14
{

inline int wdiffMode()
{
	static const int m = [] { const char *e = std::getenv("RELION_H14_WDIFF"); return (e != NULL && *e) ? std::atoi(e) : 1; }();
	return m;
}

// Pixels of a resolution map (ires >= 0) grouped by shell, pixel order inside a shell (CSR), on the device.
struct ShellMap
{
	int group = -1;
	size_t size = 0;
	int nshells = 0;
	std::unique_ptr<AccPtr<int> > perm, start;
};

// One per MlOptimiserCuda (one E-step): the resolution maps do not change during an E-step.
struct ShellMapCache
{
	std::vector<std::unique_ptr<ShellMap> > e;
	ShellMap *find(int group, size_t size)
	{
		for (auto &x : e)
			if (x->group == group && x->size == size)
				return x.get();
		return NULL;
	}
};

// in: wdiff2s; quantities q < nact: AA of active class q at aa_off + q*n; q < 2*nact: XA at xa_off + (q-nact)*n;
// q == 2*nact: summed difference at sum_off (divided by nr_images per pixel, as the host loop does).
// out[q * nshells + shell] = sum over the shell's pixels.
static __global__ void cuda_kernel_h14_shell_sums(
		const XFLOAT *__restrict__ in, size_t n, size_t aa_off, size_t xa_off, size_t sum_off, int nact,
		const int *__restrict__ perm, const int *__restrict__ start, int nshells, double nr_images,
		double *__restrict__ out)
{
	const int sh = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
	const int lane = threadIdx.x & 31;
	const int q = blockIdx.y;
	if (sh >= nshells)
		return;
	const XFLOAT *a;
	if (q < nact)
		a = in + aa_off + (size_t) q * n;
	else if (q < 2 * nact)
		a = in + xa_off + (size_t) (q - nact) * n;
	else
		a = in + sum_off;
	const bool divide = (q == 2 * nact);
	double s = 0.;
	const int b = start[sh], e = start[sh + 1];
	for (int k = b + lane; k < e; k += 32)
	{
		double v = (double) a[perm[k]];
		if (divide)
			v = __ddiv_rn(v, nr_images);
		s = __dadd_rn(s, v);
	}
	for (int o = 16; o > 0; o >>= 1)
		s = __dadd_rn(s, __shfl_down_sync(0xffffffffu, s, o));
	if (lane == 0)
		out[(size_t) q * nshells + sh] = s;
}

// Build (or find) the shell map of a host resolution map with n pixels; NULL when the map does not have n pixels.
template <class F>
inline ShellMap *shellMap(std::shared_ptr<void> &slot, int group, const int *ires, size_t map_size, size_t n, F &f)
{
	if (map_size != n)
		return NULL;
	if (!slot)
		slot = std::shared_ptr<void>(new ShellMapCache(), [](void *p) { delete (ShellMapCache *) p; });
	ShellMapCache *c = (ShellMapCache *) slot.get();
	ShellMap *m = c->find(group, n);
	if (m != NULL)
		return m;
	int nsh = 0;
	for (size_t j = 0; j < n; j++)
		if (ires[j] + 1 > nsh)
			nsh = ires[j] + 1;
	std::unique_ptr<ShellMap> x(new ShellMap());
	x->group = group;
	x->size = n;
	x->nshells = nsh;
	x->start.reset(new AccPtr<int>(f.template make<int>((size_t) nsh + 1)));
	x->start->allAlloc();
	std::vector<int> cnt(nsh + 1, 0);
	size_t tot = 0;
	for (size_t j = 0; j < n; j++)
		if (ires[j] >= 0)
		{
			cnt[ires[j] + 1]++;
			tot++;
		}
	for (int s = 0; s < nsh; s++)
		cnt[s + 1] += cnt[s];
	for (int s = 0; s <= nsh; s++)
		(*x->start)[s] = cnt[s];
	x->perm.reset(new AccPtr<int>(f.template make<int>(tot > 0 ? tot : 1)));
	x->perm->allAlloc();
	for (size_t j = 0; j < n; j++)
		if (ires[j] >= 0)
			(*x->perm)[cnt[ires[j]]++] = (int) j;
	x->start->cpToDevice();
	x->perm->cpToDevice();
	c->e.push_back(std::move(x));
	return c->e.back().get();
}

// RELION_H14_WDIFF=2: compare a device sum with the host one
inline void checkSum(double dev, double host, double absum, const char *what, long part_id, int idx)
{
	if (std::fabs(dev - host) > 1e-10 * absum + 1e-300)
	{
		fprintf(stderr, "H14_WDIFF_CHECK MISMATCH part %ld %s %d device %.17g host %.17g (sum of magnitudes %.6g)\n",
				part_id, what, idx, dev, host, absum);
		abort();
	}
}
inline void checkOk()
{
	static std::atomic<long> nok(0);
	const long k = ++nok;
	if ((k & (k - 1)) == 0)
		fprintf(stderr, "H14_WDIFF_CHECK ok %ld particles\n", k);
}

} // namespace h14

#endif
