// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef H7S10_CUH_
#define H7S10_CUH_
// H7-S10: device-resident per-particle image data.
//
// The particle's masked and unmasked image transforms are produced on the GPU (normalizeAndTransformImage) at the
// current image size; today they are downloaded into op.Fimg / op.Fimg_nomask (double) and the host then rebuilds and
// uploads, for every pass, the windowed image times the pixel correction and the CTF^2 x Minvsigma2 filter (coarse,
// fine), and the masked/unmasked image, CTF and Minvsigma2 for the weighted sums. On FIX-BG-L3 those uploads are
// ~0.7 MB per local-search particle and the H2D copy engine is on the critical path (EXP-H7-COPYPAD: +70 us per MB
// per particle). Here the device keeps its own transforms, receives the particle's CTF once (double), keeps one float
// Minvsigma2 array per optics group and image size for the E-step, and builds the per-pass arrays with the same
// double/float operation sequence as the host code (bitwise identical; RELION_H7_S10=2 builds both, compares every
// element and aborts on a difference). The host arrays are still filled (their host consumers are unchanged); only
// the uploads go. RELION_H7_S10=0 restores the uploads.

#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/acc_ptr.h"

namespace h7s10
{

inline int mode()
{
	static const int m = [] { const char *e = std::getenv("RELION_H7_S10"); return (e != NULL && *e) ? std::atoi(e) : 1; }();
	return m;
}
inline bool enabled() { return mode() != 0; }
inline bool checking() { return mode() == 2; }

// Device copies of one particle's image data (single-image particles). Held by OptimisationParamters::s10 for the
// particle's lifetime; freed through the allocator's normal deferred free when the particle ends.
struct ParticleData
{
	std::unique_ptr<AccPtr<ACCCOMPLEX> > fimg, fimgNomask;   // transforms at the current size (rows cy, cols cx)
	std::unique_ptr<AccPtr<double> > fctf;                   // op.Fctf at the same size
	int cy = 0, cx = 0;
	// false when the transforms were not downloaded into op.Fimg / op.Fimg_nomask (mode 1); h7s10EnsureHost fills them
	// on demand for any host consumer (a pass the device cannot serve)
	bool hostValid = true;
	bool ready() const { return fimg && fimgNomask && fctf && cy > 0; }
};

// mode 1 (not checking): skip the transform downloads and the host-built arrays
inline bool skipHost() { return mode() == 1; }

inline ParticleData *get(const std::shared_ptr<void> &p) { return static_cast<ParticleData *>(p.get()); }

// Float Minvsigma2 arrays (exactly (float) op.local_Minvsigma2.data[i]) per optics group, image size and kind, for
// one E-step (one MlOptimiserCuda instance; sigma2_noise and the resolution maps are fixed during the E-step).
// kind 0 = coarse/fine passes (DC term 0), kind 1 = weighted sums (storeWeightedSums sets the DC term to
// 1/(sigma2_fudge*sigma2_noise[0]) before building Minvsigma2s).
struct MinvCache
{
	struct Entry { int group; size_t size; int kind; std::unique_ptr<AccPtr<XFLOAT> > d; };
	std::vector<Entry> e;
	XFLOAT *find(int group, size_t size, int kind)
	{
		for (Entry &x : e)
			if (x.group == group && x.size == size && x.kind == kind)
				return ~(*x.d);
		return NULL;
	}
};

// windowFourierTransform index map (fftw.h), 2D half-complex, downsizing: output row i (np rows, nph cols) reads
// input row (ip < 0 ? ip + cy : ip) with ip = (i < nph) ? i : i - np, same column.
static __device__ __forceinline__ size_t winSrc(int n, int np, int nph, int cy, int cx, bool identity)
{
	if (identity)
		return (size_t) n;
	const int i = n / nph, j = n - (n / nph) * nph;
	const int ip = (i < nph) ? i : i - np;
	const int r = (ip < 0) ? ip + cy : ip;
	return (size_t) r * cx + j;
}

// Coarse/fine pass arrays (getAllSquaredDifferencesCoarse/Fine host loops + buildCorrImage, non-CC):
//   pixel_correction = (float)(1.0 / scale_correction); if (do_ctf && |ctf| > 1e-8 && refs_ctf_corrected)
//   pixel_correction = (float)(pixel_correction / ctf); Fimg_ = (float)((double)Fimg x pixel_correction);
//   corr = (float)Minvsigma2; if (do_ctf && refs_ctf_corrected) corr = (float)(corr x (ctf x ctf));
//   if (do_scale) corr = corr x (myscale x myscale) (float).
static __global__ void cuda_kernel_s10_pass(
		const float2 *__restrict__ fimg, const double *__restrict__ fctf, const XFLOAT *__restrict__ minv,
		XFLOAT *__restrict__ fre, XFLOAT *__restrict__ fim, XFLOAT *__restrict__ corr,
		int np, int nph, int cy, int cx, int identity,
		XFLOAT scale_correction, int do_ctf, int refs_ctf_corrected, int do_scale, XFLOAT myscale)
{
	const int n = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= np * nph)
		return;
	const size_t s = winSrc(n, np, nph, cy, cx, identity != 0);
	const float2 f = fimg[s];
	const double ctf = fctf[s];
	XFLOAT pc = __double2float_rn(__ddiv_rn(1.0, (double) scale_correction));
	if (do_ctf && fabs(ctf) > 1e-8 && refs_ctf_corrected)
		pc = __double2float_rn(__ddiv_rn((double) pc, ctf));
	fre[n] = __double2float_rn(__dmul_rn((double) f.x, (double) pc));
	fim[n] = __double2float_rn(__dmul_rn((double) f.y, (double) pc));
	XFLOAT c = minv[n];
	if (do_ctf && refs_ctf_corrected)
		c = __double2float_rn(__dmul_rn((double) c, __dmul_rn(ctf, ctf)));
	if (do_scale)
		c = __fmul_rn(c, __fmul_rn(myscale, myscale));
	corr[n] = c;
}

// Weighted-sum arrays (storeWeightedSums host loops): Fimgs = [Fimg.re, Fimg.im, Fimg_nomask.re, Fimg_nomask.im]
// (window of the current-size transforms to the current size: identity), ctfs = (float)ctf x part_scale or part_scale.
static __global__ void cuda_kernel_s10_sws(
		const float2 *__restrict__ fimg, const float2 *__restrict__ fimgNomask, const double *__restrict__ fctf,
		XFLOAT *__restrict__ fimgs, XFLOAT *__restrict__ ctfs,
		int np, int nph, int cy, int cx, int identity, int do_ctf, XFLOAT part_scale)
{
	const int n = blockIdx.x * blockDim.x + threadIdx.x;
	const int N = np * nph;
	if (n >= N)
		return;
	const size_t s = winSrc(n, np, nph, cy, cx, identity != 0);
	const float2 a = fimg[s], b = fimgNomask[s];
	fimgs[n] = a.x;
	fimgs[(size_t) N + n] = a.y;
	fimgs[2 * (size_t) N + n] = b.x;
	fimgs[3 * (size_t) N + n] = b.y;
	ctfs[n] = do_ctf ? __fmul_rn(__double2float_rn(fctf[s]), part_scale) : part_scale;
}

// RELION_H7_S10=2: compare a device-built array with the host-built one, element by element (bitwise).
inline void checkEqual(const XFLOAT *dev, const XFLOAT *host, size_t n, cudaStream_t s, const char *what, long part_id)
{
	std::vector<XFLOAT> h(n);
	HANDLE_ERROR(cudaMemcpyAsync(h.data(), dev, n * sizeof(XFLOAT), cudaMemcpyDeviceToHost, s));
	HANDLE_ERROR(cudaStreamSynchronize(s));
	for (size_t i = 0; i < n; i++)
		if (memcmp(&h[i], &host[i], sizeof(XFLOAT)) != 0)
		{
			std::fprintf(stderr, "H7_S10_CHECK MISMATCH %s part %ld element %zu of %zu: device %.9g host %.9g\n",
					what, part_id, i, n, (double) h[i], (double) host[i]);
			std::abort();
		}
	static std::atomic<unsigned long long> nchecked(0);
	unsigned long long k = ++nchecked;
	if ((k & (k - 1)) == 0)
		std::fprintf(stderr, "H7_S10_CHECK ok %llu arrays (%s, %zu elements)\n", k, what, n);
}

} // namespace h7s10

#endif
