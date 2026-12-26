// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef I72_OBODY_CUH_
#define I72_OBODY_CUH_
// I72-G1: GPU producer of the multi-body other-body sum.
//
// For a target body, the stock code (acc_ml_optimiser_impl.h, getFourierTransformsAndCtfs) projects every other body
// on the host (Projector::project, double trilinear interpolation of PPref[pointer_body_overlap(ibody,obody)]),
// phase-shifts it (shiftImageInFourierTransform, double sincos per pixel) and sums the results in body order. Here
// one kernel does the same per pixel, in double, from the device copy of the same projector (the K1 interleaved copy,
// or else its real and imaginary arrays, read with point filtering so every voxel value is exact; the host interpolates
// the double map, so the only input
// difference is the float rounding of the map, about 6e-8 relative). Coordinates, bounds, the r_max test, the
// conjugate rule, the interpolation order, the shift formula and the summation order follow the host code. The
// sum is downloaded into Fsum_obody (double); CTF, the masked FFT pair and the subtraction stay on the host.
//
// RELION_I72_GPU: 0 = host projection (stock), 1 = GPU (default), 2 = GPU plus the host sum for comparison
// (statistics on stderr; the GPU sum is used, so outputs equal mode 1).

#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include "src/neon_env.h"

namespace i72g
{

inline int mode()
{
	return neon_env::mode("RELION_I72_GPU", 1, 2);
}

const int MAXB = 15;   // other bodies per target handled on the GPU; more falls back to the host

struct Body
{
	double a00, a01, a10, a11, a20, a21;   // first two columns of Ainv = A.inv() * padding_factor (as in project())
	double xs, ys;                         // shift / (-oridim), as in shiftImageInFourierTransform
	double rmax2;                          // r_max_ref_2 of project() (an int there)
	cudaTextureObject_t re, im;            // point-filtered real / imaginary arrays of the device projector
	cudaTextureObject_t cplx;              // point-filtered K1 interleaved copy (same values); used when non-zero
	int xdim, ydim, zdim, yinit, zinit;
	int noshift;
};

struct Bodies
{
	Body b[MAXB];
	int n;
};

// One thread per output pixel of a (Y rows, X = Y/2+1 cols) half transform.
// The host code (Projector::project, shiftImageInFourierTransform; -O3 -march=x86-64-v3) has no fused multiply-adds,
// so every operation here is an explicitly rounded __d*_rn in the host's evaluation order: the coordinates, the
// r_max test, floor and the bounds checks then decide exactly as on the host (a contracted r^2 flipped pixels on the
// r_max circle in the first build).
#define I72_M(a, b) __dmul_rn((a), (b))
#define I72_A(a, b) __dadd_rn((a), (b))
#define I72_S(a, b) __dsub_rn((a), (b))
#define I72_LI(a, l, h) I72_A((l), I72_M(I72_S((h), (l)), (a)))   // LIN_INTERP(a, l, h) = l + (h - l) * a
// One thread per output pixel of a (Y rows, X = Y/2+1 cols) half transform.
static __global__ void obody_sum(double *__restrict__ out, int Y, int X, Bodies B)
{
	const int n = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= Y * X)
		return;
	const int i = n / X, j = n - (n / X) * X;
	const int r_max_out = X - 1;
	const int y = (i <= r_max_out) ? i : i - Y;
	const int x = j;
	const double xd = x, yd = y;
	// project(): x <= FLOOR(sqrt(r_max_out^2 - y^2)), i.e. x^2 + y^2 <= r_max_out^2 for integers
	const bool inside = (x * x + y * y <= r_max_out * r_max_out);
	double sr = 0., si = 0.;
	for (int k = 0; k < B.n; k++)
	{
		const Body &b = B.b[k];
		double vr = 0., vi = 0.;
		if (inside)
		{
			// Match host Projector::project / projectAndPhaseShiftAdd evaluation order (FMA-contracted on -march=native)
			double xp = fma(b.a00, xd, b.a01 * yd);
			double yp = fma(b.a10, xd, b.a11 * yd);
			double zp = fma(b.a20, xd, b.a21 * yd);
			const double r2 = fma(zp, zp, fma(yp, yp, xp * xp));
			if (!(r2 > b.rmax2))
			{
				const bool neg = (xp < 0);
				if (neg) { xp = -xp; yp = -yp; zp = -zp; }
				const int x0 = (int)floor(xp);
				const double fx = I72_S(xp, (double)x0);
				int y0 = (int)floor(yp);
				const double fy = I72_S(yp, (double)y0);
				y0 -= b.yinit;
				int z0 = (int)floor(zp);
				const double fz = I72_S(zp, (double)z0);
				z0 -= b.zinit;
				if (!(x0 < 0 || x0 + 1 >= b.xdim || y0 < 0 || y0 + 1 >= b.ydim || z0 < 0 || z0 + 1 >= b.zdim))
				{
					const float X0 = x0 + 0.5f, X1 = x0 + 1.5f, Y0 = y0 + 0.5f, Y1 = y0 + 1.5f, Z0 = z0 + 0.5f, Z1 = z0 + 1.5f;
#define I72_V(X, Y, Z) (b.cplx ? tex3D<float2>(b.cplx, X, Y, Z) : make_float2(tex3D<float>(b.re, X, Y, Z), tex3D<float>(b.im, X, Y, Z)))
					const float2 d000 = I72_V(X0, Y0, Z0), d001 = I72_V(X1, Y0, Z0);
					const float2 d010 = I72_V(X0, Y1, Z0), d011 = I72_V(X1, Y1, Z0);
					const float2 d100 = I72_V(X0, Y0, Z1), d101 = I72_V(X1, Y0, Z1);
					const float2 d110 = I72_V(X0, Y1, Z1), d111 = I72_V(X1, Y1, Z1);
#undef I72_V
					const double x00r = I72_LI(fx, (double)d000.x, (double)d001.x), x00i = I72_LI(fx, (double)d000.y, (double)d001.y);
					const double x01r = I72_LI(fx, (double)d100.x, (double)d101.x), x01i = I72_LI(fx, (double)d100.y, (double)d101.y);
					const double x10r = I72_LI(fx, (double)d010.x, (double)d011.x), x10i = I72_LI(fx, (double)d010.y, (double)d011.y);
					const double x11r = I72_LI(fx, (double)d110.x, (double)d111.x), x11i = I72_LI(fx, (double)d110.y, (double)d111.y);
					const double xy0r = I72_LI(fy, x00r, x10r), xy0i = I72_LI(fy, x00i, x10i);
					const double xy1r = I72_LI(fy, x01r, x11r), xy1i = I72_LI(fy, x01i, x11i);
					vr = I72_LI(fz, xy0r, xy1r);
					vi = I72_LI(fz, xy0i, xy1i);
					if (neg)
						vi = -vi;
				}
			}
		}
		if (!b.noshift)
		{
			double sb, ca;
			// dotp = 2 * PI * (x * xshift + y * yshift)
			sincos(I72_M(2. * 3.14159265358979323846, I72_A(I72_M(xd, b.xs), I72_M(yd, b.ys))), &sb, &ca);
			const double ac = I72_M(ca, vr), bd = I72_M(sb, vi), abcd = I72_M(I72_A(ca, sb), I72_A(vr, vi));
			vr = I72_S(ac, bd);
			vi = I72_S(I72_S(abcd, ac), bd);
		}
		sr = I72_A(sr, vr);
		si = I72_A(si, vi);
	}
	out[2 * (size_t)n] = sr;
	out[2 * (size_t)n + 1] = si;
}
#undef I72_LI
#undef I72_S
#undef I72_A
#undef I72_M

// Engagement: GPU sums and host fallbacks, one stderr line per power-of-two count when RELION_NEON_STATS=1.
inline void count(bool gpu)
{
	static std::atomic<long> ng(0), nf(0);
	const long q = gpu ? ++ng : ++nf;
	if ((q & (q - 1)) == 0 && neon_env::flag("RELION_NEON_STATS", false, /*honor_parity=*/false))
		std::fprintf(stderr, gpu ? " I72_GPU sums %ld\n" : " I72_GPU fallbacks %ld\n", q);
}

// Comparison statistics for mode 2 (one line per power-of-two call count).
struct Stats
{
	std::mutex m;
	long calls = 0, support = 0, boundary_flips = 0;
	double maxrel = 0., maxabs = 0.;
};
inline Stats &stats() { static Stats s; return s; }

// host = stock sum, dev = GPU sum, Y*X complex values. Relative error is per call: max |dev - host| / max |host|.
// Pixels strictly inside x^2+y^2 < (X-1)^2 must match to <1e-5 with zero support mismatch; exact Pythagorean
// boundary pixels (x^2+y^2 == (X-1)^2, where r_ref_2 == r_max_ref^2 to 1 ULP under FMA) are tracked separately.
inline void compare(const double *host, const double *dev, int Y, int X)
{
	const size_t n = (size_t)Y * (size_t)X;
	const int r_max_out = X - 1;
	const int r_max_out_2 = r_max_out * r_max_out;
	double mh = 0., md_int = 0.;
	long sup_int = 0, sup_bnd = 0;
	for (size_t p = 0; p < n; p++)
	{
		const int i = (int)(p / (size_t)X), j = (int)(p % (size_t)X);
		const int y = (i <= r_max_out) ? i : i - Y;
		const bool on_boundary = (j * j + y * y == r_max_out_2);
		for (int c = 0; c < 2; c++)
		{
			const size_t k = 2 * p + (size_t)c;
			mh = std::fmax(mh, std::fabs(host[k]));
			const bool sm = ((host[k] == 0.) != (dev[k] == 0.));
			if (on_boundary && sm)
			{
				sup_bnd++;
			}
			else
			{
				md_int = std::fmax(md_int, std::fabs(dev[k] - host[k]));
				if (sm) sup_int++;
			}
		}
	}
	const double rel = (mh > 0.) ? md_int / mh : md_int;
	if ((!(rel < 1e-5) || sup_int > 0) && mode() == 2)
	{
		std::fprintf(stderr, " I72_GPU_CHECK FAIL rel=%.3e abs=%.3e interior_support=%ld boundary_flips=%ld\n",
		             rel, md_int, sup_int, sup_bnd);
		std::abort();
	}
	Stats &s = stats();
	std::lock_guard<std::mutex> g(s.m);
	s.calls++;
	s.support += sup_int;
	s.boundary_flips += sup_bnd;
	s.maxrel = std::fmax(s.maxrel, rel);
	s.maxabs = std::fmax(s.maxabs, md_int);
	if ((s.calls & (s.calls - 1)) == 0)
		std::fprintf(stderr, " I72_GPU_CHECK calls=%ld maxrel=%.3e maxabs=%.3e interior_support=%ld boundary_flips=%ld\n",
		             s.calls, s.maxrel, s.maxabs, s.support, s.boundary_flips);
}

#define I72_PI 3.14159265358979323846

// ------------------------------------------------------------------------------------------------------------------
// v5.0.4 Fused zero-sync Multi-Body GPU subtraction + FP32 circular soft-mask + FP64 body shift.
// Uses persistent per-(thread, device) GPU workspace (no per-particle cudaMalloc/cudaFree) and
// zero intermediate D2H synchronizations (cosineFilterFromSums replaces two getSumOnDevice syncs).
// Preserves exact FP64 obody_sum, CTF multiplication, unmasked subtraction, and Fourier shift math,
// and matches Neon's FP32 transformer1 circular soft-mask path.
struct MbSubWorkspace
{
	int dev_id = -1;
	size_t cap_nyx = 0;
	int cap_softmask = 0;
	double *d_Fsum = NULL;
	double *d_Fctf = NULL;
	double *d_Fimg = NULL;
	double *d_Fimg_nomask = NULL;
	float *d_subSum = NULL;
	float *d_subSumBg = NULL;

	void release()
	{
		if (dev_id < 0)
			return;
		int prev_dev = -1;
		cudaError_t gd = cudaGetDevice(&prev_dev);
		if (gd == cudaErrorCudartUnloading)
		{
			dev_id = -1;
			cap_nyx = 0;
			cap_softmask = 0;
			d_Fsum = d_Fctf = d_Fimg = d_Fimg_nomask = NULL;
			d_subSum = d_subSumBg = NULL;
			return;
		}
		if (cudaSetDevice(dev_id) == cudaSuccess)
		{
			if (d_Fsum) cudaFree(d_Fsum);
			if (d_Fctf) cudaFree(d_Fctf);
			if (d_Fimg) cudaFree(d_Fimg);
			if (d_Fimg_nomask) cudaFree(d_Fimg_nomask);
			if (d_subSum) cudaFree(d_subSum);
			if (d_subSumBg) cudaFree(d_subSumBg);
		}
		else
		{
			cudaGetLastError();
		}
		if (gd == cudaSuccess && prev_dev >= 0 && prev_dev != dev_id)
			cudaSetDevice(prev_dev);
		d_Fsum = d_Fctf = d_Fimg = d_Fimg_nomask = NULL;
		d_subSum = d_subSumBg = NULL;
		cap_nyx = 0;
		cap_softmask = 0;
		dev_id = -1;
	}

	bool ensure(int device, size_t nyx, int softmask_blocks)
	{
		if (dev_id != device)
		{
			release();
			dev_id = device;
		}
		int prev_dev = -1;
		cudaError_t gd = cudaGetDevice(&prev_dev);
		const bool switched = (gd != cudaSuccess || prev_dev != device);
		if (switched && cudaSetDevice(device) != cudaSuccess)
		{
			cudaGetLastError();
			dev_id = -1;
			return false;
		}
		auto restore = [&]() {
			if (switched && gd == cudaSuccess && prev_dev >= 0 && prev_dev != device)
				cudaSetDevice(prev_dev);
		};
		if (nyx > cap_nyx)
		{
			if (d_Fsum) { cudaFree(d_Fsum); d_Fsum = NULL; }
			if (d_Fctf) { cudaFree(d_Fctf); d_Fctf = NULL; }
			if (d_Fimg) { cudaFree(d_Fimg); d_Fimg = NULL; }
			if (d_Fimg_nomask) { cudaFree(d_Fimg_nomask); d_Fimg_nomask = NULL; }
			cap_nyx = 0;
			if (cudaMalloc(&d_Fsum,        2 * nyx * sizeof(double)) != cudaSuccess ||
			    cudaMalloc(&d_Fctf,            nyx * sizeof(double)) != cudaSuccess ||
			    cudaMalloc(&d_Fimg,        2 * nyx * sizeof(double)) != cudaSuccess ||
			    cudaMalloc(&d_Fimg_nomask, 2 * nyx * sizeof(double)) != cudaSuccess)
			{
				cudaGetLastError();
				release();
				restore();
				return false;
			}
			cap_nyx = nyx;
		}
		if (softmask_blocks > cap_softmask)
		{
			if (d_subSum) { cudaFree(d_subSum); d_subSum = NULL; }
			if (d_subSumBg) { cudaFree(d_subSumBg); d_subSumBg = NULL; }
			cap_softmask = 0;
			if (cudaMalloc(&d_subSum,   (size_t)softmask_blocks * sizeof(float)) != cudaSuccess ||
			    cudaMalloc(&d_subSumBg, (size_t)softmask_blocks * sizeof(float)) != cudaSuccess)
			{
				cudaGetLastError();
				release();
				restore();
				return false;
			}
			cap_softmask = softmask_blocks;
		}
		restore();
		return true;
	}

	~MbSubWorkspace() { release(); }
};

inline MbSubWorkspace *mbSubWorkspace(int device, size_t nyx, int softmask_blocks)
{
	struct Holder
	{
		enum { MAX_DEVS = 8 };
		MbSubWorkspace ws[MAX_DEVS];
		int next = 0;
		MbSubWorkspace *get(int dev, size_t n, int sb)
		{
			for (int i = 0; i < MAX_DEVS; i++)
				if (ws[i].dev_id == dev)
					return ws[i].ensure(dev, n, sb) ? &ws[i] : NULL;
			for (int i = 0; i < MAX_DEVS; i++)
				if (ws[i].dev_id < 0)
					return ws[i].ensure(dev, n, sb) ? &ws[i] : NULL;
			MbSubWorkspace &slot = ws[next];
			next = (next + 1) % MAX_DEVS;
			return slot.ensure(dev, n, sb) ? &slot : NULL;
		}
	};
	thread_local Holder h;
	return h.get(device, nyx, softmask_blocks);
}

// Apply odd-Zernike phase demodulation (multiply by conj(corr)) in-place on FP32 complex Fourier array.
static __global__ void k_applyOddZernikeDemodF32(
		float2 *__restrict__ arr,
		const float2 *__restrict__ corr,
		size_t n)
{
	const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
	if (idx >= n)
		return;
	const float2 a = arr[idx];
	const float2 c = corr[idx];
	// a * conj(c) = (a.x*c.x + a.y*c.y, a.y*c.x - a.x*c.y)
	arr[idx] = make_float2(a.x * c.x + a.y * c.y, a.y * c.x - a.x * c.y);
}

// Multiply d_Fsum by d_Fctf in place (FP64, when d_Fctf != NULL), optionally modulate by odd-Zernike
// phase correction (FP64, when d_phase_corr != NULL), apply even-Y CenterFFTbySign,
// and window up into FP32 transformer1.fouriers (d_full must be zeroed when Xf > X).
static __global__ void k_mbCtfSignWindowUp(
		double *__restrict__ d_Fsum,
		const double *__restrict__ d_Fctf,
		const double2 *__restrict__ d_phase_corr,
		float2 *__restrict__ d_full,
		int Y, int X, int Yf, int Xf,
		double grp_scale = 1.0)
{
	const int n = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= Y * X)
		return;
	const int i = n / X;
	const int j = n - i * X;
	double vr = d_Fsum[2 * (size_t)n];
	double vi = d_Fsum[2 * (size_t)n + 1];
	bool modified = false;
	if (d_Fctf != NULL)
	{
		const double c = d_Fctf[n] * grp_scale;
		vr *= c;
		vi *= c;
		modified = true;
	}
	else if (grp_scale != 1.0)
	{
		vr *= grp_scale;
		vi *= grp_scale;
		modified = true;
	}
	if (d_phase_corr != NULL)
	{
		const double2 pc = d_phase_corr[n];
		const double nr = vr * pc.x - vi * pc.y;
		const double ni = vr * pc.y + vi * pc.x;
		vr = nr;
		vi = ni;
		modified = true;
	}
	if (modified)
	{
		d_Fsum[2 * (size_t)n] = vr;
		d_Fsum[2 * (size_t)n + 1] = vi;
	}
	const double sgn = (((i ^ j) & 1) != 0) ? -1.0 : 1.0;
	const int ip = (i < X) ? i : (i - Y);
	if (Xf == X || (ip * ip + j * j <= (X - 1) * (X - 1)))
	{
		const size_t o = (size_t)((ip < 0) ? (ip + Yf) : ip) * (size_t)Xf + (size_t)j;
		d_full[o] = make_float2((float)(vr * sgn), (float)(vi * sgn));
	}
}

// Scale transformer1.fouriers by inv_real_size (FP32), window down, apply even-Y CenterFFTbySign,
// subtract masked projection from d_Fimg (FP64), optionally subtract unmasked d_Fsum from
// d_Fimg_nomask (FP64), and apply exact FP64 Fourier phase shift to both.
static __global__ void k_mbWindowDownSubShift(
		const float2 *__restrict__ d_full,
		int Yf, int Xf, float inv_real_size,
		const double *__restrict__ d_Fsum,
		double *__restrict__ d_Fimg,
		double *__restrict__ d_Fimg_nomask,
		int Y, int X,
		int do_nomask,
		double xs, double ys, int noshift)
{
	const int n = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= Y * X)
		return;
	const int i = n / X;
	const int j = n - i * X;
	const int ip = (i < X) ? i : (i - Y);
	const size_t o = (size_t)((ip < 0) ? (ip + Yf) : ip) * (size_t)Xf + (size_t)j;
	const float2 fv = d_full[o];
	const float mr_f = fv.x * inv_real_size;
	const float mi_f = fv.y * inv_real_size;
	const double sgn = (((i ^ j) & 1) != 0) ? -1.0 : 1.0;
	double ar = d_Fimg[2 * (size_t)n]     - (double)mr_f * sgn;
	double ai = d_Fimg[2 * (size_t)n + 1] - (double)mi_f * sgn;
	double br = d_Fimg_nomask[2 * (size_t)n];
	double bi = d_Fimg_nomask[2 * (size_t)n + 1];
	if (do_nomask)
	{
		br -= d_Fsum[2 * (size_t)n];
		bi -= d_Fsum[2 * (size_t)n + 1];
	}
	if (!noshift)
	{
		const int y = (i < X) ? i : (i - Y);
		double sb, ca;
		sincos(__dmul_rn(2. * I72_PI, __dadd_rn(__dmul_rn((double)j, xs), __dmul_rn((double)y, ys))), &sb, &ca);
		{
			const double ac = __dmul_rn(ca, ar), bd = __dmul_rn(sb, ai), abcd = __dmul_rn(__dadd_rn(ca, sb), __dadd_rn(ar, ai));
			ar = __dsub_rn(ac, bd);
			ai = __dsub_rn(__dsub_rn(abcd, ac), bd);
		}
		{
			const double ac = __dmul_rn(ca, br), bd = __dmul_rn(sb, bi), abcd = __dmul_rn(__dadd_rn(ca, sb), __dadd_rn(br, bi));
			br = __dsub_rn(ac, bd);
			bi = __dsub_rn(__dsub_rn(abcd, ac), bd);
		}
	}
	d_Fimg[2 * (size_t)n]            = ar;
	d_Fimg[2 * (size_t)n + 1]        = ai;
	d_Fimg_nomask[2 * (size_t)n]     = br;
	d_Fimg_nomask[2 * (size_t)n + 1] = bi;
}

// Zero-copy H7-S10 variant: updates device-resident float2 pd->fimg and pd->fimgNomask in place
// (using FP64 internal arithmetic for subtraction and phase shift, computing sincos once per pixel)
// so Multi-Body needs ZERO H2D/D2H transfers and ZERO host stream syncs across the entire E-step.
static __global__ void k_mbWindowDownSubShiftF32(
		const float2 *__restrict__ d_full,
		int Yf, int Xf, float inv_real_size,
		const double *__restrict__ d_Fsum,
		float2 *__restrict__ d_Fimg_f32,
		float2 *__restrict__ d_Fimg_nomask_f32,
		int Y, int X,
		int do_nomask,
		double xs, double ys, int noshift)
{
	const int n = blockIdx.x * blockDim.x + threadIdx.x;
	if (n >= Y * X)
		return;
	const int i = n / X;
	const int j = n - i * X;
	const int ip = (i < X) ? i : (i - Y);
	const size_t o = (size_t)((ip < 0) ? (ip + Yf) : ip) * (size_t)Xf + (size_t)j;
	const float2 fv = d_full[o];
	const float mr_f = fv.x * inv_real_size;
	const float mi_f = fv.y * inv_real_size;
	const double sgn = (((i ^ j) & 1) != 0) ? -1.0 : 1.0;
	const float2 img0 = d_Fimg_f32[n];
	const float2 nom0 = d_Fimg_nomask_f32[n];
	double ar = (double)img0.x - (double)mr_f * sgn;
	double ai = (double)img0.y - (double)mi_f * sgn;
	double br = (double)nom0.x;
	double bi = (double)nom0.y;
	if (do_nomask)
	{
		br -= d_Fsum[2 * (size_t)n];
		bi -= d_Fsum[2 * (size_t)n + 1];
	}
	if (!noshift)
	{
		const int y = (i < X) ? i : (i - Y);
		double sb, ca;
		sincos(__dmul_rn(2. * I72_PI, __dadd_rn(__dmul_rn((double)j, xs), __dmul_rn((double)y, ys))), &sb, &ca);
		{
			const double ac = __dmul_rn(ca, ar), bd = __dmul_rn(sb, ai), abcd = __dmul_rn(__dadd_rn(ca, sb), __dadd_rn(ar, ai));
			ar = __dsub_rn(ac, bd);
			ai = __dsub_rn(__dsub_rn(abcd, ac), bd);
		}
		{
			const double ac = __dmul_rn(ca, br), bd = __dmul_rn(sb, bi), abcd = __dmul_rn(__dadd_rn(ca, sb), __dadd_rn(br, bi));
			br = __dsub_rn(ac, bd);
			bi = __dsub_rn(__dsub_rn(abcd, ac), bd);
		}
	}
	d_Fimg_f32[n]        = make_float2((float)ar, (float)ai);
	d_Fimg_nomask_f32[n] = make_float2((float)br, (float)bi);
}

} // namespace i72g

#endif
