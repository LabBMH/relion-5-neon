#include "tomo_ctf_refine_gpu.h"

#ifdef _CUDA_ENABLED

#include <cuda_runtime.h>
#include <cufft.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <vector>

#include <src/ctf.h>
#include <src/error.h>
#include <src/jaz/cuda/tomo_gpu_common.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/gravis/t3Vector.h>
#include <src/jaz/gravis/t4Matrix.h>
#include <src/jaz/optics/aberrations_cache.h>
#include <src/jaz/tomography/particle_set.h>
#include <src/jaz/tomography/tomogram.h>

static_assert(sizeof(fComplex) == sizeof(cuComplex), "fComplex must match cuComplex layout");

namespace relion_tomo
{

namespace
{

constexpr double kPi = 3.14159265358979323846;

inline bool checkCudaPreflight(cudaError_t err, const char* what, bool verbose)
{
	if (err == cudaSuccess) return true;
	cudaGetLastError();
	if (verbose)
	{
		std::cerr << "WARNING: relion_tomo_refine_ctf GPU pre-flight: " << what
		          << " failed (" << cudaGetErrorString(err) << "); falling back to CPU." << std::endl;
	}
	return false;
}

inline void checkCudaFatal(cudaError_t err, const char* what)
{
	if (err != cudaSuccess)
	{
		cudaGetLastError();
		REPORT_ERROR_STR("relion_tomo_refine_ctf GPU runtime error during " << what
				<< ": " << cudaGetErrorString(err));
	}
}

inline void checkCufftFatal(cufftResult res, const char* what)
{
	if (res != CUFFT_SUCCESS)
	{
		REPORT_ERROR_STR("relion_tomo_refine_ctf GPU runtime error during " << what
				<< ": cuFFT status " << static_cast<int>(res));
	}
}

template <typename T>
inline void safeCudaFree(T*& ptr)
{
	if (ptr != nullptr)
	{
		cudaFree(ptr);
		ptr = nullptr;
	}
}

__device__ __forceinline__ double atomicAddDouble(double* addr, double val)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
	return atomicAdd(addr, val);
#else
	unsigned long long int* addr_ull = reinterpret_cast<unsigned long long int*>(addr);
	unsigned long long int old = *addr_ull;
	unsigned long long int assumed;
	do
	{
		assumed = old;
		const double updated = __longlong_as_double(assumed) + val;
		old = atomicCAS(addr_ull, assumed, __double_as_longlong(updated));
	} while (assumed != old);
	return __longlong_as_double(old);
#endif
}

struct GpuCtfSliceMeta
{
	int frame;
	int origin_x;
	int origin_y;
	int og;
	int hs; // Strictly 0 or 1 (OwnHalf)
	int hasMag;

	double posInNew_x;
	double posInNew_y;

	// Upper-left 3x2 of (proj * particleToTomo)^T (pi.z == 0.0)
	double p00, p01;
	double p10, p11;
	double p20, p21;

	// Depth-adjusted CTF parameters
	double K1, K2, K3, K4, K5;
	double Axx, Axy, Ayy;
	double dose, scale;
	double m00, m01, m10, m11;
};

// -----------------------------------------------------------------------------
// Kernel 1: Exact extractSquares + cropCircle (5px cosine taper + outside mean
// subtraction) + center-shift ((x + s/2) % s) for FFT::Both
// -----------------------------------------------------------------------------

__global__ void extractCropCenterKernel(
		const float* __restrict__ d_tomo_stack,
		int w0, int h0,
		int s,
		const GpuCtfSliceMeta* __restrict__ d_meta,
		float* __restrict__ d_rs_batch)
{
	const int k = blockIdx.x;
	const int tid = threadIdx.x;
	const GpuCtfSliceMeta m = d_meta[k];

	const int half_s = s / 2;
	const double mx = static_cast<double>(half_s);
	const double my = static_cast<double>(half_s);
	const double crop_rad = mx;
	const double falloff = 5.0; // EDGE_FALLOFF

	const size_t frame_off = static_cast<size_t>(m.frame) * static_cast<size_t>(w0) * static_cast<size_t>(h0);
	const size_t out_off = static_cast<size_t>(k) * static_cast<size_t>(s) * static_cast<size_t>(s);
	const int n_pix = s * s;

	double local_sum = 0.0;
	int local_cnt = 0;

	for (int idx = tid; idx < n_pix; idx += blockDim.x)
	{
		const int y_out = idx / s;
		const int x_out = idx - y_out * s;
		const int x_in = (x_out + half_s) % s;
		const int y_in = (y_out + half_s) % s;

		int sx = x_in + m.origin_x;
		int sy = y_in + m.origin_y;
		if (sx < 0) sx = 0;
		else if (sx >= w0) sx = w0 - 1;
		if (sy < 0) sy = 0;
		else if (sy >= h0) sy = h0 - 1;

		const float val = d_tomo_stack[frame_off + static_cast<size_t>(sy) * static_cast<size_t>(w0) + static_cast<size_t>(sx)];
		d_rs_batch[out_off + static_cast<size_t>(idx)] = val;

		const double dx = static_cast<double>(x_in) - mx;
		const double dy = static_cast<double>(y_in) - my;
		const double r = sqrt(dx * dx + dy * dy);
		if (r > crop_rad)
		{
			local_sum += static_cast<double>(val);
			local_cnt += 1;
		}
	}

	__shared__ double s_sum[256];
	__shared__ int s_cnt[256];
	s_sum[tid] = local_sum;
	s_cnt[tid] = local_cnt;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
		{
			s_sum[tid] += s_sum[tid + stride];
			s_cnt[tid] += s_cnt[tid + stride];
		}
		__syncthreads();
	}

	const double meanOutside = (s_cnt[0] > 0) ? (s_sum[0] / static_cast<double>(s_cnt[0])) : 0.0;

	for (int idx = tid; idx < n_pix; idx += blockDim.x)
	{
		const int y_out = idx / s;
		const int x_out = idx - y_out * s;
		const int x_in = (x_out + half_s) % s;
		const int y_in = (y_out + half_s) % s;

		const double dx = static_cast<double>(x_in) - mx;
		const double dy = static_cast<double>(y_in) - my;
		const double r = sqrt(dx * dx + dy * dy);

		double c;
		if (r < crop_rad - falloff) c = 1.0;
		else if (r < crop_rad) c = 0.5 - 0.5 * cos(kPi * (crop_rad - r) / falloff);
		else c = 0.0;

		const double val = static_cast<double>(d_rs_batch[out_off + static_cast<size_t>(idx)]);
		d_rs_batch[out_off + static_cast<size_t>(idx)] = static_cast<float>(c * (val - meanOutside));
	}
}

__global__ void cropCircleInplaceCenteredKernel(
		int s,
		float* __restrict__ d_rs_batch)
{
	const int k = blockIdx.x;
	const int tid = threadIdx.x;

	const int half_s = s / 2;
	const double mx = static_cast<double>(half_s);
	const double my = static_cast<double>(half_s);
	const double crop_rad = mx;
	const double falloff = 5.0; // EDGE_FALLOFF

	const size_t out_off = static_cast<size_t>(k) * static_cast<size_t>(s) * static_cast<size_t>(s);
	const int n_pix = s * s;

	double local_sum = 0.0;
	int local_cnt = 0;

	for (int idx = tid; idx < n_pix; idx += blockDim.x)
	{
		const int y_out = idx / s;
		const int x_out = idx - y_out * s;
		const int x_in = (x_out + half_s) % s;
		const int y_in = (y_out + half_s) % s;

		const double dx = static_cast<double>(x_in) - mx;
		const double dy = static_cast<double>(y_in) - my;
		const double r = sqrt(dx * dx + dy * dy);
		if (r > crop_rad)
		{
			local_sum += static_cast<double>(d_rs_batch[out_off + static_cast<size_t>(idx)]);
			local_cnt += 1;
		}
	}

	__shared__ double s_sum[256];
	__shared__ int s_cnt[256];
	s_sum[tid] = local_sum;
	s_cnt[tid] = local_cnt;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (tid < stride)
		{
			s_sum[tid] += s_sum[tid + stride];
			s_cnt[tid] += s_cnt[tid + stride];
		}
		__syncthreads();
	}

	const double meanOutside = (s_cnt[0] > 0) ? (s_sum[0] / static_cast<double>(s_cnt[0])) : 0.0;

	for (int idx = tid; idx < n_pix; idx += blockDim.x)
	{
		const int y_out = idx / s;
		const int x_out = idx - y_out * s;
		const int x_in = (x_out + half_s) % s;
		const int y_in = (y_out + half_s) % s;

		const double dx = static_cast<double>(x_in) - mx;
		const double dy = static_cast<double>(y_in) - my;
		const double r = sqrt(dx * dx + dy * dy);

		double c;
		if (r < crop_rad - falloff) c = 1.0;
		else if (r < crop_rad) c = 0.5 - 0.5 * cos(kPi * (crop_rad - r) / falloff);
		else c = 0.0;

		const double val = static_cast<double>(d_rs_batch[out_off + static_cast<size_t>(idx)]);
		d_rs_batch[out_off + static_cast<size_t>(idx)] = static_cast<float>(c * (val - meanOutside));
	}
}

// -----------------------------------------------------------------------------
// Device math helpers matching CPU bit-accurately
// -----------------------------------------------------------------------------

// Exact FFT::Both (1/s) normalization + FP64 NewStackHelper::shiftStack (centered = true)
__device__ __forceinline__ cuComplex applyFftNormAndShift(
		cuComplex raw_val,
		int x, int y,
		int s, int sh,
		double posInNew_x, double posInNew_y)
{
	const float fft_scale = static_cast<float>(s);
	const float vx = raw_val.x / fft_scale;
	const float vy = raw_val.y / fft_scale;

	const int w_shift = (sh - 1) * 2;
	const double tx = posInNew_x - static_cast<double>(w_shift / 2);
	const double ty = posInNew_y - static_cast<double>(s / 2);
	const double mx = 2.0 * kPi * tx / static_cast<double>(w_shift);
	const double my = 2.0 * kPi * ty / static_cast<double>(s);
	const double yy_s = (y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s);
	const double phi = mx * static_cast<double>(x) + my * yy_s;

	double sp, cp;
	sincos(phi, &sp, &cp);
	const float zr = static_cast<float>(cp);
	const float zi = static_cast<float>(sp);

	return make_cuComplex(zr * vx - zi * vy, zr * vy + zi * vx);
}

// Exact Interpolation::linearXYZ_FftwHalf_complex (including x <= 0 Hermitian conjugate
// and exact index clamping / wrapping order).
__device__ __forceinline__ cuComplex sampleRefHalfFftwTrilinear(
		const cuComplex* __restrict__ ref_vol,
		int sh, int s,
		double xSgn, double ySgn, double zSgn)
{
	double xd, yd, zd;
	bool conj;

	if (xSgn > 0.0)
	{
		xd = xSgn;
		yd = ySgn;
		zd = zSgn;
		conj = false;
	}
	else
	{
		xd = -xSgn;
		yd = -ySgn;
		zd = -zSgn;
		conj = true;
	}

	if (yd < 0.0) yd += static_cast<double>(s);
	if (zd < 0.0) zd += static_cast<double>(s);

	int x0 = static_cast<int>(xd);
	int y0 = static_cast<int>(yd);
	int z0 = static_cast<int>(zd);

	const double xf = xd - static_cast<double>(x0);
	const double yf = yd - static_cast<double>(y0);
	const double zf = zd - static_cast<double>(z0);

	if (x0 < 0) x0 = 0;
	else if (x0 >= sh) x0 = sh - 1;

	int x1 = x0 + 1;
	if (x1 >= sh) x1 = (sh >= 2) ? (sh - 2) : 0;

	if (y0 < 0) y0 = 0;
	else if (y0 >= s) y0 = s - 1;
	const int y1 = (y0 + 1) % s;

	if (z0 < 0) z0 = 0;
	else if (z0 >= s) z0 = s - 1;
	const int z1 = (z0 + 1) % s;

	const size_t plane = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t off_z0 = static_cast<size_t>(z0) * plane;
	const size_t off_z1 = static_cast<size_t>(z1) * plane;
	const size_t row_y0 = static_cast<size_t>(y0) * static_cast<size_t>(sh);
	const size_t row_y1 = static_cast<size_t>(y1) * static_cast<size_t>(sh);

	const cuComplex c000 = ref_vol[off_z0 + row_y0 + static_cast<size_t>(x0)];
	const cuComplex c100 = ref_vol[off_z0 + row_y0 + static_cast<size_t>(x1)];
	const cuComplex c010 = ref_vol[off_z0 + row_y1 + static_cast<size_t>(x0)];
	const cuComplex c110 = ref_vol[off_z0 + row_y1 + static_cast<size_t>(x1)];
	const cuComplex c001 = ref_vol[off_z1 + row_y0 + static_cast<size_t>(x0)];
	const cuComplex c101 = ref_vol[off_z1 + row_y0 + static_cast<size_t>(x1)];
	const cuComplex c011 = ref_vol[off_z1 + row_y1 + static_cast<size_t>(x0)];
	const cuComplex c111 = ref_vol[off_z1 + row_y1 + static_cast<size_t>(x1)];

	const double ox = 1.0 - xf;
	const double oy = 1.0 - yf;
	const double oz = 1.0 - zf;

	const double vx00_r = ox * static_cast<double>(c000.x) + xf * static_cast<double>(c100.x);
	const double vx00_i = ox * static_cast<double>(c000.y) + xf * static_cast<double>(c100.y);
	const double vx10_r = ox * static_cast<double>(c010.x) + xf * static_cast<double>(c110.x);
	const double vx10_i = ox * static_cast<double>(c010.y) + xf * static_cast<double>(c110.y);
	const double vx01_r = ox * static_cast<double>(c001.x) + xf * static_cast<double>(c101.x);
	const double vx01_i = ox * static_cast<double>(c001.y) + xf * static_cast<double>(c101.y);
	const double vx11_r = ox * static_cast<double>(c011.x) + xf * static_cast<double>(c111.x);
	const double vx11_i = ox * static_cast<double>(c011.y) + xf * static_cast<double>(c111.y);

	const double vxy0_r = oy * vx00_r + yf * vx10_r;
	const double vxy0_i = oy * vx00_i + yf * vx10_i;
	const double vxy1_r = oy * vx01_r + yf * vx11_r;
	const double vxy1_i = oy * vx01_i + yf * vx11_i;

	const float re = static_cast<float>(oz * vxy0_r + zf * vxy1_r);
	const float im = static_cast<float>(oz * vxy0_i + zf * vxy1_i);

	return make_cuComplex(re, conj ? -im : im);
}

// Exact CTF::getLowOrderGamma (with optional magnification matrix)
__device__ __forceinline__ double computeLowOrderGamma(
		const GpuCtfSliceMeta& m,
		double x_ang, double y_ang)
{
	double xx = x_ang;
	double yy = y_ang;
	if (m.hasMag)
	{
		const double xd = m.m00 * xx + m.m01 * yy;
		const double yd = m.m10 * xx + m.m11 * yy;
		xx = xd;
		yy = yd;
	}
	const double u2 = xx * xx + yy * yy;
	const double u4 = u2 * u2;
	return m.K1 * (m.Axx * xx * xx + 2.0 * m.Axy * xx * yy + m.Ayy * yy * yy)
	     + m.K2 * u4 - m.K5 - m.K3;
}

// Exact CTF::draw with CtfUnscaled (scale = 1.0, do_damping = true)
__device__ __forceinline__ float computeCtfUnscaled(
		const GpuCtfSliceMeta& m,
		double x_ang, double y_ang,
		double gamma_off)
{
	double xx = x_ang;
	double yy = y_ang;
	if (m.hasMag)
	{
		const double xd = m.m00 * xx + m.m01 * yy;
		const double yd = m.m10 * xx + m.m11 * yy;
		xx = xd;
		yy = yd;
	}
	const double u2 = xx * xx + yy * yy;
	const double u4 = u2 * u2;
	const double gamma = m.K1 * (m.Axx * xx * xx + 2.0 * m.Axy * xx * yy + m.Ayy * yy * yy)
	                   + m.K2 * u4 - m.K5 - m.K3 + gamma_off;
	double retval = -sin(gamma);
	if (m.dose >= 0.0)
	{
		if (u2 > 0.0)
		{
			const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
			retval *= exp(-0.5 * m.dose / d0);
		}
	}
	else if (m.K4 != 0.0)
	{
		retval *= exp(m.K4 * u2);
	}
	if (fabs(retval) < 1e-8)
	{
		retval = ((retval >= 0.0) ? 1.0 : -1.0) * 1e-8;
	}
	return static_cast<float>(retval);
}

// -----------------------------------------------------------------------------
// Fused Kernel 2 + 3A (refineDefocus):
// FP64 phase shift + OwnHalf 3D trilinear forward projection + dose modulation +
// DC zeroing + FP64 EvenData accumulation into per-frame SoA buffers.
// Slices in d_meta[0..batch_n-1] are sorted by frame for minimal atomic traffic.
// -----------------------------------------------------------------------------

__global__ void accumDefocusKernel(
		const cuComplex* __restrict__ d_fs_raw_batch,
		const cuComplex* __restrict__ d_ref0,
		const cuComplex* __restrict__ d_ref1,
		const GpuCtfSliceMeta* __restrict__ d_meta,
		const float* __restrict__ d_doseWeights,
		const float* __restrict__ d_freqWeights,
		const int* __restrict__ d_xRanges,
		const double* __restrict__ d_symmetrical,
		const cuComplex* __restrict__ d_phaseShift,
		int s, int sh, int fc,
		int batch_n,
		double pix2ang,
		double* __restrict__ d_even_soa)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= sh || y >= s) return;
	// DC (0,0) is explicitly zeroed for both observation and prediction in refineDefocus
	if (x == 0 && y == 0) return;

	const int z_chunks = gridDim.z;
	const int cz = blockIdx.z;
	const int k_begin = (batch_n * cz) / z_chunks;
	const int k_end = (batch_n * (cz + 1)) / z_chunks;
	if (k_begin >= k_end) return;

	const double xd_in = static_cast<double>(x);
	const double yd_in = (y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s);
	const double x_ang = pix2ang * xd_in;
	const double y_ang = pix2ang * yd_in;

	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t total_even_plane = static_cast<size_t>(fc) * plane_sz;
	const size_t xy_off = static_cast<size_t>(y) * static_cast<size_t>(sh) + static_cast<size_t>(x);

	double* __restrict__ d_Axx = d_even_soa;
	double* __restrict__ d_Axy = d_even_soa + total_even_plane;
	double* __restrict__ d_Ayy = d_even_soa + 2 * total_even_plane;
	double* __restrict__ d_bx  = d_even_soa + 3 * total_even_plane;
	double* __restrict__ d_by  = d_even_soa + 4 * total_even_plane;

	int cur_f = -1;
	int cur_xMax = 0;
	float cur_dose = 0.0f;
	double cur_wg = 0.0;

	double rAxx = 0.0, rAxy = 0.0, rAyy = 0.0, rbx = 0.0, rby = 0.0;
	bool has_accum = false;

	for (int k = k_begin; k < k_end; k++)
	{
		const int f = d_meta[k].frame;
		if (f != cur_f)
		{
			if (has_accum && cur_f >= 0)
			{
				const size_t out_idx = static_cast<size_t>(cur_f) * plane_sz + xy_off;
				atomicAddDouble(&d_Axx[out_idx], rAxx);
				atomicAddDouble(&d_Axy[out_idx], rAxy);
				atomicAddDouble(&d_Ayy[out_idx], rAyy);
				atomicAddDouble(&d_bx[out_idx],  rbx);
				atomicAddDouble(&d_by[out_idx],  rby);
				rAxx = rAxy = rAyy = rbx = rby = 0.0;
				has_accum = false;
			}
			cur_f = f;
			cur_xMax = d_xRanges[static_cast<size_t>(f) * static_cast<size_t>(s) + static_cast<size_t>(y)];
			if (x < cur_xMax)
			{
				const size_t pix_off = static_cast<size_t>(f) * plane_sz + xy_off;
				cur_dose = d_doseWeights[pix_off];
				cur_wg = static_cast<double>(d_freqWeights[pix_off]);
			}
		}

		if (x >= cur_xMax) continue;

		const GpuCtfSliceMeta m = d_meta[k];
		const cuComplex raw = d_fs_raw_batch[static_cast<size_t>(k) * plane_sz + xy_off];
		cuComplex zobs = applyFftNormAndShift(raw, x, y, s, sh, m.posInNew_x, m.posInNew_y);

		// Gold-standard OwnHalf isolation: strictly read ONLY d_ref[m.hs]
		const cuComplex* ref_vol = (m.hs == 0) ? d_ref0 : d_ref1;
		const double pwx = m.p00 * xd_in + m.p01 * yd_in;
		const double pwy = m.p10 * xd_in + m.p11 * yd_in;
		const double pwz = m.p20 * xd_in + m.p21 * yd_in;
		cuComplex prd = sampleRefHalfFftwTrilinear(ref_vol, sh, s, pwx, pwy, pwz);
		prd.x *= cur_dose;
		prd.y *= cur_dose;

		const float prdScale = static_cast<float>(-1.0 * m.scale);
		const cuComplex zprd = make_cuComplex(prdScale * prd.x, prdScale * prd.y);

		double gamma = computeLowOrderGamma(m, x_ang, y_ang);
		if (d_symmetrical != nullptr)
		{
			gamma += d_symmetrical[static_cast<size_t>(m.og) * plane_sz + xy_off];
		}

		double sg, cg;
		sincos(gamma, &sg, &cg);

		if (d_phaseShift != nullptr)
		{
			const cuComplex r = d_phaseShift[static_cast<size_t>(m.og) * plane_sz + xy_off];
			const float zr = zobs.x * r.x + zobs.y * r.y;
			const float zi = zobs.y * r.x - zobs.x * r.y;
			zobs.x = zr;
			zobs.y = zi;
		}

		const double zobs_r = static_cast<double>(zobs.x);
		const double zobs_i = static_cast<double>(zobs.y);
		const double zprd_r = static_cast<double>(zprd.x);
		const double zprd_i = static_cast<double>(zprd.y);

		const double zz = zobs_r * zprd_r + zobs_i * zprd_i;
		const double nr = zprd_r * zprd_r + zprd_i * zprd_i;

		rAxx += cur_wg * nr * sg * sg;
		rAxy += cur_wg * nr * cg * sg;
		rAyy += cur_wg * nr * cg * cg;
		rbx  -= cur_wg * zz * sg;
		rby  -= cur_wg * zz * cg;
		has_accum = true;
	}

	if (has_accum && cur_f >= 0)
	{
		const size_t out_idx = static_cast<size_t>(cur_f) * plane_sz + xy_off;
		atomicAddDouble(&d_Axx[out_idx], rAxx);
		atomicAddDouble(&d_Axy[out_idx], rAxy);
		atomicAddDouble(&d_Ayy[out_idx], rAyy);
		atomicAddDouble(&d_bx[out_idx],  rbx);
		atomicAddDouble(&d_by[out_idx],  rby);
	}
}

// -----------------------------------------------------------------------------
// Fused Kernel 2 + 3B (updateScale):
// FP64 phase shift + OwnHalf 3D trilinear forward projection + unscaled
// AmplitudeModulated CTF (with symmetrical aberrations, NO phaseShift, matching
// Prediction::AmplitudeModulated & Prediction::CtfUnscaled) + doseWeights +
// freqWeights, reduced per slice over ri < sh (DC included) into per-frame FP64 sums.
// -----------------------------------------------------------------------------

__global__ void accumScaleKernel(
		const cuComplex* __restrict__ d_fs_raw_batch,
		const cuComplex* __restrict__ d_ref0,
		const cuComplex* __restrict__ d_ref1,
		const GpuCtfSliceMeta* __restrict__ d_meta,
		const float* __restrict__ d_doseWeights,
		const float* __restrict__ d_freqWeights,
		const double* __restrict__ d_symmetrical,
		int s, int sh,
		double pix2ang,
		double* __restrict__ d_sum_prdObs,
		double* __restrict__ d_sum_prdSqr)
{
	const int k = blockIdx.x;
	const int blk_y = blockIdx.y;
	const int n_blk_y = gridDim.y;
	const int tid = threadIdx.x;

	const GpuCtfSliceMeta m = d_meta[k];
	const cuComplex* ref_vol = (m.hs == 0) ? d_ref0 : d_ref1;

	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t slice_off = static_cast<size_t>(k) * plane_sz;
	const size_t frame_off = static_cast<size_t>(m.frame) * plane_sz;
	const size_t og_off = static_cast<size_t>(m.og) * plane_sz;
	const int n_pix = s * sh;
	const int stride = n_blk_y * blockDim.x;

	double local_obs = 0.0;
	double local_sqr = 0.0;

	for (int idx = blk_y * blockDim.x + tid; idx < n_pix; idx += stride)
	{
		const int y = idx / sh;
		const int x = idx - y * sh;

		const double xx = static_cast<double>(x);
		const double yy_s = (y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s);
		const double r = sqrt(xx * xx + yy_s * yy_s);
		if (static_cast<int>(r) >= sh) continue;

		const cuComplex raw = d_fs_raw_batch[slice_off + static_cast<size_t>(idx)];
		const cuComplex zobs = applyFftNormAndShift(raw, x, y, s, sh, m.posInNew_x, m.posInNew_y);

		// obs = -observation(x, y)
		const double obs_r = -static_cast<double>(zobs.x);
		const double obs_i = -static_cast<double>(zobs.y);

		// ForwardProjection::forwardProject (OwnHalf)
		const double pwx = m.p00 * xx + m.p01 * yy_s;
		const double pwy = m.p10 * xx + m.p11 * yy_s;
		const double pwz = m.p20 * xx + m.p21 * yy_s;
		cuComplex prd = sampleRefHalfFftwTrilinear(ref_vol, sh, s, pwx, pwy, pwz);

		const double gamma_off = (d_symmetrical != nullptr) ? d_symmetrical[og_off + static_cast<size_t>(idx)] : 0.0;
		const float ctf_val = computeCtfUnscaled(m, xx * pix2ang, yy_s * pix2ang, gamma_off);
		const float dw = d_doseWeights[frame_off + static_cast<size_t>(idx)];

		const float prd_r_f = (prd.x * ctf_val) * dw;
		const float prd_i_f = (prd.y * ctf_val) * dw;
		const double prd_r = static_cast<double>(prd_r_f);
		const double prd_i = static_cast<double>(prd_i_f);

		const double fw = static_cast<double>(d_freqWeights[frame_off + static_cast<size_t>(idx)]);
		local_obs += fw * (prd_r * obs_r + prd_i * obs_i);
		local_sqr += fw * (prd_r * prd_r + prd_i * prd_i);
	}

	__shared__ double s_obs[256];
	__shared__ double s_sqr[256];
	s_obs[tid] = local_obs;
	s_sqr[tid] = local_sqr;
	__syncthreads();

	for (int st = 128; st > 0; st >>= 1)
	{
		if (tid < st)
		{
			s_obs[tid] += s_obs[tid + st];
			s_sqr[tid] += s_sqr[tid + st];
		}
		__syncthreads();
	}

	if (tid == 0)
	{
		atomicAddDouble(&d_sum_prdObs[m.frame], s_obs[0]);
		atomicAddDouble(&d_sum_prdSqr[m.frame], s_sqr[0]);
	}
}

// -----------------------------------------------------------------------------
// Fused Kernel 2 + 3C (updateAberrations):
// FP64 phase shift + OwnHalf 3D trilinear forward projection + dose modulation +
// DC zeroing + FP64 EvenData & OddData accumulation per optics group.
// Slices in d_meta[0..batch_n-1] are sorted by (og, frame) for minimal atomics.
// -----------------------------------------------------------------------------

__global__ void accumAberrationsKernel(
		const cuComplex* __restrict__ d_fs_raw_batch,
		const cuComplex* __restrict__ d_ref0,
		const cuComplex* __restrict__ d_ref1,
		const GpuCtfSliceMeta* __restrict__ d_meta,
		const float* __restrict__ d_doseWeights,
		const float* __restrict__ d_freqWeights,
		const int* __restrict__ d_xRanges,
		const double* __restrict__ d_symmetrical,
		const cuComplex* __restrict__ d_phaseShift,
		int s, int sh, int gc,
		int batch_n,
		double pix2ang,
		double* __restrict__ d_aberr_soa)
{
	const int x = blockIdx.x * blockDim.x + threadIdx.x;
	const int y = blockIdx.y * blockDim.y + threadIdx.y;
	if (x >= sh || y >= s) return;
	// DC (0,0) is explicitly zeroed in AberrationFit::considerParticle
	if (x == 0 && y == 0) return;

	const int z_chunks = gridDim.z;
	const int cz = blockIdx.z;
	const int k_begin = (batch_n * cz) / z_chunks;
	const int k_end = (batch_n * (cz + 1)) / z_chunks;
	if (k_begin >= k_end) return;

	const double xd_in = static_cast<double>(x);
	const double yd_in = (y < s / 2) ? static_cast<double>(y) : static_cast<double>(y - s);
	const double x_ang = pix2ang * xd_in;
	const double y_ang = pix2ang * yd_in;

	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t total_g_plane = static_cast<size_t>(gc) * plane_sz;
	const size_t xy_off = static_cast<size_t>(y) * static_cast<size_t>(sh) + static_cast<size_t>(x);

	// 8 planes: Axx, Axy, Ayy, bx, by, a, b_real, b_imag
	double* __restrict__ d_Axx = d_aberr_soa;
	double* __restrict__ d_Axy = d_aberr_soa + total_g_plane;
	double* __restrict__ d_Ayy = d_aberr_soa + 2 * total_g_plane;
	double* __restrict__ d_bx  = d_aberr_soa + 3 * total_g_plane;
	double* __restrict__ d_by  = d_aberr_soa + 4 * total_g_plane;
	double* __restrict__ d_oa  = d_aberr_soa + 5 * total_g_plane;
	double* __restrict__ d_obr = d_aberr_soa + 6 * total_g_plane;
	double* __restrict__ d_obi = d_aberr_soa + 7 * total_g_plane;

	int cur_og = -1;
	double cur_sym = 0.0;
	cuComplex cur_phase = make_cuComplex(1.0f, 0.0f);

	int cur_f = -1;
	int cur_xMax = 0;
	float cur_dose = 0.0f;
	double cur_wg = 0.0;

	double rAxx = 0.0, rAxy = 0.0, rAyy = 0.0, rbx = 0.0, rby = 0.0;
	double roa = 0.0, robr = 0.0, robi = 0.0;
	bool has_accum = false;

	for (int k = k_begin; k < k_end; k++)
	{
		const int og = d_meta[k].og;
		const int f = d_meta[k].frame;

		if (og != cur_og)
		{
			if (has_accum && cur_og >= 0)
			{
				const size_t out_idx = static_cast<size_t>(cur_og) * plane_sz + xy_off;
				atomicAddDouble(&d_Axx[out_idx], rAxx);
				atomicAddDouble(&d_Axy[out_idx], rAxy);
				atomicAddDouble(&d_Ayy[out_idx], rAyy);
				atomicAddDouble(&d_bx[out_idx],  rbx);
				atomicAddDouble(&d_by[out_idx],  rby);
				atomicAddDouble(&d_oa[out_idx],  roa);
				atomicAddDouble(&d_obr[out_idx], robr);
				atomicAddDouble(&d_obi[out_idx], robi);
				rAxx = rAxy = rAyy = rbx = rby = 0.0;
				roa = robr = robi = 0.0;
				has_accum = false;
			}
			cur_og = og;
			if (d_symmetrical != nullptr)
			{
				cur_sym = d_symmetrical[static_cast<size_t>(og) * plane_sz + xy_off];
			}
			if (d_phaseShift != nullptr)
			{
				cur_phase = d_phaseShift[static_cast<size_t>(og) * plane_sz + xy_off];
			}
		}

		if (f != cur_f)
		{
			cur_f = f;
			cur_xMax = d_xRanges[static_cast<size_t>(f) * static_cast<size_t>(s) + static_cast<size_t>(y)];
			if (x < cur_xMax)
			{
				const size_t pix_off = static_cast<size_t>(f) * plane_sz + xy_off;
				cur_dose = d_doseWeights[pix_off];
				cur_wg = static_cast<double>(d_freqWeights[pix_off]);
			}
		}

		if (x >= cur_xMax) continue;

		const GpuCtfSliceMeta m = d_meta[k];
		const cuComplex raw = d_fs_raw_batch[static_cast<size_t>(k) * plane_sz + xy_off];
		cuComplex zobs = applyFftNormAndShift(raw, x, y, s, sh, m.posInNew_x, m.posInNew_y);

		// Gold-standard OwnHalf isolation: strictly read ONLY d_ref[m.hs]
		const cuComplex* ref_vol = (m.hs == 0) ? d_ref0 : d_ref1;
		const double pwx = m.p00 * xd_in + m.p01 * yd_in;
		const double pwy = m.p10 * xd_in + m.p11 * yd_in;
		const double pwz = m.p20 * xd_in + m.p21 * yd_in;
		cuComplex prd = sampleRefHalfFftwTrilinear(ref_vol, sh, s, pwx, pwy, pwz);
		prd.x *= cur_dose;
		prd.y *= cur_dose;

		const float prdScale = static_cast<float>(-1.0 * m.scale);
		const cuComplex zprd = make_cuComplex(prdScale * prd.x, prdScale * prd.y);

		double gamma = computeLowOrderGamma(m, x_ang, y_ang);
		if (d_symmetrical != nullptr)
		{
			gamma += cur_sym;
		}

		double sg, cg;
		sincos(gamma, &sg, &cg);
		const double c = -sg;

		if (d_phaseShift != nullptr)
		{
			const float zr = zobs.x * cur_phase.x + zobs.y * cur_phase.y;
			const float zi = zobs.y * cur_phase.x - zobs.x * cur_phase.y;
			zobs.x = zr;
			zobs.y = zi;
		}

		const double zobs_r = static_cast<double>(zobs.x);
		const double zobs_i = static_cast<double>(zobs.y);
		const double zprd_r = static_cast<double>(zprd.x);
		const double zprd_i = static_cast<double>(zprd.y);

		const double zz = zobs_r * zprd_r + zobs_i * zprd_i;
		const double zq = zobs_i * zprd_r - zobs_r * zprd_i;
		const double nr = zprd_r * zprd_r + zprd_i * zprd_i;

		rAxx += cur_wg * nr * sg * sg;
		rAxy += cur_wg * nr * cg * sg;
		rAyy += cur_wg * nr * cg * cg;
		rbx  -= cur_wg * zz * sg;
		rby  -= cur_wg * zz * cg;

		roa  += cur_wg * c * c * nr;
		robr += cur_wg * c * zz;
		robi += cur_wg * c * zq;
		has_accum = true;
	}

	if (has_accum && cur_og >= 0)
	{
		const size_t out_idx = static_cast<size_t>(cur_og) * plane_sz + xy_off;
		atomicAddDouble(&d_Axx[out_idx], rAxx);
		atomicAddDouble(&d_Axy[out_idx], rAxy);
		atomicAddDouble(&d_Ayy[out_idx], rAyy);
		atomicAddDouble(&d_bx[out_idx],  rbx);
		atomicAddDouble(&d_by[out_idx],  rby);
		atomicAddDouble(&d_oa[out_idx],  roa);
		atomicAddDouble(&d_obr[out_idx], robr);
		atomicAddDouble(&d_obi[out_idx], robi);
	}
}

// RAII guard for per-stage device allocations and cuFFT plan
struct StageGpuBuffers
{
	GpuCtfSliceMeta* d_meta = nullptr;
	float* d_rs_batch = nullptr;
	cuComplex* d_fs_raw_batch = nullptr;
	double* d_accum = nullptr;
	cufftHandle fft_plan = 0;
	bool has_plan = false;
	int batch_cap = 0;

	~StageGpuBuffers()
	{
		release();
	}

	void release()
	{
		if (has_plan)
		{
			cufftDestroy(fft_plan);
			has_plan = false;
		}
		safeCudaFree(d_accum);
		safeCudaFree(d_fs_raw_batch);
		safeCudaFree(d_rs_batch);
		safeCudaFree(d_meta);
		batch_cap = 0;
	}

	// Pre-flight allocation + cuFFT plan creation BEFORE any accumulation begins.
	// Returns false cleanly on insufficient VRAM or allocation/plan failure.
	bool allocatePreflight(
			int s, int sh,
			int total_slices,
			size_t accum_doubles,
			bool verbose)
	{
		release();

		const size_t accum_bytes = accum_doubles * sizeof(double);
		const size_t per_slice_bytes =
				static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float)
				+ static_cast<size_t>(s) * static_cast<size_t>(sh) * sizeof(cuComplex)
				+ sizeof(GpuCtfSliceMeta);
		// Conservative 2x factor for cuFFT workspace alongside RS+FS batch buffers
		const size_t per_slice_with_fft = per_slice_bytes + 2 * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float);

		const size_t free_vram = queryFreeVramBytes();
		const size_t budget_bytes = static_cast<size_t>(static_cast<double>(free_vram) * 0.72);
		if (free_vram == 0 || accum_bytes + per_slice_with_fft > budget_bytes)
		{
			if (verbose)
			{
				std::cerr << "WARNING: relion_tomo_refine_ctf GPU pre-flight: insufficient free VRAM ("
				          << (free_vram / (1024ULL * 1024ULL)) << " MiB free); falling back to CPU." << std::endl;
			}
			return false;
		}

		const size_t batch_budget = budget_bytes - accum_bytes;
		int B = static_cast<int>(batch_budget / per_slice_with_fft);
		if (B > 1024) B = 1024;
		if (B > total_slices) B = total_slices;
		if (B < 1) B = 1;

		// Allocate and zero the stage accumulator first
		if (accum_bytes > 0)
		{
			if (!checkCudaPreflight(cudaMalloc(&d_accum, accum_bytes), "cudaMalloc(d_accum)", verbose) ||
			    !checkCudaPreflight(cudaMemset(d_accum, 0, accum_bytes), "cudaMemset(d_accum)", verbose))
			{
				release();
				return false;
			}
		}

		// Try allocating batch buffers and 2D R2C cuFFT plan, shrinking B if needed
		while (B >= 1)
		{
			const size_t meta_bytes = static_cast<size_t>(B) * sizeof(GpuCtfSliceMeta);
			const size_t rs_bytes = static_cast<size_t>(B) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float);
			const size_t fs_bytes = static_cast<size_t>(B) * static_cast<size_t>(s) * static_cast<size_t>(sh) * sizeof(cuComplex);

			bool ok = (cudaMalloc(&d_meta, meta_bytes) == cudaSuccess)
			       && (cudaMalloc(&d_rs_batch, rs_bytes) == cudaSuccess)
			       && (cudaMalloc(&d_fs_raw_batch, fs_bytes) == cudaSuccess)
			       && (cudaMemset(d_rs_batch, 0, rs_bytes) == cudaSuccess);

			if (ok)
			{
				int n_dims[2] = {s, s};
				int inembed[2] = {s, s};
				int onembed[2] = {s, sh};
				if (cufftPlanMany(
						&fft_plan, 2, n_dims,
						inembed, 1, s * s,
						onembed, 1, s * sh,
						CUFFT_R2C, B) == CUFFT_SUCCESS)
				{
					has_plan = true;
					batch_cap = B;
					return true;
				}
			}

			// Clean up batch buffers and halve B
			cudaGetLastError();
			if (has_plan) { cufftDestroy(fft_plan); has_plan = false; }
			safeCudaFree(d_fs_raw_batch);
			safeCudaFree(d_rs_batch);
			safeCudaFree(d_meta);

			if (B == 1) break;
			B /= 2;
		}

		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_refine_ctf GPU pre-flight: unable to allocate batch buffers / cuFFT plan; falling back to CPU." << std::endl;
		}
		release();
		return false;
	}
};

// Build host slice metadata list for all visible (particle, frame) pairs in [f0, f1].
void buildHostSlices(
		const Tomogram& tomogram,
		const ParticleSet& particleSet,
		const std::vector<ParticleIndex>& tomoParticles,
		int s,
		int gc,
		int f0, int f1,
		int cpu_threads,
		bool sort_by_og_then_frame,
		std::vector<GpuCtfSliceMeta>& out_slices)
{
	out_slices.clear();
	const int fc = tomogram.frameCount;
	const int pc = static_cast<int>(tomoParticles.size());
	const int f0_clamped = std::max(0, f0);
	const int f1_clamped = std::min(f1, fc - 1);
	if (pc <= 0 || fc <= 0 || f0_clamped > f1_clamped) return;
	f0 = f0_clamped;
	f1 = f1_clamped;

	std::vector<std::vector<GpuCtfSliceMeta>> per_part(pc);
	int bad_hs = -1;
	int bad_og = -1;

	const int use_threads = std::max(1, cpu_threads);

	#pragma omp parallel for num_threads(use_threads) schedule(static)
	for (int p = 0; p < pc; p++)
	{
		const ParticleIndex part_id = tomoParticles[p];
		const int og = particleSet.getOpticsGroup(part_id);
		const int hs = particleSet.getHalfSet(part_id);
		if (hs != 0 && hs != 1)
		{
			#pragma omp critical(tomo_ctf_gpu_err)
			{
				if (bad_hs == -1) bad_hs = hs;
			}
			continue;
		}
		if (og < 0 || og >= gc)
		{
			#pragma omp critical(tomo_ctf_gpu_err)
			{
				if (bad_og == -1) bad_og = og;
			}
			continue;
		}

		const std::vector<gravis::d3Vector> traj = particleSet.getTrajectoryInPixels(
				part_id, fc, tomogram.centre, tomogram.optics.pixelSize);
		const std::vector<bool> vis = tomogram.determineVisiblity(traj, s / 2.0);
		const gravis::d3Vector partPos = particleSet.getPosition(part_id, tomogram.centre, true);
		const gravis::d4Matrix particleToTomo = particleSet.getMatrix4x4(part_id, tomogram.centre, s, s, s);

		auto& vec = per_part[p];
		vec.reserve(static_cast<size_t>(f1 - f0 + 1));

		for (int f = f0; f <= f1; f++)
		{
			if (!vis[f]) continue;

			const gravis::d2Vector center2D = tomogram.projectPoint(traj[f], f);
			const int origin_x = static_cast<int>(std::round(center2D.x)) - s / 2;
			const int origin_y = static_cast<int>(std::round(center2D.y)) - s / 2;

			const gravis::d4Matrix projPart = tomogram.projectionMatrices[f] * particleToTomo;
			const CTF ctf = tomogram.getCtf(f, partPos);

			bool hasMag = false;
			RFLOAT m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
			ctf.getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);

			GpuCtfSliceMeta m;
			m.frame = f;
			m.origin_x = origin_x;
			m.origin_y = origin_y;
			m.og = og;
			m.hs = hs;
			m.hasMag = hasMag ? 1 : 0;

			m.posInNew_x = center2D.x - static_cast<double>(origin_x);
			m.posInNew_y = center2D.y - static_cast<double>(origin_y);

			m.p00 = projPart(0, 0); m.p01 = projPart(1, 0);
			m.p10 = projPart(0, 1); m.p11 = projPart(1, 1);
			m.p20 = projPart(0, 2); m.p21 = projPart(1, 2);

			m.K1 = ctf.getK1();
			m.K2 = ctf.getK2();
			m.K3 = ctf.getK3();
			m.K4 = ctf.getK4();
			m.K5 = ctf.getK5();
			m.Axx = ctf.getAxx();
			m.Axy = ctf.getAxy();
			m.Ayy = ctf.getAyy();
			m.dose = ctf.dose;
			m.scale = ctf.scale;
			m.m00 = m00; m.m01 = m01;
			m.m10 = m10; m.m11 = m11;

			vec.push_back(m);
		}
	}

	if (bad_hs != -1)
	{
		REPORT_ERROR_STR("relion_tomo_refine_ctf GPU: invalid particle half-set index " << bad_hs
				<< " (expected 0 or 1 for gold-standard OwnHalf isolation).");
	}
	if (bad_og != -1)
	{
		REPORT_ERROR_STR("relion_tomo_refine_ctf GPU: invalid optics group index " << bad_og
				<< " (expected 0.." << (gc - 1) << ").");
	}

	size_t total = 0;
	for (int p = 0; p < pc; p++) total += per_part[p].size();
	out_slices.reserve(total);
	for (int p = 0; p < pc; p++)
	{
		out_slices.insert(out_slices.end(), per_part[p].begin(), per_part[p].end());
	}

	if (sort_by_og_then_frame)
	{
		std::stable_sort(out_slices.begin(), out_slices.end(),
				[](const GpuCtfSliceMeta& a, const GpuCtfSliceMeta& b) {
					if (a.og != b.og) return a.og < b.og;
					return a.frame < b.frame;
				});
	}
	else
	{
		std::stable_sort(out_slices.begin(), out_slices.end(),
				[](const GpuCtfSliceMeta& a, const GpuCtfSliceMeta& b) {
					return a.frame < b.frame;
				});
	}
}

// Host-side extraction of center-shifted squares for VRAM-constrained streaming mode
void extractBatchSquaresOnHost(
		const RawImage<float>& stack,
		int s,
		const GpuCtfSliceMeta* batch_meta,
		int batch_n,
		int cpu_threads,
		std::vector<float>& h_rs_batch)
{
	const int w0 = stack.xdim;
	const int h0 = stack.ydim;
	const int half_s = s / 2;
	const size_t slice_elems = static_cast<size_t>(s) * static_cast<size_t>(s);
	const size_t needed = static_cast<size_t>(batch_n) * slice_elems;
	if (h_rs_batch.size() < needed) h_rs_batch.resize(needed);

	const float* stack_ptr = stack.getData();
	const int use_threads = std::max(1, cpu_threads);

	#pragma omp parallel for num_threads(use_threads) schedule(static)
	for (int k = 0; k < batch_n; k++)
	{
		const GpuCtfSliceMeta& m = batch_meta[k];
		const float* frame_ptr = stack_ptr + static_cast<size_t>(m.frame) * static_cast<size_t>(w0) * static_cast<size_t>(h0);
		float* dst = h_rs_batch.data() + static_cast<size_t>(k) * slice_elems;

		for (int y_out = 0; y_out < s; y_out++)
		{
			const int y_in = (y_out + half_s) % s;
			int sy = y_in + m.origin_y;
			if (sy < 0) sy = 0;
			else if (sy >= h0) sy = h0 - 1;
			const float* src_row = frame_ptr + static_cast<size_t>(sy) * static_cast<size_t>(w0);
			float* dst_row = dst + static_cast<size_t>(y_out) * static_cast<size_t>(s);

			for (int x_out = 0; x_out < s; x_out++)
			{
				const int x_in = (x_out + half_s) % s;
				int sx = x_in + m.origin_x;
				if (sx < 0) sx = 0;
				else if (sx >= w0) sx = w0 - 1;
				dst_row[x_out] = src_row[sx];
			}
		}
	}
}

} // anonymous namespace

struct TomoCtfRefineGpuContext::Impl
{
	bool initialized = false;
	int s = 0;
	int sh = 0;
	int gc = 0;

	// Persistent run-level buffers (gold-standard OwnHalf references + aberration caches)
	cuComplex* d_ref0 = nullptr;
	cuComplex* d_ref1 = nullptr;
	double* d_symmetrical = nullptr;
	cuComplex* d_phaseShift = nullptr;

	// Per-tomogram buffers
	bool tomo_ready = false;
	bool stack_on_gpu = false;
	int tomo_w0 = 0;
	int tomo_h0 = 0;
	int tomo_fc = 0;
	float* d_tomo_stack = nullptr;
	float* d_doseWeights = nullptr;
	float* d_freqWeights = nullptr;
	int* d_xRanges = nullptr;

	void releaseTomogram()
	{
		safeCudaFree(d_xRanges);
		safeCudaFree(d_freqWeights);
		safeCudaFree(d_doseWeights);
		safeCudaFree(d_tomo_stack);
		tomo_ready = false;
		stack_on_gpu = false;
		tomo_w0 = 0;
		tomo_h0 = 0;
		tomo_fc = 0;
	}

	void releaseAll()
	{
		releaseTomogram();
		safeCudaFree(d_phaseShift);
		safeCudaFree(d_symmetrical);
		safeCudaFree(d_ref1);
		safeCudaFree(d_ref0);
		initialized = false;
		s = 0;
		sh = 0;
		gc = 0;
	}
};

TomoCtfRefineGpuContext::TomoCtfRefineGpuContext()
: impl_(new Impl())
{
}

TomoCtfRefineGpuContext::~TomoCtfRefineGpuContext()
{
	if (impl_ != nullptr)
	{
		impl_->releaseAll();
		delete impl_;
		impl_ = nullptr;
	}
}

void TomoCtfRefineGpuContext::release()
{
	if (impl_ != nullptr)
	{
		impl_->releaseAll();
	}
}

bool TomoCtfRefineGpuContext::isInitialized() const
{
	return impl_ != nullptr && impl_->initialized;
}

bool TomoCtfRefineGpuContext::isTomogramReady() const
{
	return impl_ != nullptr && impl_->initialized && impl_->tomo_ready;
}

bool TomoCtfRefineGpuContext::isStackOnGpu() const
{
	return impl_ != nullptr && impl_->tomo_ready && impl_->stack_on_gpu;
}

bool TomoCtfRefineGpuContext::init(
		const std::vector<BufferedImage<fComplex>>& referenceFS,
		const AberrationsCache& aberrationsCache,
		int boxSize,
		int opticsGroupCount,
		bool verbose)
{
	impl_->releaseAll();

	const int s = boxSize;
	const int sh = s / 2 + 1;
	const int gc = opticsGroupCount;

	if (s <= 0 || gc <= 0 || referenceFS.size() < 2)
	{
		return false;
	}
	if (referenceFS[0].xdim != sh || referenceFS[0].ydim != s || referenceFS[0].zdim != s ||
	    referenceFS[1].xdim != sh || referenceFS[1].ydim != s || referenceFS[1].zdim != s)
	{
		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_refine_ctf GPU: referenceFS dimensions do not match boxSize=" << s
			          << "; falling back to CPU." << std::endl;
		}
		return false;
	}

	if (aberrationsCache.hasSymmetrical)
	{
		if (static_cast<int>(aberrationsCache.symmetrical.size()) < gc) return false;
		for (int g = 0; g < gc; g++)
		{
			if (aberrationsCache.symmetrical[g].xdim != sh || aberrationsCache.symmetrical[g].ydim != s)
			{
				return false;
			}
		}
	}
	if (aberrationsCache.hasAntisymmetrical)
	{
		if (static_cast<int>(aberrationsCache.phaseShift.size()) < gc) return false;
		for (int g = 0; g < gc; g++)
		{
			if (aberrationsCache.phaseShift[g].xdim != sh || aberrationsCache.phaseShift[g].ydim != s)
			{
				return false;
			}
		}
	}

	const size_t ref_elems = static_cast<size_t>(sh) * static_cast<size_t>(s) * static_cast<size_t>(s);
	const size_t ref_bytes = ref_elems * sizeof(cuComplex);
	const size_t plane_elems = static_cast<size_t>(sh) * static_cast<size_t>(s);
	const size_t sym_bytes = aberrationsCache.hasSymmetrical ? (static_cast<size_t>(gc) * plane_elems * sizeof(double)) : 0;
	const size_t anti_bytes = aberrationsCache.hasAntisymmetrical ? (static_cast<size_t>(gc) * plane_elems * sizeof(cuComplex)) : 0;
	const size_t total_persist = 2 * ref_bytes + sym_bytes + anti_bytes;

	const size_t free_vram = queryFreeVramBytes();
	if (free_vram == 0 || total_persist > static_cast<size_t>(static_cast<double>(free_vram) * 0.70))
	{
		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_refine_ctf GPU pre-flight: reference half-maps + aberration caches ("
			          << (total_persist / (1024ULL * 1024ULL)) << " MiB) exceed 70% of free VRAM ("
			          << (free_vram / (1024ULL * 1024ULL)) << " MiB); falling back to CPU." << std::endl;
		}
		return false;
	}

	// Upload BOTH half-set reference volumes strictly separately (d_ref0, d_ref1)
	if (!checkCudaPreflight(cudaMalloc(&impl_->d_ref0, ref_bytes), "cudaMalloc(d_ref0)", verbose) ||
	    !checkCudaPreflight(cudaMalloc(&impl_->d_ref1, ref_bytes), "cudaMalloc(d_ref1)", verbose) ||
	    !checkCudaPreflight(cudaMemcpy(impl_->d_ref0, referenceFS[0].data, ref_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_ref0)", verbose) ||
	    !checkCudaPreflight(cudaMemcpy(impl_->d_ref1, referenceFS[1].data, ref_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_ref1)", verbose))
	{
		impl_->releaseAll();
		return false;
	}

	if (aberrationsCache.hasSymmetrical)
	{
		if (!checkCudaPreflight(cudaMalloc(&impl_->d_symmetrical, sym_bytes), "cudaMalloc(d_symmetrical)", verbose))
		{
			impl_->releaseAll();
			return false;
		}
		for (int g = 0; g < gc; g++)
		{
			if (!checkCudaPreflight(
					cudaMemcpy(impl_->d_symmetrical + static_cast<size_t>(g) * plane_elems,
					           aberrationsCache.symmetrical[g].data,
					           plane_elems * sizeof(double),
					           cudaMemcpyHostToDevice),
					"cudaMemcpy(d_symmetrical)", verbose))
			{
				impl_->releaseAll();
				return false;
			}
		}
	}

	if (aberrationsCache.hasAntisymmetrical)
	{
		if (!checkCudaPreflight(cudaMalloc(&impl_->d_phaseShift, anti_bytes), "cudaMalloc(d_phaseShift)", verbose))
		{
			impl_->releaseAll();
			return false;
		}
		for (int g = 0; g < gc; g++)
		{
			if (!checkCudaPreflight(
					cudaMemcpy(impl_->d_phaseShift + static_cast<size_t>(g) * plane_elems,
					           aberrationsCache.phaseShift[g].data,
					           plane_elems * sizeof(cuComplex),
					           cudaMemcpyHostToDevice),
					"cudaMemcpy(d_phaseShift)", verbose))
			{
				impl_->releaseAll();
				return false;
			}
		}
	}

	impl_->s = s;
	impl_->sh = sh;
	impl_->gc = gc;
	impl_->initialized = true;
	return true;
}

bool TomoCtfRefineGpuContext::beginTomogram(
		const Tomogram& tomogram,
		const BufferedImage<float>& freqWeights,
		const BufferedImage<float>& doseWeights,
		const BufferedImage<int>& xRanges,
		bool verbose)
{
	if (!impl_->initialized) return false;
	impl_->releaseTomogram();

	const int s = impl_->s;
	const int sh = impl_->sh;
	const int fc = tomogram.frameCount;
	const int w0 = tomogram.stack.xdim;
	const int h0 = tomogram.stack.ydim;

	if (fc <= 0 || w0 <= 0 || h0 <= 0 || tomogram.stack.zdim < fc) return false;
	if (freqWeights.xdim != sh || freqWeights.ydim != s || freqWeights.zdim < fc) return false;
	if (doseWeights.xdim != sh || doseWeights.ydim != s || doseWeights.zdim < fc) return false;
	if (xRanges.xdim != s || xRanges.ydim < fc) return false;

	const size_t wf_bytes = static_cast<size_t>(fc) * static_cast<size_t>(s) * static_cast<size_t>(sh) * sizeof(float);
	const size_t xr_bytes = static_cast<size_t>(fc) * static_cast<size_t>(s) * sizeof(int);
	const size_t aux_bytes = 2 * wf_bytes + xr_bytes;

	const size_t free_before = queryFreeVramBytes();
	if (free_before == 0 || aux_bytes > static_cast<size_t>(static_cast<double>(free_before) * 0.50))
	{
		if (verbose)
		{
			std::cerr << "WARNING: relion_tomo_refine_ctf GPU pre-flight: insufficient VRAM for tomogram weights ("
			          << (aux_bytes / (1024ULL * 1024ULL)) << " MiB); falling back to CPU." << std::endl;
		}
		return false;
	}

	if (!checkCudaPreflight(cudaMalloc(&impl_->d_doseWeights, wf_bytes), "cudaMalloc(d_doseWeights)", verbose) ||
	    !checkCudaPreflight(cudaMalloc(&impl_->d_freqWeights, wf_bytes), "cudaMalloc(d_freqWeights)", verbose) ||
	    !checkCudaPreflight(cudaMalloc(&impl_->d_xRanges, xr_bytes), "cudaMalloc(d_xRanges)", verbose) ||
	    !checkCudaPreflight(cudaMemcpy(impl_->d_doseWeights, doseWeights.data, wf_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_doseWeights)", verbose) ||
	    !checkCudaPreflight(cudaMemcpy(impl_->d_freqWeights, freqWeights.data, wf_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_freqWeights)", verbose) ||
	    !checkCudaPreflight(cudaMemcpy(impl_->d_xRanges, xRanges.data, xr_bytes, cudaMemcpyHostToDevice), "cudaMemcpy(d_xRanges)", verbose))
	{
		impl_->releaseTomogram();
		return false;
	}

	// Upload tomogram.stack (FP32) once if it fits within 60% of live free VRAM
	// and leaves headroom for stage accumulators + batch buffers; otherwise stream per batch.
	const size_t stack_bytes = static_cast<size_t>(fc) * static_cast<size_t>(w0) * static_cast<size_t>(h0) * sizeof(float);
	const size_t free_after_aux = queryFreeVramBytes();
	const size_t est_accum = std::max(
			5ULL * static_cast<size_t>(fc) * static_cast<size_t>(s) * static_cast<size_t>(sh) * sizeof(double),
			8ULL * static_cast<size_t>(impl_->gc) * static_cast<size_t>(s) * static_cast<size_t>(sh) * sizeof(double));
	const size_t est_min_batch = 32ULL * (static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float) * 3
			+ static_cast<size_t>(s) * static_cast<size_t>(sh) * sizeof(cuComplex));
	const size_t reserve_headroom = est_accum + est_min_batch + (128ULL * 1024ULL * 1024ULL);

	impl_->stack_on_gpu = false;
	if (stack_bytes <= static_cast<size_t>(static_cast<double>(free_after_aux) * 0.60) &&
	    free_after_aux > stack_bytes + reserve_headroom)
	{
		if (cudaMalloc(&impl_->d_tomo_stack, stack_bytes) == cudaSuccess)
		{
			if (cudaMemcpy(impl_->d_tomo_stack, tomogram.stack.data, stack_bytes, cudaMemcpyHostToDevice) == cudaSuccess)
			{
				impl_->stack_on_gpu = true;
			}
			else
			{
				cudaGetLastError();
				safeCudaFree(impl_->d_tomo_stack);
			}
		}
		else
		{
			cudaGetLastError();
		}
	}

	impl_->tomo_w0 = w0;
	impl_->tomo_h0 = h0;
	impl_->tomo_fc = fc;
	impl_->tomo_ready = true;
	return true;
}

void TomoCtfRefineGpuContext::endTomogram()
{
	if (impl_ != nullptr)
	{
		impl_->releaseTomogram();
	}
}

bool TomoCtfRefineGpuContext::accumulateDefocus(
		const Tomogram& tomogram,
		const ParticleSet& particleSet,
		const std::vector<ParticleIndex>& tomoParticles,
		int f0, int f1,
		int cpu_threads,
		BufferedImage<aberration::EvenData>& evenData,
		bool verbose)
{
	if (!isTomogramReady()) return false;

	const int s = impl_->s;
	const int sh = impl_->sh;
	const int fc = impl_->tomo_fc;
	const double pix2ang = 1.0 / (static_cast<double>(s) * tomogram.optics.pixelSize);

	std::vector<GpuCtfSliceMeta> slices;
	buildHostSlices(tomogram, particleSet, tomoParticles, s, impl_->gc, f0, f1, cpu_threads, false, slices);

	if (slices.empty())
	{
		return true;
	}

	const int total_slices = static_cast<int>(slices.size());
	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t total_even_plane = static_cast<size_t>(fc) * plane_sz;
	const size_t accum_doubles = 5 * total_even_plane;

	StageGpuBuffers stage;
	if (!stage.allocatePreflight(s, sh, total_slices, accum_doubles, verbose))
	{
		return false;
	}

	// Accumulation phase started: any CUDA/cuFFT error cleans up (via RAII) and calls REPORT_ERROR
	const int B = stage.batch_cap;
	std::vector<float> h_rs_batch;

	const dim3 block2d(16, 16, 1);
	const int gx = (sh + 15) / 16;
	const int gy = (s + 15) / 16;

	for (int offset = 0; offset < total_slices; offset += B)
	{
		const int batch_n = std::min(B, total_slices - offset);
		const GpuCtfSliceMeta* batch_ptr = slices.data() + offset;

		checkCudaFatal(
				cudaMemcpy(stage.d_meta, batch_ptr, static_cast<size_t>(batch_n) * sizeof(GpuCtfSliceMeta), cudaMemcpyHostToDevice),
				"cudaMemcpy(defocus d_meta)");

		if (impl_->stack_on_gpu)
		{
			extractCropCenterKernel<<<batch_n, 256>>>(
					impl_->d_tomo_stack, impl_->tomo_w0, impl_->tomo_h0, s,
					stage.d_meta, stage.d_rs_batch);
			checkCudaFatal(cudaGetLastError(), "extractCropCenterKernel");
		}
		else
		{
			extractBatchSquaresOnHost(tomogram.stack, s, batch_ptr, batch_n, cpu_threads, h_rs_batch);
			checkCudaFatal(
					cudaMemcpy(stage.d_rs_batch, h_rs_batch.data(),
					           static_cast<size_t>(batch_n) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float),
					           cudaMemcpyHostToDevice),
					"cudaMemcpy(defocus streaming d_rs_batch)");
			cropCircleInplaceCenteredKernel<<<batch_n, 256>>>(s, stage.d_rs_batch);
			checkCudaFatal(cudaGetLastError(), "cropCircleInplaceCenteredKernel");
		}

		if (batch_n < B)
		{
			const size_t slice_elems = static_cast<size_t>(s) * static_cast<size_t>(s);
			checkCudaFatal(
					cudaMemset(stage.d_rs_batch + static_cast<size_t>(batch_n) * slice_elems,
					           0, static_cast<size_t>(B - batch_n) * slice_elems * sizeof(float)),
					"cudaMemset(defocus rs tail)");
		}

		checkCufftFatal(
				cufftExecR2C(stage.fft_plan, stage.d_rs_batch, stage.d_fs_raw_batch),
				"cufftExecR2C(defocus)");

		int z_chunks = std::max(1, std::min(32, 256 / std::max(1, gx * gy)));
		if (z_chunks > batch_n) z_chunks = batch_n;
		if (z_chunks < 4 && batch_n >= 32) z_chunks = 4;

		const dim3 grid(gx, gy, z_chunks);
		accumDefocusKernel<<<grid, block2d>>>(
				stage.d_fs_raw_batch,
				impl_->d_ref0, impl_->d_ref1,
				stage.d_meta,
				impl_->d_doseWeights, impl_->d_freqWeights, impl_->d_xRanges,
				impl_->d_symmetrical, impl_->d_phaseShift,
				s, sh, fc, batch_n, pix2ang,
				stage.d_accum);
		checkCudaFatal(cudaGetLastError(), "accumDefocusKernel");
	}

	checkCudaFatal(cudaDeviceSynchronize(), "cudaDeviceSynchronize(defocus)");

	std::vector<double> h_even(accum_doubles);
	checkCudaFatal(
			cudaMemcpy(h_even.data(), stage.d_accum, accum_doubles * sizeof(double), cudaMemcpyDeviceToHost),
			"cudaMemcpy(defocus D2H)");

	const double* pAxx = h_even.data();
	const double* pAxy = h_even.data() + total_even_plane;
	const double* pAyy = h_even.data() + 2 * total_even_plane;
	const double* pbx  = h_even.data() + 3 * total_even_plane;
	const double* pby  = h_even.data() + 4 * total_even_plane;

	for (int f = 0; f < fc; f++)
	{
		const size_t f_off = static_cast<size_t>(f) * plane_sz;
		for (int y = 0; y < s; y++)
		{
			const size_t row_off = f_off + static_cast<size_t>(y) * static_cast<size_t>(sh);
			for (int x = 0; x < sh; x++)
			{
				const size_t idx = row_off + static_cast<size_t>(x);
				aberration::EvenData& dst = evenData(x, y, f);
				dst.Axx += pAxx[idx];
				dst.Axy += pAxy[idx];
				dst.Ayy += pAyy[idx];
				dst.bx  += pbx[idx];
				dst.by  += pby[idx];
			}
		}
	}

	return true;
}

bool TomoCtfRefineGpuContext::accumulateScale(
		const Tomogram& tomogram,
		const ParticleSet& particleSet,
		const std::vector<ParticleIndex>& tomoParticles,
		int f0, int f1,
		int cpu_threads,
		std::vector<double>& sum_prdObs_f,
		std::vector<double>& sum_prdSqr_f,
		bool verbose)
{
	if (!isTomogramReady()) return false;

	const int s = impl_->s;
	const int sh = impl_->sh;
	const int fc = impl_->tomo_fc;
	const double pix2ang = 1.0 / (static_cast<double>(s) * tomogram.optics.pixelSize);

	std::vector<GpuCtfSliceMeta> slices;
	buildHostSlices(tomogram, particleSet, tomoParticles, s, impl_->gc, f0, f1, cpu_threads, false, slices);

	if (slices.empty())
	{
		return true;
	}

	const int total_slices = static_cast<int>(slices.size());
	const size_t accum_doubles = 2 * static_cast<size_t>(fc);

	StageGpuBuffers stage;
	if (!stage.allocatePreflight(s, sh, total_slices, accum_doubles, verbose))
	{
		return false;
	}

	double* d_sum_prdObs = stage.d_accum;
	double* d_sum_prdSqr = stage.d_accum + fc;

	const int B = stage.batch_cap;
	std::vector<float> h_rs_batch;

	for (int offset = 0; offset < total_slices; offset += B)
	{
		const int batch_n = std::min(B, total_slices - offset);
		const GpuCtfSliceMeta* batch_ptr = slices.data() + offset;

		checkCudaFatal(
				cudaMemcpy(stage.d_meta, batch_ptr, static_cast<size_t>(batch_n) * sizeof(GpuCtfSliceMeta), cudaMemcpyHostToDevice),
				"cudaMemcpy(scale d_meta)");

		if (impl_->stack_on_gpu)
		{
			extractCropCenterKernel<<<batch_n, 256>>>(
					impl_->d_tomo_stack, impl_->tomo_w0, impl_->tomo_h0, s,
					stage.d_meta, stage.d_rs_batch);
			checkCudaFatal(cudaGetLastError(), "extractCropCenterKernel");
		}
		else
		{
			extractBatchSquaresOnHost(tomogram.stack, s, batch_ptr, batch_n, cpu_threads, h_rs_batch);
			checkCudaFatal(
					cudaMemcpy(stage.d_rs_batch, h_rs_batch.data(),
					           static_cast<size_t>(batch_n) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float),
					           cudaMemcpyHostToDevice),
					"cudaMemcpy(scale streaming d_rs_batch)");
			cropCircleInplaceCenteredKernel<<<batch_n, 256>>>(s, stage.d_rs_batch);
			checkCudaFatal(cudaGetLastError(), "cropCircleInplaceCenteredKernel");
		}

		if (batch_n < B)
		{
			const size_t slice_elems = static_cast<size_t>(s) * static_cast<size_t>(s);
			checkCudaFatal(
					cudaMemset(stage.d_rs_batch + static_cast<size_t>(batch_n) * slice_elems,
					           0, static_cast<size_t>(B - batch_n) * slice_elems * sizeof(float)),
					"cudaMemset(scale rs tail)");
		}

		checkCufftFatal(
				cufftExecR2C(stage.fft_plan, stage.d_rs_batch, stage.d_fs_raw_batch),
				"cufftExecR2C(scale)");

		int blocks_per_slice = std::max(1, std::min(16, (256 + batch_n - 1) / batch_n));
		const dim3 grid(batch_n, blocks_per_slice, 1);
		accumScaleKernel<<<grid, 256>>>(
				stage.d_fs_raw_batch,
				impl_->d_ref0, impl_->d_ref1,
				stage.d_meta,
				impl_->d_doseWeights, impl_->d_freqWeights,
				impl_->d_symmetrical,
				s, sh, pix2ang,
				d_sum_prdObs, d_sum_prdSqr);
		checkCudaFatal(cudaGetLastError(), "accumScaleKernel");
	}

	checkCudaFatal(cudaDeviceSynchronize(), "cudaDeviceSynchronize(scale)");

	std::vector<double> h_sums(accum_doubles);
	checkCudaFatal(
			cudaMemcpy(h_sums.data(), stage.d_accum, accum_doubles * sizeof(double), cudaMemcpyDeviceToHost),
			"cudaMemcpy(scale D2H)");

	for (int f = 0; f < fc; f++)
	{
		sum_prdObs_f[f] += h_sums[f];
		sum_prdSqr_f[f] += h_sums[fc + f];
	}

	return true;
}

bool TomoCtfRefineGpuContext::accumulateAberrations(
		const Tomogram& tomogram,
		const ParticleSet& particleSet,
		const std::vector<ParticleIndex>& tomoParticles,
		int f0, int f1,
		int cpu_threads,
		std::vector<BufferedImage<aberration::EvenData>>& evenData_perGroup,
		std::vector<BufferedImage<aberration::OddData>>& oddData_perGroup,
		bool verbose)
{
	if (!isTomogramReady()) return false;

	const int s = impl_->s;
	const int sh = impl_->sh;
	const int gc = impl_->gc;
	const double pix2ang = 1.0 / (static_cast<double>(s) * tomogram.optics.pixelSize);

	std::vector<GpuCtfSliceMeta> slices;
	buildHostSlices(tomogram, particleSet, tomoParticles, s, gc, f0, f1, cpu_threads, true, slices);

	if (slices.empty())
	{
		return true;
	}

	const int total_slices = static_cast<int>(slices.size());
	const size_t plane_sz = static_cast<size_t>(s) * static_cast<size_t>(sh);
	const size_t total_g_plane = static_cast<size_t>(gc) * plane_sz;
	const size_t accum_doubles = 8 * total_g_plane;

	StageGpuBuffers stage;
	if (!stage.allocatePreflight(s, sh, total_slices, accum_doubles, verbose))
	{
		return false;
	}

	const int B = stage.batch_cap;
	std::vector<float> h_rs_batch;

	const dim3 block2d(16, 16, 1);
	const int gx = (sh + 15) / 16;
	const int gy = (s + 15) / 16;

	for (int offset = 0; offset < total_slices; offset += B)
	{
		const int batch_n = std::min(B, total_slices - offset);
		const GpuCtfSliceMeta* batch_ptr = slices.data() + offset;

		checkCudaFatal(
				cudaMemcpy(stage.d_meta, batch_ptr, static_cast<size_t>(batch_n) * sizeof(GpuCtfSliceMeta), cudaMemcpyHostToDevice),
				"cudaMemcpy(aberrations d_meta)");

		if (impl_->stack_on_gpu)
		{
			extractCropCenterKernel<<<batch_n, 256>>>(
					impl_->d_tomo_stack, impl_->tomo_w0, impl_->tomo_h0, s,
					stage.d_meta, stage.d_rs_batch);
			checkCudaFatal(cudaGetLastError(), "extractCropCenterKernel");
		}
		else
		{
			extractBatchSquaresOnHost(tomogram.stack, s, batch_ptr, batch_n, cpu_threads, h_rs_batch);
			checkCudaFatal(
					cudaMemcpy(stage.d_rs_batch, h_rs_batch.data(),
					           static_cast<size_t>(batch_n) * static_cast<size_t>(s) * static_cast<size_t>(s) * sizeof(float),
					           cudaMemcpyHostToDevice),
					"cudaMemcpy(aberrations streaming d_rs_batch)");
			cropCircleInplaceCenteredKernel<<<batch_n, 256>>>(s, stage.d_rs_batch);
			checkCudaFatal(cudaGetLastError(), "cropCircleInplaceCenteredKernel");
		}

		if (batch_n < B)
		{
			const size_t slice_elems = static_cast<size_t>(s) * static_cast<size_t>(s);
			checkCudaFatal(
					cudaMemset(stage.d_rs_batch + static_cast<size_t>(batch_n) * slice_elems,
					           0, static_cast<size_t>(B - batch_n) * slice_elems * sizeof(float)),
					"cudaMemset(aberrations rs tail)");
		}

		checkCufftFatal(
				cufftExecR2C(stage.fft_plan, stage.d_rs_batch, stage.d_fs_raw_batch),
				"cufftExecR2C(aberrations)");

		int z_chunks = std::max(1, std::min(32, 256 / std::max(1, gx * gy)));
		if (z_chunks > batch_n) z_chunks = batch_n;
		if (z_chunks < 4 && batch_n >= 32) z_chunks = 4;

		const dim3 grid(gx, gy, z_chunks);
		accumAberrationsKernel<<<grid, block2d>>>(
				stage.d_fs_raw_batch,
				impl_->d_ref0, impl_->d_ref1,
				stage.d_meta,
				impl_->d_doseWeights, impl_->d_freqWeights, impl_->d_xRanges,
				impl_->d_symmetrical, impl_->d_phaseShift,
				s, sh, gc, batch_n, pix2ang,
				stage.d_accum);
		checkCudaFatal(cudaGetLastError(), "accumAberrationsKernel");
	}

	checkCudaFatal(cudaDeviceSynchronize(), "cudaDeviceSynchronize(aberrations)");

	std::vector<double> h_aberr(accum_doubles);
	checkCudaFatal(
			cudaMemcpy(h_aberr.data(), stage.d_accum, accum_doubles * sizeof(double), cudaMemcpyDeviceToHost),
			"cudaMemcpy(aberrations D2H)");

	const double* pAxx = h_aberr.data();
	const double* pAxy = h_aberr.data() + total_g_plane;
	const double* pAyy = h_aberr.data() + 2 * total_g_plane;
	const double* pbx  = h_aberr.data() + 3 * total_g_plane;
	const double* pby  = h_aberr.data() + 4 * total_g_plane;
	const double* poa  = h_aberr.data() + 5 * total_g_plane;
	const double* pobr = h_aberr.data() + 6 * total_g_plane;
	const double* pobi = h_aberr.data() + 7 * total_g_plane;

	for (int g = 0; g < gc; g++)
	{
		const size_t g_off = static_cast<size_t>(g) * plane_sz;
		for (int y = 0; y < s; y++)
		{
			const size_t row_off = g_off + static_cast<size_t>(y) * static_cast<size_t>(sh);
			for (int x = 0; x < sh; x++)
			{
				const size_t idx = row_off + static_cast<size_t>(x);
				aberration::EvenData& ed = evenData_perGroup[g](x, y);
				ed.Axx += pAxx[idx];
				ed.Axy += pAxy[idx];
				ed.Ayy += pAyy[idx];
				ed.bx  += pbx[idx];
				ed.by  += pby[idx];

				aberration::OddData& od = oddData_perGroup[g](x, y);
				od.a      += poa[idx];
				od.b.real += pobr[idx];
				od.b.imag += pobi[idx];
			}
		}
	}

	return true;
}

} // namespace relion_tomo

#endif // _CUDA_ENABLED
