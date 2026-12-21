// SPDX-License-Identifier: GPL-2.0-or-later
#include <src/jaz/cuda/tomo_subtomo_gpu.h>
#include <src/jaz/cuda/tomo_gpu_common.h>
#include <src/error.h>

#ifdef _CUDA_ENABLED

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <cuda_runtime.h>
#include <cufft.h>

namespace relion_tomo
{

namespace
{

constexpr double TOMO_PI = 3.14159265358979323846;

inline const char* cufftStatusStr(cufftResult res)
{
	switch (res)
	{
		case CUFFT_SUCCESS: return "CUFFT_SUCCESS";
		case CUFFT_INVALID_PLAN: return "CUFFT_INVALID_PLAN";
		case CUFFT_ALLOC_FAILED: return "CUFFT_ALLOC_FAILED";
		case CUFFT_INVALID_TYPE: return "CUFFT_INVALID_TYPE";
		case CUFFT_INVALID_VALUE: return "CUFFT_INVALID_VALUE";
		case CUFFT_INTERNAL_ERROR: return "CUFFT_INTERNAL_ERROR";
		case CUFFT_EXEC_FAILED: return "CUFFT_EXEC_FAILED";
		case CUFFT_SETUP_FAILED: return "CUFFT_SETUP_FAILED";
		case CUFFT_INVALID_SIZE: return "CUFFT_INVALID_SIZE";
		case CUFFT_UNALIGNED_DATA: return "CUFFT_UNALIGNED_DATA";
		case CUFFT_INVALID_DEVICE: return "CUFFT_INVALID_DEVICE";
		case CUFFT_NO_WORKSPACE: return "CUFFT_NO_WORKSPACE";
		default: return "CUFFT_ERROR";
	}
}

inline void checkCuda(cudaError_t err, const char* what)
{
	if (err != cudaSuccess)
	{
		REPORT_ERROR_STR("relion_tomo_subtomo GPU error in " << what
				<< ": " << cudaGetErrorString(err));
	}
}

inline void checkCufft(cufftResult res, const char* what)
{
	if (res != CUFFT_SUCCESS)
	{
		REPORT_ERROR_STR("relion_tomo_subtomo cuFFT error in " << what
				<< ": " << cufftStatusStr(res));
	}
}

// Kernel 1A: Fused extractSquares + center-shift (no circle precrop)
__global__ void k_extract_center_shift(
	const float* __restrict__ tomo_stack,
	const SubtomoSliceParams* __restrict__ slices,
	float* __restrict__ out_rs,
	int w0,
	int h0,
	int s02D,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const int n_pix = s02D * s02D;
	const SubtomoSliceParams sp = slices[s];
	const int half = s02D / 2;
	const size_t dst_base = static_cast<size_t>(s) * static_cast<size_t>(n_pix);
	const int stride = gridDim.y * blockDim.x;

	for (int idx = blockIdx.y * blockDim.x + threadIdx.x; idx < n_pix; idx += stride)
	{
		const int y = idx / s02D;
		const int x = idx - y * s02D;

		const int sx = (x + half) % s02D;
		const int sy = (y + half) % s02D;

		int xx = sx + sp.origin_x;
		int yy = sy + sp.origin_y;
		if (xx < 0) xx = 0;
		else if (xx >= w0) xx = w0 - 1;
		if (yy < 0) yy = 0;
		else if (yy >= h0) yy = h0 - 1;

		const size_t src_idx =
			(static_cast<size_t>(sp.frame_idx) * static_cast<size_t>(h0) + static_cast<size_t>(yy))
			* static_cast<size_t>(w0) + static_cast<size_t>(xx);
		out_rs[dst_base + static_cast<size_t>(idx)] = tomo_stack[src_idx];
	}
}

// Kernel 1B: Fused extractSquares + circle_precrop (mean outside + 5px cosine falloff) + center-shift
// Launched with 1 block of 256 threads per visible slice.
__global__ void k_extract_precrop_center_shift(
	const float* __restrict__ tomo_stack,
	const SubtomoSliceParams* __restrict__ slices,
	float* __restrict__ out_rs,
	int w0,
	int h0,
	int s02D,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const SubtomoSliceParams sp = slices[s];
	const int n_pix = s02D * s02D;
	const int half = s02D / 2;
	const double mx = static_cast<double>(half);
	const double my = static_cast<double>(half);
	const double crop_rad = mx;
	const double falloff = 5.0;

	double local_sum = 0.0;
	int local_cnt = 0;

	for (int idx = threadIdx.x; idx < n_pix; idx += blockDim.x)
	{
		const int sy = idx / s02D;
		const int sx = idx - sy * s02D;
		const double dx = static_cast<double>(sx) - mx;
		const double dy = static_cast<double>(sy) - my;
		const double r = sqrt(dx * dx + dy * dy);

		if (r > crop_rad)
		{
			int xx = sx + sp.origin_x;
			int yy = sy + sp.origin_y;
			if (xx < 0) xx = 0;
			else if (xx >= w0) xx = w0 - 1;
			if (yy < 0) yy = 0;
			else if (yy >= h0) yy = h0 - 1;

			const size_t src_idx =
				(static_cast<size_t>(sp.frame_idx) * static_cast<size_t>(h0) + static_cast<size_t>(yy))
				* static_cast<size_t>(w0) + static_cast<size_t>(xx);
			local_sum += static_cast<double>(tomo_stack[src_idx]);
			local_cnt += 1;
		}
	}

	__shared__ double s_sum[256];
	__shared__ int s_cnt[256];
	s_sum[threadIdx.x] = local_sum;
	s_cnt[threadIdx.x] = local_cnt;
	__syncthreads();

	for (int stride = 128; stride > 0; stride >>= 1)
	{
		if (threadIdx.x < stride)
		{
			s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
			s_cnt[threadIdx.x] += s_cnt[threadIdx.x + stride];
		}
		__syncthreads();
	}

	const double mean_outside = (s_cnt[0] > 0) ? (s_sum[0] / static_cast<double>(s_cnt[0])) : 0.0;
	float* dst = out_rs + static_cast<size_t>(s) * static_cast<size_t>(n_pix);

	for (int idx = threadIdx.x; idx < n_pix; idx += blockDim.x)
	{
		const int y = idx / s02D;
		const int x = idx - y * s02D;
		const int sx = (x + half) % s02D;
		const int sy = (y + half) % s02D;

		const double dx = static_cast<double>(sx) - mx;
		const double dy = static_cast<double>(sy) - my;
		const double r = sqrt(dx * dx + dy * dy);

		double c;
		if (r < crop_rad - falloff) c = 1.0;
		else if (r < crop_rad) c = 0.5 - 0.5 * cos(TOMO_PI * (crop_rad - r) / falloff);
		else c = 0.0;

		float val = 0.0f;
		if (c != 0.0)
		{
			int xx = sx + sp.origin_x;
			int yy = sy + sp.origin_y;
			if (xx < 0) xx = 0;
			else if (xx >= w0) xx = w0 - 1;
			if (yy < 0) yy = 0;
			else if (yy >= h0) yy = h0 - 1;

			const size_t src_idx =
				(static_cast<size_t>(sp.frame_idx) * static_cast<size_t>(h0) + static_cast<size_t>(yy))
				* static_cast<size_t>(w0) + static_cast<size_t>(xx);
			val = static_cast<float>(c * (static_cast<double>(tomo_stack[src_idx]) - mean_outside));
		}
		dst[idx] = val;
	}
}

// Kernel 2: Fused FFT::Both norm + Fourier crop + /binning + FP64 shiftStack +
// analytical CTF + doseWeights + sign + antisym aberrations + whiten +
// stack2d /binning + optional C2R decenter modulation.
__global__ void k_fourier_process(
	const cufftComplex* __restrict__ src_fs,
	cufftComplex* __restrict__ dst_fs,
	float* __restrict__ dst_weight,
	const SubtomoSliceParams* __restrict__ slices,
	const float* __restrict__ dose_weights,
	const float* __restrict__ noise_weights,
	const double* __restrict__ sym_aberr,
	const float2* __restrict__ antisym_aberr,
	int s02D,
	int sh02D,
	int s2D,
	int sh2D,
	double binning,
	double binned_pixel_size,
	float r2c_scale,
	float sign,
	int binning_is_one,
	int do_stack2d,
	int do_ctf,
	int apply_decenter,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const int n_pix = s2D * sh2D;
	const int pix = blockIdx.y * blockDim.x + threadIdx.x;
	if (pix >= n_pix) return;

	const int y = pix / sh2D;
	const int x = pix - y * sh2D;

	const SubtomoSliceParams sp = slices[s];

	const int src_y = (binning_is_one || y < s2D / 2) ? y : (y - s2D + s02D);
	const size_t src_idx =
		(static_cast<size_t>(s) * static_cast<size_t>(s02D) + static_cast<size_t>(src_y))
		* static_cast<size_t>(sh02D) + static_cast<size_t>(x);

	cufftComplex v = src_fs[src_idx];
	v.x *= r2c_scale;
	v.y *= r2c_scale;

	// Exact FP64 Fourier phase shift (matching NewStackHelper::shiftStack)
	const double yy_int = (y < s2D / 2) ? static_cast<double>(y) : static_cast<double>(y - s2D);
	const double phi = sp.mx * static_cast<double>(x) + sp.my * yy_int;
	double si, co;
	sincos(phi, &si, &co);
	const float zr = static_cast<float>(co);
	const float zi = static_cast<float>(si);
	const float vr = zr * v.x - zi * v.y;
	const float vi = zr * v.y + zi * v.x;
	v.x = vr;
	v.y = vi;

	const size_t f_off = static_cast<size_t>(sp.frame_idx) * static_cast<size_t>(n_pix);
	const size_t og_off = static_cast<size_t>(sp.og) * static_cast<size_t>(n_pix);

	float w_val = 1.0f;
	if (do_ctf)
	{
		const double xs = static_cast<double>(s2D) * binned_pixel_size;
		double xx = static_cast<double>(x) / xs;
		double yy = yy_int / xs;
		if (sp.has_mag)
		{
			const double xd = sp.m00 * xx + sp.m01 * yy;
			const double yd = sp.m10 * xx + sp.m11 * yy;
			xx = xd;
			yy = yd;
		}
		const double u2 = xx * xx + yy * yy;
		const double u4 = u2 * u2;
		const double gamma_off = (sym_aberr != nullptr) ? sym_aberr[og_off + static_cast<size_t>(pix)] : 0.0;
		const double gamma =
			sp.K1 * (sp.Axx * xx * xx + 2.0 * sp.Axy * xx * yy + sp.Ayy * yy * yy)
			+ sp.K2 * u4 - sp.K5 - sp.K3 + gamma_off;

		double retval = -sin(gamma);
		if (sp.dose >= 0.0)
		{
			if (u2 > 0.0)
			{
				const double d0 = 0.245 * pow(u2, -0.8325) + 2.81;
				retval *= exp(-0.5 * sp.dose / d0);
			}
		}
		else if (sp.K4 != 0.0)
		{
			retval *= exp(sp.K4 * u2);
		}
		retval *= sp.scale;
		if (fabs(retval) < 1e-8)
		{
			retval = (retval >= 0.0 ? 1.0 : -1.0) * 1e-8;
		}

		const float ctf_f = static_cast<float>(retval);
		const float dw = dose_weights[f_off + static_cast<size_t>(pix)];
		const double c = static_cast<double>(ctf_f * dw);
		const float sc = static_cast<float>(static_cast<double>(sign) * c);
		v.x *= sc;
		v.y *= sc;
		if (!do_stack2d)
		{
			w_val = static_cast<float>(c * c);
		}
	}
	else
	{
		v.x *= sign;
		v.y *= sign;
		w_val = 1.0f;
	}

	if (antisym_aberr != nullptr)
	{
		const float2 r = antisym_aberr[og_off + static_cast<size_t>(pix)];
		const float nr = v.x * r.x + v.y * r.y;
		const float ni = v.y * r.x - v.x * r.y;
		v.x = nr;
		v.y = ni;
	}

	if (noise_weights != nullptr)
	{
		const float nw = noise_weights[f_off + static_cast<size_t>(pix)];
		v.x *= nw;
		v.y *= nw;
		if (!do_stack2d)
		{
			w_val *= nw;
		}
	}

	if (do_stack2d && !binning_is_one)
	{
		const float inv_bin = 1.0f / static_cast<float>(binning);
		v.x *= inv_bin;
		v.y *= inv_bin;
	}

	if (apply_decenter)
	{
		const float mod = (((x + y) & 1) != 0) ? -1.0f : 1.0f;
		v.x *= mod;
		v.y *= mod;
	}

	const size_t dst_idx = static_cast<size_t>(s) * static_cast<size_t>(n_pix) + static_cast<size_t>(pix);
	dst_fs[dst_idx] = v;
	if (dst_weight != nullptr)
	{
		dst_weight[dst_idx] = w_val;
	}
}

// Kernel 3: Fused C2R FFT::Both norm (/ s2D) + optional cropCircle +
// optional griddingPreCorrect + (unpadCenter2D_full for stack2d OR center-shift for 3D R2C).
// Launched with 1 block of 256 threads per visible slice.
__global__ void k_post_c2r_crop_grid(
	const float* __restrict__ src_rs,
	float* __restrict__ dst_out,
	int s2D,
	int boundary,
	int out2D,
	int do_stack2d,
	int do_circle_crop,
	double crop_boundary,
	int do_gridding_precorr,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const int n_in = s2D * s2D;
	const int half = s2D / 2;
	const double mx = static_cast<double>(half);
	const double my = static_cast<double>(half);
	const double crop_rad = mx - crop_boundary;
	const double grid_crop_rad = mx - static_cast<double>(boundary);
	const double falloff = 5.0;
	const double inv_s2d = 1.0 / static_cast<double>(s2D);

	const float* src = src_rs + static_cast<size_t>(s) * static_cast<size_t>(n_in);

	double mean_outside = 0.0;
	if (do_circle_crop)
	{
		double local_sum = 0.0;
		int local_cnt = 0;

		for (int idx = threadIdx.x; idx < n_in; idx += blockDim.x)
		{
			const int y = idx / s2D;
			const int x = idx - y * s2D;
			const double dx = static_cast<double>(x) - mx;
			const double dy = static_cast<double>(y) - my;
			const double r = sqrt(dx * dx + dy * dy);
			if (r > crop_rad)
			{
				local_sum += static_cast<double>(src[idx]) * inv_s2d;
				local_cnt += 1;
			}
		}

		__shared__ double s_sum[256];
		__shared__ int s_cnt[256];
		s_sum[threadIdx.x] = local_sum;
		s_cnt[threadIdx.x] = local_cnt;
		__syncthreads();

		for (int stride = 128; stride > 0; stride >>= 1)
		{
			if (threadIdx.x < stride)
			{
				s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
				s_cnt[threadIdx.x] += s_cnt[threadIdx.x + stride];
			}
			__syncthreads();
		}

		mean_outside = (s_cnt[0] > 0) ? (s_sum[0] / static_cast<double>(s_cnt[0])) : 0.0;
	}

	if (do_stack2d)
	{
		const int n_out = out2D * out2D;
		float* dst = dst_out + static_cast<size_t>(s) * static_cast<size_t>(n_out);

		for (int idx = threadIdx.x; idx < n_out; idx += blockDim.x)
		{
			const int oy = idx / out2D;
			const int ox = idx - oy * out2D;
			const int x = ox + boundary;
			const int y = oy + boundary;

			double val = static_cast<double>(src[y * s2D + x]) * inv_s2d;
			if (do_circle_crop || do_gridding_precorr)
			{
				const double dx = static_cast<double>(x) - mx;
				const double dy = static_cast<double>(y) - my;
				const double r = sqrt(dx * dx + dy * dy);

				if (do_circle_crop)
				{
					double c;
					if (r < crop_rad - falloff) c = 1.0;
					else if (r < crop_rad) c = 0.5 - 0.5 * cos(TOMO_PI * (crop_rad - r) / falloff);
					else c = 0.0;
					val = c * (val - mean_outside);
				}

				if (do_gridding_precorr)
				{
					double g;
					if (r < 1.0) g = 1.0;
					else if (r < grid_crop_rad - 1.0) g = r / sin(TOMO_PI * r / grid_crop_rad);
					else g = 0.0;
					val *= g;
				}
			}
			dst[idx] = static_cast<float>(val);
		}
	}
	else
	{
		// 3D mode: write center-shifted s2D x s2D for batched 2D R2C FFT
		float* dst = dst_out + static_cast<size_t>(s) * static_cast<size_t>(n_in);

		for (int idx = threadIdx.x; idx < n_in; idx += blockDim.x)
		{
			const int y = idx / s2D;
			const int x = idx - y * s2D;
			const int sx = (x + half) % s2D;
			const int sy = (y + half) % s2D;

			double val = static_cast<double>(src[sy * s2D + sx]) * inv_s2d;
			if (do_circle_crop || do_gridding_precorr)
			{
				const double dx = static_cast<double>(sx) - mx;
				const double dy = static_cast<double>(sy) - my;
				const double r = sqrt(dx * dx + dy * dy);

				if (do_circle_crop)
				{
					double c;
					if (r < crop_rad - falloff) c = 1.0;
					else if (r < crop_rad) c = 0.5 - 0.5 * cos(TOMO_PI * (crop_rad - r) / falloff);
					else c = 0.0;
					val = c * (val - mean_outside);
				}

				if (do_gridding_precorr)
				{
					double g;
					if (r < 1.0) g = 1.0;
					else if (r < grid_crop_rad - 1.0) g = r / sin(TOMO_PI * r / grid_crop_rad);
					else g = 0.0;
					val *= g;
				}
			}
			dst[idx] = static_cast<float>(val);
		}
	}
}

// Kernel 4 (3D mode): Trilinear Fourier scatter matching
// FourierBackprojection::backprojectSlice_forward_with_multiplicity.
__global__ void k_backproject_slices_3d(
	const cufftComplex* __restrict__ slices_fs,
	const float* __restrict__ slices_weight,
	const SubtomoSliceParams* __restrict__ slices,
	const int* __restrict__ x_ranges,
	cufftComplex* __restrict__ vol_fs,
	float* __restrict__ vol_ctf,
	float* __restrict__ vol_mult,
	int s2D,
	int sh2D,
	int s3D,
	int sh3D,
	float data_fft_inv_scale,
	int num_slices)
{
	const int s = blockIdx.x;
	if (s >= num_slices) return;

	const int n_pix = s2D * sh2D;
	const int pix = blockIdx.y * blockDim.x + threadIdx.x;
	if (pix >= n_pix) return;

	const int y = pix / sh2D;
	const int x = pix - y * sh2D;

	const int x_start = (y < s2D / 2) ? 0 : 1;
	if (x < x_start) return;

	const SubtomoSliceParams sp = slices[s];
	const int x_end = x_ranges[sp.frame_idx * s2D + y];
	if (x >= x_end) return;

	const double xx = static_cast<double>(x);
	const double yy = (y < s2D / 2) ? static_cast<double>(y) : static_cast<double>(y - s2D);

	double px = xx * sp.ux + yy * sp.vx;
	double py = xx * sp.uy + yy * sp.vy;
	double pz = xx * sp.uz + yy * sp.vz;

	bool conj = false;
	if (px < 0.0)
	{
		px = -px;
		py = -py;
		pz = -pz;
		conj = true;
	}

	const size_t s_idx = static_cast<size_t>(s) * static_cast<size_t>(n_pix) + static_cast<size_t>(pix);
	cufftComplex val = slices_fs[s_idx];
	val.x *= data_fft_inv_scale;
	val.y *= data_fft_inv_scale;
	if (conj) val.y = -val.y;

	const float wgh = slices_weight[s_idx];

	const int x0 = static_cast<int>(floor(px));
	const int y0 = static_cast<int>(floor(py));
	const int z0 = static_cast<int>(floor(pz));

	const size_t vol_elems = static_cast<size_t>(sh3D) * static_cast<size_t>(s3D) * static_cast<size_t>(s3D);
	const size_t vol_off = static_cast<size_t>(sp.part_idx) * vol_elems;
	cufftComplex* dst_fs = vol_fs + vol_off;
	float* dst_ctf = vol_ctf + vol_off;
	float* dst_mult = vol_mult + vol_off;

	const int half3 = s3D / 2;

	for (int dz = 0; dz < 2; dz++)
	{
		const int zg = z0 + dz;
		if (zg < -half3 || zg >= half3) continue;
		const int zi = (zg >= 0) ? zg : (zg + s3D);
		const double fz = 1.0 - fabs(pz - static_cast<double>(zg));

		for (int dy = 0; dy < 2; dy++)
		{
			const int yg = y0 + dy;
			if (yg < -half3 || yg >= half3) continue;
			const int yi = (yg >= 0) ? yg : (yg + s3D);
			const double fy = 1.0 - fabs(py - static_cast<double>(yg));
			const double fyz = sp.proj_scale * fy * fz;

			for (int dx = 0; dx < 2; dx++)
			{
				const int xg = x0 + dx;
				if (xg < 0 || xg >= sh3D) continue;
				const int xi = xg;
				const double fx = 1.0 - fabs(px - static_cast<double>(xg));
				const double m = fyz * fx;

				const float mr = static_cast<float>(m * static_cast<double>(val.x));
				const float mi = static_cast<float>(m * static_cast<double>(val.y));
				const float mw = static_cast<float>(m * static_cast<double>(wgh));
				const float mf = static_cast<float>(m);

				const size_t idx3 =
					(static_cast<size_t>(zi) * static_cast<size_t>(s3D) + static_cast<size_t>(yi))
					* static_cast<size_t>(sh3D) + static_cast<size_t>(xi);

				atomicAdd(&dst_fs[idx3].x, mr);
				atomicAdd(&dst_fs[idx3].y, mi);
				atomicAdd(&dst_ctf[idx3], mw);
				atomicAdd(&dst_mult[idx3], mf);

				if (xi == 0)
				{
					const int yim = (s3D - yi) % s3D;
					const int zim = (s3D - zi) % s3D;
					const size_t idx3m =
						(static_cast<size_t>(zim) * static_cast<size_t>(s3D) + static_cast<size_t>(yim))
						* static_cast<size_t>(sh3D);

					atomicAdd(&dst_fs[idx3m].x, mr);
					atomicAdd(&dst_fs[idx3m].y, -mi);
					atomicAdd(&dst_ctf[idx3m], mw);
					atomicAdd(&dst_mult[idx3m], mf);
				}
			}
		}
	}
}

// Kernel 5 (3D mode): Fused Centering::shiftInSitu + normfft + 3D C2R FFT::Both scaling.
__global__ void k_shift_and_scale_3d(
	cufftComplex* __restrict__ vol_fs,
	int s3D,
	int sh3D,
	float scale_total,
	int batch_particles)
{
	const size_t vol_elems = static_cast<size_t>(sh3D) * static_cast<size_t>(s3D) * static_cast<size_t>(s3D);
	const size_t total = static_cast<size_t>(batch_particles) * vol_elems;
	const size_t gid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
	if (gid >= total) return;

	const size_t local = gid % vol_elems;
	const int x = static_cast<int>(local % static_cast<size_t>(sh3D));
	const size_t yz = local / static_cast<size_t>(sh3D);
	const int y = static_cast<int>(yz % static_cast<size_t>(s3D));
	const int z = static_cast<int>(yz / static_cast<size_t>(s3D));

	const float mod = (((x + y + z) & 1) != 0) ? -scale_total : scale_total;
	cufftComplex v = vol_fs[gid];
	v.x *= mod;
	v.y *= mod;
	vol_fs[gid] = v;
}

} // anonymous namespace

struct TomoSubtomoGpuRunner::Impl
{
	SubtomoGpuConfig cfg;
	int sh02D = 0;
	int sh2D = 0;
	int sh3D = 0;
	bool need_real_s2d = false;
	bool alias_fs_s2d = false;

	int max_batch_particles = 0;
	int max_batch_slices = 0;

	cudaStream_t stream = nullptr;

	// Per-tomogram device buffers
	float* d_tomo_stack = nullptr;
	float* d_dose_weights = nullptr;
	float* d_noise_weights = nullptr;
	int* d_x_ranges = nullptr;
	double* d_sym_aberr = nullptr;
	float2* d_antisym_aberr = nullptr;

	// Per-batch device workspace
	SubtomoSliceParams* d_slices = nullptr;
	float* d_rs_s02d = nullptr;
	cufftComplex* d_fs_s02d = nullptr;
	cufftComplex* d_fs_s2d = nullptr;   // aliases d_fs_s02d when binning == 1.0
	float* d_rs_s2d = nullptr;
	float* d_out_crop = nullptr;        // stack2d only
	float* d_weight_s2d = nullptr;      // 3D mode only
	cufftComplex* d_vol_fs = nullptr;   // 3D mode only
	float* d_vol_ctf = nullptr;         // 3D mode only
	float* d_vol_mult = nullptr;        // 3D mode only
	float* d_vol_rs = nullptr;          // 3D mode only

	// Reusable batched cuFFT plans
	cufftHandle plan_r2c_s02d = 0;
	bool has_plan_r2c_s02d = false;
	cufftHandle plan_c2r_s2d = 0;
	bool has_plan_c2r_s2d = false;
	cufftHandle plan_r2c_s2d = 0;
	bool has_plan_r2c_s2d = false;
	cufftHandle plan_c2r_3d = 0;
	bool has_plan_c2r_3d = false;

	// Double-buffered pinned host staging buffers (slots 0 and 1)
	float* h_stack2d[2] = {nullptr, nullptr};
	float* h_vol_data[2] = {nullptr, nullptr};
	float* h_vol_ctf[2] = {nullptr, nullptr};
	float* h_vol_mult[2] = {nullptr, nullptr};
	SubtomoSliceParams* h_slices_pinned = nullptr;

	void release()
	{
		if (has_plan_r2c_s02d) { cufftDestroy(plan_r2c_s02d); has_plan_r2c_s02d = false; }
		if (has_plan_c2r_s2d) { cufftDestroy(plan_c2r_s2d); has_plan_c2r_s2d = false; }
		if (has_plan_r2c_s2d) { cufftDestroy(plan_r2c_s2d); has_plan_r2c_s2d = false; }
		if (has_plan_c2r_3d) { cufftDestroy(plan_c2r_3d); has_plan_c2r_3d = false; }

		if (d_tomo_stack) { cudaFree(d_tomo_stack); d_tomo_stack = nullptr; }
		if (d_dose_weights) { cudaFree(d_dose_weights); d_dose_weights = nullptr; }
		if (d_noise_weights) { cudaFree(d_noise_weights); d_noise_weights = nullptr; }
		if (d_x_ranges) { cudaFree(d_x_ranges); d_x_ranges = nullptr; }
		if (d_sym_aberr) { cudaFree(d_sym_aberr); d_sym_aberr = nullptr; }
		if (d_antisym_aberr) { cudaFree(d_antisym_aberr); d_antisym_aberr = nullptr; }

		if (d_slices) { cudaFree(d_slices); d_slices = nullptr; }
		if (d_rs_s02d) { cudaFree(d_rs_s02d); d_rs_s02d = nullptr; }
		if (d_fs_s2d && !alias_fs_s2d) { cudaFree(d_fs_s2d); }
		d_fs_s2d = nullptr;
		if (d_fs_s02d) { cudaFree(d_fs_s02d); d_fs_s02d = nullptr; }
		if (d_rs_s2d) { cudaFree(d_rs_s2d); d_rs_s2d = nullptr; }
		if (d_out_crop) { cudaFree(d_out_crop); d_out_crop = nullptr; }
		if (d_weight_s2d) { cudaFree(d_weight_s2d); d_weight_s2d = nullptr; }
		if (d_vol_fs) { cudaFree(d_vol_fs); d_vol_fs = nullptr; }
		if (d_vol_ctf) { cudaFree(d_vol_ctf); d_vol_ctf = nullptr; }
		if (d_vol_mult) { cudaFree(d_vol_mult); d_vol_mult = nullptr; }
		if (d_vol_rs) { cudaFree(d_vol_rs); d_vol_rs = nullptr; }

		for (int i = 0; i < 2; i++)
		{
			if (h_stack2d[i]) { cudaFreeHost(h_stack2d[i]); h_stack2d[i] = nullptr; }
			if (h_vol_data[i]) { cudaFreeHost(h_vol_data[i]); h_vol_data[i] = nullptr; }
			if (h_vol_ctf[i]) { cudaFreeHost(h_vol_ctf[i]); h_vol_ctf[i] = nullptr; }
			if (h_vol_mult[i]) { cudaFreeHost(h_vol_mult[i]); h_vol_mult[i] = nullptr; }
		}
		if (h_slices_pinned) { cudaFreeHost(h_slices_pinned); h_slices_pinned = nullptr; }

		if (stream) { cudaStreamDestroy(stream); stream = nullptr; }

		alias_fs_s2d = false;
		max_batch_particles = 0;
		max_batch_slices = 0;
		cudaGetLastError();
	}
};

TomoSubtomoGpuRunner::TomoSubtomoGpuRunner()
: impl_(new Impl())
{
}

TomoSubtomoGpuRunner::~TomoSubtomoGpuRunner()
{
	if (impl_)
	{
		impl_->release();
		delete impl_;
		impl_ = nullptr;
	}
}

void TomoSubtomoGpuRunner::release()
{
	if (impl_) impl_->release();
}

int TomoSubtomoGpuRunner::maxBatchParticles() const
{
	return impl_ ? impl_->max_batch_particles : 0;
}

int TomoSubtomoGpuRunner::maxBatchSlices() const
{
	return impl_ ? impl_->max_batch_slices : 0;
}

const float* TomoSubtomoGpuRunner::hostStack2dPtr(int slot) const
{
	return impl_->h_stack2d[slot & 1];
}

const float* TomoSubtomoGpuRunner::hostVolDataPtr(int slot) const
{
	return impl_->h_vol_data[slot & 1];
}

const float* TomoSubtomoGpuRunner::hostVolCtfPtr(int slot) const
{
	return impl_->h_vol_ctf[slot & 1];
}

const float* TomoSubtomoGpuRunner::hostVolMultPtr(int slot) const
{
	return impl_->h_vol_mult[slot & 1];
}

bool TomoSubtomoGpuRunner::initTomogram(
	const SubtomoGpuConfig& cfg,
	const float* h_tomo_stack,
	const float* h_dose_weights,
	const float* h_noise_weights,
	const int* h_x_ranges,
	const double* h_sym_aberr,
	const float* h_antisym_aberr_ri,
	int num_particles,
	std::string& fallback_reason)
{
	impl_->release();
	fallback_reason.clear();

	if (num_particles <= 0 || cfg.fc <= 0 || cfg.w0 <= 0 || cfg.h0 <= 0)
	{
		fallback_reason = "empty tomogram or particle set";
		return false;
	}

	impl_->cfg = cfg;
	impl_->sh02D = cfg.s02D / 2 + 1;
	impl_->sh2D = cfg.s2D / 2 + 1;
	impl_->sh3D = cfg.s3D / 2 + 1;
	impl_->need_real_s2d = cfg.do_stack2d || cfg.do_circle_crop || cfg.do_gridding_precorrection;
	impl_->alias_fs_s2d = (cfg.binning == 1.0 && cfg.s02D == cfg.s2D);

	const size_t free_vram = queryFreeVramBytes();
	const size_t stack_bytes =
		static_cast<size_t>(cfg.w0) * static_cast<size_t>(cfg.h0)
		* static_cast<size_t>(cfg.fc) * sizeof(float);

	if (free_vram == 0 || static_cast<double>(stack_bytes) > 0.60 * static_cast<double>(free_vram))
	{
		std::ostringstream oss;
		oss << "tomogram.stack (" << (stack_bytes / (1024ULL * 1024ULL))
		    << " MiB) exceeds 60% of free VRAM (" << (free_vram / (1024ULL * 1024ULL)) << " MiB)";
		fallback_reason = oss.str();
		return false;
	}

	auto failCleanup = [&](const std::string& reason) -> bool {
		fallback_reason = reason;
		impl_->release();
		return false;
	};

	if (cudaStreamCreate(&impl_->stream) != cudaSuccess)
	{
		return failCleanup("cudaStreamCreate failed");
	}

	// Upload per-tomogram read-only data
	if (cudaMalloc(&impl_->d_tomo_stack, stack_bytes) != cudaSuccess)
	{
		return failCleanup("cudaMalloc failed for tomogram.stack");
	}
	if (cudaMemcpyAsync(impl_->d_tomo_stack, h_tomo_stack, stack_bytes, cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess)
	{
		return failCleanup("cudaMemcpyAsync failed for tomogram.stack");
	}

	const size_t slice2d_fs_elems = static_cast<size_t>(impl_->sh2D) * static_cast<size_t>(cfg.s2D);

	if (cfg.do_ctf && h_dose_weights != nullptr)
	{
		const size_t bytes = static_cast<size_t>(cfg.fc) * slice2d_fs_elems * sizeof(float);
		if (cudaMalloc(&impl_->d_dose_weights, bytes) != cudaSuccess ||
		    cudaMemcpyAsync(impl_->d_dose_weights, h_dose_weights, bytes, cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess)
		{
			return failCleanup("failed to upload doseWeights");
		}
	}

	if (cfg.do_whiten && h_noise_weights != nullptr)
	{
		const size_t bytes = static_cast<size_t>(cfg.fc) * slice2d_fs_elems * sizeof(float);
		if (cudaMalloc(&impl_->d_noise_weights, bytes) != cudaSuccess ||
		    cudaMemcpyAsync(impl_->d_noise_weights, h_noise_weights, bytes, cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess)
		{
			return failCleanup("failed to upload noiseWeights");
		}
	}

	if (!cfg.do_stack2d && h_x_ranges != nullptr)
	{
		const size_t bytes = static_cast<size_t>(cfg.fc) * static_cast<size_t>(cfg.s2D) * sizeof(int);
		if (cudaMalloc(&impl_->d_x_ranges, bytes) != cudaSuccess ||
		    cudaMemcpyAsync(impl_->d_x_ranges, h_x_ranges, bytes, cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess)
		{
			return failCleanup("failed to upload xRanges");
		}
	}

	if (cfg.has_sym_aberr && cfg.num_optics_groups > 0 && h_sym_aberr != nullptr)
	{
		const size_t bytes = static_cast<size_t>(cfg.num_optics_groups) * slice2d_fs_elems * sizeof(double);
		if (cudaMalloc(&impl_->d_sym_aberr, bytes) != cudaSuccess ||
		    cudaMemcpyAsync(impl_->d_sym_aberr, h_sym_aberr, bytes, cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess)
		{
			return failCleanup("failed to upload symmetrical aberrations");
		}
	}

	if (cfg.has_antisym_aberr && cfg.num_optics_groups > 0 && h_antisym_aberr_ri != nullptr)
	{
		const size_t bytes = static_cast<size_t>(cfg.num_optics_groups) * slice2d_fs_elems * sizeof(float2);
		if (cudaMalloc(&impl_->d_antisym_aberr, bytes) != cudaSuccess ||
		    cudaMemcpyAsync(impl_->d_antisym_aberr, h_antisym_aberr_ri, bytes, cudaMemcpyHostToDevice, impl_->stream) != cudaSuccess)
		{
			return failCleanup("failed to upload antisymmetrical aberrations");
		}
	}

	// Dynamic batch sizing based on remaining live free VRAM
	const size_t free_after_tomo = queryFreeVramBytes();
	const size_t vram_budget = std::min(
		static_cast<size_t>(0.55 * static_cast<double>(free_after_tomo)),
		static_cast<size_t>(2ULL * 1024ULL * 1024ULL * 1024ULL));

	const size_t bytes_per_slice_base =
		static_cast<size_t>(cfg.s02D) * static_cast<size_t>(cfg.s02D) * sizeof(float) +
		static_cast<size_t>(impl_->sh02D) * static_cast<size_t>(cfg.s02D) * sizeof(cufftComplex) +
		(impl_->alias_fs_s2d ? 0ULL : static_cast<size_t>(impl_->sh2D) * static_cast<size_t>(cfg.s2D) * sizeof(cufftComplex)) +
		(impl_->need_real_s2d ? static_cast<size_t>(cfg.s2D) * static_cast<size_t>(cfg.s2D) * sizeof(float) : 0ULL) +
		(cfg.do_stack2d ? static_cast<size_t>(cfg.out2D) * static_cast<size_t>(cfg.out2D) * sizeof(float) : 0ULL) +
		(!cfg.do_stack2d ? static_cast<size_t>(impl_->sh2D) * static_cast<size_t>(cfg.s2D) * sizeof(float) : 0ULL) +
		sizeof(SubtomoSliceParams);

	const size_t vol_fs_elems = static_cast<size_t>(impl_->sh3D) * static_cast<size_t>(cfg.s3D) * static_cast<size_t>(cfg.s3D);
	const size_t vol_rs_elems = static_cast<size_t>(cfg.s3D) * static_cast<size_t>(cfg.s3D) * static_cast<size_t>(cfg.s3D);
	const size_t bytes_per_part_3d = cfg.do_stack2d ? 0ULL :
		(vol_fs_elems * (sizeof(cufftComplex) + 2 * sizeof(float)) + vol_rs_elems * sizeof(float));

	// Factor 1.6x to account for cuFFT workarea overhead
	const size_t bytes_per_particle =
		static_cast<size_t>(1.6 * static_cast<double>(static_cast<size_t>(cfg.fc) * bytes_per_slice_base + bytes_per_part_3d));

	if (bytes_per_particle == 0 || free_after_tomo < 64ULL * 1024ULL * 1024ULL)
	{
		return failCleanup("insufficient free VRAM after tomogram upload");
	}

	int B = static_cast<int>(vram_budget / std::max<size_t>(1, bytes_per_particle));
	if (B > 64) B = 64;
	if (B > num_particles) B = num_particles;
	if (B < 1) B = 1;

	// Also cap double-buffered pinned host staging memory to <= 512 MiB
	const size_t host_bytes_per_particle = cfg.do_stack2d
		? (static_cast<size_t>(cfg.fc) * static_cast<size_t>(cfg.out2D) * static_cast<size_t>(cfg.out2D) * sizeof(float))
		: (vol_rs_elems * sizeof(float)
		   + (cfg.need_ctf_vol ? vol_fs_elems * sizeof(float) : 0ULL)
		   + (cfg.need_mult_vol ? vol_fs_elems * sizeof(float) : 0ULL));

	const size_t max_host_staging_bytes = 512ULL * 1024ULL * 1024ULL;
	if (host_bytes_per_particle > 0)
	{
		const int max_B_host = static_cast<int>(max_host_staging_bytes / (2ULL * host_bytes_per_particle));
		if (max_B_host >= 1 && B > max_B_host)
		{
			B = max_B_host;
		}
	}

	// Ensure max_batch_slices stays well within safe limits
	if (cfg.fc > 0 && B * cfg.fc > 32768)
	{
		B = std::max(1, 32768 / cfg.fc);
	}

	// Attempt allocation, halving B on allocation failure before giving up
	bool allocated = false;
	while (B >= 1)
	{
		const int S = B * cfg.fc;
		impl_->max_batch_particles = B;
		impl_->max_batch_slices = S;

		bool ok = true;
		auto tryDevAlloc = [&](void** ptr, size_t bytes) {
			if (!ok || bytes == 0) return;
			if (cudaMalloc(ptr, bytes) != cudaSuccess)
			{
				*ptr = nullptr;
				cudaGetLastError();
				ok = false;
			}
		};
		auto tryHostAlloc = [&](void** ptr, size_t bytes) {
			if (!ok || bytes == 0) return;
			if (cudaMallocHost(ptr, bytes) != cudaSuccess)
			{
				*ptr = nullptr;
				cudaGetLastError();
				ok = false;
			}
		};

		const size_t rs_s02d_bytes = static_cast<size_t>(S) * static_cast<size_t>(cfg.s02D) * static_cast<size_t>(cfg.s02D) * sizeof(float);
		const size_t fs_s02d_bytes = static_cast<size_t>(S) * static_cast<size_t>(impl_->sh02D) * static_cast<size_t>(cfg.s02D) * sizeof(cufftComplex);
		const size_t fs_s2d_bytes = static_cast<size_t>(S) * static_cast<size_t>(impl_->sh2D) * static_cast<size_t>(cfg.s2D) * sizeof(cufftComplex);
		const size_t rs_s2d_bytes = static_cast<size_t>(S) * static_cast<size_t>(cfg.s2D) * static_cast<size_t>(cfg.s2D) * sizeof(float);

		tryDevAlloc(reinterpret_cast<void**>(&impl_->d_slices), static_cast<size_t>(S) * sizeof(SubtomoSliceParams));
		tryHostAlloc(reinterpret_cast<void**>(&impl_->h_slices_pinned), static_cast<size_t>(S) * sizeof(SubtomoSliceParams));
		tryDevAlloc(reinterpret_cast<void**>(&impl_->d_rs_s02d), rs_s02d_bytes);
		tryDevAlloc(reinterpret_cast<void**>(&impl_->d_fs_s02d), fs_s02d_bytes);
		if (impl_->alias_fs_s2d)
		{
			impl_->d_fs_s2d = impl_->d_fs_s02d;
		}
		else
		{
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_fs_s2d), fs_s2d_bytes);
		}
		if (impl_->need_real_s2d)
		{
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_rs_s2d), rs_s2d_bytes);
		}

		if (cfg.do_stack2d)
		{
			const size_t out_bytes = static_cast<size_t>(S) * static_cast<size_t>(cfg.out2D) * static_cast<size_t>(cfg.out2D) * sizeof(float);
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_out_crop), out_bytes);
			tryHostAlloc(reinterpret_cast<void**>(&impl_->h_stack2d[0]), out_bytes);
			tryHostAlloc(reinterpret_cast<void**>(&impl_->h_stack2d[1]), out_bytes);
		}
		else
		{
			const size_t w_bytes = static_cast<size_t>(S) * static_cast<size_t>(impl_->sh2D) * static_cast<size_t>(cfg.s2D) * sizeof(float);
			const size_t vfs_bytes = static_cast<size_t>(B) * vol_fs_elems * sizeof(cufftComplex);
			const size_t vct_bytes = static_cast<size_t>(B) * vol_fs_elems * sizeof(float);
			const size_t vrs_bytes = static_cast<size_t>(B) * vol_rs_elems * sizeof(float);

			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_weight_s2d), w_bytes);
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_vol_fs), vfs_bytes);
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_vol_ctf), vct_bytes);
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_vol_mult), vct_bytes);
			tryDevAlloc(reinterpret_cast<void**>(&impl_->d_vol_rs), vrs_bytes);

			for (int slot = 0; slot < 2; slot++)
			{
				tryHostAlloc(reinterpret_cast<void**>(&impl_->h_vol_data[slot]), vrs_bytes);
				if (cfg.need_ctf_vol)
					tryHostAlloc(reinterpret_cast<void**>(&impl_->h_vol_ctf[slot]), vct_bytes);
				if (cfg.need_mult_vol)
					tryHostAlloc(reinterpret_cast<void**>(&impl_->h_vol_mult[slot]), vct_bytes);
			}
		}

		// Create batched cuFFT plans
		if (ok)
		{
			int n0[2] = {cfg.s02D, cfg.s02D};
			int in0[2] = {cfg.s02D, cfg.s02D};
			int on0[2] = {cfg.s02D, impl_->sh02D};
			if (cufftPlanMany(&impl_->plan_r2c_s02d, 2, n0,
					in0, 1, cfg.s02D * cfg.s02D,
					on0, 1, cfg.s02D * impl_->sh02D,
					CUFFT_R2C, S) == CUFFT_SUCCESS)
			{
				impl_->has_plan_r2c_s02d = true;
				if (cufftSetStream(impl_->plan_r2c_s02d, impl_->stream) != CUFFT_SUCCESS) ok = false;
			}
			else
			{
				ok = false;
			}
		}

		if (ok && impl_->need_real_s2d)
		{
			int n2[2] = {cfg.s2D, cfg.s2D};
			int in2[2] = {cfg.s2D, impl_->sh2D};
			int on2[2] = {cfg.s2D, cfg.s2D};
			if (cufftPlanMany(&impl_->plan_c2r_s2d, 2, n2,
					in2, 1, cfg.s2D * impl_->sh2D,
					on2, 1, cfg.s2D * cfg.s2D,
					CUFFT_C2R, S) == CUFFT_SUCCESS)
			{
				impl_->has_plan_c2r_s2d = true;
				if (cufftSetStream(impl_->plan_c2r_s2d, impl_->stream) != CUFFT_SUCCESS) ok = false;
			}
			else
			{
				ok = false;
			}
		}

		if (ok && !cfg.do_stack2d && (cfg.do_circle_crop || cfg.do_gridding_precorrection))
		{
			int n2[2] = {cfg.s2D, cfg.s2D};
			int in2[2] = {cfg.s2D, cfg.s2D};
			int on2[2] = {cfg.s2D, impl_->sh2D};
			if (cufftPlanMany(&impl_->plan_r2c_s2d, 2, n2,
					in2, 1, cfg.s2D * cfg.s2D,
					on2, 1, cfg.s2D * impl_->sh2D,
					CUFFT_R2C, S) == CUFFT_SUCCESS)
			{
				impl_->has_plan_r2c_s2d = true;
				if (cufftSetStream(impl_->plan_r2c_s2d, impl_->stream) != CUFFT_SUCCESS) ok = false;
			}
			else
			{
				ok = false;
			}
		}

		if (ok && !cfg.do_stack2d)
		{
			int n3[3] = {cfg.s3D, cfg.s3D, cfg.s3D};
			int in3[3] = {cfg.s3D, cfg.s3D, impl_->sh3D};
			int on3[3] = {cfg.s3D, cfg.s3D, cfg.s3D};
			if (cufftPlanMany(&impl_->plan_c2r_3d, 3, n3,
					in3, 1, static_cast<int>(vol_fs_elems),
					on3, 1, static_cast<int>(vol_rs_elems),
					CUFFT_C2R, B) == CUFFT_SUCCESS)
			{
				impl_->has_plan_c2r_3d = true;
				if (cufftSetStream(impl_->plan_c2r_3d, impl_->stream) != CUFFT_SUCCESS) ok = false;
			}
			else
			{
				ok = false;
			}
		}

		if (ok)
		{
			// Zero FFT scratch buffers once so any unused tail slots in partial batches are clean
			cudaMemsetAsync(impl_->d_rs_s02d, 0, rs_s02d_bytes, impl_->stream);
			cudaMemsetAsync(impl_->d_fs_s02d, 0, fs_s02d_bytes, impl_->stream);
			if (!impl_->alias_fs_s2d && impl_->d_fs_s2d)
				cudaMemsetAsync(impl_->d_fs_s2d, 0, fs_s2d_bytes, impl_->stream);
			if (impl_->d_vol_fs)
				cudaMemsetAsync(impl_->d_vol_fs, 0, static_cast<size_t>(B) * vol_fs_elems * sizeof(cufftComplex), impl_->stream);

			if (cudaStreamSynchronize(impl_->stream) == cudaSuccess)
			{
				allocated = true;
				break;
			}
		}

		// Failed at this B: free batch resources only and retry with B / 2
		if (impl_->has_plan_r2c_s02d) { cufftDestroy(impl_->plan_r2c_s02d); impl_->has_plan_r2c_s02d = false; }
		if (impl_->has_plan_c2r_s2d) { cufftDestroy(impl_->plan_c2r_s2d); impl_->has_plan_c2r_s2d = false; }
		if (impl_->has_plan_r2c_s2d) { cufftDestroy(impl_->plan_r2c_s2d); impl_->has_plan_r2c_s2d = false; }
		if (impl_->has_plan_c2r_3d) { cufftDestroy(impl_->plan_c2r_3d); impl_->has_plan_c2r_3d = false; }
		if (impl_->d_slices) { cudaFree(impl_->d_slices); impl_->d_slices = nullptr; }
		if (impl_->d_rs_s02d) { cudaFree(impl_->d_rs_s02d); impl_->d_rs_s02d = nullptr; }
		if (impl_->d_fs_s2d && !impl_->alias_fs_s2d) { cudaFree(impl_->d_fs_s2d); }
		impl_->d_fs_s2d = nullptr;
		if (impl_->d_fs_s02d) { cudaFree(impl_->d_fs_s02d); impl_->d_fs_s02d = nullptr; }
		if (impl_->d_rs_s2d) { cudaFree(impl_->d_rs_s2d); impl_->d_rs_s2d = nullptr; }
		if (impl_->d_out_crop) { cudaFree(impl_->d_out_crop); impl_->d_out_crop = nullptr; }
		if (impl_->d_weight_s2d) { cudaFree(impl_->d_weight_s2d); impl_->d_weight_s2d = nullptr; }
		if (impl_->d_vol_fs) { cudaFree(impl_->d_vol_fs); impl_->d_vol_fs = nullptr; }
		if (impl_->d_vol_ctf) { cudaFree(impl_->d_vol_ctf); impl_->d_vol_ctf = nullptr; }
		if (impl_->d_vol_mult) { cudaFree(impl_->d_vol_mult); impl_->d_vol_mult = nullptr; }
		if (impl_->d_vol_rs) { cudaFree(impl_->d_vol_rs); impl_->d_vol_rs = nullptr; }
		for (int i = 0; i < 2; i++)
		{
			if (impl_->h_stack2d[i]) { cudaFreeHost(impl_->h_stack2d[i]); impl_->h_stack2d[i] = nullptr; }
			if (impl_->h_vol_data[i]) { cudaFreeHost(impl_->h_vol_data[i]); impl_->h_vol_data[i] = nullptr; }
			if (impl_->h_vol_ctf[i]) { cudaFreeHost(impl_->h_vol_ctf[i]); impl_->h_vol_ctf[i] = nullptr; }
			if (impl_->h_vol_mult[i]) { cudaFreeHost(impl_->h_vol_mult[i]); impl_->h_vol_mult[i] = nullptr; }
		}
		if (impl_->h_slices_pinned) { cudaFreeHost(impl_->h_slices_pinned); impl_->h_slices_pinned = nullptr; }
		cudaGetLastError();

		if (B == 1) break;
		B /= 2;
	}

	if (!allocated)
	{
		return failCleanup("failed to allocate GPU batch workspace / cuFFT plans");
	}

	return true;
}

void TomoSubtomoGpuRunner::runBatch(
	int slot,
	int batch_particles,
	const SubtomoSliceParams* h_slices,
	int num_slices)
{
	if (batch_particles <= 0 || num_slices <= 0) return;

	const SubtomoGpuConfig& cfg = impl_->cfg;
	const int s_slot = slot & 1;

	// Stage slice descriptors through pinned host buffer and H2D
	const size_t slices_bytes = static_cast<size_t>(num_slices) * sizeof(SubtomoSliceParams);
	std::memcpy(impl_->h_slices_pinned, h_slices, slices_bytes);
	checkCuda(cudaMemcpyAsync(
		impl_->d_slices, impl_->h_slices_pinned, slices_bytes,
		cudaMemcpyHostToDevice, impl_->stream), "H2D slices");

	// Kernel 1: Extract squares + optional precrop + center shift
	if (cfg.do_circle_precrop)
	{
		k_extract_precrop_center_shift<<<num_slices, 256, 0, impl_->stream>>>(
			impl_->d_tomo_stack, impl_->d_slices, impl_->d_rs_s02d,
			cfg.w0, cfg.h0, cfg.s02D, num_slices);
	}
	else
	{
		const int n_pix0 = cfg.s02D * cfg.s02D;
		const int gy = std::min((n_pix0 + 255) / 256, 65535);
		const dim3 grid(num_slices, gy);
		k_extract_center_shift<<<grid, 256, 0, impl_->stream>>>(
			impl_->d_tomo_stack, impl_->d_slices, impl_->d_rs_s02d,
			cfg.w0, cfg.h0, cfg.s02D, num_slices);
	}
	checkCuda(cudaGetLastError(), "k_extract");

	// Batched 2D R2C FFT (s02D x s02D)
	checkCufft(cufftExecR2C(impl_->plan_r2c_s02d, impl_->d_rs_s02d, impl_->d_fs_s02d), "cufftExecR2C s02D");

	// Kernel 2: Fourier crop + norm + shiftStack + CTF + dose + aberrations + whiten + decenter
	const int binning_is_one = (cfg.binning == 1.0) ? 1 : 0;
	const float r2c_scale = binning_is_one
		? (1.0f / static_cast<float>(cfg.s02D))
		: (1.0f / (static_cast<float>(cfg.s02D) * static_cast<float>(cfg.binning)));
	const int apply_decenter = impl_->need_real_s2d ? 1 : 0;

	{
		const int n_pix2 = cfg.s2D * impl_->sh2D;
		const dim3 grid(num_slices, (n_pix2 + 255) / 256);
		k_fourier_process<<<grid, 256, 0, impl_->stream>>>(
			impl_->d_fs_s02d,
			impl_->d_fs_s2d,
			cfg.do_stack2d ? nullptr : impl_->d_weight_s2d,
			impl_->d_slices,
			impl_->d_dose_weights,
			impl_->d_noise_weights,
			impl_->d_sym_aberr,
			impl_->d_antisym_aberr,
			cfg.s02D,
			impl_->sh02D,
			cfg.s2D,
			impl_->sh2D,
			cfg.binning,
			cfg.binned_pixel_size,
			r2c_scale,
			cfg.sign,
			binning_is_one,
			cfg.do_stack2d ? 1 : 0,
			cfg.do_ctf ? 1 : 0,
			apply_decenter,
			num_slices);
		checkCuda(cudaGetLastError(), "k_fourier_process");
	}

	if (impl_->need_real_s2d)
	{
		// Batched 2D C2R FFT (s2D x s2D)
		checkCufft(cufftExecC2R(impl_->plan_c2r_s2d, impl_->d_fs_s2d, impl_->d_rs_s2d), "cufftExecC2R s2D");

		// Kernel 3: C2R norm + optional cropCircle + optional griddingPreCorrect +
		// unpadCenter2D_full (stack2d) or center-shift into d_rs_s02d (3D mode)
		const double crop_boundary = cfg.do_narrow_circle_crop ? static_cast<double>(cfg.boundary) : 0.0;
		float* k3_dst = cfg.do_stack2d ? impl_->d_out_crop : impl_->d_rs_s02d;

		k_post_c2r_crop_grid<<<num_slices, 256, 0, impl_->stream>>>(
			impl_->d_rs_s2d,
			k3_dst,
			cfg.s2D,
			cfg.boundary,
			cfg.out2D,
			cfg.do_stack2d ? 1 : 0,
			cfg.do_circle_crop ? 1 : 0,
			crop_boundary,
			cfg.do_gridding_precorrection ? 1 : 0,
			num_slices);
		checkCuda(cudaGetLastError(), "k_post_c2r_crop_grid");
	}

	if (cfg.do_stack2d)
	{
		const size_t out_bytes =
			static_cast<size_t>(num_slices) * static_cast<size_t>(cfg.out2D)
			* static_cast<size_t>(cfg.out2D) * sizeof(float);
		checkCuda(cudaMemcpyAsync(
			impl_->h_stack2d[s_slot], impl_->d_out_crop, out_bytes,
			cudaMemcpyDeviceToHost, impl_->stream), "D2H stack2d");
	}
	else
	{
		const bool did_real_roundtrip = (cfg.do_circle_crop || cfg.do_gridding_precorrection);
		if (did_real_roundtrip)
		{
			checkCufft(cufftExecR2C(impl_->plan_r2c_s2d, impl_->d_rs_s02d, impl_->d_fs_s2d), "cufftExecR2C s2D");
		}

		const size_t vol_fs_elems =
			static_cast<size_t>(impl_->sh3D) * static_cast<size_t>(cfg.s3D) * static_cast<size_t>(cfg.s3D);
		const size_t vol_rs_elems =
			static_cast<size_t>(cfg.s3D) * static_cast<size_t>(cfg.s3D) * static_cast<size_t>(cfg.s3D);

		checkCuda(cudaMemsetAsync(
			impl_->d_vol_fs, 0, static_cast<size_t>(batch_particles) * vol_fs_elems * sizeof(cufftComplex),
			impl_->stream), "memset d_vol_fs");
		checkCuda(cudaMemsetAsync(
			impl_->d_vol_ctf, 0, static_cast<size_t>(batch_particles) * vol_fs_elems * sizeof(float),
			impl_->stream), "memset d_vol_ctf");
		checkCuda(cudaMemsetAsync(
			impl_->d_vol_mult, 0, static_cast<size_t>(batch_particles) * vol_fs_elems * sizeof(float),
			impl_->stream), "memset d_vol_mult");

		// Kernel 4: 3D trilinear scatter
		{
			const int n_pix2 = cfg.s2D * impl_->sh2D;
			const dim3 grid(num_slices, (n_pix2 + 255) / 256);
			const float data_fft_inv_scale = did_real_roundtrip ? (1.0f / static_cast<float>(cfg.s2D)) : 1.0f;
			k_backproject_slices_3d<<<grid, 256, 0, impl_->stream>>>(
				impl_->d_fs_s2d,
				impl_->d_weight_s2d,
				impl_->d_slices,
				impl_->d_x_ranges,
				impl_->d_vol_fs,
				impl_->d_vol_ctf,
				impl_->d_vol_mult,
				cfg.s2D,
				impl_->sh2D,
				cfg.s3D,
				impl_->sh3D,
				data_fft_inv_scale,
				num_slices);
			checkCuda(cudaGetLastError(), "k_backproject_slices_3d");
		}

		// Kernel 5: Centering::shiftInSitu + normfft + 3D C2R FFT::Both norm
		{
			const float normfft =
				static_cast<float>(cfg.s2D) / (static_cast<float>(cfg.s3D) * sqrtf(static_cast<float>(cfg.binning)));
			const float eff_normfft = (fabs(static_cast<double>(normfft) - 1.0) > 0.0001) ? normfft : 1.0f;
			const float fft3d_inv = static_cast<float>(1.0 / sqrt(static_cast<double>(vol_rs_elems)));
			const float scale_total = eff_normfft * fft3d_inv;

			const size_t total_elems = static_cast<size_t>(batch_particles) * vol_fs_elems;
			const int blocks = static_cast<int>((total_elems + 255ULL) / 256ULL);
			k_shift_and_scale_3d<<<blocks, 256, 0, impl_->stream>>>(
				impl_->d_vol_fs, cfg.s3D, impl_->sh3D, scale_total, batch_particles);
			checkCuda(cudaGetLastError(), "k_shift_and_scale_3d");
		}

		// Batched 3D C2R FFT
		checkCufft(cufftExecC2R(impl_->plan_c2r_3d, impl_->d_vol_fs, impl_->d_vol_rs), "cufftExecC2R 3D");

		// D2H results into pinned staging buffers
		checkCuda(cudaMemcpyAsync(
			impl_->h_vol_data[s_slot], impl_->d_vol_rs,
			static_cast<size_t>(batch_particles) * vol_rs_elems * sizeof(float),
			cudaMemcpyDeviceToHost, impl_->stream), "D2H vol_rs");

		if (cfg.need_ctf_vol && impl_->h_vol_ctf[s_slot])
		{
			checkCuda(cudaMemcpyAsync(
				impl_->h_vol_ctf[s_slot], impl_->d_vol_ctf,
				static_cast<size_t>(batch_particles) * vol_fs_elems * sizeof(float),
				cudaMemcpyDeviceToHost, impl_->stream), "D2H vol_ctf");
		}

		if (cfg.need_mult_vol && impl_->h_vol_mult[s_slot])
		{
			checkCuda(cudaMemcpyAsync(
				impl_->h_vol_mult[s_slot], impl_->d_vol_mult,
				static_cast<size_t>(batch_particles) * vol_fs_elems * sizeof(float),
				cudaMemcpyDeviceToHost, impl_->stream), "D2H vol_mult");
		}
	}

	checkCuda(cudaStreamSynchronize(impl_->stream), "cudaStreamSynchronize");
}

} // namespace relion_tomo

#endif // _CUDA_ENABLED
