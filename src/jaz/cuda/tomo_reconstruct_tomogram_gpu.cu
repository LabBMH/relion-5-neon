/***************************************************************************
 *
 * CUDA GPU acceleration for relion_tomo_reconstruct_tomogram[_mpi]:
 *  - Batched 2D cuFFT CTF modulation (applyCtf)
 *  - Z-slab-tiled real-space backprojection (backproject & backprojectPsf)
 *    with explicit software FP64 bilinear interpolation and FP64 accumulation
 *  - GPU 3D Wiener deconvolution (correct3D_RS) with automatic VRAM gating
 *
 ***************************************************************************/

#include "tomo_reconstruct_tomogram_gpu.h"
#include <src/error.h>

#ifdef _CUDA_ENABLED

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#define TOMO_RECON_PI 3.14159265358979323846
#define TOMO_RECON_PROJ_TILE 128

namespace relion_tomo
{
namespace
{

constexpr size_t kSafetyMarginBytes = 128ULL << 20;

inline void setFailReason(std::string* out, const std::string& msg)
{
	if (out != nullptr) *out = msg;
}

class ScopedDeviceGuard
{
public:
	explicit ScopedDeviceGuard(int dev_id) : prev_dev_(0), target_dev_(0), has_prev_(false), ok_(false)
	{
		has_prev_ = (cudaGetDevice(&prev_dev_) == cudaSuccess);
		if (cudaSetDevice(dev_id) == cudaSuccess)
		{
			target_dev_ = dev_id;
			ok_ = true;
		}
		else
		{
			cudaGetLastError();
		}
	}

	~ScopedDeviceGuard()
	{
		if (has_prev_ && (!ok_ || prev_dev_ != target_dev_))
		{
			cudaSetDevice(prev_dev_);
		}
	}

	bool ok() const { return ok_; }

private:
	int prev_dev_;
	int target_dev_;
	bool has_prev_;
	bool ok_;
};

inline size_t queryUsableVramBytes(size_t min_free_gpu_bytes)
{
	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
	{
		cudaGetLastError();
		return 0;
	}
	const size_t reserve = min_free_gpu_bytes + kSafetyMarginBytes;
	return (free_b > reserve) ? (free_b - reserve) : 0;
}

struct TomoReconPsfProj
{
	double r00, r01, r02, r03;
	double r10, r11, r12, r13;
	double ox, oy;
};

__device__ __forceinline__ double devGetTaperWeight2D(
	double x, double y, int w, int h, double falloff, double dist)
{
	double wx = 1.0;
	double wy = 1.0;

	if (x < dist)
	{
		return 0.0;
	}
	else if (x < dist + falloff)
	{
		wx *= (1.0 - cos(TOMO_RECON_PI * (x + 1.0 - dist) / falloff)) * 0.5;
	}

	const double wd = static_cast<double>(w);
	if (x >= wd - dist)
	{
		return 0.0;
	}
	if (x >= wd - dist - falloff)
	{
		wx *= (1.0 - cos(TOMO_RECON_PI * (wd - dist - x) / falloff)) * 0.5;
	}

	if (y < dist)
	{
		return 0.0;
	}
	else if (y < dist + falloff)
	{
		wy *= (1.0 - cos(TOMO_RECON_PI * (y + 1.0 - dist) / falloff)) * 0.5;
	}

	const double hd = static_cast<double>(h);
	if (y >= hd - dist)
	{
		return 0.0;
	}
	if (y >= hd - dist - falloff)
	{
		wy *= (1.0 - cos(TOMO_RECON_PI * (hd - dist - y) / falloff)) * 0.5;
	}

	return wx * wy;
}

__device__ __forceinline__ float devEvalCtfApply(
	const TomoReconCtfParams& p,
	int x,
	int y,
	int h,
	double inv_box_x,
	double inv_box_y)
{
	double xA = static_cast<double>(x) * inv_box_x;
	double yA = static_cast<double>(y < h / 2 ? y : y - h) * inv_box_y;

	if (p.has_mag)
	{
		const double Xd = p.m00 * xA + p.m01 * yA;
		const double Yd = p.m10 * xA + p.m11 * yA;
		xA = Xd;
		yA = Yd;
	}

	const double u2 = xA * xA + yA * yA;
	const double u4 = u2 * u2;
	const double gamma = p.K1 * (p.Axx * xA * xA + 2.0 * p.Axy * xA * yA + p.Ayy * yA * yA)
	                   + p.K2 * u4 - p.K5 - p.K3;

	double retval = (fabs(gamma) < (TOMO_RECON_PI * 0.5)) ? 1.0 : -sin(gamma);
	retval *= p.scale;

	if (fabs(retval) < 1e-8)
	{
		retval = ((retval >= 0.0) ? 1.0 : -1.0) * 1e-8;
	}

	return static_cast<float>(retval);
}

__global__ void k_applyCtf2DBatch(
	cufftComplex* __restrict__ d_frameFS,
	cufftComplex* __restrict__ d_psfFS,
	const TomoReconCtfParams* __restrict__ d_ctfs,
	int f0,
	int cur_batch,
	int wh,
	int h,
	double inv_box_x,
	double inv_box_y,
	double inv_sqrtN)
{
	const size_t plane = static_cast<size_t>(wh) * static_cast<size_t>(h);
	const size_t total = static_cast<size_t>(cur_batch) * plane;
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);

	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < total;
	     idx += stride)
	{
		const int f_local = static_cast<int>(idx / plane);
		const size_t rem = idx - static_cast<size_t>(f_local) * plane;
		const int y = static_cast<int>(rem / static_cast<size_t>(wh));
		const int x = static_cast<int>(rem - static_cast<size_t>(y) * static_cast<size_t>(wh));

		const TomoReconCtfParams p = d_ctfs[f0 + f_local];
		const float c = devEvalCtfApply(p, x, y, h, inv_box_x, inv_box_y);

		cufftComplex v = d_frameFS[idx];
		const float vr = static_cast<float>(static_cast<double>(v.x) * inv_sqrtN) * c;
		const float vi = static_cast<float>(static_cast<double>(v.y) * inv_sqrtN) * c;
		d_frameFS[idx].x = vr;
		d_frameFS[idx].y = vi;

		if (d_psfFS != nullptr)
		{
			d_psfFS[idx].x = c * c;
			d_psfFS[idx].y = 0.0f;
		}
	}
}

__global__ void k_scaleReal1D(
	float* __restrict__ d_buf,
	size_t n_elems,
	double scale)
{
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < n_elems;
	     idx += stride)
	{
		d_buf[idx] = static_cast<float>(static_cast<double>(d_buf[idx]) * scale);
	}
}

template <bool DO_TAPER, bool ACCUMULATE>
__global__ void k_backprojectSlab(
	const float* __restrict__ d_stack,
	int sx,
	int sy,
	int fc,
	const TomoReconProj2x4* __restrict__ d_proj,
	float* __restrict__ d_slab,
	int nx,
	int ny,
	int z0,
	int cur_z,
	double origin_x,
	double origin_y,
	double origin_z,
	double spacing,
	double taperFalloff,
	double taperDist)
{
	__shared__ TomoReconProj2x4 s_proj[TOMO_RECON_PROJ_TILE];

	const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
	const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
	const int z_local = static_cast<int>(blockIdx.z);
	const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);

	const bool valid = (x < nx) && (y < ny) && (z_local < cur_z);

	const double wx = origin_x + static_cast<double>(x) * spacing;
	const double wy = origin_y + static_cast<double>(y) * spacing;
	const double wz = origin_z + static_cast<double>(z0 + z_local) * spacing;

	const double sxd = static_cast<double>(sx);
	const double syd = static_cast<double>(sy);
	const size_t frame_stride = static_cast<size_t>(sx) * static_cast<size_t>(sy);

	double sum = 0.0;
	double wgh = 0.0;
	double taperMax = 0.0;

	for (int f_base = 0; f_base < fc; f_base += TOMO_RECON_PROJ_TILE)
	{
		const int tile_len = (fc - f_base < TOMO_RECON_PROJ_TILE) ? (fc - f_base) : TOMO_RECON_PROJ_TILE;
		if (tid < tile_len)
		{
			s_proj[tid] = d_proj[f_base + tid];
		}
		__syncthreads();

		if (valid)
		{
			for (int j = 0; j < tile_len; j++)
			{
				const TomoReconProj2x4 P = s_proj[j];
				const double pi_x = P.r00 * wx + P.r01 * wy + P.r02 * wz + P.r03;
				const double pi_y = P.r10 * wx + P.r11 * wy + P.r12 * wz + P.r13;

				if (pi_x >= 0.0 && pi_x < sxd && pi_y >= 0.0 && pi_y < syd)
				{
					if (DO_TAPER)
					{
						const double t = devGetTaperWeight2D(
							pi_x, pi_y, sx, sy, taperFalloff, taperDist);
						if (t > taperMax) taperMax = t;
					}

					// Explicit software bilinear interpolation (NO hardware texture filtering)
					int x0 = static_cast<int>(floor(pi_x));
					int y0 = static_cast<int>(floor(pi_y));
					int x1 = x0 + 1;
					int y1 = y0 + 1;

					const double xf = pi_x - static_cast<double>(x0);
					const double yf = pi_y - static_cast<double>(y0);

					if (x0 < 0) x0 = 0;
					if (x0 >= sx) x0 = sx - 1;
					if (x1 < 0) x1 = 0;
					if (x1 >= sx) x1 = sx - 1;
					if (y0 < 0) y0 = 0;
					if (y0 >= sy) y0 = sy - 1;
					if (y1 < 0) y1 = 0;
					if (y1 >= sy) y1 = sy - 1;

					const size_t base = static_cast<size_t>(f_base + j) * frame_stride;
					const size_t row0 = base + static_cast<size_t>(y0) * static_cast<size_t>(sx);
					const size_t row1 = base + static_cast<size_t>(y1) * static_cast<size_t>(sx);

					const double v00 = static_cast<double>(__ldg(&d_stack[row0 + x0]));
					const double v10 = static_cast<double>(__ldg(&d_stack[row0 + x1]));
					const double v01 = static_cast<double>(__ldg(&d_stack[row1 + x0]));
					const double v11 = static_cast<double>(__ldg(&d_stack[row1 + x1]));

					const double vx0 = (1.0 - xf) * v00 + xf * v10;
					const double vx1 = (1.0 - xf) * v01 + xf * v11;
					sum += (1.0 - yf) * vx0 + yf * vx1;
					wgh += 1.0;
				}
			}
		}
		__syncthreads();
	}

	if (valid)
	{
		if (DO_TAPER) sum *= taperMax;
		const float delta = (wgh > 0.0) ? static_cast<float>(sum / wgh) : 0.0f;
		const size_t out_idx =
			(static_cast<size_t>(z_local) * static_cast<size_t>(ny) + static_cast<size_t>(y)) *
			static_cast<size_t>(nx) + static_cast<size_t>(x);
		if (ACCUMULATE)
		{
			d_slab[out_idx] += delta;
		}
		else
		{
			d_slab[out_idx] = delta;
		}
	}
}

template <bool ACCUMULATE>
__global__ void k_backprojectPsfSlab(
	const TomoReconPsfProj* __restrict__ d_proj,
	int fc,
	float* __restrict__ d_slab,
	int nx,
	int ny,
	int z0,
	int cur_z,
	double spacing)
{
	__shared__ TomoReconPsfProj s_proj[TOMO_RECON_PROJ_TILE];

	const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
	const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
	const int z_local = static_cast<int>(blockIdx.z);
	const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);

	const bool valid = (x < nx) && (y < ny) && (z_local < cur_z);

	const double wx = static_cast<double>(x);
	const double wy = static_cast<double>(y);
	const double wz = static_cast<double>(z0 + z_local);

	double sum = 0.0;

	for (int f_base = 0; f_base < fc; f_base += TOMO_RECON_PROJ_TILE)
	{
		const int tile_len = (fc - f_base < TOMO_RECON_PROJ_TILE) ? (fc - f_base) : TOMO_RECON_PROJ_TILE;
		if (tid < tile_len)
		{
			s_proj[tid] = d_proj[f_base + tid];
		}
		__syncthreads();

		if (valid)
		{
			for (int j = 0; j < tile_len; j++)
			{
				const TomoReconPsfProj P = s_proj[j];
				const double pi_x = P.r00 * wx + P.r01 * wy + P.r02 * wz + P.r03;
				const double pi_y = P.r10 * wx + P.r11 * wy + P.r12 * wz + P.r13;

				const double dx = (pi_x - P.ox) * spacing;
				const double dy = (pi_y - P.oy) * spacing;

				const double ax = 1.0 - fabs(dx);
				const double ay = 1.0 - fabs(dy);
				if (ax > 0.0 && ay > 0.0)
				{
					sum += ax * ay;
				}
			}
		}
		__syncthreads();
	}

	if (valid)
	{
		const float delta = static_cast<float>(sum);
		const size_t out_idx =
			(static_cast<size_t>(z_local) * static_cast<size_t>(ny) + static_cast<size_t>(y)) *
			static_cast<size_t>(nx) + static_cast<size_t>(x);
		if (ACCUMULATE)
		{
			d_slab[out_idx] += delta;
		}
		else
		{
			d_slab[out_idx] = delta;
		}
	}
}

__global__ void k_wienerDivide3D(
	cufftComplex* __restrict__ d_dataFS,
	const cufftComplex* __restrict__ d_psfFS,
	size_t n_cplx,
	double inv_sqrtN,
	double wiener_offset)
{
	const size_t stride = static_cast<size_t>(gridDim.x) * static_cast<size_t>(blockDim.x);
	for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	     idx < n_cplx;
	     idx += stride)
	{
		const cufftComplex p = d_psfFS[idx];
		const cufftComplex d = d_dataFS[idx];

		const double pr = static_cast<double>(p.x) * inv_sqrtN;
		const double pi = static_cast<double>(p.y) * inv_sqrtN;
		const double wa = hypot(pr, pi) + wiener_offset;

		double dr = static_cast<double>(d.x) * inv_sqrtN;
		double di = static_cast<double>(d.y) * inv_sqrtN;
		if (wa > 0.0)
		{
			dr /= wa;
			di /= wa;
		}

		d_dataFS[idx].x = static_cast<float>(dr);
		d_dataFS[idx].y = static_cast<float>(di);
	}
}

} // anonymous namespace

bool tomoGpuApplyCtf(
	float* h_stackAct,
	float* h_psfStack,
	int w,
	int h,
	int fc,
	double pixelSizeAct,
	const TomoReconCtfParams* h_ctfs,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	if (fc <= 0) return true;
	if (w < 2 || h <= 0 || h_stackAct == nullptr || h_ctfs == nullptr || pixelSizeAct <= 0.0)
	{
		setFailReason(fail_reason, "invalid arguments to tomoGpuApplyCtf");
		return false;
	}

	ScopedDeviceGuard dev_guard(gpu_dev_id);
	if (!dev_guard.ok())
	{
		setFailReason(fail_reason, "cudaSetDevice failed in tomoGpuApplyCtf");
		return false;
	}

	const size_t usable = queryUsableVramBytes(min_free_gpu_bytes);
	if (usable == 0)
	{
		setFailReason(fail_reason, "insufficient free VRAM in tomoGpuApplyCtf");
		return false;
	}

	const int wh = w / 2 + 1;
	const bool do_psf = (h_psfStack != nullptr);
	const size_t frame_real_elems = static_cast<size_t>(w) * static_cast<size_t>(h);
	const size_t frame_cplx_elems = static_cast<size_t>(wh) * static_cast<size_t>(h);
	const size_t frame_real_bytes = frame_real_elems * sizeof(float);
	const size_t frame_cplx_bytes = frame_cplx_elems * sizeof(cufftComplex);
	const size_t per_frame_bytes = frame_real_bytes + (do_psf ? 2ULL : 1ULL) * frame_cplx_bytes;
	const size_t ctfs_bytes = static_cast<size_t>(fc) * sizeof(TomoReconCtfParams);

	if (ctfs_bytes >= usable)
	{
		setFailReason(fail_reason, "insufficient VRAM for CTF parameter buffer");
		return false;
	}

	const size_t budget_50 = (usable - ctfs_bytes) / 2ULL;
	const size_t budget_75 = static_cast<size_t>((usable - ctfs_bytes) * 0.75);

	int batch_size = static_cast<int>(std::min<size_t>(
		static_cast<size_t>(fc),
		std::max<size_t>(1ULL, budget_50 / std::max<size_t>(1ULL, per_frame_bytes))));

	cufftHandle plan_r2c = 0;
	cufftHandle plan_c2r = 0;
	bool has_r2c = false;
	bool has_c2r = false;
	size_t ws_r2c = 0;
	size_t ws_c2r = 0;

	float* d_real = nullptr;
	cufftComplex* d_frameFS = nullptr;
	cufftComplex* d_psfFS = nullptr;
	TomoReconCtfParams* d_ctfs = nullptr;
	void* d_work = nullptr;

	auto cleanup = [&]()
	{
		if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
		if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
		if (d_work)    { cudaFree(d_work);    d_work = nullptr; }
		if (d_ctfs)    { cudaFree(d_ctfs);    d_ctfs = nullptr; }
		if (d_psfFS)   { cudaFree(d_psfFS);   d_psfFS = nullptr; }
		if (d_frameFS) { cudaFree(d_frameFS); d_frameFS = nullptr; }
		if (d_real)    { cudaFree(d_real);    d_real = nullptr; }
		cudaGetLastError();
	};

	const int nx_out = 2 * (wh - 1);
	const size_t frame_out_elems = static_cast<size_t>(nx_out) * static_cast<size_t>(h);

	bool plan_ok = false;
	while (batch_size >= 1)
	{
		long long int n_r2c[2] = { static_cast<long long int>(h), static_cast<long long int>(w) };
		long long int n_c2r[2] = { static_cast<long long int>(h), static_cast<long long int>(nx_out) };
		long long int r_embed[2] = { static_cast<long long int>(h), static_cast<long long int>(w) };
		long long int c_embed[2] = { static_cast<long long int>(h), static_cast<long long int>(wh) };
		const long long int rdist = static_cast<long long int>(frame_real_elems);
		const long long int cdist = static_cast<long long int>(frame_cplx_elems);

		ws_r2c = 0;
		ws_c2r = 0;

		bool ok = true;
		if (cufftCreate(&plan_r2c) != CUFFT_SUCCESS) ok = false;
		else has_r2c = true;
		if (ok && cufftSetAutoAllocation(plan_r2c, 0) != CUFFT_SUCCESS) ok = false;
		if (ok && cufftMakePlanMany64(plan_r2c, 2, n_r2c,
				r_embed, 1, rdist, c_embed, 1, cdist,
				CUFFT_R2C, batch_size, &ws_r2c) != CUFFT_SUCCESS) ok = false;

		if (ok)
		{
			if (cufftCreate(&plan_c2r) != CUFFT_SUCCESS) ok = false;
			else has_c2r = true;
		}
		if (ok && cufftSetAutoAllocation(plan_c2r, 0) != CUFFT_SUCCESS) ok = false;
		if (ok && cufftMakePlanMany64(plan_c2r, 2, n_c2r,
				c_embed, 1, cdist, r_embed, 1, rdist,
				CUFFT_C2R, batch_size, &ws_c2r) != CUFFT_SUCCESS) ok = false;

		if (ok)
		{
			const size_t ws_max = std::max(ws_r2c, ws_c2r);
			const size_t needed = static_cast<size_t>(batch_size) * per_frame_bytes + ws_max;
			const size_t lim = (batch_size > 1) ? budget_50 : budget_75;
			if (needed <= lim)
			{
				plan_ok = true;
				break;
			}
		}

		if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
		if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
		cudaGetLastError();

		if (batch_size == 1) break;
		batch_size = std::max(1, batch_size / 2);
	}

	if (!plan_ok)
	{
		cleanup();
		setFailReason(fail_reason, "2D cuFFT plan or VRAM budget exceeded in tomoGpuApplyCtf");
		return false;
	}

	const size_t ws_max = std::max(ws_r2c, ws_c2r);
	if (cudaMalloc(&d_real, static_cast<size_t>(batch_size) * frame_real_bytes) != cudaSuccess ||
	    cudaMalloc(&d_frameFS, static_cast<size_t>(batch_size) * frame_cplx_bytes) != cudaSuccess ||
	    (do_psf && cudaMalloc(&d_psfFS, static_cast<size_t>(batch_size) * frame_cplx_bytes) != cudaSuccess) ||
	    cudaMalloc(&d_ctfs, ctfs_bytes) != cudaSuccess ||
	    (ws_max > 0 && cudaMalloc(&d_work, ws_max) != cudaSuccess))
	{
		cleanup();
		setFailReason(fail_reason, "cudaMalloc failed in tomoGpuApplyCtf");
		return false;
	}

	if ((ws_r2c > 0 && cufftSetWorkArea(plan_r2c, d_work) != CUFFT_SUCCESS) ||
	    (ws_c2r > 0 && cufftSetWorkArea(plan_c2r, d_work) != CUFFT_SUCCESS))
	{
		cleanup();
		setFailReason(fail_reason, "cufftSetWorkArea failed in tomoGpuApplyCtf");
		return false;
	}

	if (cudaMemcpy(d_ctfs, h_ctfs, ctfs_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "H2D copy of CTF params failed in tomoGpuApplyCtf");
		return false;
	}

	const double inv_box_x = 1.0 / (pixelSizeAct * static_cast<double>(w));
	const double inv_box_y = 1.0 / (pixelSizeAct * static_cast<double>(h));
	const double inv_sqrtN_in = 1.0 / sqrt(static_cast<double>(frame_real_elems));
	const double inv_sqrtN_out = 1.0 / sqrt(static_cast<double>(frame_out_elems));
	const int threads = 256;

	for (int f0 = 0; f0 < fc; f0 += batch_size)
	{
		const int cur_batch = std::min(batch_size, fc - f0);
		const size_t real_elems = static_cast<size_t>(cur_batch) * frame_real_elems;
		const size_t cplx_elems = static_cast<size_t>(cur_batch) * frame_cplx_elems;
		const size_t host_off = static_cast<size_t>(f0) * frame_real_elems;

		if (cudaMemcpy(d_real, h_stackAct + host_off,
				real_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuApplyCtf fatal error: H2D copy of frame batch failed");
		}

		if (cufftExecR2C(plan_r2c, d_real, d_frameFS) != CUFFT_SUCCESS)
		{
			cleanup();
			REPORT_ERROR("tomoGpuApplyCtf fatal error: cufftExecR2C failed");
		}

		const int blocks_c = static_cast<int>(std::min<size_t>((cplx_elems + threads - 1) / threads, 65535ULL));
		k_applyCtf2DBatch<<<blocks_c, threads>>>(
			d_frameFS, d_psfFS, d_ctfs, f0, cur_batch,
			wh, h, inv_box_x, inv_box_y, inv_sqrtN_in);
		if (cudaGetLastError() != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuApplyCtf fatal error: k_applyCtf2DBatch launch failed");
		}

		if (nx_out < w)
		{
			if (cudaMemset(d_real, 0, real_elems * sizeof(float)) != cudaSuccess)
			{
				cleanup();
				REPORT_ERROR("tomoGpuApplyCtf fatal error: cudaMemset (frame) failed");
			}
		}

		if (cufftExecC2R(plan_c2r, d_frameFS, d_real) != CUFFT_SUCCESS)
		{
			cleanup();
			REPORT_ERROR("tomoGpuApplyCtf fatal error: cufftExecC2R (frame) failed");
		}

		const int blocks_r = static_cast<int>(std::min<size_t>((real_elems + threads - 1) / threads, 65535ULL));
		k_scaleReal1D<<<blocks_r, threads>>>(d_real, real_elems, inv_sqrtN_out);
		if (cudaGetLastError() != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuApplyCtf fatal error: k_scaleReal1D (frame) launch failed");
		}

		if (cudaMemcpy(h_stackAct + host_off, d_real,
				real_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuApplyCtf fatal error: D2H copy of stackAct batch failed");
		}

		if (do_psf)
		{
			if (nx_out < w)
			{
				if (cudaMemset(d_real, 0, real_elems * sizeof(float)) != cudaSuccess)
				{
					cleanup();
					REPORT_ERROR("tomoGpuApplyCtf fatal error: cudaMemset (psf) failed");
				}
			}

			if (cufftExecC2R(plan_c2r, d_psfFS, d_real) != CUFFT_SUCCESS)
			{
				cleanup();
				REPORT_ERROR("tomoGpuApplyCtf fatal error: cufftExecC2R (psf) failed");
			}

			k_scaleReal1D<<<blocks_r, threads>>>(d_real, real_elems, inv_sqrtN_out);
			if (cudaGetLastError() != cudaSuccess)
			{
				cleanup();
				REPORT_ERROR("tomoGpuApplyCtf fatal error: k_scaleReal1D (psf) launch failed");
			}

			if (cudaMemcpy(h_psfStack + host_off, d_real,
					real_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
			{
				cleanup();
				REPORT_ERROR("tomoGpuApplyCtf fatal error: D2H copy of psfStack batch failed");
			}
		}
	}

	if (cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		REPORT_ERROR("tomoGpuApplyCtf fatal error: cudaDeviceSynchronize failed");
	}

	cleanup();
	return true;
}

bool tomoGpuBackproject(
	const float* h_stack,
	int sx,
	int sy,
	int fc,
	const TomoReconProj2x4* h_proj,
	float* h_out,
	int nx,
	int ny,
	int nz,
	double origin_x,
	double origin_y,
	double origin_z,
	double spacing,
	double taperFalloff,
	double taperDist,
	bool accumulate,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	if (nx <= 0 || ny <= 0 || nz <= 0 || fc <= 0) return true;
	if (sx <= 0 || sy <= 0 || h_stack == nullptr || h_proj == nullptr || h_out == nullptr)
	{
		setFailReason(fail_reason, "invalid arguments to tomoGpuBackproject");
		return false;
	}

	ScopedDeviceGuard dev_guard(gpu_dev_id);
	if (!dev_guard.ok())
	{
		setFailReason(fail_reason, "cudaSetDevice failed in tomoGpuBackproject");
		return false;
	}

	const size_t usable = queryUsableVramBytes(min_free_gpu_bytes);
	const size_t stack_bytes = static_cast<size_t>(sx) * static_cast<size_t>(sy) * static_cast<size_t>(fc) * sizeof(float);
	const size_t proj_bytes = static_cast<size_t>(fc) * sizeof(TomoReconProj2x4);
	const size_t slice_elems = static_cast<size_t>(nx) * static_cast<size_t>(ny);
	const size_t slice_bytes = slice_elems * sizeof(float);

	if (usable == 0 || (stack_bytes + proj_bytes + slice_bytes) > static_cast<size_t>(usable * 0.85))
	{
		setFailReason(fail_reason, "insufficient free VRAM for stack + Z-slab in tomoGpuBackproject");
		return false;
	}

	float* d_stack = nullptr;
	TomoReconProj2x4* d_proj = nullptr;
	float* d_slab = nullptr;

	auto cleanup = [&]()
	{
		if (d_slab)  { cudaFree(d_slab);  d_slab = nullptr; }
		if (d_proj)  { cudaFree(d_proj);  d_proj = nullptr; }
		if (d_stack) { cudaFree(d_stack); d_stack = nullptr; }
		cudaGetLastError();
	};

	if (cudaMalloc(&d_stack, stack_bytes) != cudaSuccess ||
	    cudaMalloc(&d_proj, proj_bytes) != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "cudaMalloc failed for stack/proj in tomoGpuBackproject");
		return false;
	}

	if (cudaMemcpy(d_stack, h_stack, stack_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
	    cudaMemcpy(d_proj, h_proj, proj_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "H2D copy failed for stack/proj in tomoGpuBackproject");
		return false;
	}

	// Dynamically size Z-slab to <= 50% of remaining free VRAM (capped at 256 slices).
	const size_t usable_after = queryUsableVramBytes(min_free_gpu_bytes);
	const size_t slab_budget = usable_after / 2ULL;
	size_t slab_z = std::min<size_t>(
		static_cast<size_t>(nz),
		std::min<size_t>(256ULL, std::max<size_t>(1ULL, slab_budget / std::max<size_t>(1ULL, slice_bytes))));

	while (slab_z >= 1)
	{
		if (cudaMalloc(&d_slab, slab_z * slice_bytes) == cudaSuccess)
		{
			break;
		}
		cudaGetLastError();
		if (slab_z == 1)
		{
			cleanup();
			setFailReason(fail_reason, "cudaMalloc failed for Z-slab in tomoGpuBackproject");
			return false;
		}
		slab_z = std::max<size_t>(1ULL, slab_z / 2ULL);
	}

	const bool doTaper = (taperFalloff != 0.0 || taperDist != 0.0);
	const dim3 block(32, 8, 1);

	for (int z0 = 0; z0 < nz; z0 += static_cast<int>(slab_z))
	{
		const int cur_z = std::min(static_cast<int>(slab_z), nz - z0);
		const size_t slab_elems = static_cast<size_t>(cur_z) * slice_elems;
		const size_t host_off = static_cast<size_t>(z0) * slice_elems;

		if (accumulate)
		{
			if (cudaMemcpy(d_slab, h_out + host_off,
					slab_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				cleanup();
				REPORT_ERROR("tomoGpuBackproject fatal error: H2D copy of slab failed");
			}
		}

		const dim3 grid(
			static_cast<unsigned int>((nx + block.x - 1) / block.x),
			static_cast<unsigned int>((ny + block.y - 1) / block.y),
			static_cast<unsigned int>(cur_z));

		if (doTaper)
		{
			if (accumulate)
			{
				k_backprojectSlab<true, true><<<grid, block>>>(
					d_stack, sx, sy, fc, d_proj, d_slab,
					nx, ny, z0, cur_z,
					origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist);
			}
			else
			{
				k_backprojectSlab<true, false><<<grid, block>>>(
					d_stack, sx, sy, fc, d_proj, d_slab,
					nx, ny, z0, cur_z,
					origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist);
			}
		}
		else
		{
			if (accumulate)
			{
				k_backprojectSlab<false, true><<<grid, block>>>(
					d_stack, sx, sy, fc, d_proj, d_slab,
					nx, ny, z0, cur_z,
					origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist);
			}
			else
			{
				k_backprojectSlab<false, false><<<grid, block>>>(
					d_stack, sx, sy, fc, d_proj, d_slab,
					nx, ny, z0, cur_z,
					origin_x, origin_y, origin_z, spacing, taperFalloff, taperDist);
			}
		}

		if (cudaGetLastError() != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuBackproject fatal error: k_backprojectSlab launch failed");
		}

		if (cudaMemcpy(h_out + host_off, d_slab,
				slab_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuBackproject fatal error: D2H copy of slab failed");
		}
	}

	if (cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		REPORT_ERROR("tomoGpuBackproject fatal error: cudaDeviceSynchronize failed");
	}

	cleanup();
	return true;
}

bool tomoGpuBackprojectPsf(
	const TomoReconProj2x4* h_proj,
	int fc,
	float* h_psf,
	int nx,
	int ny,
	int nz,
	double spacing,
	bool accumulate,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	if (nx <= 0 || ny <= 0 || nz <= 0 || fc <= 0) return true;
	if (h_proj == nullptr || h_psf == nullptr)
	{
		setFailReason(fail_reason, "invalid arguments to tomoGpuBackprojectPsf");
		return false;
	}

	ScopedDeviceGuard dev_guard(gpu_dev_id);
	if (!dev_guard.ok())
	{
		setFailReason(fail_reason, "cudaSetDevice failed in tomoGpuBackprojectPsf");
		return false;
	}

	// Match RealSpaceBackprojection::backprojectPsf integer division (dest.xdim/2, dest.ydim/2, dest.zdim/2).
	const double cx = static_cast<double>(nx / 2);
	const double cy = static_cast<double>(ny / 2);
	const double cz = static_cast<double>(nz / 2);

	std::vector<TomoReconPsfProj> h_psf_proj(static_cast<size_t>(fc));
	for (int f = 0; f < fc; f++)
	{
		const TomoReconProj2x4& P = h_proj[f];
		TomoReconPsfProj& Q = h_psf_proj[static_cast<size_t>(f)];
		Q.r00 = P.r00; Q.r01 = P.r01; Q.r02 = P.r02; Q.r03 = P.r03;
		Q.r10 = P.r10; Q.r11 = P.r11; Q.r12 = P.r12; Q.r13 = P.r13;
		Q.ox = P.r00 * cx + P.r01 * cy + P.r02 * cz + P.r03;
		Q.oy = P.r10 * cx + P.r11 * cy + P.r12 * cz + P.r13;
	}

	const size_t usable = queryUsableVramBytes(min_free_gpu_bytes);
	const size_t proj_bytes = static_cast<size_t>(fc) * sizeof(TomoReconPsfProj);
	const size_t slice_elems = static_cast<size_t>(nx) * static_cast<size_t>(ny);
	const size_t slice_bytes = slice_elems * sizeof(float);

	if (usable == 0 || (proj_bytes + slice_bytes) > static_cast<size_t>(usable * 0.85))
	{
		setFailReason(fail_reason, "insufficient free VRAM in tomoGpuBackprojectPsf");
		return false;
	}

	TomoReconPsfProj* d_proj = nullptr;
	float* d_slab = nullptr;

	auto cleanup = [&]()
	{
		if (d_slab) { cudaFree(d_slab); d_slab = nullptr; }
		if (d_proj) { cudaFree(d_proj); d_proj = nullptr; }
		cudaGetLastError();
	};

	if (cudaMalloc(&d_proj, proj_bytes) != cudaSuccess ||
	    cudaMemcpy(d_proj, h_psf_proj.data(), proj_bytes, cudaMemcpyHostToDevice) != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "proj allocation/upload failed in tomoGpuBackprojectPsf");
		return false;
	}

	const size_t usable_after = queryUsableVramBytes(min_free_gpu_bytes);
	const size_t slab_budget = usable_after / 2ULL;
	size_t slab_z = std::min<size_t>(
		static_cast<size_t>(nz),
		std::min<size_t>(256ULL, std::max<size_t>(1ULL, slab_budget / std::max<size_t>(1ULL, slice_bytes))));

	while (slab_z >= 1)
	{
		if (cudaMalloc(&d_slab, slab_z * slice_bytes) == cudaSuccess)
		{
			break;
		}
		cudaGetLastError();
		if (slab_z == 1)
		{
			cleanup();
			setFailReason(fail_reason, "cudaMalloc failed for Z-slab in tomoGpuBackprojectPsf");
			return false;
		}
		slab_z = std::max<size_t>(1ULL, slab_z / 2ULL);
	}

	const dim3 block(32, 8, 1);

	for (int z0 = 0; z0 < nz; z0 += static_cast<int>(slab_z))
	{
		const int cur_z = std::min(static_cast<int>(slab_z), nz - z0);
		const size_t slab_elems = static_cast<size_t>(cur_z) * slice_elems;
		const size_t host_off = static_cast<size_t>(z0) * slice_elems;

		if (accumulate)
		{
			if (cudaMemcpy(d_slab, h_psf + host_off,
					slab_elems * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess)
			{
				cleanup();
				REPORT_ERROR("tomoGpuBackprojectPsf fatal error: H2D copy of slab failed");
			}
		}

		const dim3 grid(
			static_cast<unsigned int>((nx + block.x - 1) / block.x),
			static_cast<unsigned int>((ny + block.y - 1) / block.y),
			static_cast<unsigned int>(cur_z));

		if (accumulate)
		{
			k_backprojectPsfSlab<true><<<grid, block>>>(
				d_proj, fc, d_slab, nx, ny, z0, cur_z, spacing);
		}
		else
		{
			k_backprojectPsfSlab<false><<<grid, block>>>(
				d_proj, fc, d_slab, nx, ny, z0, cur_z, spacing);
		}

		if (cudaGetLastError() != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuBackprojectPsf fatal error: k_backprojectPsfSlab launch failed");
		}

		if (cudaMemcpy(h_psf + host_off, d_slab,
				slab_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
		{
			cleanup();
			REPORT_ERROR("tomoGpuBackprojectPsf fatal error: D2H copy of slab failed");
		}
	}

	if (cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		REPORT_ERROR("tomoGpuBackprojectPsf fatal error: cudaDeviceSynchronize failed");
	}

	cleanup();
	return true;
}

bool tomoGpuCorrect3D_RS(
	const float* h_data,
	const float* h_psf,
	float* h_out,
	int nx,
	int ny,
	int nz,
	double wiener_offset,
	int gpu_dev_id,
	size_t min_free_gpu_bytes,
	std::string* fail_reason)
{
	if (nx < 2 || ny <= 0 || nz <= 0 || h_data == nullptr || h_psf == nullptr || h_out == nullptr)
	{
		setFailReason(fail_reason, "invalid arguments to tomoGpuCorrect3D_RS");
		return false;
	}

	ScopedDeviceGuard dev_guard(gpu_dev_id);
	if (!dev_guard.ok())
	{
		setFailReason(fail_reason, "cudaSetDevice failed in tomoGpuCorrect3D_RS");
		return false;
	}

	size_t free_b = 0, total_b = 0;
	if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
	{
		cudaGetLastError();
		setFailReason(fail_reason, "cudaMemGetInfo failed in tomoGpuCorrect3D_RS");
		return false;
	}
	if (free_b <= min_free_gpu_bytes + kSafetyMarginBytes)
	{
		setFailReason(fail_reason, "insufficient free VRAM in tomoGpuCorrect3D_RS");
		return false;
	}
	const size_t avail = free_b - min_free_gpu_bytes;
	const size_t budget = std::min(
		static_cast<size_t>(avail * 0.75),
		avail - kSafetyMarginBytes);

	const int wh = nx / 2 + 1;
	// Match FFT::inverseFourierTransform + FFT::resizeRealToMatch:
	// when nx is odd, the C2R inverse transform produces nx_out = 2 * (wh - 1) = nx - 1.
	const int nx_out = 2 * (wh - 1);
	const size_t n_real = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
	const size_t n_real_out = static_cast<size_t>(nx_out) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
	const size_t n_cplx = static_cast<size_t>(wh) * static_cast<size_t>(ny) * static_cast<size_t>(nz);
	const size_t real_bytes = n_real * sizeof(float);
	const size_t real_out_bytes = n_real_out * sizeof(float);
	const size_t cplx_bytes = n_cplx * sizeof(cufftComplex);

	// Fast pre-check before cuFFT plan creation: need d_real + d_dataFS + d_psfFS (+ workspace).
	if (real_bytes + 2ULL * cplx_bytes > budget)
	{
		setFailReason(fail_reason, "3D volume exceeds 75% free VRAM budget in tomoGpuCorrect3D_RS");
		return false;
	}

	cufftHandle plan_r2c = 0;
	cufftHandle plan_c2r = 0;
	bool has_r2c = false;
	bool has_c2r = false;
	float* d_real = nullptr;
	cufftComplex* d_dataFS = nullptr;
	cufftComplex* d_psfFS = nullptr;
	void* d_work = nullptr;

	auto cleanup = [&]()
	{
		if (has_r2c) { cufftDestroy(plan_r2c); has_r2c = false; }
		if (has_c2r) { cufftDestroy(plan_c2r); has_c2r = false; }
		if (d_work)   { cudaFree(d_work);   d_work = nullptr; }
		if (d_psfFS)  { cudaFree(d_psfFS);  d_psfFS = nullptr; }
		if (d_dataFS) { cudaFree(d_dataFS); d_dataFS = nullptr; }
		if (d_real)   { cudaFree(d_real);   d_real = nullptr; }
		cudaGetLastError();
	};

	long long int n_fwd[3];
	long long int n_inv[3];
	long long int r_embed_fwd[3];
	long long int r_embed_inv[3];
	long long int c_embed[3];
	int rank = 0;
	if (nz > 1)
	{
		n_fwd[rank] = nz; n_inv[rank] = nz;
		r_embed_fwd[rank] = nz; r_embed_inv[rank] = nz;
		c_embed[rank] = nz;
		rank++;
	}
	if (ny > 1 || nz > 1)
	{
		n_fwd[rank] = ny; n_inv[rank] = ny;
		r_embed_fwd[rank] = ny; r_embed_inv[rank] = ny;
		c_embed[rank] = ny;
		rank++;
	}
	n_fwd[rank] = nx;     r_embed_fwd[rank] = nx;
	n_inv[rank] = nx_out; r_embed_inv[rank] = nx_out;
	c_embed[rank] = wh;
	rank++;

	const long long int rdist_fwd = static_cast<long long int>(n_real);
	const long long int rdist_inv = static_cast<long long int>(n_real_out);
	const long long int cdist = static_cast<long long int>(n_cplx);

	size_t ws_r2c = 0;
	size_t ws_c2r = 0;

	if (cufftCreate(&plan_r2c) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "cufftCreate(r2c) failed in tomoGpuCorrect3D_RS");
		return false;
	}
	has_r2c = true;
	if (cufftSetAutoAllocation(plan_r2c, 0) != CUFFT_SUCCESS ||
	    cufftMakePlanMany64(plan_r2c, rank, n_fwd,
			r_embed_fwd, 1, rdist_fwd, c_embed, 1, cdist,
			CUFFT_R2C, 1, &ws_r2c) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "cufftMakePlanMany64(r2c) failed in tomoGpuCorrect3D_RS");
		return false;
	}

	if (cufftCreate(&plan_c2r) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "cufftCreate(c2r) failed in tomoGpuCorrect3D_RS");
		return false;
	}
	has_c2r = true;
	if (cufftSetAutoAllocation(plan_c2r, 0) != CUFFT_SUCCESS ||
	    cufftMakePlanMany64(plan_c2r, rank, n_inv,
			c_embed, 1, cdist, r_embed_inv, 1, rdist_inv,
			CUFFT_C2R, 1, &ws_c2r) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "cufftMakePlanMany64(c2r) failed in tomoGpuCorrect3D_RS");
		return false;
	}

	const size_t ws_max = std::max(ws_r2c, ws_c2r);
	const size_t total_needed = real_bytes + 2ULL * cplx_bytes + ws_max;
	if (total_needed > budget)
	{
		cleanup();
		setFailReason(fail_reason, "3D cuFFT + buffers exceed 75% free VRAM budget");
		return false;
	}

	if (cudaMalloc(&d_real, real_bytes) != cudaSuccess ||
	    cudaMalloc(&d_dataFS, cplx_bytes) != cudaSuccess ||
	    cudaMalloc(&d_psfFS, cplx_bytes) != cudaSuccess ||
	    (ws_max > 0 && cudaMalloc(&d_work, ws_max) != cudaSuccess))
	{
		cleanup();
		setFailReason(fail_reason, "cudaMalloc failed in tomoGpuCorrect3D_RS");
		return false;
	}

	if ((ws_r2c > 0 && cufftSetWorkArea(plan_r2c, d_work) != CUFFT_SUCCESS) ||
	    (ws_c2r > 0 && cufftSetWorkArea(plan_c2r, d_work) != CUFFT_SUCCESS))
	{
		cleanup();
		setFailReason(fail_reason, "cufftSetWorkArea failed in tomoGpuCorrect3D_RS");
		return false;
	}

	// 1. Forward 3D R2C of data volume
	if (cudaMemcpy(d_real, h_data, real_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
	    cufftExecR2C(plan_r2c, d_real, d_dataFS) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "H2D/R2C of data failed in tomoGpuCorrect3D_RS");
		return false;
	}

	// 2. Forward 3D R2C of PSF volume (reusing d_real)
	if (cudaMemcpy(d_real, h_psf, real_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
	    cufftExecR2C(plan_r2c, d_real, d_psfFS) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "H2D/R2C of PSF failed in tomoGpuCorrect3D_RS");
		return false;
	}

	// 3. Wiener division in Fourier space with exact FFT::Both forward normalization
	const double inv_sqrtN_fwd = 1.0 / sqrt(static_cast<double>(n_real));
	const int threads = 256;
	const int blocks_c = static_cast<int>(std::min<size_t>((n_cplx + threads - 1) / threads, 65535ULL));
	k_wienerDivide3D<<<blocks_c, threads>>>(d_dataFS, d_psfFS, n_cplx, inv_sqrtN_fwd, wiener_offset);
	if (cudaGetLastError() != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "k_wienerDivide3D launch failed");
		return false;
	}

	// Release d_psfFS early before inverse transform
	cudaFree(d_psfFS);
	d_psfFS = nullptr;

	// 4. Inverse 3D C2R and final 1/sqrt(N_out) normalization
	if (cufftExecC2R(plan_c2r, d_dataFS, d_real) != CUFFT_SUCCESS)
	{
		cleanup();
		setFailReason(fail_reason, "cufftExecC2R failed in tomoGpuCorrect3D_RS");
		return false;
	}

	const double inv_sqrtN_inv = 1.0 / sqrt(static_cast<double>(n_real_out));
	const int blocks_r = static_cast<int>(std::min<size_t>((n_real_out + threads - 1) / threads, 65535ULL));
	k_scaleReal1D<<<blocks_r, threads>>>(d_real, n_real_out, inv_sqrtN_inv);
	if (cudaGetLastError() != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "k_scaleReal1D launch failed in tomoGpuCorrect3D_RS");
		return false;
	}

	if (cudaMemcpy(h_out, d_real, real_out_bytes, cudaMemcpyDeviceToHost) != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "D2H copy of output failed in tomoGpuCorrect3D_RS");
		return false;
	}

	if (cudaDeviceSynchronize() != cudaSuccess)
	{
		cleanup();
		setFailReason(fail_reason, "cudaDeviceSynchronize failed in tomoGpuCorrect3D_RS");
		return false;
	}

	cleanup();
	return true;
}

} // namespace relion_tomo

#endif // _CUDA_ENABLED
