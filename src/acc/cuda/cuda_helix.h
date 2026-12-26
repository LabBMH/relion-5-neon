// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Public CUDA-free header for RELION-5 Neon helical GPU & CPU runtime toggles and kernels.
#ifndef CUDA_HELIX_H_
#define CUDA_HELIX_H_

#include "src/macros.h"
#include "src/complex.h"
#include <cstddef>
#include <cstdlib>
#include <vector>
#include "src/neon_env.h"

namespace relion_helix
{

inline bool isStockParityEnv()
{
	return neon_env::stockParity();
}

inline int parseToggle012(const char *name, int def_val)
{
	return neon_env::mode(name, def_val, 2);
}

// RELION_HELIX_OPT=0|1|2: master helical toggle (soft masking CPU/GPU + H7-S10,
// HealpixSampling 3D helical priors, i85 noise grids, and default for sub-toggles below
// when their specific env vars are unset).
inline int optMode() { return parseToggle012("RELION_HELIX_OPT", 1); }

// RELION_HELIX_GPU_OPT=0|1|2: unlock 2D VDAM GPU M-step, GPU --skip_align, GPU 2D helical
// extraction, helical A2_2D/E1_2D, helical E1/E2, MPI Blush parallel, GPU autopick combine,
// and GPU cryo-ET helical symmetrise. Defaults to optMode() when unset.
inline int gpuOptMode() { return parseToggle012("RELION_HELIX_GPU_OPT", optMode()); }

// RELION_HELIX_SYM_GPU=0|1|2: FP64 GPU imposeHelicalSymmetryInRealSpace,
// localSearchHelicalSymmetry, and BackProjector::applyHelicalSymmetry.
// Defaults to optMode() when unset.
inline int symGpuMode() { return parseToggle012("RELION_HELIX_SYM_GPU", optMode()); }

// RELION_HELIX_CPU_OPT=0|1|2: OpenMP/SIMD CPU helical symmetry, local search,
// fused hh-inner BackProjector::applyHelicalSymmetry, createCylindricalReference,
// fast startup init, CPU-SA4 Class3D, and helix_inimodel2d. Defaults to optMode() when unset.
inline int cpuOptMode() { return parseToggle012("RELION_HELIX_CPU_OPT", optMode()); }

#ifdef _CUDA_ENABLED

// Required capacity (in doubles) when passing an external scratch buffer d_partials_ext
// to cudaSoftMaskOutsideMapForHelix* (2 * kHelixMaskMaxBlocks3D = 2 * 512 = 1024 doubles = 8 KiB).
static constexpr size_t kHelixMaskPartialsCount = 1024;

// Release all cached per-device CUDA scratch allocations held by cuda_helix (mask fallback
// partials + helical symmetry / search buffers + pinned host staging).
// Pass dev_id < 0 to release across all CUDA devices, or a specific device index >= 0.
void releaseHelixDeviceCaches(int dev_id = -1);

// Exact GPU softMaskOutsideMapForHelix on device image d_img (dim=2 or dim=3, XFLOAT=float or double).
// Matrix A = Euler_angles2matrix(0, tilt_deg, psi_deg, false).transpose() passed as 9 FP64 scalars.
// When d_random_img == NULL (do_zero_mask == true), performs exact 2-pass FP64 weighted background
// average over d > D1 before blending; when d_random_img != NULL, blends with d_random_img in 1 pass.
// When d_partials_ext != nullptr (capacity >= kHelixMaskPartialsCount doubles), uses it directly
// with zero cudaMalloc and zero internal cache lookup.
bool cudaSoftMaskOutsideMapForHelixF32(
	float *d_img,
	const float *d_random_img,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	const double a[9],
	double R1, double R2, double D1, double D2, double cosine_width,
	void *cuda_stream_ptr,
	double *d_partials_ext = nullptr);

bool cudaSoftMaskOutsideMapForHelixF64(
	double *d_img,
	const double *d_random_img,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	const double a[9],
	double R1, double R2, double D1, double D2, double cosine_width,
	void *cuda_stream_ptr,
	double *d_partials_ext = nullptr);

inline bool cudaSoftMaskOutsideMapForHelix(
	float *d_img, const float *d_random_img,
	int xdim, int ydim, int zdim, int startx, int starty, int startz,
	const double a[9], double R1, double R2, double D1, double D2, double cosine_width,
	void *cuda_stream_ptr,
	double *d_partials_ext = nullptr)
{
	return cudaSoftMaskOutsideMapForHelixF32(
		d_img, d_random_img, xdim, ydim, zdim, startx, starty, startz,
		a, R1, R2, D1, D2, cosine_width, cuda_stream_ptr, d_partials_ext);
}

inline bool cudaSoftMaskOutsideMapForHelix(
	double *d_img, const double *d_random_img,
	int xdim, int ydim, int zdim, int startx, int starty, int startz,
	const double a[9], double R1, double R2, double D1, double D2, double cosine_width,
	void *cuda_stream_ptr,
	double *d_partials_ext = nullptr)
{
	return cudaSoftMaskOutsideMapForHelixF64(
		d_img, d_random_img, xdim, ydim, zdim, startx, starty, startz,
		a, R1, R2, D1, D2, cosine_width, cuda_stream_ptr, d_partials_ext);
}

// Exact FP64 GPU imposeHelicalSymmetryInRealSpace. Returns false on OOM/no-GPU so caller falls back to CPU.
bool cudaImposeHelicalSymmetryInRealSpaceFP64(
	const RFLOAT *h_v_in,
	RFLOAT *h_v_out,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	double r_min, double r_max,
	double d_min, double d_max,
	double D_min, double D_max,
	double z_min, double z_max,
	double rise_pix, double twist_deg,
	double cosine_width_pix,
	int gpu_dev_id = -1);

// Exact FP64 GPU batched calcCCofHelicalSymmetry across n_cand (rise_pix, twist_deg) candidates
// with a single volume H2D upload.
bool cudaCalcCCofHelicalSymmetryBatchFP64(
	const RFLOAT *h_v_in,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	double r_min_pix, double r_max_pix,
	int startZ, int finishZ,
	const double *h_rise_pix,
	const double *h_twist_deg,
	int n_cand,
	double *h_out_dev,
	int *h_out_nr_vox,
	int gpu_dev_id = -1);

// PERF-02: RAII session keeping the 3D reference volume resident on GPU across all
// zoom/grid iterations of localSearchHelicalSymmetry (single H2D upload, zero redundant transfers).
class CudaHelixSearchSession
{
public:
	CudaHelixSearchSession();
	~CudaHelixSearchSession();

	CudaHelixSearchSession(const CudaHelixSearchSession &) = delete;
	CudaHelixSearchSession &operator=(const CudaHelixSearchSession &) = delete;

	bool init(
		const RFLOAT *h_v_in,
		int xdim, int ydim, int zdim,
		int startx, int starty, int startz,
		int gpu_dev_id = -1);

	bool isReady() const;

	bool evalBatch(
		double r_min_pix, double r_max_pix,
		int startZ, int finishZ,
		const double *h_rise_pix,
		const double *h_twist_deg,
		int n_cand,
		double *h_out_dev,
		int *h_out_nr_vox);

	void release();

private:
	struct Impl;
	Impl *impl_;
};

// Exact FP64 GPU BackProjector::applyHelicalSymmetry (fused hh-inner single volume pass).
// Returns false on OOM/no-GPU so caller cleanly falls back to CPU.
bool cudaApplyHelicalSymmetry3D(
	const Complex *h_data_in,
	const RFLOAT *h_weight_in,
	Complex *h_data_out,
	RFLOAT *h_weight_out,
	int xdim, int ydim, int zdim,
	int startx, int starty, int startz,
	int rmax2,
	int ori_size,
	double padding_factor,
	int nr_helical_asu,
	double helical_twist,
	double helical_rise,
	int gpu_dev_id = -1);

#endif // _CUDA_ENABLED

} // namespace relion_helix

#endif // CUDA_HELIX_H_
