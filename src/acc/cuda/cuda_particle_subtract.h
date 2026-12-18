// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Strictly opt-in (--gpu) exact IEEE-754 FP64 CUDA acceleration for
 * Particle Subtraction (relion_particle_subtract / relion_particle_subtract_mpi).
 *
 * Scope: ref_dim == 3 && data_dim == 2 (Refine3D, Multi-Class Class3D, Multi-Body).
 * Public header is strictly free of CUDA headers so builds with -DCUDA=OFF
 * compile cleanly with zero CUDA dependency.
 *
 ***************************************************************************/
#ifndef CUDA_PARTICLE_SUBTRACT_H_
#define CUDA_PARTICLE_SUBTRACT_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "src/macros.h"
#include "src/complex.h"

#ifdef _CUDA_ENABLED

// Per-body (or single-class) 3D Fourier slicing + 2D Fourier phase-shift parameters
struct CudaSubtractBodyTransform
{
	double a00, a01;
	double a10, a11;
	double a20, a21;
	double twopi_xshift;
	double twopi_yshift;
	int proj_slot; // index into device projector slot table [0, num_proj_slots)
	int has_shift; // 0 or 1
};

// Per-particle parameters for fused pre-FFT, CTF/aberration/MTF/scale subtract, and post-iFFT
struct CudaSubtractParticleParams
{
	double norm_scale;
	long long pre_dx;
	long long pre_dy;
	int has_pre_shift;

	int has_post_shift;
	long long post_dx;
	long long post_dy;

	double myscale;
	double remap_image_sizes;

	int og_slot;           // dense optics slot in [0, num_optics)
	int ctf_premultiplied; // 0 or 1
	double K1_Axx;
	double K1_2Axy;
	double K1_Ayy;
	double K2;
	double gamma_const;
	double K4;
	double ctf_scale;
	double dose;
	double inv_s_angpix;
};

// Optics-group host LUT pointers for one unique input box_size
struct CudaSubtractOpticsHost
{
	const RFLOAT *gamma_offset; // [s * sh] or NULL
	const Complex *phase_corr;  // [s * sh] UNCONJUGATED (do_modulate_instead = true) or NULL
	const RFLOAT *mtf_img;      // [s * sh] ONLY when obsModel.hasMultipleMtfs, else NULL
	int has_mag;
	double m00, m01, m10, m11;
};

// Per-slice FP64 statistics computed before float16/float32 quantization
struct CudaSubtractSliceStats
{
	double min_val;
	double max_val;
	double sum_val;
	double sum2_val;
};

// Static session configuration across all particles assigned to this rank
struct CudaSubtractSessionConfig
{
	int gpu_dev_id;
	size_t min_free_bytes;

	// 3D projector volume geometry (uniform across active projectors)
	int vol_xdim;
	int vol_ydim;
	int vol_zdim;
	int vol_start_y;
	int vol_start_z;
	int r_max_ref_2;
	int r_min_nn_ref_2;
	int is_trilinear; // 1 = TRILINEAR, 0 = NEAREST_NEIGHBOUR

	// Multi-body vs multi-class / single-class
	int nr_bodies;        // 1 for normal/multi-class; >1 for multi-body
	int num_active_proj;  // nr_bodies (multi-body) or number of active classes (normal)
	int require_all_proj; // 1 for multi-body (must fit all), 0 for multi-class (can stream 1 slot)

	// Algorithm flags
	int do_ctf;
	int ctf_phase_flipped;
	int intact_ctf_first_peak;
	int do_scale_correction;
	int do_ssnr;
	int ssnr_len;        // ori_size/2 + 1 when do_ssnr, else 0
	int write_float16;   // 1 = MRC mode 12, 0 = MRC mode 2
	int out_boxsize_opt; // --new_box (>0 even) or <=0 to keep input box_size

	// All distinct even input box sizes processed by this rank
	std::vector<int> unique_box_sizes;
	int max_optics_per_box;
};

// Per-box-size configuration (reused while keeping 3D projector(s) resident)
struct CudaSubtractBoxConfig
{
	int box_size;          // even square input dimension S
	int out_box;           // output dimension B (out_boxsize_opt > 0 ? out_boxsize_opt : box_size)
	const RFLOAT *avg_mtf; // [S * sh] ONLY when any optics group has mtf_img (hasMultipleMtfs), else NULL
};

struct CudaParticleSubtractContext;

/**
 * Create GPU subtraction context.
 * Holds per-GPU CudaDeviceSemGuard ('SUBT') ONLY around cudaMemGetInfo() + fixed
 * allocations inside Create() — NEVER across MPI collectives or compute loops.
 * Returns NULL with descriptive fail_reason on insufficient VRAM or any CUDA error.
 */
CudaParticleSubtractContext *cudaParticleSubtractCreate(
	const CudaSubtractSessionConfig &cfg,
	const Complex * const *h_active_projs,
	bool &out_all_proj_resident,
	std::string &fail_reason);

/**
 * Configure 2D cuFFT plans, batch capacity, and optics LUTs for one unique input box_size
 * while keeping all 3D projector(s) resident in VRAM.
 */
bool cudaParticleSubtractConfigureBox(
	CudaParticleSubtractContext *ctx,
	const CudaSubtractBoxConfig &bcfg,
	const CudaSubtractOpticsHost *optics,
	int num_optics,
	int &out_batch_cap,
	std::string &fail_reason);

/**
 * Stream a class 3D projector into a pre-allocated device projector slot (used when
 * multi-class exceeds VRAM for all K classes; zero mid-loop cudaMalloc).
 */
bool cudaParticleSubtractUploadProjector(
	CudaParticleSubtractContext *ctx,
	int slot_idx,
	const Complex *h_proj_data);

/**
 * Accessor for pinned host input slot (in_slot in {0, 1}).
 */
float *cudaParticleSubtractGetInputSlot(
	CudaParticleSubtractContext *ctx,
	int in_slot,
	CudaSubtractParticleParams **out_params,
	CudaSubtractBodyTransform **out_transforms);

/**
 * Accessor for pinned host output slot (out_slot in {0, 1}; NULL when do_ssnr == 1).
 */
unsigned char *cudaParticleSubtractGetOutputSlot(
	CudaParticleSubtractContext *ctx,
	int out_slot,
	CudaSubtractSliceStats **out_stats);

/**
 * Enqueue H2D -> pre-FFT -> D2Z -> fused subtract -> (if !do_ssnr: Z2D -> post-iFFT -> D2H)
 * on ctx->stream. Records h2d_done[in_slot] (and d2h_done[out_slot] when !do_ssnr).
 */
bool cudaParticleSubtractSubmit(
	CudaParticleSubtractContext *ctx,
	int in_slot,
	int out_slot,
	int n_particles);

bool cudaParticleSubtractWaitH2D(CudaParticleSubtractContext *ctx, int in_slot);
bool cudaParticleSubtractWaitD2H(CudaParticleSubtractContext *ctx, int out_slot);
bool cudaParticleSubtractSyncStream(CudaParticleSubtractContext *ctx);

bool cudaParticleSubtractDownloadSSNR(
	CudaParticleSubtractContext *ctx,
	double *h_sum_S2,
	double *h_sum_N2,
	double *h_sum_cnt,
	int ssnr_len);

void cudaParticleSubtractDestroy(CudaParticleSubtractContext *ctx);

#endif // _CUDA_ENABLED

#endif // CUDA_PARTICLE_SUBTRACT_H_
