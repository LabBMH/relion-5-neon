// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Strictly opt-in (--gpu) exact IEEE-754 FP64 CUDA acceleration for
 * Bayesian Polishing (relion_motion_refine & relion_motion_refine_mpi).
 *
 * Pass 1 (MotionEstimator):
 *   - Stage 1a: Frame-streaming float32 H2D -> FP64 CUFFT_D2Z -> /sqMg^2 +
 *               negative-Nyquist cropCorner2D + zero DC + exact algebraic
 *               raw_var[p] & raw_pow[p][r] accumulation.
 *   - Stage 1b: Batched FP64 3D trilinear slicing (Own half) + positive-Nyquist
 *               shift + exact analytic CTF (honoring ctf_corrected &
 *               ctf_premultiplied) + phaseCorr + MTF -> fused whiten/dmg/conj
 *               into zero-padded (sh2, s2) -> CUFFT_Z2D * (s*s) -> pinned D2H.
 *   - Stage 1d: Batched FP64 3D trilinear slicing (Opposite half, unwhitened) +
 *               positive-Nyquist -tracks shift + shared-mem reduced FCC.
 *
 * Pass 2 (FrameRecombiner):
 *   - Keyed by (sqMg, s_out, out_size): float32 H2D -> FP64 CUFFT_D2Z ->
 *     /sqMg^2 + negative-Nyquist cropCorner2D + zero DC + negative-Nyquist
 *     (-s_out/2) shift + freqWeights accumulation into GPU d_sumStack ->
 *     optional single Fctf -> exact out_size * sqrt(scale2) norm ->
 *     CUFFT_Z2D -> center crop -> float16/float32 + FP64 slice stats -> D2H.
 *
 * Strictly NO CUDA headers included here; all declarations guarded by
 * #ifdef _CUDA_ENABLED.
 *
 ***************************************************************************/
#ifndef CUDA_MOTION_REFINE_H_
#define CUDA_MOTION_REFINE_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "src/macros.h"
#include "src/complex.h"

#ifdef _CUDA_ENABLED

struct CudaMotionOpticsHost
{
	const RFLOAT *gamma_offset;  // [s * sh] or NULL
	const Complex *phase_corr;   // [s * sh] (unconjugated) or NULL
	const RFLOAT *mtf_img;       // [s * sh] or NULL
	int has_mag;
	double m00, m01, m10, m11;
};

struct CudaMotionParticleParams
{
	double a00, a01;
	double a10, a11;
	double a20, a21;
	double twopi_xshift, twopi_yshift; // for predictObservation shift (+s/2 Nyquist)
	int has_shift;
	int half_idx;          // 0 or 1 (Own or Opposite selected by caller)
	int og_idx;
	int ctf_corrected;     // 1 if obsModel->getCtfCorrected(og)
	int ctf_premultiplied; // 1 if obsModel->getCtfPremultiplied(og)
	int _pad0;
	double K1_Axx, K1_2Axy, K1_Ayy, K2, gamma_const, K4, scale, dose;
	double inv_s_angpix;
};

struct CudaMotionPass1Config
{
	int gpu_dev_id;
	size_t min_free_bytes;
	int sqMg;
	int box_size;          // s (even)
	int cc_size;           // s2 = (int)(cc_pad * s)
	int fc;
	int vol_xdim;
	int vol_ydim;
	int vol_zdim;
	int vol_start_y;
	int vol_start_z;
	int r_max_ref_2;       // ROUND(r_max * padding_factor)^2
};

struct CudaMotionPass1Context;

// Create Pass 1 GPU context (holds CudaDeviceSemGuard 'MOTN' ONLY during allocation/planning).
CudaMotionPass1Context *cudaMotionPass1Create(
	const CudaMotionPass1Config &cfg,
	const Complex *h_proj0,
	const Complex *h_proj1,
	const CudaMotionOpticsHost *optics,
	int num_optics,
	int &out_batch_p,
	std::string &fail_reason);

// Destroy Pass 1 GPU context cleanly.
void cudaMotionPass1Destroy(CudaMotionPass1Context *ctx);

// Returns true if 2-slot ping-pong VRAM caching can accommodate (pc, fc) without spilling
// a micrograph that would otherwise fit in 1-slot VRAM cache.
bool cudaMotionPass1CanUseTwoVramSlots(const CudaMotionPass1Context *ctx, int pc, int fc);

// Prepare per-micrograph state (zeros raw_var/raw_pow; reports whether resident d_movie_cache will be used).
// If force_host_movie is true (e.g. MotionParamEstimator needs host whitened movie), resident VRAM cache is bypassed.
// slot (0 or 1) and num_slots (1 or 2) enable ping-pong VRAM caching for 2-stage CPU/GPU overlap.
bool cudaMotionPass1BeginMicrograph(
	CudaMotionPass1Context *ctx,
	int pc,
	int fc,
	bool force_host_movie,
	bool &out_use_vram_cache,
	int slot = 0,
	int num_slots = 1);

// Return pinned float32 patch staging buffer of size [batch_p * sqMg * sqMg].
float *cudaMotionPass1AcquirePatchBuf(CudaMotionPass1Context *ctx);

// Stage 1a: process one batch [p0 .. p0 + n_p - 1] of frame f.
// If !use_vram_cache, writes F_raw [n_p * s * sh] to h_movie_raw_out at [(p*fc + f)*s*sh].
bool cudaMotionPass1Stage1aBatch(
	CudaMotionPass1Context *ctx,
	int f,
	int p0,
	int n_p,
	Complex *h_movie_raw_out,
	int slot = 0);

// Stage 1a finalize: downloads raw_var & raw_pow, computes exact algebraic alpha[p] and
// inv_norm[r] (for noise whitening), uploads d_alpha & d_inv_norm to GPU.
// Optionally populates h_alpha_out [pc] and h_inv_norm_out [sh] for host callers.
bool cudaMotionPass1FinishStage1a(
	CudaMotionPass1Context *ctx,
	bool no_whitening,
	std::vector<double> *h_alpha_out,
	std::vector<double> *h_inv_norm_out,
	int slot = 0);

// Upload/cache damage weights [fc * s * sh] for a given optics group key (og_key < 0 forces upload).
bool cudaMotionPass1SetDamageWeights(
	CudaMotionPass1Context *ctx,
	int og_key,
	const double *h_dmg_weights,
	int fc);

// Stage 1b: compute full (crop_dim == 0) or cropped (crop_dim > 0, crop_dim < s2) movieCC[pc][fc] on GPU using Own half.
// h_params_own has length pc. h_movie_raw is required ONLY if !use_vram_cache.
// If crop_dim > 0, h_crop_origins_xy has length [pc * fc * 2] with (ox, oy) per (p, f) and
// h_cc_out_ptrs[p * fc + f] points to destination RFLOAT[crop_dim * crop_dim] buffer.
// Otherwise h_cc_out_ptrs[p * fc + f] points to RFLOAT[s2 * s2] buffer.
bool cudaMotionPass1RunStage1b(
	CudaMotionPass1Context *ctx,
	const CudaMotionParticleParams *h_params_own,
	bool no_whitening,
	const Complex *h_movie_raw,
	RFLOAT * const *h_cc_out_ptrs,
	int crop_dim = 0,
	const int *h_crop_origins_xy = NULL,
	int slot = 0);

// Stage 1d: compute unwhitened Opposite 3D slice + shifted FCC reduction on GPU.
// h_params_opp has length pc; h_tracks_xy has length pc * fc * 2 (x, y per (p, f)).
// Writes summed (fcc_cc, fcc_w0, fcc_w1) of size [fc * sh_ref] (row-major [f * sh_ref + k]).
bool cudaMotionPass1RunStage1d(
	CudaMotionPass1Context *ctx,
	const CudaMotionParticleParams *h_params_opp,
	const double *h_tracks_xy,
	double scale_fcc,
	int sh_ref,
	bool no_whitening,
	const Complex *h_movie_raw,
	double *h_fcc_cc,
	double *h_fcc_w0,
	double *h_fcc_w1,
	int slot = 0);

// =========================================================================
// Pass 2: FrameRecombiner GPU context (keyed by sqMg, s_out, out_size)
// =========================================================================

struct CudaMotionPass2CtfParams
{
	int og_idx;
	int _pad0;
	double K1_Axx, K1_2Axy, K1_Ayy, K2, gamma_const, K4, scale, dose;
	double inv_s_angpix;
};

struct CudaMotionSliceStats
{
	double min_val;
	double max_val;
	double sum_val;
	double sum2_val;
};

struct CudaMotionPass2Config
{
	int gpu_dev_id;
	size_t min_free_bytes;
	int sqMg;
	int s_out;
	int out_size;
	int fc;
};

struct CudaMotionPass2Context;

// Create Pass 2 GPU context (holds CudaDeviceSemGuard 'MOTN' ONLY inside Create()).
CudaMotionPass2Context *cudaMotionPass2Create(
	const CudaMotionPass2Config &cfg,
	const CudaMotionOpticsHost *optics,
	int num_optics,
	int &out_batch_p,
	int &out_max_pc,
	std::string &fail_reason);

void cudaMotionPass2Destroy(CudaMotionPass2Context *ctx);

// Upload/cache freqWeights [fc * s_out * sh_out] for og_key.
bool cudaMotionPass2SetFreqWeights(
	CudaMotionPass2Context *ctx,
	int og_key,
	const double *h_freq_weights,
	int fc);

// Zero GPU d_sumStack for pc particles (returns false if pc > max_pc).
bool cudaMotionPass2BeginMicrograph(
	CudaMotionPass2Context *ctx,
	int pc);

// Return pinned float32 patch staging buffer [batch_p * sqMg * sqMg].
float *cudaMotionPass2AcquirePatchBuf(CudaMotionPass2Context *ctx);

// Accumulate one frame batch [p0 .. p0 + n_p - 1] for frame f.
// h_shifts_dxR_dyR has [n_p * 2] doubles: residual shifts (dxR, dyR) in s_out pixels.
bool cudaMotionPass2AccumFrameBatch(
	CudaMotionPass2Context *ctx,
	int f,
	int p0,
	int n_p,
	const double *h_shifts_dxR_dyR);

// Finalize batch [p0 .. p0 + n_p - 1]: optional single Fctf -> exact out_size * sqrt(scale2) ->
// CUFFT_Z2D -> center crop -> float16/float32 + FP64 stats -> D2H.
// h_out_bytes receives [n_p * out_size * out_size * (write_float16 ? 2 : 4)] contiguous bytes.
bool cudaMotionPass2FinalizeBatch(
	CudaMotionPass2Context *ctx,
	int p0,
	int n_p,
	bool do_ctf_multiply,
	const CudaMotionPass2CtfParams *h_ctf_params,
	bool write_float16,
	void *h_out_bytes,
	CudaMotionSliceStats *h_stats_out);

#endif // _CUDA_ENABLED

#endif // CUDA_MOTION_REFINE_H_
