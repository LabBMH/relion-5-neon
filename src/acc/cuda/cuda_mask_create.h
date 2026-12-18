// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Exact-FP64 GPU acceleration for relion_mask_create (strictly opt-in via --gpu).
 * Supports:
 *   - 3D de novo mask creation (raisedCrownMask + optional --invert)
 *   - 3D file-based mask creation:
 *       optional --lowpass (CUFFT_D2Z -> exact lowPassFilterMap -> CUFFT_Z2D + 1/(Z*Y*X))
 *       optional --and / --or / --and_not / --or_not + binarization
 *       Two-Stage Exact 3D SEDT (extend/shrink stage, raised-cosine soft edge stage; NEVER fused)
 *       optional --helix Z-cut
 *       optional --invert
 *
 * Strictly FP64 math matching CPU RELION 5. Falls back cleanly to CPU on
 * insufficient VRAM, unsupported parameters, or any CUDA/cuFFT error.
 *
 ***************************************************************************/
#ifndef CUDA_MASK_CREATE_H_
#define CUDA_MASK_CREATE_H_

#include <cstddef>
#include "src/macros.h"

#ifdef _CUDA_ENABLED

enum CudaMaskBoolOp
{
	CUDA_MASK_BOOL_NONE    = 0,
	CUDA_MASK_BOOL_AND     = 1,
	CUDA_MASK_BOOL_OR      = 2,
	CUDA_MASK_BOOL_AND_NOT = 3,
	CUDA_MASK_BOOL_OR_NOT  = 4
};

struct CudaMaskCreateConfig
{
	int Z;
	int Y;
	int X;
	double lowpass;              // <= 0 disables lowpass
	double angpix;               // pixel size in Angstroms (used when lowpass > 0)
	int filter_edge_width;       // matches lowPassFilterMap default (2)
	int bool_op;                 // CudaMaskBoolOp
	double ini_threshold;
	double extend_ini_mask;
	double width_soft_edge;
	bool do_helix;
	double helical_z_percentage;
	bool do_invert;
	int gpu_dev_id;
	size_t min_free_bytes;
};

/**
 * Exact-FP64 GPU 3D file-based mask creation pipeline.
 *
 * h_vol_io : (Z, Y, X) real-space volume. Modified in-place ONLY on success;
 *            guaranteed untouched if false is returned so caller can fall back to CPU.
 * h_bool   : optional (Z, Y, X) second volume when cfg.bool_op != CUDA_MASK_BOOL_NONE.
 *
 * Returns true on success; returns false (with clean GPU state) for CPU fallback.
 */
bool cudaMaskCreateFromVolume3D(
	RFLOAT *h_vol_io,
	const RFLOAT *h_bool,
	const CudaMaskCreateConfig &cfg);

/**
 * Exact-FP64 GPU 3D de novo mask creation (raisedCrownMask + optional --invert).
 *
 * h_vol_out : (box_size, box_size, box_size) output buffer (already allocated by caller).
 *
 * Returns true on success; returns false (with clean GPU state) for CPU fallback.
 */
bool cudaMaskCreateDenovo3D(
	RFLOAT *h_vol_out,
	int box_size,
	double inner_radius,
	double outer_radius,
	double width_soft_edge,
	double center_x,
	double center_y,
	double center_z,
	bool do_invert,
	int gpu_dev_id,
	size_t min_free_bytes);

#endif // _CUDA_ENABLED

#endif // CUDA_MASK_CREATE_H_
