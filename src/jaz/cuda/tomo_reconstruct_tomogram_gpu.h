/***************************************************************************
 *
 * CUDA GPU acceleration for relion_tomo_reconstruct_tomogram[_mpi]:
 *  - Batched 2D cuFFT CTF modulation (applyCtf)
 *  - Z-slab-tiled real-space backprojection (backproject & backprojectPsf)
 *    with explicit software FP64 bilinear interpolation and FP64 accumulation
 *  - GPU 3D Wiener deconvolution (correct3D_RS) with automatic VRAM gating
 *
 ***************************************************************************/

#ifndef RELION_TOMO_RECONSTRUCT_TOMOGRAM_GPU_H
#define RELION_TOMO_RECONSTRUCT_TOMOGRAM_GPU_H

#include <cstddef>
#include <string>

namespace relion_tomo
{

// First two rows of a 4x4 projection matrix in FP64.
struct TomoReconProj2x4
{
	double r00, r01, r02, r03;
	double r10, r11, r12, r13;
};

// Exact CTF::getCTF parameters per tilt frame for real-space WBP applyCtf
// (do_abs=false, do_only_flip_phases=false, do_intact_until_first_peak=true,
//  do_damping=false, gammaOffset=0.0, do_intact_after_first_peak=false).
struct TomoReconCtfParams
{
	double K1;
	double K2;
	double K3;
	double K5;
	double Axx;
	double Axy;
	double Ayy;
	double scale;
	double m00, m01, m10, m11;
	int has_mag;
	int _pad;
};

#ifdef _CUDA_ENABLED

// Batched 2D cuFFT CTF modulation for stackAct (in-place) and optional psfStack (out).
// Dynamically chunks frames to fit within <= 50% of live free VRAM.
// Pre-allocates all GPU resources before modifying host outputs so CPU fallback is safe.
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
	std::string* fail_reason = nullptr);

// Z-slab-tiled CUDA real-space backprojection matching RealSpaceBackprojection::backproject
// (Linear interpolation, explicit software bilinear interpolation from FP32 stack,
//  FP64 projection & accumulation, exact Tapering::getTaperWeight2D).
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
	std::string* fail_reason = nullptr);

// Z-slab-tiled CUDA real-space PSF backprojection matching RealSpaceBackprojection::backprojectPsf
// (Linear interpolation, exact linearXYkernel, FP64 coordinates & accumulation).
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
	std::string* fail_reason = nullptr);

// GPU 3D Wiener deconvolution matching Reconstruction::correct3D_RS (FFT::Both scaling).
// Runs on GPU when d_real + d_dataFS + d_psfFS + cuFFT workspace fits within 75% of live
// free VRAM; otherwise returns false cleanly (leaving h_out untouched) for CPU fallback.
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
	std::string* fail_reason = nullptr);

#endif // _CUDA_ENABLED

} // namespace relion_tomo

#endif // RELION_TOMO_RECONSTRUCT_TOMOGRAM_GPU_H
