// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef A2_BATCH_CUH_
#define A2_BATCH_CUH_
// A2 slice 1: opt-in batched global coarse scoring (RELION_A2_BATCH=B, default 0 = off).
//
// For a block of B particles handed to one thread, the coarse (ipass 0) diff2 of all members that share the
// same orientation set (count + device hash of the Euler buffer), translation count and pixel table is
// computed as
//     diff2_b(o,t) = seed_b + R_b(o) + I_b(t) - 2 X_b(o,t)
//     X = RHS^T Proj   (FP32 SGEMM, K = 2P, N = T*B; RHS column b*T+t = f_b[p] * img_t_b[p][t])
//     R = W^T Q        (FP32 SGEMM, K = P; W[b][p] = f_b[p]^2, Q[o][p] = |proj_o(p)|^2)
//     I_b(t) = sum_p |img_t_b[p][t]|^2
// with img_t/f from the production prep kernel (d2c_tiled::prepare, direct form) and proj_o(p) from the production
// projection device function (d2c_tiled::project3D_bf_deferred), i.e. the same factors the v3 kernel multiplies.
// Entries whose expanded-form rounding bound lets them compete with the per-(particle, class) minimum are then
// rescored with the direct form (rescore_select_kernel / rescore_kernel). The projection matrix [Proj | Q] is built
// once per (device bundle = expectation, class, P/pixel table, O, Euler hash), shared by the rank's threads behind
// a mutex, and released explicitly at the end of the expectation. Every failure path falls back to the production
// v3 kernel.
// Prototype and numerics: wp/A3-gemm-screen tests/a3_gemm_screen.cu (layout 0).
// Slice 2a (RELION_A2_KCOMPACT=1, default): Proj/Q hold only the pixels whose projection can be nonzero for some
// orientation of the set (structural radius test, keptPixels() in a2_batch_driver.cuh; ~22% of the P = imgX*imgY
// table lies outside the projector radius); the RHS/W columns are gathered in the same order and both SGEMMs run with
// K' = 2Pk resp. Pk. I and the direct-form rescoring still run over all P pixels, so X differs from slice 1 only by
// FP32 summation order (dropped terms are exact zeros) and rescored entries are bitwise unchanged.
//
// Compiled only when CMake enabled it (RELION_A2_BATCH_ENABLED: cuBLAS found, CUDA >= 11.1 for
// cublasSetWorkspace, single-precision accelerated code: the SGEMMs are CUDA_R_32F). Otherwise A2_COMPILED is 0,
// batchSize() is 0 and the task block size stays 1.
#include <cuda_runtime.h>
#include "src/acc/cuda/architecture_policy.h"
#if defined(RELION_A2_BATCH_ENABLED) && !defined(ACC_DOUBLE_PRECISION) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
#define A2_COMPILED 1
#else
#define A2_COMPILED 0
#endif

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include "src/neon_env.h"

namespace a2 {

inline int envInt(const char *name, int dflt)
{
	return neon_env::intVal(name, dflt, -1000000000, 1000000000, false);
}
inline double envDouble(const char *name, double dflt)
{
	return neon_env::doubleVal(name, dflt, -1e300, 1e300, false);
}
#if A2_COMPILED
inline int batchSize()   { return NEON_ENV_CACHED_INT("RELION_A2_BATCH", 8, 0, 128, true); }
#else
inline int batchSize()   { return 0; }
#endif
inline int minGroup()    { return NEON_ENV_CACHED_INT("RELION_A2_MIN_GROUP", 2, 1, 1000000, false); }
// Tiny-mini-batch guard: skip global A2 ProjEntry cache build when O * P > 8,000,000 and my_nr_particles / n_gpus < minPartsPerGpu.
inline int minPartsPerGpu() { return NEON_ENV_CACHED_INT("RELION_A2_MIN_PARTS_PER_GPU", 64, 0, 100000000, false); }
inline size_t keepFreeBytes() { return (size_t)NEON_ENV_CACHED_INT("RELION_A2_KEEP_FREE_MB", 1024, 0, 1048576, false) * (size_t)1048576; }
// Headroom that staging one more block member must leave free in the allocator (admission control).
inline size_t stageKeepFreeBytes() { return (size_t)NEON_ENV_CACHED_INT("RELION_A2_STAGE_KEEP_FREE_MB", 256, 0, 1048576, false) * (size_t)1048576; }
inline int verbose()     { return NEON_ENV_CACHED_INT("RELION_A2_VERBOSE", 0, 0, 100, false); }
// Exact direct-form rescoring of ill-conditioned expanded-form entries (1 = on, default; 0 = off, diagnostics only)
inline int rescoreOn()   { return NEON_ENV_CACHED_MODE("RELION_A2_RESCORE", 1, 1); }
// Extra window (diff2 units) added to the rescoring criterion; 0 = only entries that the rounding bound lets compete.
inline float rescoreWindow() { return static_cast<float>(NEON_ENV_CACHED_DOUBLE("RELION_A2_RESCORE_WINDOW", 0.0, -1e9, 1e9, false)); }
// Per-member capacity of the rescoring list; beyond it, the member's whole class slice is rescored (direct form).
// A0 slice 1 (default on; RELION_A0_TF32=0 = FP32 GEMM): the cross-term GEMM runs on TF32 tensor cores. Every entry whose score can
// lie within RELION_A0_WINDOW (default 30) of the slice minimum under a rigorous TF32 error bound is rescored with
// the FP32 direct form, so the minimum and every entry carrying more than e^-30 of the peak weight are exact; the
// rest keep TF32-based values whose weights are below e^-30 of the peak (never significant, see Issues/A0.md).
inline int a0Tf32()      { return NEON_ENV_CACHED_MODE("RELION_A0_TF32", 1, 1); }
inline int a0FallbackBatches() { return NEON_ENV_CACHED_INT("RELION_A0_FALLBACK_BATCHES", 16, 0, 1000000, false); }
constexpr int kA0MaxB = 256;
inline float a0Window()  { return static_cast<float>(NEON_ENV_CACHED_DOUBLE("RELION_A0_WINDOW", 30.0, 0.0, 1e9, false)); }
// A9 (default on; RELION_A9_CC_BATCH=0 = production per-particle CC kernel): --firstiter_cc / --always_cc iterations are
// scored by the batched GEMMs. cuda_kernel_diff2_CC_coarse accumulates s_weight = sum c (ref . img_t) and
// s_norm = sum c |ref|^2 (c = corr_img, which buildCorrImage sets to CTF^2/Xi2 for CC); the direct-form prep stores
// sqrt(c/2), so the GEMMs give X = s_weight/2 and R = s_norm/2, and the score is -(2X) / (block_sz * sqrt(2R)) with
// block_sz = D2C_BLOCK_SIZE_REF3D, added to allWeights = 0 (no Xi2 seed, no rescoring: CC has no likelihood bound).
inline int a9CcBatch()   { return NEON_ENV_CACHED_MODE("RELION_A9_CC_BATCH", 1, 1); }
// Diagnostic arm: TF32 cross term for the CC GEMM (default 0 = FP32 GEMM, the exact CC sums up to association order).
inline int a9CcTf32()    { return NEON_ENV_CACHED_MODE("RELION_A9_CC_TF32", 0, 1); }
// Turing and earlier have no native TF32. Keep FP32 likelihood rescoring unchanged.
constexpr bool requestTf32(int computeMajor, bool cc, bool rescore, int batch, bool likelihoodTf32, bool ccTf32)
{
	return relion_cuda::allowsTf32(computeMajor) && (cc ? ccTf32 : (rescore && likelihoodTf32 && batch <= kA0MaxB));
}
inline int rescoreCap()  { const int v = NEON_ENV_CACHED_INT("RELION_A2_RESCORE_CAP", 16384, -1000000, 100000000, false); return v > 0 ? v : 16384; }
// Orientations per projection-build launch (1D grid; tests use small values to exercise the chunking)
inline int projChunk()   { const int v = NEON_ENV_CACHED_INT("RELION_A2_PROJ_CHUNK", 16384, -1000000, 100000000, false); return v > 0 ? v : 16384; }
// Slice 2a: compact the GEMM K dimension to the pixels whose projection can be nonzero for some orientation of the
// set (structural radius test, see keptPixels()). 1 = on (default), 0 = full pixel table (the slice-1 layout).
inline int kcompactOn()  { return NEON_ENV_CACHED_MODE("RELION_A2_KCOMPACT", 1, 1); }
// Diagnostics: at every projection build also project ALL P pixels for all orientations and report the dropped pixels
// that are nonzero (must be 0; a nonzero count turns compaction off for that matrix) and the real dims that are
// identically zero over the orientation set.
inline int kcheck()      { return NEON_ENV_CACHED_INT("RELION_A2_KCHECK", 0, 0, 100, false); }
// Diagnostics: dump the batched coarse diff2 slice (after combine + rescoring) of up to RELION_A2_DUMP_MAX
// (particle, class) pairs as <dir>/it<iter>_p<part_id>_c<class>.f32 (O*T float32). Adds host syncs; never for timing.
inline const char *dumpDir() { const char *v = std::getenv("RELION_A2_DUMP_DIR"); return (v && *v) ? v : nullptr; }
inline int dumpMax()     { return NEON_ENV_CACHED_INT("RELION_A2_DUMP_MAX", 64, 0, 100000000, false); }

// Process-wide counters (printed at exit when batching was enabled). Every particle that reaches the CUDA thread
// loop while B > 1 is counted exactly once in particles_{batched, v3_in_block, full_fallback, singleton_v3}.
struct Stats
{
	std::atomic<unsigned long long> particles_batched{0}, particles_v3_in_block{0}, particles_full_fallback{0}, particles_singleton_v3{0};
	std::atomic<unsigned long long> groups{0}, gemm_calls{0}, blocks{0}, subblocks{0}, admission_splits{0};
	std::atomic<unsigned long long> fb_mismatch{0}, fb_small_group{0}, fb_no_proj{0}, fb_workspace{0}, fb_cublas{0}, fb_ineligible{0}, fb_geometry{0};
	std::atomic<unsigned long long> proj_builds{0}, proj_bytes{0}, proj_build_us{0}, proj_alloc_fail{0};
	std::atomic<unsigned long long> proj_P_total{0}, proj_Pk_total{0}, kcheck_builds{0}, kcheck_dropped_nonzero{0};
	std::atomic<unsigned long long> class_slices_gemm{0}, class_slices_v3{0}, members_multiclass{0}, members_total{0};
	std::atomic<unsigned long long> rescore_entries_total{0}, rescore_entries{0}, rescore_overflow{0}, rescore_negative{0};
	std::atomic<unsigned long long> a0_tf32_gemms{0}, a0_fp32_policy{0}, a0_overflow_switches{0};
	std::atomic<unsigned long long> a9_cc_groups{0}, a9_cc_tf32{0};
	~Stats()
	{
		if (batchSize() <= 1 || !verbose()) return;
		if (a9_cc_groups > 0)
			std::fprintf(stderr, "A9_CC groups=%llu tf32_groups=%llu\n", (unsigned long long)a9_cc_groups, (unsigned long long)a9_cc_tf32);
		if (a0_tf32_gemms > 0)
			std::fprintf(stderr, "A0_TF32 gemms=%llu fp32_by_policy=%llu overflow_switches=%llu window=%.1f\n", (unsigned long long)a0_tf32_gemms,
			             (unsigned long long)a0_fp32_policy, (unsigned long long)a0_overflow_switches, a0Window());
		std::fprintf(stderr, "A2_STATS B=%d blocks=%llu subblocks=%llu admission_splits=%llu particles_batched=%llu particles_v3_in_block=%llu "
				"particles_full_fallback=%llu particles_singleton_v3=%llu particles_total=%llu "
				"groups=%llu gemm_calls=%llu fallback{mismatch=%llu small_group=%llu no_proj=%llu workspace=%llu cublas=%llu ineligible=%llu geometry=%llu} "
				"proj_builds=%llu proj_bytes_total=%llu proj_build_ms_total=%.3f proj_alloc_fail=%llu kcompact{on=%d P_total=%llu Pk_total=%llu kcheck_builds=%llu dropped_nonzero=%llu} "
				"class_slices{gemm=%llu v3=%llu} members{total=%llu multiclass=%llu} "
				"rescore{entries_scored_by_gemm=%llu rescored=%llu fraction=%.3g overflow_members=%llu negative=%llu}\n",
				batchSize(), (unsigned long long)blocks, (unsigned long long)subblocks, (unsigned long long)admission_splits,
				(unsigned long long)particles_batched, (unsigned long long)particles_v3_in_block,
				(unsigned long long)particles_full_fallback, (unsigned long long)particles_singleton_v3,
				(unsigned long long)(particles_batched + particles_v3_in_block + particles_full_fallback + particles_singleton_v3),
				(unsigned long long)groups, (unsigned long long)gemm_calls,
				(unsigned long long)fb_mismatch, (unsigned long long)fb_small_group, (unsigned long long)fb_no_proj,
				(unsigned long long)fb_workspace, (unsigned long long)fb_cublas, (unsigned long long)fb_ineligible, (unsigned long long)fb_geometry,
				(unsigned long long)proj_builds, (unsigned long long)proj_bytes, proj_build_us * 1e-3, (unsigned long long)proj_alloc_fail,
				kcompactOn(), (unsigned long long)proj_P_total, (unsigned long long)proj_Pk_total, (unsigned long long)kcheck_builds,
				(unsigned long long)kcheck_dropped_nonzero,
				(unsigned long long)class_slices_gemm, (unsigned long long)class_slices_v3,
				(unsigned long long)members_total, (unsigned long long)members_multiclass,
				(unsigned long long)rescore_entries_total, (unsigned long long)rescore_entries,
				rescore_entries_total ? (double)rescore_entries / (double)rescore_entries_total : 0.0,
				(unsigned long long)rescore_overflow, (unsigned long long)rescore_negative);
	}
};
inline Stats &stats() { static Stats s; return s; }

inline void logOnce(std::atomic<int> &flag, const char *msg)
{
	int expected = 0;
	if (flag.compare_exchange_strong(expected, 1))
		std::fprintf(stderr, "A2: %s\n", msg);
}

} // namespace a2

#if A2_COMPILED
#include <cublas_v2.h>
#include "src/acc/cuda/a7_lt.cuh"
#include <mutex>
#include <vector>
#include <memory>
#include <climits>
#include <cmath>
#include <cstring>
#include <algorithm>
#include "src/acc/cuda/cuda_kernels/diff2_coarse_tiled.cuh"
#include "src/acc/cuda/custom_allocator.cuh"

namespace a2 {

// ---------------------------------------------------------------- kernels
__device__ __forceinline__ unsigned long long splitmix64(unsigned long long x)
{
	x += 0x9e3779b97f4a7c15ull;
	x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
	x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
	return x ^ (x >> 31);
}

// Order-independent 64-bit hash of a float buffer (sum of per-element mixes, exact integer arithmetic).
__global__ void hash_kernel(const XFLOAT *__restrict__ v, size_t n, unsigned long long *__restrict__ out)
{
	unsigned long long h = 0;
	for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
		h += splitmix64((((unsigned long long)i) << 32) ^ (unsigned long long)__float_as_uint(v[i]));
	for (int off = 16; off > 0; off >>= 1)
		h += __shfl_down_sync(0xffffffff, h, off);
	if ((threadIdx.x & 31) == 0)
		atomicAdd(out, h);
}

// Proj[o][j] = (re, im) of kept pixel p = idx[j], exactly as the v3 kernel's projection (before the fp multiply);
// Q[o][j] = re^2 + im^2. idx[j] < 0 (alignment padding) gives +0. Pixel table identical to d2c_tiled::prep_kernel:
// x = p % imgX, y = p / imgX (wrapped above maxR). With compaction off idx is the identity (Pk = P).
// 1D grid: block = (orientation o0 + blockIdx.x / pBlocks, column chunk blockIdx.x % pBlocks); the launcher splits
// the orientation axis into chunks so neither the grid nor any index exceeds the CUDA limits (O > 65535 supported).
__global__ void build_proj_kernel(AccProjectorKernel pk, const XFLOAT *__restrict__ eulers, const int *__restrict__ idx,
		float2 *__restrict__ proj, XFLOAT *__restrict__ q, long o0, int nO, int Pk, int pBlocks)
{
	const long ol = (long)blockIdx.x / pBlocks;
	const int j = (int)(blockIdx.x % pBlocks) * blockDim.x + threadIdx.x;
	if (j >= Pk || ol >= nO) return;
	const long o = o0 + ol;
	const int p = idx[j];
	float2 v = make_float2(0.f, 0.f);
	if (p >= 0)
	{
		int x = p % pk.imgX;
		int y = p / pk.imgX;
		if (y > pk.maxR)
			y -= pk.imgY;
		const XFLOAT *e = eulers + (size_t)o * 9;
		float2 raw; XFLOAT sg;
		d2c_tiled::project3D_bf_deferred(pk, (XFLOAT)x, (XFLOAT)y, e[0], e[1], e[3], e[4], e[6], e[7], raw, sg);
		v = make_float2(raw.x, sg * raw.y);
	}
	proj[(size_t)o * Pk + j] = v;
	q[(size_t)o * Pk + j] = v.x * v.x + v.y * v.y;
}

// Per orientation, the smallest eigenvalue of the Gram matrix of the two Euler columns the projection uses
// (a = (e0,e3,e6), b = (e1,e4,e7)) and their squared Frobenius norm |a|^2 + |b|^2, in double; folded into
// out[0] = min lambda_min (rounded down to float) and out[1] = max |a|^2+|b|^2 (rounded up), as order-preserving
// uint keys of non-negative floats (out[0] initialised to 0xffffffff, out[1] to 0).
// For any pixel (x, y): |M (x, y, 0)|^2 >= lambda_min (x^2 + y^2), so the padded radius r2 the projection tests is
// bounded below independently of the orientation (see keptPixels()).
__global__ void euler_gram_kernel(const XFLOAT *__restrict__ eulers, long O, unsigned int *__restrict__ out)
{
	double lmin = 1e300, fmx = 0.;
	for (long o = (long)blockIdx.x * blockDim.x + threadIdx.x; o < O; o += (long)gridDim.x * blockDim.x)
	{
		const XFLOAT *e = eulers + (size_t)o * 9;
		const double a0 = e[0], a1 = e[3], a2 = e[6], b0 = e[1], b1 = e[4], b2 = e[7];
		const double A = a0 * a0 + a1 * a1 + a2 * a2, C = b0 * b0 + b1 * b1 + b2 * b2, Bc = a0 * b0 + a1 * b1 + a2 * b2;
		const double h = 0.5 * (A - C);
		const double l = 0.5 * (A + C) - sqrt(h * h + Bc * Bc);
		lmin = fmin(lmin, l);
		fmx = fmax(fmx, A + C);
	}
	const float lf = lmin >= 0. ? __double2float_rd(lmin) : 0.f;   // non-negative by construction (clamp rounding)
	const float ff = __double2float_ru(fmx);
	unsigned int kl = __float_as_uint(lf), kf = __float_as_uint(ff);
	for (int off = 16; off > 0; off >>= 1)
	{
		kl = min(kl, __shfl_down_sync(0xffffffff, kl, off));
		kf = max(kf, __shfl_down_sync(0xffffffff, kf, off));
	}
	if ((threadIdx.x & 31) == 0)
	{
		atomicMin(&out[0], kl);
		atomicMax(&out[1], kf);
	}
}

// Diagnostics (RELION_A2_KCHECK): flags[2p + {0,1}] |= 1 if Re / Im of pixel p's projection is nonzero for some
// orientation (all P pixels, production projection); 1D grid as build_proj_kernel.
__global__ void kcheck_kernel(AccProjectorKernel pk, const XFLOAT *__restrict__ eulers, unsigned int *__restrict__ flags,
		long o0, int nO, int P, int pBlocks)
{
	const long ol = (long)blockIdx.x / pBlocks;
	const int p = (int)(blockIdx.x % pBlocks) * blockDim.x + threadIdx.x;
	if (p >= P || ol >= nO) return;
	const long o = o0 + ol;
	int x = p % pk.imgX;
	int y = p / pk.imgX;
	if (y > pk.maxR)
		y -= pk.imgY;
	const XFLOAT *e = eulers + (size_t)o * 9;
	float2 raw; XFLOAT sg;
	d2c_tiled::project3D_bf_deferred(pk, (XFLOAT)x, (XFLOAT)y, e[0], e[1], e[3], e[4], e[6], e[7], raw, sg);
	if (raw.x != 0.f && flags[2 * p] == 0u) atomicOr(&flags[2 * p], 1u);
	if (raw.y != 0.f && flags[2 * p + 1] == 0u) atomicOr(&flags[2 * p + 1], 1u);
}

// RHS column n = b*T + t (column-major, ld = 2Pk): rows 2j, 2j+1 = f_b[p] * img_t_b[p][t] for kept pixel p = idx[j]
// (the same column order as Proj); W[b][j] = f_b[p]^2. Padding columns (idx < 0) are 0.
__global__ void build_rhs_kernel(const float2 *__restrict__ img_t, const XFLOAT *__restrict__ fp, const int *__restrict__ idx,
		float2 *__restrict__ rhs, XFLOAT *__restrict__ w, int T, int Pk, int b)
{
	const int j = blockIdx.x * blockDim.x + threadIdx.x;
	if (j >= Pk) return;
	const int p = idx[j];
	if (p < 0)
	{
		for (int t = 0; t < T; t++)
			rhs[(size_t)(b * T + t) * Pk + j] = make_float2(0.f, 0.f);
		w[(size_t)b * Pk + j] = 0.f;
		return;
	}
	const XFLOAT f = fp[p];
	for (int t = 0; t < T; t++)
	{
		const float2 m = img_t[(size_t)p * T + t];
		rhs[(size_t)(b * T + t) * Pk + j] = make_float2(f * m.x, f * m.y);
	}
	w[(size_t)b * Pk + j] = f * f;
}

// I[b*T+t] = sum_p |img_t_b[p][t]|^2 over ALL P pixels (not compacted: dropped pixels have Proj = 0 but contribute
// |img_t|^2 to the direct-form score), accumulated in FP64 (double) to eliminate the FP32 (P+1)*u*I summation error;
// one block (256 threads) per t.
__global__ void image_norm_kernel(const float2 *__restrict__ img_t, double *__restrict__ inorm, int T, int P, int b)
{
	const int t = blockIdx.x;
	double s = 0.0;
	for (int p = threadIdx.x; p < P; p += blockDim.x)
	{
		const float2 m = img_t[(size_t)p * T + t];
		const double mx = (double)m.x, my = (double)m.y;
		s = fma(mx, mx, fma(my, my, s));
	}
	__shared__ double red[32];
	for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
	if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
	__syncthreads();
	if (threadIdx.x < 32)
	{
		s = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.0;
		for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
		if (threadIdx.x == 0) inorm[(size_t)b * T + t] = s;
	}
}

// Tight mathematically proven rounding-error bound of one expanded-form entry (unit roundoff u = 2^-24,
// gamma_n = n u / (1 - n u)), valid for any summation order (cuBLAS tiling / split-K, CUBLAS_COMPUTE_32F,
// TF32 disabled), using the compacted kept pixel count Pk (dropped/padding terms are exact zeros) and
// FP64 image norm I (|dI| <= (P+1)*2^-53*I << u*I):
//   2X = 2 * sum over K' = 2*Pk products of RHS (f*img, +u) and Proj       : |d(2X)| <= gamma_{2*Pk+1} * 2 * sqrt(R * I)
//   R  = sum over Pk non-negative products of f^2 (+u) and |proj|^2 (+2u)  : |dR|    <= gamma_{Pk+3} * R
//   I  = FP64 sum over P non-negative terms                                : |dI|    ~ 0 (rounded once at combine)
//   combine (FP64 sum + final FP32 cast, or 3 FP32 ops)                    : <= u * (6 * (R + I) + 3 * |seed|)
// Safety multiplier covers gamma_n = n u / (1 - n u) and computed vs exact R, I:
// equals 1.01f for all Pk <= 65000, and scales as 1.005 / (1 - (2*Pk+4)*u) for larger Pk.
__device__ __forceinline__ float expandedBound(float R, double I, float seed, int Pk)
{
	const float Rp = fmaxf(0.0f, R);
	const float Ip = fmaxf(0.0f, (float)I);
	const float u = 5.9604645e-8f;
	const float denom = 1.0f - (float)(2 * Pk + 4) * u;
	const float safety = (denom > 0.992f) ? 1.01f : (1.005f / fmaxf(0.5f, denom));
	return safety * u * (
		(2.0f * (float)Pk + 1.0f) * 2.0f * sqrtf(Rp * Ip)
		+ ((float)Pk + 3.0f) * Rp
		+ 6.0f * (Rp + Ip)
		+ 3.0f * fabsf(seed));
}
// A0: TF32 operands carry >= 10 explicit mantissa bits; with truncation each has relative error < 2^-10, so each
// product a_k b_k has relative error < 2^-9 + 2^-20 and |d(2X)| < (2^-8 + 2^-19) sum|a_k b_k| <= (2^-8 + 2^-19) sqrt(R I)
// (the Cauchy-Schwarz step of the bound above). The FP32 accumulation part is doubled to allow round-toward-zero
// accumulation in the tensor cores.
__device__ __forceinline__ float scoreBound(float R, double I, float seed, int Pk, int tf)
{
	const float e = expandedBound(R, I, seed, Pk);
	if (!tf) return e;
	const float Rp = fmaxf(0.0f, R);
	const float Ip = fmaxf(0.0f, (float)I);
	return 2.0f * e + 1.01f * 0.00390625f * sqrtf(Rp * Ip);
}

// Monotonic float <-> uint mapping for atomicMin on floats of either sign.
__device__ __forceinline__ unsigned int fkey(float f)
{
	unsigned int u = __float_as_uint(f);
	return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float funkey(unsigned int k)
{
	return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// out_b[o*T+t] (holds the seed) += R[o*B+b] + I[b*T+t] - 2 X[o*N + b*T + t]   (X column-major N x O, layout 0).
// Combined in FP64 before final cast to float (1 rounding instead of 4).
// No clamping: a negative R + I - 2X (impossible in exact arithmetic) is left in place and always rescored.
// With ubound != NULL also folds min over entries of (value + bound) into ubound[b] (as fkey).
__global__ void combine_kernel(const XFLOAT *__restrict__ X, const XFLOAT *__restrict__ R, const double *__restrict__ inorm,
		XFLOAT *__restrict__ out, int O, int T, int B, int b, int Pk, XFLOAT seed, unsigned int *__restrict__ ubound, int tf)
{
	const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	float key = __int_as_float(0x7f800000);   // +inf
	if (i < (size_t)O * T)
	{
		const int o = (int)(i / T), t = (int)(i % T);
		const size_t N = (size_t)T * B;
		const size_t n = (size_t)b * T + t;
		const XFLOAT r = R[(size_t)o * B + b];
		const double im = inorm[n];
		const XFLOAT v = (XFLOAT)((double)out[i] + (double)r + im - 2.0 * (double)X[(size_t)o * N + n]);
		out[i] = v;
		key = __fadd_ru(v, scoreBound(r, im, seed, Pk, tf));
	}
	if (ubound != nullptr)
	{
		for (int off = 16; off > 0; off >>= 1) key = fminf(key, __shfl_down_sync(0xffffffffu, key, off));
		if ((threadIdx.x & 31) == 0 && !isnan(key)) atomicMin(&ubound[b], fkey(key));
	}
}

// Select entries that may compete with the minimum: value - bound <= min(value + bound) + window, or value < seed
// (negative expanded remainder, also NaN). cnt[b] counts all selected entries (may exceed cap: then the rescoring
// kernel rescores the whole slice).
// A9: CC score of member b, out[o*T+t] += -(2X) / (block_sz * sqrt(2R)), the arithmetic of cuda_kernel_diff2_CC_coarse
// (s_weight = 2X, s_norm = 2R; see a9CcBatch()). out holds 0 on entry (CC allWeights carry no seed).
__global__ void combine_cc_kernel(const XFLOAT *__restrict__ X, const XFLOAT *__restrict__ R, XFLOAT *__restrict__ out,
		int O, int T, int B, int b, XFLOAT block_sz)
{
	const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= (size_t)O * T) return;
	const int o = (int)(i / T), t = (int)(i % T);
	const size_t N = (size_t)T * B;
	const XFLOAT s_weight = 2.f * X[(size_t)o * N + (size_t)b * T + t];
	const XFLOAT s_norm = 2.f * R[(size_t)o * B + b];
	out[i] += - (s_weight / (block_sz * sqrtf(s_norm)));
}
__global__ void rescore_select_kernel(const XFLOAT *__restrict__ R, const double *__restrict__ inorm, const XFLOAT *__restrict__ out,
		int O, int T, int B, int b, int Pk, XFLOAT seed, float window, const unsigned int *__restrict__ ubound,
		unsigned int *__restrict__ cnt, unsigned int *__restrict__ list, int cap, unsigned long long *__restrict__ dstats, int tf)
{
	const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= (size_t)O * T) return;
	const int o = (int)(i / T), t = (int)(i % T);
	const XFLOAT v = out[i];
	const float u = funkey(ubound[b]);
	const bool neg = !(v >= seed);
	if (neg || __fsub_rd(v, scoreBound(R[(size_t)o * B + b], inorm[(size_t)b * T + t], seed, Pk, tf)) <= __fadd_ru(u, window))
	{
		const unsigned int k = atomicAdd(&cnt[b], 1u);
		if (k < (unsigned int)cap)
			list[(size_t)b * cap + k] = (unsigned int)i;
		if (neg)
			atomicAdd(&dstats[3], 1ull);
	}
}

// Direct-form rescoring with the v3 kernel's arithmetic per (o,t): out = seed + sum_p (fp*proj - img_t)^2 (re, im),
// over ALL P pixels in the original order; proj of pixel p is the compact column kmap[p], or +0 if p was dropped
// (exactly the value the projection returns there, so the result is bitwise that of the uncompacted matrix).
// One warp per entry; the entry count is read on the device (no host sync). If more entries were selected than fit
// the list, the whole O x T slice is rescored. dstats: [0] entries rescored, [1] overflowing members, [2] entries seen.
__global__ void rescore_kernel(const float2 *__restrict__ proj, const int *__restrict__ kmap, int Pk,
		const float2 *__restrict__ img_t, const XFLOAT *__restrict__ fp,
		XFLOAT *__restrict__ out, int O, int T, int P, int b, XFLOAT seed, const unsigned int *__restrict__ cnt,
		const unsigned int *__restrict__ list, int cap, unsigned long long *__restrict__ dstats)
{
	const unsigned int c = cnt[b];
	const bool all = c > (unsigned int)cap;
	const size_t n = all ? (size_t)O * T : (size_t)c;
	const int lane = threadIdx.x & 31;
	const size_t warp = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
	const size_t nwarps = ((size_t)gridDim.x * blockDim.x) >> 5;
	if (blockIdx.x == 0 && threadIdx.x == 0)
	{
		atomicAdd(&dstats[0], (unsigned long long)n);
		atomicAdd(&dstats[2], (unsigned long long)O * T);
		if (all) atomicAdd(&dstats[1], 1ull);
	}
	for (size_t k = warp; k < n; k += nwarps)
	{
		const size_t i = all ? k : (size_t)list[(size_t)b * cap + k];
		const int o = (int)(i / T), t = (int)(i % T);
		float acc = 0.f;
		for (int p = lane; p < P; p += 32)
		{
			const int j = kmap[p];
			float2 v = j >= 0 ? proj[(size_t)o * Pk + j] : make_float2(0.f, 0.f);
			const XFLOAT f = fp[p];
			v.x *= f;
			v.y *= f;
			const float2 m = img_t[(size_t)p * T + t];
			const XFLOAT dx = v.x - m.x;
			const XFLOAT dy = v.y - m.y;
			acc = fmaf(dx, dx, acc);
			acc = fmaf(dy, dy, acc);
		}
		for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
		if (lane == 0)
			out[i] = seed + acc;
	}
}

// ---------------------------------------------------------------- device memory from the custom allocator
// RAII slice of the bundle allocator, freed deferred (after the work queued on `stream` completes) through the
// allocator-owned deferFree (event record + publication under the allocator mutex).
struct Workspace
{
	CudaCustomAllocator *allocator = nullptr;
	CudaCustomAllocator::Alloc *a = nullptr;
	cudaStream_t stream = 0;
	bool get(CudaCustomAllocator *al, size_t bytes, size_t keepFree, cudaStream_t st)
	{
		allocator = al; stream = st;
		a = al->tryAlloc(bytes, keepFree);
		return a != nullptr;
	}
	template<class T> T *ptr() { return reinterpret_cast<T *>(a->getPtr()); }
	~Workspace()
	{
		if (a)
			allocator->deferFree(a, stream);
	}
};

// ---------------------------------------------------------------- shared projection matrices (one per class)
// Every input of the matrix content and of the kept-column set (keptPixels(): pixel table imgX/imgY/maxR/P, radius
// test maxR2_padded/padding_factor, Euler set via its content hash); RELION_A2_KCOMPACT is a process constant.
struct ProjKey
{
	long O = 0, P = 0, imgX = 0, imgY = 0, maxR = 0, maxR2_padded = 0;
	unsigned int padBits = 0;
	unsigned long long hash = 0;
	bool operator==(const ProjKey &k) const
	{ return O == k.O && P == k.P && imgX == k.imgX && imgY == k.imgY && maxR == k.maxR && maxR2_padded == k.maxR2_padded &&
			padBits == k.padBits && hash == k.hash; }
};

struct ProjEntry
{
	bool valid = false, failed = false;
	ProjKey key;
	CudaCustomAllocator::Alloc *alloc = nullptr;
	float2 *proj = nullptr;    // [O][Pk]
	XFLOAT *q = nullptr;       // [O][Pk]
	int *idx = nullptr;        // [Pk] kept pixel of each column (-1: alignment padding)
	int *kmap = nullptr;       // [P]  column of each pixel (-1: dropped)
	long Pk = 0, kept = 0;     // GEMM columns (kept rounded up to a multiple of 4) and kept pixels
	size_t bytes = 0;
	double build_ms = 0;
};

struct BundleCache
{
	std::mutex m;
	std::vector<ProjEntry> e;   // indexed by class
	void *global_plans = nullptr;
	void (*destroy_global_plans)(void *) = nullptr;
	~BundleCache()
	{
		if (global_plans != nullptr && destroy_global_plans != nullptr)
			destroy_global_plans(global_plans);
	}
};

// Thread state: cuBLAS handle bound to cudaStreamPerThread, workspace + device counters from the bundle allocator.
struct ThreadState
{
	cublasHandle_t h = nullptr;
	cublasLtHandle_t lt = nullptr;   // A7: tuned GEMM kernels (a7_lt.cuh); nullptr = default GEMM only
	// A0 speed policy (results are exact either way): per-member rescoring counts of the last TF32 batch are copied
	// to pinned memory; if >= 2 members overflowed the rescoring list (whole-slice direct rescoring, slower than the
	// FP32 GEMM), the next a0FallbackBatches() batches of this thread use the FP32 GEMM, then TF32 is probed again.
	unsigned int *a0_hcnt = nullptr;   // pinned, kA0MaxB entries
	cudaEvent_t a0_ev = nullptr;
	int a0_pendingB = 0, a0_pendingCap = 0;
	int a0_fp32Left = 0;
	// E2 adaptive local-GEMM circuit breaker (exact either way): tracks empirical rescore fraction per (iter, P).
	// If rescore fraction exceeds e2::maxRescoreFrac() after >= 4 probe batches (or >= 2 members overflow cap),
	// yield remaining local coarse batches of this (iter, P) to fused d2c_tiled + E1 + E3.
	int e2_probe_iter = -1;
	long e2_probe_P = -1;
	unsigned long long e2_probe_scored = 0;
	unsigned long long e2_probe_rescored = 0;
	unsigned long long e2_pending_scored = 0;
	int e2_probe_batches = 0;
	bool e2_iter_disabled = false;
	bool e2_iter_fp32 = false;
	bool e2_pending_was_tf = false;
	CudaCustomAllocator::Alloc *ws = nullptr;
	CudaCustomAllocator *allocator = nullptr;
	unsigned long long *dstats = nullptr;   // [0] rescored [1] overflow members [2] entries [3] negative
	int device = -1;
	bool failed = false;
};

} // namespace a2

#endif // A2_COMPILED
#endif
