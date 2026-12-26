// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
//
// Canonical registry of active RELION-5 Neon runtime environment variables
// shared between QSUB job script forwarding (src/pipeline_jobs.cpp) and the
// GUI "Show Active Neon Settings" dialog (src/gui_mainwindow.cpp), plus
// POSIX-safe shell single-quoting (NEON-S2-11).
#ifndef RELION_NEON_ENV_REGISTRY_H_
#define RELION_NEON_ENV_REGISTRY_H_

#include <cstddef>
#include <string>

namespace neon_env
{

struct RegistryEntry
{
	const char *name;
	const char *default_label;
	const char *category; // "core", "sta", "blush", "warp", "companion"
};

// Safely wrap a value in POSIX single quotes (' -> '\'' ), preserving valid path
// characters (+, ~, @, =, spaces, etc.) verbatim with zero shell injection risk.
// Control characters (including newlines / carriage returns / NUL) are stripped so
// an exported assignment can never break out of a single script line.
inline std::string shellSingleQuote(const std::string &val)
{
	std::string out;
	out.reserve(val.size() + 4);
	out.push_back('\'');
	for (std::size_t i = 0; i < val.size(); ++i)
	{
		const unsigned char ch = static_cast<unsigned char>(val[i]);
		if (ch < 0x20u || ch == 0x7fu)
			continue;
		if (ch == '\'')
			out.append("'\\''");
		else
			out.push_back(static_cast<char>(ch));
	}
	out.push_back('\'');
	return out;
}

// Single authoritative table of all Neon runtime variables forwarded into
// cluster submission scripts and reported in GUI settings.
inline const RegistryEntry *registryEntries(std::size_t &count) noexcept
{
	static const RegistryEntry kEntries[] = {
		// Core parity, allocator, I/O & cache
		{"RELION_STOCK_PARITY",           "0 (default OFF; 1 disables Neon runtime opts)", "core"},
		{"RELION_ALLOC_OPT",              "1 (default ON, O(1) GPU allocator)", "core"},
		{"RELION_STATIC_GPU_ALLOC",       "0 (default OFF, dynamic allocator)", "core"},
		{"RELION_LOCAL_CACHE",            "1 (default ON for remote mounts)", "core"},
		{"RELION_LOCAL_CACHE_DIR",        "(not set)", "core"},
		{"RELION_LOCAL_CACHE_GB",         "(auto 50% up to 500 GiB)", "core"},
		{"RELION_LOCAL_CACHE_MIN_FREE_GB","(default 100 GiB; 10% on <300 GiB)", "core"},
		{"RELION_LOCAL_CACHE_MAX_FILE_GB","(default 0 = cache budget)", "core"},
		{"RELION_LOCAL_CACHE_FSYNC",      "0 (default boot_id invalidation)", "core"},
		{"RELION_LOCAL_CACHE_FORCE_LOCAL","0 (default OFF)", "core"},
		{"RELION_ASYNC_3D_WRITE",         "1 (default ON)", "core"},
		{"RELION_ASYNC_WRITE_MAX_MB",     "(auto)", "core"},
		{"RELION_MOVIE_PREFETCH",         "1 (default ON)", "core"},
		{"RELION_MOVIE_PREFETCH_MAX_MB",  "(auto)", "core"},
		{"RELION_NO_MOVIE_PREFETCH",      "0 (default prefetch ON)", "core"},
		{"RELION_NO_POOL_PREFETCH",       "0 (default prefetch ON)", "core"},
		{"RELION_PREREAD_THREADS",        "(auto, 1-16)", "core"},
		{"RELION_POOL_READER_THREADS",    "(auto, 1-16)", "core"},
		{"RELION_SCRATCH_READER_THREADS", "4 (default, 1-16)", "core"},
		{"RELION_AUTOPICK_IO_THREADS",    "4 (default, 1-16)", "core"},
		{"RELION_CTFFIND_IO_THREADS",     "4 (default, 1-64)", "core"},
		{"RELION_MPI_SHM_DISABLE",        "0 (default POSIX /dev/shm ON)", "core"},
		{"RELION_LOCAL_STAGE_OUT",        "1 (default ON)", "core"},
		{"RELION_IO_NFS_OPT",             "1 (default ON)", "core"},
		{"RELION_AUTO_SCRATCH_ROOT",      "(auto /tmp or $TMPDIR)", "core"},
		{"RELION_PEER_MEMORY",            "1 (default ON)", "core"},
		{"RELION_CUDA_P2P",               "1 (default ON)", "core"},
		{"RELION_BB6_AFFINITY",           "1 (default ON)", "core"},
		{"RELION_NO_GPU_MOTIONCORR",      "0 (default GPU enabled with --gpu)", "core"},
		{"RELION_NO_GPU_PREPROCESS",      "0 (default GPU enabled with --gpu)", "core"},
		{"RELION_NO_GPU_MOTION",          "0 (default GPU enabled with --gpu)", "core"},
		{"RELION_NO_GPU_CTF",             "0 (default GPU enabled with --gpu)", "core"},
		{"RELION_NO_GPU_SUBTRACT",        "0 (default GPU enabled with --gpu)", "core"},
		{"RELION_NO_GPU_POSTPROCESS",     "0 (default GPU enabled with --gpu)", "core"},
		{"RELION_NO_GPU_MASK",            "0 (default GPU enabled with --gpu)", "core"},
		{"RELION_NO_GPU_RECON",           "0 (default GPU enabled with --gpu)", "core"},
		{"RELION_NO_GPU_RECONSTRUCT",     "0 (default GPU enabled with --gpu)", "core"},
		{"RELION_A2_2D",                  "1 (default ON)", "core"},
		{"RELION_A2_2D_P2P",              "1 (default ON)", "core"},
		{"RELION_A2_2D_DESC_BATCH",       "1 (default ON)", "core"},
		{"RELION_A2_BATCH",               "1 (default ON)", "core"},
		{"RELION_BPREF_PIPE_D2H",         "1 (default ON)", "core"},
		{"RELION_BPREF_SKIP_ZERO",        "1 (default ON)", "core"},
		{"RELION_D10_CHAIN",              "1 (default ON)", "core"},
		{"RELION_D10_SPARSE_CAND",        "1 (default ON)", "core"},
		{"RELION_E1_MAX_P",               "(auto)", "core"},
		{"RELION_E1_MAX_P_SCALE",         "(auto)", "core"},
		{"RELION_DIRECT_PPREF_MGPU",      "1 (default ON)", "core"},
		{"RELION_H8_TCACHE",              "1 (default ON)", "core"},
		{"RELION_BP8_2D",                 "1 (default ON)", "core"},
		{"RELION_FD2_FINE",               "1 (default ON)", "core"},
		{"RELION_CPU_SIMD",               "auto (runtime AVX-512 -> AVX2+FMA -> scalar)", "core"},
		{"RELION_CPU_ALIGN_DIFF2",        "1 (default ON)", "core"},
		{"RELION_CPU_ALIGN_WSUM",         "1 (default ON)", "core"},
		{"RELION_CPU_HYBRID_BP",          "1 (default ON)", "core"},
		{"RELION_CPU_WEIGHT_OPT",         "1 (default ON)", "core"},
		{"RELION_CPU_MSTEP_OPT",          "1 (default ON)", "core"},
		{"RELION_CPU_3D_CLASS_PAR",       "1 (default ON)", "core"},
		{"RELION_CPU_SKIP_ALIGN_FUSED",   "1 (default ON)", "core"},
		{"RELION_CPU_SKIP_ALIGN_BP",      "1 (default ON)", "core"},
		{"RELION_CPU_SKIP_ALIGN_PREP",    "1 (default ON)", "core"},
		{"RELION_CPU_UTIL_OPT",           "1 (default ON)", "core"},
		{"RELION_RECON_CPU_OPT",          "1 (default ON)", "core"},
		{"RELION_AUTOPICK_CPU_OPT",       "1 (default ON)", "core"},
		{"RELION_LOCALSYM_OPT",           "1 (default ON)", "core"},
		{"RELION_CPU_LBFGS_OMP",          "1 (default ON)", "core"},

		// SPA refinement, reconstruction, helical, preprocessing, CTF & polish
		{"RELION_VDAM_PIPE_OPT",          "1 (default ON)", "core"},
		{"RELION_VDAM_MGPU_OPT",          "1 (default ON)", "core"},
		{"RELION_VDAM_GPU_MSTEP",         "1 (default ON)", "core"},
		{"RELION_VDAM_GPU_SYM",           "1 (default ON)", "core"},
		{"RELION_REFINE_THR_OPT",         "1 (default ON)", "core"},
		{"RELION_MAX_GPU_SCORERS",        "8 (default)", "core"},
		{"RELION_RECON_SLAB_GPU",         "1 (default ON)", "core"},
		{"RELION_RECON_SLAB_2STREAM",     "1 (default ON)", "core"},
		{"RELION_RECON_BP_SLAB",          "1 (default ON)", "core"},
		{"RELION_INIT_PAR",               "1 (default ON)", "core"},
		{"RELION_H7_ODD_ZERNIKE",         "1 (default ON)", "core"},
		{"RELION_CTFFIND_NO_BATCH",       "0 (default batch ON)", "core"},
		{"RELION_CTFFIND_NO_SHM",         "0 (default /dev/shm ON)", "core"},
		{"RELION_MULTIBODY_GPU_OPT",      "1 (default ON)", "core"},
		{"RELION_MULTIBODY_HOST_MEM",     "1 (default ON)", "core"},
		{"RELION_MULTIBODY_MSTEP_PIPE",   "1 (default ON)", "core"},
		{"RELION_MULTIBODY_BATCH",        "1 (default ON)", "core"},
		{"RELION_MULTIBODY_STOCK_BUG_COMPAT", "0 (default OFF)", "core"},
		{"RELION_BP_COMPACT",             "1 (default ON)", "core"},
		{"RELION_CTF_REG_FAST",           "1 (default ON)", "core"},
		{"RELION_CTF_GPU_OPT",            "1 (default ON)", "core"},
		{"RELION_CTF_WRITE_TEMP",         "0 (default RAM mode; 1 under STOCK_PARITY)", "core"},
		{"RELION_PREPROCESS_OPT",         "1 (default ON)", "core"},
		{"RELION_PREPROCESS_MPI_BALANCE", "1 (default ON)", "core"},
		{"RELION_SUBTRACT_OPT",           "1 (default ON)", "core"},
		{"RELION_SUBTRACT_MPI_BALANCE",   "1 (default ON)", "core"},
		{"RELION_LOCRES_GPU_FAST",        "1 (default ON)", "core"},
		{"RELION_SKIP_ALIGN_DBUF",        "1 (default ON)", "core"},
		{"RELION_SKIP_ALIGN_EXT",         "1 (default ON)", "core"},
		{"RELION_SKIP_ROTATE_GPU",        "1 (default ON)", "core"},
		{"RELION_E2_EXTENDED",            "1 (default ON)", "core"},
		{"RELION_SPARSE_PDF_DIR",         "1 (default ON)", "core"},
		{"RELION_SMALL_L2_OPT",           "1 (default ON)", "core"},
		{"RELION_MC_GPU_PIPE",            "1 (default ON)", "core"},
		{"RELION_MC_TIER3_LATCH",         "1 (default ON)", "core"},
		{"RELION_ESTIMATE_GAIN_OPT",      "1 (default ON)", "core"},
		{"RELION_REPOSITION_OPT",         "1 (default ON)", "core"},
		{"RELION_SUGGEST_TVALUE_OPT",     "1 (default ON)", "core"},
		{"RELION_CLASS_RANKER_OPT",       "1 (default ON)", "core"},
		{"RELION_POLISH_GPU_ASYNC",       "1 (default ON)", "core"},
		{"RELION_POLISH_GPU_FP32",        "0 (default OFF, exact FP64)", "core"},
		{"RELION_POLISH_GPU_PIPE",        "1 (default ON)", "core"},
		{"RELION_POLISH_GPU_CROP_CC",     "1 (default ON)", "core"},
		{"RELION_POLISH_CPU_ENGINE",      "1 (default ON)", "core"},
		{"RELION_HELIX_OPT",              "1 (default ON)", "core"},
		{"RELION_HELIX_GPU_OPT",          "1 (default ON)", "core"},
		{"RELION_HELIX_CPU_OPT",          "1 (default ON)", "core"},
		{"RELION_HELIX_SYM_GPU",          "1 (default ON)", "core"},
		{"RELION_HELIX_STOCK_BUG_COMPAT", "0 (default OFF, 5 upstream helical fixes ON)", "core"},
		{"RELION_AUTOPICK_LOG_GPU",       "1 (default ON with --gpu)", "core"},

		// Cryo-ET / STA runtime controls
		{"RELION_TOMO_REFINE_OPT",        "1 (default ON)", "sta"},
		{"RELION_TOMO_SKIP_ALIGN_GPU",    "1 (default ON)", "sta"},
		{"RELION_TOMO_ALIGN_GPU",         "1 (default ON)", "sta"},
		{"RELION_TOMO_ALIGN_GPU_OPT",     "1 (default ON)", "sta"},
		{"RELION_TOMO_ALIGN_OZAKI",       "1 (default ON)", "sta"},
		{"RELION_TOMO_CTF_GPU",           "1 (default ON)", "sta"},
		{"RELION_TOMO_CTF_CACHE",         "1 (default ON)", "sta"},
		{"RELION_TOMO_SUBTOMO_GPU",       "1 (default ON)", "sta"},
		{"RELION_TOMO_SUBTOMO_OPT",       "1 (default ON)", "sta"},
		{"RELION_TOMO_RECON_PART_GPU",    "1 (default ON)", "sta"},
		{"RELION_TOMO_RECON_PART_PLANE",  "1 (default ON)", "sta"},
		{"RELION_TOMO_RECON_PART_PLANE_FORCE", "0 (default OFF)", "sta"},
		{"RELION_TOMO_RECON_PART_EXTRACT_OPT", "1 (default ON)", "sta"},
		{"RELION_TOMO_ASYNC_BACKUP",      "1 (default ON)", "sta"},
		{"RELION_TOMO_RECON_TOMO_GPU",    "1 (default ON)", "sta"},
		{"RELION_TOMO_RECON_TOMO_OPT",    "1 (default ON)", "sta"},
		{"RELION_TOMO_RECON_GPU_OPT",     "1 (default ON)", "sta"},
		{"RELION_TOMO_TAPER_OPT",         "1 (default ON)", "sta"},
		{"RELION_TOMO_BIN_STACK_STREAM",  "1 (default ON)", "sta"},
		{"RELION_TOMO_CATALOGUE_OPT",     "1 (default ON)", "sta"},
		{"RELION_TOMO_CPU_OPT",           "1 (default ON)", "sta"},
		{"RELION_TOMO_IO_OPT",            "1 (default ON)", "sta"},
		{"RELION_TOMO_ASYNC_IO",          "1 (default ON)", "sta"},
		{"RELION_TOMO_MPI_BALANCE",       "1 (default ON)", "sta"},
		{"RELION_TOMO_STOCK_BUG_COMPAT",  "0 (default OFF)", "sta"},

		// Blush, Topaz, SIDESPLITTER & RECOVAR companions
		{"RELION_BLUSH_NO_DAEMON",        "0 (default daemon ON)", "blush"},
		{"RELION_BLUSH_KEEP_FILES",       "0 (default OFF)", "blush"},
		{"RELION_BLUSH_PRECISION",        "fp32 (lossless default)", "blush"},
		{"RELION_BLUSH_AUTO_BENCH",       "1 (default ON when PRECISION=auto)", "blush"},
		{"RELION_BLUSH_BATCH_SIZE",       "(default)", "blush"},
		{"RELION_BLUSH_COMPILE",          "0 (default OFF)", "blush"},
		{"RELION_BLUSH_MPI_PARALLEL",     "1 (default ON)", "blush"},
		{"RELION_BLUSH_ARGS",             "(not set)", "blush"},
		{"RELION_TOPAZ_NO_DAEMON",        "0 (default daemon ON)", "companion"},
		{"RELION_SIDESPLITTER_AUTO_GPU",  "1 (default ON)", "companion"},
		{"SIDESPLITTER",                  "(auto-discovered)", "companion"},
		{"SIDESPLITTER_GPU",              "(auto)", "companion"},
		{"SIDESPLITTER_GPU_MIN_FREE_MB",  "(default)", "companion"},
		{"SIDESPLITTER_THREADS",          "(auto)", "companion"},
		{"SIDESPLITTER_MASK",             "(auto)", "companion"},
		{"SIDESPLITTER_EXTRA_ARGS",       "(not set)", "companion"},
		{"SIDESPLITTER_WISDOM",           "(not set)", "companion"},
		{"RECOVAR_PYTHON_PATH",           "(auto-discovered)", "companion"},
		{"RECOVAR_SCRATCH_BASE",          "(auto)", "companion"},

		// Warp / WarpTools out-of-process bridge
		{"WARP_ENV_PREFIX",               "(auto-discovered)", "warp"},
		{"RELION_WARP_BIN",               "(auto-discovered)", "warp"},
		{"RELION_WARP_MODEL_DIR",         "(auto-discovered)", "warp"},
		{"RELION_WARP_SCRATCH_DIR",       "(auto local NVMe / tmp)", "warp"},
		{"RELION_WARP_SCRATCH_MAX_GB",    "(auto)", "warp"},
		{"RELION_WARP_SCRATCH_MIN_FREE_GB","(auto)", "warp"},
		{"RELION_WARP_STAGE_MOVIES",      "(auto)", "warp"},
		{"RELION_WARP_PYTHON",            "(auto-discovered)", "warp"},
		{"WARP_MODELS",                   "(not set)", "warp"},
		{"WARP_BOXNET3_DIR",              "(not set)", "warp"},
		{"WARP_BOXNET2_DIR",              "(not set)", "warp"}
	};
	count = sizeof(kEntries) / sizeof(kEntries[0]);
	return kEntries;
}

} // namespace neon_env

#endif // RELION_NEON_ENV_REGISTRY_H_
