// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
//
// Canonical registry of active RELION-5 Neon runtime environment variables
// shared between QSUB job script forwarding (src/pipeline_jobs.cpp) and the
// GUI "Show Active Neon Settings" dialog (src/gui_mainwindow.cpp), plus
// POSIX-safe shell single-quoting and env-prefix formatting (NEON-S2-11).
#ifndef RELION_NEON_ENV_REGISTRY_H_
#define RELION_NEON_ENV_REGISTRY_H_

#include <cstddef>
#include <cstdlib>
#include <map>
#include <string>

namespace neon_env
{

struct RegistryEntry
{
	const char *name;
	const char *default_label;
	const char *category; // "core", "sta", "blush", "warp", "companion"
	bool user_facing;     // true: shown in GUI settings by default; false: shown only when set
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

// Keep only POSIX shell identifier characters ([A-Za-z0-9_]) in an environment key.
inline std::string sanitizeEnvKey(const std::string &key)
{
	std::string clean;
	clean.reserve(key.size());
	for (std::size_t i = 0; i < key.size(); ++i)
	{
		const unsigned char ch = static_cast<unsigned char>(key[i]);
		if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') ||
		    (ch >= '0' && ch <= '9') || ch == '_')
		{
			clean.push_back(static_cast<char>(ch));
		}
	}
	return clean;
}

// Build a POSIX shell-agnostic "env K='V' ... " prefix for per-job variables.
inline std::string formatEnvPrefix(const std::map<std::string, std::string> &vars)
{
	std::string env_prefix;
	for (std::map<std::string, std::string>::const_iterator it = vars.begin(); it != vars.end(); ++it)
	{
		const std::string kclean = sanitizeEnvKey(it->first);
		const std::string vquoted = shellSingleQuote(it->second);
		if (!kclean.empty() && vquoted.size() > 2)
		{
			if (env_prefix.empty())
				env_prefix = "env ";
			env_prefix += kclean + "=" + vquoted + " ";
		}
	}
	return env_prefix;
}

// True when a registry entry should be shown in the GUI active settings view:
// always shown for user-facing settings, and shown for internal knobs when explicitly set.
inline bool isVisibleInSettings(const RegistryEntry &entry) noexcept
{
	if (entry.user_facing)
		return true;
	const char *val = std::getenv(entry.name);
	return (val != nullptr && val[0] != '\0');
}

// Single authoritative table of all Neon runtime variables forwarded into
// cluster submission scripts and reported in GUI settings.
inline const RegistryEntry *registryEntries(std::size_t &count) noexcept
{
	static const RegistryEntry kEntries[] = {
		// Core parity, allocator, I/O & cache
		{"RELION_STOCK_PARITY",           "0 (default OFF; 1 disables Neon runtime opts)", "core", true},
		{"RELION_ALLOC_OPT",              "1 (default ON, O(1) GPU allocator)", "core", true},
		{"RELION_STATIC_GPU_ALLOC",       "0 (default OFF, dynamic allocator)", "core", true},
		{"RELION_LOCAL_CACHE",            "1 (default ON for remote mounts)", "core", true},
		{"RELION_LOCAL_CACHE_DIR",        "(not set)", "core", true},
		{"RELION_LOCAL_CACHE_GB",         "(auto 50% up to 500 GiB)", "core", true},
		{"RELION_LOCAL_CACHE_MIN_FREE_GB","(default 100 GiB; 10% on <300 GiB)", "core", true},
		{"RELION_LOCAL_CACHE_MAX_FILE_GB","(default 0 = cache budget)", "core", false},
		{"RELION_LOCAL_CACHE_FSYNC",      "0 (default boot_id invalidation)", "core", false},
		{"RELION_LOCAL_CACHE_FORCE_LOCAL","0 (default OFF)", "core", false},
		{"RELION_ASYNC_3D_WRITE",         "1 (default ON)", "core", false},
		{"RELION_ASYNC_WRITE_MAX_MB",     "(auto)", "core", false},
		{"RELION_MOVIE_PREFETCH",         "1 (default ON)", "core", false},
		{"RELION_MOVIE_PREFETCH_MAX_MB",  "(auto)", "core", false},
		{"RELION_NO_MOVIE_PREFETCH",      "0 (default prefetch ON)", "core", false},
		{"RELION_NO_POOL_PREFETCH",       "0 (default prefetch ON)", "core", false},
		{"RELION_PREREAD_THREADS",        "(auto, 1-16)", "core", false},
		{"RELION_POOL_READER_THREADS",    "(auto, 1-16)", "core", false},
		{"RELION_SCRATCH_READER_THREADS", "4 (default, 1-16)", "core", false},
		{"RELION_AUTOPICK_IO_THREADS",    "4 (default, 1-16)", "core", false},
		{"RELION_CTFFIND_IO_THREADS",     "4 (default, 1-64)", "core", false},
		{"RELION_MPI_SHM_DISABLE",        "0 (default POSIX /dev/shm ON)", "core", true},
		{"RELION_LOCAL_STAGE_OUT",        "1 (default ON)", "core", false},
		{"RELION_IO_NFS_OPT",             "1 (default ON)", "core", false},
		{"RELION_AUTO_SCRATCH_ROOT",      "(auto /tmp or $TMPDIR)", "core", true},
		{"RELION_PEER_MEMORY",            "1 (default ON)", "core", false},
		{"RELION_CUDA_P2P",               "1 (default ON)", "core", false},
		{"RELION_BB6_AFFINITY",           "1 (default ON)", "core", false},
		{"RELION_NO_GPU_MOTIONCORR",      "0 (default GPU enabled with --gpu)", "core", true},
		{"RELION_NO_GPU_PREPROCESS",      "0 (default GPU enabled with --gpu)", "core", true},
		{"RELION_NO_GPU_MOTION",          "0 (default GPU enabled with --gpu)", "core", false},
		{"RELION_NO_GPU_CTF",             "0 (default GPU enabled with --gpu)", "core", true},
		{"RELION_NO_GPU_SUBTRACT",        "0 (default GPU enabled with --gpu)", "core", true},
		{"RELION_NO_GPU_POSTPROCESS",     "0 (default GPU enabled with --gpu)", "core", true},
		{"RELION_NO_GPU_MASK",            "0 (default GPU enabled with --gpu)", "core", true},
		{"RELION_NO_GPU_RECON",           "0 (default GPU enabled with --gpu)", "core", false},
		{"RELION_NO_GPU_RECONSTRUCT",     "0 (default GPU enabled with --gpu)", "core", true},
		{"RELION_A2_2D",                  "1 (default ON)", "core", false},
		{"RELION_A2_2D_P2P",              "1 (default ON)", "core", false},
		{"RELION_A2_2D_DESC_BATCH",       "1 (default ON)", "core", false},
		{"RELION_A2_BATCH",               "1 (default ON)", "core", false},
		{"RELION_BPREF_PIPE_D2H",         "1 (default ON)", "core", false},
		{"RELION_BPREF_SKIP_ZERO",        "1 (default ON)", "core", false},
		{"RELION_D10_CHAIN",              "1 (default ON)", "core", false},
		{"RELION_D10_SPARSE_CAND",        "1 (default ON)", "core", false},
		{"RELION_E1_MAX_P",               "(auto)", "core", false},
		{"RELION_E1_MAX_P_SCALE",         "(auto)", "core", false},
		{"RELION_DIRECT_PPREF_MGPU",      "1 (default ON)", "core", false},
		{"RELION_H8_TCACHE",              "1 (default ON)", "core", false},
		{"RELION_BP8_2D",                 "1 (default ON)", "core", false},
		{"RELION_FD2_FINE",               "1 (default ON)", "core", false},
		{"RELION_CPU_SIMD",               "auto (runtime AVX-512 -> AVX2+FMA -> scalar)", "core", true},
		{"RELION_CPU_ALIGN_DIFF2",        "1 (default ON)", "core", false},
		{"RELION_CPU_ALIGN_WSUM",         "1 (default ON)", "core", false},
		{"RELION_CPU_HYBRID_BP",          "1 (default ON)", "core", false},
		{"RELION_CPU_WEIGHT_OPT",         "1 (default ON)", "core", false},
		{"RELION_CPU_MSTEP_OPT",          "1 (default ON)", "core", false},
		{"RELION_CPU_3D_CLASS_PAR",       "1 (default ON)", "core", false},
		{"RELION_CPU_SKIP_ALIGN_FUSED",   "1 (default ON)", "core", false},
		{"RELION_CPU_SKIP_ALIGN_BP",      "1 (default ON)", "core", false},
		{"RELION_CPU_SKIP_ALIGN_PREP",    "1 (default ON)", "core", false},
		{"RELION_CPU_UTIL_OPT",           "1 (default ON)", "core", false},
		{"RELION_RECON_CPU_OPT",          "1 (default ON)", "core", false},
		{"RELION_AUTOPICK_CPU_OPT",       "1 (default ON)", "core", false},
		{"RELION_LOCALSYM_OPT",           "1 (default ON)", "core", false},
		{"RELION_CPU_LBFGS_OMP",          "1 (default ON)", "core", false},

		// SPA refinement, reconstruction, helical, preprocessing, CTF & polish
		{"RELION_VDAM_PIPE_OPT",          "1 (default ON)", "core", false},
		{"RELION_VDAM_MGPU_OPT",          "1 (default ON)", "core", false},
		{"RELION_VDAM_GPU_MSTEP",         "1 (default ON)", "core", false},
		{"RELION_VDAM_GPU_SYM",           "1 (default ON)", "core", false},
		{"RELION_REFINE_THR_OPT",         "1 (default ON)", "core", false},
		{"RELION_MAX_GPU_SCORERS",        "8 (default)", "core", true},
		{"RELION_RECON_SLAB_GPU",         "1 (default ON)", "core", false},
		{"RELION_RECON_SLAB_2STREAM",     "1 (default ON)", "core", false},
		{"RELION_RECON_BP_SLAB",          "1 (default ON)", "core", false},
		{"RELION_INIT_PAR",               "1 (default ON)", "core", false},
		{"RELION_H7_ODD_ZERNIKE",         "1 (default ON)", "core", false},
		{"RELION_CTFFIND_NO_BATCH",       "0 (default batch ON)", "core", true},
		{"RELION_CTFFIND_NO_SHM",         "0 (default /dev/shm ON)", "core", true},
		{"RELION_MULTIBODY_GPU_OPT",      "1 (default ON)", "core", false},
		{"RELION_MULTIBODY_HOST_MEM",     "1 (default ON)", "core", false},
		{"RELION_MULTIBODY_MSTEP_PIPE",   "1 (default ON)", "core", false},
		{"RELION_MULTIBODY_BATCH",        "1 (default ON)", "core", false},
		{"RELION_MULTIBODY_STOCK_BUG_COMPAT", "0 (default OFF)", "core", true},
		{"RELION_BP_COMPACT",             "1 (default ON)", "core", false},
		{"RELION_CTF_REG_FAST",           "1 (default ON)", "core", false},
		{"RELION_CTF_GPU_OPT",            "1 (default ON)", "core", false},
		{"RELION_CTF_WRITE_TEMP",         "0 (default RAM mode; 1 under STOCK_PARITY)", "core", false},
		{"RELION_PREPROCESS_OPT",         "1 (default ON)", "core", false},
		{"RELION_PREPROCESS_MPI_BALANCE", "1 (default ON)", "core", false},
		{"RELION_SUBTRACT_OPT",           "1 (default ON)", "core", false},
		{"RELION_SUBTRACT_MPI_BALANCE",   "1 (default ON)", "core", false},
		{"RELION_LOCRES_GPU_FAST",        "1 (default ON)", "core", false},
		{"RELION_SKIP_ALIGN_DBUF",        "1 (default ON)", "core", false},
		{"RELION_SKIP_ALIGN_EXT",         "1 (default ON)", "core", false},
		{"RELION_SKIP_ROTATE_GPU",        "1 (default ON)", "core", false},
		{"RELION_E2_EXTENDED",            "1 (default ON)", "core", false},
		{"RELION_SPARSE_PDF_DIR",         "1 (default ON)", "core", false},
		{"RELION_SMALL_L2_OPT",           "1 (default ON)", "core", false},
		{"RELION_MC_GPU_PIPE",            "1 (default ON)", "core", false},
		{"RELION_MC_TIER3_LATCH",         "1 (default ON)", "core", false},
		{"RELION_ESTIMATE_GAIN_OPT",      "1 (default ON)", "core", false},
		{"RELION_REPOSITION_OPT",         "1 (default ON)", "core", false},
		{"RELION_SUGGEST_TVALUE_OPT",     "1 (default ON)", "core", false},
		{"RELION_CLASS_RANKER_OPT",       "1 (default ON)", "core", false},
		{"RELION_POLISH_GPU_ASYNC",       "1 (default ON)", "core", false},
		{"RELION_POLISH_GPU_FP32",        "0 (default OFF, exact FP64)", "core", true},
		{"RELION_POLISH_GPU_PIPE",        "1 (default ON)", "core", false},
		{"RELION_POLISH_GPU_CROP_CC",     "1 (default ON)", "core", false},
		{"RELION_POLISH_CPU_ENGINE",      "1 (default ON)", "core", false},
		{"RELION_HELIX_OPT",              "1 (default ON)", "core", false},
		{"RELION_HELIX_GPU_OPT",          "1 (default ON)", "core", false},
		{"RELION_HELIX_CPU_OPT",          "1 (default ON)", "core", false},
		{"RELION_HELIX_SYM_GPU",          "1 (default ON)", "core", false},
		{"RELION_HELIX_STOCK_BUG_COMPAT", "0 (default OFF, 5 upstream helical fixes ON)", "core", true},
		{"RELION_AUTOPICK_LOG_GPU",       "1 (default ON with --gpu)", "core", false},

		// Cryo-ET / STA runtime controls
		{"RELION_TOMO_REFINE_OPT",        "1 (default ON)", "sta", true},
		{"RELION_TOMO_SKIP_ALIGN_GPU",    "1 (default ON)", "sta", true},
		{"RELION_TOMO_ALIGN_GPU",         "1 (default ON)", "sta", true},
		{"RELION_TOMO_ALIGN_GPU_OPT",     "1 (default ON)", "sta", false},
		{"RELION_TOMO_ALIGN_OZAKI",       "1 (default ON)", "sta", false},
		{"RELION_TOMO_CTF_GPU",           "1 (default ON)", "sta", true},
		{"RELION_TOMO_CTF_CACHE",         "1 (default ON)", "sta", false},
		{"RELION_TOMO_SUBTOMO_GPU",       "1 (default ON)", "sta", true},
		{"RELION_TOMO_SUBTOMO_OPT",       "1 (default ON)", "sta", false},
		{"RELION_TOMO_RECON_PART_GPU",    "1 (default ON)", "sta", true},
		{"RELION_TOMO_RECON_PART_PLANE",  "1 (default ON)", "sta", false},
		{"RELION_TOMO_RECON_PART_PLANE_FORCE", "0 (default OFF)", "sta", false},
		{"RELION_TOMO_RECON_PART_EXTRACT_OPT", "1 (default ON)", "sta", false},
		{"RELION_TOMO_ASYNC_BACKUP",      "1 (default ON)", "sta", false},
		{"RELION_TOMO_RECON_TOMO_GPU",    "1 (default ON)", "sta", true},
		{"RELION_TOMO_RECON_TOMO_OPT",    "1 (default ON)", "sta", false},
		{"RELION_TOMO_RECON_GPU_OPT",     "1 (default ON)", "sta", false},
		{"RELION_TOMO_TAPER_OPT",         "1 (default ON)", "sta", false},
		{"RELION_TOMO_BIN_STACK_STREAM",  "1 (default ON)", "sta", false},
		{"RELION_TOMO_CATALOGUE_OPT",     "1 (default ON)", "sta", false},
		{"RELION_TOMO_CPU_OPT",           "1 (default ON)", "sta", false},
		{"RELION_TOMO_IO_OPT",            "1 (default ON)", "sta", false},
		{"RELION_TOMO_ASYNC_IO",          "1 (default ON)", "sta", false},
		{"RELION_TOMO_MPI_BALANCE",       "1 (default ON)", "sta", false},
		{"RELION_TOMO_STOCK_BUG_COMPAT",  "0 (default OFF)", "sta", true},

		// Blush, Topaz, SIDESPLITTER & RECOVAR companions
		{"RELION_BLUSH_NO_DAEMON",        "0 (default daemon ON)", "blush", true},
		{"RELION_BLUSH_KEEP_FILES",       "0 (default OFF)", "blush", true},
		{"RELION_BLUSH_PRECISION",        "fp32 (lossless default)", "blush", true},
		{"RELION_BLUSH_AUTO_BENCH",       "1 (default ON when PRECISION=auto)", "blush", true},
		{"RELION_BLUSH_BATCH_SIZE",       "(default)", "blush", true},
		{"RELION_BLUSH_COMPILE",          "0 (default OFF)", "blush", true},
		{"RELION_BLUSH_MPI_PARALLEL",     "1 (default ON)", "blush", true},
		{"RELION_BLUSH_ARGS",             "(not set)", "blush", true},
		{"RELION_TOPAZ_NO_DAEMON",        "0 (default daemon ON)", "companion", true},
		{"RELION_SIDESPLITTER_AUTO_GPU",  "1 (default ON)", "companion", true},
		{"SIDESPLITTER",                  "(auto-discovered)", "companion", true},
		{"SIDESPLITTER_GPU",              "(auto)", "companion", true},
		{"SIDESPLITTER_GPU_MIN_FREE_MB",  "(default)", "companion", true},
		{"SIDESPLITTER_THREADS",          "(auto)", "companion", true},
		{"SIDESPLITTER_MASK",             "(auto)", "companion", true},
		{"SIDESPLITTER_EXTRA_ARGS",       "(not set)", "companion", true},
		{"SIDESPLITTER_WISDOM",           "(not set)", "companion", true},
		{"RECOVAR_PYTHON_PATH",           "(auto-discovered)", "companion", true},
		{"RECOVAR_SCRATCH_BASE",          "(auto)", "companion", true},

		// Warp / WarpTools out-of-process bridge
		{"WARP_ENV_PREFIX",               "(auto-discovered)", "warp", true},
		{"RELION_WARP_BIN",               "(auto-discovered)", "warp", true},
		{"RELION_WARP_MODEL_DIR",         "(auto-discovered)", "warp", true},
		{"RELION_WARP_SCRATCH_DIR",       "(auto local NVMe / tmp)", "warp", true},
		{"RELION_WARP_SCRATCH_MAX_GB",    "(auto)", "warp", true},
		{"RELION_WARP_SCRATCH_MIN_FREE_GB","(auto)", "warp", true},
		{"RELION_WARP_STAGE_MOVIES",      "(auto)", "warp", true},
		{"RELION_WARP_PYTHON",            "(auto-discovered)", "warp", true},
		{"WARP_MODELS",                   "(not set)", "warp", true},
		{"WARP_BOXNET3_DIR",              "(not set)", "warp", true},
		{"WARP_BOXNET2_DIR",              "(not set)", "warp", true}
	};
	count = sizeof(kEntries) / sizeof(kEntries[0]);
	return kEntries;
}

} // namespace neon_env

#endif // RELION_NEON_ENV_REGISTRY_H_
