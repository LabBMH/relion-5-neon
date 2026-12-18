// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef ACC_KERNEL_IMPL_SELECT_H_
#define ACC_KERNEL_IMPL_SELECT_H_

#include <cstdlib>
#include <cstring>

// Runtime opt-out switches for tiled/grouped wavg and backprojection kernels
// (adapted from genisvalentin/relion, GPLv2).
// Default: optimized paths ON; set RELION_WAVG_IMPL=0|orig or RELION_BP_IMPL=0|orig to force legacy kernels.
inline bool accUseOrigWavgKernel()
{
	static const bool orig = [] {
		const char *e = std::getenv("RELION_WAVG_IMPL");
		return (e != nullptr) && (std::strcmp(e, "orig") == 0 || std::strcmp(e, "0") == 0);
	}();
	return orig;
}

inline bool accUseOrigBackprojectKernel()
{
	static const bool orig = [] {
		const char *e = std::getenv("RELION_BP_IMPL");
		return (e != nullptr) && (std::strcmp(e, "orig") == 0 || std::strcmp(e, "0") == 0);
	}();
	return orig;
}

#endif /* ACC_KERNEL_IMPL_SELECT_H_ */
