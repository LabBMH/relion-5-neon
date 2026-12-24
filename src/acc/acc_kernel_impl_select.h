// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef ACC_KERNEL_IMPL_SELECT_H_
#define ACC_KERNEL_IMPL_SELECT_H_

#include <cstdlib>
#include <cstring>
#include "src/neon_env.h"

// Runtime opt-out switches for tiled/grouped wavg and backprojection kernels
// (adapted from genisvalentin/relion, GPLv2).
// Default: optimized paths ON; set RELION_WAVG_IMPL=0|orig or RELION_BP_IMPL=0|orig (or RELION_STOCK_PARITY=1) to force legacy kernels.
inline bool accUseOrigWavgKernel()
{
	if (neon_env::stockParity())
		return true;
	const char *e = std::getenv("RELION_WAVG_IMPL");
	if (e != nullptr && std::strcmp(e, "orig") == 0)
		return true;
	return !neon_env::flag("RELION_WAVG_IMPL", true, /*honor_parity=*/false);
}

inline bool accUseOrigBackprojectKernel()
{
	if (neon_env::stockParity())
		return true;
	const char *e = std::getenv("RELION_BP_IMPL");
	if (e != nullptr && std::strcmp(e, "orig") == 0)
		return true;
	return !neon_env::flag("RELION_BP_IMPL", true, /*honor_parity=*/false);
}

#endif /* ACC_KERNEL_IMPL_SELECT_H_ */
