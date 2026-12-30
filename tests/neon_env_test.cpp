// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Unit tests for P7-06 unified neon_env parser and complete RELION_STOCK_PARITY=1 enforcement.
#include <catch2/catch.hpp>

#include "src/neon_env.h"
#include "src/neon_env_registry.h"
#include "tests/test_helpers.h"
#include "src/acc/settings.h"
#include "src/local_cache.h"
#include "src/mrcs_reader.h"
#include "src/mrcs_writer.h"
#include "src/i49_writer.h"
#include "src/peer_memory.h"
#include "src/cpu_skip_align_kernels.h"
#include "src/acc/cuda/cuda_helix.h"
#include "src/jaz/tomography/tomo_neon_opt.h"
#include "src/jaz/cuda/tomo_align_gpu.h"
#include "src/preprocessing.h"
#include "src/particle_subtractor.h"
#include "src/acc/acc_kernel_impl_select.h"
#include "src/acc/cuda/cuda_particle_subtract.h"
#include "src/acc/cuda/cuda_reconstruct.h"
#include "src/acc/cuda/cuda_ctf_refine.h"
#include "src/acc/cuda/e2_local_batch.cuh"
#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_settings.h"
#endif

#include <cstdlib>
#include <cstring>
#include <string>

namespace
{

using neon_test::ScopedEnv;

} // namespace

TEST_CASE("P7-06 neon_env parses booleans, keywords, whitespace, garbage, and disableFlag consistently", "[v5011][p706][neon_env]")
{
	ScopedEnv clear_sp("RELION_STOCK_PARITY", nullptr);

	// Unset / empty / whitespace / garbage -> default
	{
		ScopedEnv e("RELION_NEON_TEST_FLAG", nullptr);
		CHECK(neon_env::flag("RELION_NEON_TEST_FLAG", true) == true);
		CHECK(neon_env::flag("RELION_NEON_TEST_FLAG", false) == false);
		CHECK(neon_env::mode("RELION_NEON_TEST_FLAG", 1, 2) == 1);
		CHECK(neon_env::disableFlag("RELION_NEON_TEST_FLAG") == false);
	}
	for (const char *empty_or_bad : {"", "   ", "\t\n", "maybe", "1abc", "true1"})
	{
		ScopedEnv e("RELION_NEON_TEST_FLAG", empty_or_bad);
		CHECK(neon_env::flag("RELION_NEON_TEST_FLAG", true) == true);
		CHECK(neon_env::flag("RELION_NEON_TEST_FLAG", false) == false);
		CHECK(neon_env::mode("RELION_NEON_TEST_FLAG", 1, 2) == 1);
		CHECK(neon_env::disableFlag("RELION_NEON_TEST_FLAG") == false);
	}

	// Falsy tokens (including =0, =false, =no, =off) MUST NOT trigger disableFlag!
	for (const char *falsy : {"0", " 0 ", "false", "FALSE", "False", "no", "NO", "off", "OFF", "n", "f"})
	{
		ScopedEnv e("RELION_NEON_TEST_FLAG", falsy);
		CHECK(neon_env::flag("RELION_NEON_TEST_FLAG", true) == false);
		CHECK(neon_env::mode("RELION_NEON_TEST_FLAG", 1, 2) == 0);
		CHECK(neon_env::disableFlag("RELION_NEON_TEST_FLAG") == false);
	}

	// Truthy tokens
	for (const char *truthy : {"1", " 1 ", "true", "TRUE", "True", "yes", "YES", "on", "ON", "y", "t", "2"})
	{
		ScopedEnv e("RELION_NEON_TEST_FLAG", truthy);
		CHECK(neon_env::flag("RELION_NEON_TEST_FLAG", false) == true);
		CHECK(neon_env::disableFlag("RELION_NEON_TEST_FLAG") == true);
	}

	// Mode clamping (0..max_val)
	{
		ScopedEnv e("RELION_NEON_TEST_MODE", "-5");
		CHECK(neon_env::mode("RELION_NEON_TEST_MODE", 1, 2) == 0);
	}
	{
		ScopedEnv e("RELION_NEON_TEST_MODE", "2");
		CHECK(neon_env::mode("RELION_NEON_TEST_MODE", 1, 2) == 2);
	}
	{
		ScopedEnv e("RELION_NEON_TEST_MODE", "99");
		CHECK(neon_env::mode("RELION_NEON_TEST_MODE", 1, 2) == 2);
	}

	// Primary + alias disableFlag (e.g. RELION_NO_GPU_RECONSTRUCT / RELION_NO_GPU_RECON)
	{
		ScopedEnv p("RELION_NEON_PRIMARY_DIS", nullptr);
		ScopedEnv a("RELION_NEON_ALIAS_DIS", "1");
		CHECK(neon_env::disableFlag("RELION_NEON_PRIMARY_DIS", "RELION_NEON_ALIAS_DIS") == true);
	}
	{
		// Explicit primary=0 overrides alias=1
		ScopedEnv p("RELION_NEON_PRIMARY_DIS", "0");
		ScopedEnv a("RELION_NEON_ALIAS_DIS", "1");
		CHECK(neon_env::disableFlag("RELION_NEON_PRIMARY_DIS", "RELION_NEON_ALIAS_DIS") == false);
	}
	{
		ScopedEnv p("RELION_NEON_PRIMARY_DIS", "false");
		ScopedEnv a("RELION_NEON_ALIAS_DIS", nullptr);
		CHECK(neon_env::disableFlag("RELION_NEON_PRIMARY_DIS", "RELION_NEON_ALIAS_DIS") == false);
	}

	// Overflow / 64->32-bit truncation / errno preservation / nullptr safety (Wave 3 P0 #2)
	{
		CHECK(neon_env::flag(nullptr, true) == true);
		CHECK(neon_env::flag(nullptr, false) == false);
		CHECK(neon_env::disableFlag(nullptr) == false);
		CHECK(neon_env::disableFlag(nullptr, nullptr) == false);
		CHECK(neon_env::mode(nullptr, 2, 2) == 2);
		CHECK(neon_env::intVal(nullptr, 7, 1, 10) == 7);

		// Valid INT_MAX / INT_MIN boundaries
		{
			ScopedEnv e("RELION_NEON_TEST_OVF", "2147483647");
			CHECK(neon_env::intVal("RELION_NEON_TEST_OVF", 5, -100, INT_MAX) == INT_MAX);
			CHECK(neon_env::mode("RELION_NEON_TEST_OVF", 1, 2) == 2);
			CHECK(neon_env::flag("RELION_NEON_TEST_OVF", false) == true);
		}
		{
			ScopedEnv e("RELION_NEON_TEST_OVF", "-2147483648");
			CHECK(neon_env::intVal("RELION_NEON_TEST_OVF", 5, INT_MIN, 100) == INT_MIN);
			CHECK(neon_env::mode("RELION_NEON_TEST_OVF", 1, 2) == 0);
		}

		// Out-of-int-range / ERANGE strings MUST fall back to default and preserve caller errno
		for (const char *ovf : {"2147483648", "-2147483649", "4294967296", "99999999999999999999", "-99999999999999999999"})
		{
			ScopedEnv e("RELION_NEON_TEST_OVF", ovf);
			errno = ENOENT;
			CHECK(neon_env::flag("RELION_NEON_TEST_OVF", true) == true);
			CHECK(errno == ENOENT);
			CHECK(neon_env::mode("RELION_NEON_TEST_OVF", 1, 2) == 1);
			CHECK(errno == ENOENT);
			CHECK(neon_env::intVal("RELION_NEON_TEST_OVF", 42, 0, 100) == 42);
			CHECK(errno == ENOENT);
		}
	}

	// Epoch invalidation & NEON_ENV_CACHED_* fast-path refresh
	const uint32_t ep0 = neon_env::cacheEpoch().load();
	neon_env::invalidateCache();
	CHECK(neon_env::cacheEpoch().load() == ep0 + 1u);
	{
		ScopedEnv e("RELION_NEON_TEST_CACHED", "2");
		neon_env::invalidateCache();
		auto readCached = []() -> int { return NEON_ENV_CACHED_MODE("RELION_NEON_TEST_CACHED", 1, 2); };
		CHECK(readCached() == 2);
		setenv("RELION_NEON_TEST_CACHED", "0", 1);
		neon_env::invalidateCache();
		CHECK(readCached() == 0);
	}

	// uniqueTmpPath generates distinct sibling paths on every call
	{
		const std::string t1 = neon_env::uniqueTmpPath("/tmp/example.star");
		const std::string t2 = neon_env::uniqueTmpPath("/tmp/example.star");
		CHECK(t1 != t2);
		CHECK(t1.find("/tmp/example.star.tmp.") == 0);
		CHECK(t2.find("/tmp/example.star.tmp.") == 0);
	}
}

TEST_CASE("P7-06 RELION_STOCK_PARITY=1 disables all Neon optimization toggles uniformly", "[v5011][p706][neon_env]")
{
	ScopedEnv sp("RELION_STOCK_PARITY", "1");
	CHECK(neon_env::stockParity() == true);

	// Even when explicit opt-in/mode=2 is set, RELION_STOCK_PARITY=1 wins for honor_parity=true switches
	ScopedEnv e1("RELION_VDAM_PIPE_OPT", "2");
	ScopedEnv e2("RELION_LOCAL_STAGE_OUT", "1");
	ScopedEnv e3("RELION_IO_NFS_OPT", "2");
	ScopedEnv e4("RELION_E2_LOCAL_BATCH", "2");
	ScopedEnv e5("RELION_NO_POOL_PREFETCH", "0");
	ScopedEnv e6("RELION_NO_GPU_DIRECT_PPREF", "false");
	ScopedEnv e7("RELION_FIRSTITER_CC_OPT", "2");

	CHECK(getVdamPipeOptMode() == 0);
	CHECK(getRefineThrOptMode() == 0);
	CHECK(getVdamMgpuOptMode() == 0);
	CHECK(getReconSlabGpuMode() == 0);
	CHECK(getCtfRegFastMode() == 0);
	CHECK(getPolishGpuAsyncMode() == 0);
	CHECK(getPolishGpuFp32Mode() == 0);
	CHECK(getSmallL2OptMode() == 0);
	CHECK(getBlushMpiParallelMode() == 0);
	CHECK(getMultibodyGpuOptMode() == 0);

	CHECK(relion_cache::tomoIoOptMode() == 0);
	CHECK(relion_io::getLocalStageOutMode() == 0);
	CHECK(MrcsFastReader::getIoNfsOptMode() == 0);
	CHECK(i49w::poolOn() == false);
	CHECK(i49w::async3dMode() == 0);
	CHECK(i49w::enabled() == false);
	CHECK(neon_peer::peerMemoryMode() == 0);

	CHECK(cpu_sa::fusedMode() == 0);
	CHECK(cpu_sa::bpMode() == 0);
	CHECK(relion_helix::gpuOptMode() == 0);
	CHECK(relion_tomo::cpuOptMode() == 0);
	CHECK(relion_tomo::reconPartGpuMode() == 0);
	CHECK(relion_tomo::alignGpuMode() == 0);
	CHECK(relion_tomo::tomoAlignGpuOptMode() == 0);

	CHECK(getPreprocessOptMode() == 0);
	CHECK(getPreprocessMpiBalanceMode() == 0);
	CHECK(relionSubtractOptMode() == 0);
	CHECK(relionSubtractMpiBalanceMode() == 0);
	CHECK(getCtfGpuOptMode() == 0);
	CHECK(accUseOrigWavgKernel() == true);
	CHECK(accUseOrigBackprojectKernel() == true);
	CHECK(e2::mode() == 0);
	CHECK(e2::extendedMode() == 0);
	CHECK(e2::e1MaxStandaloneP(-1) == 14000L);
#ifdef _CUDA_ENABLED
	CHECK(cudaReconBpSlabMode() == 0);
	CHECK(tomoRefineOptMode() == 0);
	CHECK(firstiterCcOptMode() == 0);
	CHECK(bpCompactMode() == 0);
#endif
	{
		std::size_t reg_count = 0;
		const neon_env::RegistryEntry *reg = neon_env::registryEntries(reg_count);
		bool has_firstiter_cc = false;
		for (std::size_t i = 0; i < reg_count; ++i)
			if (std::strcmp(reg[i].name, "RELION_FIRSTITER_CC_OPT") == 0)
				has_firstiter_cc = true;
		CHECK(has_firstiter_cc);
	}

	// Disable flags must be true under RELION_STOCK_PARITY=1 even if explicitly set to 0/false
	CHECK(neon_env::disableFlag("RELION_NO_POOL_PREFETCH") == true);
	CHECK(neon_env::disableFlag("RELION_NO_GPU_DIRECT_PPREF") == true);

	// RELION_STOCK_PARITY=true / yes / on also work; =0 / false / off disable stock parity
	{
		ScopedEnv sp_true("RELION_STOCK_PARITY", "true");
		CHECK(neon_env::stockParity() == true);
	}
	{
		ScopedEnv sp_false("RELION_STOCK_PARITY", "false");
		CHECK(neon_env::stockParity() == false);
		CHECK(neon_env::disableFlag("RELION_NO_POOL_PREFETCH") == false);
		CHECK(neon_env::disableFlag("RELION_NO_GPU_DIRECT_PPREF") == false);
		CHECK(getVdamPipeOptMode() == 2);
#ifdef _CUDA_ENABLED
		CHECK(firstiterCcOptMode() == 2);
#endif
	}
}
