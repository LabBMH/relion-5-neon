// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Regression tests for v5.0.13 Wave 1 & Wave 2 GPU fallback hygiene.

#include "catch2/catch.hpp"

#include "src/ml_optimiser.h"

TEST_CASE("v5013 formatExternalGpuSpec preserves CUDA devices on CPU fallback without SYCL leak", "[v5013][gpu_fallback]")
{
	MlOptimiser opt;
	opt.do_gpu = false;
	opt.has_cuda_gpu_devices = false;
	opt.gpuDevices.clear();
	CHECK(opt.formatExternalGpuSpec().empty());

	// Simulated SYCL-only or non-CUDA device list: has_cuda_gpu_devices stays false
	opt.gpuDevices = {0, 1};
	CHECK(opt.formatExternalGpuSpec().empty());

	// CUDA devices were parsed (--gpu 0:1), then do_gpu fell back to false (e.g. --skip_align fallback):
	// external tasks (Blush / external_reconstruct) must still receive colon-separated CUDA device IDs.
	opt.has_cuda_gpu_devices = true;
	CHECK(opt.formatExternalGpuSpec() == "0:1");

	// Negative sentinel IDs are skipped
	opt.gpuDevices = {-1, 1, 0};
	CHECK(opt.formatExternalGpuSpec() == "1:0");
}
