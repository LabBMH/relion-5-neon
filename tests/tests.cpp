#define CATCH_CONFIG_RUNNER

#include <catch2/catch.hpp>
#include "ctf.cpp"
#include "cpu_polish_engine.cpp"

#ifdef _CUDA_ENABLED
#include <cuda_runtime.h>
#endif
#include <cstdlib>
#include <cstring>
#include <iostream>

static bool neonTestEnvTruthy(const char *name)
{
	const char *v = std::getenv(name);
	if (v == nullptr || v[0] == '\0')
		return false;
	return (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
	        std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "yes") == 0 ||
	        std::strcmp(v, "on") == 0);
}

static bool neonTestHasUsableGpu()
{
#ifdef _CUDA_ENABLED
	int count = 0;
	cudaError_t err = cudaGetDeviceCount(&count);
	if (err != cudaSuccess || count <= 0)
	{
		cudaGetLastError();
		return false;
	}
	return true;
#else
	return false;
#endif
}

int main(int argc, char *argv[])
{
	if (neonTestEnvTruthy("RELION_TEST_GPU_SKIP_RC77") && !neonTestHasUsableGpu())
	{
		if (neonTestEnvTruthy("RELION_TEST_REQUIRE_GPU"))
		{
			std::cerr << "FAIL (RELION_TEST_REQUIRE_GPU=1): no usable CUDA GPU detected.\n";
			return 1;
		}
		std::cerr << "SKIPPED: no usable CUDA GPU detected (returning CTest skip code 77).\n";
		return 77;
	}
	return Catch::Session().run(argc, argv);
}
