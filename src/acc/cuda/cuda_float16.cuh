// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef RELION_CUDA_FLOAT16_CUH_
#define RELION_CUDA_FLOAT16_CUH_

// Shared CUDA device utilities for Wave 8 opt-in exact-FP64 GPU tools:
//  1. relion_float2half_dev: bit-for-bit identical to src/float16.h:97-143
//     (round half-away-from-zero BEFORE overflow/underflow checks, overflow
//     clamped to 0x7bff [never Inf], subnormals flushed to signed zero,
//     -0.0f -> 0x8000, exact NaN bit truncation).
//  2. relion_half2float_dev: bit-for-bit identical to src/float16.h:145-175
//     (flushes float16 subnormals to signed zero).
//  3. relion_atomicAdd_double: sm_60+ native, CAS fallback for < sm_60.

__device__ __forceinline__ unsigned short relion_float2half_dev(float f32)
{
	const unsigned int fi = __float_as_uint(f32);
	const unsigned int sign = (fi & 0x80000000u) >> 31;
	unsigned int exponent = (fi & 0x7f800000u) >> 23;
	unsigned int fractional = (fi & 0x007fffffu);

	unsigned short ret = (unsigned short)(sign << 15);

	if (exponent == 0u)
	{
		return ret;
	}
	else if (exponent == 255u)
	{
		ret |= (unsigned short)(31u << 10);
		ret |= (unsigned short)(fractional >> 13);
		return ret;
	}

	fractional += (1u << 12);
	if (fractional & (1u << 23))
	{
		fractional &= 0x007fffffu;
		exponent++;
	}

	if (exponent > 127u + 15u)
	{
		ret |= (unsigned short)((30u << 10) | 0x03ffu);
		return ret;
	}
	else if (exponent < 127u - 14u)
	{
		return ret;
	}
	else
	{
		ret |= (unsigned short)(((exponent + 15u - 127u) & 0x1fu) << 10);
		ret |= (unsigned short)(fractional >> 13);
		return ret;
	}
}

__device__ __forceinline__ float relion_half2float_dev(unsigned short f16)
{
	const unsigned int sign = ((unsigned int)f16 & 0x8000u) >> 15;
	const unsigned int exponent = ((unsigned int)f16 & 0x7c00u) >> 10;
	const unsigned int fractional = ((unsigned int)f16 & 0x03ffu);

	unsigned int ret = sign << 31;
	if (exponent == 0u)
	{
		// Subnormals flushed to signed zero, matching src/float16.h:153-159
	}
	else if (exponent == 31u)
	{
		ret |= (255u << 23) | (fractional << 13);
	}
	else
	{
		ret |= ((exponent + 127u - 15u) << 23) | (fractional << 13);
	}
	return __uint_as_float(ret);
}

__device__ __forceinline__ double relion_atomicAdd_double(double *address, double val)
{
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
	return atomicAdd(address, val);
#else
	unsigned long long int *address_as_ull = (unsigned long long int*)address;
	unsigned long long int old = *address_as_ull, assumed;
	do
	{
		assumed = old;
		old = atomicCAS(
			address_as_ull, assumed,
			__double_as_longlong(val + __longlong_as_double(assumed)));
	} while (assumed != old);
	return __longlong_as_double(old);
#endif
}

#endif // RELION_CUDA_FLOAT16_CUH_
