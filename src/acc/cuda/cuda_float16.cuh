// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef RELION_CUDA_FLOAT16_CUH_
#define RELION_CUDA_FLOAT16_CUH_

// Shared CUDA device utilities for Wave 8 opt-in exact-FP64 GPU tools:
//  1. relion_float2half_dev: bit-for-bit identical to src/float16.h float2half()
//     (exact IEEE-754 round-to-nearest-even, subnormal-preserving down to 2^-24,
//     finite overflow clamped to +/-65504.0f [0x7bff/0xfbff, never +/-Inf],
//     -0.0f -> 0x8000, NaN payload preserved without collapsing to Inf).
//  2. relion_half2float_dev: bit-for-bit identical to src/float16.h half2float()
//     (preserves exact IEEE-754 binary16 subnormals (-1)^sign * frac * 2^-24).
//  3. relion_atomicAdd_double: sm_60+ native, CAS fallback for < sm_60.

__device__ __forceinline__ unsigned short relion_float2half_dev(float f32)
{
	const unsigned int fi = __float_as_uint(f32);
	const unsigned int sign = (fi & 0x80000000u) >> 31;
	const unsigned int exponent = (fi & 0x7f800000u) >> 23;
	const unsigned int fractional = (fi & 0x007fffffu);

	unsigned short ret = (unsigned short)(sign << 15); // signed zero

	if (exponent == 255u) // Inf, -Inf, NaN
	{
		ret |= (unsigned short)(31u << 10);
		if (fractional != 0u)
		{
			unsigned int nan_frac = fractional >> 13;
			if (nan_frac == 0u) nan_frac = 1u; // preserve NaN instead of turning into Inf
			ret |= (unsigned short)nan_frac;
		}
		return ret;
	}

	// Finite overflow: clamp |x| > 65504.0f to max finite normal (+/-65504.0f) rather than +/-Inf.
	if (exponent > 142u || (exponent == 142u && fractional > 0x007fe000u))
	{
		ret |= (unsigned short)((30u << 10) | 0x03ffu);
		return ret;
	}

	// Normal float16 range: unbiased exp in [-14, +15] => float32 biased exp in [113, 142].
	if (exponent >= 113u)
	{
		// Exact IEEE-754 round-to-nearest-even at bit 12.
		const unsigned int lsb = (fractional >> 13) & 1u;
		const unsigned int rounded = fractional + (0x0fffu + lsb);
		unsigned int out_exp = exponent - 112u; // exponent - 127 + 15
		if (rounded & 0x00800000u)
		{
			out_exp++;
			if (out_exp > 30u)
			{
				ret |= (unsigned short)((30u << 10) | 0x03ffu);
				return ret;
			}
			ret |= (unsigned short)(out_exp << 10);
			return ret;
		}
		ret |= (unsigned short)((out_exp << 10) | (rounded >> 13));
		return ret;
	}

	// Subnormal float16 range: unbiased exp in [-25, -15] => float32 biased exp in [102, 112].
	// (2^-25 is half of the smallest subnormal 2^-24; values strictly > 2^-25 round up to 0x0001.)
	if (exponent >= 102u)
	{
		const unsigned int shift = 126u - exponent; // in [14, 24]
		const unsigned int mant = fractional | 0x00800000u;
		const unsigned int half = 1u << (shift - 1u);
		const unsigned int mask = (1u << shift) - 1u;
		const unsigned int rem = mant & mask;
		unsigned int sub = mant >> shift;
		// Exact IEEE-754 round-to-nearest-even; sub == 0x0400 naturally carries into exp=1, frac=0.
		if (rem > half || (rem == half && (sub & 1u)))
			sub++;
		ret |= (unsigned short)sub;
		return ret;
	}

	// Underflow (< 2^-25): signed zero.
	return ret;
}

__device__ __forceinline__ float relion_half2float_dev(unsigned short f16)
{
	const unsigned int sign = ((unsigned int)f16 & 0x8000u) >> 15;
	const unsigned int exponent = ((unsigned int)f16 & 0x7c00u) >> 10;
	const unsigned int fractional = ((unsigned int)f16 & 0x03ffu);

	if (exponent == 0u)
	{
		if (fractional != 0u)
		{
			// Exact IEEE-754 binary16 subnormal -> float32 normal: (-1)^sign * fractional * 2^-24.
			const float mag = __fmul_rn((float)fractional, 5.9604644775390625e-8f);
			return __uint_as_float(__float_as_uint(mag) | (sign << 31));
		}
		return __uint_as_float(sign << 31);
	}

	unsigned int ret = sign << 31;
	if (exponent == 31u) // Inf, -Inf, NaN
	{
		ret |= (255u << 23) | (fractional << 13);
	}
	else // normal numbers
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
