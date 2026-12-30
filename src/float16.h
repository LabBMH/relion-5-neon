/***************************************************************************
 *
 * Author: "Takanori Nakane"
 * MRC Laboratory of Molecular Biology
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/

#ifndef FLOAT16_H
#define FLOAT16_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include "src/neon_env.h"

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(_MSC_VER) && !defined(__CUDACC__) && !defined(__CUDA_ARCH__) && \
    !defined(__HIP_DEVICE_COMPILE__) && !defined(__SYCL_DEVICE_ONLY__)
#define RELION_FLOAT16_HAS_X86_DISPATCH 1
#include <immintrin.h>
#else
#define RELION_FLOAT16_HAS_X86_DISPATCH 0
#endif

/*
   BIT LAYOUT FOR IEEE 754 FLOATING POINT NUMBERS

   Reference: https://en.wikipedia.org/wiki/Single-precision_floating-point_format
              https://en.wikipedia.org/wiki/Half-precision_floating-point_format

   - float32:
      1 + 8 + 23 bits, exp offset = 127 (0..254 correspond to -126 to 127; 255 is INF/NAN)
      seee eeee | efff ffff | ffff ffff | ffff ffff
      sign mask = 0x80000000, exp mask = 0x7f800000, frac mask = 0x007fffff
   - float16:
      1 + 5 + 10 bits, exp offset = 15 (0..30 correspond to -14 to 15; 31 is INF/NAN)
      seee eeff | ffff ffff
      sign mask = 0x8000, exp mask = 0x7c00, frac mask = 0x03ff

   SPECIAL NUMBERS

   - (Signed) zero: sign = any, exp = 0, frac = 0
   - Subnormal number: sign = any, exp = 0, frac != 0
   - Infinity:  sign = any, exp = 255 (or 31), frac = 0
   - NaN:  sign = any, exp = 255 (or 31), frac != 0
*/

// We cannot simply cast pointers; it will break the strict aliasing rule.
//
// Strictly speaking, type-punning via union is allowed in C11 but
// appears to be an undefined behavior in C++11.
// https://stackoverflow.com/questions/11373203/accessing-inactive-union-member-and-undefined-behavior
// However, at least GCC and ICC support this. (Am I correct??)
// http://gcc.gnu.org/onlinedocs/gcc-4.7.1/gcc/Structures-unions-enumerations-and-bit_002dfields-implementation.html#Structures-unions-enumerations-and-bit_002dfields-implementation
// https://www.intel.com/content/www/us/en/developer/articles/technical/pointer-aliasing-and-vectorization.html
typedef union
{
	float f;
	unsigned int i;
} float32;

typedef unsigned short float16;

/*
  Conversion to and from float32.
 
  I learned the algorithm from NumPy's implementation (BSD license)
  https://github.com/numpy/numpy/blob/master/numpy/core/src/npymath/halffloat.c
  but wrote this myself from scratch.

  My code below is more naive (but less cryptic!) and hopefully compilers can optimize it.
  An important difference is that we don't want to generate INFs. Overflows and underflows
  are truncated to the maximum and minimum normal numbers float16 can represent.

  At the moment subnormal numbers are not implemented; they are truncated to signed zeros.
*/

inline void print_float32bits(float32 f)
{
	for (int i = 0; i < 32; i++)
	{
		printf("%d", (f.i >> (31 - i)) & 1);
		if (i % 8 == 7) printf("|");
		if (i % 8 == 3) printf(" ");
	}
}

inline void print_float16bits(float16 f)
{
	for (int i = 0; i < 16; i++)
	{
		printf("%d", (f >> (15 - i)) & 1);
		if (i % 8 == 7) printf("|");
		if (i % 8 == 3) printf(" ");
	}
}

inline float16 float2half(float f32)
{
	float32 f;
	f.f = f32;

	const unsigned int sign = (f.i & 0x80000000u) >> 31; // 1 bit
	const unsigned int exponent = (f.i & 0x7f800000u) >> 23; // 8 bits
	const unsigned int fractional = (f.i & 0x007fffffu); // 23 bits

	unsigned short ret = static_cast<unsigned short>(sign << 15); // signed zero

	if (exponent == 255u) // Inf, -Inf, NaN
	{
		ret |= static_cast<unsigned short>(31u << 10);
		if (fractional != 0u)
		{
			unsigned int nan_frac = fractional >> 13;
			if (nan_frac == 0u) nan_frac = 1u; // preserve NaN instead of turning into Inf
			ret |= static_cast<unsigned short>(nan_frac);
		}
		return ret;
	}

	// Finite overflow: clamp |x| > 65504.0f to max finite normal (+/-65504.0f) rather than +/-Inf.
	if (exponent > 142u || (exponent == 142u && fractional > 0x007fe000u))
	{
		ret |= static_cast<unsigned short>((30u << 10) | 0x03ffu);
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
				ret |= static_cast<unsigned short>((30u << 10) | 0x03ffu);
				return ret;
			}
			ret |= static_cast<unsigned short>(out_exp << 10);
			return ret;
		}
		ret |= static_cast<unsigned short>((out_exp << 10) | (rounded >> 13));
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
		ret |= static_cast<unsigned short>(sub);
		return ret;
	}

	// Underflow (< 2^-25): signed zero.
	return ret;
}

inline float16 double2half(double d)
{
	// Clamp finite FP64 values outside [-65504.0, +65504.0] in FP64 BEFORE narrowing
	// to float32 so values like +/-1e100 do not overflow float32 to +/-Inf (0x7c00/0xfc00).
	if (std::isfinite(d))
	{
		if (d > 65504.0)
			return static_cast<float16>((30u << 10) | 0x03ffu);
		if (d < -65504.0)
			return static_cast<float16>((1u << 15) | (30u << 10) | 0x03ffu);
	}
	return float2half(static_cast<float>(d));
}

inline float half2float(float16 f16)
{
	const unsigned int sign = (f16 & 0x8000u) >> 15; // 1 bit
	const unsigned int exponent = (f16 & 0x7c00u) >> 10; // 5 bits
	const unsigned int fractional = (f16 & 0x03ffu); // 10 bits

	if (exponent == 0u)
	{
		if (fractional != 0u)
		{
			// Exact IEEE-754 binary16 subnormal -> float32 normal: (-1)^sign * fractional * 2^-24.
			float32 f;
			f.f = static_cast<float>(fractional) * 5.9604644775390625e-8f;
			f.i |= (sign << 31);
			return f.f;
		}
		float32 f;
		f.i = sign << 31;
		return f.f;
	}

	unsigned int ret = sign << 31;
	if (exponent == 31u) // Inf, -Inf, NaN
	{
		ret |= 255u << 23;
		ret |= fractional << 13;
	}
	else // normal numbers
	{
		ret |= (exponent + 127u - 15u) << 23;
		ret |= fractional << 13;
	}

	float32 f;
	f.i = ret;

	return f.f;
}

namespace relion_f16
{

inline bool cpuSupportsAvx2F16c()
{
#if RELION_FLOAT16_HAS_X86_DISPATCH
	static const bool hw_supported = []() -> bool {
		__builtin_cpu_init();
		// GCC < 12 and Clang < 18 reject __builtin_cpu_supports("f16c"), and GCC < 11 <cpuid.h>
		// lacks an include guard; query CPUID leaves 0/1 directly for AVX (bit 28) + F16C (bit 29).
		// The "avx2" test also covers OS XSAVE/XGETBV support for the YMM state that F16C needs.
		if (__builtin_cpu_supports("avx2") == 0)
			return false;
		unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
		__asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "0"(0u));
		if (eax < 1u)
			return false;
		__asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "0"(1u));
		constexpr unsigned int kAvxAndF16cMask = (1u << 28) | (1u << 29);
		return (ecx & kAvxAndF16cMask) == kAvxAndF16cMask;
	}();
	if (!hw_supported)
		return false;
	static std::atomic<uint32_t> cached_epoch{0u};
	static std::atomic<int> cached_allowed{1};
	const uint32_t cur = ::neon_env::cacheEpoch().load(std::memory_order_acquire);
	if (cached_epoch.load(std::memory_order_acquire) != cur)
	{
		bool allowed = !::neon_env::stockParity();
		if (allowed)
		{
			const char *env = std::getenv("RELION_CPU_SIMD");
			if (env != NULL && env[0] != '\0')
			{
				if (std::strcmp(env, "0") == 0 || std::strcmp(env, "scalar") == 0 || std::strcmp(env, "SCALAR") == 0)
					allowed = false;
			}
		}
		cached_allowed.store(allowed ? 1 : 0, std::memory_order_relaxed);
		cached_epoch.store(cur, std::memory_order_release);
		return allowed;
	}
	return cached_allowed.load(std::memory_order_relaxed) != 0;
#else
	return false;
#endif
}

#if RELION_FLOAT16_HAS_X86_DISPATCH
__attribute__((noinline, target("avx2,f16c")))
inline void convertHalfToFloatAvx2F16c(const float16 *src, float *dst, size_t n)
{
	size_t i = 0;
	for (; i + 16 <= n; i += 16)
	{
		const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
		const __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i + 8));
		_mm256_storeu_ps(dst + i,     _mm256_cvtph_ps(h0));
		_mm256_storeu_ps(dst + i + 8, _mm256_cvtph_ps(h1));
	}
	for (; i + 8 <= n; i += 8)
	{
		const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
		_mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h0));
	}
	for (; i < n; i++)
		dst[i] = half2float(src[i]);
}

__attribute__((noinline, target("avx2,f16c")))
inline void convertHalfToDoubleAvx2F16c(const float16 *src, double *dst, size_t n)
{
	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		const __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src + i));
		const __m256 f0 = _mm256_cvtph_ps(h0);
		const __m128 f_lo = _mm256_castps256_ps128(f0);
		const __m128 f_hi = _mm256_extractf128_ps(f0, 1);
		_mm256_storeu_pd(dst + i,     _mm256_cvtps_pd(f_lo));
		_mm256_storeu_pd(dst + i + 4, _mm256_cvtps_pd(f_hi));
	}
	for (; i < n; i++)
		dst[i] = static_cast<double>(half2float(src[i]));
}

__attribute__((noinline, target("avx2,f16c")))
inline void convertFloatToHalfAvx2F16c(const float *src, float16 *dst, size_t n)
{
	const __m256 vmax = _mm256_set1_ps(65504.0f);
	const __m256 vmin = _mm256_set1_ps(-65504.0f);
	const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
	const __m256 inf_vec = _mm256_castsi256_ps(_mm256_set1_epi32(0x7f800000));

	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		const __m256 v = _mm256_loadu_ps(src + i);
		const __m256 av = _mm256_and_ps(v, abs_mask);
		const __m256 clamped = _mm256_min_ps(_mm256_max_ps(v, vmin), vmax);
		const __m256 is_fin = _mm256_cmp_ps(av, inf_vec, _CMP_LT_OQ);
		const __m256 v_safe = _mm256_blendv_ps(v, clamped, is_fin);
		const __m128i h = _mm256_cvtps_ph(v_safe, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), h);
	}
	for (; i < n; i++)
		dst[i] = float2half(src[i]);
}

__attribute__((noinline, target("avx2,f16c")))
inline void convertDoubleToHalfAvx2F16c(const double *src, float16 *dst, size_t n)
{
	const __m256d dmax = _mm256_set1_pd(65504.0);
	const __m256d sign_bit = _mm256_set1_pd(-0.0);
	const __m256d inf_pd = _mm256_set1_pd(std::numeric_limits<double>::infinity());

	size_t i = 0;
	for (; i + 8 <= n; i += 8)
	{
		// Clamp only finite FP64 lanes with |d| > 65504.0 BEFORE narrowing to float32,
		// preserving -0.0, +/-Inf, NaN, and every value in [-65504.0, +65504.0] bit-for-bit.
		const __m256d d0 = _mm256_loadu_pd(src + i);
		const __m256d ad0 = _mm256_andnot_pd(sign_bit, d0);
		const __m256d m0 = _mm256_and_pd(
			_mm256_cmp_pd(ad0, inf_pd, _CMP_LT_OQ),
			_mm256_cmp_pd(ad0, dmax, _CMP_GT_OQ));
		const __m256d s0 = _mm256_or_pd(_mm256_and_pd(d0, sign_bit), dmax);
		const __m256d d0_safe = _mm256_blendv_pd(d0, s0, m0);

		const __m256d d1 = _mm256_loadu_pd(src + i + 4);
		const __m256d ad1 = _mm256_andnot_pd(sign_bit, d1);
		const __m256d m1 = _mm256_and_pd(
			_mm256_cmp_pd(ad1, inf_pd, _CMP_LT_OQ),
			_mm256_cmp_pd(ad1, dmax, _CMP_GT_OQ));
		const __m256d s1 = _mm256_or_pd(_mm256_and_pd(d1, sign_bit), dmax);
		const __m256d d1_safe = _mm256_blendv_pd(d1, s1, m1);

		const __m128 f_lo = _mm256_cvtpd_ps(d0_safe);
		const __m128 f_hi = _mm256_cvtpd_ps(d1_safe);
		const __m256 v = _mm256_insertf128_ps(_mm256_castps128_ps256(f_lo), f_hi, 1);
		const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
		_mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i), h);
	}
	for (; i < n; i++)
		dst[i] = double2half(src[i]);
}
#endif

} // namespace relion_f16

inline void convertHalfToFloat(const float16 *src, float *dst, size_t n)
{
#if RELION_FLOAT16_HAS_X86_DISPATCH
	if (n >= 8 && relion_f16::cpuSupportsAvx2F16c())
	{
		relion_f16::convertHalfToFloatAvx2F16c(src, dst, n);
		return;
	}
#endif
	for (size_t i = 0; i < n; i++)
		dst[i] = half2float(src[i]);
}

inline void convertHalfToDouble(const float16 *src, double *dst, size_t n)
{
#if RELION_FLOAT16_HAS_X86_DISPATCH
	if (n >= 8 && relion_f16::cpuSupportsAvx2F16c())
	{
		relion_f16::convertHalfToDoubleAvx2F16c(src, dst, n);
		return;
	}
#endif
	for (size_t i = 0; i < n; i++)
		dst[i] = static_cast<double>(half2float(src[i]));
}

inline void convertFloatToHalf(const float *src, float16 *dst, size_t n)
{
#if RELION_FLOAT16_HAS_X86_DISPATCH
	if (n >= 8 && relion_f16::cpuSupportsAvx2F16c())
	{
		relion_f16::convertFloatToHalfAvx2F16c(src, dst, n);
		return;
	}
#endif
	for (size_t i = 0; i < n; i++)
		dst[i] = float2half(src[i]);
}

inline void convertDoubleToHalf(const double *src, float16 *dst, size_t n)
{
#if RELION_FLOAT16_HAS_X86_DISPATCH
	if (n >= 8 && relion_f16::cpuSupportsAvx2F16c())
	{
		relion_f16::convertDoubleToHalfAvx2F16c(src, dst, n);
		return;
	}
#endif
	for (size_t i = 0; i < n; i++)
		dst[i] = double2half(src[i]);
}

inline void convertHalfToT(const float16 *src, float *dst, size_t n)
{
	convertHalfToFloat(src, dst, n);
}

inline void convertHalfToT(const float16 *src, double *dst, size_t n)
{
	convertHalfToDouble(src, dst, n);
}

template <typename T>
inline void convertHalfToT(const float16 *src, T *dst, size_t n)
{
	for (size_t i = 0; i < n; i++)
		dst[i] = static_cast<T>(half2float(src[i]));
}

inline void convertTToHalf(const float *src, float16 *dst, size_t n)
{
	convertFloatToHalf(src, dst, n);
}

inline void convertTToHalf(const double *src, float16 *dst, size_t n)
{
	convertDoubleToHalf(src, dst, n);
}

template <typename T>
inline void convertTToHalf(const T *src, float16 *dst, size_t n)
{
	for (size_t i = 0; i < n; i++)
		dst[i] = double2half(static_cast<double>(src[i]));
}

#endif
