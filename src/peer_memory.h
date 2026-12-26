// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from ideas in moritztng/tt-cryo (Moritz Thüning & contributors, GPL-2.0/MIT)
// Implemented and modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef PEER_MEMORY_H_
#define PEER_MEMORY_H_

/*
 * Wave 14B (D2): Same-host zero-pack peer memory transfer & reduction via Linux process_vm_readv.
 * Adapted from moritztng/tt-cryo (integrations/relion/relion5-peer-memory.patch, GPL-2.0)
 * and hardened for RELION-5 Neon (MPI_COMM_TYPE_SHARED validation, EINTR/short-read loops,
 * pre/post barriers, multi-node/Yama fallback, and self-check mode RELION_PEER_MEMORY=2).
 *
 * Runtime controls:
 *   RELION_PEER_MEMORY = 1 (default): enable same-host process_vm_readv reduction/broadcast
 *                      = 0          : disable (use stock MPI_Allreduce / MPI_Bcast)
 *                      = 2          : enable + verify against MPI_Allreduce
 */

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <type_traits>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "src/error.h"
#include "src/neon_env.h"

#ifdef __linux__
#include <unistd.h>
#include <sys/uio.h>
#include <sys/prctl.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace neon_peer {

inline int peerMemoryMode()
{
	return neon_env::mode("RELION_PEER_MEMORY", 1, 2);
}

inline int peerThreads(int cap = 16)
{
#ifdef _OPENMP
	if (omp_in_parallel())
		return 1;
	int n = omp_get_max_threads();
	if (n < 1) n = 1;
	if (n > cap) n = cap;
	return n;
#else
	(void)cap;
	return 1;
#endif
}

// NOTE: Under Linux Yama (ptrace_scope=1), OpenMPI's shared-memory transport (btl/vader CMA)
// sets PR_SET_PTRACER_ANY during MPI_Init(). Narrowing PR_SET_PTRACER to a single PID or
// clearing it to 0 breaks subsequent OpenMPI CMA transfers with EPERM ("Read -1 ... errno = 1").
// Therefore, we only ever ensure PR_SET_PTRACER_ANY is enabled and never clear/narrow it.
inline void peerEnsureAllowed()
{
#ifdef PR_SET_PTRACER
	static bool done = false;
	if (!done)
	{
		(void)prctl(PR_SET_PTRACER, (unsigned long)PR_SET_PTRACER_ANY, 0, 0, 0);
		done = true;
	}
#endif
}

inline void peerAllow(long /*pid*/)
{
	peerEnsureAllowed();
}

inline void peerAllowAll(bool on)
{
	if (on)
		peerEnsureAllowed();
}

inline bool peerMove(long pid, void *local, const void *remote, size_t bytes)
{
	const size_t max_step = (size_t)512ULL * 1024ULL * 1024ULL; // stay well below SSIZE_MAX / 2 GiB
	size_t done = 0;
	while (done < bytes)
	{
		const size_t step = std::min(bytes - done, max_step);
		struct iovec l = { static_cast<char *>(local) + done, step };
		struct iovec r = { const_cast<char *>(static_cast<const char *>(remote) + done), step };
		const ssize_t k = process_vm_readv((pid_t)pid, &l, 1, &r, 1, 0);
		if (k < 0)
		{
			if (errno == EINTR)
				continue;
			return false;
		}
		if (k == 0)
			return false;
		done += (size_t)k;
	}
	return true;
}

inline bool peerReadable(long pid, const void *remote)
{
	char byte = 0;
	return peerMove(pid, &byte, remote, 1);
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__)
static __attribute__((noinline, unused, target("avx512f")))
void peerAddF64Avx512(double *__restrict__ dst, const double *__restrict__ src, size_t m)
{
	size_t i = 0;
	for (; i + 32 <= m; i += 32)
	{
		__m512d d0 = _mm512_loadu_pd(dst + i);
		__m512d d1 = _mm512_loadu_pd(dst + i + 8);
		__m512d d2 = _mm512_loadu_pd(dst + i + 16);
		__m512d d3 = _mm512_loadu_pd(dst + i + 24);
		d0 = _mm512_add_pd(d0, _mm512_loadu_pd(src + i));
		d1 = _mm512_add_pd(d1, _mm512_loadu_pd(src + i + 8));
		d2 = _mm512_add_pd(d2, _mm512_loadu_pd(src + i + 16));
		d3 = _mm512_add_pd(d3, _mm512_loadu_pd(src + i + 24));
		_mm512_storeu_pd(dst + i, d0);
		_mm512_storeu_pd(dst + i + 8, d1);
		_mm512_storeu_pd(dst + i + 16, d2);
		_mm512_storeu_pd(dst + i + 24, d3);
	}
	for (; i + 8 <= m; i += 8)
	{
		__m512d d0 = _mm512_loadu_pd(dst + i);
		d0 = _mm512_add_pd(d0, _mm512_loadu_pd(src + i));
		_mm512_storeu_pd(dst + i, d0);
	}
	for (; i < m; i++)
		dst[i] += src[i];
}

static __attribute__((noinline, unused, target("avx2")))
void peerAddF64Avx2(double *__restrict__ dst, const double *__restrict__ src, size_t m)
{
	size_t i = 0;
	for (; i + 16 <= m; i += 16)
	{
		__m256d d0 = _mm256_loadu_pd(dst + i);
		__m256d d1 = _mm256_loadu_pd(dst + i + 4);
		__m256d d2 = _mm256_loadu_pd(dst + i + 8);
		__m256d d3 = _mm256_loadu_pd(dst + i + 12);
		d0 = _mm256_add_pd(d0, _mm256_loadu_pd(src + i));
		d1 = _mm256_add_pd(d1, _mm256_loadu_pd(src + i + 4));
		d2 = _mm256_add_pd(d2, _mm256_loadu_pd(src + i + 8));
		d3 = _mm256_add_pd(d3, _mm256_loadu_pd(src + i + 12));
		_mm256_storeu_pd(dst + i, d0);
		_mm256_storeu_pd(dst + i + 4, d1);
		_mm256_storeu_pd(dst + i + 8, d2);
		_mm256_storeu_pd(dst + i + 12, d3);
	}
	for (; i + 4 <= m; i += 4)
	{
		__m256d d0 = _mm256_loadu_pd(dst + i);
		d0 = _mm256_add_pd(d0, _mm256_loadu_pd(src + i));
		_mm256_storeu_pd(dst + i, d0);
	}
	for (; i < m; i++)
		dst[i] += src[i];
}

inline int peerSimdTier()
{
	if (neon_env::stockParity())
		return 0;
	static const bool has512 = []() -> bool {
		__builtin_cpu_init();
		return __builtin_cpu_supports("avx512f") != 0;
	}();
	static const bool has2 = []() -> bool {
		__builtin_cpu_init();
		return __builtin_cpu_supports("avx2") != 0;
	}();
	const char *env = std::getenv("RELION_CPU_SIMD");
	if (env != nullptr && env[0] != '\0')
	{
		if (std::strcmp(env, "scalar") == 0)
			return 0;
		if (std::strcmp(env, "avx2") == 0)
			return has2 ? 1 : 0;
		if (std::strcmp(env, "avx512") == 0)
			return has512 ? 2 : (has2 ? 1 : 0);
	}
	if (has512) return 2;
	if (has2)   return 1;
	return 0;
}
#endif

// local[i] += sum_p remote[p][i] in L2-resident chunks (one pass over local per thread)
template <typename T>
inline bool peerAddMulti(const std::vector<long> &pids, T *local, const std::vector<const T *> &remotes, size_t n, int max_thr = 16)
{
	const size_t npeers = pids.size();
	if (npeers == 0 || n == 0)
		return true;
	const size_t chunk = (size_t)1 << 15; // 32768 elements (~256 KiB for double): fits L2
	const long nr_chunks = (long)((n + chunk - 1) / chunk);
	const int nthr = (n >= ((size_t)1 << 17)) ? peerThreads(max_thr) : 1;
	long failed = 0;
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__)
	const int simd_tier = std::is_same<T, double>::value ? peerSimdTier() : 0;
#endif
	#pragma omp parallel num_threads(nthr) reduction(+:failed) if(nthr > 1)
	{
		std::vector<T> buf(chunk);
		#pragma omp for schedule(static)
		for (long c = 0; c < nr_chunks; c++)
		{
			const size_t first = (size_t)c * chunk;
			const size_t m = std::min(chunk, n - first);
			T *dst = local + first;
			for (size_t p = 0; p < npeers; p++)
			{
				if (!peerMove(pids[p], buf.data(), remotes[p] + first, m * sizeof(T)))
				{
					failed++;
					continue;
				}
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__CUDACC__)
				if (simd_tier == 2 && std::is_same<T, double>::value)
					peerAddF64Avx512(reinterpret_cast<double *>(dst), reinterpret_cast<const double *>(buf.data()), m);
				else if (simd_tier == 1 && std::is_same<T, double>::value)
					peerAddF64Avx2(reinterpret_cast<double *>(dst), reinterpret_cast<const double *>(buf.data()), m);
				else
#endif
				for (size_t i = 0; i < m; i++)
					dst[i] += buf[i];
			}
		}
	}
	return (failed == 0);
}

inline bool peerGet(long pid, void *local, const void *remote, size_t bytes, int max_thr = 16)
{
	if (bytes == 0)
		return true;
	const size_t chunk = (size_t)2 << 20; // 2 MiB chunks
	const long nr_chunks = (long)((bytes + chunk - 1) / chunk);
	const int nthr = (bytes >= ((size_t)4 << 20)) ? peerThreads(max_thr) : 1;
	long failed = 0;
	#pragma omp parallel for num_threads(nthr) schedule(static) reduction(+:failed) if(nthr > 1)
	for (long c = 0; c < nr_chunks; c++)
	{
		const size_t first = (size_t)c * chunk;
		const size_t m = std::min(chunk, bytes - first);
		if (!peerMove(pid, static_cast<char *>(local) + first, static_cast<const char *>(remote) + first, m))
			failed++;
	}
	return (failed == 0);
}

} // namespace neon_peer

#else

namespace neon_peer {
inline int peerMemoryMode() { return 0; }
inline void peerAllow(long) {}
inline void peerAllowAll(bool) {}
inline bool peerReadable(long, const void *) { return false; }
template <typename T>
inline bool peerAddMulti(const std::vector<long> &, T *, const std::vector<const T *> &, size_t, int = 16) { return false; }
inline bool peerGet(long, void *, const void *, size_t, int = 16) { return false; }
} // namespace neon_peer

#endif
#endif // PEER_MEMORY_H_
