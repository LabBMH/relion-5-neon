// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef M11_FIT_TIMERS_H
#define M11_FIT_TIMERS_H

// POL-M11: cumulative per-phase wall timers for the motion-fitting loop.
// Each phase is summed over micrographs (and over concurrent micrograph
// workers), so with K workers the sum can exceed the loop wall.

#include <atomic>
#include <chrono>
#include <cstdio>
#include <mutex>
#include <string>

namespace m11
{
	enum Phase
	{
		LOAD = 0, SETUP, SRC, TIFFOPEN, DMASK, DECODE, DEFECT, EXTRACT, NORM, TRACKS, PRED, WHITEN, CC, OPT, FCC, WRITE, NPHASE
	};

	inline const char* phaseName(int i)
	{
		static const char* n[NPHASE] = {
			"load", "setup", "src", "tiffopen", "dmask", "decode", "defect", "extract", "norm", "tracks", "predict",
			"whiten", "cc", "optimize", "fcc", "write"};
		return n[i];
	}

	struct FitStats
	{
		std::atomic<long long> ns[NPHASE];
		std::atomic<long long> evals, movies, particles, retries;

		FitStats() { reset(); }

		void reset()
		{
			for (int i = 0; i < NPHASE; i++) ns[i] = 0;
			evals = 0; movies = 0; particles = 0; retries = 0;
		}

		void add(int phase, double seconds)
		{
			ns[phase].fetch_add((long long)(seconds * 1e9), std::memory_order_relaxed);
		}

		double sec(int phase) const { return ns[phase].load() * 1e-9; }
	};

	inline FitStats& fitStats()
	{
		static FitStats s;
		return s;
	}

	// one worker per process at a time may hold full-size CC maps (retry after
	// a cropped-window boundary hit): bounds the transient retry memory
	inline std::mutex& fullRetryMutex()
	{
		static std::mutex m;
		return m;
	}

	class Scope
	{
		public:
			explicit Scope(int phase) : phase(phase), t0(std::chrono::steady_clock::now()) {}
			~Scope()
			{
				fitStats().add(phase, std::chrono::duration<double>(
					std::chrono::steady_clock::now() - t0).count());
			}
		private:
			int phase;
			std::chrono::steady_clock::time_point t0;
	};
}

#endif
