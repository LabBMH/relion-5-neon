// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
//
// Unified environment-variable parsing for all RELION-5 Neon switches (P7-06)
// and complete RELION_STOCK_PARITY=1 enforcement across CPU, GPU, I/O, and daemons.
// Header-only, C++11+, GCC/Clang/nvcc-safe, zero hot-path overhead via epoch caching.
#ifndef RELION_NEON_ENV_H_
#define RELION_NEON_ENV_H_

#include <atomic>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <locale>
#include <sstream>
#include <string>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace neon_env
{

namespace detail
{

inline bool iequals(const char *a, std::size_t len, const char *b) noexcept
{
	std::size_t i = 0;
	for (; i < len && b[i] != '\0'; i++)
	{
		if (std::tolower(static_cast<unsigned char>(a[i])) != static_cast<unsigned char>(b[i]))
			return false;
	}
	return (i == len && b[i] == '\0');
}

// Parse trimmed ASCII token into an optional integer:
// - falsy keywords ("0", "false", "no", "off", "n", "f") -> 0
// - truthy keywords ("1", "true", "yes", "on", "y", "t") -> 1
// - full signed decimal integer within [INT_MIN, INT_MAX] -> parsed int
// Returns false if null, empty, whitespace-only, out of int range, or unrecognized.
// Preserves caller errno across strtol.
inline bool parseTokenInt(const char *raw, int &out) noexcept
{
	if (raw == nullptr)
		return false;
	while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw)))
		raw++;
	const char *end = raw + std::strlen(raw);
	while (end > raw && std::isspace(static_cast<unsigned char>(*(end - 1))))
		end--;
	const std::size_t len = static_cast<std::size_t>(end - raw);
	if (len == 0)
		return false;

	if (iequals(raw, len, "0") || iequals(raw, len, "false") ||
	    iequals(raw, len, "no") || iequals(raw, len, "off") ||
	    iequals(raw, len, "n") || iequals(raw, len, "f"))
	{
		out = 0;
		return true;
	}
	if (iequals(raw, len, "1") || iequals(raw, len, "true") ||
	    iequals(raw, len, "yes") || iequals(raw, len, "on") ||
	    iequals(raw, len, "y") || iequals(raw, len, "t"))
	{
		out = 1;
		return true;
	}

	char buf[32];
	if (len >= sizeof(buf))
		return false;
	std::memcpy(buf, raw, len);
	buf[len] = '\0';
	const int saved_errno = errno;
	errno = 0;
	char *ep = nullptr;
	const long v = std::strtol(buf, &ep, 10);
	const int parse_errno = errno;
	errno = saved_errno;
	if (ep == buf || *ep != '\0' || parse_errno == ERANGE || v < INT_MIN || v > INT_MAX)
		return false;
	out = static_cast<int>(v);
	return true;
}

inline uint64_t processNonce() noexcept
{
	static const uint64_t nonce = []() -> uint64_t {
		uint64_t h = 14695981039346656037ULL;
		auto mix = [&](uint64_t x) {
			h ^= x;
			h *= 1099511628211ULL;
		};
#ifndef _WIN32
		mix(static_cast<uint64_t>(::getpid()));
		char host[256];
		if (::gethostname(host, sizeof(host) - 1) == 0)
		{
			host[sizeof(host) - 1] = '\0';
			for (const char *p = host; *p != '\0'; ++p)
				mix(static_cast<unsigned char>(*p));
		}
		struct timespec ts{};
		if (::clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
		{
			mix(static_cast<uint64_t>(ts.tv_sec));
			mix(static_cast<uint64_t>(ts.tv_nsec));
		}
#else
		mix(static_cast<uint64_t>(std::time(nullptr)));
#endif
		mix(reinterpret_cast<uintptr_t>(&nonce));
		return h;
	}();
	return nonce;
}

} // namespace detail

// Monotonic epoch allowing unit tests to invalidate cached env lookups cleanly without
// leaking stale static values across ScopedEnv scopes.
inline std::atomic<uint32_t> &cacheEpoch() noexcept
{
	static std::atomic<uint32_t> epoch{1u};
	return epoch;
}

inline void invalidateCache() noexcept
{
	cacheEpoch().fetch_add(1u, std::memory_order_release);
}

// Generate a collision-free temporary sibling path safe across multi-rank and
// multi-node containerized MPI runs sharing NFS (includes PID, per-process host/time nonce, and seq).
inline std::string uniqueTmpPath(const std::string &target)
{
	static std::atomic<uint64_t> seq{0u};
	const uint64_t id = seq.fetch_add(1u, std::memory_order_relaxed);
#ifndef _WIN32
	const long pid = static_cast<long>(::getpid());
#else
	const long pid = 0L;
#endif
	char suffix[64];
	std::snprintf(suffix, sizeof(suffix), ".tmp.%ld.%08llx.%llu",
	              pid,
	              static_cast<unsigned long long>(detail::processNonce() & 0xffffffffULL),
	              static_cast<unsigned long long>(id));
	return target + suffix;
}

// Parse RELION_STOCK_PARITY consistently everywhere: 1/true/yes/on -> true; 0/false/no/off/unset -> false.
inline bool stockParity() noexcept
{
	const char *e = std::getenv("RELION_STOCK_PARITY");
	int v = 0;
	if (!detail::parseTokenInt(e, v))
		return false;
	return v != 0;
}

// Parse a positive/enable boolean feature switch (e.g. RELION_LOCAL_CACHE, RELION_VDAM_GPU_MSTEP).
// When honor_parity is true and RELION_STOCK_PARITY=1, always returns false (Stock behavior).
inline bool flag(const char *name, bool default_on, bool honor_parity = true) noexcept
{
	if (honor_parity && stockParity())
		return false;
	if (name == nullptr)
		return default_on;
	const char *e = std::getenv(name);
	int v = 0;
	if (!detail::parseTokenInt(e, v))
		return default_on;
	return v != 0;
}

// Parse a negative/disable switch (e.g. RELION_NO_POOL_PREFETCH, RELION_NO_GPU_MOTIONCORR).
// Returns true when disabled: either RELION_STOCK_PARITY=1 (if honor_parity) OR name is truthy.
// Critically, NAME=0 / NAME=false / NAME=no / NAME=off returns false (NOT disabled!).
inline bool disableFlag(const char *name, bool honor_parity = true) noexcept
{
	if (honor_parity && stockParity())
		return true;
	if (name == nullptr)
		return false;
	const char *e = std::getenv(name);
	int v = 0;
	if (!detail::parseTokenInt(e, v))
		return false;
	return v != 0;
}

// Two-name overload for canonical + legacy alias (e.g. RELION_NO_GPU_RECONSTRUCT / RELION_NO_GPU_RECON).
inline bool disableFlag(const char *primary, const char *alias, bool honor_parity = true) noexcept
{
	if (honor_parity && stockParity())
		return true;
	int v = 0;
	if (primary != nullptr)
	{
		const char *e = std::getenv(primary);
		if (detail::parseTokenInt(e, v))
			return v != 0;
	}
	if (alias != nullptr)
	{
		const char *e = std::getenv(alias);
		if (detail::parseTokenInt(e, v))
			return v != 0;
	}
	return false;
}

// Parse a 0..max_val integer mode switch (e.g. 0=off, 1=on, 2=live numerical self-check).
// When honor_parity is true and RELION_STOCK_PARITY=1, always returns 0.
inline int mode(const char *name, int default_val = 1, int max_val = 2, bool honor_parity = true) noexcept
{
	if (honor_parity && stockParity())
		return 0;
	if (name == nullptr)
		return default_val;
	const char *e = std::getenv(name);
	int v = 0;
	if (!detail::parseTokenInt(e, v))
		return default_val;
	if (v <= 0)
		return 0;
	if (v > max_val)
		return max_val;
	return v;
}

// Parse a positive/enable boolean feature switch ignoring RELION_STOCK_PARITY (e.g. logging/RNG).
inline bool flagNonParity(const char *name, bool default_on) noexcept
{
	return flag(name, default_on, false);
}

// Parse a bounded integer parameter (not forced to 0 by stock parity unless caller opts in).
inline int intVal(const char *name, int default_val, int min_val, int max_val, bool parity_zero = false) noexcept
{
	if (parity_zero && stockParity())
		return 0;
	if (name == nullptr)
		return default_val;
	const char *e = std::getenv(name);
	int v = 0;
	if (!detail::parseTokenInt(e, v))
		return default_val;
	if (v < min_val)
		return min_val;
	if (v > max_val)
		return max_val;
	return v;
}

// Parse a locale-independent bounded floating-point parameter (always parses '.' decimal
// separator via std::locale::classic(), even under comma-decimal LC_NUMERIC locales).
inline double doubleVal(const char *name, double default_val, double min_val, double max_val, bool parity_default = false) noexcept
{
	if (parity_default && stockParity())
		return default_val;
	if (name == nullptr)
		return default_val;
	const char *raw = std::getenv(name);
	if (raw == nullptr)
		return default_val;
	while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw)))
		raw++;
	const char *end = raw + std::strlen(raw);
	while (end > raw && std::isspace(static_cast<unsigned char>(*(end - 1))))
		end--;
	const std::size_t len = static_cast<std::size_t>(end - raw);
	if (len == 0)
		return default_val;
	try
	{
		std::istringstream iss(std::string(raw, len));
		iss.imbue(std::locale::classic());
		double v = 0.0;
		if (!(iss >> v))
			return default_val;
		char trailing = '\0';
		if (iss >> trailing)
			return default_val;
		if (!std::isfinite(v))
			return default_val;
		if (v < min_val)
			return min_val;
		if (v > max_val)
			return max_val;
		return v;
	}
	catch (...)
	{
		return default_val;
	}
}

} // namespace neon_env

// Zero-overhead thread-safe epoch-cached macros for hot loops (single atomic load on fast path;
// invalidated immediately when unit tests call neon_env::invalidateCache()).
#define NEON_ENV_CACHED_FLAG(name, default_on) \
	([&]() noexcept -> bool { \
		static std::atomic<uint32_t> _ne_ep{0u}; \
		static std::atomic<int> _ne_val{0}; \
		const uint32_t _cur = ::neon_env::cacheEpoch().load(std::memory_order_acquire); \
		if (_ne_ep.load(std::memory_order_acquire) != _cur) { \
			const bool _v = ::neon_env::flag((name), (default_on)); \
			_ne_val.store(_v ? 1 : 0, std::memory_order_relaxed); \
			_ne_ep.store(_cur, std::memory_order_release); \
			return _v; \
		} \
		return _ne_val.load(std::memory_order_relaxed) != 0; \
	}())

#define NEON_ENV_CACHED_FLAG_NOPARITY(name, default_on) \
	([&]() noexcept -> bool { \
		static std::atomic<uint32_t> _ne_ep{0u}; \
		static std::atomic<int> _ne_val{0}; \
		const uint32_t _cur = ::neon_env::cacheEpoch().load(std::memory_order_acquire); \
		if (_ne_ep.load(std::memory_order_acquire) != _cur) { \
			const bool _v = ::neon_env::flag((name), (default_on), false); \
			_ne_val.store(_v ? 1 : 0, std::memory_order_relaxed); \
			_ne_ep.store(_cur, std::memory_order_release); \
			return _v; \
		} \
		return _ne_val.load(std::memory_order_relaxed) != 0; \
	}())

#define NEON_ENV_CACHED_DISABLE(name) \
	([&]() noexcept -> bool { \
		static std::atomic<uint32_t> _ne_ep{0u}; \
		static std::atomic<int> _ne_val{0}; \
		const uint32_t _cur = ::neon_env::cacheEpoch().load(std::memory_order_acquire); \
		if (_ne_ep.load(std::memory_order_acquire) != _cur) { \
			const bool _v = ::neon_env::disableFlag((name)); \
			_ne_val.store(_v ? 1 : 0, std::memory_order_relaxed); \
			_ne_ep.store(_cur, std::memory_order_release); \
			return _v; \
		} \
		return _ne_val.load(std::memory_order_relaxed) != 0; \
	}())

#define NEON_ENV_CACHED_MODE(name, default_val, max_val) \
	([&]() noexcept -> int { \
		static std::atomic<uint32_t> _ne_ep{0u}; \
		static std::atomic<int> _ne_val{0}; \
		const uint32_t _cur = ::neon_env::cacheEpoch().load(std::memory_order_acquire); \
		if (_ne_ep.load(std::memory_order_acquire) != _cur) { \
			const int _v = ::neon_env::mode((name), (default_val), (max_val)); \
			_ne_val.store(_v, std::memory_order_relaxed); \
			_ne_ep.store(_cur, std::memory_order_release); \
			return _v; \
		} \
		return _ne_val.load(std::memory_order_relaxed); \
	}())

#define NEON_ENV_CACHED_INT(name, default_val, min_val, max_val, parity_zero) \
	([&]() noexcept -> int { \
		static std::atomic<uint32_t> _ne_ep{0u}; \
		static std::atomic<int> _ne_val{0}; \
		const uint32_t _cur = ::neon_env::cacheEpoch().load(std::memory_order_acquire); \
		if (_ne_ep.load(std::memory_order_acquire) != _cur) { \
			const int _v = ::neon_env::intVal((name), (default_val), (min_val), (max_val), (parity_zero)); \
			_ne_val.store(_v, std::memory_order_relaxed); \
			_ne_ep.store(_cur, std::memory_order_release); \
			return _v; \
		} \
		return _ne_val.load(std::memory_order_relaxed); \
	}())

#define NEON_ENV_CACHED_DOUBLE(name, default_val, min_val, max_val, parity_default) \
	([&]() noexcept -> double { \
		static std::atomic<uint32_t> _ne_ep{0u}; \
		static std::atomic<uint64_t> _ne_bits{0u}; \
		const uint32_t _cur = ::neon_env::cacheEpoch().load(std::memory_order_acquire); \
		if (_ne_ep.load(std::memory_order_acquire) != _cur) { \
			const double _v = ::neon_env::doubleVal((name), (default_val), (min_val), (max_val), (parity_default)); \
			uint64_t _b = 0u; \
			std::memcpy(&_b, &_v, sizeof(_b)); \
			_ne_bits.store(_b, std::memory_order_relaxed); \
			_ne_ep.store(_cur, std::memory_order_release); \
			return _v; \
		} \
		const uint64_t _b = _ne_bits.load(std::memory_order_relaxed); \
		double _v = 0.0; \
		std::memcpy(&_v, &_b, sizeof(_v)); \
		return _v; \
	}())

#endif // RELION_NEON_ENV_H_
