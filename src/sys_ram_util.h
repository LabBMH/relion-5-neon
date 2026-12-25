// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
// Unified available-RAM query respecting /proc/meminfo, Linux cgroup v2/v1
// memory hierarchies, SLURM node-wide memory limits, and POSIX RLIMIT_AS.
#ifndef RELION_SYS_RAM_UTIL_H_
#define RELION_SYS_RAM_UTIL_H_

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace relion_sys_ram
{

namespace detail
{

inline bool readUint64File(const std::string &path, uint64_t &out_val)
{
	FILE *fp = std::fopen(path.c_str(), "r");
	if (fp == NULL)
		return false;
	char buf[128];
	const bool got = (std::fgets(buf, sizeof(buf), fp) != NULL);
	std::fclose(fp);
	if (!got)
		return false;
	const char *p = buf;
	while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)))
		++p;
	if (*p == '\0' || std::strncmp(p, "max", 3) == 0)
		return false;
	char *endp = NULL;
	errno = 0;
	unsigned long long v = std::strtoull(p, &endp, 10);
	if (errno != 0 || endp == p)
		return false;
	while (*endp != '\0' && std::isspace(static_cast<unsigned char>(*endp)))
		++endp;
	if (*endp != '\0')
		return false;
	out_val = static_cast<uint64_t>(v);
	return true;
}

inline uint64_t parseSlurmMemBytes(const char *env_val)
{
	if (env_val == NULL || env_val[0] == '\0')
		return 0;
	const char *p = env_val;
	while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)))
		++p;
	if (*p == '\0' || *p == '-')
		return 0;
	char *endp = NULL;
	errno = 0;
	unsigned long long v = std::strtoull(p, &endp, 10);
	if (errno != 0 || endp == p || v == 0ULL)
		return 0;
	uint64_t mult = 1024ULL * 1024ULL; // Slurm default unit is MiB
	const char suf = *endp;
	if (suf == 'K' || suf == 'k')
		mult = 1024ULL;
	else if (suf == 'M' || suf == 'm')
		mult = 1024ULL * 1024ULL;
	else if (suf == 'G' || suf == 'g')
		mult = 1024ULL * 1024ULL * 1024ULL;
	else if (suf == 'T' || suf == 't')
		mult = 1024ULL * 1024ULL * 1024ULL * 1024ULL;
	else if (suf != '\0' && !std::isspace(static_cast<unsigned char>(suf)))
		return 0;
	if (static_cast<uint64_t>(v) > (std::numeric_limits<uint64_t>::max() / mult))
		return std::numeric_limits<uint64_t>::max();
	return static_cast<uint64_t>(v) * mult;
}

// Parse leading positive unsigned integer (handles Slurm syntax such as "4(x2)" -> 4).
inline uint64_t parseLeadingPositiveUint(const char *env_val)
{
	if (env_val == NULL || env_val[0] == '\0')
		return 0;
	const char *p = env_val;
	while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)))
		++p;
	if (*p == '\0' || *p == '-')
		return 0;
	char *endp = NULL;
	errno = 0;
	unsigned long long v = std::strtoull(p, &endp, 10);
	if (errno != 0 || endp == p || v == 0ULL)
		return 0;
	return static_cast<uint64_t>(v);
}

inline void tightenLimit(uint64_t &best, uint64_t cand)
{
	if (cand > 0 && (best == 0 || cand < best))
		best = cand;
}

} // namespace detail

inline uint64_t queryCgroupAvailBytes()
{
#ifdef __linux__
	uint64_t best = 0;
	constexpr uint64_t kUnlimitedThreshold = (1ULL << 58);

	std::string v2_rel;
	std::string v1_mem_rel;
	if (FILE *fp = std::fopen("/proc/self/cgroup", "r"))
	{
		char line[512];
		while (std::fgets(line, sizeof(line), fp) != NULL)
		{
			std::string s(line);
			while (!s.empty() && (s.back() == '\n' || s.back() == '\r'))
				s.pop_back();
			const size_t c1 = s.find(':');
			if (c1 == std::string::npos) continue;
			const size_t c2 = s.find(':', c1 + 1);
			if (c2 == std::string::npos) continue;
			const std::string ctrls = s.substr(c1 + 1, c2 - c1 - 1);
			const std::string rel = s.substr(c2 + 1);
			if (ctrls.empty() && s.compare(0, c1, "0") == 0)
			{
				v2_rel = rel;
			}
			else if (!ctrls.empty())
			{
				// Check comma-separated controller list for exact "memory" token
				size_t pos = 0;
				while (pos <= ctrls.size())
				{
					const size_t comma = ctrls.find(',', pos);
					const std::string tok = (comma == std::string::npos)
						? ctrls.substr(pos)
						: ctrls.substr(pos, comma - pos);
					if (tok == "memory")
					{
						v1_mem_rel = rel;
						break;
					}
					if (comma == std::string::npos) break;
					pos = comma + 1;
				}
			}
		}
		std::fclose(fp);
	}

	auto walkHierarchy = [&](const std::string &root, const std::string &rel,
	                         const char *lim_file, const char *cur_file)
	{
		std::string cur_rel = rel;
		while (!cur_rel.empty() && cur_rel.back() == '/')
			cur_rel.pop_back();
		for (;;)
		{
			const std::string dir = cur_rel.empty()
				? root
				: (root + ((cur_rel.front() == '/') ? cur_rel : ("/" + cur_rel)));
			uint64_t lim = 0;
			if (detail::readUint64File(dir + "/" + lim_file, lim) && lim > 0 && lim < kUnlimitedThreshold)
			{
				uint64_t used = 0;
				detail::readUint64File(dir + "/" + cur_file, used);
				const uint64_t avail = (lim > used) ? (lim - used) : 1ULL;
				detail::tightenLimit(best, avail);
			}
			if (cur_rel.empty() || cur_rel == "/")
				break;
			const size_t slash = cur_rel.find_last_of('/');
			if (slash == std::string::npos || slash == 0)
				cur_rel.clear();
			else
				cur_rel.erase(slash);
		}
	};

	walkHierarchy("/sys/fs/cgroup", v2_rel, "memory.max", "memory.current");
	walkHierarchy("/sys/fs/cgroup/memory", v1_mem_rel, "memory.limit_in_bytes", "memory.usage_in_bytes");
	return best;
#else
	return 0;
#endif
}

// Compute the node-wide SLURM memory cap (bytes) from SLURM_MEM_PER_NODE and/or SLURM_MEM_PER_CPU.
// When SLURM_MEM_PER_CPU is set, prefers SLURM_CPUS_ON_NODE (total CPUs allocated on this node);
// otherwise falls back to SLURM_CPUS_PER_TASK * max(1, SLURM_NTASKS_PER_NODE) (parsing leading
// integers such as "4(x2)").
inline uint64_t querySlurmAvailBytes()
{
	uint64_t best = 0;
	detail::tightenLimit(best, detail::parseSlurmMemBytes(std::getenv("SLURM_MEM_PER_NODE")));
	const uint64_t per_cpu = detail::parseSlurmMemBytes(std::getenv("SLURM_MEM_PER_CPU"));
	if (per_cpu > 0)
	{
		uint64_t cpus = detail::parseLeadingPositiveUint(std::getenv("SLURM_CPUS_ON_NODE"));
		if (cpus == 0)
		{
			const uint64_t cpt = detail::parseLeadingPositiveUint(std::getenv("SLURM_CPUS_PER_TASK"));
			const uint64_t ntpn = detail::parseLeadingPositiveUint(std::getenv("SLURM_NTASKS_PER_NODE"));
			if (cpt > 0)
			{
				const uint64_t tasks = (ntpn > 0) ? ntpn : 1ULL;
				cpus = (cpt <= (std::numeric_limits<uint64_t>::max() / tasks))
					? (cpt * tasks)
					: std::numeric_limits<uint64_t>::max();
			}
			else if (ntpn > 0)
			{
				cpus = ntpn;
			}
			else
			{
				cpus = 1ULL;
			}
		}
		const uint64_t total = (per_cpu <= (std::numeric_limits<uint64_t>::max() / cpus))
			? (per_cpu * cpus)
			: std::numeric_limits<uint64_t>::max();
		detail::tightenLimit(best, total);
	}
	return best;
}

inline uint64_t queryRlimitAsBytes()
{
#if defined(__unix__) || defined(__APPLE__)
	struct rlimit rl;
	if (getrlimit(RLIMIT_AS, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && rl.rlim_cur > 0)
		return static_cast<uint64_t>(rl.rlim_cur);
#endif
	return 0;
}

// Dynamically query available RAM (bytes), returning the tightest positive limit
// across /proc/meminfo, Linux cgroup v2/v1, SLURM_MEM_PER_NODE/CPU, and RLIMIT_AS.
// If /proc/meminfo is unavailable and `fallback_if_unknown > 0`, falls back to
// half of physical RAM via sysconf(_SC_PHYS_PAGES) or `fallback_if_unknown`.
inline uint64_t queryAvailableRamBytes(uint64_t fallback_if_unknown = 0)
{
	uint64_t meminfo_avail = 0;
#ifdef __linux__
	FILE *fp = std::fopen("/proc/meminfo", "r");
	if (fp != NULL)
	{
		char line[256];
		uint64_t avail_kb = 0, free_kb = 0, total_kb = 0;
		while (std::fgets(line, sizeof(line), fp) != NULL)
		{
			unsigned long long v = 0;
			if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1)
				avail_kb = static_cast<uint64_t>(v);
			else if (std::sscanf(line, "MemFree: %llu kB", &v) == 1)
				free_kb = static_cast<uint64_t>(v);
			else if (std::sscanf(line, "MemTotal: %llu kB", &v) == 1)
				total_kb = static_cast<uint64_t>(v);
		}
		std::fclose(fp);
		if (avail_kb > 0) meminfo_avail = avail_kb * 1024ULL;
		else if (free_kb > 0) meminfo_avail = free_kb * 1024ULL;
		else if (total_kb > 0) meminfo_avail = (total_kb * 1024ULL) / 2ULL;
	}
#endif
	if (meminfo_avail == 0 && fallback_if_unknown > 0)
	{
#if defined(__unix__) || defined(__APPLE__)
		long pages = sysconf(_SC_PHYS_PAGES);
		long psize = sysconf(_SC_PAGE_SIZE);
		if (pages > 0 && psize > 0)
			meminfo_avail = (static_cast<uint64_t>(pages) * static_cast<uint64_t>(psize)) / 2ULL;
		else
#endif
			meminfo_avail = fallback_if_unknown;
	}

	uint64_t best = meminfo_avail;
	detail::tightenLimit(best, queryCgroupAvailBytes());
	detail::tightenLimit(best, querySlurmAvailBytes());
	detail::tightenLimit(best, queryRlimitAsBytes());
	return best;
}

} // namespace relion_sys_ram

#endif // RELION_SYS_RAM_UTIL_H_
