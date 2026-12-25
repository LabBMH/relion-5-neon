// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#include "m11_affinity.h"

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

namespace
{
	bool readInt(const std::string& path, int& out)
	{
		std::ifstream f(path.c_str());
		if (!f) return false;
		f >> out;
		return !f.fail();
	}

	bool parseCpuList(const std::string& s, std::vector<int>& out)
	{
		out.clear();
		std::stringstream ss(s);
		std::string part;
		while (std::getline(ss, part, ','))
		{
			if (part.empty()) continue;
			int a = -1, b = -1;
			if (std::sscanf(part.c_str(), "%d-%d", &a, &b) == 2)
			{
				if (a < 0 || b < a) return false;
				for (int c = a; c <= b; c++) out.push_back(c);
			}
			else if (std::sscanf(part.c_str(), "%d", &a) == 1 && a >= 0)
			{
				out.push_back(a);
			}
			else return false;
		}
		std::sort(out.begin(), out.end());
		return !out.empty();
	}

	bool envSet(const char* name)
	{
		const char* v = std::getenv(name);
		return v && v[0] != '\0';
	}

	struct Core
	{
		int socket;
		std::vector<int> cpus; // sorted hardware threads of this core
	};
}

std::string m11::cpuListString(const std::vector<int>& cpus)
{
	std::string s;
	for (size_t i = 0; i < cpus.size(); )
	{
		size_t j = i;
		while (j + 1 < cpus.size() && cpus[j + 1] == cpus[j] + 1) j++;
		if (!s.empty()) s += ",";
		s += std::to_string(cpus[i]);
		if (j > i) s += "-" + std::to_string(cpus[j]);
		i = j + 1;
	}
	return s;
}

std::vector<m11::WorkerPlace> m11::planWorkerPlacement(
	int K, int T, int localRanks, int localRank, bool perCore, std::string& note)
{
	std::vector<WorkerPlace> none;

	if (K < 2) { note = "single worker"; return none; }

	{
		const char* pb = std::getenv("OMP_PROC_BIND");
		const bool procBind = pb && pb[0] != '\0' && std::strcmp(pb, "false") != 0 && std::strcmp(pb, "FALSE") != 0;
		if (procBind || envSet("OMP_PLACES") || envSet("GOMP_CPU_AFFINITY") || envSet("KMP_AFFINITY"))
		{
			note = "OpenMP placement variables are set (OMP_PROC_BIND/OMP_PLACES/GOMP_CPU_AFFINITY)";
			return none;
		}
	}

	cpu_set_t mask;
	CPU_ZERO(&mask);
	if (sched_getaffinity(0, sizeof(mask), &mask) != 0) { note = "sched_getaffinity failed"; return none; }

	std::vector<int> allowed;
	for (int c = 0; c < CPU_SETSIZE; c++) if (CPU_ISSET(c, &mask)) allowed.push_back(c);

	return detail::planFromTopology("/sys/devices/system/cpu", allowed, K, T, localRanks, localRank, perCore, note);
}

std::vector<m11::WorkerPlace> m11::detail::planFromTopology(
	const std::string& cpuRoot, const std::vector<int>& allowed,
	int K, int T, int localRanks, int localRank, bool perCore, std::string& note)
{
	const bool force = perCore;
	std::vector<WorkerPlace> none;
	if (K < 2) { note = "single worker"; return none; }

	std::vector<int> online;
	{
		std::ifstream f(cpuRoot + "/online");
		std::string s;
		if (!f || !std::getline(f, s) || !parseCpuList(s, online)) { note = "unreadable CPU topology"; return none; }
	}

	// physical cores (socket, core id) inside the allowed mask
	std::map<std::pair<int,int>, Core> coreMap;
	std::vector<int> freqs;
	for (int c : allowed)
	{
		int pkg = -1, cid = -1;
		const std::string base = cpuRoot + "/cpu" + std::to_string(c) + "/topology/";
		if (!readInt(base + "physical_package_id", pkg) || !readInt(base + "core_id", cid))
		{
			note = "unreadable CPU topology";
			return none;
		}
		Core& k = coreMap[std::make_pair(pkg, cid)];
		k.socket = pkg;
		k.cpus.push_back(c);

		// hybrid CPUs (P/E cores) have different maximum clocks
		int fmax = -1;
		if (readInt(cpuRoot + "/cpu" + std::to_string(c) + "/cpufreq/cpuinfo_max_freq", fmax))
		{
			freqs.push_back(fmax);
		}
	}

	std::vector<Core> cores;
	for (auto& kv : coreMap) cores.push_back(kv.second);
	if (cores.empty()) { note = "no allowed CPUs"; return none; }

	// Static placement only pays on identical cores (a slow core would hold
	// its worker's movies back; the OS balances better there) and mainly for
	// NUMA locality: by default bind only on homogeneous multi-socket nodes.
	// Distinguish genuine P/E hybrid CPUs (via /sys/devices/cpu_atom, SMT-width
	// mismatch, or > 15% max-frequency spread) from Intel Turbo Boost Max 3.0 /
	// AMD CPPC favored-core turbo bins (~2-5% max-freq difference).
	bool homogeneous = true;
	{
		std::ifstream atom_f(cpuRoot + "/../../cpu_atom/cpus");
		std::string atom_s;
		if (atom_f && std::getline(atom_f, atom_s))
		{
			std::vector<int> atom_cpus;
			if (parseCpuList(atom_s, atom_cpus) && !atom_cpus.empty())
				homogeneous = false;
		}
	}
	for (const Core& c : cores) if (c.cpus.size() != cores[0].cpus.size()) homogeneous = false;
	if (homogeneous && !freqs.empty())
	{
		int min_f = -1, max_f = -1;
		for (int f : freqs)
		{
			if (f <= 0) continue;
			if (min_f < 0 || f < min_f) min_f = f;
			if (max_f < 0 || f > max_f) max_f = f;
		}
		if (min_f > 0 && max_f > 0 &&
		    static_cast<double>(max_f - min_f) > 0.15 * static_cast<double>(max_f))
		{
			homogeneous = false;
		}
	}
	if (!force && !homogeneous) { note = "heterogeneous cores"; return none; }
	std::sort(cores.begin(), cores.end(), [](const Core& a, const Core& b)
	{
		return a.socket != b.socket ? a.socket < b.socket : a.cpus[0] < b.cpus[0];
	});

	// several local ranks sharing a full-node or partial-node cgroup mask:
	// take this rank's disjoint slice whenever the allowed mask covers all local ranks
	bool sliced = false;
	if (localRanks > 1)
	{
		const bool sharedCgroup = (allowed == online)
			|| ((int) allowed.size() >= localRanks * std::max(1, K * T));
		if (sharedCgroup)
		{
			sliced = true;
			const size_t n = cores.size();
			const size_t a = n * localRank / localRanks, b = n * (localRank + 1) / localRanks;
			if (b <= a) { note = "fewer cores than local MPI ranks"; return none; }
			cores = std::vector<Core>(cores.begin() + a, cores.begin() + b);
		}
		// else: Slurm/taskset already gave this rank its own CPUs
	}

	std::map<int, std::vector<Core>> bySocket;
	for (const Core& c : cores) bySocket[c.socket].push_back(c);

	std::vector<std::vector<Core>> sockets;
	for (auto& kv : bySocket) sockets.push_back(kv.second);
	std::stable_sort(sockets.begin(), sockets.end(), [](const std::vector<Core>& a, const std::vector<Core>& b)
	{
		return a.size() > b.size();
	});

	const int nS = (int) sockets.size();
	// (a rank's slice of a shared node is bound even if it lies on one socket)
	if (!perCore && nS < 2 && !sliced) { note = "single socket"; return none; }
	if (!perCore && K % nS != 0) { note = "workers not a multiple of the sockets"; return none; }
	if (K < nS) { note = "fewer workers than sockets"; return none; }

	std::vector<std::vector<WorkerPlace>> perSocket(nS);
	for (int s = 0; s < nS; s++)
	{
		const int kS = K / nS + (s < K % nS ? 1 : 0);
		const int cS = (int) sockets[s].size();

		if (!perCore)
		{
			// socket granularity (default): the workers of a socket share all of
			// its CPUs, so idle cores of one worker serve the other (measured:
			// disjoint per-worker cores were 6% slower on one socket)
			WorkerPlace wp;
			wp.socket = sockets[s][0].socket;
			wp.cores = cS;
			for (const Core& c : sockets[s]) wp.cpus.insert(wp.cpus.end(), c.cpus.begin(), c.cpus.end());
			std::sort(wp.cpus.begin(), wp.cpus.end());
			if (kS * T > (int) wp.cpus.size())
			{
				note = "more threads than CPUs on a socket";
				return none;
			}
			for (int j = 0; j < kS; j++) perSocket[s].push_back(wp);
			continue;
		}

		// per-core granularity: disjoint whole cores per worker
		if (cS < kS) { note = "fewer physical cores than workers"; return none; }

		for (int j = 0; j < kS; j++)
		{
			const int a = cS * j / kS, b = cS * (j + 1) / kS;
			WorkerPlace wp;
			wp.socket = sockets[s][0].socket;
			wp.cores = b - a;
			const bool smt = T > wp.cores; // more threads than cores: use the hyper-threads too
			for (int i = a; i < b; i++)
			{
				const std::vector<int>& hw = sockets[s][i].cpus;
				if (smt) wp.cpus.insert(wp.cpus.end(), hw.begin(), hw.end());
				else wp.cpus.push_back(hw[0]);
			}
			std::sort(wp.cpus.begin(), wp.cpus.end());
			if ((int) wp.cpus.size() < T)
			{
				// never put more threads on a worker's CPUs than it has
				note = "too few CPUs per worker for " + std::to_string(T) + " threads";
				return none;
			}
			perSocket[s].push_back(wp);
		}
	}

	// interleave sockets so that the first workers start on different sockets
	std::vector<WorkerPlace> plan;
	for (int j = 0; (int) plan.size() < K; j++)
	{
		for (int s = 0; s < nS; s++)
		{
			if (j < (int) perSocket[s].size()) plan.push_back(perSocket[s][j]);
		}
	}

	note = std::to_string(nS) + " socket(s), " + std::to_string(cores.size()) + " physical cores, "
	     + (perCore ? "per-core" : "per-socket");
	return plan;
}

bool m11::bindThisThread(const std::vector<int>& cpus)
{
	if (cpus.empty()) return false;
	cpu_set_t set;
	CPU_ZERO(&set);
	for (int c : cpus) if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &set);
	return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
}
