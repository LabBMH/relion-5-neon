// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef M11_AFFINITY_H
#define M11_AFFINITY_H

// POL-M11: placement of concurrent micrograph workers (--mg_workers K) on a
// multi-socket node. Workers are spread round-robin over the sockets and each
// is bound to its socket's CPUs, so a worker's OpenMP team and its private
// buffers (first touch) stay on one NUMA node. Placement only moves threads:
// results are unchanged.
//
// The plan is made inside this process's CPU affinity mask (Slurm cgroup /
// taskset). If several MPI ranks on the node all see every online CPU (no
// Slurm task binding), the node is first split between the local ranks.
// By default ("auto") workers are bound only on homogeneous multi-socket
// nodes: static per-core placement was measured slower on one socket
// (6%, homogeneous cores) and on hybrid (P/E-core) CPUs (18-32%). Nothing is bound when the topology is
// unreadable, a worker's whole cores have fewer CPUs than its threads,
// K < number of sockets, or OMP_PROC_BIND / OMP_PLACES / GOMP_CPU_AFFINITY
// ask the OpenMP runtime to place threads itself.

#include <string>
#include <vector>

namespace m11
{
	struct WorkerPlace
	{
		int socket = -1;
		int cores = 0;
		std::vector<int> cpus;  // Linux CPU ids this worker (and its team) may use
	};

	// K workers with T threads each; localRanks/localRank: MPI ranks on this node.
	// Returns an empty vector (no binding) with the reason in 'note'.
	// perCore=false (default "auto"): bind each worker to all CPUs of one socket
	//   (workers of a socket share them); only on homogeneous multi-socket nodes
	//   with K a multiple of the socket count.
	// perCore=true ("cores"): disjoint whole cores per worker, on any node.
	std::vector<WorkerPlace> planWorkerPlacement(
		int K, int T, int localRanks, int localRank, bool perCore, std::string& note);

	namespace detail
	{
		// planner on an explicit sysfs CPU directory and allowed-CPU list (tests)
		std::vector<WorkerPlace> planFromTopology(
			const std::string& cpuRoot, const std::vector<int>& allowed,
			int K, int T, int localRanks, int localRank, bool perCore, std::string& note);
	}

	// Bind the calling thread (before it starts any OpenMP region).
	bool bindThisThread(const std::vector<int>& cpus);

	// "0-4,20-24" style list
	std::string cpuListString(const std::vector<int>& cpus);
}

#endif
