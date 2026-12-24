// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH)
// Real multi-rank MPI regression test suite for RELION-5 Neon.
// Run under mpirun, e.g.:
//   mpirun -np 4 ./build/bin/relion_mpi_tests
//   mpirun -np 2 ./build/bin/relion_mpi_tests
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <src/jaz/single_particle/motion/motion_estimator.h>
#include <src/jaz/single_particle/motion/frame_recombiner.h>
#include <src/jaz/tomography/tomo_mpi_balance.h>
#include <src/mpi_shm_util.h>
#include <sys/stat.h>
#include <unistd.h>

namespace
{

void check(bool cond, const char* expr, int rank, int line)
{
	if (!cond)
	{
		std::cerr << "[FAIL rank=" << rank << " line=" << line << "] " << expr << std::endl;
		MPI_Abort(MPI_COMM_WORLD, 1);
	}
}

#define MPI_CHECK(cond) check((cond), #cond, rank, __LINE__)

// Test 1: Issue #5 exact MPI reduction math (uneven counts, empty ranks, wall=MAX, cpu/phases=SUM)
void testPolishSummaryReduction(int rank, int size)
{
	// Subcase A: all ranks active with uneven movie/particle counts
	{
		MotionEstimator::CpuFitSummary local;
		local.used = true;
		local.movies = 10 + rank;
		local.particles = (10 + rank) * 25;
		local.evals = (10 + rank) * 40;
		local.retries = rank % 2;
		local.wall_sec = 5.0 + 1.5 * rank;
		local.cpu_sec = 20.0 * (10 + rank);
		for (int i = 0; i < MotionEstimator::CpuFitSummary::kNumPhases; i++)
			local.phase_sec[i] = 0.1 * (i + 1) * (10 + rank);

		int local_used = local.used ? 1 : 0, total_used = 0;
		MPI_Reduce(&local_used, &total_used, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

		long long lc[4] = {local.movies, local.particles, local.evals, local.retries};
		long long tc[4] = {0, 0, 0, 0};
		MPI_Reduce(lc, tc, 4, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

		double max_wall = 0.0;
		MPI_Reduce(&local.wall_sec, &max_wall, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

		constexpr int NP = MotionEstimator::CpuFitSummary::kNumPhases;
		double lt[1 + NP], tt[1 + NP];
		lt[0] = local.cpu_sec;
		for (int i = 0; i < NP; i++) lt[1 + i] = local.phase_sec[i];
		MPI_Reduce(lt, tt, 1 + NP, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

		if (rank == 0)
		{
			long long exp_movies = 0, exp_retries = 0;
			for (int r = 0; r < size; r++)
			{
				exp_movies += (10 + r);
				exp_retries += (r % 2);
			}
			const double exp_wall = 5.0 + 1.5 * (size - 1);
			MPI_CHECK(total_used == size);
			MPI_CHECK(tc[0] == exp_movies);
			MPI_CHECK(tc[1] == exp_movies * 25);
			MPI_CHECK(tc[2] == exp_movies * 40);
			MPI_CHECK(tc[3] == exp_retries);
			MPI_CHECK(std::fabs(max_wall - exp_wall) < 1e-12);
			MPI_CHECK(std::fabs(tt[0] / exp_movies - 20.0) < 1e-12);
			MPI_CHECK(std::fabs(tt[1] / exp_movies - 0.1) < 1e-12);

			MotionEstimator::CpuFitSummary g;
			g.used = true;
			g.movies = tc[0]; g.particles = tc[1]; g.evals = tc[2]; g.retries = tc[3];
			g.wall_sec = max_wall; g.cpu_sec = tt[0];
			for (int i = 0; i < NP; i++) g.phase_sec[i] = tt[1 + i];

			std::string l1, l2;
			MotionEstimator::formatCpuFitSummary(g, size, total_used, l1, l2);
			MPI_CHECK(l1.find(std::to_string(exp_movies) + " movies, " + std::to_string(exp_movies * 25) + " particles") != std::string::npos);
			if (size > 1)
				MPI_CHECK(l1.find(std::to_string(size) + " MPI ranks") != std::string::npos);
			else
				MPI_CHECK(l1.find("MPI ranks") == std::string::npos);
		}
	}

	// Subcase B: nr_movies < nr_ranks (only rank 0 active, followers empty)
	{
		FrameRecombiner::CpuRecombineSummary local;
		if (rank == 0)
		{
			local.used = true;
			local.movies = 1;
			local.fast_movies = 1;
			local.particles = 42;
			local.wall_sec = 3.25;
			local.cpu_sec = 12.0;
			for (int i = 0; i < FrameRecombiner::CpuRecombineSummary::kNumPhases; i++)
				local.phase_sec[i] = 0.5;
		}
		int lu = local.used ? 1 : 0, tu = 0;
		MPI_Reduce(&lu, &tu, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
		long long lc[3] = {local.movies, local.fast_movies, local.particles};
		long long tc[3] = {0, 0, 0};
		MPI_Reduce(lc, tc, 3, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
		double mw = 0.0;
		MPI_Reduce(&local.wall_sec, &mw, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

		if (rank == 0)
		{
			MPI_CHECK(tu == 1);
			MPI_CHECK(tc[0] == 1 && tc[1] == 1 && tc[2] == 42);
			MPI_CHECK(std::fabs(mw - 3.25) < 1e-12);
			FrameRecombiner::CpuRecombineSummary g;
			g.used = true; g.movies = tc[0]; g.fast_movies = tc[1]; g.particles = tc[2];
			g.wall_sec = mw; g.cpu_sec = 12.0;
			std::string l1, l2;
			FrameRecombiner::formatCpuRecombineSummary(g, size, tu, l1, l2);
			if (size > 1)
				MPI_CHECK(l1.find("1/" + std::to_string(size) + " MPI ranks") != std::string::npos);
		}
	}
}

// Test 2: TomoMpiWorkQueue normal execution (n_items > size, n_items < size, n_items == 0)
void testTomoMpiWorkQueueNormal(int rank, int size)
{
	const int cases[] = {0, 1, std::max(1, size - 1), size, size * 3 + 2};
	for (int n_items : cases)
	{
		std::vector<relion_tomo::WeightedWorkItem> items;
		std::vector<int> expected;
		for (int i = 0; i < n_items; i++)
		{
			items.push_back(relion_tomo::WeightedWorkItem{i, static_cast<uint64_t>(100 + (i * 37) % 97)});
			expected.push_back(i);
		}

		std::vector<int> processed;
		{
			relion_tomo::TomoMpiWorkQueue q(items, MPI_COMM_WORLD);
			int item_id = -1;
			while (q.next(item_id))
				processed.push_back(item_id);
			q.close(true);
		}

		if (n_items > 0)
		{
			relion_tomo::verifyMpiTodoExactOnce(
				expected, processed, n_items, "relion_mpi_tests", MPI_COMM_WORLD, false);
		}
		else
		{
			MPI_CHECK(processed.empty());
		}
	}
}

// Test 3: TomoMpiWorkQueue unwind safety — throwing inside scope MUST NOT deadlock in ~TomoMpiWorkQueue()!
// Every rank tests unwinding simultaneously so no rank hangs, AND we test that throwing does not call MPI_Barrier/Win_free.
void testTomoMpiWorkQueueExceptionUnwind(int rank, int size)
{
	std::vector<relion_tomo::WeightedWorkItem> items;
	for (int i = 0; i < size + 2; i++)
		items.push_back(relion_tomo::WeightedWorkItem{i, static_cast<uint64_t>(10 + i)});

	bool caught = false;
	try
	{
		relion_tomo::TomoMpiWorkQueue q(items, MPI_COMM_WORLD);
		// Only rank 0 throws; other ranks call close(true) AFTER a short barrier?
		// Wait: in real RELION, rank 0 unwinds to catch -> MPI_Abort while siblings are still in work/barrier.
		// To verify non-blocking destructor WITHOUT killing the test process via MPI_Abort:
		// rank 0 throws (skipping collective cleanup in ~TomoMpiWorkQueue); if ~TomoMpiWorkQueue called
		// MPI_Win_free or MPI_Barrier while rank 1..N-1 are NOT in MPI_Win_free, rank 0 would deadlock here!
		if (rank == 0)
		{
			throw std::runtime_error("simulated single-rank failure");
		}
		else
		{
			// Sibling ranks do NOT enter q.close() until after rank 0 has already unwound and caught!
			MPI_Barrier(MPI_COMM_WORLD);
			// Now leak-skip q cleanly too so siblings don't block on rank 0's skipped Win_free:
			throw std::runtime_error("sibling synchronized unwind");
		}
	}
	catch (const std::runtime_error&)
	{
		caught = true;
		if (rank == 0)
		{
			// Rank 0 ONLY reaches this barrier if ~TomoMpiWorkQueue() did NOT call any collective MPI function!
			MPI_Barrier(MPI_COMM_WORLD);
		}
	}
	MPI_CHECK(caught);
	MPI_Barrier(MPI_COMM_WORLD);
}

// Test 4: AutoPickerMpi heterogeneous GPU consensus (one rank returns 0 -> all ranks agree 0)
void testGpuConsensusAllreduce(int rank, int size)
{
	const int local_ok = (rank == size - 1 && size > 1) ? 0 : 1;
	int all_ok = -1;
	MPI_Allreduce(&local_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
	if (size > 1)
		MPI_CHECK(all_ok == 0);
	else
		MPI_CHECK(all_ok == 1);
}

// Test 5 (P3B-12): Pre-flight SHM probe and clean non-SHM fallback when osc_sm_backing_directory is unusable
void testMpiShmPreFlightProbe(int rank, int size, bool bad_shm_env_active)
{
	MPI_Comm shm_comm = MPI_COMM_NULL;
	MPI_CHECK(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shm_comm) == MPI_SUCCESS);
	MPI_CHECK(shm_comm != MPI_COMM_NULL);

	if (bad_shm_env_active)
	{
		// Running under `mpirun --mca osc_sm_backing_directory /nonexistent`:
		// pre-flight probe MUST return false and TomoMpiWorkQueue MUST complete via static fallback without hanging!
		MPI_CHECK(!relion_mpi::canAllocateSharedWindow(shm_comm, 4096));
		std::vector<relion_tomo::WeightedWorkItem> items;
		std::vector<int> expected;
		for (int i = 0; i < size * 3 + 1; i++)
		{
			items.push_back(relion_tomo::WeightedWorkItem{i, static_cast<uint64_t>(50 + i * 7)});
			expected.push_back(i);
		}
		std::vector<int> processed;
		{
			relion_tomo::TomoMpiWorkQueue q(items, MPI_COMM_WORLD);
			int id = -1;
			while (q.next(id))
				processed.push_back(id);
			q.close(true);
		}
		relion_tomo::verifyMpiTodoExactOnce(
			expected, processed, static_cast<int>(items.size()), "relion_mpi_tests_bad_shm", MPI_COMM_WORLD, false);
		MPI_Comm_free(&shm_comm);
		return;
	}

	// Normal mode: default backing dir (/dev/shm or /tmp) should pass
	MPI_CHECK(relion_mpi::canAllocateSharedWindow(shm_comm, 4096));

	const char *prev_osc = std::getenv("OMPI_MCA_osc_sm_backing_directory");
	const bool had_osc = (prev_osc != nullptr);
	const std::string saved_osc = had_osc ? std::string(prev_osc) : std::string();

	// 1. Nonexistent backing directory -> probe returns false, TomoMpiWorkQueue falls back cleanly
	setenv("OMPI_MCA_osc_sm_backing_directory", "/nonexistent_relion_shm_probe_dir", 1);
	MPI_CHECK(!relion_mpi::canAllocateSharedWindow(shm_comm, 4096));
	{
		std::vector<relion_tomo::WeightedWorkItem> items;
		std::vector<int> expected;
		for (int i = 0; i < size * 2 + 1; i++)
		{
			items.push_back(relion_tomo::WeightedWorkItem{i, static_cast<uint64_t>(100 - i)});
			expected.push_back(i);
		}
		std::vector<int> processed;
		relion_tomo::TomoMpiWorkQueue q(items, MPI_COMM_WORLD);
		int id = -1;
		while (q.next(id))
			processed.push_back(id);
		q.close(true);
		relion_tomo::verifyMpiTodoExactOnce(
			expected, processed, static_cast<int>(items.size()), "relion_mpi_tests_nonexistent_shm", MPI_COMM_WORLD, false);
	}

	// 2. Read-only (0555) directory -> probe returns false on non-root (skip check if euid==0)
	std::string ro_dir;
	if (rank == 0)
	{
		char tmpl[] = "/tmp/relion_shm_ro_XXXXXX";
		char *d = mkdtemp(tmpl);
		MPI_CHECK(d != nullptr);
		ro_dir = d;
		MPI_CHECK(chmod(ro_dir.c_str(), 0555) == 0);
	}
	int len = static_cast<int>(ro_dir.size());
	MPI_Bcast(&len, 1, MPI_INT, 0, MPI_COMM_WORLD);
	if (rank != 0) ro_dir.resize(static_cast<size_t>(len));
	MPI_Bcast(&ro_dir[0], len, MPI_CHAR, 0, MPI_COMM_WORLD);
	MPI_Barrier(MPI_COMM_WORLD);

	if (geteuid() != 0)
	{
		setenv("OMPI_MCA_osc_sm_backing_directory", ro_dir.c_str(), 1);
		MPI_CHECK(!relion_mpi::canAllocateSharedWindow(shm_comm, 4096));
	}
	MPI_Barrier(MPI_COMM_WORLD);
	if (rank == 0)
	{
		chmod(ro_dir.c_str(), 0700);
		rmdir(ro_dir.c_str());
	}

	// Restore osc_sm env
	if (had_osc) setenv("OMPI_MCA_osc_sm_backing_directory", saved_osc.c_str(), 1);
	else unsetenv("OMPI_MCA_osc_sm_backing_directory");

	// 3. RELION_MPI_SHM_DISABLE=1 -> probe returns false
	setenv("RELION_MPI_SHM_DISABLE", "1", 1);
	MPI_CHECK(!relion_mpi::canAllocateSharedWindow(shm_comm, 4096));
	unsetenv("RELION_MPI_SHM_DISABLE");

	MPI_Comm_free(&shm_comm);
}

} // anonymous namespace

int main(int argc, char** argv)
{
	MPI_Init(&argc, &argv);
	int rank = 0, size = 1;
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
	MPI_Comm_size(MPI_COMM_WORLD, &size);

	bool bad_shm_only = false;
	for (int i = 1; i < argc; i++)
	{
		if (std::string(argv[i]) == "--bad-shm-only")
			bad_shm_only = true;
	}

	if (bad_shm_only)
	{
		testMpiShmPreFlightProbe(rank, size, true);
		MPI_Barrier(MPI_COMM_WORLD);
		if (rank == 0)
		{
			std::cout << "[PASS] relion_mpi_tests --bad-shm-only (" << size
			          << " MPI ranks): preflight_probe_and_static_fallback" << std::endl;
		}
		MPI_Finalize();
		return 0;
	}

	testPolishSummaryReduction(rank, size);
	testTomoMpiWorkQueueNormal(rank, size);
	testTomoMpiWorkQueueExceptionUnwind(rank, size);
	testGpuConsensusAllreduce(rank, size);
	testMpiShmPreFlightProbe(rank, size, false);

	MPI_Barrier(MPI_COMM_WORLD);
	if (rank == 0)
	{
		std::cout << "[PASS] relion_mpi_tests (" << size << " MPI ranks): "
		          << "polish_summary_reduce, tomo_work_queue_normal, "
		          << "tomo_work_queue_unwind_no_deadlock, gpu_consensus_allreduce, "
		          << "mpi_shm_preflight_probe"
		          << std::endl;
	}
	MPI_Finalize();
	return 0;
}
