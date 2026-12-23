/***************************************************************************
 *
 * Author: "Jasenko Zivanov & Sjors H.W. Scheres"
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

#include "motion_refiner_mpi.h"
#include <algorithm>
#include <cstdio>
#include <utility>
#include <vector>

namespace
{
// Deterministic Longest-Processing-Time-first (LPT) partitioning by particle count.
// All ranks compute the exact same assignment; each rank's output indices are sorted ascending.
std::vector<long> buildLptIndices(
	const std::vector<MetaDataTable>& mdts,
	long range_start,
	long range_end,
	int n_ranks,
	int my_rank)
{
	std::vector<long> my_indices;
	if (range_end < range_start || n_ranks <= 0 || my_rank < 0 || my_rank >= n_ranks)
		return my_indices;

	const long n_items = range_end - range_start + 1;
	std::vector<std::pair<long, long>> items; // (particle_count, index)
	items.reserve(static_cast<size_t>(n_items));
	for (long g = range_start; g <= range_end; g++)
	{
		items.emplace_back(static_cast<long>(mdts[g].numberOfObjects()), g);
	}

	std::sort(items.begin(), items.end(),
		[](const std::pair<long, long>& a, const std::pair<long, long>& b) {
			if (a.first != b.first) return a.first > b.first;
			return a.second < b.second;
		});

	std::vector<long long> rank_loads(static_cast<size_t>(n_ranks), 0LL);
	for (const auto& item : items)
	{
		int best_r = 0;
		long long best_load = rank_loads[0];
		for (int r = 1; r < n_ranks; r++)
		{
			if (rank_loads[r] < best_load)
			{
				best_load = rank_loads[r];
				best_r = r;
			}
		}
		rank_loads[best_r] += static_cast<long long>(std::max<long>(1L, item.first));
		if (best_r == my_rank)
		{
			my_indices.push_back(item.second);
		}
	}

	std::sort(my_indices.begin(), my_indices.end());
	return my_indices;
}

void reduceAndPrintCpuFitSummaryMpi(MpiNode* node, const MotionEstimator& estimator, bool should_print)
{
	const MotionEstimator::CpuFitSummary& local = estimator.getCpuFitSummary();
	int local_used = local.used ? 1 : 0;
	int total_used = 0;
	MPI_Reduce(&local_used, &total_used, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

	long long local_counts[4] = {local.movies, local.particles, local.evals, local.retries};
	long long total_counts[4] = {0, 0, 0, 0};
	MPI_Reduce(local_counts, total_counts, 4, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

	double local_wall = local.wall_sec;
	double max_wall = 0.0;
	MPI_Reduce(&local_wall, &max_wall, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

	constexpr int kNumPhases = MotionEstimator::CpuFitSummary::kNumPhases;
	double local_times[1 + kNumPhases];
	double total_times[1 + kNumPhases];
	local_times[0] = local.cpu_sec;
	for (int i = 0; i < kNumPhases; i++) local_times[1 + i] = local.phase_sec[i];
	MPI_Reduce(local_times, total_times, 1 + kNumPhases, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

	if (node->isLeader() && should_print && total_used > 0)
	{
		MotionEstimator::CpuFitSummary global;
		global.used = true;
		global.movies = total_counts[0];
		global.particles = total_counts[1];
		global.evals = total_counts[2];
		global.retries = total_counts[3];
		global.wall_sec = max_wall;
		global.cpu_sec = total_times[0];
		for (int i = 0; i < kNumPhases; i++) global.phase_sec[i] = total_times[1 + i];

		std::string line1, line2;
		MotionEstimator::formatCpuFitSummary(global, node->size, total_used, line1, line2);
		std::printf("%s\n%s\n", line1.c_str(), line2.c_str());
		std::fflush(stdout);
	}
}

void reduceAndPrintCpuRecombineSummaryMpi(MpiNode* node, const FrameRecombiner& recombiner, bool should_print)
{
	const FrameRecombiner::CpuRecombineSummary& local = recombiner.getCpuRecombineSummary();
	int local_used = local.used ? 1 : 0;
	int total_used = 0;
	MPI_Reduce(&local_used, &total_used, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

	long long local_counts[3] = {local.movies, local.fast_movies, local.particles};
	long long total_counts[3] = {0, 0, 0};
	MPI_Reduce(local_counts, total_counts, 3, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

	double local_wall = local.wall_sec;
	double max_wall = 0.0;
	MPI_Reduce(&local_wall, &max_wall, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

	constexpr int kNumPhases = FrameRecombiner::CpuRecombineSummary::kNumPhases;
	double local_times[1 + kNumPhases];
	double total_times[1 + kNumPhases];
	local_times[0] = local.cpu_sec;
	for (int i = 0; i < kNumPhases; i++) local_times[1 + i] = local.phase_sec[i];
	MPI_Reduce(local_times, total_times, 1 + kNumPhases, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

	if (node->isLeader() && should_print && total_used > 0)
	{
		FrameRecombiner::CpuRecombineSummary global;
		global.used = true;
		global.movies = total_counts[0];
		global.fast_movies = total_counts[1];
		global.particles = total_counts[2];
		global.wall_sec = max_wall;
		global.cpu_sec = total_times[0];
		for (int i = 0; i < kNumPhases; i++) global.phase_sec[i] = total_times[1 + i];

		std::string line1, line2;
		FrameRecombiner::formatCpuRecombineSummary(global, node->size, total_used, line1, line2);
		std::printf("%s\n%s\n", line1.c_str(), line2.c_str());
		std::fflush(stdout);
	}
}
} // anonymous namespace

void MotionRefinerMpi::read(int argc, char **argv)
{
	// Define a new MpiNode
	node = new MpiNode(argc, argv);
	mpi_rank = node->rank;
	mpi_size = node->size;
	
	// First read in non-parallelisation-dependent variables
	MotionRefiner::read(argc, argv);

	// CPU polishing engine: ranks sharing this node (worker count and
	// socket placement of the concurrent micrograph workers)
	{
		MPI_Comm shm_comm = MPI_COMM_NULL;
		int local_ranks = 1, local_rank = 0;
		if (MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm) == MPI_SUCCESS
			&& shm_comm != MPI_COMM_NULL)
		{
			MPI_Comm_size(shm_comm, &local_ranks);
			MPI_Comm_rank(shm_comm, &local_rank);
			MPI_Comm_free(&shm_comm);
		}
		motionEstimator.setLocalMpiRanks(local_ranks, local_rank);
		motionEstimator.setMpiContext(node->rank, node->size);
	}
	
	// Don't put any output to screen for mpi followers!
	verb = (node->isLeader()) ? verb : 0;
	
	// Possibly also read parallelisation-dependent variables here
	if (node->size < 2)
	{
		REPORT_ERROR("ERROR: this program needs to be run with at least two MPI processes!");
	}
	
	if (node->isLeader() && (motionParamEstimator.anythingToDo()))
	{
		REPORT_ERROR("Parameter estimation is not supported in MPI mode.");
		return;
	}
	
	// Print out MPI info
	printMpiNodesMachineNames(*node);
}

void MotionRefinerMpi::runWithFccUpdate()
{
	if (nothingToDo) return;

	if (estimateParams)
	{
		REPORT_ERROR("Parameter estimation is not supported in MPI mode.");
		return;
	}

	const int lastTotalMgForFCC = lastTotalMicrographForFCC();
	int lastMotionMgForFCC = subtractFinishedMicrographs(lastTotalMgForFCC, motionUnfinished);
	
	// Parallel loop over micrographs

	if (debug)
	{
		std::cout << "Node " << node->rank << ": "
				  << "begin FCC batch \n";
	}
	
	if (estimateMotion)
	{
		std::vector<long> my_motion_fcc = buildLptIndices(
			motionMdts, 0, lastMotionMgForFCC, node->size, node->rank);

		if (debug && !my_motion_fcc.empty())
		{
			std::vector<int> motion2total = getBackwardIndices(motionUnfinished);

			std::cout << "Node " << node->rank << ": "
					  << "motion (LPT, " << my_motion_fcc.size() << " mgs): "
					  << my_motion_fcc.front() << '(' << motion2total[my_motion_fcc.front()] << ')'
					  << " ... " << my_motion_fcc.back() << '(' << motion2total[my_motion_fcc.back()] << ')' << "\n";
		}
		
		motionEstimator.resetCpuFitSummary();
		motionEstimator.processList(motionMdts, my_motion_fcc, true);
		reduceAndPrintCpuFitSummaryMpi(node, motionEstimator, verb > 0);
	}

	if (debug)
	{
		std::cout << "Node " << node->rank << ": "
				  << "end FCC batch \n";
	}
}

void MotionRefinerMpi::runWithRecombination()
{
	if (nothingToDo) return;

	double k_out_A = reference.pixToAng(reference.k_out);

	const int total_nr_micrographs = chosenMdts.size();
	const int motion_nr_micrographs = motionMdts.size();

	const int lastTotalMgForFCC = lastTotalMicrographForFCC();

	int lastMotionMgForFCC = subtractFinishedMicrographs(lastTotalMgForFCC, motionUnfinished);
	int lastRecombMgForFCC = subtractFinishedMicrographs(lastTotalMgForFCC, recombUnfinished);

	const int firstMotionMgWithoutFCC = lastMotionMgForFCC + 1;
	const int firstTotalMgWithoutFCC = lastTotalMgForFCC + 1;

	if (debug)
	{
		std::cout << "Node " << node->rank << ": "
				  << "begin post-FCC batch \n";
	}
	
	if (recombineFrames)
	{
		std::vector<int> total2motion = getForwardIndices(motionUnfinished);
		std::vector<int> total2recomb = getForwardIndices(recombUnfinished);

		const bool hasAlternating = (firstTotalMgWithoutFCC < total_nr_micrographs);

		// ONLY tear down Pass 1 GPU context & host 3D projectors before Pass 2 when NOT in alternating mode!
		if (!hasAlternating)
		{
			motionEstimator.releaseGpu();
			reference.projectors[0].data.clear();
			reference.projectors[1].data.clear();
			reference.projectorsLoaded = false;
		}

		// In-RAM FCC MPI_Reduce -> rank 0 B/k fit & single write -> MPI_Bcast to all ranks
		frameRecombiner.setConcurrency(motionEstimator.getMgWorkersOption(), motionEstimator.getMgBindOption(),
		                               motionEstimator.getLocalMpiRanks(), motionEstimator.getLocalMpiRank());
		frameRecombiner.init(
			allMdts, 
			verb, reference.s, fc, k_out_A, reference.angpix,
			nr_omp_threads, outPath, debug,
			&reference, &obsModel, &micrographHandler,
			node->rank, node->size, &motionEstimator);

		// Recombine movies that have already been aligned (deterministic LPT partitioning):
		std::vector<long> my_recomb_fcc = buildLptIndices(
			recombMdts, 0, lastRecombMgForFCC, node->size, node->rank);

		if (debug && !my_recomb_fcc.empty())
		{
			std::vector<int> recomb2total = getBackwardIndices(recombUnfinished);

			std::cout << "Node " << node->rank << ": "
					  << "recomb (LPT, " << my_recomb_fcc.size() << " mgs): "
					  << my_recomb_fcc.front() << '(' << recomb2total[my_recomb_fcc.front()] << ')'
					  << " ... " << my_recomb_fcc.back() << '(' << recomb2total[my_recomb_fcc.back()] << ')' << "\n";
		}
		
		frameRecombiner.resetCpuRecombineSummary();
		frameRecombiner.processList(recombMdts, my_recomb_fcc);
		reduceAndPrintCpuRecombineSummaryMpi(node, frameRecombiner, verb > 0);

		// Then, align and recombine in an alternating pattern to minimize disk I/O:
		if (hasAlternating)
		{
			std::vector<long> my_alt_mgs = buildLptIndices(
				chosenMdts, firstTotalMgWithoutFCC, total_nr_micrographs - 1, node->size, node->rank);

			motionEstimator.resetCpuFitSummary();
			frameRecombiner.resetCpuRecombineSummary();
			motionEstimator.setVerbosity(0);
			frameRecombiner.setVerbosity(0);
			motionEstimator.setCacheLastMovieForRecomb(true);

			const int left = static_cast<int>(my_alt_mgs.size());
			const int barstep = XMIPP_MAX(1, left / 60);

			if (verb > 0)
			{
				std::cout << " + Aligning and combining frames for micrographs ... " << std::endl;
				init_progress_bar(left);
			}

			for (int idx = 0; idx < left; idx++)
			{
				const int m = static_cast<int>(my_alt_mgs[idx]);

				if (estimateMotion && motionUnfinished[m])
				{
					if (debug)
					{
						std::cout << "Node " << node->rank << ": "
								  << "motion: " << total2motion[m] << '(' << m << ')' << "\n";
					}

					motionEstimator.process(motionMdts, total2motion[m], total2motion[m], false);
				}

				if (recombUnfinished[m])
				{
					if (debug)
					{
						std::cout << "Node " << node->rank << ": "
								  << "recomb: " << total2recomb[m] << '(' << m << ')' << "\n";
					}

					frameRecombiner.process(recombMdts, total2recomb[m], total2recomb[m]);
				}

				micrographHandler.clearMovieCache();

				if (verb > 0 && idx % barstep == 0)
				{
					progress_bar(idx);
				}
			}

			motionEstimator.setCacheLastMovieForRecomb(false);

			if (verb > 0)
			{
				progress_bar(left);
			}

			reduceAndPrintCpuFitSummaryMpi(node, motionEstimator, verb > 0);
			reduceAndPrintCpuRecombineSummaryMpi(node, frameRecombiner, verb > 0);
		}

		motionEstimator.releaseGpu();
		frameRecombiner.releaseGpu();
	}
	else
	{
		// no recombination: just align the remaining movies (deterministic LPT partitioning)
		std::vector<long> my_motion_rem = buildLptIndices(
			motionMdts, firstMotionMgWithoutFCC, motion_nr_micrographs - 1, node->size, node->rank);

		if (debug && !my_motion_rem.empty())
		{
			std::vector<int> motion2total = getBackwardIndices(motionUnfinished);

			std::cout << "Node " << node->rank << ": "
					  << "motion (LPT, " << my_motion_rem.size() << " mgs): "
					  << my_motion_rem.front() << '(' << motion2total[my_motion_rem.front()] << ')'
					  << " ... " << my_motion_rem.back() << '(' << motion2total[my_motion_rem.back()] << ')' << "\n";
		}

		motionEstimator.resetCpuFitSummary();
		motionEstimator.processList(motionMdts, my_motion_rem, false);
		reduceAndPrintCpuFitSummaryMpi(node, motionEstimator, verb > 0);
		motionEstimator.releaseGpu();
	}

	if (debug)
	{
		std::cout << "Node " << node->rank << ": "
				  << "end post-FCC batch \n";
	}
	
	MPI_Barrier(MPI_COMM_WORLD);
	
	if (generateStar && node->isLeader())
	{
		combineEPSAndSTARfiles();
	}
}
