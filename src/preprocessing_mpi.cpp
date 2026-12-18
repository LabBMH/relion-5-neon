/***************************************************************************
 *
 * Author: "Sjors H.W. Scheres"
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
#include "src/preprocessing_mpi.h"
#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

void PreprocessingMpi::abortJob(int exit_code)
{
	MPI_Abort(MPI_COMM_WORLD, exit_code);
}

void PreprocessingMpi::read(int argc, char **argv)
{
	// Define a new MpiNode
	node = new MpiNode(argc, argv);

	// Populate MPI context before Preprocessing::read() & initialise()
	is_mpi = true;
	mpi_rank = node->rank;
	mpi_size = node->size;

	// First read in non-parallelisation-dependent variables
	Preprocessing::read(argc, argv, node->rank);

	int mpi_section = parser.addSection("MPI options");
	max_mpi_nodes = textToInteger(parser.getOption("--max_mpi_nodes", "Limit the number of effective MPI nodes to protect from too heavy disk I/O (thus ignoring larger values from mpirun)", "8"));
	if (max_mpi_nodes < 1)
		max_mpi_nodes = 1;

	mpi_active_ranks = XMIPP_MIN(max_mpi_nodes, node->size);
	is_idle_mpi_rank = (node->rank >= max_mpi_nodes);

	// Don't put any output to screen for mpi followers
	verb = (node->isLeader()) ? 1 : 0;

	// Print out MPI info
	printMpiNodesMachineNames(*node);
}

void PreprocessingMpi::runExtractParticles()
{
	struct ActiveCommGuard
	{
		MPI_Comm comm = MPI_COMM_NULL;
		~ActiveCommGuard()
		{
			if (comm != MPI_COMM_NULL)
			{
				MPI_Comm_free(&comm);
				comm = MPI_COMM_NULL;
			}
		}
	} comm_guard;

	// Split MPI_COMM_WORLD so idle ranks (rank >= max_mpi_nodes) cleanly bypass active collectives
	// and synchronize directly at the final MPI_Barrier(MPI_COMM_WORLD).
	const int color = (node->rank < max_mpi_nodes) ? 0 : MPI_UNDEFINED;
	MPI_Comm_split(MPI_COMM_WORLD, color, node->rank, &comm_guard.comm);

	long int my_nr_mics = 0;
	if (node->rank < max_mpi_nodes && comm_guard.comm != MPI_COMM_NULL)
	{
		const long int nr_mics = MDmics.numberOfObjects();
		const int my_nr_nodes = XMIPP_MIN(max_mpi_nodes, node->size);

		// Rank 0 creates unique output directories ONCE and scans exists(fn_star) ONCE (no P*x stat storm or race!)
		std::vector<uint8_t> unfinished(static_cast<size_t>(std::max<long int>(0, nr_mics)), 1);
		if (node->isLeader())
		{
			std::unordered_set<std::string> created_dirs;
			FileName fn_mic;
			for (long int imic = 0; imic < nr_mics; imic++)
			{
				MDmics.getValue(EMDL_MICROGRAPH_NAME, fn_mic, imic);
				const FileName fn_root = getOutputFileNameRoot(fn_mic);
				const FileName fn_dir = fn_root.beforeLastOf("/");
				if (!fn_dir.empty() && created_dirs.insert(fn_dir).second && !exists(fn_dir))
					mktree(fn_dir);
				if (only_extract_unfinished)
				{
					const FileName fn_star = fn_root + "_extract.star";
					if (exists(fn_star))
						unfinished[imic] = 0;
				}
			}
		}

		// Broadcast unfinished bitmask to all active ranks (also barriers after rank 0 directory creation)
		if (nr_mics > 0)
			MPI_Bcast(unfinished.data(), static_cast<int>(nr_mics), MPI_UNSIGNED_CHAR, 0, comm_guard.comm);
		else
			MPI_Barrier(comm_guard.comm);

		// Build global list of unfinished micrographs
		std::vector<long int> unfinished_mics;
		unfinished_mics.reserve(static_cast<size_t>(std::max<long int>(0, nr_mics)));
		for (long int imic = 0; imic < nr_mics; imic++)
		{
			if (unfinished[imic])
				unfinished_mics.push_back(imic);
		}

		// Partition unfinished micrographs across active ranks:
		//  - LPT by known particle count when re-extracting from --reextract_data_star
		//  - Deterministic round-robin when counts are unknown (coordinate files)
		std::vector<long int> my_mics;
		if (!unfinished_mics.empty())
		{
			if (fn_data != "" && reextract_index)
			{
				std::vector<std::pair<long int, long int>> items;
				items.reserve(unfinished_mics.size());
				for (long int imic : unfinished_mics)
					items.emplace_back(getReextractParticleCount(imic), imic);
				std::sort(items.begin(), items.end(),
					[](const std::pair<long int, long int> &a, const std::pair<long int, long int> &b) {
						if (a.first != b.first) return a.first > b.first;
						return a.second < b.second;
					});

				std::vector<long long> rank_load(my_nr_nodes, 0);
				for (const auto &it : items)
				{
					int best_r = 0;
					for (int r = 1; r < my_nr_nodes; r++)
					{
						if (rank_load[r] < rank_load[best_r])
							best_r = r;
					}
					rank_load[best_r] += std::max<long int>(1, it.first);
					if (best_r == node->rank)
						my_mics.push_back(it.second);
				}
				std::sort(my_mics.begin(), my_mics.end());
			}
			else
			{
				my_mics.reserve((unfinished_mics.size() + static_cast<size_t>(my_nr_nodes) - 1) / static_cast<size_t>(my_nr_nodes));
				for (size_t k = static_cast<size_t>(node->rank); k < unfinished_mics.size(); k += static_cast<size_t>(my_nr_nodes))
					my_mics.push_back(unfinished_mics[k]);
			}
		}

		my_nr_mics = static_cast<long int>(my_mics.size());
		if (verb > 0)
		{
			std::cout << " Extracting particles from the micrographs ..." << std::endl;
			init_progress_bar(XMIPP_MAX(1L, my_nr_mics));
		}

		extractAssignedMicrographs(my_mics, /*retain_mdts_in_ram=*/false, NULL, /*show_progress=*/(verb > 0));
	}

	// Free active communicator before global barrier
	if (comm_guard.comm != MPI_COMM_NULL)
	{
		MPI_Comm_free(&comm_guard.comm);
		comm_guard.comm = MPI_COMM_NULL;
	}

	// Wait until all nodes (active and idle) have finished before rank 0 joins STAR files
	MPI_Barrier(MPI_COMM_WORLD);

	if (node->isLeader())
	{
		if (verb > 0)
			progress_bar(XMIPP_MAX(1L, my_nr_mics));
		Preprocessing::joinAllStarFiles();
	}
}

void PreprocessingMpi::run()
{
	// Extract and operate on particles in parallel
	if (do_extract)
	{
		runExtractParticles();
	}
	// The following has not been parallelised....
	else if (fn_operate_in != "" && node->isLeader())
		Preprocessing::runOperateOnInputFile();

	if (verb > 0)
		std::cout << " Done preprocessing!" << std::endl;
}
