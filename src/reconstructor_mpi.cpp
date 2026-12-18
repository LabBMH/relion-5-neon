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
#include "src/reconstructor_mpi.h"

void ReconstructorMpi::read(int argc, char **argv)
{
	// Define a new MpiNode
	node = new MpiNode(argc, argv);

	// First read in non-parallelisation-dependent variables
	Reconstructor::read(argc, argv);

	// Don't put any output to screen for mpi followers
	verb = (node->isLeader()) ? verb : 0;

	// Possibly also read parallelisation-dependent variables here

	if (node->size < 2)
		REPORT_ERROR("ReconstductMpi::read ERROR: this program needs to be run with at least two MPI processes!");

	// Print out MPI info
	printMpiNodesMachineNames(*node);

}

void ReconstructorMpi::run()
{
	initThreading();
	resolveGpuDevice(node->rank);

	if (fn_debug != "")
	{
		if (node->isLeader())
			Reconstructor::readDebugArrays();
	}
	else
	{
		Reconstructor::initialise();
		Reconstructor::backproject(node->rank, node->size);

		// Chunked MPI_Reduce to leader rank 0 using MPI_IN_PLACE on rank 0:
		// halves RAM usage vs duplicate sumd/sumw + MPI_Allreduce and avoids 32-bit MPI count overflow.
		static_assert(sizeof(Complex) == 2 * sizeof(RFLOAT), "Complex must be tightly packed 2*RFLOAT");
		const size_t max_chunk_elems = std::max<size_t>(1, (64ULL << 20) / sizeof(RFLOAT));

		auto reduceArrayToLeader = [&](RFLOAT *ptr, size_t total_elems)
		{
			size_t offset = 0;
			while (offset < total_elems)
			{
				const int chunk = static_cast<int>(std::min<size_t>(max_chunk_elems, total_elems - offset));
				int err;
				if (node->isLeader())
				{
					err = MPI_Reduce(MPI_IN_PLACE, ptr + offset, chunk, MY_MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
				}
				else
				{
					err = MPI_Reduce(ptr + offset, NULL, chunk, MY_MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
				}
				if (err != MPI_SUCCESS)
					node->report_MPI_ERROR(err);
				offset += static_cast<size_t>(chunk);
			}
		};

		reduceArrayToLeader(reinterpret_cast<RFLOAT *>(MULTIDIM_ARRAY(backprojector.data)),
		                    2 * static_cast<size_t>(MULTIDIM_SIZE(backprojector.data)));
		reduceArrayToLeader(MULTIDIM_ARRAY(backprojector.weight),
		                    static_cast<size_t>(MULTIDIM_SIZE(backprojector.weight)));

		if (!node->isLeader())
		{
			// Release follower backprojector memory immediately so leader has maximum RAM for Phase 2
			backprojector.clear();
		}
	}

	if (node->isLeader())
		reconstruct();

}
