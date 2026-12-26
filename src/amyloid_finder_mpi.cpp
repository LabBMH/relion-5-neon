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

#include <cctype>
#include "src/amyloid_finder_mpi.h"

void AmyloidFinderMpi::read(int argc, char **argv)
{
	// Define a new MpiNode
	node = new MpiNode(argc, argv);

	if (node->isLeader())
		PRINT_VERSION_INFO();

	// First read in non-parallelisation-dependent variables
	AmyloidFinder::read(argc, argv);

	// Don't put any output to screen for mpi followers
	if (!node->isLeader())
		verb = 0;

	// Possibly also read parallelisation-dependent variables here

    if (do_plot) REPORT_ERROR("ERROR: cannot use --plot in parallel execution!");
    
	// Print out MPI info
	printMpiNodesMachineNames(*node);
}

void AmyloidFinderMpi::deviceInitialise()
{
#if defined _CUDA_ENABLED
	int devCount = 0;
	if (accGPUGetDeviceCount(&devCount) != 0 || devCount <= 0)
	{
		if (node->isLeader())
			std::cerr << "WARNING: No usable CUDA GPU devices found; falling back to CPU for filament tracing." << std::endl;
		do_gpu = false;
		device_id = -1;
		return;
	}

	std::vector<int> dev_list;
	if (!gpu_ids.empty() && std::isdigit(static_cast<unsigned char>(gpu_ids[0])))
	{
		std::vector<std::vector<std::string>> allThreadIDs;
		untangleDeviceIDs(gpu_ids, allThreadIDs);
		for (size_t i = 0; i < allThreadIDs.size(); i++)
		{
			for (size_t j = 0; j < allThreadIDs[i].size(); j++)
			{
				if (allThreadIDs[i][j].empty()) continue;
				int id = textToInteger(allThreadIDs[i][j].c_str());
				if (id < 0 || id >= devCount)
					REPORT_ERROR("ERROR: Requested GPU device ID " + integerToString(id) + " is out of range (0.." + integerToString(devCount - 1) + ").");
				dev_list.push_back(id);
			}
		}
	}

	if (dev_list.empty())
		device_id = node->rank % devCount;
	else
		device_id = dev_list[static_cast<size_t>(node->rank) % dev_list.size()];

	for (int follower = 0; follower < node->size; follower++)
	{
		if (follower == node->rank)
		{
			std::cout << " + Using GPU device: " << device_id << " on MPI node: " << node->rank << std::endl;
			std::cout.flush();
		}
		node->barrierWait();
	}
#else
	if (node->isLeader())
		std::cerr << "WARNING: RELION was compiled without CUDA support; falling back to CPU for filament tracing." << std::endl;
	do_gpu = false;
	device_id = -1;
#endif
}

void AmyloidFinderMpi::run()
{
	// Each node does part of the work
	if (todo_micrographs_fom.size() > 0)
    {
        long int my_first_fom, my_last_fom;
        divide_equally(todo_micrographs_fom.size(), node->size, node->rank, my_first_fom, my_last_fom);
        runFOMBatch(my_first_fom, my_last_fom);
    }

    if (todo_micrographs_tracing.size() > 0)
    {
        long int my_first_tracing, my_last_tracing;
        divide_equally(todo_micrographs_tracing.size(), node->size, node->rank, my_first_tracing, my_last_tracing);
        runTracingBatch(my_first_tracing, my_last_tracing, node->rank);
    }

}
