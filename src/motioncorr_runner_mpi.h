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

#ifndef MOTIONCORR_RUNNER_MPI_H_
#define MOTIONCORR_RUNNER_MPI_H_

#include "src/mpi.h"
#include "src/motioncorr_runner.h"
#include "src/parallel.h"

class MotioncorrRunnerMpi: public MotioncorrRunner
{
private:
	MpiNode *node;
	MPI_Comm shm_comm;
	int shm_rank;
	int shm_size;
	int my_gpu_group_idx;

public:
	MotioncorrRunnerMpi()
		: node(NULL), shm_comm(MPI_COMM_NULL), shm_rank(0), shm_size(1), my_gpu_group_idx(0)
	{}

	/** Destructor, frees shm_comm & GPU engine before MPI_Finalize */
	~MotioncorrRunnerMpi()
	{
		releaseGpuEngine();
		if (shm_comm != MPI_COMM_NULL)
		{
			MPI_Comm_free(&shm_comm);
			shm_comm = MPI_COMM_NULL;
		}
		delete node;
		node = NULL;
	}

	/** Read
	 * This could take care of mpi-parallelisation-dependent variables
	 */
	void read(int argc, char **argv);

	// Rank-0 --only_do_unfinished scan + mktree() + MPI_Bcast + shared-GPU PCI bus ID coordination
	void initialise() override;

	// Parallelized run function with intra-node MPI_Win_allocate_shared work-stealing & MPI_Gatherv stats
	void run();

};

#endif /* MOTIONCORR_RUNNER_MPI_H_ */
