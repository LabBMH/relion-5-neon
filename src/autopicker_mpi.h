/*
 * autopicker_mpi.h
 *
 *  Created on: Sep 18, 2013
 *      Author: "Sjors H.W. Scheres"
 */

#ifndef AUTOPICKER_MPI_H_
#define AUTOPICKER_MPI_H_

#include "src/mpi.h"
#include "src/autopicker.h"
#include "src/parallel.h"

class AutoPickerMpi: public AutoPicker
{
private:
	MpiNode *node;

public:
	/** Destructor, calls MPI_Finalize */
	~AutoPickerMpi()
	{
		delete node;
	}

	/** Read
	 * This could take care of mpi-parallelisation-dependent variables
	 */
	void read(int argc, char **argv);

	// Set device-affinity
	void deviceInitialise();

	// Parallelized Topaz training (MPI+OpenMP preprocessing + rank-0 training)
	void trainTopaz();

	// Parallelized run function
	void run();

	// Gather per-micrograph pick stats from all ranks to rank 0 for fast generatePDFLogfile()
	void gatherPickStats();

	int getRank()
	{
		return(node->rank);
	}

	MpiNode * getNode()
	{
		return(node);
	}
};

#endif /* AUTOPICKER_MPI_H_ */
