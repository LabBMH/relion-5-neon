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
/***************************************************************************
 *
 * Authors:     Roberto Marabini (roberto@cnb.csic.es)
 *
 * Unidad de  Bioinformatica of Centro Nacional de Biotecnologia , CSIC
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
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
 * 02111-1307  USA
 *
 *  All comments concerning this program package may be sent to the
 *  e-mail address 'xmipp@cnb.csic.es'
 ***************************************************************************/

#include "batchrunner_mpi.h"

//#define MAX_LINE 2048
//char szline[MAX_LINE+1];

void BatchRunnerMpi::read(int argc, char **argv)
{
	// Define a new MpiNode
	node = new MpiNode(argc, argv);

	if (node->isLeader())
		PRINT_VERSION_INFO();

	// First read in non-parallelisation-dependent variables
	BatchRunner::read(argc, argv);

	// Don't put any output to screen for mpi followers
	if (!node->isLeader())
		verb = 0;

	// Print out MPI info
	printMpiNodesMachineNames(*node);
}


void BatchRunnerMpi::run()
{
	if (node->size < 2)
	{
		// Single-rank MPI invocation: execute sequentially to avoid leader/follower deadlock
		BatchRunner::run();
		return;
	}

	MPI_Status status;
	if (node->rank == 0)
    {
    	int barstep = 1, done = 0;
    	if (verb > 0)
    	{
    		std::cout << " Executing " << number_of_commands << " commands ..." << std::endl;
    		init_progress_bar(number_of_commands);
    		barstep = XMIPP_MAX(1, number_of_commands / 60);
    	}

		int number_of_node_waiting = 0; // max is nprocs - 1
		for (int iline = 0; iline < (int)mylines.size(); iline++)
		{
			// Wait until a follower is free
			int signal_back = -1;
			MPI_Recv(&signal_back, 1, MPI_INT, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, &status);
			if (signal_back >= 0)
			{
				done_lines[signal_back] = true;
				writeContinuationFile();
			}

			number_of_node_waiting++;

			FileName line = mylines[iline];
			std::string::size_type loc = line.find("MPI_BARRIER", 0);
			if (loc != std::string::npos)
			{
				// Drain all remaining in-flight followers and record their completions
				while (number_of_node_waiting < (node->size - 1))
				{
					int bar_sig = -1;
					MPI_Recv(&bar_sig, 1, MPI_INT, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, &status);
					if (bar_sig >= 0)
					{
						done_lines[bar_sig] = true;
						writeContinuationFile();
					}
					number_of_node_waiting++;
				}
				done_lines[iline] = true;
				writeContinuationFile();
				while (number_of_node_waiting > 0)
				{
					MPI_Send(&iline, 1, MPI_INT, number_of_node_waiting, MPITAG_WAIT, MPI_COMM_WORLD);
					number_of_node_waiting--;
				}
				continue;
			}

			// Send work: which line to process
			MPI_Send(&iline, 1, MPI_INT, status.MPI_SOURCE, MPITAG_JOB_REQUEST, MPI_COMM_WORLD);
			number_of_node_waiting--;

			done++;
			if (verb > 0 && done % barstep == 0) progress_bar(done);
		}

		// Drain all (node->size - 1) follower completions before sending MPITAG_STOP
		while (number_of_node_waiting < (node->size - 1))
		{
			int final_sig = -1;
			MPI_Recv(&final_sig, 1, MPI_INT, MPI_ANY_SOURCE, 0, MPI_COMM_WORLD, &status);
			if (final_sig >= 0)
			{
				done_lines[final_sig] = true;
				writeContinuationFile();
			}
			number_of_node_waiting++;
		}

		for (int i = 1; i < node->size; i++)
			MPI_Send(NULL, 0, MPI_INT, i, MPITAG_STOP, MPI_COMM_WORLD);

		// All commands completed: remove continuation file
		FileName fn_cont = fn_in + "-CONTINUE";
		if (exists(fn_cont))
			std::remove(fn_cont.c_str());

		if (verb > 0)
		{
			progress_bar(number_of_commands);
			std::cout << " done! " << std::endl;
		}
    }
    else
    {
        int signal_back = -1;
    	while (1)
        {
            // Notify leader that this follower is free (and report completed line, if any)
            MPI_Send(&signal_back, 1, MPI_INT, 0, 0, MPI_COMM_WORLD);

            // Get next task
            MPI_Probe(0, MPI_ANY_TAG, MPI_COMM_WORLD, &status);

            if (status.MPI_TAG == MPITAG_STOP)
            {
            	MPI_Recv(NULL, 0, MPI_INT, 0, MPITAG_STOP, MPI_COMM_WORLD, &status);
            	break;
            }
            else if (status.MPI_TAG == MPITAG_WAIT)
            {
                int tmp;
                MPI_Recv(&tmp, 1, MPI_INT, 0, MPITAG_WAIT, MPI_COMM_WORLD, &status);
                signal_back = -1;
                continue;
            }
            else if (status.MPI_TAG == MPITAG_JOB_REQUEST)
            {
                MPI_Recv(&signal_back, 1, MPI_INT, 0, MPITAG_JOB_REQUEST, MPI_COMM_WORLD, &status);
                // Execute the assigned command
                executeCommand(mylines[signal_back], node->rank);
            }
            else
            {
            	std::cerr << "WRONG TAG RECEIVED" << std::endl;
            }

        }
    }

}
