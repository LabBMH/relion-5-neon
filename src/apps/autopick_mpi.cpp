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
 * This complete copyright notice must be included in any revised version of
 * the source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/
#include <memory>
#include <src/autopicker_mpi.h>
#include <src/topaz_daemon.h>
#ifdef _CUDA_ENABLED
#include <src/acc/cuda/cuda_autopicker.h>
#elif _HIP_ENABLED
#include <src/acc/hip/hip_autopicker.h>
#endif

int main(int argc, char *argv[])
{
	AutoPickerMpi prm;

	try
	{
		prm.read(argc, argv);

		prm.initialise(prm.getRank());

		const bool has_gpu_pick_work = prm.do_gpu && (prm.do_topaz_train || !prm.fn_micrographs.empty());
		if (has_gpu_pick_work)
			prm.deviceInitialise();

#if defined _CUDA_ENABLED || defined _HIP_ENABLED
		if (has_gpu_pick_work && !(prm.do_topaz_train || prm.do_topaz_extract || prm.do_LoG))
		{
			std::stringstream didSs;
			didSs << "APr" << prm.getRank();
			std::unique_ptr<AutoPickerAccGPU> gpu_picker(new AutoPickerAccGPU((AutoPickerMpi*)&prm, didSs.str().c_str()));
			prm.gpuPicker = (void*)gpu_picker.get();
			gpu_picker->run();
			prm.gpuPicker = NULL;
		}
		else
#endif
		{
			if (prm.do_topaz_train)
			{
				prm.trainTopaz();
			}
			else prm.run();
		}

		MPI_Barrier(MPI_COMM_WORLD);
		if (!prm.do_topaz_train)
		{
			prm.gatherPickStats();
			if (prm.getRank() == 0)
				prm.generatePDFLogfile();
		}
	}

	catch (RelionError XE)
	{
		TopazDaemonClient::shutdownAll();
		if (prm.verb > 0)
    			//prm.usage();
		std::cerr << XE;
		MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);

		return RELION_EXIT_FAILURE;
	}

	MPI_Barrier(MPI_COMM_WORLD);
	return RELION_EXIT_SUCCESS;
}
