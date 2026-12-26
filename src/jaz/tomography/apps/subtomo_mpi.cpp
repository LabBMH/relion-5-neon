#include <src/args.h>
#include <mpi.h>
#include <src/jaz/tomography/programs/subtomo_mpi.h>
#include <src/jaz/util/log.h>


int main(int argc, char *argv[])
{
	SubtomoProgramMpi prm;

	try
	{
		prm.readParameters(argc, argv);
		prm.run();
	}
	catch (RelionError XE)
	{
		std::cerr << XE << std::endl;
		MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);
		return RELION_EXIT_FAILURE;
	}
	catch (const std::exception& e)
	{
		std::cerr << "ERROR: " << e.what() << std::endl;
		MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);
		return RELION_EXIT_FAILURE;
	}
	catch (...)
	{
		std::cerr << "ERROR: Unknown exception in subtomo_mpi" << std::endl;
		MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_FAILURE);
		return RELION_EXIT_FAILURE;
	}

	MPI_Barrier(MPI_COMM_WORLD);

	return RELION_EXIT_SUCCESS;
}
