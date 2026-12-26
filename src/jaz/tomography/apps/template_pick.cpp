#include <src/args.h>
#include <src/fftw.h>
#include <src/jaz/tomography/programs/template_picker.h>
#include <src/jaz/util/log.h>
#include <algorithm>


int main(int argc, char *argv[])
{
	try
	{
		TemplatePickerProgram tpp;

		tpp.readParameters(argc, argv);
		tpp.num_threads = std::max(1, tpp.num_threads);
		relionInitCpuThreading(tpp.num_threads);
		tpp.run();
	}
	catch (RelionError XE)
	{
		std::cerr << XE;
		return RELION_EXIT_FAILURE;
	}
	catch (const std::exception& e)
	{
		std::cerr << "ERROR: " << e.what() << std::endl;
		return RELION_EXIT_FAILURE;
	}

	return RELION_EXIT_SUCCESS;
}
