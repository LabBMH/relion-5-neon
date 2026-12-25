#include <src/args.h>
#include <src/fftw.h>
#include <src/jaz/tomography/programs/template_picker.h>
#include <src/jaz/util/log.h>
#include <algorithm>


int main(int argc, char *argv[])
{
	TemplatePickerProgram tpp;

	tpp.readParameters(argc, argv);
	tpp.num_threads = std::max(1, tpp.num_threads);
	relionInitCpuThreading(tpp.num_threads);
	tpp.run();

	return 0;
}
