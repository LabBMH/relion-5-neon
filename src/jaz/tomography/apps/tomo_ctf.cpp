#include <src/args.h>
#include <src/fftw.h>
#include <src/jaz/tomography/programs/tomo_ctf.h>
#include <algorithm>



int main(int argc, char *argv[])
{
	try
	{
		IOParser parser;
		
		TomoCtfProgram tcp;	

		parser.setCommandLine(argc, argv);
		int gen_section = parser.addSection("General options");

		tcp.stackFn = parser.getOption("--ts", "Tilt sequence image stack (e.g. *.st:mrc)");
		tcp.projFn = parser.getOption("--p", "Tilt projections file (*.tlt)");

		tcp.pixSize = textToDouble(parser.getOption("--angpix", "Pixel size in Å", "1.0"));
		tcp.voltage = textToDouble(parser.getOption("--kV", "Voltage in kV", "300.0"));
		tcp.Cs = textToDouble(parser.getOption("--Cs", "Spherical aberration in mm", "2.7"));

		tcp.n_threads = textToInteger(parser.getOption("--j", "Number of threads", "5"));

		tcp.outFn = parser.getOption("--o", "Output filename");

		if (parser.checkForErrors())
		{
			REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
		}

		tcp.n_threads = std::max(1, tcp.n_threads);
		relionInitCpuThreading(tcp.n_threads);
		
		tcp.run();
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
