#include <src/args.h>
#include <src/fftw.h>
#include <src/jaz/tomography/programs/find_lattice.h>
#include <algorithm>


int main(int argc, char *argv[])
{
	try
	{
		IOParser parser;
		
		FindLatticeProgram flp;

		parser.setCommandLine(argc, argv);
		int gen_section = parser.addSection("General options");

		flp.tomoFn = parser.getOption("--t", "Tomogram");
		flp.spacing_ang = textToDouble(parser.getOption("--d", "Lattice spacing [Å]"));
		flp.angpix = textToDouble(parser.getOption("--angpix", "Pixel size [Å]"));
		flp.filter_width = textToDouble(parser.getOption("--f", "Filter width [~Px]", "10.0"));
		flp.minValue = textToDouble(parser.getOption("--mv", "Minimal abs. value of bandpass filtered image", "0.333"));
		flp.minDensity = textToDouble(parser.getOption("--md", "Minimal lattice density", "0.0"));
		flp.taper = textToDouble(parser.getOption("--td", "Tapering distance [Px]", "0.0"));
		flp.overtones = textToInteger(parser.getOption("--ot", "Number of overtones", "0"));
		flp.noise = parser.checkOption("--noise", "Replace tomogram contents by white noise");

		flp.n_threads = textToInteger(parser.getOption("--j", "Number of threads", "1"));

		flp.outFn = parser.getOption("--o", "Output filename");

		if (parser.checkForErrors())
		{
			REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
		}

		flp.n_threads = std::max(1, flp.n_threads);
		relionInitCpuThreading(flp.n_threads);
		
		flp.run();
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
