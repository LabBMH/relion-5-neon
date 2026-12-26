#include <src/jaz/tomography/projection/projection.h>
#include <src/jaz/tomography/extraction.h>
#include <src/jaz/image/normalization.h>
#include <src/jaz/image/centering.h>
#include <src/jaz/tomography/reconstruction.h>
#include <src/args.h>
#include <src/fftw.h>
#include <src/jaz/gravis/t4Matrix.h>
#include <algorithm>

#include <omp.h>

using namespace gravis;


int main(int argc, char *argv[])
{
	try
	{
		IOParser parser;
		
		int n_threads = 1;
		
		double width;
		std::string inFn, outFn;

		parser.setCommandLine(argc, argv);
		int gen_section = parser.addSection("General options");

		inFn = parser.getOption("--i", "Image to be tapered");
		width = textToDouble(parser.getOption("--w", "Filter edge width", "10"));
		n_threads = textToInteger(parser.getOption("--j", "Number of threads", "5"));
		outFn = parser.getOption("--o", "Output filename");

		if (parser.checkForErrors())
		{
			REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
		}

		n_threads = std::max(1, n_threads);
		relionInitCpuThreading(n_threads);
		
		BufferedImage<float> imgIn;
		imgIn.read(inFn);
		
		Reconstruction::taper(imgIn, width, true, n_threads);
		
		imgIn.write(outFn);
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
