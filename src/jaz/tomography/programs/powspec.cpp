#include "powspec.h"
#include <src/jaz/tomography/tomo_stack.h>
#include <src/jaz/tomography/projection/projection.h>
#include <src/jaz/tomography/extraction.h>
#include <src/jaz/optimization/nelder_mead.h>
#include <src/jaz/optimization/lbfgs.h>
#include <src/jaz/optimization/gradient_descent.h>
#include <src/jaz/image/detection.h>
#include <src/jaz/image/similarity.h>
#include <src/jaz/image/normalization.h>
#include <src/jaz/image/filter.h>
#include <src/jaz/image/centering.h>
#include <src/jaz/image/conversion.h>
#include <src/jaz/image/power_spectrum.h>
#include <src/jaz/single_particle/vtk_helper.h>
#include <src/jaz/single_particle/volume_converter.h>
#include <src/jaz/util/image_file_helper.h>

#include <omp.h>

using namespace gravis;


void PowspecProgram::run()
{
	std::istringstream sts(stackFn);
	std::string token;
	
	std::vector<std::string> fns;
	
	while(std::getline(sts, token, ','))
	{
		fns.push_back(token);
	}
	
	const int outSize = res/2 + 1;
	
	std::vector<double> out;
	
	
	std::vector<double> ps0;
	
	const bool do_ratio = ratio >= 0;
	
	if (!separate)
	{
		out = std::vector<double>(outSize, 0.0);
	}
			
	if (fns.empty())
	{
		REPORT_ERROR("PowspecProgram::run: no input tilt stacks specified.");
	}

	if (res <= 0)
	{
		REPORT_ERROR("PowspecProgram::run: resolution (--r) must be positive.");
	}

	for (int i = 0; i < fns.size(); i++)
	{
		std::cout << "processing " << fns[i] << "..." << std::endl;
		
		BufferedImage<float> ts;
		ts.read(fns[i]);

		if (ts.zdim <= 0)
		{
			REPORT_ERROR("PowspecProgram::run: empty tilt stack: " + fns[i]);
		}
		
		if (do_ratio)
		{
			if (ratio < 0 || ratio >= static_cast<int>(ts.zdim))
			{
				REPORT_ERROR_STR("PowspecProgram::run: --ratio frame index (" << ratio
					<< ") out of range [0, " << ts.zdim << ") for " << fns[i]);
			}
			ps0 = PowerSpectrum::periodogramAverage1D(ts, res, 2.0, ratio);
		}
		
		const double scale = separate
			? ((double)(res * res) / (double)fns.size())
			: ((double)(res * res) / ((double)fns.size() * (double)ts.zdim));
		
		for (int f = 0; f < ts.zdim; f++)
		{	
			std::cout << "    frame " << f << std::endl;
			
			if (separate)
			{
				out = std::vector<double>(outSize, 0.0);
			}
			
			std::vector<double> ps = PowerSpectrum::periodogramAverage1D(ts, res, 2.0, f);
			
			for (int i = 0; i < outSize; i++)
			{
				out[i] += scale * ps[i];
			}
			
			if (separate)
			{
				std::stringstream sts;
				sts << f;
				
				if (do_ratio)
				{			
					std::string outFnR = outFn + "_frame_" + sts.str() + "_ratio.dat";				
					std::ofstream ofsR(outFnR);
					
					for (int i = 1; i < outSize; i++)
					{
						const double rval = (ps0[i] != 0.0) ? (ps[i] / ps0[i]) : 0.0;
						ofsR << i / (double)(res * pixSize)  << " " << rval << "\n";
					}
				}
				
				std::string outFnF = outFn + "_frame_" + sts.str() + ".dat";				
				std::ofstream ofs(outFnF);
				
				for (int i = 1; i < outSize; i++)
				{
					ofs << i / (double)(res * pixSize)  << " " << out[i] << "\n";
				}
			}
		}
		
		std::cout << std::endl;
	}
	
	if (!separate)
	{
		std::ofstream ofs(outFn);
		
		for (int i = 1; i < outSize; i++)
		{
			ofs << i / (double)(res * pixSize)  << " " << out[i] << "\n";
		}
	}
	
}
