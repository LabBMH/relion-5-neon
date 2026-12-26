#include <src/jaz/tomography/dynamo/catalogue.h>
#include <src/jaz/tomography/projection/projection.h>
#include <src/jaz/tomography/reconstruction.h>
#include <src/jaz/tomography/tomolist.h>
#include <src/jaz/image/centering.h>
#include <src/jaz/tomography/tomo_ctf_helper.h>
#include <src/jaz/image/power_spectrum.h>
#include <src/fftw.h>
#include <src/image.h>
#include <src/neon_env.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <exception>
#include <iostream>

using namespace gravis;

namespace
{
inline bool canUseSingleSliceMrcRead(const std::string& fn)
{
	if (fn.empty() || fn.find('@') != std::string::npos)
		return false;
	const std::string::size_type dot = fn.find_last_of('.');
	if (dot == std::string::npos)
		return false;
	std::string ext = fn.substr(dot + 1);
	for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
	return ext != "png";
}

inline bool readTiltSeriesDims(const std::string& fn, int& w, int& h, int& fc)
{
	if (!canUseSingleSliceMrcRead(fn))
		return false;
	Image<float> hdr;
	if (hdr.read(fn, /*readdata=*/false, /*select_img=*/-1, /*mapData=*/false, /*is_2D=*/true) < 0)
		return false;
	if (hdr.data.zdim != 1 || hdr.data.ndim <= 0)
		return false;
	w = static_cast<int>(hdr.data.xdim);
	h = static_cast<int>(hdr.data.ydim);
	fc = static_cast<int>(hdr.data.ndim);
	return (w > 0 && h > 0 && fc > 0);
}
} // namespace


int main(int argc, char *argv[])
{
	try
	{
		IOParser parser;
		
		std::string outTag, tomoListFn;
		
		int num_threads;
	    double binning;
			

		parser.setCommandLine(argc, argv);
		int gen_section = parser.addSection("General options");

		tomoListFn = parser.getOption("--t", "Tomogram list");
		num_threads = textToInteger(parser.getOption("--j", "Number of threads", "6"));
		binning = textToDouble(parser.getOption("--bin", "Binning factor", "8"));

		outTag = parser.getOption("--o", "Output filename pattern");

		if (parser.checkForErrors())
		{
			REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
		}

		num_threads = std::max(1, num_threads);
		relionInitCpuThreading(num_threads);
		
		TomoList tomoList(tomoListFn);
		
		std::vector<long int> tss = tomoList.getKnownIndices();
		if (tss.empty())
		{
			REPORT_ERROR("catalogue_tomos: no tomograms found in " + tomoListFn);
		}
		
		// PERF-18: Read only the MRC header (for dimensions) and single middle slice fc/2
		// instead of loading all 41+ full-resolution tilts into RAM (~41x less I/O & RAM).
		const bool use_single_slice = NEON_ENV_CACHED_FLAG("RELION_TOMO_CATALOGUE_OPT", true);

		int w0 = 0, h0 = 0, fc0 = 0;
		const std::string fn0 = tomoList.getTiltSeriesFilename(tss[0]);
		if (!use_single_slice || !readTiltSeriesDims(fn0, w0, h0, fc0))
		{
			BufferedImage<float> ts0;
			ts0.read(fn0);
			w0 = ts0.xdim;
			h0 = ts0.ydim;
			fc0 = ts0.zdim;
		}
		
		const int wb = w0 / binning;
		const int hb = h0 / binning;
		
		const long int tc = tss.size();
		
		BufferedImage<float> cat(wb,hb,tc);
		
		std::ofstream indexFile(outTag+"_indices.dat");
		
		for (long int t = 0; t < tc; t++)
		{
			const int tt = tss[t];
			indexFile << t << ' ' << tt << '\n';
		}
		
		indexFile.close();
		
		std::exception_ptr first_exc;
		std::atomic<bool> has_exc(false);
		#pragma omp parallel for num_threads(num_threads)
		for (long int t = 0; t < tc; t++)
		{
			if (has_exc.load(std::memory_order_relaxed))
				continue;
			try
			{
				const int tt = tss[t];

				#pragma omp critical(catalogue_tomos_cout)
				{
					std::cout << t << '/' << tc << " (" << tt << ')' << std::endl;
				}

				const std::string tsFn = tomoList.getTiltSeriesFilename(tt);
				BufferedImage<float> slice;
				int wt = 0, ht = 0, fc = 0;
				#pragma omp critical(catalogue_tomos_io)
				{
					if (use_single_slice && readTiltSeriesDims(tsFn, wt, ht, fc))
					{
						Image<float> sliceImg;
						sliceImg.read(tsFn, /*readdata=*/true, /*select_img=*/fc / 2, /*mapData=*/false, /*is_2D=*/true);
						slice.copyDataAndSizeFrom(sliceImg);
					}
					else
					{
						BufferedImage<float> ts;
						ts.read(tsFn);
						fc = ts.zdim;
						slice = NewStackHelper::extractSliceZ(ts, fc / 2);
					}
				}

				BufferedImage<float> sliceBinned = Resampling::downsampleFilt_2D_full(
						slice, wb, hb);

				NewStackHelper::insertSliceZ(sliceBinned, cat, t);
			}
			catch (...)
			{
				#pragma omp critical(catalogue_tomos_exc)
				{
					if (!first_exc)
						first_exc = std::current_exception();
				}
				has_exc.store(true, std::memory_order_relaxed);
			}
		}
		if (first_exc)
			std::rethrow_exception(first_exc);
		
		cat.write(outTag+"_catalogue.mrc");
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
