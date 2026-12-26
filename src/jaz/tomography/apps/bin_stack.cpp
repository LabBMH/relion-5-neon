#include <src/jaz/tomography/projection/projection.h>
#include <src/jaz/tomography/extraction.h>
#include <src/jaz/image/normalization.h>
#include <src/jaz/image/centering.h>
#include <src/jaz/image/filter.h>
#include <src/jaz/image/resampling.h>
#include <src/args.h>
#include <src/fftw.h>
#include <src/image.h>
#include <src/neon_env.h>
#include <src/jaz/gravis/t4Matrix.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <exception>

#include <omp.h>

using namespace gravis;

namespace
{
inline bool canStreamStackRead(const std::string& fn)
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

inline bool readStackHeaderDims(const std::string& fn, int& w, int& h, int& fc)
{
	if (!canStreamStackRead(fn))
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

BufferedImage<float> runStockBinStack(
		const std::string& stackFn,
		bool zeroDC,
		bool FourierCrop,
		double spacing,
		int n_threads)
{
	BufferedImage<float> stack;
	stack.read(stackFn);

	if (zeroDC) Normalization::zeroDC_stack(stack, n_threads);

	std::cout << "resampling image stack... " << std::endl;

	if (FourierCrop)
	{
		return Resampling::FourierCrop_fullStack(stack, spacing, n_threads, true);
	}
	else
	{
		return Resampling::downsampleFiltStack_2D_full(stack, spacing, n_threads);
	}
}
} // namespace


int main(int argc, char *argv[])
{
	try
	{
		IOParser parser;
		
		int n_threads = 1;
		
		double spacing;
		std::string stackFn, projFn, outStackFn, outProjFn;	
		bool zeroDC, FourierCrop;


		parser.setCommandLine(argc, argv);
		int gen_section = parser.addSection("General options");

		stackFn = parser.getOption("--i", "Tilt sequence image stack (e.g. *.st:mrc)");
		zeroDC = parser.checkOption("--0dc", "Zero the DC component of each frame");
		spacing = textToDouble(parser.getOption("--bin", "Binning (pixel spacing)", "8.0"));
		FourierCrop = parser.checkOption("--F", "Use Fourier cropping to downsample (warning: can produce an inexact aspect ratio)");
		n_threads = textToInteger(parser.getOption("--j", "Number of threads", "1"));
		outStackFn = parser.getOption("--o", "Output stack filename");

		if (parser.checkForErrors())
		{
			REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
		}

		n_threads = std::max(1, n_threads);
		relionInitCpuThreading(n_threads);

		// PERF-14: Streaming per-slice processing writes directly into compact binned stackAct,
		// avoiding full-stack full-resolution input & padded/Fourier RAM residency (~10x lower RSS).
		// RELION_TOMO_BIN_STACK_STREAM: 0=stock, 1=streaming (default), 2=streaming + live parity check.
		const int stream_mode = NEON_ENV_CACHED_MODE("RELION_TOMO_BIN_STACK_STREAM", 1, 2);

		int w0 = 0, h0 = 0, fc = 0;
		const bool can_stream = (stream_mode > 0) && readStackHeaderDims(stackFn, w0, h0, fc);

		BufferedImage<float> stackAct;

		if (can_stream)
		{
			int w_out = w0;
			int h_out = h0;
			if (spacing != 1.0)
			{
				w_out = static_cast<int>(w0 / spacing);
				h_out = static_cast<int>(h0 / spacing);
				w_out -= w_out % 2;
				h_out -= h_out % 2;
			}

			std::cout << "resampling image stack... " << std::endl;

			stackAct.resize(static_cast<size_t>(w_out), static_cast<size_t>(h_out), static_cast<size_t>(fc));

			const double wavelengthPx = 2.0 * spacing;
			const double filterEdgeWidthPx = 10.0;
			const int eff_threads = std::min(n_threads, fc);

			std::exception_ptr first_exc;
			std::atomic<bool> has_exc(false);
			#pragma omp parallel for num_threads(eff_threads) schedule(static)
			for (int f = 0; f < fc; f++)
			{
				if (has_exc.load(std::memory_order_relaxed))
					continue;
				try
				{
					BufferedImage<float> slice;
					#pragma omp critical(bin_stack_slice_io)
					{
						Image<float> img;
						img.read(stackFn, /*readdata=*/true, /*select_img=*/f, /*mapData=*/false, /*is_2D=*/true);
						slice.copyDataAndSizeFrom(img);
					}

					if (zeroDC)
					{
						const size_t sw = slice.xdim;
						const size_t sh = slice.ydim;
						double sum = 0.0;
						for (size_t y = 0; y < sh; y++)
						for (size_t x = 0; x < sw; x++)
						{
							sum += slice(x, y);
						}
						const double mean = sum / static_cast<double>(sw * sh);
						for (size_t y = 0; y < sh; y++)
						for (size_t x = 0; x < sw; x++)
						{
							slice(x, y) -= mean;
						}
					}

					if (spacing == 1.0)
					{
						NewStackHelper::insertSliceZ(slice, stackAct, f);
					}
					else if (FourierCrop)
					{
						BufferedImage<float> sliceBinned = Resampling::FourierCrop_fullStack(slice, spacing, 1, true);
						NewStackHelper::insertSliceZ(sliceBinned, stackAct, f);
					}
					else
					{
						BufferedImage<float> sliceFilt = ImageFilter::lowpass2D(slice, 0, wavelengthPx, filterEdgeWidthPx, true);
						BufferedImage<float> sliceBinned = Resampling::subsample_2D_full(sliceFilt, w_out, h_out, spacing);
						NewStackHelper::insertSliceZ(sliceBinned, stackAct, f);
					}
				}
				catch (...)
				{
					#pragma omp critical(bin_stack_exc)
					{
						if (!first_exc)
							first_exc = std::current_exception();
					}
					has_exc.store(true, std::memory_order_relaxed);
				}
			}
			if (first_exc)
				std::rethrow_exception(first_exc);

			if (stream_mode == 2)
			{
				BufferedImage<float> stockRef = runStockBinStack(stackFn, zeroDC, FourierCrop, spacing, n_threads);
				if (stockRef.xdim != stackAct.xdim || stockRef.ydim != stackAct.ydim || stockRef.zdim != stackAct.zdim)
				{
					REPORT_ERROR("RELION_TOMO_BIN_STACK_STREAM=2 self-check dimension mismatch");
				}
				double max_abs_diff = 0.0;
				const size_t total = stockRef.xdim * stockRef.ydim * stockRef.zdim;
				for (size_t i = 0; i < total; i++)
				{
					const double d = std::fabs(static_cast<double>(stackAct[i]) - static_cast<double>(stockRef[i]));
					if (!std::isfinite(d) || d > max_abs_diff) max_abs_diff = d;
				}
				const bool pass = std::isfinite(max_abs_diff) && (max_abs_diff <= 1e-6);
				std::fprintf(stderr, "[RELION_TOMO_BIN_STACK_STREAM=2] %s (max_abs_diff=%.3e)\n",
				             pass ? "PASS" : "FAIL", max_abs_diff);
				if (!pass)
				{
					REPORT_ERROR("RELION_TOMO_BIN_STACK_STREAM=2 self-check failed: max_abs_diff > 1e-6");
				}
			}
		}
		else
		{
			stackAct = runStockBinStack(stackFn, zeroDC, FourierCrop, spacing, n_threads);
		}
		
		stackAct.write(outStackFn);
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
