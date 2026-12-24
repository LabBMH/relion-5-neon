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
 * This complete copyright notice must be included in any revised version of the
 * source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/

#include <algorithm>
#include <string>
#include <vector>
#include <src/image.h>
#include <src/funcs.h>
#include <src/ctf.h>
#include <src/fftw.h>
#include <src/args.h>
#include <src/error.h>
#include <src/mask.h>
#include <src/time.h>
#include <src/helix.h>
#include <src/neon_env.h>
#ifdef _CUDA_ENABLED
#include <src/acc/cuda/cuda_reconstruct.h>
#include <src/acc/cuda/cuda_mask_create.h>
#endif

class mask_create_parameters
{
	public:
	FileName fn_apply_in, fn_mask, fn_apply_out, fn_thr, fn_omask, fn_and, fn_or, fn_andnot, fn_ornot;
	RFLOAT ini_threshold, extend_ini_mask, width_soft_edge, lowpass, angpix, helical_z_percentage;
	RFLOAT inner_radius, outer_radius, center_x, center_y, center_z;
	bool do_invert, do_helix, do_denovo, do_gpu;
	std::string gpu_ids;
	int n_threads, box_size, free_gpu_memory_mb;
	IOParser parser;

	void usage()
	{
		parser.writeUsage(std::cerr);
	}

	void read(int argc, char **argv)
	{

		parser.setCommandLine(argc, argv);

		int create_section = parser.addSection("Mask creation options");
		fn_thr = parser.getOption("--i", "Input map to use for thresholding to generate initial binary mask","");
		fn_omask = parser.getOption("--o", "Output mask","mask.mrc");

		fn_and = parser.getOption("--and", "Pixels in the initial mask will be one if the input AND this map are above the --ini_threshold value","");
		fn_or = parser.getOption("--or", "Pixels in the initial mask will be one if the input OR this map are above the --ini_threshold value","");
		fn_andnot = parser.getOption("--and_not", "Pixels in the initial mask will be one if the input is above the --ini_threshold AND this map is below it","");
		fn_ornot = parser.getOption("--or_not", "Pixels in the initial mask will be one if the input is above the --ini_threshold OR this map is below it","");
		ini_threshold  = textToFloat(parser.getOption("--ini_threshold", "Initial threshold for binarization","0.01"));
		extend_ini_mask = textToFloat(parser.getOption("--extend_inimask", "Extend initial binary mask this number of pixels","0"));
		width_soft_edge  = textToFloat(parser.getOption("--width_soft_edge", "Width (in pixels) of the additional soft edge on the binary mask", "0"));
		do_invert = parser.checkOption("--invert", "Invert the final mask");
		do_helix = parser.checkOption("--helix", "Generate a mask for 3D helix");
		lowpass = textToFloat(parser.getOption("--lowpass", "Lowpass filter (in Angstroms) for the input map, prior to binarization (default is none)", "-1"));
		angpix = textToFloat(parser.getOption("--angpix", "Pixel size (in Angstroms) for the lowpass filter", "-1"));
		helical_z_percentage = textToFloat(parser.getOption("--z_percentage", "This box length along the center of Z axis contains good information of the helix", "0.3"));
		n_threads = textToInteger(parser.getOption("--j", "Number of threads", "1"));
		do_gpu = parser.checkOption("--gpu", "Use GPU acceleration (opt-in; exact FP64)");
		gpu_ids = parser.getOption("--gpu", "Device ids to use (e.g. \"0\")", "default");
		if (gpu_ids.rfind("--", 0) == 0)
			gpu_ids = "default";
		free_gpu_memory_mb = textToInteger(parser.getOption("--free_gpu_memory", "Minimum free GPU memory in MB to leave untouched", "0"));

		int denovo_section = parser.addSection("De novo mask creation");
		do_denovo = parser.checkOption("--denovo", "Create a mask de novo");
		box_size = textToInteger(parser.getOption("--box_size", "The box size of the mask in pixels", "-1"));
		inner_radius = textToFloat(parser.getOption("--inner_radius", "Inner radius of the masked region in pixels", "0"));
		outer_radius = textToFloat(parser.getOption("--outer_radius", "Outer radius of the mask region in pixels", "99999"));
		center_x = textToFloat(parser.getOption("--center_x", "X coordinate of the center of the mask in pixels", "0"));
		center_y = textToFloat(parser.getOption("--center_y", "Y coordinate of the center of the mask in pixels", "0"));
		center_z = textToFloat(parser.getOption("--center_z", "Z coordinate of the center of the mask in pixels", "0"));

		// Check for errors in the command-line option
		if (parser.checkForErrors())
			REPORT_ERROR("Errors encountered on the command line, exiting...");

		if (fn_thr == "" && fn_apply_in == "" && !do_denovo)
			REPORT_ERROR("Either provide --i to apply a mask, OR --create_from or --denovo to create a new mask");

		if (do_denovo && box_size < 0)
			REPORT_ERROR("For de novo mask creation, please specify the box size in --box_size");

		n_threads = std::max(1, n_threads);
		relionInitCpuThreading(n_threads);
		free_gpu_memory_mb = std::max(0, free_gpu_memory_mb);

		if (do_gpu && neon_env::disableFlag("RELION_NO_GPU_MASK"))
		{
			if (neon_env::stockParity())
				std::cout << " + RELION_STOCK_PARITY=1: running mask creation on CPU." << std::endl;
			else
				std::cout << " + RELION_NO_GPU_MASK is set: running mask creation on CPU." << std::endl;
			do_gpu = false;
		}

#ifndef _CUDA_ENABLED
		if (do_gpu)
		{
			std::cerr << "WARNING: Relion was compiled without CUDA - ignoring --gpu and running on CPU." << std::endl;
			do_gpu = false;
		}
#endif
	}


	void run()
	{
		Image<RFLOAT> Iout;

		bool use_gpu = false;
		int gpu_dev_id = 0;
#ifdef _CUDA_ENABLED
		// Strictly opt-in: execute ZERO CUDA API calls unless --gpu was explicitly passed
		if (do_gpu)
		{
			std::vector<int> gpu_devs;
			if (cudaResolveGpuDevices(gpu_ids, gpu_devs) && !gpu_devs.empty())
			{
				use_gpu = true;
				gpu_dev_id = gpu_devs[0];
			}
			else
			{
				std::cerr << "WARNING: No valid CUDA device resolved for --gpu \"" << gpu_ids
				          << "\"; falling back to CPU." << std::endl;
			}
		}
#endif

		bool invert_done_on_gpu = false;

		if (do_denovo)
		{
			makeMaskFromScratch(Iout, use_gpu, gpu_dev_id, invert_done_on_gpu);
			if (angpix < 0)
			{
				std::cerr << "WARNING: The pixel size was not specified. 1.00 is set to the output mask." << std::endl;
				angpix = 1.0;
			}
		}
		else
		{
			makeMaskFromFile(Iout, use_gpu, gpu_dev_id, invert_done_on_gpu);
		}

		if (do_invert && !invert_done_on_gpu)
		{
			const long int ntot = NZYXSIZE(Iout());
			RFLOAT *out_ptr = MULTIDIM_ARRAY(Iout());
			#pragma omp parallel for schedule(static) if(n_threads > 1 && ntot >= 262144)
			for (long int n = 0; n < ntot; n++)
			{
				out_ptr[n] = 1. - out_ptr[n];
			}
		}

		// Set header and write outmap map
		Iout.setStatisticsInHeader();
		Iout.setSamplingRateInHeader(angpix, angpix);
		Iout.write(fn_omask);
		std::cout << " Done creating mask! Written out: " << fn_omask << std::endl;
	}

	void makeMaskFromScratch(Image<RFLOAT> &Iout, bool use_gpu, int gpu_dev_id, bool &invert_done_on_gpu)
	{
		Iout().reshape(box_size, box_size, box_size);

#ifdef _CUDA_ENABLED
		if (use_gpu && box_size > 0)
		{
			const size_t min_free_bytes = static_cast<size_t>(free_gpu_memory_mb) * 1024ULL * 1024ULL;
			if (cudaMaskCreateDenovo3D(
					MULTIDIM_ARRAY(Iout()),
					box_size,
					static_cast<double>(inner_radius),
					static_cast<double>(outer_radius),
					static_cast<double>(width_soft_edge),
					static_cast<double>(center_x),
					static_cast<double>(center_y),
					static_cast<double>(center_z),
					do_invert,
					gpu_dev_id,
					min_free_bytes))
			{
				Iout().setXmippOrigin();
				invert_done_on_gpu = do_invert;
				return;
			}
			std::cerr << " + NOTE: GPU de novo mask creation unavailable; falling back to CPU." << std::endl;
		}
#endif
		(void)use_gpu;
		(void)gpu_dev_id;
		(void)invert_done_on_gpu;

		raisedCrownMask(Iout(), inner_radius, outer_radius, width_soft_edge, center_x, center_y, center_z);
	}

	void applyBooleanOpCpu(MultidimArray<RFLOAT> &vol, const MultidimArray<RFLOAT> &ip, int bool_op) const
	{
		const long int ntot = NZYXSIZE(ip);
		RFLOAT *out_ptr = MULTIDIM_ARRAY(vol);
		const RFLOAT *ip_ptr = MULTIDIM_ARRAY(ip);
		const RFLOAT thr = ini_threshold;
		const RFLOAT val_hi = thr + 1.;
		const RFLOAT val_lo = thr - 1.;

		if (bool_op == 1) // --and
		{
			#pragma omp parallel for schedule(static) if(n_threads > 1 && ntot >= 262144)
			for (long int n = 0; n < ntot; n++)
			{
				if (ip_ptr[n] > thr && out_ptr[n] > thr)
					out_ptr[n] = val_hi;
				else
					out_ptr[n] = val_lo;
			}
		}
		else if (bool_op == 2) // --or
		{
			#pragma omp parallel for schedule(static) if(n_threads > 1 && ntot >= 262144)
			for (long int n = 0; n < ntot; n++)
			{
				if (ip_ptr[n] > thr || out_ptr[n] > thr)
					out_ptr[n] = val_hi;
				else
					out_ptr[n] = val_lo;
			}
		}
		else if (bool_op == 3) // --and_not
		{
			#pragma omp parallel for schedule(static) if(n_threads > 1 && ntot >= 262144)
			for (long int n = 0; n < ntot; n++)
			{
				if (out_ptr[n] > thr && ip_ptr[n] < thr)
					out_ptr[n] = val_hi;
				else
					out_ptr[n] = val_lo;
			}
		}
		else if (bool_op == 4) // --or_not
		{
			#pragma omp parallel for schedule(static) if(n_threads > 1 && ntot >= 262144)
			for (long int n = 0; n < ntot; n++)
			{
				if (out_ptr[n] > thr || ip_ptr[n] < thr)
					out_ptr[n] = val_hi;
				else
					out_ptr[n] = val_lo;
			}
		}
	}

	void makeMaskFromFile(Image<RFLOAT> &Iout, bool use_gpu, int gpu_dev_id, bool &invert_done_on_gpu)
	{
		Image<RFLOAT> Ip;
		std::cout << " Creating a mask ..." << std::endl;
		Iout.read(fn_thr);

		if (angpix < 0)
		{
			angpix = Iout.samplingRateX();
			std::cerr << "WARNING: The pixel size (--angpix) was not specified." << std::endl;
			std::cerr << "         The value in the input image header (= " << angpix << ") is used instead." << std::endl;
		}

		// Reset header so input EMDL_IMAGE_DATATYPE / 2D SAMPLINGRATE_Z / origin do not pollute output mask
		Iout.MDMainHeader.clear();
		Iout.MDMainHeader.addObject();

		int bool_op = 0;
		FileName fn_bool;
		std::string bool_err_msg;
		if (fn_and != "")
		{
			bool_op = 1;
			fn_bool = fn_and;
			bool_err_msg = "ERROR: --i and --and maps are different shapes!";
		}
		else if (fn_or != "")
		{
			bool_op = 2;
			fn_bool = fn_or;
			bool_err_msg = "ERROR: --i and --or maps are different shapes!";
		}
		else if (fn_andnot != "")
		{
			bool_op = 3;
			fn_bool = fn_andnot;
			bool_err_msg = "ERROR: --i and --and_not maps are different shapes!";
		}
		else if (fn_ornot != "")
		{
			bool_op = 4;
			fn_bool = fn_ornot;
			bool_err_msg = "ERROR: --i and --or_not maps are different shapes!";
		}

		bool bool_loaded = false;
		bool bool_applied = false;
		auto loadAndVerifyBoolMap = [&]()
		{
			if (bool_op != 0 && !bool_loaded)
			{
				Ip.read(fn_bool);
				Ip().setXmippOrigin();
				Iout().setXmippOrigin();
				if (!Ip().sameShape(Iout()))
					REPORT_ERROR(bool_err_msg);
				bool_loaded = true;
			}
		};

#ifdef _CUDA_ENABLED
		// Strictly opt-in exact-FP64 GPU 3D pipeline (zero CUDA calls if !use_gpu)
		if (use_gpu && NSIZE(Iout()) == 1 && ZSIZE(Iout()) > 1 &&
			(lowpass <= 0. || XSIZE(Iout()) == YSIZE(Iout())))
		{
			// If no lowpass, apply boolean op on CPU first and free Ip before GPU to minimize peak host RAM
			if (bool_op != 0 && lowpass <= 0.)
			{
				loadAndVerifyBoolMap();
				applyBooleanOpCpu(Iout(), Ip(), bool_op);
				Ip.clear();
				bool_applied = true;
			}
			else if (bool_op != 0)
			{
				// With lowpass > 0, load & verify Ip so GPU performs lowpass -> boolean op without host round-trip
				loadAndVerifyBoolMap();
			}

			CudaMaskCreateConfig cfg;
			cfg.Z = static_cast<int>(ZSIZE(Iout()));
			cfg.Y = static_cast<int>(YSIZE(Iout()));
			cfg.X = static_cast<int>(XSIZE(Iout()));
			cfg.lowpass = static_cast<double>(lowpass);
			cfg.angpix = static_cast<double>(angpix);
			cfg.filter_edge_width = 2;
			cfg.bool_op = (bool_op != 0 && !bool_applied) ? bool_op : CUDA_MASK_BOOL_NONE;
			cfg.ini_threshold = static_cast<double>(ini_threshold);
			cfg.extend_ini_mask = static_cast<double>(extend_ini_mask);
			cfg.width_soft_edge = static_cast<double>(width_soft_edge);
			cfg.do_helix = do_helix;
			cfg.helical_z_percentage = static_cast<double>(helical_z_percentage);
			cfg.do_invert = do_invert;
			cfg.gpu_dev_id = gpu_dev_id;
			cfg.min_free_bytes = static_cast<size_t>(free_gpu_memory_mb) * 1024ULL * 1024ULL;

			const RFLOAT *h_bool_ptr = (cfg.bool_op != CUDA_MASK_BOOL_NONE) ? MULTIDIM_ARRAY(Ip()) : NULL;
			if (cudaMaskCreateFromVolume3D(MULTIDIM_ARRAY(Iout()), h_bool_ptr, cfg))
			{
				if (bool_loaded)
					Ip.clear();
				Iout().setXmippOrigin();
				if (extend_ini_mask > 0. || extend_ini_mask < 0.)
				{
					if (extend_ini_mask > 0.)
						std::cout << "== Extending initial binary mask ..." << std::endl;
					else
						std::cout << "== Shrinking initial binary mask ..." << std::endl;
					init_progress_bar(100);
					progress_bar(100);
				}
				if (width_soft_edge > 0.)
				{
					std::cout << "== Making a soft edge on the extended mask ..." << std::endl;
					init_progress_bar(100);
					progress_bar(100);
				}
				invert_done_on_gpu = do_invert;
				return;
			}
			std::cerr << " + NOTE: GPU mask creation unavailable; falling back to CPU." << std::endl;
		}
		else if (use_gpu)
		{
			std::cout << " + NOTE: GPU mask creation requires a single 3D volume (and square XY when --lowpass > 0); running on CPU." << std::endl;
		}
#endif
		(void)use_gpu;
		(void)gpu_dev_id;
		(void)invert_done_on_gpu;

		if (lowpass > 0)
		{
			lowPassFilterMap(Iout(), lowpass, angpix);
		}

		Iout().setXmippOrigin();

		if (bool_op != 0 && !bool_applied)
		{
			loadAndVerifyBoolMap();
			applyBooleanOpCpu(Iout(), Ip(), bool_op);
			Ip.clear();
		}

		autoMask(Iout(), Iout(), ini_threshold, extend_ini_mask, width_soft_edge, true, n_threads); // true sets verbosity

		if (do_helix)
		{
			cutZCentralPartOfSoftMask(Iout(), helical_z_percentage, width_soft_edge);
		}
	}
};


int main(int argc, char *argv[])
{
	mask_create_parameters prm;

	try
	{
		prm.read(argc, argv);
		prm.run();
	}
	catch (RelionError XE)
	{
		std::cerr << XE;
		//prm.usage();
		return RELION_EXIT_FAILURE;
	}
	return RELION_EXIT_SUCCESS;
}


