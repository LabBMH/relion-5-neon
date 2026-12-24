/***************************************************************************
 *
 * Authors: "Jasenko Zivanov & Sjors H.W. Scheres"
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

#include "motion_refiner.h"
#include "src/neon_env.h"

#include <src/mpi.h>
#include <src/jaz/optimization/lbfgs.h>
#include <src/jaz/single_particle/image_log.h>
#include <src/jaz/single_particle/slice_helper.h>
#include <src/jaz/single_particle/spectral_helper.h>
#include <src/jaz/single_particle/img_proc/filter_helper.h>
#include <src/jaz/single_particle/complex_io.h>
#include <src/jaz/single_particle/fftw_helper.h>
#include <src/jaz/single_particle/refinement_helper.h>
#include <src/jaz/single_particle/stack_helper.h>
#include <src/jaz/single_particle/damage_helper.h>
#include <src/jaz/single_particle/fsc_helper.h>
#include <src/jaz/single_particle/img_proc/image_op.h>
#include <src/jaz/single_particle/parallel_ft.h>

#ifdef _CUDA_ENABLED
#include <src/acc/cuda/cuda_reconstruct.h>
#endif

#include "gp_motion_fit.h"
#include "motion_helper.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

using namespace gravis;

namespace
{
inline bool isMotionRefinerMpiActive()
{
	int inited = 0, finalized = 0;
	MPI_Initialized(&inited);
	if (inited) MPI_Finalized(&finalized);
	return (inited && !finalized);
}

inline bool isNoGpuMotionEnvSet()
{
	return neon_env::disableFlag("RELION_NO_GPU_MOTION");
}
} // anonymous namespace

MotionRefiner::MotionRefiner()
:	motionParamEstimator(),
	motionEstimator(),
	frameRecombiner(),
	mpi_rank(0),
	mpi_size(1),
	do_gpu(false),
	gpu_ids("default"),
	gpu_dev_id(-1),
	min_free_gpu_bytes(0),
	nothingToDo(false)
{
}

void MotionRefiner::read(int argc, char **argv)
{
	IOParser parser;
	parser.setCommandLine(argc, argv);
	
	parser.addSection("General options");
	// TODO: fn_opt = parser.getOption("--opt", "optimiser STAR file from a previous 3D auto-refinement");
	
	starFn = parser.getOption("--i", "Input STAR file");
	outPath = parser.getOption("--o", "Output directory, e.g. MotionFit/job041/");
	
	reference.read(parser, argc, argv);
	
	micrographHandler.firstFrame = textToInteger(parser.getOption("--first_frame", "First move frame to process", "1")) - 1;
	micrographHandler.lastFrame = textToInteger(parser.getOption("--last_frame", "Last movie frame to process (default is all)", "-1")) - 1;
	only_do_unfinished = parser.checkOption("--only_do_unfinished", "Skip those steps for which output files already exist.");
	verb = textToInteger(parser.getOption("--verb", "Verbosity", "1"));
	
	motionEstimator.read(parser, argc, argv);
	motionParamEstimator.read(parser, argc, argv);
	frameRecombiner.read(parser, argc, argv);
	
	parser.addSection("Computational options");
	
	nr_omp_threads = textToInteger(parser.getOption("--j", "Number of (OMP) threads", "1"));
	if (nr_omp_threads < 1) nr_omp_threads = 1;
	particlesForFcc = textToInteger(parser.getOption("--B_parts", "Number of particles used for B-factor estimation (negative means all)", "-1"));
	minMG = textToInteger(parser.getOption("--min_MG", "First micrograph index", "0"));
	maxMG = textToInteger(parser.getOption("--max_MG", "Last micrograph index (default is to process all)", "-1"));
	
	micrographHandler.saveMem = parser.checkOption("--sbs", "Load movies slice-by-slice to save memory (slower)");

	do_gpu = parser.checkOption("--gpu",
		"Use available GPU resources for exact-FP64 Bayesian polishing (optional device ids: \"\", \"0\", \"0:1\")");
	gpu_ids = parser.getOption("--gpu",
		"Device ids for GPU acceleration (e.g. \"\", \"0\", \"0:1\")", "default");
	double raw_free_gpu_mb = textToDouble(parser.getOption("--free_gpu_memory",
		"GPU device memory (in Mb) to leave free after allocation.", "0"));
	if (!std::isfinite(raw_free_gpu_mb) || raw_free_gpu_mb < 0.0 || raw_free_gpu_mb > 1e12)
	{
		REPORT_ERROR("Invalid --free_gpu_memory value.");
	}
	min_free_gpu_bytes = static_cast<size_t>(raw_free_gpu_mb * 1024.0 * 1024.0);
	
	parser.addSection("Expert options");
	
	findShortestMovie = parser.checkOption("--find_shortest", "Load only as many frames as are present in all movies.");
	debug = parser.checkOption("--debug", "Write debugging data");
	
	micrographHandler.corrMicFn = parser.getOption("--corr_mic", "List of uncorrected micrographs (e.g. corrected_micrographs.star)");
	micrographHandler.movie_angpix = textToDouble(parser.getOption("--mps", "Pixel size of input movies (Angst/pix)", "-1"));
	micrographHandler.coords_angpix = textToDouble(parser.getOption("--cps", "Pixel size of particle coordinates in star-file (Angst/pix)", "-1"));
	micrographHandler.hotCutoff = textToDouble(parser.getOption("--hot", "Clip hot pixels to this max. value (-1 = off, TIFF only)", "-1"));
	micrographHandler.debug = parser.checkOption("--debug_mov", "Write debugging data for movie loading");
	
	movie_toReplace = parser.getOption("--mov_toReplace", "Replace this string in micrograph names...", "");
	movie_replaceBy = parser.getOption("--mov_replaceBy", "..by this one", "");

	micrographHandler.eer_upsampling = textToInteger(parser.getOption("--eer_upsampling", "EER upsampling (1 = physical or 2 = 2x super-resolution)", "-1"));
	micrographHandler.eer_grouping = textToInteger(parser.getOption("--eer_grouping", "EER grouping", "-1"));

	if (micrographHandler.eer_upsampling > 0 || micrographHandler.eer_grouping > 0)
	{
		// TODO: TAKANORI: Support changing EER upsampling and EER grouping in Polish.
		// Change in upsampling needs changes in ImageX/Y, Binning, OriginalPixelSize, ShiftX/Y, HotpixelX/Y (but not coeffs)
		// Change in grouping needs changes in ImageZ, DoseRate and interpolation of ShiftX/Y and scaling of MotionModelCoeffs
		std::cerr << "At the moment, Polishing does not support changing --eer_upsampling and --eer_grouping from the values used in MotionCorr job.\n";
		std::cerr << "You need to manually modify trajectory STAR files for it." << std::endl;
	}
	
	// Check for errors in the command-line option
	if (parser.checkForErrors())
	{
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
	}
	
	if (argc == 1) parser.writeUsage(std::cerr);
}

void MotionRefiner::init()
{
	relionInitCpuThreading(nr_omp_threads);
	EERRenderer::silenceTIFFWarnings();
	nothingToDo = false;

	// Strictly opt-in --gpu resolution: check RELION_NO_GPU_MOTION BEFORE any CUDA call!
	gpu_dev_id = -1;
	if (do_gpu && isNoGpuMotionEnvSet())
	{
		if (verb > 0)
		{
			if (neon_env::stockParity())
				std::cout << " + RELION_STOCK_PARITY=1: running Polish on CPU." << std::endl;
			else
				std::cout << " + RELION_NO_GPU_MOTION is set - running on CPU." << std::endl;
		}
		do_gpu = false;
	}
#ifdef _CUDA_ENABLED
	if (do_gpu)
	{
		std::vector<int> resolved_devs;
		if (cudaResolveGpuDevices(gpu_ids, resolved_devs) && !resolved_devs.empty())
		{
			gpu_dev_id = resolved_devs[static_cast<size_t>(mpi_rank) % resolved_devs.size()];
			if (verb > 0)
			{
				std::cout << " + Using opt-in GPU acceleration (--gpu " << gpu_ids
				          << "), rank " << mpi_rank << " assigned CUDA device " << gpu_dev_id << std::endl;
			}
		}
		else
		{
			if (verb > 0)
				std::cerr << "+ WARNING: Could not resolve CUDA GPU device(s) for --gpu '" << gpu_ids
				          << "' - falling back to CPU." << std::endl;
			do_gpu = false;
			gpu_dev_id = -1;
		}
	}
#else
	if (do_gpu)
	{
		if (verb > 0)
			std::cerr << "+ WARNING: --gpu requested, but RELION was compiled without CUDA - running on CPU." << std::endl;
		do_gpu = false;
		gpu_dev_id = -1;
	}
#endif

	if (outPath[outPath.length()-1] != '/')
	{
		outPath += "/";
	}
	
	if (verb > 0) std::cout << " + Reading " << starFn << "..." << std::endl;
	
	mdt0.read(starFn);	
	
	ObservationModel::loadSafely(starFn, obsModel, mdt0);
	
	//@CHECK
	if (!ObservationModel::containsAllColumnsNeededForPrediction(mdt0))
	{
		REPORT_ERROR_STR(starFn << " does not contain all of the required columns ("
			<< "rlnOriginX, rlnOriginY, rlnAngleRot, rlnAngleTilt, rlnAnglePsi and rlnRandomSubset)");
	}
	
	adaptMovieNames();
	
	allMdts = StackHelper::splitByMicrographName(mdt0);

	if (minMG >= allMdts.size())
	{
		std::stringstream sts0, sts1;
		sts0 << minMG;
		sts1 << allMdts.size();
		
		REPORT_ERROR("ERROR: Cannot start with micrograph "+sts0.str()
					 +" (--min_MG); only "+sts1.str()+" micrographs defined in "+starFn+".");
	}
	
	if (minMG < 0)
	{
		minMG = 0;
	}
	
	// Only work on a user-specified subset of the micrographs
	if (maxMG < 0 || maxMG >= allMdts.size())
	{
		maxMG = allMdts.size()-1;
	}
	
	if (minMG > 0 || maxMG < allMdts.size()-1)
	{
		if (verb > 0)
		{
			std::cout << "   - Will only process micrographs in range: ["
					  << minMG << "-" << maxMG << "]"  << std::endl;
		}
		
		chosenMdts.clear();
		
		for (long int g = minMG; g <= maxMG; g++)
		{
			chosenMdts.push_back(allMdts[g]);
		}
	}
	else
	{
		chosenMdts = allMdts;
	}
	
	const bool use_mpi = (mpi_size > 1 && isMotionRefinerMpiActive());

	// Single-pass "general"-block scan on rank 0 + MPI_Bcast (eliminates N_ranks x 2 x N_mg STAR storm)
	std::vector<int> kept_frame_counts;
	std::vector<std::string> kept_movie_fns;
	{
		std::string metaFn = "";
		double fractDose = 0.0;
		int fc0 = 0;

		micrographHandler.init(
			chosenMdts, verb, nr_omp_threads,
			fc0, fractDose, metaFn);

		const int mc_init = static_cast<int>(chosenMdts.size());
		std::vector<int> raw_frame_counts(mc_init, -1);
		std::vector<std::string> raw_movie_fns;

		if (mpi_rank == 0)
		{
			micrographHandler.scanMicrographsFast(chosenMdts, raw_frame_counts, raw_movie_fns, nr_omp_threads);
		}
		if (use_mpi && mc_init > 0)
		{
			MPI_Bcast(raw_frame_counts.data(), mc_init, MPI_INT, 0, MPI_COMM_WORLD);
		}

		std::vector<MetaDataTable> good_mdts;
		std::vector<std::string> missing_names;
		good_mdts.reserve(mc_init);
		kept_frame_counts.reserve(mc_init);
		if (mpi_rank == 0) kept_movie_fns.reserve(mc_init);

		for (int m = 0; m < mc_init; m++)
		{
			if (raw_frame_counts[m] == -2)
			{
				std::string badMeta = micrographHandler.getMicrographMetadataFilename(chosenMdts[m], false);
				REPORT_ERROR("MicrographModel::read: insufficient general information in " + badMeta);
			}
			if (raw_frame_counts[m] >= 0)
			{
				good_mdts.push_back(std::move(chosenMdts[m]));
				kept_frame_counts.push_back(raw_frame_counts[m]);
				if (mpi_rank == 0)
					kept_movie_fns.push_back(raw_movie_fns[m]);
			}
			else if (verb > 0)
			{
				FileName fn_movie;
				chosenMdts[m].getValueToString(EMDL_MICROGRAPH_NAME, fn_movie, 0);
				missing_names.push_back(fn_movie);
			}
		}

		if (verb > 0 && !missing_names.empty())
		{
			if (missing_names.size() == 1)
				std::cerr << " - The movie for the following micrograph is missing:\n";
			else
				std::cerr << " - Movies for the following micrographs are missing:\n";
			for (size_t i = 0; i < missing_names.size(); i++)
				std::cerr << "       " << missing_names[i] << "\n";
		}

		chosenMdts = std::move(good_mdts);

		if (!findShortestMovie)
		{
			if (micrographHandler.lastFrame < 0)
			{
				fc = fc0 - micrographHandler.firstFrame;
				micrographHandler.lastFrame = fc0 - 1;
			}
			else
			{
				fc = micrographHandler.lastFrame - micrographHandler.firstFrame + 1;
			}
		}

		motionEstimator.proposeDosePerFrame(fractDose, metaFn, verb);
	}

	if (findShortestMovie)
	{
		int fcmin = std::numeric_limits<int>::max();
		for (size_t m = 0; m < kept_frame_counts.size(); m++)
		{
			if (kept_frame_counts[m] < fcmin) fcmin = kept_frame_counts[m];
		}

		if (micrographHandler.lastFrame >= fcmin)
		{
			if (verb > 0)
			{
				std::cout << " - Warning: some movies contain only " << fcmin
				          << " frames. Unable to load frames " << (fcmin+1)
				          << ".." << (micrographHandler.lastFrame+1) << " ( = --last_frame).\n";
			}
		}
		else if (verb > 0)
		{
			std::cout << " + Max. frame number available in all movies: " << fcmin << "\n";
		}

		if (micrographHandler.lastFrame < 0 || micrographHandler.lastFrame > fcmin - 1)
		{
			micrographHandler.lastFrame = fcmin - 1;
		}
		fc = micrographHandler.lastFrame - micrographHandler.firstFrame + 1;
	}
	else
	{
		const int req_fc = micrographHandler.lastFrame + 1;
		std::vector<MetaDataTable> long_mdts;
		std::vector<std::string> short_names;
		long_mdts.reserve(chosenMdts.size());

		for (size_t m = 0; m < chosenMdts.size(); m++)
		{
			if (kept_frame_counts[m] < req_fc)
			{
				if (verb > 0)
				{
					short_names.push_back((mpi_rank == 0 && m < kept_movie_fns.size() && !kept_movie_fns[m].empty())
						? kept_movie_fns[m] : micrographHandler.getMovieFilename(chosenMdts[m]));
				}
			}
			else
			{
				long_mdts.push_back(std::move(chosenMdts[m]));
			}
		}

		if (long_mdts.empty())
		{
			REPORT_ERROR_STR("ERROR: Not a single movie contains the requested number of frames ("
			                 << req_fc << ")");
		}

		if (verb > 0 && !short_names.empty())
		{
			if (short_names.size() == 1)
			{
				std::cerr << " - The following micrograph does not contain "
				          << req_fc << " frames. Particles in it will be ignored:\n";
			}
			else
			{
				std::cerr << " - The following micrographs do not contain "
				          << req_fc << " frames. Particles in them will be ignored:\n";
			}
			for (size_t i = 0; i < short_names.size(); i++)
			{
				std::cerr << "       " << short_names[i] << "\n";
			}
		}

		chosenMdts = std::move(long_mdts);
	}

	// Single rank-0 --only_do_unfinished + shiny.star stat scan -> MPI_Bcast (zero race, zero N_ranks stat storm!)
	const int mc_chosen = static_cast<int>(chosenMdts.size());
	unsigned char shiny_star_exists = 0;
	if (only_do_unfinished)
	{
		std::vector<unsigned char> m_unf(mc_chosen, 1);
		std::vector<unsigned char> r_unf(mc_chosen, 1);

		if (mpi_rank == 0)
		{
			const std::string suf = frameRecombiner.getOutputSuffix();
			const int nt_stat = std::min(4, std::max(1, nr_omp_threads));

			#pragma omp parallel for schedule(dynamic, 32) num_threads(nt_stat) if(nt_stat > 1 && mc_chosen >= 32)
			for (int g = 0; g < mc_chosen; g++)
			{
				const std::string fn_root = getOutputFileNameRoot(outPath, chosenMdts[g]);
				const bool mot_done = exists(fn_root + "_tracks.star")
				                   && exists(fn_root + "_FCC_cc.mrc")
				                   && exists(fn_root + "_FCC_w0.mrc")
				                   && exists(fn_root + "_FCC_w1.mrc");
				const bool rec_done = exists(fn_root + "_shiny" + suf + ".mrcs")
				                   && exists(fn_root + "_shiny" + suf + ".star");
				m_unf[g] = mot_done ? 0 : 1;
				r_unf[g] = rec_done ? 0 : 1;
			}
			shiny_star_exists = exists(outPath + "shiny" + suf + ".star") ? 1 : 0;
		}

		if (use_mpi)
		{
			if (mc_chosen > 0)
			{
				MPI_Bcast(m_unf.data(), mc_chosen, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
				MPI_Bcast(r_unf.data(), mc_chosen, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
			}
			MPI_Bcast(&shiny_star_exists, 1, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
		}

		motionUnfinished.resize(mc_chosen);
		recombUnfinished.resize(mc_chosen);
		for (int g = 0; g < mc_chosen; g++)
		{
			motionUnfinished[g] = (m_unf[g] != 0);
			recombUnfinished[g] = (r_unf[g] != 0);
		}

		motionMdts = selectMicrographs(chosenMdts, motionUnfinished);
		recombMdts = selectMicrographs(chosenMdts, recombUnfinished);
		
		if (verb > 0)
		{
			if (motionMdts.size() > 0)
			{
				if (motionMdts.size() < chosenMdts.size())
				{
					std::cout << "   - Will only estimate motion for " << motionMdts.size()
							  << " unfinished micrographs" << std::endl;
				}
				else
				{
					std::cout << "   - Will estimate motion for all " << motionMdts.size()
							  << " micrographs - none are finished" << std::endl;
				}
			}
			else
			{
				std::cout << "   - Motion has already been estimated for all micrographs" << std::endl;
			}
			
			if (frameRecombiner.doingRecombination())
			{
				if (recombMdts.size() > 0)
				{
					if (recombMdts.size() < chosenMdts.size())
					{
						std::cout << "   - Will only recombine frames for " << recombMdts.size()
								  << " unfinished micrographs" << std::endl;
					}
					else
					{
						std::cout << "   - Will recombine frames for all " << recombMdts.size()
								  << " micrographs - none are finished" << std::endl;
					}
				}
				else
				{
					std::cout << "   - Frames have already been recombined for all micrographs; "
							  << "a new STAR file will be generated" << std::endl;
				}
			}

			if (debug)
			{
				std::cout << "index \t motion unfinished \t recombination unfinished:\n";

				for (int i = 0; i < chosenMdts.size(); i++)
				{
					std::cout << i << " \t " << motionUnfinished[i] << " \t " << recombUnfinished[i] << '\n';
				}

				std::cout << '\n';
			}
		}
	}
	else
	{
		motionMdts = chosenMdts;
		recombMdts = chosenMdts;

		motionUnfinished = std::vector<bool>(chosenMdts.size(), true);
		recombUnfinished = std::vector<bool>(recombMdts.size(), true);

		if (mpi_rank == 0)
		{
			shiny_star_exists = exists(outPath + "shiny" + frameRecombiner.getOutputSuffix() + ".star") ? 1 : 0;
		}
		if (use_mpi)
		{
			MPI_Bcast(&shiny_star_exists, 1, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
		}
	}
	
	estimateParams = motionParamEstimator.anythingToDo();
	estimateMotion = motionMdts.size() > 0;
	recombineFrames = frameRecombiner.doingRecombination() && 
	                  (recombMdts.size() > 0 || !shiny_star_exists);
	generateStar = frameRecombiner.doingRecombination();
	
	bool doAnything = estimateParams || estimateMotion || recombineFrames;
	bool needsReference = doAnything;

	if (!doAnything)
	{
		// Clean return so MPI_Finalize executes cleanly (instead of exit(0))
		nothingToDo = true;
		return;
	}
	
	if (needsReference)
	{
		if (verb > 0) std::cout << " + Reading references ..." << std::endl;
		
		reference.loadMetadataAndFsc(verb, debug);
		// Skip 3D half-map FFT/projector construction when only recombining already-aligned frames!
		if (estimateMotion || estimateParams)
		{
			reference.loadProjectors(verb, debug, nr_omp_threads, do_gpu, gpu_dev_id, min_free_gpu_bytes);
			if (use_mpi)
			{
				MPI_Barrier(MPI_COMM_WORLD);
			}
		}
	}

	micrographHandler.validatePixelSize(reference.angpix);
	
	if (estimateMotion || estimateParams)
	{
		if (verb > 0) std::cout << " + Initializing motion estimator ..." << std::endl;
		
		motionEstimator.init(
			verb, fc, nr_omp_threads, debug, outPath,
			&reference, &obsModel, &micrographHandler);
		motionEstimator.configureGpu(do_gpu, gpu_dev_id, min_free_gpu_bytes);
	}

	frameRecombiner.configureGpu(do_gpu, gpu_dev_id, min_free_gpu_bytes);
	
	if (estimateParams)
	{
		if (verb > 0) std::cout << " + Initializing motion parameter estimator ..." << std::endl;
		
		motionParamEstimator.init(
			verb, nr_omp_threads, debug, outPath,
			fc, chosenMdts, &motionEstimator, &reference, &obsModel);
	}
}

void MotionRefiner::run()
{
	if (nothingToDo) return;

	if (estimateParams)
	{
		motionParamEstimator.run();
		motionEstimator.releaseGpu();
		return;
	}

	const int mgc = chosenMdts.size();
	
	const int lastTotalMgForFCC = lastTotalMicrographForFCC();

	int lastMotionMgForFCC = subtractFinishedMicrographs(lastTotalMgForFCC, motionUnfinished);
	int lastRecombMgForFCC = subtractFinishedMicrographs(lastTotalMgForFCC, recombUnfinished);

	const int firstMotionMgWithoutFCC = lastMotionMgForFCC + 1;
	const int firstTotalMgWithoutFCC = lastTotalMgForFCC + 1;

	std::vector<int> total2motion = getForwardIndices(motionUnfinished);
	std::vector<int> total2recomb = getForwardIndices(recombUnfinished);
	
	if (estimateMotion)
	{
		motionEstimator.process(motionMdts, 0, lastMotionMgForFCC, true);
	}
	
	if (recombineFrames)
	{
		double k_out_A = reference.pixToAng(reference.k_out);
		const bool hasAlternating = (firstTotalMgWithoutFCC < mgc);

		// ONLY tear down Pass 1 GPU context & host 3D projectors before Pass 2 when NOT in alternating mode!
		if (!hasAlternating)
		{
			motionEstimator.releaseGpu();
			reference.projectors[0].data.clear();
			reference.projectors[1].data.clear();
			reference.projectorsLoaded = false;
		}

		// Recombine movies that have already been aligned:
		frameRecombiner.setConcurrency(motionEstimator.getMgWorkersOption(), motionEstimator.getMgBindOption(),
		                               motionEstimator.getLocalMpiRanks(), motionEstimator.getLocalMpiRank());
		frameRecombiner.init(
			allMdts, verb, reference.s, fc, k_out_A, reference.angpix,
			nr_omp_threads, outPath, debug,
			&reference, &obsModel, &micrographHandler,
			mpi_rank, mpi_size, &motionEstimator);
		
		frameRecombiner.process(recombMdts, 0, lastRecombMgForFCC);

		// Then, align and recombine in an alternating pattern to minimize disk I/O:
		if (hasAlternating)
		{
			motionEstimator.setVerbosity(0);
			frameRecombiner.setVerbosity(0);
			motionEstimator.setCacheLastMovieForRecomb(true);

			const int left = chosenMdts.size() - firstTotalMgWithoutFCC;
			const int barstep = XMIPP_MAX(1, left / 60);

			if (verb > 0)
			{
				std::cout << " + Aligning and combining frames for micrographs ... " << std::endl;
				init_progress_bar(mgc - firstTotalMgWithoutFCC);
			}

			for (int m = firstTotalMgWithoutFCC; m < mgc; m++)
			{
				if (estimateMotion && motionUnfinished[m])
				{
					motionEstimator.process(motionMdts, total2motion[m], total2motion[m], false);
				}

				if (recombUnfinished[m])
				{
					frameRecombiner.process(recombMdts, total2recomb[m], total2recomb[m]);
				}

				micrographHandler.clearMovieCache();

				const int nr_done = m - firstTotalMgWithoutFCC;

				if (verb > 0 && nr_done % barstep == 0)
				{
					progress_bar(nr_done);
				}
			}

			motionEstimator.setCacheLastMovieForRecomb(false);

			if (verb > 0)
			{
				progress_bar(left);
			}
		}

		motionEstimator.releaseGpu();
		frameRecombiner.releaseGpu();
	}
	else
	{
		motionEstimator.process(motionMdts, firstMotionMgWithoutFCC, motionMdts.size()-1, true);
		motionEstimator.releaseGpu();
	}
	
	if (generateStar)
	{
		combineEPSAndSTARfiles();
	}
}

int MotionRefiner::getVerbosityLevel()
{
	return verb;
}

// combine all EPS files into one logfile.pdf
void MotionRefiner::combineEPSAndSTARfiles()
{
	std::vector<FileName> fn_eps;
	
	if (verb > 0)
	{
		std::cout << " + Combining all EPS and STAR files ... " << std::endl;
	}
	
	MetaDataTable mdtAll;
	
	if (frameRecombiner.doingRecombination())
	{
		if (exists(outPath+"bfactors.eps"))
		{
			fn_eps.push_back(outPath+"bfactors.eps");
		}
		
		if (exists(outPath+"scalefactors.eps"))
		{
			fn_eps.push_back(outPath+"scalefactors.eps");
		}
	}

	std::vector<int> n_OgPresent(obsModel.numberOfOpticsGroups(), 0);
	std::vector<int> n_OgAbsent(obsModel.numberOfOpticsGroups(), 0);

	const long n_all = static_cast<long>(allMdts.size());
	const bool do_recomb = frameRecombiner.doingRecombination();
	const std::string shiny_suffix = do_recomb ? ("_shiny" + frameRecombiner.getOutputSuffix() + ".star") : "";

	std::vector<FileName> fn_roots(n_all);
	std::vector<unsigned char> has_eps(n_all, 0);
	std::vector<unsigned char> has_star(n_all, 0);
	std::vector<MetaDataTable> per_mg_mdts(do_recomb ? n_all : 0);

	const int nt_read = std::min(4, std::max(1, nr_omp_threads));
	#pragma omp parallel for schedule(dynamic, 16) num_threads(nt_read) if(nt_read > 1 && n_all >= 16)
	for (long g = 0; g < n_all; g++)
	{
		fn_roots[g] = getOutputFileNameRoot(outPath, allMdts[g]);
		if (exists(fn_roots[g] + "_tracks.eps"))
		{
			has_eps[g] = 1;
		}
		if (do_recomb && exists(fn_roots[g] + shiny_suffix))
		{
			per_mg_mdts[g].read(fn_roots[g] + shiny_suffix);
			has_star[g] = 1;
		}
	}

	if (do_recomb)
	{
		size_t total_particles = 0;
		for (long g = 0; g < n_all; g++)
		{
			if (has_star[g]) total_particles += static_cast<size_t>(per_mg_mdts[g].numberOfObjects());
		}
		if (total_particles > 0)
		{
			mdtAll.reserve(total_particles);
		}
	}

	// Deterministic sequential merge in exact g = 0..allMdts.size()-1 order
	for (long g = 0; g < n_all; g++)
	{
		if (has_eps[g])
		{
			fn_eps.push_back(fn_roots[g] + "_tracks.eps");
		}
		if (do_recomb && has_star[g])
		{
			MetaDataTable& mdt = per_mg_mdts[g];
			mdtAll.append(mdt);

			FOR_ALL_OBJECTS_IN_METADATA_TABLE(mdt)
			{
				n_OgPresent[obsModel.getOpticsGroup(mdt)]++;
			}
			mdt.clear();
		}
		else
		{
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(allMdts[g])
			{
				n_OgAbsent[obsModel.getOpticsGroup(allMdts[g])]++;
			}
		}
	}
	
	if (fn_eps.size() > 0)
	{
		joinMultipleEPSIntoSinglePDF(outPath + "logfile.pdf", fn_eps);
	}
	
	if (frameRecombiner.doingRecombination())
	{
		for (int og = 0; og < obsModel.numberOfOpticsGroups(); og++)
		{
			// If this optics group was not processed, don't change anything
			if (n_OgPresent[og] == 0)
			{
				std::cerr << "WARNING: All " << n_OgAbsent[og] << " particles in the optics group " << (og + 1) << " were removed because no particles belong to the movies in the input MotionCorr STAR file." << std::endl;

				obsModel.opticsMdt.setValue(EMDL_IMAGE_PIXEL_SIZE, -1.0, og); // mark for deletion
				continue;
			}

			if (n_OgAbsent[og] > 0)
			{
				std::cerr << "WARNING: " << n_OgAbsent[og] << " particles in the optics group " << (og + 1) << " were removed." << std::endl;
			}

			obsModel.opticsMdt.setValue(EMDL_IMAGE_PIXEL_SIZE, frameRecombiner.getOutputPixelSize(og), og);
			obsModel.opticsMdt.setValue(EMDL_IMAGE_SIZE, frameRecombiner.getOutputBoxSize(og), og);
			obsModel.opticsMdt.setValue(EMDL_OPTIMISER_DATA_ARE_CTF_PREMULTIPLIED, frameRecombiner.isCtfMultiplied(og), og);
			std::cout << " + Pixel size for optics group " << (og + 1) << ": " << frameRecombiner.getOutputPixelSize(og) << std::endl;
		}

		// Remove absent optics groups; After this, NOTHING should be done except for saving. obsModel's internal data structure is now corrupted!
		int og = 0;
		while (og < obsModel.opticsMdt.numberOfObjects())
		{
			RFLOAT og_angpix;
			obsModel.opticsMdt.getValue(EMDL_IMAGE_PIXEL_SIZE, og_angpix, og);
			if (og_angpix < 0)
			{
				obsModel.opticsMdt.removeObject(og);
			}
			else
			{
				og++;
			}
		}

		obsModel.save(mdtAll, outPath + "shiny" + frameRecombiner.getOutputSuffix() + ".star");
	}
	
	if (verb > 0)
	{
		std::cout << " + Done! " << std::endl;
		std::cout << " + Written logfile in " << outPath << "logfile.pdf" << std::endl;
		
		if (frameRecombiner.doingRecombination())
		{
			std::cout << " + Written new particle STAR file in "
					  << outPath << "shiny" + frameRecombiner.getOutputSuffix() + ".star" << std::endl;
		}
	}
}

// Get the output filename from the micrograph filename
FileName MotionRefiner::getOutputFileNameRoot(std::string outPath, const MetaDataTable& mdt)
{
	FileName fn_mic, fn_pre, fn_jobnr, fn_post;
	mdt.getValue(EMDL_MICROGRAPH_NAME, fn_mic, 0);
	decomposePipelineFileName(fn_mic, fn_pre, fn_jobnr, fn_post);
	return outPath + fn_post.withoutExtension();
}

void MotionRefiner::adaptMovieNames()
{
	if (movie_toReplace != "")
	{
		std::string name;
		
		for (int i = 0; i < mdt0.numberOfObjects(); i++)
		{
			mdt0.getValue(EMDL_MICROGRAPH_NAME, name, i);
			
			if (i == 0 && verb > 0)
			{
				std::cout << "   - Replacing: " << name << std::endl;
			}
			
			std::string::size_type pos0 = name.find(movie_toReplace);
			
			if (pos0 != std::string::npos)
			{
				std::string::size_type pos1 = pos0 + movie_toReplace.length();
				
				std::string before = name.substr(0, pos0);
				std::string after = pos1 < name.length()? name.substr(pos1) : "";
				
				name = before + movie_replaceBy + after;
			}
			
			if (i == 0 && verb > 0)
			{
				std::cout << "                -> " << name << std::endl;
			}
			
			mdt0.setValue(EMDL_MICROGRAPH_NAME, name, i);
		}
	}
}

int MotionRefiner::lastTotalMicrographForFCC()
{
	int total = chosenMdts.size() - 1;

	if (particlesForFcc > 0)
	{
		int partSoFar = 0;
		
		for (int m = 0; m < chosenMdts.size(); m++)
		{
			partSoFar += chosenMdts[m].numberOfObjects();
			
			if (partSoFar > particlesForFcc)
			{
				total = m;
				break;
			}
		}
	}

	return total;
}

int MotionRefiner::subtractFinishedMicrographs(
		int lastTotal,
		const std::vector<bool> &selection)
{
	int lastSelected = lastTotal;

	for (int m = 0; m <= lastTotal; m++)
	{
		if (!selection[m])
		{
			lastSelected--;
		}
	}

	return lastSelected;
}

std::vector<MetaDataTable> MotionRefiner::selectMicrographs(
		const std::vector<MetaDataTable> &mdts,
		const std::vector<bool> &selection) const
{
	std::vector<MetaDataTable> out(0);

	for (int i = 0; i < mdts.size(); i++)
	{
		if (selection[i])
		{
			out.push_back(mdts[i]);
		}
	}

	return out;
}

std::vector<int> MotionRefiner::getForwardIndices(const std::vector<bool>& selection) const
{
	const int mgc = selection.size();
	std::vector<int> total_to_selection(mgc, -1);

	int index = 0;

	for (int m = 0; m < mgc; m++)
	{
		if (selection[m])
		{
			total_to_selection[m] = index;
			index++;
		}
	}

	return total_to_selection;
}

std::vector<int> MotionRefiner::getBackwardIndices(const std::vector<bool>& selection) const
{
	const int mgc = selection.size();
	std::vector<int> selection_to_total(0);
	selection_to_total.reserve(mgc);

	for (int m = 0; m < mgc; m++)
	{
		if (selection[m])
		{
			selection_to_total.push_back(m);
		}
	}

	return selection_to_total;
}


