/***************************************************************************
 *
 * Author: "Jasenko Zivanov"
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

#include "micrograph_handler.h"
#include <map>
#include <mutex>
#include <atomic>
#include <src/jaz/single_particle/stack_helper.h>
#include <src/jaz/single_particle/movie_loader.h>
#include <src/jaz/single_particle/spa_extraction.h>
#include <algorithm>
#include <fstream>
#include <limits>


using namespace gravis;

MicrographHandler::MicrographHandler()
	: nr_omp_threads(1),
	  firstFrame(0),
	  lastFrame(-1),
	  hotCutoff(-1),
	  debug(false),
	  saveMem(false),
	  ready(false),
	  last_gainFn(""),
	  last_movieFn(""),
	  last_defect_movieFn(""),
	  last_defect_gainFn(""),
	  last_defect_fn(""),
	  last_defect_isEER(false),
	  base_defect_gainFn(""),
	  base_defect_fn(""),
	  base_defect_w(0),
	  base_defect_h(0),
	  base_defect_isEER(false),
	  base_defect_valid(false),
	  last_metaFn(""),
	  last_micrograph_valid(false),
	  corrMicFn(""),
	  eer_upsampling(-1),
	  eer_grouping(-1)
{}

void MicrographHandler::init(
		// in:
		const std::vector<MetaDataTable>& mdts,
		bool verb,
		int nr_omp_threads,
		// out:
		int& fc,
		double& dosePerFrame,
		std::string& metaFn)
{
	this->nr_omp_threads = nr_omp_threads;

	MetaDataTable corrMic;		
	ObservationModel obsModel;

	// Don't die even if conversion failed. Polishing does not use obsModel from a motion correction STAR file
	ObservationModel::loadSafely(corrMicFn, obsModel, corrMic, "micrographs", verb, false);
	mic2meta.clear();

	std::string micName, metaName;

	if (!corrMic.containsLabel(EMDL_MICROGRAPH_NAME))
	{
		REPORT_ERROR(" The corrected_micrographs STAR file does not contain rlnMicrographName label.");
	}
	if (!corrMic.containsLabel(EMDL_MICROGRAPH_METADATA_NAME))
	{
		REPORT_ERROR(" The corrected_micrographs STAR file does not contain rlnMicrographMetadata label. Did you not run motion correction from the RELION-3.0 GUI?");
	}

	for (int i = 0; i < corrMic.numberOfObjects(); i++)
	{
		corrMic.getValueToString(EMDL_MICROGRAPH_NAME, micName, i);
		corrMic.getValueToString(EMDL_MICROGRAPH_METADATA_NAME, metaName, i);
		
		// remove the pipeline job prefix
		FileName fn_pre, fn_jobnr, fn_post;
		decomposePipelineFileName(micName, fn_pre, fn_jobnr, fn_post);

		mic2meta[fn_post] = metaName;
	}

	loadInitial(mdts, verb, fc, dosePerFrame, metaFn);

	ready = true;
}

void MicrographHandler::scanMicrographsFast(
		const std::vector<MetaDataTable>& mdts,
		std::vector<int>& frame_counts,
		std::vector<std::string>& movie_fns,
		int nr_threads) const
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: MicrographHandler::scanMicrographsFast - MicrographHandler not initialized.");
	}

	const int mc = static_cast<int>(mdts.size());
	frame_counts.assign(mc, -1);
	movie_fns.assign(mc, std::string());

	const int nt = std::min(4, std::max(1, nr_threads));

	#pragma omp parallel for schedule(dynamic, 16) num_threads(nt) if(nt > 1 && mc >= 8)
	for (int m = 0; m < mc; m++)
	{
		std::string metaFn = getMicrographMetadataFilename(mdts[m], false);
		if (metaFn.empty() || !exists(metaFn))
		{
			frame_counts[m] = -1;
			continue;
		}

		std::ifstream in(metaFn.c_str(), std::ios_base::in);
		if (in.fail())
		{
			frame_counts[m] = -1;
			continue;
		}

		MetaDataTable MDglobal;
		try
		{
			MDglobal.readStar(in, "general");
		}
		catch (...)
		{
			frame_counts[m] = -2;
			continue;
		}

		int width = 0, height = 0, n_frames = -1;
		FileName fnMovie;
		if (!MDglobal.getValue(EMDL_IMAGE_SIZE_X, width) ||
		    !MDglobal.getValue(EMDL_IMAGE_SIZE_Y, height) ||
		    !MDglobal.getValue(EMDL_IMAGE_SIZE_Z, n_frames) ||
		    !MDglobal.getValue(EMDL_MICROGRAPH_MOVIE_NAME, fnMovie))
		{
			frame_counts[m] = -2;
			continue;
		}

		movie_fns[m] = fnMovie;
		if (!exists(fnMovie))
		{
			frame_counts[m] = -1;
		}
		else
		{
			frame_counts[m] = n_frames;
		}
	}
}

std::vector<MetaDataTable> MicrographHandler::cullMissingMovies(
		const std::vector<MetaDataTable> &mdts, int verb)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: MicrographHandler::cullMissingMovies - MicrographHandler not initialized.");
	}

	std::vector<int> frame_counts;
	std::vector<std::string> movie_fns;
	scanMicrographsFast(mdts, frame_counts, movie_fns, nr_omp_threads);

	std::vector<MetaDataTable> good(0);
	std::vector<std::string> bad(0);

	const int mc = mdts.size();
	good.reserve(mc);

	for (int m = 0; m < mc; m++)
	{
		if (frame_counts[m] == -2)
		{
			std::string metaFn = getMicrographMetadataFilename(mdts[m], false);
			REPORT_ERROR("MicrographModel::read: insufficient general information in " + metaFn);
		}
		if (frame_counts[m] >= 0)
		{
			good.push_back(mdts[m]);
		}
		else
		{
			FileName fn_movie;
			mdts[m].getValueToString(EMDL_MICROGRAPH_NAME, fn_movie, 0);
			bad.push_back(fn_movie);
		}
	}

	if (verb && bad.size() > 0)
	{
		if (bad.size() == 1)
		{
			std::cerr << " - The movie for the following micrograph is missing:\n";
		}
		else
		{
			std::cerr << " - Movies for the following micrographs are missing:\n";
		}

		for (int i = 0; i < bad.size(); i++)
		{
			std::cerr << "       " << bad[i] << "\n";
		}
	}

	return good;
}

void MicrographHandler::findLowestFrameCount(
		const std::vector<MetaDataTable> &mdts, int verb)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: MicrographHandler::findLowestFrameCount - MicrographHandler not initialized.");
	}

	std::vector<int> frame_counts;
	std::vector<std::string> movie_fns;
	scanMicrographsFast(mdts, frame_counts, movie_fns, nr_omp_threads);

	int fcmin = std::numeric_limits<int>::max();
	const int mc = mdts.size();

	for (int m = 0; m < mc; m++)
	{
		if (frame_counts[m] == -2)
		{
			std::string metaFn = getMicrographMetadataFilename(mdts[m], true);
			REPORT_ERROR("MicrographModel::read: insufficient general information in " + metaFn);
		}
		int fcm = frame_counts[m];

		if (fcm < fcmin)
		{
			fcmin = fcm;
		}
	}

	if (fcmin == std::numeric_limits<int>::max())
	{
		REPORT_ERROR("ERROR: MicrographHandler::findLowestFrameCount - no valid movies found.");
	}

	if (lastFrame >= fcmin)
	{
		std::cout << " - Warning: some movies contain only " << fcmin
				  << " frames. Unable to load frames " << (fcmin+1)
				  << ".." << (lastFrame+1) << " ( = --last_frame).\n";
	}
	else if (verb > 0)
	{
		std::cout << " + Max. frame number available in all movies: " << fcmin << "\n";
	}

	if (lastFrame < 0 || lastFrame > fcmin-1)
	{
		lastFrame = fcmin - 1;
	}
}

std::vector<MetaDataTable> MicrographHandler::findLongEnoughMovies(
		const std::vector<MetaDataTable> &mdts, int fc, int verb)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: MicrographHandler::findLongEnoughMovies - MicrographHandler not initialized.");
	}

	std::vector<int> frame_counts;
	std::vector<std::string> movie_fns;
	scanMicrographsFast(mdts, frame_counts, movie_fns, nr_omp_threads);

	std::vector<MetaDataTable> good(0);
	std::vector<std::string> bad(0);

	const int mc = mdts.size();
	good.reserve(mc);

	for (int m = 0; m < mc; m++)
	{
		if (frame_counts[m] == -2)
		{
			std::string metaFn = getMicrographMetadataFilename(mdts[m], true);
			REPORT_ERROR("MicrographModel::read: insufficient general information in " + metaFn);
		}
		int fcm = frame_counts[m];

		if (fcm < fc)
		{
			bad.push_back(movie_fns[m].empty() ? getMovieFilename(mdts[m]) : movie_fns[m]);
		}
		else
		{
			good.push_back(mdts[m]);
		}
	}

	if (good.size() == 0)
	{
		REPORT_ERROR_STR("ERROR: Not a single movie contains the requested number of frames ("
						 << fc << ")");
	}

	if (verb && bad.size() > 0)
	{
		if (bad.size() == 1)
		{
			std::cerr << " - The following micrograph does not contain "
					  << fc << " frames. Particles in it will be ignored:\n";
		}
		else
		{
			std::cerr << " - The following micrographs do not contain "
					  << fc << " frames. Particles in them will be ignored:\n";
		}

		for (int i = 0; i < bad.size(); i++)
		{
			std::cerr << "       " << bad[i] << "\n";
		}
	}

	return good;
}

// This reads pixel sizes from a single metadata star file.
// For multi optics group scenarios, we should process only micrographs
// in the given MotionCorr STAR file. Then we can safely assume all pixel sizes are the same.
// TODO: TAKANORI: make sure in MotionCorr runner and Polish
void MicrographHandler::loadInitial(
		const std::vector<MetaDataTable>& mdts, bool verb,
		int& fc, double& dosePerFrame, std::string& metaFn)
{
	std::string mgFn;
	FileName fn_pre, fn_jobnr, fn_post;
	
	const int mc = mdts.size();

	for (int m = 0; m < mc; m++)
	{
		if (mdts[m].numberOfObjects() == 0) continue;
		mdts[m].getValueToString(EMDL_MICROGRAPH_NAME, mgFn, 0);

		// remove the pipeline job prefix
		decomposePipelineFileName(mgFn, fn_pre, fn_jobnr, fn_post);

		metaFn = getMetaName(fn_post, false);
		if (metaFn != "") break;
	}

	if (metaFn == "")
	{
		REPORT_ERROR("There is no movie metadata STAR file for any micrographs!");
	}

	if (debug)
	{
		std::cout << "first movie: " << fn_post << "\n";
		std::cout << "maps to: " << metaFn << "\n";
	}

	Micrograph micrograph = Micrograph(metaFn);

	if (movie_angpix <= 0)
	{
		movie_angpix = micrograph.angpix;

		if (verb > 0)
		{
			std::cout << " + Using movie pixel size from " << metaFn << ": "
					  << movie_angpix << " A\n";
		}
	}
	else
	{
		if (verb > 0)
		{
			std::cout << " + Using movie pixel size from command line: "
					  << movie_angpix << " A\n";
		}
	}

	if (coords_angpix <= 0)
	{
		coords_angpix = micrograph.angpix * micrograph.getBinningFactor();

		if (verb > 0)
		{
			std::cout << " + Using coord. pixel size from " << metaFn << ": "
					  << coords_angpix << " A\n";
		}
	}
	else
	{
		if (verb > 0)
		{
			std::cout << " + Using coord. pixel size from command line: "
					  << coords_angpix << " A\n";
		}
	}

	dosePerFrame = micrograph.dose_per_frame;

	micrograph_size.x = micrograph.getWidth();
	micrograph_size.y = micrograph.getHeight();

	int effective_nframes = micrograph.getNframes();
	// Check representative movies from any additional optics groups when lastFrame < 0
	// so multi-optics datasets with heterogeneous frame counts per optics group do not
	// silently drop valid movies from shorter-frame optics groups.
	if (lastFrame < 0 && mc > 1)
	{
		std::map<int, bool> seen_og;
		int max_og_frames = effective_nframes;
		for (int m = 0; m < mc; m++)
		{
			if (mdts[m].numberOfObjects() == 0) continue;
			int og = 1;
			if (mdts[m].containsLabel(EMDL_IMAGE_OPTICS_GROUP))
				mdts[m].getValue(EMDL_IMAGE_OPTICS_GROUP, og, 0);
			if (seen_og.count(og)) continue;

			std::string curMgFn;
			FileName cur_pre, cur_jobnr, cur_post;
			mdts[m].getValueToString(EMDL_MICROGRAPH_NAME, curMgFn, 0);
			decomposePipelineFileName(curMgFn, cur_pre, cur_jobnr, cur_post);
			std::string curMetaFn = getMetaName(cur_post, false);
			if (curMetaFn.empty()) continue;

			seen_og[og] = true;
			if (curMetaFn == metaFn) continue;

			Micrograph ogMic(curMetaFn);
			int og_nf = ogMic.getNframes();
			if (og_nf > 0)
			{
				if (og_nf < effective_nframes) effective_nframes = og_nf;
				if (og_nf > max_og_frames) max_og_frames = og_nf;
			}
		}
		if (effective_nframes < max_og_frames && verb)
		{
			std::cout << " + NOTE: Optics groups have heterogeneous movie frame counts (min="
			          << effective_nframes << ", max=" << max_og_frames
			          << "); using common frame count " << effective_nframes
			          << " so shorter-frame optics groups are preserved.\n";
		}
	}

	if (lastFrame >= effective_nframes)
	{
		REPORT_ERROR_STR("ERROR: There are only " << effective_nframes
						 << " frames in " << metaFn << " - " << lastFrame
						 << " have been requested using the --lastFrame option.");
	}

	if (lastFrame < 0)
	{
		fc = effective_nframes - firstFrame;
	}
	else
	{
		fc = lastFrame - firstFrame + 1;
	}
}

void MicrographHandler::validatePixelSize(RFLOAT angpix) const
{
  	if (angpix < coords_angpix - 1e-9)
	{
		std::cerr << "WARNING: pixel size (--angpix) is smaller than the AutoPick pixel size (--coords_angpix)\n";

		if (coords_angpix < angpix + 0.01)
		{
			std::cerr << "        This is probably a rounding error. It is recommended to set --angpix ("
					  << angpix << ") to at least " << coords_angpix << "\n";

		}
	}

	if (angpix < movie_angpix - 1e-9)
	{
		std::cerr << "WARNING: pixel size (--angpix) is smaller than the movie pixel size (--movie_angpix)\n";

		if (movie_angpix < angpix + 0.01)
		{			std::cerr << "        This is probably a rounding error. It is recommended to set --angpix ("
					  << angpix << ") to at least " << movie_angpix << "\n";

		}
	}
}

bool MicrographHandler::buildPrefetchRequest(
		const MetaDataTable& mdt,
		int frame0,
		int fc,
		MovieLoader::AsyncMoviePrefetcher::Request& req) const
{
	if (!ready || saveMem || fc <= 0) return false;

	std::string metaFn = getMicrographMetadataFilename(mdt, false);
	if (metaFn.empty() || !exists(metaFn)) return false;

	std::ifstream in(metaFn.c_str(), std::ios_base::in);
	if (in.fail()) return false;

	MetaDataTable MDglobal;
	try
	{
		MDglobal.readStar(in, "general");
	}
	catch (...)
	{
		return false;
	}

	FileName fnMovie;
	if (!MDglobal.getValue(EMDL_MICROGRAPH_MOVIE_NAME, fnMovie) || fnMovie.empty())
		return false;

	req.movieFn = fnMovie;
	req.isEER = EERRenderer::isEER(fnMovie);
	req.frame0 = frame0;
	req.fc = fc;
	req.eer_upsampling = eer_upsampling;
	req.eer_grouping = eer_grouping;

	if (req.isEER)
	{
		int up = -1, grp = -1;
		if (req.eer_upsampling < 0 && MDglobal.getValue(EMDL_MICROGRAPH_EER_UPSAMPLING, up))
			req.eer_upsampling = up;
		if (req.eer_grouping < 0 && MDglobal.getValue(EMDL_MICROGRAPH_EER_GROUPING, grp))
			req.eer_grouping = grp;
	}

	return true;
}

void MicrographHandler::cacheMovieFromSession(const MovieLoader::MovieStreamSession& session)
{
	if (saveMem)
	{
		cached_payload_.clear();
		return;
	}
	if (!session.exportReusablePayload(cached_payload_))
	{
		cached_payload_.clear();
	}
}

void MicrographHandler::clearMovieCache()
{
	cached_payload_.clear();
}

void MicrographHandler::openMovieStream(
		const MetaDataTable& mdt,
		int frame0,
		int fc,
		MovieLoader::MovieStreamSession& session,
		int num_threads,
		Micrograph* out_micrograph,
		bool allow_cache_reuse,
		MovieLoader::AsyncMoviePrefetcher* prefetcher)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: MicrographHandler::openMovieStream - MicrographHandler not initialized.");
	}

	std::string metaFn = getMicrographMetadataFilename(mdt, true);
	if (!last_micrograph_valid || metaFn != last_metaFn)
	{
		lastMicrograph = Micrograph(metaFn);
		last_metaFn = metaFn;
		last_micrograph_valid = true;
	}
	Micrograph& micrograph = lastMicrograph;
	if (out_micrograph != NULL)
	{
		*out_micrograph = micrograph;
	}

	FileName movieFn = micrograph.getMovieFilename();
	std::string gainFn = micrograph.getGainFilename();

	const bool mgHasGain = (gainFn != "");
	const bool hasDefect = (mgHasGain || micrograph.fnDefect != "" || !micrograph.hotpixelX.empty());
	const bool isEER = EERRenderer::isEER(movieFn);

	if (debug)
	{
		std::cout << "loading: " << "\n";
		std::cout << "-> meta: " << metaFn << "\n";
		std::cout << "-> data: " << movieFn << "\n";
		std::cout << "-> gain: " << gainFn << "\n";
		std::cout << "-> mask: " << micrograph.fnDefect << "\n";
		std::cout << "-> nhot: " << micrograph.hotpixelX.size() << "\n";
		std::cout << "-> hasdefect: " << (hasDefect ? 1 : 0) << std::endl;
	}

	if (isEER)
	{
		if (eer_upsampling < 0)
		{
			eer_upsampling = micrograph.getEERUpsampling();
		}
		if (eer_grouping < 0)
		{
			eer_grouping = micrograph.getEERGrouping();
		}
	}

	// Select reusable payload (alternating --B_parts > 0 cache or 1-movie-ahead async prefetch)
	MovieLoader::ReusableMoviePayload prefetched_payload;
	MovieLoader::ReusableMoviePayload* reusable_ptr = NULL;
	if (!saveMem)
	{
		if (allow_cache_reuse && !cached_payload_.movieFn.empty() && cached_payload_.movieFn == movieFn)
		{
			reusable_ptr = &cached_payload_;
		}
		else if (prefetcher != NULL && prefetcher->take(movieFn, prefetched_payload))
		{
			reusable_ptr = &prefetched_payload;
		}
	}

	// Open movie ONCE before loading gain so EER can reuse the same EERRenderer for loadEERGain()!
	session.openHeader(
		movieFn, frame0, fc,
		isEER, eer_upsampling, eer_grouping,
		saveMem, num_threads, reusable_ptr);

	if (mgHasGain && (gainFn != last_gainFn || (!isEER && !streamGain) || (isEER && streamGain)))
	{
		if (isEER && session.getEerRenderer() != NULL)
		{
			streamGain.reset();
			session.getEerRenderer()->loadEERGain(gainFn, lastGainRef());
		}
		else if (isEER)
		{
			streamGain.reset();
			lastGainRef.read(gainFn);
		}
		else
		{
			streamGain = sharedGain(gainFn);
		}
		last_gainFn = gainFn;
		base_defect_valid = false;
	}

	const Image<RFLOAT>& activeGainImg = (!isEER && streamGain) ? streamGain->img : lastGainRef;

	// Build / reuse defect mask + compact DefectPlan (skipping redundant 40 MiB scans!)
	const MultidimArray<bool>* activeDefectMask = NULL;
	const MovieLoader::DefectPlan* activeDefectPlan = NULL;

	if (hasDefect)
	{
		if (movieFn == last_defect_movieFn &&
		    gainFn == last_defect_gainFn &&
		    micrograph.fnDefect == last_defect_fn &&
		    isEER == last_defect_isEER &&
		    NZYXSIZE(lastDefectMask) > 0)
		{
			activeDefectMask = &lastDefectMask;
			activeDefectPlan = &lastDefectPlan;
		}
		else
		{
			const int mw = micrograph.getWidth();
			const int mh = micrograph.getHeight();
			const bool baseMatches = (base_defect_valid &&
				gainFn == base_defect_gainFn &&
				micrograph.fnDefect == base_defect_fn &&
				mw == base_defect_w &&
				mh == base_defect_h &&
				isEER == base_defect_isEER);

			if (!baseMatches)
			{
				// Temporarily swap out per-micrograph hotpixels to build the shared base defect mask
				std::vector<int> savedX, savedY;
				savedX.swap(micrograph.hotpixelX);
				savedY.swap(micrograph.hotpixelY);
				micrograph.fillDefectAndHotpixels(baseDefectMask);
				savedX.swap(micrograph.hotpixelX);
				savedY.swap(micrograph.hotpixelY);

				if (mgHasGain && NZYXSIZE(activeGainImg()) == NZYXSIZE(baseDefectMask))
				{
					if (!isEER && streamGain)
					{
						const long nMask = NZYXSIZE(baseDefectMask);
						for (long n : streamGain->zeros)
						{
							if (n >= nMask) break;
							DIRECT_MULTIDIM_ELEM(baseDefectMask, n) = true;
						}
					}
					else
					{
						FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(baseDefectMask)
							if (DIRECT_MULTIDIM_ELEM(activeGainImg(), n) == 0)
								DIRECT_MULTIDIM_ELEM(baseDefectMask, n) = true;
					}
				}

				RawImage<bool> baseRaw(baseDefectMask);
				baseDefectPlan = MovieLoader::buildDefectPlan(&baseRaw, isEER);
				base_defect_gainFn = gainFn;
				base_defect_fn = micrograph.fnDefect;
				base_defect_w = mw;
				base_defect_h = mh;
				base_defect_isEER = isEER;
				base_defect_valid = true;
			}

			if (micrograph.hotpixelX.empty())
			{
				activeDefectMask = &baseDefectMask;
				activeDefectPlan = &baseDefectPlan;
			}
			else
			{
				lastDefectMask = baseDefectMask;
				const size_t nhot = std::min(micrograph.hotpixelX.size(), micrograph.hotpixelY.size());
				for (size_t i = 0; i < nhot; i++)
				{
					const int hx = micrograph.hotpixelX[i];
					const int hy = micrograph.hotpixelY[i];
					if (hx >= 0 && hx < mw && hy >= 0 && hy < mh)
					{
						DIRECT_A2D_ELEM(lastDefectMask, hy, hx) = true;
					}
				}
				RawImage<bool> dmRaw(lastDefectMask);
				lastDefectPlan = MovieLoader::buildDefectPlan(&dmRaw, isEER);
				last_defect_movieFn = movieFn;
				last_defect_gainFn = gainFn;
				last_defect_fn = micrograph.fnDefect;
				last_defect_isEER = isEER;
				activeDefectMask = &lastDefectMask;
				activeDefectPlan = &lastDefectPlan;
			}
		}
	}
	last_movieFn = movieFn;

	RawImage<RFLOAT> gainRef_new(const_cast<Image<RFLOAT>&>(activeGainImg));
	RawImage<bool> defectMask_new;
	if (activeDefectMask != NULL)
	{
		defectMask_new = RawImage<bool>(const_cast<MultidimArray<bool>&>(*activeDefectMask));
	}

	RawImage<RFLOAT>* gainRefToUse = mgHasGain ? &gainRef_new : NULL;
	RawImage<bool>* defectMaskToUse = (activeDefectMask != NULL) ? &defectMask_new : NULL;
	const float* gainF32ToUse = (!neon_env::stockParity() && mgHasGain && !isEER && streamGain && !(hotCutoff > 0.0))
		? streamGain->floatCopy(num_threads)
		: NULL;

	session.attachCorrections(gainRefToUse, defectMaskToUse, activeDefectPlan, hotCutoff, true, gainF32ToUse);
}

std::vector<std::vector<Image<Complex>>> MicrographHandler::loadMovie(
		const MetaDataTable &mdt, int s,
		double angpix, std::vector<ParFourierTransformer>& fts,
		const std::vector<std::vector<gravis::d2Vector>>* offsets_in,
		std::vector<std::vector<gravis::d2Vector>>* offsets_out,
		double data_angpix,
		int single_frame_relative_index,
		MovieLoader::AsyncMoviePrefetcher* prefetcher,
		bool cache_for_recomb)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: MicrographHandler::loadMovie - MicrographHandler not initialized.");
	}

	const int nthreads = std::max(1, static_cast<int>(fts.size()));
	const bool returnSingleFrame = single_frame_relative_index >= 0;

	if (returnSingleFrame && offsets_in != 0 && (*offsets_in)[0].size() != 1)
	{
		REPORT_ERROR_STR("MicrographHandler::loadMovie: attempting to read one single frame "
						 << "while the initial trajectories contain more than one position");
	}

	// Fix --first_frame > 1 bug for single-frame requests
	const int frame0 = returnSingleFrame ? (firstFrame + single_frame_relative_index) : firstFrame;
	const int fc = returnSingleFrame ? 1 : (lastFrame - firstFrame + 1);

	MovieLoader::MovieStreamSession session;
	openMovieStream(mdt, frame0, fc, session, nthreads, NULL, true, prefetcher);

	const int pc = static_cast<int>(mdt.numberOfObjects());
	std::vector<std::vector<Image<Complex>>> movie(pc);
	for (int p = 0; p < pc; p++)
	{
		movie[p].resize(fc);
	}

	if (pc > 0 && fc > 0)
	{
		SpaExtraction::ParticleCoordCache coords;
		coords.init(mdt, s, angpix, coords_angpix, movie_angpix, data_angpix);

		const int batch_sz = std::max(1, std::min(session.getBatchSize(), fc));
		std::vector<std::vector<float>> batch_frames;

		for (int f0 = 0; f0 < fc; f0 += batch_sz)
		{
			const int cnt = std::min(batch_sz, fc - f0);
			session.readBatch(f0, cnt, batch_frames);
			SpaExtraction::extractBatchToMovieFS(
				coords, batch_frames,
				static_cast<int>(session.getWidth()), static_cast<int>(session.getHeight()),
				f0, cnt, s,
				offsets_in, offsets_out,
				movie, nthreads);
		}
	}

	if (cache_for_recomb)
	{
		cacheMovieFromSession(session);
	}

	if (!returnSingleFrame)
	{
		#pragma omp parallel for num_threads(nthreads) if(nthreads > 1 && pc > 1)
		for (int p = 0; p < pc; p++)
		{
			RFLOAT scale2 = StackHelper::computePower(movie[p], false);

			for (int f = 0; f < fc; f++)
			{
				// NOTE: sqrt(fc) is a legacy scaling factor.
				// It probably shouldn't be there.
				//                   --JZ
				RawImage<Complex>(movie[p][f]) /= s * sqrt(scale2 / fc);
			}
		}
	}

	return movie;
}

void MicrographHandler::loadInitialTracks(
		const MetaDataTable &mdt, double angpix,
		const std::vector<d2Vector>& pos,
		std::vector<std::vector<d2Vector>>& tracks_out,
		bool unregGlob, 
		std::vector<d2Vector>& globalComponent_out)
{	
	std::string metaFn = getMicrographMetadataFilename(mdt, true);
	if (!last_micrograph_valid || metaFn != last_metaFn)
	{
		lastMicrograph = Micrograph(metaFn);
		last_metaFn = metaFn;
		last_micrograph_valid = true;
	}
	const Micrograph& micrograph = lastMicrograph;
	
	const int fc0 = micrograph.getNframes();
	int fc;

	if (lastFrame >= 0)
	{
		fc = lastFrame - firstFrame + 1;
	}
	else
	{
		fc = fc0 - firstFrame;
	}

	const int pc = pos.size();

	const d2Vector inputScale(
				coords_angpix / (movie_angpix * micrograph.getWidth()),
				coords_angpix / (movie_angpix * micrograph.getHeight()));

	const double outputScale = movie_angpix / angpix;

	globalComponent_out = std::vector<d2Vector>(fc, d2Vector(0,0));

	if (unregGlob)
	{
		for (int f = 0; f < fc; f++)
		{
			RFLOAT sx, sy;
			micrograph.getShiftAt(firstFrame + f + 1, 0, 0, sx, sy, false);

			globalComponent_out[f] = -outputScale * d2Vector(sx, sy);
		}
	}

	tracks_out.resize(pc);

	for (int p = 0; p < pc; p++)
	{
		tracks_out[p] = std::vector<d2Vector>(fc);

		for (int f = 0; f < fc; f++)
		{
			d2Vector in(inputScale.x * pos[p].x - 0.5,
						inputScale.y * pos[p].y - 0.5);

			RFLOAT sx, sy;
			micrograph.getShiftAt(firstFrame + f + 1, in.x, in.y, sx, sy, true);

			tracks_out[p][f] = -outputScale * d2Vector(sx,sy) - globalComponent_out[f];
		}
	}
}

std::string MicrographHandler::getMetaName(std::string micName, bool die_on_error) const
{
	std::map<std::string, std::string>::const_iterator it = mic2meta.find(micName);

	if (it == mic2meta.end())
	{
		if (die_on_error)
		{
			REPORT_ERROR("ERROR: MicrographHandler::getMetaName: no metadata star-file for "
			              +micName+" found in "+corrMicFn+".");
		}
		else
		{
			return "";
		}
	}
	else
	{
		return it->second;
	}
}

std::string MicrographHandler::getMicrographMetadataFilename(
		const MetaDataTable &mdt, 
		bool die_on_error) const
{
	std::string mgFn;
	// all entries in the MetaDataTable mdt (particles) have the same micrograph name
	mdt.getValueToString(EMDL_MICROGRAPH_NAME, mgFn, 0);
	
	FileName fn_pre, fn_jobnr, fn_post;
	decomposePipelineFileName(mgFn, fn_pre, fn_jobnr, fn_post);	
	
	return getMetaName(fn_post, die_on_error);
}

Micrograph MicrographHandler::loadMicrographMetadata(
		const MetaDataTable &mdt,
		bool die_on_error)
{
	return Micrograph(getMicrographMetadataFilename(mdt, die_on_error));
}

// TODO: TAKANORI: This needs to handle changes in EER grouping
int MicrographHandler::determineFrameCount(const MetaDataTable &mdt)
{
	Micrograph micrograph = loadMicrographMetadata(mdt, true); // TODO: TAKANORI: shouldn't read hot pixels

	if (!exists(micrograph.getMovieFilename()))
	{
		return -1;
	}
	else
	{
		return micrograph.getNframes();
	}
}

bool MicrographHandler::isMoviePresent(const MetaDataTable &mdt, bool die_on_error)
{	
	std::string metaFn = getMicrographMetadataFilename(mdt, die_on_error);
	
	if (exists(metaFn))
	{
		Micrograph micrograph = Micrograph(metaFn);
		
		return exists(micrograph.getMovieFilename());
	}
	else
	{
		return false;
	}
}

std::string MicrographHandler::getMovieFilename(const MetaDataTable& mdt, bool die_on_error)
{
	std::string metaFn = getMicrographMetadataFilename(mdt, die_on_error);

	if (exists(metaFn))
	{
		Micrograph micrograph = Micrograph(metaFn);

		return micrograph.getMovieFilename();
	}
	else
	{
		// Does this make sense!?
		return metaFn;
	}
}


// ---------------------------------------------------------------------------
// CPU polishing engine (relion-opt POL-M10/M11): movie source preparation
// ---------------------------------------------------------------------------

long MicrographHandler::nextDefectMaskGeneration()
{
	static std::atomic<long> gen(0);
	return ++gen;
}

void MicrographHandler::findZeroGain(MovieGain& g)
{
	g.zeros.clear();
	const long n = NZYXSIZE(g.img());
	const RFLOAT* d = MULTIDIM_ARRAY(g.img());
	for (long i = 0; i < n; i++)
	{
		if (d[i] == 0) g.zeros.push_back(i);
	}
}

std::shared_ptr<MovieGain> MicrographHandler::sharedGain(const std::string& fn)
{
	static std::mutex m;
	static std::map<std::string, std::weak_ptr<MovieGain>> cache;

	std::lock_guard<std::mutex> lock(m);
	std::shared_ptr<MovieGain> g = cache[fn].lock();
	if (!g)
	{
		// read into a fresh entry; publish it only after a successful read
		std::shared_ptr<MovieGain> fresh = std::make_shared<MovieGain>();
		fresh->img.read(fn);
		findZeroGain(*fresh);
		cache[fn] = fresh;
		g = fresh;
	}
	return g;
}

const float* MovieGain::floatCopy(int threads)
{
	std::lock_guard<std::mutex> lock(fMutex);
	if (!fReady)
	{
		const long n = NZYXSIZE(img());
		const RFLOAT* d = MULTIDIM_ARRAY(img());
		f.resize(n);
		int bad = 0;
		#pragma omp parallel for num_threads(std::max(1, threads)) reduction(|:bad) schedule(static)
		for (long i = 0; i < n; i++)
		{
			const float v = (float) d[i];
			f[i] = v;
			if ((RFLOAT) v != d[i]) bad = 1;
		}
		fExact = !bad;
		if (!fExact) std::vector<float>().swap(f);
		fReady = true;
	}
	return fExact ? f.data() : NULL;
}

bool MicrographHandler::prepareMovieSource(
		const MetaDataTable &mdt, FileName& readFnOut,
		bool& hasGainOut, bool& hasDefectOut, bool& isEEROut)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: MicrographHandler::prepareMovieSource - MicrographHandler not initialized.");
	}

	const std::string metaFn = getMicrographMetadataFilename(mdt, true);

	// Parse the movie STAR and build the defect mask once per movie.
	if (metaFn != cpu_metaFn)
	{
		// invalidate first: a throw below leaves this movie un-cached
		cpu_metaFn.clear();
		Micrograph micrograph = Micrograph(metaFn);
		cpu_movieFn = micrograph.getMovieFilename();
		cpu_gainFn = micrograph.getGainFilename();
		cpu_hasDefect = cpu_gainFn != "" || micrograph.fnDefect != "" ||
		                micrograph.hotpixelX.size() != 0;
		cpu_isEER = EERRenderer::isEER(cpu_movieFn);
		if (cpu_isEER)
		{
			cpu_eerUpsampling = micrograph.getEERUpsampling();
			cpu_eerGrouping = micrograph.getEERGrouping();
		}
		cpuMaskGen = nextDefectMaskGeneration();
		cpuMask.clear();
		if (cpu_hasDefect)
		{
			micrograph.fillDefectAndHotpixels(cpuMask);
		}
		cpu_maskNeedsGain = cpu_gainFn != "";
		cpu_metaFn = metaFn;
	}

	const bool mgHasGain = (cpu_gainFn != "");

	if (debug)
	{
		std::cout << "loading: " << "\n";
		std::cout << "-> meta: " << metaFn << "\n";
		std::cout << "-> data: " << cpu_movieFn << "\n";
		std::cout << "-> gain: " << cpu_gainFn << "\n";
		std::cout << "-> hasdefect: " << (cpu_hasDefect ? 1 : 0) << std::endl;
	}

	if (mgHasGain)
	{
		if (cpu_gainFn != cpu_loadedGainFn || !cpuGain)
		{
			// load into a temporary; commit gain and key together only on success
			std::shared_ptr<MovieGain> fresh;

			if (cpu_isEER)
			{
				int up = eer_upsampling;
				if (up < 0) up = cpu_eerUpsampling;
				EERRenderer renderer;
				renderer.read(cpu_movieFn, up);
				fresh = std::make_shared<MovieGain>();
				renderer.loadEERGain(cpu_gainFn, fresh->img());
				findZeroGain(*fresh);
			}
			else
			{
				fresh = sharedGain(cpu_gainFn);
			}

			cpuGain = fresh;
			cpu_loadedGainFn = cpu_gainFn;
		}

		// mask pixels with zero gain (once per movie; the gain is fixed per movie)
		if (cpu_maskNeedsGain)
		{
			const long nMask = NZYXSIZE(cpuMask);
			for (long n : cpuGain->zeros)
			{
				if (n >= nMask) break;
				DIRECT_MULTIDIM_ELEM(cpuMask, n) = true;
			}
			cpu_maskNeedsGain = false;
			cpuMaskGen = nextDefectMaskGeneration();
		}
	}

	readFnOut = cpu_movieFn;
	hasGainOut = mgHasGain;
	hasDefectOut = cpu_hasDefect;
	isEEROut = cpu_isEER;
	return true;
}
