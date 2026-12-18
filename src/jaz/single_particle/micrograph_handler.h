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

#ifndef MICROGRAPH_HANDLER_H
#define MICROGRAPH_HANDLER_H

#include <string>
#include <map>

#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/single_particle/parallel_ft.h>

#include <src/micrograph_model.h>
#include <src/image.h>
#include <src/jaz/single_particle/movie_loader.h>

#include <memory>
#include <mutex>
#include <vector>

// CPU polishing engine (relion-opt POL-M11): one read-only gain reference per
// file and process, shared by all concurrent micrograph workers (each worker
// would otherwise hold its own double-precision copy), with its zero-gain
// pixel list and an optional exact single-precision copy.
struct MovieGain
{
	Image<RFLOAT> img;
	std::vector<long> zeros;      // pixels with gain == 0 (defects)
	std::vector<float> f;         // float copy (valid if fExact)
	bool fExact = false;
	bool fReady = false;
	std::mutex fMutex;

	const float* floatCopy(int threads); // NULL unless every value is a float
};

class MicrographHandler
{
	public:

	MicrographHandler();
	

		int nr_omp_threads, firstFrame, lastFrame;
		double movie_angpix, coords_angpix, data_angpix, hotCutoff;
		int eer_upsampling, eer_grouping;
	
		bool debug, saveMem, ready;
	
		std::string corrMicFn;
	
		gravis::t2Vector<int> micrograph_size;


	// initialise corrected/uncorrected micrograph dictionary, then
	// load first movie (or read corrected_micrographs.star) to obtain:
	//   fc, micrograph_xsize, micrograph_ysize, motionEstimator.dosePerFrame
	void init(
		// in:
		const std::vector<MetaDataTable>& mdts,
		bool verb,
		int nr_omp_threads,
		// out:
		int& fc,
		double& dosePerFrame,
		std::string& metaFn);

	void validatePixelSize(RFLOAT angpix) const;

	// Fast single-pass "general"-block-only scan of micrograph metadata STAR files:
	// frame_counts[m] = n_frames (>= 0) if metaFn and movieFn both exist,
	//                 = -1 if metaFn or movieFn is missing,
	//                 = -2 if metaFn exists but lacks required general fields.
	void scanMicrographsFast(
		const std::vector<MetaDataTable>& mdts,
		std::vector<int>& frame_counts,
		std::vector<std::string>& movie_fns,
		int nr_threads) const;

	// remove movies from the list for which either the meta-star or the movie itself is missing
	std::vector<MetaDataTable> cullMissingMovies(
		const std::vector<MetaDataTable>& mdts, int verb);

	// find the greatest number of frames available in all micrographs
	void findLowestFrameCount(
		const std::vector<MetaDataTable>& mdts, int verb);

	// find all movies of sufficient length
	std::vector<MetaDataTable> findLongEnoughMovies(
		const std::vector<MetaDataTable>& mdts,
		int fc, int verb);

	// Open a single-open streaming movie session (reusing EERRenderer for gain loading,
	// caching Micrograph + base defect mask + DefectPlan, optionally consuming prefetched
	// or alternating-mode random-access payloads).
	void openMovieStream(
		const MetaDataTable& mdt,
		int frame0,
		int fc,
		MovieLoader::MovieStreamSession& session,
		int num_threads,
		Micrograph* out_micrograph = NULL,
		bool allow_cache_reuse = true,
		MovieLoader::AsyncMoviePrefetcher* prefetcher = NULL);

	// Build a lightweight prefetch request for the next micrograph (reads only "general" block; never throws).
	bool buildPrefetchRequest(
		const MetaDataTable& mdt,
		int frame0,
		int fc,
		MovieLoader::AsyncMoviePrefetcher::Request& req) const;

	// Alternating --B_parts > 0 mode handle cache (raw TIFF/MRC bytes or EERRenderer ONLY;
	// NEVER CompressedMRCReader and NEVER whitened movie).
	void cacheMovieFromSession(const MovieLoader::MovieStreamSession& session);
	void clearMovieCache();

	// load a movie and extract all particles
	// returns a per-particle vector of per-frame images of size (s/2+1) x s
	std::vector<std::vector<Image<Complex>>> loadMovie(
		const MetaDataTable& mdt, int s, double angpix, 
		std::vector<ParFourierTransformer>& fts,
		const std::vector<std::vector<gravis::d2Vector>>* offsets_in = 0,
		std::vector<std::vector<gravis::d2Vector>>* offsets_out = 0,
		double data_angpix = -1,
		int single_frame_relative_index = -1, // if this isn't negative, return a single frame for all particles
		MovieLoader::AsyncMoviePrefetcher* prefetcher = NULL,
		bool cache_for_recomb = false);

	/* Write the initial tracks of particles at 'pos' into 'tracks_out' 
	   (by interpolating  the polynomial motionCor2 model).
	   If 'unregGlob' is set, also write the global component of motion into 'globalComponent_out'.*/
	void loadInitialTracks(
		const MetaDataTable& mdt, 
		double angpix, 
		const std::vector<gravis::d2Vector>& pos,
		std::vector<std::vector<gravis::d2Vector>>& tracks_out,
		bool unregGlob, 
		std::vector<gravis::d2Vector>& globalComponent_out);

	std::string getMicrographMetadataFilename(
			const MetaDataTable& mdt,
			bool die_on_error) const;

	Micrograph loadMicrographMetadata(
			const MetaDataTable& mdt,
			bool die_on_error);

	std::string getMovieFilename(
			const MetaDataTable& mdt, bool die_on_error = true);
	
	std::string getMetaName(
			std::string micName, bool die_on_error = true) const;

	// CPU polishing engine (relion-opt POL-M10/M11): resolve one movie's file,
	// gain and defect mask without decoding frames. The movie STAR is parsed and
	// the defect mask (defect file + hot pixels + zero-gain pixels) built once
	// per movie; the gain is shared process-wide. Afterwards cpuGainRef() /
	// cpuDefectMask() hold this movie's corrections. Copies of this handler
	// (one per concurrent worker) keep independent per-movie state.
	bool prepareMovieSource(
		const MetaDataTable& mdt, FileName& readFn,
		bool& hasGain, bool& hasDefect, bool& isEER);

	Image<RFLOAT>& cpuGainRef() { return cpuGain->img; }
	MovieGain* cpuGainEntry() { return cpuGain.get(); }
	MultidimArray<bool>& cpuDefectMask() { return cpuMask; }
	// changes whenever the defect mask is rebuilt or augmented (process-wide unique)
	long cpuDefectMaskGeneration() const { return cpuMaskGen; }
	// canonical (metadata) movie filename of the last prepared movie
	const std::string& cpuMovieName() const { return cpu_movieFn; }

	// wall time spent decoding / extracting in the stock reader (phase reports)
	double timeRead = 0.0, timeExtract = 0.0;

	protected:

		// CPU polishing engine state (prepareMovieSource)
		std::shared_ptr<MovieGain> cpuGain;
		MultidimArray<bool> cpuMask;
		long cpuMaskGen = 0;
		std::string cpu_metaFn, cpu_movieFn, cpu_gainFn, cpu_loadedGainFn;
		bool cpu_hasDefect = false, cpu_isEER = false, cpu_maskNeedsGain = false;
		int cpu_eerUpsampling = -1, cpu_eerGrouping = -1;

		static std::shared_ptr<MovieGain> sharedGain(const std::string& fn);
		static void findZeroGain(MovieGain& g);
		static long nextDefectMaskGeneration();

		Image<RFLOAT> lastGainRef;
		std::shared_ptr<MovieGain> streamGain;
		MultidimArray<bool> lastDefectMask;
		MovieLoader::DefectPlan lastDefectPlan;
		std::string last_gainFn, last_movieFn;
		std::string last_defect_movieFn, last_defect_gainFn, last_defect_fn;
		bool last_defect_isEER;

		// Cached base defect mask (fnDefect + zero-gain pixels, without per-micrograph hotpixels)
		MultidimArray<bool> baseDefectMask;
		MovieLoader::DefectPlan baseDefectPlan;
		std::string base_defect_gainFn, base_defect_fn;
		int base_defect_w, base_defect_h;
		bool base_defect_isEER, base_defect_valid;

		// Cached Micrograph metadata (avoids re-parsing STAR between loadMovie & loadInitialTracks)
		Micrograph lastMicrograph;
		std::string last_metaFn;
		bool last_micrograph_valid;

		// Alternating --B_parts > 0 mode reusable movie payload
		MovieLoader::ReusableMoviePayload cached_payload_;
	
		std::map<std::string, std::string> mic2meta;

	void loadInitial(
			const std::vector<MetaDataTable>& mdts, bool verb,
			int& fc, double& dosePerFrame, std::string& metaFn);

	int determineFrameCount(
			const MetaDataTable& mdt);

	bool isMoviePresent(
			const MetaDataTable& mdt, bool die_on_error = true);
};

#endif
