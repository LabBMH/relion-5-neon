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

#ifndef CTFFIND_RUNNER_H_
#define CTFFIND_RUNNER_H_

#include <glob.h>
#include <vector>
#include <string>
#include <stdlib.h>
#include <unistd.h>
#include <stdio.h>
#include <semaphore.h>
#include <src/metadata_table.h>
#include <src/image.h>
#include <src/time.h>
#include <src/jaz/single_particle/obs_model.h>
#include "src/jaz/tomography/tomogram_set.h"

struct OpticsCtfParams
{
	RFLOAT Cs;
	RFLOAT Voltage;
	RFLOAT AmplitudeContrast;
	RFLOAT angpix;
};

// Trivially copyable parsed CTF result struct (safe for MPI_Gatherv across ranks)
struct CtffindMicrographResult
{
	long int orig_index;
	int      valid;
	int      has_tilt;
	int      has_thickness;
	double   defU;
	double   defV;
	double   defAng;
	double   CC;
	double   HT;
	double   CS;
	double   AmpCnst;
	double   XMAG;
	double   DStep;
	double   maxres;
	double   valscore;
	double   phaseshift;
	double   icering;
	double   icepowerfrac;
	double   icekurtosis;
	double   tilt_axis;
	double   tilt_angle;
	double   ice_thickness;
};

struct CtffindBatchWorker;

class CtffindRunner
{
public:

	// I/O Parser
	IOParser parser;

	// Verbosity
	int verb;

	// Output rootname
	FileName fn_in, fn_out;

	// Estimate CTFs from rlnMicrographNameWithoutDoseWeighting instead of rlnMicrographName?
	bool do_use_without_doseweighting;

	// Filenames of all the micrographs to estimate the CTF from
	std::vector<FileName> fn_micrographs, fn_micrographs_ctf, fn_micrographs_all, fn_micrographs_ctf_all;

	// Optics groups for all micrographs
	std::vector<int> optics_group_micrographs, optics_group_micrographs_all;

	// Map from index in fn_micrographs -> index in fn_micrographs_all
	std::vector<long int> mic_to_all_idx;

	// Information about the optics groups
	ObservationModel obsModel;

	// Tilt movie index for each micrograph in a tilt serie (needed for converting back to tomographyExperiment)
	std::vector<RFLOAT> pre_exposure_micrographs, nominal_defocus_micrographs;
	std::vector<RFLOAT> pre_exposure_micrographs_all, nominal_defocus_micrographs_all;

	// Is this a tomography experiment?
	bool is_tomo;

	// Information about tomography experiment
	TomogramSet tomogramSet;

	// Use this search range (in A) around the nominal defocus value
	RFLOAT localsearch_nominal_defocus_range;

	// Exponential factor to decrease maxres per unit dose
	RFLOAT bfactor_dose;

	// Dimension of squared area of the micrograph to use for CTF estimation
	int ctf_win;

	// CTFFIND executable and shell
	FileName fn_ctffind_exe, fn_shell;

	// Is this ctffind4 / ctffind5?
	bool is_ctffind4;
	bool is_ctffind5;

	// Auto-detected CTFFIND version (major.minor.patch) & persistent batch-stdin support
	int  ctffind_ver_major;
	int  ctffind_ver_minor;
	int  ctffind_ver_patch;
	bool supports_batch_stdin;

	// Number of threads (--j)
	int nr_threads;

	// Use pre-calculated power spectra
	bool use_given_ps;

	// Calculate extra ice statistics when using pre-calculated power spectra
	bool do_extra_ice;

	// Calculate Thon rings from movies?
	bool do_movie_thon_rings;

	// Movie rootname
	FileName movie_rootname;

	// Number of movie frames to average
	int avg_movie_frames;

	// Estimate phaseshift from a phase-plate?
	bool do_phaseshift;

	// Min, max and step phase-shift
	RFLOAT phase_min, phase_max, phase_step;

	// Continue an old run: only estimate CTF if logfile WITH Final Values line does not yet exist, otherwise skip the micrograph
	bool continue_old;

	// Process at most this number of unprocessed micrographs
	long do_at_most;

	////// CTFFIND parameters
	// Size of the box to calculate FFTw
	RFLOAT box_size;

	// Minimum and maximum resolution (in A) to be taken into account
	RFLOAT resol_min, resol_max;

	// Defocus search parameters (in A, positive is underfocus)
	RFLOAT min_defocus, max_defocus, step_defocus;

	// Amount of astigmatism (in A)
	RFLOAT amount_astigmatism;

	// Voltage (kV)
	RFLOAT Voltage;

	// Spherical aberration
	RFLOAT Cs;

	// Amplitude contrast (e.g. 0.07)
	RFLOAT AmplitudeConstrast;

	// Magnification
	RFLOAT Magnification;

	RFLOAT angpix;

	// Resolution band for Rafa's ice ring statistics
	RFLOAT ice_min, ice_max;

	// Flag to only join results into a star file
	bool do_only_join_results;

	// Micrograph size (for Gctf check that all are equal size)
	int xdim, ydim;

	// Current working directory to make absolute-path symlinks (legacy CTFFIND 3)
	std::string currdir;

	// Disable "Slower, more exhaustive search?" in CTFFIND 4.1.5+
	bool do_fast_search;

	// CTFFIND 4.1.15+ / 5.0+ sample tilt search
	bool do_tilt_search;

	// CTFFIND 5.0+ ice thickness estimation (Thon-ring nodes)
	bool   do_thickness;
	bool   thickness_1d;
	bool   thickness_2d;
	RFLOAT thickness_res_min;
	RFLOAT thickness_res_max;
	bool   thickness_rounded_square;
	bool   thickness_downweight;

	// Which GPU devices to use?
	std::string gpu_ids;
	std::vector < std::vector < std::string > > allThreadIDs;
	int devCount;

	// In-memory results populated during run() / MPI_Gatherv to skip redundant NAS re-reads in joinCtffindResults()
	std::vector<CtffindMicrographResult> in_memory_results;

	// Per-process staging directory (/dev/shm/rctffind_<uid>_<pid> or /tmp fallback)
	std::string stage_dir;
	bool        stage_on_shm;

public:
	CtffindRunner();
	virtual ~CtffindRunner();

	// Read command line arguments
	void read(int argc, char **argv, int rank = 0);

	// Print usage instructions
	void usage();

	// Initialise some stuff after reading
	virtual void initialise(bool is_leader = true);

	// Execute all CTFFIND jobs to get CTF parameters
	virtual void run();

	// Harvest all CTFFIND results into a single STAR file
	void joinCtffindResults();

	void getMySearchParameters(long int imic, RFLOAT &def_min, RFLOAT &def_max, RFLOAT &maxres) const;

	// Version/capability detection and validation helpers
	void resolveCtffindExecutable();
	void probeCtffindExecutable();
	void validateCtffindOptions();
	bool ctffindHasTiltPrompt() const;
	bool ctffindHasThicknessPrompt() const;
	std::vector<OpticsCtfParams> extractOpticsParams() const;

	// Staging directory lifecycle & NAS IO throttling helpers
	static int getCtffindIoThreads();
	void initStageDir();
	void cleanupStageDir();

	// Persistent --batch-stdin worker lifecycle (must be spawned sequentially BEFORE OpenMP regions)
	CtffindBatchWorker* spawnBatchWorker(int inner_threads) const;
	void destroyBatchWorker(CtffindBatchWorker *worker) const;

	// Execute CTFFIND for a single micrograph
	void executeCtffind3(long int imic);

	// Execute CTFFIND 4.1+/5.0+ for a single micrograph (thread-safe overload with immutable optics + optional batch worker + IO semaphore)
	void executeCtffind4(long int imic);
	bool executeCtffind4(long int imic,
	                     const OpticsCtfParams &opt,
	                     int worker_slot,
	                     int inner_threads,
	                     CtffindBatchWorker *&batch_worker,
	                     sem_t *io_sem,
	                     CtffindMicrographResult *result_out = NULL);

	// Parse a CTFFIND 4.1+/5.0+ summary .txt + _avrot.txt directly (used both for /dev/shm parse and disk fallback)
	bool parseCtffind4Files(const FileName &fn_txt,
	                        const FileName &fn_avrot,
	                        const FileName &fn_ps_orig,
	                        RFLOAT opt_angpix,
	                        CtffindMicrographResult &res,
	                        bool do_warn = true) const;

	// Get micrograph metadata (backward-compatible signatures + struct overload)
	bool getCtffindResults(FileName fn_mic, RFLOAT &defU, RFLOAT &defV, RFLOAT &defAng, RFLOAT &CC,
			RFLOAT &HT, RFLOAT &CS, RFLOAT &AmpCnst, RFLOAT &XMAG, RFLOAT &DStep,
			RFLOAT &maxres, RFLOAT &valscore, RFLOAT &phaseshift, RFLOAT &icering, RFLOAT &icepowerfrac, RFLOAT &icekurtosis, bool do_warn = true);
	bool getCtffindResults(FileName fn_microot, const FileName &fn_mic_ctf_orig, RFLOAT opt_angpix, CtffindMicrographResult &res, bool do_warn = true);
	bool getCtffind3Results(FileName fn_mic, RFLOAT &defU, RFLOAT &defV, RFLOAT &defAng, RFLOAT &CC,
			RFLOAT &HT, RFLOAT &CS, RFLOAT &AmpCnst, RFLOAT &XMAG, RFLOAT &DStep,
			RFLOAT &maxres, RFLOAT &phaseshift, RFLOAT &valscore, bool do_warn = true);
	bool getCtffind4Results(FileName fn_mic, RFLOAT &defU, RFLOAT &defV, RFLOAT &defAng, RFLOAT &CC,
			RFLOAT &HT, RFLOAT &CS, RFLOAT &AmpCnst, RFLOAT &XMAG, RFLOAT &DStep,
			RFLOAT &maxres, RFLOAT &phaseshift, RFLOAT &icering, RFLOAT &icepowerfrac, RFLOAT &icekurtosis, bool do_warn = true);
	bool getCtffind4Results(FileName fn_microot, const FileName &fn_mic_ctf_orig, RFLOAT opt_angpix, CtffindMicrographResult &res, bool do_warn = true);

protected:
	// Shared STAR input loader used by both CtffindRunner::initialise and CtffindRunnerMpi::initialise
	void loadInputMicrographs(std::vector<FileName> &fn_mic_given_all,
	                          std::vector<FileName> &fn_mic_ctf_given_all,
	                          std::vector<int> &optics_group_given_all,
	                          std::vector<RFLOAT> &pre_exp_given_all,
	                          std::vector<RFLOAT> &nom_def_given_all);
	void createOutputDirectoriesAndLegacySymlinks();
};

#endif /* CTFFIND_RUNNER_H_ */
