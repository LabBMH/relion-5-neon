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

#ifndef FRAME_RECOMBINER_H
#define FRAME_RECOMBINER_H

#include <src/image.h>
#include <src/jaz/gravis/t2Vector.h>
#include <cstddef>
#include <vector>
#include <string>

class IOParser;
class ObservationModel;
class MicrographHandler;
class ReferenceMap;
class MotionEstimator;

#ifdef _CUDA_ENABLED
struct CudaMotionPass2Context;
#endif

class FrameRecombiner
{
	public:

		FrameRecombiner();
		~FrameRecombiner();

		
		void read(IOParser& parser, int argc, char *argv[]);

		void init(const std::vector<MetaDataTable>& allMdts,
		          int verb, int s_ref, int fc, 
		          double maxFreq, double angpix_ref,
		          int nr_omp_threads,
		          std::string outPath, bool debug,
		          ReferenceMap* reference,
		          ObservationModel* obsModel,
		          MicrographHandler* micrographHandler,
		          int mpi_rank = 0,
		          int mpi_size = 1,
		          const MotionEstimator* motionEst = NULL);

		void configureGpu(bool do_gpu, int gpu_dev_id, size_t min_free_gpu_bytes);
		void releaseGpu();
		
		void process_old(const std::vector<MetaDataTable>& mdts, long g_start, long g_end);
		void process(const std::vector<MetaDataTable>& mdts, long g_start, long g_end);
		void processList(const std::vector<MetaDataTable>& mdts, const std::vector<long>& mg_indices);

		// CPU polishing engine (cpu_polish_recombine.cpp): concurrent movie
		// workers inside the rank, following the fitting workers (--mg_workers,
		// --mg_bind and the node's local MPI ranks) unless --recomb_workers is set.
		void setConcurrency(int mgWorkers, const std::string& mgBind, int localRanks, int localRank);
		void process_new(const std::vector<MetaDataTable>& mdts, long g_start, long g_end);

		bool doingRecombination();
		
		// has a max. freq. parameter been supplied?
		bool outerFreqKnown();

		std::vector<bool> findUnfinishedJobs(const std::vector<MetaDataTable>& mdts,
		                                              std::string path);
		
		double getOutputPixelSize(int opticsGroup);
		int getOutputBoxSize(int opticsGroup);
		std::string getOutputSuffix();
		bool isCtfMultiplied(int opticsGroup);
		
		int getVerbosity();
		void setVerbosity(int v);

		struct CpuRecombineSummary
		{
			static constexpr int kNumPhases = 7;
			bool used = false;
			long long movies = 0;
			long long fast_movies = 0;
			long long particles = 0;
			double wall_sec = 0.0;
			double cpu_sec = 0.0;
			double phase_sec[kNumPhases] = {}; // decode, defect, extract, sum, stock, finalize, write

			void reset()
			{
				used = false;
				movies = 0;
				fast_movies = 0;
				particles = 0;
				wall_sec = 0.0;
				cpu_sec = 0.0;
				for (int i = 0; i < kNumPhases; i++) phase_sec[i] = 0.0;
			}
		};

		void resetCpuRecombineSummary() { cpu_recomb_summary.reset(); }
		const CpuRecombineSummary& getCpuRecombineSummary() const { return cpu_recomb_summary; }
		static void formatCpuRecombineSummary(
			const CpuRecombineSummary& summary, int mpi_size, int active_ranks,
			std::string& line1, std::string& line2);

		
	protected:
		// read from cmd. line:
		bool doCombineFrames, bfac_diag, do_ctf_multiply, do_recenter, write_float16;
		int k0, k1, box_arg, scale_arg, crop_arg;
		double k0a, k1a, recenter_x, recenter_y, recenter_z;
		std::string bfacFn, suffix;

		// set at init:
		int s_ref, sh_ref, fc;
		std::vector<int> s_mov, s_out, sh_out;
		std::vector<RFLOAT> data_angpix;
		int verb, nr_omp_threads;
		int mpi_rank, mpi_size;
		std::string outPath;
		bool debug;
		double angpix_ref, maxFreq;
		std::vector<double> angpix_out;

		ReferenceMap* reference;
		ObservationModel* obsModel;
		MicrographHandler* micrographHandler;

		// Opt-in GPU state (keyed by sqMg, s_out, out_size, fc)
		bool do_gpu;
		int gpu_dev_id;
		size_t min_free_gpu_bytes;
		bool gpu_disabled_after_fail;
		int gpu_ctx_sqMg, gpu_ctx_s_out, gpu_ctx_out_size, gpu_ctx_fc;
		int gpu_batch_p, gpu_max_pc;
#ifdef _CUDA_ENABLED
		CudaMotionPass2Context* gpu_ctx;
		bool ensureGpuPass2Context(int sqMg, int s_out_mg, int out_size);
#endif

		// computed by weightsFromFCC or weightsFromBfacs:
		std::vector<std::vector<Image<RFLOAT>>> freqWeights;

		std::vector<Image<RFLOAT>> weightsFromFCC(const std::vector<MetaDataTable>& allMdts,
		                                          int s, double angpix, std::string og_name);
		
		std::vector<Image<RFLOAT>> weightsFromBfacs(const std::vector<MetaDataTable>& allMdts,
		                                            int s, double angpix);

		bool isJobFinished(std::string filenameRoot);

		// Validate tracks before recombination (shared across GPU, sequential CPU, and CPU engine paths)
		static void validateTracks(
			const std::vector<std::vector<gravis::d2Vector>>& priorShift,
			int pc, int fc, const std::string& fn_root);

		// CPU polishing engine
		int recomb_workers = -1, mg_workers_fit = 0, local_ranks = 1, local_rank = 0;
		std::string mg_bind = "auto";
		CpuRecombineSummary cpu_recomb_summary;
		bool processListCpu(const std::vector<MetaDataTable>& mdts, const std::vector<long>& mg_indices);
		void resetCtfScaleForPremultiply(MetaDataTable& mdtOut, int pc) const;
		
		void recenterParticles(
				MetaDataTable& mdtOut,
				RFLOAT ref_angpix,
				RFLOAT coords_angpix);
};

#endif
