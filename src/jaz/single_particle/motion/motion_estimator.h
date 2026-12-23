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

#ifndef MOTION_ESTIMATOR_H
#define MOTION_ESTIMATOR_H

#include <src/image.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/math/Gaussian_process.h>
#include <cstddef>
#include <set>
#include <string>
#include <vector>

class IOParser;
class ParFourierTransformer;
class ReferenceMap;
class ObservationModel;
class MicrographHandler;

class M11FitLoader;
struct M11FastObs;

#ifdef _CUDA_ENABLED
struct CudaMotionPass1Context;
#endif

class MotionEstimator
{
    public:

        MotionEstimator();
        ~MotionEstimator();


        void read(IOParser& parser, int argc, char *argv[]);

        void init(int verb, int fc, int nr_omp_threads,
                  bool debug, std::string outPath,
                  ReferenceMap* reference,
                  ObservationModel* obsModel,
                  MicrographHandler* micrographHandler);

        void configureGpu(bool do_gpu, int gpu_dev_id, size_t min_free_gpu_bytes);
        void releaseGpu();
        void setCacheLastMovieForRecomb(bool enable);

        void process(const std::vector<MetaDataTable> &mdts, long g_start, long g_end, bool do_update_FCC);
        void processList(const std::vector<MetaDataTable> &mdts, const std::vector<long>& mg_indices, bool do_update_FCC);


        // load micrograph from mdt and compute all data required for the optimization;
        // positions, initialTracks and globComp need to have the right sizes already (pc, pc*fc, fc)
        // (also used by MotionParamEstimator)
        void prepMicrograph(
            // in:
            const MetaDataTable& mdt, std::vector<ParFourierTransformer>& fts,
			const std::vector<Image<RFLOAT>>& dmgWeight,
			int ogmg,
            // out:
            std::vector<std::vector<Image<Complex>>>& movie,
            std::vector<std::vector<Image<RFLOAT>>>& movieCC,
            std::vector<gravis::d2Vector>& positions,
            std::vector<std::vector<gravis::d2Vector>>& initialTracks,
            std::vector<gravis::d2Vector>& globComp);

        // perform the actual optimization (also used by MotionParamEstimator)
        std::vector<std::vector<gravis::d2Vector>> optimize(
            const std::vector<std::vector<Image<double>>>& movieCC,
            const std::vector<std::vector<gravis::d2Vector>>& inTracks,
            double sig_vel_px, double sig_acc_px, double sig_div_px,
            const std::vector<gravis::d2Vector>& positions,
            const std::vector<gravis::d2Vector>& globComp,
            int threads_override = -1,
            const GaussianProcess::UnitEigenDecomp* cachedUnitDecomp = NULL) const;

        // direct float-valued CC optimization (zero float->double CC copy!)
        std::vector<std::vector<gravis::d2Vector>> optimize(
            const std::vector<std::vector<Image<float>>>& movieCC,
            const std::vector<std::vector<gravis::d2Vector>>& inTracks,
            double sig_vel_px, double sig_acc_px, double sig_div_px,
            const std::vector<gravis::d2Vector>& positions,
            const std::vector<gravis::d2Vector>& globComp,
            int threads_override = -1,
            const GaussianProcess::UnitEigenDecomp* cachedUnitDecomp = NULL) const;

        bool usesExpKernel() const { return expKer; }
        int getMaxEDs() const { return maxEDs; }

	std::vector<Image<RFLOAT>> computeDamageWeights(int opticsGroup);
		
        bool isReady();

        double getDosePerFrame();
        void proposeDosePerFrame(double dpf, std::string metaFn, int verb);

		double getCCPad();

		static std::vector<bool> findUnfinishedJobs(
                const std::vector<MetaDataTable>& mdts, std::string path);

        // translates the given parameters (in A or A/dose) into pixels
        // done in one place to ensure consistency
        double normalizeSigVel(double sig_vel, double angpix);
        double normalizeSigDiv(double sig_div, double angpix);
        double normalizeSigAcc(double sig_acc, double angpix);
		
		int getVerbosity();
		void setVerbosity(int v);

        // In-RAM Pass 1 FCC accumulators (for zero-disk MPI_Reduce into FrameRecombiner)
        void resetRamFcc();
        bool hasRamFcc() const { return !ramFccRoots.empty(); }
        int getRamFccShRef() const { return sh_ref; }
        int getRamFccFc() const { return fc; }
        const std::vector<double>& getRamFccData() const { return ramFccData; }
        const std::vector<double>& getRamFccWgh0() const { return ramFccWgh0; }
        const std::vector<double>& getRamFccWgh1() const { return ramFccWgh1; }
        const std::set<std::string>& getRamFccRoots() const { return ramFccRoots; }

        // CPU polishing engine (cpu_polish_fit.cpp): concurrent micrograph
        // workers inside one rank; FrameRecombiner follows the same options.
        static int cpuEngineMode(); // 0=neon, 1=hardened PR#2 (default), 2=live self-check
        static bool cpuEngineEnabled();
        static int resolveWorkerCount(int option, int nthreads, int localRanks, long items);

        struct CpuPolishRamParams
        {
            long max_pc = 0;
            int fc = 0;
            int box_s = 0;        // s (Pass 1) or s_out (Pass 2)
            int sqMg = 0;         // movie extraction window size
            long frame_w = 0;
            long frame_h = 0;
            int crop_radius = 64; // Pass 1 only (0 = full box_s)
            int threads_total = 1;
            bool is_recombine = false;
        };
        static uint64_t estimatePerWorkerPeakRamBytes(const CpuPolishRamParams& p, int K);
        static int capWorkersByRamBudget(
            int requestedK, const CpuPolishRamParams& p,
            uint64_t availPerRankBytes, bool saveMem = false);

        struct CpuFitSummary
        {
            static constexpr int kNumPhases = 16;
            bool used = false;
            long long movies = 0;
            long long particles = 0;
            long long evals = 0;
            long long retries = 0;
            double wall_sec = 0.0;
            double cpu_sec = 0.0;
            double phase_sec[kNumPhases] = {};

            void reset()
            {
                used = false;
                movies = 0;
                particles = 0;
                evals = 0;
                retries = 0;
                wall_sec = 0.0;
                cpu_sec = 0.0;
                for (int i = 0; i < kNumPhases; i++) phase_sec[i] = 0.0;
            }
        };

        void setMpiContext(int rank, int size)
        {
            mpi_rank = (rank >= 0) ? rank : 0;
            mpi_size = (size > 0) ? size : 1;
        }
        int getMpiRank() const { return mpi_rank; }
        int getMpiSize() const { return mpi_size; }
        void resetCpuFitSummary() { cpu_fit_summary.reset(); }
        const CpuFitSummary& getCpuFitSummary() const { return cpu_fit_summary; }
        static void formatCpuFitSummary(
            const CpuFitSummary& summary, int mpi_size, int active_ranks,
            std::string& line1, std::string& line2);

        int getMgWorkersOption() const { return mg_workers; }
        const std::string& getMgBindOption() const { return mg_bind; }
        int getLocalMpiRanks() const { return local_mpi_ranks; }
        int getLocalMpiRank() const { return local_mpi_rank; }
        void setLocalMpiRanks(int n, int rank = 0)
        {
            local_mpi_ranks = (n > 0) ? n : 1;
            local_mpi_rank = (rank >= 0 && rank < local_mpi_ranks) ? rank : 0;
        }


    protected:

            bool paramsRead, ready;

            // read from cmd line
            int maxEDs, maxIters, globOffMax, group;

            // CPU polishing engine options
            int mg_workers, cc_crop_radius, local_mpi_ranks, local_mpi_rank;
            int mpi_rank, mpi_size;
            std::string mg_bind;
            CpuFitSummary cpu_fit_summary;

            bool unregGlob, globOff, cutoffOut,
                diag, expKer, global_init, debugOpt,
				params_scaled_by_dose;

            double dmga, dmgb, dmgc, dosePerFrame,
                sig_vel, sig_div, sig_acc, optEps,
				cc_pad;
			
			std::string paramsFn;

			// @TODO: allow for varying fc (frame count)
            // set at init
            int fc, verb, nr_omp_threads, s_ref, sh_ref;
			std::vector<int> s, sh;
			
			double angpix_ref;
            std::vector<double> angpix;			
            bool debug, no_whitening, all_groups;
			
			std::vector<std::vector<Image<RFLOAT>>> damageWeights;

            std::string outPath;

            ReferenceMap* reference;
            ObservationModel* obsModel;
            MicrographHandler* micrographHandler;

            // Alternating --B_parts > 0 mode handle cache toggle
            bool cache_last_movie_for_recomb;

            // In-RAM FCC accumulators (row-major [f * sh_ref + x], float-quantized per-mg)
            std::vector<double> ramFccData, ramFccWgh0, ramFccWgh1;
            std::set<std::string> ramFccRoots;

            // Opt-in GPU state (ZERO CUDA calls unless do_gpu == true)
            bool do_gpu;
            int gpu_dev_id;
            size_t min_free_gpu_bytes;
            bool gpu_disabled_after_fail;
            int gpu_ctx_sqMg, gpu_ctx_s, gpu_ctx_s2, gpu_ctx_fc;
            int gpu_batch_p;
#ifdef _CUDA_ENABLED
            CudaMotionPass1Context* gpu_ctx;
#endif


        void updateFCC(
            const std::vector<std::vector<Image<Complex>>>& movie,
            const std::vector<std::vector<gravis::d2Vector>>& tracks,
            const MetaDataTable& mdt,
            std::vector<Image<RFLOAT>>& tables,
            std::vector<Image<RFLOAT>>& weights0,
            std::vector<Image<RFLOAT>>& weights1);
		
		void writeFCC(
			const std::vector<Image<RFLOAT>>& fccData,
			const std::vector<Image<RFLOAT>>& fccWeight0,
			const std::vector<Image<RFLOAT>>& fccWeight1,
			std::string fn_root);

        void writeFCCFromFlat(
            const std::vector<double>& fccDataFlat,
            const std::vector<double>& fccWgh0Flat,
            const std::vector<double>& fccWgh1Flat,
            std::string fn_root);

        // the two halves of writeFCCFromFlat: write the three FCC files /
        // add the float-quantised sums to the in-RAM accumulators
        void writeFCCFiles(
            const std::vector<double>& fccDataFlat,
            const std::vector<double>& fccWgh0Flat,
            const std::vector<double>& fccWgh1Flat,
            const std::string& fn_root) const;
        void accumulateRamFcc(
            const std::vector<double>& fccDataFlat,
            const std::vector<double>& fccWgh0Flat,
            const std::vector<double>& fccWgh1Flat,
            const std::string& fn_root);

        // ---- CPU polishing engine (cpu_polish_fit.cpp, m11_fast_fit.cpp) ----
        // Returns true if processed, false to delegate to Neon's sequential streaming path.
        bool processListCpu(
            const std::vector<MetaDataTable>& mdts, const std::vector<long>& mg_indices, bool do_update_FCC);

        void splitFccFlat(
            const std::vector<Image<RFLOAT>>& tables,
            const std::vector<Image<RFLOAT>>& weights0,
            const std::vector<Image<RFLOAT>>& weights1,
            std::vector<double>& d, std::vector<double>& w0, std::vector<double>& w1) const;

        void prepMicrographInternal(
            const MetaDataTable& mdt, std::vector<ParFourierTransformer>& fts,
            const std::vector<Image<RFLOAT>>& dmgWeight,
            int ogmg,
            MicrographHandler& mh,
            M11FitLoader* m11Loader,
            int nthreads,
            int cropRadius,
            std::vector<std::vector<Image<Complex>>>& movie,
            std::vector<std::vector<Image<RFLOAT>>>& movieCC,
            std::vector<gravis::d2Vector>& positions,
            std::vector<std::vector<gravis::d2Vector>>& initialTracks,
            std::vector<gravis::d2Vector>& globComp,
            std::vector<std::vector<gravis::t2Vector<int>>>& cropOrigins,
            bool& usedCrop,
            std::vector<double>& sigma2Out);

        bool m11FastSupported() const;

        // Done: tracks/FCC computed; Unsupported: input not handled by the
        // fast loader (exact loader or stock reader next); LoadFailed: reading
        // failed (stock reader next, which reports/skips as stock does)
        enum class M11FastResult { Done, Unsupported, LoadFailed };

        M11FastResult m11FastFit(
            const MetaDataTable& mdt, int ogmg,
            MicrographHandler& mh, M11FitLoader& loader, M11FastObs& obs,
            int nthreads, int cropRadius, bool do_update_FCC,
            std::vector<gravis::d2Vector>& positions,
            std::vector<std::vector<gravis::d2Vector>>& tracksOut, bool& hasNaNs,
            Image<RFLOAT>& table, Image<RFLOAT>& weight0, Image<RFLOAT>& weight1);

        std::vector<std::vector<gravis::d2Vector>> optimizeInternal(
            const std::vector<std::vector<Image<double>>>& movieCC,
            const std::vector<std::vector<gravis::d2Vector>>& inTracks,
            double sig_vel_px, double sig_acc_px, double sig_div_px,
            const std::vector<gravis::d2Vector>& positions,
            const std::vector<gravis::d2Vector>& globComp,
            int nthreads,
            const std::vector<std::vector<gravis::t2Vector<int>>>* cropOrigins,
            bool* outOfBounds) const;

        std::vector<std::vector<gravis::d2Vector>> optimizeInternal(
            const std::vector<std::vector<Image<float>>>& movieCC,
            const std::vector<std::vector<gravis::d2Vector>>& inTracks,
            double sig_vel_px, double sig_acc_px, double sig_div_px,
            const std::vector<gravis::d2Vector>& positions,
            const std::vector<gravis::d2Vector>& globComp,
            int nthreads,
            const std::vector<std::vector<gravis::t2Vector<int>>>* cropOrigins,
            bool* outOfBounds) const;

		void writeTracks(
            const std::vector<std::vector<gravis::d2Vector>>& tracks,
			double angpix_mg,
            const std::vector<gravis::d2Vector>& positions,
            std::string fn_root, double visScale);

        void finalizeInitialTracksFromCC(
            const MetaDataTable& mdt,
            int ogmg,
            const std::vector<std::vector<Image<RFLOAT>>>& movieCC,
            std::vector<std::vector<gravis::d2Vector>>& myInitialTracks,
            std::vector<gravis::d2Vector>& myGlobComp);

#ifdef _CUDA_ENABLED
        bool ensureGpuPass1Context(int ogmg);
#endif

        static bool isJobFinished(std::string filenameRoot);

};

#endif
