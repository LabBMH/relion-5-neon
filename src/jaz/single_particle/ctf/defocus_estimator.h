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

#ifndef DEFOCUS_ESTIMATOR_H
#define DEFOCUS_ESTIMATOR_H

#include <src/image.h>
#include <src/jaz/single_particle/ctf/modular_ctf_optimisation.h>

class IOParser;
class ReferenceMap;
class ObservationModel;
struct CudaCtfRefineContext;

class DefocusEstimator
{
	public:
		
		DefocusEstimator();
		
		
		void read(IOParser& parser, int argc, char *argv[]);

        void init(
				int verb, int nr_omp_threads,
				bool debug, bool diag,
				std::string outPath,
				ReferenceMap* reference,
				ObservationModel* obsModel,
				bool write_temp_files = true);
		
		
		// Fit defocus for all particles on one micrograph
		void processMicrograph(
				long g, MetaDataTable& mdt, 
				const std::vector<Image<Complex>>& obs,
				const std::vector<Image<Complex>>& pred);

		// Fit defocus using pre-extracted compact (P2, OP, O2_sum) arrays (e.g. from GPU Tier 2)
		void processMicrographCompact(
				long g, MetaDataTable& mdt,
				const std::vector<int>& partOg,
				const std::vector<size_t>& partOffsets,
				std::vector<double>&& compactP2,
				std::vector<double>&& compactOP,
				std::vector<double>&& partO2Sum,
				CudaCtfRefineContext* gpuCtx = nullptr,
				const std::vector<Image<Complex>>* obsOpt = nullptr,
				const std::vector<Image<Complex>>* predOpt = nullptr);

		const std::vector<ModularCtfOptimisation::ActivePixelsByGroup>& getActivePixelsByGroup() const
		{
			return activeByGroup;
		}
		bool needsFullObsPred() const
		{
			return bruteForcePre || bruteForcePost || bruteForceOnly;
		}
		bool isBruteForceOnly() const
		{
			return bruteForceOnly;
		}
		bool isScalePerMicrograph() const;
		const std::string& getFittingMode() const
		{
			return fittingMode;
		}
		std::string getEffectiveFittingMode() const;
		bool hasRegularizationFlags() const
		{
			return regDefocusPlane || regDefocusSigma >= 0.0;
		}
		bool isRegularizationEffective() const
		{
			return regSoftEffective || regPlaneEffective;
		}
		bool useTiltPrior() const
		{
			return regDefocusUseTiltPrior;
		}
		bool isAutoIceSigma() const
		{
			return regSoftEffective && regDefocusSigma == 0.0;
		}
	
		// Write PostScript file with per-particle defocus 
		// plotted onto micrograph in blue-red color scale
		void writeEPS(const MetaDataTable &mdt);
		
		// Has this mdt been processed already?
		bool isFinished(const MetaDataTable& mdt);
		
		
	private:
		
		// cmd. line options (see read()):
		double defocusRange, kmin;	
		int max_iters;
		bool fitAstigmatism, bruteForcePre, bruteForcePost, bruteForceOnly;
		std::string fittingMode;

		// Spatial defocus regularization options (opt-in; OFF by default)
		double regDefocusSigma;
		bool regDefocusPlane;
		int regDefocusMinParticles;
		bool regDefocusUseTiltPrior;
		bool regSoftEffective;
		bool regPlaneEffective;
		
		// set at init:
		int verb, nr_omp_threads;
		bool debug, diag, write_temp_files;
		std::string outPath;
		
		std::vector<int> s, sh;
		std::vector<double> angpix;		
		std::vector<Image<RFLOAT> > freqWeights;
		std::vector<ModularCtfOptimisation::ActivePixelsByGroup> activeByGroup;
		
		ReferenceMap* reference;
		ObservationModel* obsModel;
		
		bool ready;

		void runDefocusOptimisation(
				ModularCtfOptimisation& mco,
				MetaDataTable& mdt,
				std::vector<double>& x0);
		
		void bruteForceFit(
				long g, MetaDataTable& mdt, 
				const std::vector<Image<Complex>>& obs,
				const std::vector<Image<Complex>>& pred,
				std::string tag);
		
};

#endif
