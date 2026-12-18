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

#ifndef TILT_ESTIMATOR_H
#define TILT_ESTIMATOR_H

#include <src/image.h>

class IOParser;
class ReferenceMap;
class ObservationModel;

class TiltEstimator
{
	public:

		TiltEstimator();


		void read(IOParser& parser, int argc, char *argv[]);

		void init(
				int verb, int nr_omp_threads,
				bool debug, bool diag, std::string outPath,
				ReferenceMap* reference, ObservationModel* obsModel,
				bool write_temp_files = true);

		// Compute per-pixel information for one micrograph
		void processMicrograph(
				long g, MetaDataTable& mdt,
				const std::vector<Image<Complex>>& obs,
				const std::vector<Image<Complex>>& pred,
				bool do_ctf_padding = false);

		// Sum up per-pixel information from all micrographs,
		// then fit beam-tilt model to the per-pixel fit
		void parametricFit(
				const std::vector<MetaDataTable>& mdts,
				MetaDataTable& optOut, std::vector <FileName> &fn_eps);

		// Has this mdt been processed already?
		bool isFinished(const MetaDataTable& mdt);

		// RAM-mode & GPU/MPI helpers
		int getNumOpticsGroups() const { return static_cast<int>(s.size()); }
		std::vector<int>& getRamGroupUsed() { return groupUsed_ram; }
		void getRamBuffers(int og, Complex*& xyPtr, RFLOAT*& wPtr, size_t& count);
		void markRamGroupUsed(int og);
		void writeMicrographResults(
				const MetaDataTable& mdt, int og,
				const Image<Complex>& xyAccSum,
				Image<RFLOAT>& wAccSum) const;


	private:

		// cmd. line options (see read())
		double kmin;
		int aberr_n_max;
		double xring0, xring1;

		// parameters obtained through init()
		int verb, nr_omp_threads;
		bool debug, diag, write_temp_files, ready;
		std::string outPath;

		std::vector<int> s, sh;
		std::vector<double> angpix;

		// RAM-mode per-optics-group accumulators (used when !write_temp_files)
		std::vector<Image<Complex>> xyAcc_ram;
		std::vector<Image<RFLOAT>> wAcc_ram;
		std::vector<int> groupUsed_ram;

		// Persistent per-thread workspaces reused across micrographs
		std::vector<Image<Complex>> tl_xyAcc;
		std::vector<Image<RFLOAT>> tl_wAcc;
		std::vector<Image<RFLOAT>> tl_ctfImg;

		ReferenceMap* reference;
		ObservationModel* obsModel;

};

#endif
