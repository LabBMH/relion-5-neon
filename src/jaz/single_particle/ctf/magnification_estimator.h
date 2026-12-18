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

#ifndef MAG_ESTIMATOR_H
#define MAG_ESTIMATOR_H

#include <vector>
#include <string>

#include <src/complex.h>
#include <src/image.h>
#include <src/jaz/single_particle/volume.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/math/equation2x2.h>

class IOParser;
class ReferenceMap;
class ObservationModel;
class MetaDataTable;

class MagnificationEstimator
{
	public:

		MagnificationEstimator();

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
				const std::vector<Volume<gravis::t2Vector<Complex>>>& predGradient,
				bool do_ctf_padding = false);

		// Sum up per-pixel information from all micrographs,
		// then fit magnification model to the per-pixel fit
		void parametricFit(
				std::vector<MetaDataTable>& mdts,
				MetaDataTable& optOut, std::vector<FileName> &fn_eps);

		// Has this mdt been processed already?
		bool isFinished(const MetaDataTable& mdt);

		// RAM-mode & GPU/MPI helpers
		int getNumOpticsGroups() const { return static_cast<int>(s.size()); }
		std::vector<int>& getRamGroupUsed() { return groupUsed_ram; }
		void getRamBuffer(int og, double*& eqPtr, size_t& numDoubles);
		void markRamGroupUsed(int og);
		void writeMicrographResults(
				const MetaDataTable& mdt, int og,
				const Volume<Equation2x2>& magEq) const;


	private:

		// cmd. line options (see read())
		double kmin;
		bool adaptAstig, perMgAstig;

		// parameters obtained through init()
		int verb, nr_omp_threads;
		bool debug, diag, write_temp_files, ready;
		std::string outPath;

		std::vector<int> s, sh;
		std::vector<double> angpix;

		// RAM-mode per-optics-group accumulators (used when !write_temp_files)
		std::vector<Volume<Equation2x2>> magEqs_ram;
		std::vector<int> groupUsed_ram;

		// Persistent per-thread workspaces reused across micrographs
		std::vector<Volume<Equation2x2>> tl_magEqs;
		std::vector<Image<RFLOAT>> tl_ctfImg;

		ReferenceMap* reference;
		ObservationModel* obsModel;
};

#endif
