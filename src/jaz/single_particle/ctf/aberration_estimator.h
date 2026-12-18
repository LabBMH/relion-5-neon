#ifndef ABERRATION_ESTIMATOR_H
#define ABERRATION_ESTIMATOR_H

#include <src/image.h>

class IOParser;
class ReferenceMap;
class ObservationModel;

class AberrationEstimator
{
	public:

		AberrationEstimator();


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
				const std::vector<Image<Complex>>& pred);

		// Sum up per-pixel information from all micrographs,
		// then fit symmetric-aberration model to the per-pixel fit
		void parametricFit(
				const std::vector<MetaDataTable>& mdts,
				MetaDataTable& optOut, std::vector <FileName> &fn_eps);

		// Has this mdt been processed already?
		bool isFinished(const MetaDataTable& mdt);

		// RAM-mode & GPU/MPI helpers
		int getNumOpticsGroups() const { return static_cast<int>(s.size()); }
		std::vector<int>& getRamGroupUsed() { return groupUsed_ram; }
		void getRamBuffers(
				int og,
				RFLOAT*& AxxPtr, RFLOAT*& AxyPtr, RFLOAT*& AyyPtr,
				RFLOAT*& bxPtr, RFLOAT*& byPtr,
				size_t& count);
		void markRamGroupUsed(int og);
		void writeMicrographResults(
				const MetaDataTable& mdt, int og,
				Image<RFLOAT>& AxxSum, Image<RFLOAT>& AxySum, Image<RFLOAT>& AyySum,
				Image<RFLOAT>& bxSum, Image<RFLOAT>& bySum) const;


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
		std::vector<Image<RFLOAT>> AxxAcc_ram, AxyAcc_ram, AyyAcc_ram, bxAcc_ram, byAcc_ram;
		std::vector<int> groupUsed_ram;

		// Persistent per-thread workspaces reused across micrographs
		std::vector<Image<RFLOAT>> tl_Axx, tl_Axy, tl_Ayy, tl_bx, tl_by;

		ReferenceMap* reference;
		ObservationModel* obsModel;

};

#endif
