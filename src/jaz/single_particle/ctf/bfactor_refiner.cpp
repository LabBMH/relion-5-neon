#include "bfactor_refiner.h"
#include "ctf_refiner.h"

#include <omp.h>

#include <src/ctf.h>
#include <src/time.h>

#include <src/jaz/single_particle/obs_model.h>
#include <src/jaz/single_particle/reference_map.h>
#include <src/jaz/single_particle/fftw_helper.h>
#include <src/jaz/single_particle/image_log.h>
#include <src/jaz/single_particle/img_proc/filter_helper.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/single_particle/img_proc/image_op.h>
#include <src/jaz/single_particle/img_proc/radial_avg.h>


using namespace gravis;

BFactorRefiner::BFactorRefiner()
	:	write_temp_files(true), ready(false)
{}

void BFactorRefiner::read(IOParser &parser, int argc, char *argv[])
{
	perMicrograph = parser.checkOption("--bfac_per_mg",
		"Estimate B-factors per micrograph, instead of per particle");

	min_B = textToDouble(parser.getOption("--bfac_min_B",
		"Minimal allowed B-factor", "-30"));

	max_B = textToDouble(parser.getOption("--bfac_max_B",
		"Maximal allowed B-factor", "300"));

	min_scale = textToDouble(parser.getOption("--bfac_min_scale",
		"Minimal allowed scale-factor (essential for outlier rejection)", "0.2"));

	kmin = textToDouble(parser.getOption("--kmin_bfac",
		"Inner freq. threshold for B-factor estimation [Angst]", "30.0"));
}

void BFactorRefiner::init(
		int verb, int nr_omp_threads,
		bool debug, bool diag, std::string outPath,
		ReferenceMap *reference, ObservationModel *obsModel,
		bool write_temp_files)
{
	this->verb = verb;
	this->nr_omp_threads = (nr_omp_threads < 1) ? 1 : nr_omp_threads;

	this->debug = debug;
	this->diag = diag;
	this->write_temp_files = write_temp_files;
	this->outPath = outPath;

	this->reference = reference;
	this->obsModel = obsModel;

	angpix = obsModel->getPixelSizes();
	obsModel->getBoxSizes(s, sh);

	const int ogc = static_cast<int>(angpix.size());
	freqWeights.resize(ogc);
	ri_lut.resize(ogc);
	r_lut.resize(ogc);

	for (int i = 0; i < ogc; i++)
	{
		freqWeights[i] = reference->getHollowWeight(kmin, s[i], angpix[i]);

		const int si = s[i];
		const int shi = sh[i];
		const size_t n2d = static_cast<size_t>(si) * static_cast<size_t>(shi);
		ri_lut[i].resize(n2d);
		r_lut[i].resize(n2d);

		for (int y = 0; y < si; y++)
		{
			// Exact Nyquist convention preserved: (y + s/2) % s - s/2
			const double yy = (y + si / 2) % si - si / 2;
			const double yy2 = yy * yy;
			for (int x = 0; x < shi; x++)
			{
				const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(shi) + static_cast<size_t>(x);
				const double r = sqrt(static_cast<double>(x) * static_cast<double>(x) + yy2);
				r_lut[i][idx] = r;
				const int ri = static_cast<int>(r + 0.5);
				ri_lut[i][idx] = (ri < shi && freqWeights[i](y, x) != 0.0) ? ri : -1;
			}
		}
	}

	tl_ctfImg.resize(this->nr_omp_threads);

	ready = true;
}

void BFactorRefiner::processMicrograph(
		long g, MetaDataTable& mdt,
		const std::vector<Image<Complex>>& obs,
		const std::vector<Image<Complex>>& pred,
		bool do_ctf_padding)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: BFactorRefiner::processMicrograph: BFactorRefiner not initialized.");
	}

	long pc = obs.size();

	const int ogc = obsModel->numberOfOpticsGroups();

	std::vector<double> as(ogc), min_B_px(ogc), max_B_px(ogc);

	for (int og = 0; og < ogc; og++)
	{
		as[og] = s[og] * angpix[og];
		min_B_px[og] = min_B / (as[og]*as[og]);
		max_B_px[og] = max_B / (as[og]*as[og]);
	}

	// search recursively numIters times, scanning the range at stepsPerIter points each time:
	const int stepsPerIter = 20;
	const int numIters = 5;

	if (perMicrograph)
	{
		std::vector<std::vector<double>>  t_rad(nr_omp_threads), s_rad(nr_omp_threads);

		// find optics group of minimal pixel size present in this micrograph

		std::vector<int> pogs = obsModel->getOptGroupsPresent_zeroBased(mdt);

		int ogRef = pogs[0];
		double angpixMin = angpix[pogs[0]];

		for (size_t i = 1; i < pogs.size(); i++)
		{
			const int og = pogs[i];

			if (angpix[og] < angpixMin)
			{
				angpixMin = angpix[og];
				ogRef = og;
			}
		}

		const int s_ref = s[ogRef];
		const int sh_ref = sh[ogRef];
		const double as_ref = s_ref * angpix[ogRef];

		for (int t = 0; t < nr_omp_threads; t++)
		{
			t_rad[t].assign(sh_ref, 0.0);
			s_rad[t].assign(sh_ref, 0.0);
		}

		// Parallel loop over all particles in this micrograph
		#pragma omp parallel for num_threads(nr_omp_threads)
		for (long p = 0; p < pc; p++)
		{
			const int og = obsModel->getOpticsGroup(mdt, p);
			const int sog = s[og];
			const int shog = sh[og];
			const double as_p = sog * angpix[og];
			const bool same_scale = (og == ogRef || (as_ref == as_p && shog == sh_ref));

			const int t = omp_get_thread_num();
			Image<RFLOAT>& ctfImg = tl_ctfImg[t];
			if (ctfImg.data.ydim != sog || ctfImg.data.xdim != shog)
			{
				ctfImg.data.resizeNoCp(1, 1, sog, shog);
			}

			CTF ctf;
			ctf.readByGroup(mdt, obsModel, p);
			ctf.scale = 1.0;
			ctf.getFftwImage(ctfImg(), sog, sog, angpix[og], false, false, false, false, do_ctf_padding);

			const size_t n2d = static_cast<size_t>(sog) * static_cast<size_t>(shog);
			const Complex *obs_ptr = MULTIDIM_ARRAY(obs[p].data);
			const Complex *prd_ptr = MULTIDIM_ARRAY(pred[p].data);
			const RFLOAT *ctf_ptr = MULTIDIM_ARRAY(ctfImg.data);
			const RFLOAT *fw_ptr = MULTIDIM_ARRAY(freqWeights[og].data);
			double *t_acc = t_rad[t].data();
			double *s_acc = s_rad[t].data();

			if (same_scale)
			{
				const int *ri_ptr = ri_lut[og].data();
				for (size_t idx = 0; idx < n2d; idx++)
				{
					const int ri = ri_ptr[idx];
					if (ri < 0) continue;

					const Complex zobs = obs_ptr[idx];
					const double c = ctf_ptr[idx];
					const double pr = c * prd_ptr[idx].real;
					const double pi = c * prd_ptr[idx].imag;
					const double wp = fw_ptr[idx];

					t_acc[ri] += wp * (pr * pr + pi * pi);
					s_acc[ri] += wp * (pr * zobs.real + pi * zobs.imag);
				}
			}
			else
			{
				const double scale_ratio = as_ref / as_p;
				const double *r_ptr = r_lut[og].data();
				for (size_t idx = 0; idx < n2d; idx++)
				{
					const double wp = fw_ptr[idx];
					if (wp == 0.0) continue;

					const int ri = static_cast<int>(scale_ratio * r_ptr[idx] + 0.5);
					if (ri < sh_ref)
					{
						const Complex zobs = obs_ptr[idx];
						const double c = ctf_ptr[idx];
						const double pr = c * prd_ptr[idx].real;
						const double pi = c * prd_ptr[idx].imag;

						t_acc[ri] += wp * (pr * pr + pi * pi);
						s_acc[ri] += wp * (pr * zobs.real + pi * zobs.imag);
					}
				}
			}
		}

		for (int t = 1; t < nr_omp_threads; t++)
		{
			for (int r = 0; r < sh_ref; r++)
			{
				t_rad[0][r] += t_rad[t][r];
				s_rad[0][r] += s_rad[t][r];
			}
		}

		d2Vector BK = BFactorRefiner::findBKRec1D(
			t_rad[0], s_rad[0], min_B_px[ogRef], max_B_px[ogRef], min_scale, stepsPerIter, numIters);

		for (long p = 0; p < pc; p++)
		{
			mdt.setValue(EMDL_CTF_BFACTOR, as[ogRef]*as[ogRef]*BK[0] - min_B, p);
			mdt.setValue(EMDL_CTF_SCALEFACTOR, BK[1], p);
		}

		writePerMicrographEPS(mdt, s_rad[0], t_rad[0], ogRef);
	}
	else
	{
		std::vector<d2Vector> bk_per_part(pc);

		#pragma omp parallel num_threads(nr_omp_threads)
		{
			const int t = omp_get_thread_num();
			std::vector<double> t_rad, s_rad;

			#pragma omp for schedule(static)
			for (long p = 0; p < pc; p++)
			{
				const int og = obsModel->getOpticsGroup(mdt, p);
				const int sog = s[og];
				const int shog = sh[og];

				Image<RFLOAT>& ctfImg = tl_ctfImg[t];
				if (ctfImg.data.ydim != sog || ctfImg.data.xdim != shog)
				{
					ctfImg.data.resizeNoCp(1, 1, sog, shog);
				}

				CTF ctf;
				ctf.readByGroup(mdt, obsModel, p);
				ctf.scale = 1.0;
				ctf.getFftwImage(ctfImg(), sog, sog, angpix[og], false, false, false, false, do_ctf_padding);

				t_rad.assign(shog, 0.0);
				s_rad.assign(shog, 0.0);

				const size_t n2d = static_cast<size_t>(sog) * static_cast<size_t>(shog);
				const Complex *obs_ptr = MULTIDIM_ARRAY(obs[p].data);
				const Complex *prd_ptr = MULTIDIM_ARRAY(pred[p].data);
				const RFLOAT *ctf_ptr = MULTIDIM_ARRAY(ctfImg.data);
				const RFLOAT *fw_ptr = MULTIDIM_ARRAY(freqWeights[og].data);
				const int *ri_ptr = ri_lut[og].data();

				for (size_t idx = 0; idx < n2d; idx++)
				{
					const int ri = ri_ptr[idx];
					if (ri < 0) continue;

					const Complex zobs = obs_ptr[idx];
					const double c = ctf_ptr[idx];
					const double pr = c * prd_ptr[idx].real;
					const double pi = c * prd_ptr[idx].imag;
					const double wp = fw_ptr[idx];

					t_rad[ri] += wp * (pr * pr + pi * pi);
					s_rad[ri] += wp * (pr * zobs.real + pi * zobs.imag);
				}

				d2Vector BK = BFactorRefiner::findBKRec1D(
							t_rad, s_rad, min_B_px[og], max_B_px[og], min_scale, stepsPerIter, numIters);

				bk_per_part[p] = BK;

				if (diag) writePerParticleDiagEPS(mdt, BK, s_rad, t_rad, p);
			}
		}

		for (long p = 0; p < pc; p++)
		{
			const d2Vector &BK = bk_per_part[p];
			const int og = obsModel->getOpticsGroup(mdt, p);

			if (debug)
			{
				std::cout << p << ": " << as[og]*as[og]*BK[0] << " \t " << BK[1] << "\n";
			}

			mdt.setValue(EMDL_CTF_BFACTOR, as[og]*as[og]*BK[0] - min_B, p);
			mdt.setValue(EMDL_CTF_SCALEFACTOR, BK[1], p);
		}

		// Output a diagnostic Postscript file (always written, needed for logfile.pdf)
		writePerParticleEPS(mdt);

		if (diag)
		{
			std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);

			std::vector<FileName> diagFns;

			for (int p = 0; p < pc; p++)
			{
				std::stringstream sts;
				sts << p;

				FileName fn_eps = outRoot + "_diag_particle_" + sts.str() + ".eps";

				if (exists(fn_eps))
				{
					diagFns.push_back(fn_eps);
				}
			}

			if (diagFns.size() > 0)
			{
				joinMultipleEPSIntoSinglePDF(outRoot + "_bfactors_per-particle.pdf", diagFns);
			}
		}
	}

	// Write out per-micrograph STAR file only when disk-backed mode is enabled
	if (write_temp_files)
	{
		std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);
		mdt.write(outRoot + "_bfactor_fit.star");
	}
}

void BFactorRefiner::processMicrographFromGpuRadial(
		long g, MetaDataTable& mdt,
		const std::vector<double>& t_rad_flat,
		const std::vector<double>& s_rad_flat,
		int sh_out,
		int ogRef)
{
	if (!ready)
		REPORT_ERROR("ERROR: BFactorRefiner::processMicrographFromGpuRadial: BFactorRefiner not initialized.");

	const long pc = mdt.numberOfObjects();
	const int ogc = obsModel->numberOfOpticsGroups();
	std::vector<double> as(ogc), min_B_px(ogc), max_B_px(ogc);
	for (int og = 0; og < ogc; og++)
	{
		as[og] = s[og] * angpix[og];
		min_B_px[og] = min_B / (as[og] * as[og]);
		max_B_px[og] = max_B / (as[og] * as[og]);
	}

	const int stepsPerIter = 20;
	const int numIters = 5;

	if (perMicrograph)
	{
		std::vector<double> t_rad(static_cast<size_t>(sh_out), 0.0);
		std::vector<double> s_rad(static_cast<size_t>(sh_out), 0.0);
		for (long p = 0; p < pc; p++)
		{
			const double *tp = t_rad_flat.data() + static_cast<size_t>(p) * static_cast<size_t>(sh_out);
			const double *sp = s_rad_flat.data() + static_cast<size_t>(p) * static_cast<size_t>(sh_out);
			for (int r = 0; r < sh_out; r++)
			{
				t_rad[r] += tp[r];
				s_rad[r] += sp[r];
			}
		}

		d2Vector BK = BFactorRefiner::findBKRec1D(
			t_rad, s_rad, min_B_px[ogRef], max_B_px[ogRef], min_scale, stepsPerIter, numIters);

		for (long p = 0; p < pc; p++)
		{
			mdt.setValue(EMDL_CTF_BFACTOR, as[ogRef] * as[ogRef] * BK[0] - min_B, p);
			mdt.setValue(EMDL_CTF_SCALEFACTOR, BK[1], p);
		}
		writePerMicrographEPS(mdt, s_rad, t_rad, ogRef);
	}
	else
	{
		std::vector<d2Vector> bk_per_part(pc);
		#pragma omp parallel for schedule(static) num_threads(nr_omp_threads)
		for (long p = 0; p < pc; p++)
		{
			const int og = obsModel->getOpticsGroup(mdt, p);
			const double *tp = t_rad_flat.data() + static_cast<size_t>(p) * static_cast<size_t>(sh_out);
			const double *sp = s_rad_flat.data() + static_cast<size_t>(p) * static_cast<size_t>(sh_out);
			std::vector<double> t_rad(tp, tp + sh_out);
			std::vector<double> s_rad(sp, sp + sh_out);

			d2Vector BK = BFactorRefiner::findBKRec1D(
				t_rad, s_rad, min_B_px[og], max_B_px[og], min_scale, stepsPerIter, numIters);
			bk_per_part[p] = BK;
			if (diag) writePerParticleDiagEPS(mdt, BK, s_rad, t_rad, p);
		}

		for (long p = 0; p < pc; p++)
		{
			const d2Vector &BK = bk_per_part[p];
			const int og = obsModel->getOpticsGroup(mdt, p);
			if (debug)
				std::cout << p << ": " << as[og] * as[og] * BK[0] << " \t " << BK[1] << "\n";
			mdt.setValue(EMDL_CTF_BFACTOR, as[og] * as[og] * BK[0] - min_B, p);
			mdt.setValue(EMDL_CTF_SCALEFACTOR, BK[1], p);
		}
		writePerParticleEPS(mdt);

		if (diag)
		{
			std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);
			std::vector<FileName> diagFns;
			for (int p = 0; p < pc; p++)
			{
				std::stringstream sts;
				sts << p;
				FileName fn_eps = outRoot + "_diag_particle_" + sts.str() + ".eps";
				if (exists(fn_eps)) diagFns.push_back(fn_eps);
			}
			if (diagFns.size() > 0)
				joinMultipleEPSIntoSinglePDF(outRoot + "_bfactors_per-particle.pdf", diagFns);
		}
	}

	if (write_temp_files)
	{
		std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);
		mdt.write(outRoot + "_bfactor_fit.star");
	}
}

void BFactorRefiner::writePerMicrographEPS(
		const MetaDataTable& mdt,
		const std::vector<double>& s_rad,
		const std::vector<double>& t_rad,
		int ogRef)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: BFactorRefiner::writeEPS: BFactorRefiner not initialized.");
	}

	std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);
	FileName fn_eps = outRoot + "_bfactor_fit.eps";

	CPlot2D plot2D(fn_eps);
	plot2D.SetXAxisSize(600);
	plot2D.SetYAxisSize(600);
	plot2D.SetDrawLegend(false);
	plot2D.SetFlipY(false);

	RFLOAT B, a;
	mdt.getValue(EMDL_CTF_BFACTOR, B, 0);
	mdt.getValue(EMDL_CTF_SCALEFACTOR, a, 0);

	CDataSet curve;
	curve.SetDrawMarker(false);
	curve.SetDrawLine(true);
	curve.SetDatasetColor(0,0,0);

	const double as = s[ogRef] * angpix[ogRef];

	double tMax = 0.0;

	for (int r = 0; r < sh[ogRef]; r++)
	{
		if (t_rad[r] > tMax) tMax = t_rad[r];
	}

	for (int r = 0; r < sh[ogRef]; r++)
	{
		const double ra = r / as;
		double cval = a * exp(-(B+min_B) * ra*ra / 4.0);

		CDataPoint cp(r, cval);
		curve.AddDataPoint(cp);

		if (t_rad[r] > 1e-10 /*&& std::abs(s_rad[r] / t_rad[r]) < 5*/)
		{
			double pval = s_rad[r] / t_rad[r];
			double ucert = 0.9*(1.0 - t_rad[r] / tMax);

			CDataSet dataPts;
			dataPts.SetDrawMarker(true);
			dataPts.SetDrawLine(false);
			dataPts.SetMarkerSize(10);
			dataPts.SetDatasetColor(ucert,ucert,ucert);

			CDataPoint dp(r, pval);
			dataPts.AddDataPoint(dp);

			plot2D.AddDataSet(dataPts);
		}
	}

	plot2D.AddDataSet(curve);

	std::string title = "CTF amplitude and B/k-factor fit";
	plot2D.SetXAxisTitle(title);

	plot2D.OutputPostScriptPlot(fn_eps);
}

void BFactorRefiner::writePerParticleDiagEPS(
		const MetaDataTable& mdt,
		d2Vector BKpixels,
		const std::vector<double> &s_rad,
		const std::vector<double> &t_rad,
		int particle_index)
{
	const int og = obsModel->getOpticsGroup(mdt, particle_index);

	std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);

	std::stringstream sts;
	sts << particle_index;
	FileName fn_eps = outRoot + "_diag_particle_" + sts.str() + ".eps";

	CPlot2D plot2D(fn_eps);
	plot2D.SetXAxisSize(600);
	plot2D.SetYAxisSize(600);
	plot2D.SetDrawLegend(false);
	plot2D.SetFlipY(false);

	CDataSet curve;
	curve.SetDrawMarker(false);
	curve.SetDrawLine(true);
	curve.SetDatasetColor(0,0,0);

	double tMax = 0.0;

	for (int r = 0; r < sh[og]; r++)
	{
		if (t_rad[r] > tMax) tMax = t_rad[r];
	}

	for (int r = 0; r < sh[og]; r++)
	{
		double cval = BKpixels[1] * exp(-BKpixels[0] * r*r / 4.0);

		CDataPoint cp(r, cval);
		curve.AddDataPoint(cp);

		if (t_rad[r] > 1e-10 /*&& std::abs(s_rad[r] / t_rad[r]) < 5*/)
		{
			double pval = s_rad[r] / t_rad[r];
			double ucert = 0.9*(1.0 - t_rad[r] / tMax);

			CDataSet dataPts;
			dataPts.SetDrawMarker(true);
			dataPts.SetDrawLine(false);
			dataPts.SetMarkerSize(10);
			dataPts.SetDatasetColor(ucert,ucert,ucert);

			CDataPoint dp(r, pval);
			dataPts.AddDataPoint(dp);

			plot2D.AddDataSet(dataPts);
		}
	}

	plot2D.AddDataSet(curve);

	std::string title = "CTF amplitude and B/k-factor fit";
	plot2D.SetXAxisTitle(title);

	plot2D.OutputPostScriptPlot(fn_eps);
}

void BFactorRefiner::writePerParticleEPS(const MetaDataTable& mdt)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: BFactorRefiner::writeEPS: BFactorRefiner not initialized.");
	}

	std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);

	FileName fn_eps = outRoot + "_bfactor_fit.eps";

	CPlot2D plot2D(fn_eps);
	plot2D.SetXAxisSize(600);
	plot2D.SetYAxisSize(600);
	plot2D.SetDrawLegend(false);
	plot2D.SetFlipY(true);

	const int pc = mdt.numberOfObjects();

	for (int p = 0; p < pc; p++)
	{
		RFLOAT B, a;
		RFLOAT xcoor, ycoor;

		mdt.getValue(EMDL_IMAGE_COORD_X, xcoor, p);
		mdt.getValue(EMDL_IMAGE_COORD_Y, ycoor, p);
		mdt.getValue(EMDL_CTF_BFACTOR, B, p);
		mdt.getValue(EMDL_CTF_SCALEFACTOR, a, p);

		RFLOAT aval = 1.0 - a/2.0;
		RFLOAT bval = 1.01 - (B - min_B) / (max_B - min_B);

		CDataSet dataSet;

		dataSet.SetDrawMarker(true);
		dataSet.SetDrawLine(false);
		dataSet.SetMarkerSize(50*bval);
		dataSet.SetDatasetColor(aval, aval, aval);

		CDataPoint point(xcoor, ycoor);

		dataSet.AddDataPoint(point);

		plot2D.AddDataSet(dataSet);
	}

	std::string title = "B-factor (size) and CTF-scale (intensity)";
	plot2D.SetXAxisTitle(title);

	plot2D.OutputPostScriptPlot(fn_eps);
}

bool BFactorRefiner::isFinished(const MetaDataTable &mdt)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: BFactorRefiner::isFinished: BFactorRefiner not initialized.");
	}

	std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);

	return exists(outRoot + "_bfactor_fit.star");
}

d2Vector BFactorRefiner::findBKRec1D(
		const std::vector<double>& t_rad,
		const std::vector<double>& s_rad,
		double B0, double B1, double min_scale,
		int steps, int depth)
{
	const double eps = 1e-10;
	const int sh = static_cast<int>(t_rad.size());
	const double *tr_ptr = t_rad.data();
	const double *sr_ptr = s_rad.data();

	double curB0 = B0, curB1 = B1;
	double bestB = B0;
	double bestA = 1.0;

	for (int d = depth; d >= 0; d--)
	{
		double minErr = std::numeric_limits<double>::max();
		bestB = curB0;
		bestA = 1.0;

		const double bStep = (curB1 - curB0) / (steps - 1);

		for (int st = 0; st < steps; st++)
		{
			const double B = curB0 + st * bStep;
			const double negB4 = -0.25 * B;

			// Single pass computes num and denom without heap-allocating sigVals
			double num = 0.0, denom = 0.0;
			for (int r = 0; r < sh; r++)
			{
				const double br = exp(negB4 * static_cast<double>(r * r));
				num   += sr_ptr[r] * br;
				denom += tr_ptr[r] * br * br;
			}

			double a = denom > eps ? (num / denom) : (num / eps);
			if (a < min_scale) a = min_scale;

			// Exact algebraic identity: sum_r (tr * a^2 * br^2 - 2 * a * br * sr) = a^2 * denom - 2 * a * num
			const double sum = a * a * denom - 2.0 * a * num;

			if (sum < minErr)
			{
				minErr = sum;
				bestB = B;
				bestA = a;
			}
		}

		if (d > 0)
		{
			const double hrange = (curB1 - curB0) / (steps - 1.0);
			double Bnext0 = bestB - hrange;
			double Bnext1 = bestB + hrange;

			if (Bnext0 < curB0) Bnext0 = curB0;
			if (Bnext1 > curB1) Bnext1 = curB1;

			curB0 = Bnext0;
			curB1 = Bnext1;
		}
	}

	return d2Vector(bestB, bestA);
}

d2Vector BFactorRefiner::findBKRec2D(
		const Image<Complex> &obs,
		const Image<Complex> &pred,
		const Image<RFLOAT> &weight,
		double B0, double B1, double min_scale,
		int steps, int depth)
{
	double minErr = std::numeric_limits<double>::max();
	double bestB = B0;
	double bestA = 1.0;

	const int s = obs.data.ydim;
	const int sh = s/2 + 1;

	std::vector<double> sigVals(sh);

	for (int st = 0; st < steps; st++)
	{
		const double B = B0 + st*(B1 - B0)/(steps-1);

		for (int r = 0; r < sh; r++)
		{
			sigVals[r] = exp(-B * r * r / 4.0);
		}

		// find optimal scale-factor for hypothetical B-factor
		double num = 0.0, denom = 0.0;

		for (long y = 0; y < s;  y++)
		for (long x = 0; x < sh; x++)
		{
			const int xx = x;
			const int yy = y < sh? y : y - s;
			const int r = (int) (sqrt(xx*xx + yy*yy) + 0.5);

			if (r >= sh) continue;

			Complex vx = DIRECT_A2D_ELEM(pred.data, y, x);
			const Complex vy = DIRECT_A2D_ELEM(obs.data, y, x);
			const double vw = DIRECT_A2D_ELEM(weight.data, y, x);
			const double vb = sigVals[r];

			num   += vw * vb * (vx.real * vy.real + vx.imag * vy.imag);
			denom += vw * vb * vb * (vx.real * vx.real + vx.imag * vx.imag);
		}

		const double eps = 1e-20;
		double a = denom > eps? num / denom : num / eps;

		if (a < min_scale) a = min_scale;

		double sum = 0.0;

		for (long y = 0; y < s;  y++)
		for (long x = 0; x < sh; x++)
		{
			const int xx = x;
			const int yy = y < sh? y : y - s;
			const int r = (int) (sqrt(xx*xx + yy*yy) + 0.5);

			if (r >= sh) continue;

			Complex vx = DIRECT_A2D_ELEM(pred.data, y, x);
			const Complex vy = DIRECT_A2D_ELEM(obs.data, y, x);
			const double vw = DIRECT_A2D_ELEM(weight.data, y, x);
			const double vb = sigVals[r];

			sum += vw * (vy - a * vb * vx).norm();
		}

		if (sum < minErr)
		{
			minErr = sum;
			bestB = B;
			bestA = a;
		}
	}

	if (depth > 0)
	{
		const double hrange = (B1 - B0) / (steps - 1.0);
		double Bnext0 = bestB - hrange;
		double Bnext1 = bestB + hrange;

		if (Bnext0 < B0) Bnext0 = B0;
		if (Bnext1 > B1) Bnext1 = B1;

		return findBKRec2D(
			obs, pred, weight, Bnext0, Bnext1, min_scale, steps, depth - 1);
	}

	return d2Vector(bestB, bestA);
}
