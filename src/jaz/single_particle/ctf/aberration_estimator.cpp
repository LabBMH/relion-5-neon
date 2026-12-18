#include "aberration_estimator.h"
#include "tilt_helper.h"
#include "ctf_refiner.h"

#include <src/jaz/single_particle/obs_model.h>
#include <src/jaz/single_particle/reference_map.h>
#include <src/jaz/single_particle/img_proc/image_op.h>
#include <src/jaz/single_particle/complex_io.h>
#include <src/jaz/single_particle/img_proc/filter_helper.h>
#include <src/jaz/single_particle/fftw_helper.h>
#include <src/jaz/single_particle/vtk_helper.h>
#include <src/jaz/single_particle/image_log.h>
#include <src/jaz/gravis/t2Vector.h>
#include <src/jaz/image/color_helper.h>

#include <src/args.h>
#include <src/ctf.h>

#include <set>

#include <omp.h>

using namespace gravis;


AberrationEstimator::AberrationEstimator()
	:	write_temp_files(true), ready(false)
{}

void AberrationEstimator::read(IOParser &parser, int argc, char *argv[])
{
	kmin = textToFloat(parser.getOption("--kmin_aberr",
		"Inner freq. threshold for symmetrical aberration estimation [Å]", "20.0"));

	std::string aberrToken = "--even_aberr_max_n";

	aberr_n_max  = textToInteger(parser.getOption(aberrToken,
		"Maximum degree of Zernike polynomials used to fit even (i.e. symmetrical) aberrations", "4"));

	xring0 = textToDouble(parser.getOption("--xr0_a", "Exclusion ring start [Å]", "-1"));
	xring1 = textToDouble(parser.getOption("--xr1_a", "Exclusion ring end [Å]", "-1"));
}

void AberrationEstimator::init(
		int verb, int nr_omp_threads,
		bool debug, bool diag, std::string outPath,
		ReferenceMap* reference, ObservationModel* obsModel,
		bool write_temp_files)
{
	this->verb = verb;
	this->nr_omp_threads = std::max(1, nr_omp_threads);

	this->debug = debug;
	this->diag = diag;
	this->write_temp_files = write_temp_files;
	this->outPath = outPath;

	this->reference = reference;
	this->obsModel = obsModel;

	angpix = obsModel->getPixelSizes();
	obsModel->getBoxSizes(s, sh);

	tl_Axx.resize(this->nr_omp_threads);
	tl_Axy.resize(this->nr_omp_threads);
	tl_Ayy.resize(this->nr_omp_threads);
	tl_bx.resize(this->nr_omp_threads);
	tl_by.resize(this->nr_omp_threads);

	const int ogc = obsModel->numberOfOpticsGroups();
	if (!this->write_temp_files)
	{
		AxxAcc_ram.resize(ogc);
		AxyAcc_ram.resize(ogc);
		AyyAcc_ram.resize(ogc);
		bxAcc_ram.resize(ogc);
		byAcc_ram.resize(ogc);
		groupUsed_ram.assign(ogc, 0);

		for (int og = 0; og < ogc; og++)
		{
			AxxAcc_ram[og] = Image<RFLOAT>(sh[og], s[og]); AxxAcc_ram[og].data.initZeros();
			AxyAcc_ram[og] = Image<RFLOAT>(sh[og], s[og]); AxyAcc_ram[og].data.initZeros();
			AyyAcc_ram[og] = Image<RFLOAT>(sh[og], s[og]); AyyAcc_ram[og].data.initZeros();
			bxAcc_ram[og]  = Image<RFLOAT>(sh[og], s[og]); bxAcc_ram[og].data.initZeros();
			byAcc_ram[og]  = Image<RFLOAT>(sh[og], s[og]); byAcc_ram[og].data.initZeros();
		}
	}
	else
	{
		AxxAcc_ram.clear();
		AxyAcc_ram.clear();
		AyyAcc_ram.clear();
		bxAcc_ram.clear();
		byAcc_ram.clear();
		groupUsed_ram.clear();
	}

	ready = true;
}

void AberrationEstimator::getRamBuffers(
		int og,
		RFLOAT*& AxxPtr, RFLOAT*& AxyPtr, RFLOAT*& AyyPtr,
		RFLOAT*& bxPtr, RFLOAT*& byPtr,
		size_t& count)
{
	if (og < 0 || og >= static_cast<int>(AxxAcc_ram.size()))
	{
		AxxPtr = AxyPtr = AyyPtr = bxPtr = byPtr = nullptr;
		count = 0;
		return;
	}
	AxxPtr = MULTIDIM_ARRAY(AxxAcc_ram[og].data);
	AxyPtr = MULTIDIM_ARRAY(AxyAcc_ram[og].data);
	AyyPtr = MULTIDIM_ARRAY(AyyAcc_ram[og].data);
	bxPtr  = MULTIDIM_ARRAY(bxAcc_ram[og].data);
	byPtr  = MULTIDIM_ARRAY(byAcc_ram[og].data);
	count  = static_cast<size_t>(s[og]) * static_cast<size_t>(sh[og]);
}

void AberrationEstimator::markRamGroupUsed(int og)
{
	if (og >= 0 && og < static_cast<int>(groupUsed_ram.size()))
	{
		groupUsed_ram[og] = 1;
	}
}

void AberrationEstimator::writeMicrographResults(
		const MetaDataTable& mdt, int og,
		Image<RFLOAT>& AxxSum, Image<RFLOAT>& AxySum, Image<RFLOAT>& AyySum,
		Image<RFLOAT>& bxSum, Image<RFLOAT>& bySum) const
{
	std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);

	std::stringstream sts;
	sts << (og+1);

	AxxSum.write(outRoot + "_aberr-Axx_optics-group_" + sts.str() + ".mrc");
	AxySum.write(outRoot + "_aberr-Axy_optics-group_" + sts.str() + ".mrc");
	AyySum.write(outRoot + "_aberr-Ayy_optics-group_" + sts.str() + ".mrc");

	bxSum.write(outRoot + "_aberr-bx_optics-group_" + sts.str() + ".mrc");
	bySum.write(outRoot + "_aberr-by_optics-group_" + sts.str() + ".mrc");
}

void AberrationEstimator::processMicrograph(
		long g, MetaDataTable& mdt,
		const std::vector<Image<Complex>>& obs,
		const std::vector<Image<Complex>>& pred)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: AberrationEstimator::processMicrograph: AberrationEstimator not initialized.");
	}

	std::vector<std::pair<int, std::vector<int>>> particlesByOpticsGroup
			= obsModel->splitParticlesByOpticsGroup(mdt);

	for (int pog = 0; pog < particlesByOpticsGroup.size(); pog++)
	{
		const int og = particlesByOpticsGroup[pog].first;
		const std::vector<int>& partIndices = particlesByOpticsGroup[pog].second;

		// TODO: SHWS 29mar2018: when data is CTF-premultiplied: do we need to change below??
		if (obsModel->getCtfPremultiplied(og))
			std::cerr << "TODO: check aberration estimation with CTF-premultiplied data!!" << std::endl;

		const int pc = partIndices.size();
		const int so = s[og];
		const int sho = sh[og];
		const size_t nPix = static_cast<size_t>(so) * static_cast<size_t>(sho);
		const int nt = nr_omp_threads;
		const double as = static_cast<double>(so) * angpix[og];

		// Hoist optics-group magnification matrix outside particle and pixel loops
		const bool hasMag = obsModel->hasMagMatrices;
		double m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
		if (hasMag)
		{
			const Matrix2D<RFLOAT>& M = obsModel->getMagMatrix(og);
			m00 = M(0, 0); m01 = M(0, 1);
			m10 = M(1, 0); m11 = M(1, 1);
		}

		int actual_nt = 1;

		#pragma omp parallel num_threads(nt)
		{
#ifdef _OPENMP
			#pragma omp single
			{
				actual_nt = omp_get_num_threads();
			}
			const int t = omp_get_thread_num();
#else
			const int t = 0;
#endif

			auto prepBuf = [&](Image<RFLOAT>& img)
			{
				if (img.data.ydim != so || img.data.xdim != sho)
					img.data.resizeNoCp(1, 1, so, sho);
				img.data.initZeros();
			};
			prepBuf(tl_Axx[t]);
			prepBuf(tl_Axy[t]);
			prepBuf(tl_Ayy[t]);
			prepBuf(tl_bx[t]);
			prepBuf(tl_by[t]);

			RFLOAT* Axx_t = MULTIDIM_ARRAY(tl_Axx[t].data);
			RFLOAT* Axy_t = MULTIDIM_ARRAY(tl_Axy[t].data);
			RFLOAT* Ayy_t = MULTIDIM_ARRAY(tl_Ayy[t].data);
			RFLOAT* bx_t  = MULTIDIM_ARRAY(tl_bx[t].data);
			RFLOAT* by_t  = MULTIDIM_ARRAY(tl_by[t].data);

			#pragma omp for
			for (long pp = 0; pp < pc; pp++)
			{
				const int p = partIndices[pp];

				CTF ctf;
				ctf.readByGroup(mdt, obsModel, p);

				const Complex* obsPtr  = MULTIDIM_ARRAY(obs[p].data);
				const Complex* predPtr = MULTIDIM_ARRAY(pred[p].data);

				for (int y = 0; y < so; y++)
				{
					// Exact stock Nyquist convention: y < sh[og] ? y : y - s[og]
					const double yf_as = static_cast<double>(y < sho ? y : y - so) / as;
					const size_t rowOff = static_cast<size_t>(y) * static_cast<size_t>(sho);

					for (int x = 0; x < sho; x++)
					{
						double X = static_cast<double>(x) / as;
						double Y = yf_as;
						if (hasMag)
						{
							const double XX = m00 * X + m01 * Y;
							const double YY = m10 * X + m11 * Y;
							X = XX;
							Y = YY;
						}

						const double gamma_i = ctf.getLowOrderGammaNoMag(X, Y);
						double sg, cg;
						SINCOS(gamma_i, &sg, &cg);

						const size_t idx = rowOff + static_cast<size_t>(x);
						const Complex zobs = obsPtr[idx];
						const Complex zprd = predPtr[idx];

						const double zz = zobs.real * zprd.real + zobs.imag * zprd.imag;
						const double nr = zprd.real * zprd.real + zprd.imag * zprd.imag;

						Axx_t[idx] += nr * sg * sg;
						Axy_t[idx] += nr * cg * sg;
						Ayy_t[idx] += nr * cg * cg;

						bx_t[idx] -= zz * sg;
						by_t[idx] -= zz * cg;
					}
				}
			}
		}

		if (!write_temp_files)
		{
			RFLOAT* dstAxx = MULTIDIM_ARRAY(AxxAcc_ram[og].data);
			RFLOAT* dstAxy = MULTIDIM_ARRAY(AxyAcc_ram[og].data);
			RFLOAT* dstAyy = MULTIDIM_ARRAY(AyyAcc_ram[og].data);
			RFLOAT* dstBx  = MULTIDIM_ARRAY(bxAcc_ram[og].data);
			RFLOAT* dstBy  = MULTIDIM_ARRAY(byAcc_ram[og].data);

			#pragma omp parallel for num_threads(nt)
			for (size_t i = 0; i < nPix; i++)
			{
				RFLOAT sAxx = dstAxx[i], sAxy = dstAxy[i], sAyy = dstAyy[i];
				RFLOAT sBx  = dstBx[i],  sBy  = dstBy[i];
				for (int t = 0; t < actual_nt; t++)
				{
					sAxx += MULTIDIM_ARRAY(tl_Axx[t].data)[i];
					sAxy += MULTIDIM_ARRAY(tl_Axy[t].data)[i];
					sAyy += MULTIDIM_ARRAY(tl_Ayy[t].data)[i];
					sBx  += MULTIDIM_ARRAY(tl_bx[t].data)[i];
					sBy  += MULTIDIM_ARRAY(tl_by[t].data)[i];
				}
				dstAxx[i] = sAxx;
				dstAxy[i] = sAxy;
				dstAyy[i] = sAyy;
				dstBx[i]  = sBx;
				dstBy[i]  = sBy;
			}
			groupUsed_ram[og] = 1;
		}
		else
		{
			Image<RFLOAT>
				AxxSum(sho, so), AxySum(sho, so), AyySum(sho, so),
				bxSum(sho, so), bySum(sho, so);

			RFLOAT* dstAxx = MULTIDIM_ARRAY(AxxSum.data);
			RFLOAT* dstAxy = MULTIDIM_ARRAY(AxySum.data);
			RFLOAT* dstAyy = MULTIDIM_ARRAY(AyySum.data);
			RFLOAT* dstBx  = MULTIDIM_ARRAY(bxSum.data);
			RFLOAT* dstBy  = MULTIDIM_ARRAY(bySum.data);

			#pragma omp parallel for num_threads(nt)
			for (size_t i = 0; i < nPix; i++)
			{
				RFLOAT sAxx = 0.0, sAxy = 0.0, sAyy = 0.0, sBx = 0.0, sBy = 0.0;
				for (int t = 0; t < actual_nt; t++)
				{
					sAxx += MULTIDIM_ARRAY(tl_Axx[t].data)[i];
					sAxy += MULTIDIM_ARRAY(tl_Axy[t].data)[i];
					sAyy += MULTIDIM_ARRAY(tl_Ayy[t].data)[i];
					sBx  += MULTIDIM_ARRAY(tl_bx[t].data)[i];
					sBy  += MULTIDIM_ARRAY(tl_by[t].data)[i];
				}
				dstAxx[i] = sAxx;
				dstAxy[i] = sAxy;
				dstAyy[i] = sAyy;
				dstBx[i]  = sBx;
				dstBy[i]  = sBy;
			}

			writeMicrographResults(mdt, og, AxxSum, AxySum, AyySum, bxSum, bySum);
		}
	}
}

void AberrationEstimator::parametricFit(
		const std::vector<MetaDataTable>& mdts,
		MetaDataTable& optOut, std::vector <FileName> &fn_eps)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: AberrationEstimator::parametricFit: AberrationEstimator not initialized.");
	}

	if (verb > 0)
	{
		std::cout << " + Fitting symmetrical aberrations ..." << std::endl;
	}

	const int gc = mdts.size();
	const int ogc = obsModel->numberOfOpticsGroups();

	// write to std::vector<bool> is not thread safe even when writing to different elements (due to bit packing)
	// https://en.cppreference.com/cpp/container/vector_bool
	// https://github.com/3dem/relion/pull/1361
	std::vector<char> groupUsed(ogc,false);

	#pragma omp parallel for num_threads(nr_omp_threads)
	for (int og = 0; og < ogc; og++)
	{
		std::stringstream sts;
		sts << og+1;
		std::string ogstr = sts.str();

		Image<RFLOAT>
			AxxSum(sh[og],s[og]), AxySum(sh[og],s[og]), AyySum(sh[og],s[og]),
			bxSum(sh[og],s[og]), bySum(sh[og],s[og]);

		if (!write_temp_files)
		{
			if (og < static_cast<int>(groupUsed_ram.size()) && groupUsed_ram[og])
			{
				AxxSum = AxxAcc_ram[og];
				AxySum = AxyAcc_ram[og];
				AyySum = AyyAcc_ram[og];
				bxSum  = bxAcc_ram[og];
				bySum  = byAcc_ram[og];
				groupUsed[og] = true;
			}
		}
		else
		{
			for (long g = 0; g < gc; g++)
			{
				std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdts[g], outPath);

				if (   exists(outRoot+"_aberr-Axx_optics-group_" + ogstr + ".mrc")
					&& exists(outRoot+"_aberr-Axy_optics-group_" + ogstr + ".mrc")
					&& exists(outRoot+"_aberr-Ayy_optics-group_" + ogstr + ".mrc")
					&& exists(outRoot+"_aberr-bx_optics-group_" + ogstr + ".mrc")
					&& exists(outRoot+"_aberr-by_optics-group_" + ogstr + ".mrc"))
				{

					Image<RFLOAT>
						Axx(sh[og],s[og]), Axy(sh[og],s[og]), Ayy(sh[og],s[og]),
						bx(sh[og],s[og]), by(sh[og],s[og]);

					Axx.read(outRoot+"_aberr-Axx_optics-group_" + ogstr + ".mrc");
					Axy.read(outRoot+"_aberr-Axy_optics-group_" + ogstr + ".mrc");
					Ayy.read(outRoot+"_aberr-Ayy_optics-group_" + ogstr + ".mrc");

					bx.read(outRoot+"_aberr-bx_optics-group_" + ogstr + ".mrc");
					by.read(outRoot+"_aberr-by_optics-group_" + ogstr + ".mrc");

					AxxSum() += Axx();
					AxySum() += Axy();
					AyySum() += Ayy();

					bxSum() += bx();
					bySum() += by();

					groupUsed[og] = true;
				}
			}
		}

		if (!groupUsed[og])
		{
			continue;
		}

		Image<RFLOAT> wgh0(sh[og],s[og]), wgh(sh[og],s[og]), phase(sh[og],s[og]);
		Image<Complex> optXY(sh[og],s[og]);

		wgh0 = reference->getHollowWeight(kmin, s[og], angpix[og]);

		for (int y = 0; y < s[og];  y++)
		for (int x = 0; x < sh[og]; x++)
		{
			d2Matrix A(
				AxxSum(y,x), AxySum(y,x),
				AxySum(y,x), AyySum(y,x));

			d2Vector b(bxSum(y,x), bySum(y,x));

			double det = A(0,0) * A(1,1) - A(1,0) * A(0,1);

			if (det != 0.0)
			{
				d2Matrix Ai = A;
				Ai.invert();

				d2Vector opt = Ai * b;

				optXY(y,x) = Complex(opt.x, opt.y);
				phase(y,x) = std::abs(opt.x) > 0.0? atan2(opt.y, opt.x) : 0.0;
				wgh(y,x) = wgh0(y,x) * sqrt(std::abs(det));
			}
			else
			{
				optXY(y,x) = 0.0;
				phase(y,x) = 0.0;
				wgh0(y,x) = 0.0;
				wgh(y,x) = 0.0;
			}
		}

		if (xring1 > 0.0)
		{
			for (int y = 0; y < s[og]; y++)
			for (int x = 0; x < sh[og]; x++)
			{
				double xx = x;
				double yy = y < sh[og]? y : y - s[og];
				double rp = sqrt(xx*xx + yy*yy);
				double ra = s[og] * angpix[og] / rp;

				if (ra > xring0 && ra <= xring1)
				{
					wgh0(y,x) = 0.0;
					wgh(y,x) = 0.0;
				}
			}
		}

		if (debug)
		{
			Image<RFLOAT> full;
			FftwHelper::decenterDouble2D(wgh(), full());
			ImageLog::write(full, outPath + "aberr_weight-full_optics-group_"+ogstr);
		}

		std::vector<Image<RFLOAT> > imgs_for_eps;
		std::vector<double> scales;
		std::vector<std::string> labels;

		Image<RFLOAT> fit, phaseFull, fitFull;
		FftwHelper::decenterDouble2D(phase.data, phaseFull.data);
		ImageLog::write(phaseFull, outPath + "aberr_delta-phase_per-pixel_optics-group_"+ogstr);

		imgs_for_eps.push_back(phaseFull);
		scales.push_back(1.);
		labels.push_back("Symm. obs [-1, 1] "+obsModel->getGroupName(og));
		imgs_for_eps.push_back(phaseFull);
		scales.push_back(PI);
		labels.push_back("Symm. obs [-pi, pi] "+obsModel->getGroupName(og));


		{
			std::vector<double> Zernike_coeffs = TiltHelper::fitEvenZernike(
				phase, wgh, angpix[og], obsModel->getMagMatrix(og), aberr_n_max, &fit);

			FftwHelper::decenterDouble2D(fit.data, fitFull.data);

			std::stringstream sts;
			sts << aberr_n_max;

			ImageLog::write(fitFull, outPath + "aberr_delta-phase_lin-fit_optics-group_"
							+ogstr+"_N-"+sts.str());

			{
				Image<RFLOAT> residual;
				residual.data = phaseFull.data - fitFull.data;

				ImageLog::write(residual, outPath + "aberr_delta-phase_lin-fit_optics-group_"
								+ogstr+"_N-"+sts.str()+"_residual");
			}

			std::vector<double> Zernike_coeffs_opt = TiltHelper::optimiseEvenZernike(
				optXY, wgh0, AxxSum, AxySum, AyySum,
				angpix[og], obsModel->getMagMatrix(og),
				aberr_n_max, Zernike_coeffs, &fit);

			FftwHelper::decenterDouble2D(fit.data, fitFull.data);

			ImageLog::write(fitFull, outPath + "aberr_delta-phase_iter-fit_optics-group_"
							+ogstr+"_N-"+sts.str());

			imgs_for_eps.push_back(fitFull);
			scales.push_back(1.);
			labels.push_back("Symm. (N="+sts.str()+") fit [-1, 1] "+obsModel->getGroupName(og));
			imgs_for_eps.push_back(fitFull);
			scales.push_back(PI);
			labels.push_back("Symm. (N="+sts.str()+") fit [-pi, pi] "+obsModel->getGroupName(og));


			// extract Q0, Cs, defocus and astigmatism?
			#pragma omp critical
			{
				optOut.setValue(EMDL_IMAGE_EVEN_ZERNIKE_COEFFS, Zernike_coeffs_opt, og);
			}
		}

		FileName fn_root = outPath + "symmetric_aberrations_optics-group_"+ ogstr;
		ColorHelper::writeSignedToEPS(fn_root, 2, imgs_for_eps, scales, labels);
		#pragma omp critical
		{
			fn_eps.push_back(fn_root+".eps");
		}

	}

}

bool AberrationEstimator::isFinished(const MetaDataTable &mdt)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: AberrationEstimator::isFinished: AberrationEstimator not initialized.");
	}

	std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);

	bool allDone = true;

	std::vector<int> ogs = obsModel->getOptGroupsPresent_oneBased(mdt);

	for (int i = 0; i < ogs.size(); i++)
	{
		const int og = ogs[i];

		std::stringstream sts;
		sts << og;

		if (   !exists(outRoot+"_aberr-Axx_optics-group_" + sts.str() + ".mrc")
			|| !exists(outRoot+"_aberr-Axy_optics-group_" + sts.str() + ".mrc")
			|| !exists(outRoot+"_aberr-Ayy_optics-group_" + sts.str() + ".mrc")
			|| !exists(outRoot+"_aberr-bx_optics-group_"  + sts.str() + ".mrc")
			|| !exists(outRoot+"_aberr-by_optics-group_"  + sts.str() + ".mrc"))
		{
			allDone = false;
			break;
		}
	}

	return allDone;
}
