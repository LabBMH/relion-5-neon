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

#include "magnification_estimator.h"
#include "ctf_refiner.h"

#include <src/jaz/single_particle/reference_map.h>
#include <src/jaz/single_particle/fftw_helper.h>
#include <src/jaz/single_particle/vtk_helper.h>
#include <src/jaz/single_particle/image_log.h>
#include <src/jaz/image/color_helper.h>
#include <src/jaz/optics/magnification_helper.h>
#include <src/jaz/math/equation2x2.h>

#include <type_traits>
#include <omp.h>

static_assert(sizeof(Equation2x2) == 5 * sizeof(double),
              "Equation2x2 must be 5 tightly packed doubles for raw MPI_DOUBLE reduction");
static_assert(std::is_standard_layout<Equation2x2>::value,
              "Equation2x2 must have standard layout for raw MPI_DOUBLE reduction");

using namespace gravis;

MagnificationEstimator::MagnificationEstimator()
	:	write_temp_files(true), ready(false)
{}

void MagnificationEstimator::read(
		IOParser &parser, int argc, char *argv[])
{
	kmin = textToFloat(parser.getOption("--kmin_mag",
				"Inner freq. threshold for anisotropic magnification estimation [Angst]", "20.0"));

	adaptAstig = !parser.checkOption("--keep_astig", "Do not translate astigmatism into new coordinates");
	perMgAstig = !parser.checkOption("--part_astig", "Allow astigmatism to vary among the particles of a micrograph");
}

void MagnificationEstimator::init(
		int verb, int nr_omp_threads,
		bool debug, bool diag,
		std::string outPath,
		ReferenceMap* reference,
		ObservationModel* obsModel,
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

	tl_magEqs.resize(this->nr_omp_threads);
	tl_ctfImg.resize(this->nr_omp_threads);

	const int ogc = obsModel->numberOfOpticsGroups();
	if (!this->write_temp_files)
	{
		magEqs_ram.resize(ogc);
		groupUsed_ram.assign(ogc, 0);
		for (int og = 0; og < ogc; og++)
		{
			magEqs_ram[og] = Volume<Equation2x2>(sh[og], s[og], 1);
			magEqs_ram[og].fill(Equation2x2());
		}
	}
	else
	{
		magEqs_ram.clear();
		groupUsed_ram.clear();
	}

	ready = true;
}

void MagnificationEstimator::getRamBuffer(int og, double*& eqPtr, size_t& numDoubles)
{
	if (og < 0 || og >= static_cast<int>(magEqs_ram.size()) || magEqs_ram[og].voxels.empty())
	{
		eqPtr = nullptr;
		numDoubles = 0;
		return;
	}
	eqPtr = reinterpret_cast<double*>(magEqs_ram[og].data());
	numDoubles = magEqs_ram[og].voxels.size() * 5;
}

void MagnificationEstimator::markRamGroupUsed(int og)
{
	if (og >= 0 && og < static_cast<int>(groupUsed_ram.size()))
	{
		groupUsed_ram[og] = 1;
	}
}

void MagnificationEstimator::writeMicrographResults(
		const MetaDataTable& mdt, int og,
		const Volume<Equation2x2>& magEq) const
{
	std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);

	std::stringstream sts;
	sts << (og+1);

	MagnificationHelper::writeEQs(magEq, outRoot + "_mag_optics-group_" + sts.str());
}

void MagnificationEstimator::processMicrograph(
		long g, MetaDataTable& mdt,
		const std::vector<Image<Complex>>& obs,
		const std::vector<Image<Complex>>& pred,
		const std::vector<Volume<t2Vector<Complex>>>& predGradient,
		bool do_ctf_padding)
{
	if (!ready)
	{
		REPORT_ERROR_STR("ERROR: MagnificationEstimator::processMicrograph: "
						 << "MagnificationEstimator not initialized.");
	}

	std::vector<std::pair<int, std::vector<int>>> particlesByOpticsGroup
			= obsModel->splitParticlesByOpticsGroup(mdt);

	for (int pog = 0; pog < particlesByOpticsGroup.size(); pog++)
	{
		const int og = particlesByOpticsGroup[pog].first;
		const std::vector<int>& partIndices = particlesByOpticsGroup[pog].second;

		// TODO: SHWS 29mar2018: when data is CTF-premultiplied: do we need to change updateScaleFreq??
		if (obsModel->getCtfPremultiplied(og))
			std::cerr << "TODO: check magnification correction with CTF-premultiplied data!!" << std::endl;

		const int pc = partIndices.size();
		const int so = s[og];
		const int sho = sh[og];
		const size_t nPix = static_cast<size_t>(so) * static_cast<size_t>(sho);
		const int nt = nr_omp_threads;
		int actual_nt = 1;

		#pragma omp parallel num_threads(nt)
		{
#ifdef _OPENMP
			#pragma omp single
			{
				actual_nt = omp_get_num_threads();
			}
			const int threadnum = omp_get_thread_num();
#else
			const int threadnum = 0;
#endif

			if (tl_magEqs[threadnum].dimx != sho || tl_magEqs[threadnum].dimy != so || tl_magEqs[threadnum].dimz != 1)
				tl_magEqs[threadnum].resize(sho, so, 1);
			tl_magEqs[threadnum].fill(Equation2x2());

			if (tl_ctfImg[threadnum].data.ydim != so || tl_ctfImg[threadnum].data.xdim != sho)
				tl_ctfImg[threadnum].data.resizeNoCp(1, 1, so, sho);

			Equation2x2* eqPtr = tl_magEqs[threadnum].data();

			#pragma omp for
			for (long pp = 0; pp < pc; pp++)
			{
				const int p = partIndices[pp];

				CTF ctf;
				ctf.readByGroup(mdt, obsModel, p);

				const long w = pred[p].data.xdim;
				const long h = pred[p].data.ydim;
				if (tl_ctfImg[threadnum].data.ydim != h || tl_ctfImg[threadnum].data.xdim != w)
					tl_ctfImg[threadnum].data.resizeNoCp(1, 1, h, w);

				ctf.getFftwImage(tl_ctfImg[threadnum](), h, h, angpix[og], false, false, false, true, do_ctf_padding);

				const Complex* predPtr = MULTIDIM_ARRAY(pred[p].data);
				const Complex* obsPtr  = MULTIDIM_ARRAY(obs[p].data);
				const RFLOAT*  ctfPtr  = MULTIDIM_ARRAY(tl_ctfImg[threadnum].data);
				const t2Vector<Complex>* gradPtr = predGradient[p].data();
				const size_t np = static_cast<size_t>(w) * static_cast<size_t>(h);

				for (size_t idx = 0; idx < np; idx++)
				{
					const Complex vx = predPtr[idx];
					const Complex vy = obsPtr[idx];
					const double c = ctfPtr[idx];

					const double grx = gradPtr[idx].x.real;
					const double gry = gradPtr[idx].y.real;
					const double gix = gradPtr[idx].x.imag;
					const double giy = gradPtr[idx].y.imag;

					const double c2 = c * c;
					const double dr = vy.real - c * vx.real;
					const double di = vy.imag - c * vx.imag;

					Equation2x2& eq = eqPtr[idx];
					eq.Axx += c2 * (grx * grx + gix * gix);
					eq.Axy += c2 * (grx * gry + gix * giy);
					eq.Ayy += c2 * (gry * gry + giy * giy);
					eq.bx  += c * (grx * dr + gix * di);
					eq.by  += c * (gry * dr + giy * di);
				}
			}
		}

		if (!write_temp_files)
		{
			Equation2x2* dstEq = magEqs_ram[og].data();

			#pragma omp parallel for num_threads(nt)
			for (size_t i = 0; i < nPix; i++)
			{
				Equation2x2 acc = dstEq[i];
				for (int t = 0; t < actual_nt; t++)
				{
					acc += tl_magEqs[t].voxels[i];
				}
				dstEq[i] = acc;
			}
			groupUsed_ram[og] = 1;
		}
		else
		{
			Volume<Equation2x2> magEq(sho, so, 1);
			Equation2x2* dstEq = magEq.data();

			#pragma omp parallel for num_threads(nt)
			for (size_t i = 0; i < nPix; i++)
			{
				Equation2x2 acc;
				for (int t = 0; t < actual_nt; t++)
				{
					acc += tl_magEqs[t].voxels[i];
				}
				dstEq[i] = acc;
			}

			writeMicrographResults(mdt, og, magEq);
		}
	}
}

void MagnificationEstimator::parametricFit(
		std::vector<MetaDataTable> &mdts, MetaDataTable &optOut, std::vector<FileName> &fn_eps)
{
	if (!ready)
	{
		REPORT_ERROR_STR("ERROR: MagnificationEstimator::parametricFit: "
					 << "MagnificationEstimator not initialized.");
	}

	if (verb > 0)
	{
		std::cout << " + Fitting anisotropic magnification ..." << std::endl;
	}

	const int gc = mdts.size();
	const int ogc = obsModel->numberOfOpticsGroups();


	std::vector<Matrix2D<RFLOAT>> mat_by_optGroup(ogc);

	#pragma omp parallel for num_threads(nr_omp_threads)
	for (int og = 0; og < ogc; og++)
	{
		Volume<Equation2x2> magEqs(sh[og],s[og],1);

		std::stringstream sts;
		sts << (og+1);

		bool groupPresent = false;

		if (!write_temp_files)
		{
			if (og < static_cast<int>(groupUsed_ram.size()) && groupUsed_ram[og])
			{
				magEqs = magEqs_ram[og];
				groupPresent = true;
			}
		}
		else
		{
			Volume<Equation2x2> magEqsG(sh[og],s[og],1);
			for (long g = 0; g < gc; g++)
			{
				std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdts[g], outPath);

				std::string fn = outRoot + "_mag_optics-group_" + sts.str();

				if (exists(fn+"_Axx.mrc")
				 || exists(fn+"_Axy.mrc")
				 || exists(fn+"_Ayy.mrc")
				 || exists(fn+"_bx.mrc")
				 || exists(fn+"_by.mrc"))
				{
					try
					{
						MagnificationHelper::readEQs(fn, magEqsG);
						magEqs += magEqsG;
						groupPresent = true;
					}
					catch (RelionError e)
					{}
				}
			}
		}

		if (!groupPresent)
		{
			mat_by_optGroup[og] = Matrix2D<RFLOAT>(2,2);
			mat_by_optGroup[og].initIdentity();
			continue;
		}

		std::vector<Image<RFLOAT> > imgs_for_eps;
		std::vector<double> scales;
		std::vector<std::string> labels;

		Image<RFLOAT> flowx, flowy;
		MagnificationHelper::solvePerPixel(magEqs, flowx, flowy);

		Image<RFLOAT> flowxFull, flowyFull;
		FftwHelper::decenterUnflip2D(flowx.data, flowxFull.data);
		FftwHelper::decenterUnflip2D(flowy.data, flowyFull.data);

		ImageLog::write(flowxFull, outPath + "mag_disp_x_optics-group_" + sts.str());
		ImageLog::write(flowyFull, outPath + "mag_disp_y_optics-group_" + sts.str());

		imgs_for_eps.push_back(flowxFull);
		scales.push_back(1.);
		labels.push_back("X-disp obs [-1,+1] "+obsModel->getGroupName(og));

		imgs_for_eps.push_back(flowyFull);
		scales.push_back(1.);
		labels.push_back("Y-disp obs [-1,+1] "+obsModel->getGroupName(og));


		Image<RFLOAT> freqWght = reference->getHollowWeight(kmin, s[og], angpix[og]);

		Matrix2D<RFLOAT> mat = MagnificationHelper::solveLinearlyFreq(magEqs, freqWght, flowx, flowy);

		FftwHelper::decenterUnflip2D(flowx.data, flowxFull.data);
		FftwHelper::decenterUnflip2D(flowy.data, flowyFull.data);

		ImageLog::write(flowxFull, outPath + "mag_disp_x_fit_optics-group_" + sts.str());
		ImageLog::write(flowyFull, outPath + "mag_disp_y_fit_optics-group_" + sts.str());


		imgs_for_eps.push_back(flowxFull);
		scales.push_back(1.);
		labels.push_back("X-disp fit [-1,+1] "+obsModel->getGroupName(og));

		imgs_for_eps.push_back(flowyFull);
		scales.push_back(1.);
		labels.push_back("Y-disp fit [-1,+1] "+obsModel->getGroupName(og));

#ifdef DEBUG
		std::ofstream os(outPath + "mag_matrix_optics-group_" + sts.str() + ".txt");
		os << mat(0,0) << " " << mat(0,1) << "\n";
		os << mat(1,0) << " " << mat(1,1) << "\n";
		os.close();
#endif
		mat_by_optGroup[og] = mat;

		Matrix2D<RFLOAT> mat0 = obsModel->getMagMatrix(og);
		Matrix2D<RFLOAT> mat1 = mat * mat0;

		Matrix2D<RFLOAT> u, vh;
		Matrix1D<RFLOAT> eig;
		svdcmp(mat1, u, eig, vh);
		const RFLOAT mean_mag = (eig(0) + eig(1)) / 2;
		const RFLOAT aniso_mag = fabs(eig(0) - eig(1));// / mean_mag;
		
		#pragma omp critical
		{
			optOut.setValue(EMDL_IMAGE_MAG_MATRIX_00, mat1(0,0), og);
			optOut.setValue(EMDL_IMAGE_MAG_MATRIX_01, mat1(0,1), og);
			optOut.setValue(EMDL_IMAGE_MAG_MATRIX_10, mat1(1,0), og);
			optOut.setValue(EMDL_IMAGE_MAG_MATRIX_11, mat1(1,1), og);

			obsModel->setMagMatrix(og, mat1);

			std::cout << "   - Magnification anisotropy of optics group #" << (og + 1) << " named '" << obsModel->getGroupName(og) << "': " << (aniso_mag * 100.0) <<  " %" << std::endl;
			if (fabs(mean_mag - 1) > 0.005)
			{
				std::cerr << "WARNING: Overall magnification of optics group #" << (og + 1) << " (" << obsModel->getGroupName(og) << ") differs from the nominal pixel size by " << ((mean_mag - 1) * 100) << " %.\n";
				std::cerr << "WARNING: This overall difference changes the actual pixel size of the reconstruction!" << std::endl;
			}
		}

		FileName fn_root = outPath + "mag_disp_optics-group_"+ sts.str();
		ColorHelper::writeSignedToEPS(fn_root, 2, imgs_for_eps, scales, labels);
		#pragma omp critical
		{
			fn_eps.push_back(fn_root+".eps");
		}
	}

	obsModel->hasMagMatrices = true;

	if (adaptAstig)
	{
		MagnificationHelper::adaptAstigmatism(mat_by_optGroup, mdts, !perMgAstig, obsModel);
	}
}

bool MagnificationEstimator::isFinished(
		const MetaDataTable &mdt)
{
	if (!ready)
	{
		REPORT_ERROR("ERROR: TiltEstimator::isFinished: DefocusEstimator not initialized.");
	}

	std::string outRoot = CtfRefiner::getOutputFilenameRoot(mdt, outPath);

	bool allThere = true;

	std::vector<int> ogp = obsModel->getOptGroupsPresent_zeroBased(mdt);

	for (int pog = 0; pog < ogp.size(); pog++)
	{
		const int og = ogp[pog];

		std::stringstream sts;
		sts << (og+1);
		std::string ogstr = sts.str();

		if(  !exists(outRoot+"_mag_optics-group_"+ogstr+"_Axx.mrc")
		  || !exists(outRoot+"_mag_optics-group_"+ogstr+"_Axy.mrc")
		  || !exists(outRoot+"_mag_optics-group_"+ogstr+"_Ayy.mrc")
		  || !exists(outRoot+"_mag_optics-group_"+ogstr+"_bx.mrc")
		  || !exists(outRoot+"_mag_optics-group_"+ogstr+"_by.mrc"))
		{
			allThere = false;
			break;
		}
	}

	return allThere;
}
