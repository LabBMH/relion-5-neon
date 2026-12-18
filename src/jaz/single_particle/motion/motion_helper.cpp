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

#include "motion_helper.h"

#include <src/jaz/single_particle/img_proc/filter_helper.h>
#include <src/jaz/single_particle/img_proc/image_op.h>
#include <src/jaz/single_particle/image_log.h>
#include <src/jaz/single_particle/interpolation.h>
#include <src/jaz/optimization/nelder_mead.h>
#include <src/jaz/single_particle/Fourier_helper.h>
#include <src/jaz/optimization/gradient_descent.h>
#include <src/jaz/single_particle/t_complex.h>
#include <src/jaz/single_particle/new_ft.h>
#include <src/fftw_plan_cache.h>
#include <cstring>
#include <omp.h>

using namespace gravis;

std::vector<std::vector<Image<RFLOAT>>> MotionHelper::movieCC(
		const std::vector<std::vector<Image<Complex>>>& movie,
		const std::vector<Image<Complex>>& preds,
		const std::vector<Image<RFLOAT> > &damageWeights,
		double pad, int threads)
{
	const int pc = static_cast<int>(movie.size());
	std::vector<std::vector<Image<RFLOAT>>> out(pc);
	if (pc == 0 || movie[0].empty())
		return out;

	const int fc = static_cast<int>(movie[0].size());
	const int s  = static_cast<int>(movie[0][0]().ydim);
	const int sh = s / 2 + 1;

	const int s2  = static_cast<int>(pad * s);
	const int sh2 = s2 / 2 + 1;
	const bool is_padded = (s2 != s);
	const size_t n_c2 = static_cast<size_t>(s2) * static_cast<size_t>(sh2);
	const size_t n_r2 = static_cast<size_t>(s2) * static_cast<size_t>(s2);
	const double s_sq = static_cast<double>(s) * static_cast<double>(s);

	for (int p = 0; p < pc; p++)
	{
		out[p].resize(fc);
	}

	if (threads < 1) threads = 1;
	fftw_plan plan = relion_fftw::AlignedPlanCache2D::getC2R(s2, s2);

	const long long total_pf = static_cast<long long>(pc) * static_cast<long long>(fc);

	#pragma omp parallel num_threads(threads)
	{
		relion_fftw::AlignedBuffer<fftw_complex> ccsF(n_c2);
		relion_fftw::AlignedBuffer<double> ccsR(n_r2);
		fftw_complex *f_ptr = ccsF.data();
		double *r_ptr = ccsR.data();

		#pragma omp for schedule(static)
		for (long long idx = 0; idx < total_pf; idx++)
		{
			const int p = static_cast<int>(idx / fc);
			const int f = static_cast<int>(idx - static_cast<long long>(p) * fc);

			// Aligned C2R plan does not preserve input; zero padded (sh2, s2) outside (sh, s) before every Z2D!
			if (is_padded)
			{
				std::memset(f_ptr, 0, n_c2 * sizeof(fftw_complex));
			}

			const Complex *mov_ptr  = MULTIDIM_ARRAY(movie[p][f].data);
			const RFLOAT  *dmg_ptr  = MULTIDIM_ARRAY(damageWeights[f].data);
			const Complex *pred_ptr = MULTIDIM_ARRAY(preds[p].data);

			for (int y = 0; y < s; y++)
			{
				const int yy = (y < sh) ? y : (s2 - (s - y));
				const Complex *m_row = mov_ptr + static_cast<size_t>(y) * static_cast<size_t>(sh);
				const RFLOAT  *d_row = dmg_ptr + static_cast<size_t>(y) * static_cast<size_t>(sh);
				const Complex *p_row = pred_ptr + static_cast<size_t>(y) * static_cast<size_t>(sh);
				fftw_complex  *o_row = f_ptr + static_cast<size_t>(yy) * static_cast<size_t>(sh2);

				for (int x = 0; x < sh; x++)
				{
					const double w  = static_cast<double>(d_row[x]);
					const double mr = static_cast<double>(m_row[x].real) * w;
					const double mi = static_cast<double>(m_row[x].imag) * w;
					const double pr = static_cast<double>(p_row[x].real);
					const double pi = static_cast<double>(p_row[x].imag);
					// (mr + i*mi) * (pr - i*pi)
					o_row[x][0] = mr * pr + mi * pi;
					o_row[x][1] = mi * pr - mr * pi;
				}
			}

			fftw_execute_dft_c2r(plan, f_ptr, r_ptr);

			out[p][f].data.resizeNoCp(1, 1, s2, s2);
			out[p][f].data.xinit = 0;
			out[p][f].data.yinit = 0;
			RFLOAT *dst = MULTIDIM_ARRAY(out[p][f].data);
			for (size_t k = 0; k < n_r2; k++)
			{
				dst[k] = static_cast<RFLOAT>(s_sq * r_ptr[k]);
			}
		}
	}

	return out;
}

/*std::vector<std::vector<Image<RFLOAT>>> MotionHelper::movieCC(
	Projector& projector0,
	Projector& projector1,
	const ObservationModel &obsModel,
	const MetaDataTable &viewParams,
	const std::vector<std::vector<Image<Complex> > > &movie,
	const std::vector<double> &sigma2,
	const std::vector<Image<RFLOAT> > &damageWeights,
	std::vector<ParFourierTransformer>& fts, int threads)
{
	const int pc = movie.size();
	const int fc = movie[0].size();

	const int s = movie[0][0]().ydim;
	const int sh = s/2 + 1;

	std::vector<std::vector<Image<RFLOAT>>> out(pc);

	std::vector<Image<Complex>> ccsFs(threads);
	std::vector<Image<RFLOAT>> ccsRs(threads);

	for (int t = 0; t < threads; t++)
	{
		ccsFs[t] = Image<Complex>(sh,s);
		ccsFs[t].data.xinit = 0;
		ccsFs[t].data.yinit = 0;

		ccsRs[t] = Image<RFLOAT>(s,s);
		ccsRs[t].data.xinit = 0;
		ccsRs[t].data.yinit = 0;
	}

	Image<Complex> pred;

	for (int p = 0; p < pc; p++)
	{
		out[p] = std::vector<Image<RFLOAT>>(fc);

		for (int f = 0; f < fc; f++)
		{
			out[p][f] = Image<RFLOAT>(s,s);
		}

		int randSubset;
		viewParams.getValue(EMDL_PARTICLE_RANDOM_SUBSET, randSubset, p);
		randSubset -= 1;

		if (randSubset == 0)
		{
			pred = obsModel.predictObservation(projector0, viewParams, p, true, true);
		}
		else
		{
			pred = obsModel.predictObservation(projector1, viewParams, p, true, true);
		}

		noiseNormalize(pred, sigma2, pred);

		#pragma omp parallel for num_threads(threads)
		for (int f = 0; f < fc; f++)
		{
			int t = omp_get_thread_num();

			for (int y = 0; y < s; y++)
			for (int x = 0; x < sh; x++)
			{
				ccsFs[t](y,x) = movie[p][f](y,x) * damageWeights[f](y,x) * pred(y,x).conj();
			}

			fts[t].inverseFourierTransform(ccsFs[t](), ccsRs[t]());

			for (int y = 0; y < s; y++)
			for (int x = 0; x < s; x++)
			{
				out[p][f](y,x) = s * s * ccsRs[t](y,x);
			}
		}
	}

	return out;
}*/

/*std::vector<d2Vector> MotionHelper::getGlobalTrack(
	const std::vector<std::vector<Image<RFLOAT>>>& movieCC)
{
	const int pc = movieCC.size();
	const int fc = movieCC[0].size();

	const int s = movieCC[0][0]().xdim;
	const int sh = s/2 + 1;

	std::vector<d2Vector> out(fc);
	const double eps = 1e-30;

	std::vector<Image<RFLOAT>> e_sum(fc);

	for (int f = 0; f < fc; f++)
	{
		e_sum[f] = Image<RFLOAT>(s, s);
		e_sum[f].data.initZeros();

		for (int p = 0; p < pc; p++)
		{
			for (int y = 0; y < s; y++)
			for (int x = 0; x < s; x++)
			{
				e_sum[f](y,x) += movieCC[p][f](y,x);
			}
		}

		d2Vector pos = Interpolation::quadraticMaxWrapXY(e_sum[f], eps);

		if (pos.x >= sh) pos.x -= s;
		if (pos.y >= sh) pos.y -= s;

		out[f] = pos;
	}

	return out;
}*/

std::vector<Image<RFLOAT> > MotionHelper::addCCs(
		const std::vector<std::vector<Image<RFLOAT>>> &movieCC)
{
	const int pc = movieCC.size();
	const int fc = movieCC[0].size();

	const int s = movieCC[0][0]().xdim;

	std::vector<Image<RFLOAT>> e_sum(fc);

	for (int f = 0; f < fc; f++)
	{
		e_sum[f] = Image<RFLOAT>(s, s);
		e_sum[f].data.initZeros();

		for (int p = 0; p < pc; p++)
		{
			for (int y = 0; y < s; y++)
				for (int x = 0; x < s; x++)
				{
					e_sum[f](y,x) += movieCC[p][f](y,x);
				}
		}
	}

	return e_sum;
}

std::vector<d2Vector> MotionHelper::getGlobalTrack(
		const std::vector<Image<RFLOAT>> &movieCcSum, double cc_pad)
{
	const int fc = movieCcSum.size();

	const int s = movieCcSum[0]().xdim;
	const int sh = s/2 + 1;

	std::vector<d2Vector> out(fc);
	const double eps = 1e-30;

	for (int f = 0; f < fc; f++)
	{
		d2Vector pos = Interpolation::quadraticMaxWrapXY(movieCcSum[f], eps);

		if (pos.x >= sh) pos.x -= s;
		if (pos.y >= sh) pos.y -= s;

		out[f] = pos/cc_pad;
	}

	return out;
}

std::vector<d2Vector> MotionHelper::getGlobalOffsets(
		const std::vector<std::vector<Image<RFLOAT>>>& movieCC,
		const std::vector<std::vector<gravis::d2Vector>>& initialTracks,
		double cc_pad, double sigma, int wMax, int hMax, int threads)
{
	const int pc = movieCC.size();
	const int fc = movieCC[0].size();
	const int s = movieCC[0][0]().xdim;
	const int sh = s/2 + 1;
	const double eps = 1e-30;

	std::vector<d2Vector> out(pc);
	Image<RFLOAT> weight(s,s);

	for (int y = 0; y < s; y++)
		for (int x = 0; x < s; x++)
		{
			double xx = x >= sh? x - s: x;
			double yy = y >= sh? y - s: y;

			weight(y,x) = exp(-0.5*(xx*xx + yy*yy)/(sigma*sigma));
		}

#pragma omp parallel for num_threads(threads)
	for (int p = 0; p < pc; p++)
	{
		Image<RFLOAT> pSum(s,s);
		pSum.data.initZeros();

		for (int f = 0; f < fc; f++)
		{
			const d2Vector g = initialTracks[p][f];

			for (int y = 0; y < s; y++)
				for (int x = 0; x < s; x++)
				{
					pSum(y,x) += Interpolation::cubicXY(movieCC[p][f], x + g.x, y + g.y, 0, 0, true);
				}
		}

		for (int y = 0; y < s; y++)
			for (int x = 0; x < s; x++)
			{
				pSum(y,x) *= weight(y,x);
			}

		d2Vector out_p = Interpolation::quadraticMaxWrapXY(pSum, eps, wMax, hMax);
		
		if (out_p.x >= sh) out_p.x -= s;
		if (out_p.y >= sh) out_p.y -= s;

		out[p] = out_p/cc_pad;
	}

	return out;
}

void MotionHelper::NoiseNormLut::build(int h_in, int wf_in, const std::vector<double>& sigma2)
{
	h = h_in;
	wf = wf_in;
	const int w = 2 * wf - 1;
	const double area = 0.25 * PI * static_cast<double>(w) * static_cast<double>(h);

	inv_norm.assign(wf, 0.0);
	const int nsig = static_cast<int>(sigma2.size());
	for (int r = 0; r < wf; r++)
	{
		if (r < nsig && sigma2[r] != 0.0)
		{
			inv_norm[r] = 1.0 / std::sqrt(sigma2[r] * area);
		}
	}

	r_lut.assign(static_cast<size_t>(h) * static_cast<size_t>(wf), -1);
	for (int y = 0; y < h; y++)
	{
		const double yy = (y < wf) ? static_cast<double>(y) : static_cast<double>(y - h);
		const double yy2 = yy * yy;
		int *lut_row = r_lut.data() + static_cast<size_t>(y) * static_cast<size_t>(wf);
		for (int x = 0; x < wf; x++)
		{
			const double xx = static_cast<double>(x);
			const int r = static_cast<int>(std::sqrt(xx * xx + yy2));
			if (r < wf)
				lut_row[x] = r;
		}
	}
	if (!r_lut.empty())
		r_lut[0] = -1; // DC (x == 0, y == 0) is always zeroed
}

void MotionHelper::noiseNormalize(
		const Image<Complex> &img, const NoiseNormLut& lut, Image<Complex>& dest)
{
	const int wf = static_cast<int>(img().xdim);
	const int h  = static_cast<int>(img().ydim);

	if (dest.data.xdim != img.data.xdim || dest.data.ydim != img.data.ydim)
	{
		dest.data.reshape(img.data);
	}

	dest.data.xinit = 0;
	dest.data.yinit = 0;

	const Complex *src_ptr = MULTIDIM_ARRAY(img.data);
	Complex *dst_ptr = MULTIDIM_ARRAY(dest.data);
	const int *rlut = lut.r_lut.data();
	const double *inorm = lut.inv_norm.data();
	const size_t n2d = static_cast<size_t>(h) * static_cast<size_t>(wf);

	for (size_t k = 0; k < n2d; k++)
	{
		const int r = rlut[k];
		if (r < 0)
		{
			dst_ptr[k] = Complex(0.0, 0.0);
		}
		else
		{
			const double sc = inorm[r];
			dst_ptr[k].real = static_cast<RFLOAT>(static_cast<double>(src_ptr[k].real) * sc);
			dst_ptr[k].imag = static_cast<RFLOAT>(static_cast<double>(src_ptr[k].imag) * sc);
		}
	}
}

void MotionHelper::noiseNormalize(
		const Image<Complex> &img, const std::vector<double> &sigma2, Image<Complex>& dest)
{
	const int wf = static_cast<int>(img().xdim);
	const int w  = 2 * wf - 1;
	const int h  = static_cast<int>(img().ydim);

	const double area = 0.25 * PI * static_cast<double>(w) * static_cast<double>(h);
	std::vector<double> inv_norm(wf, 0.0);
	const int nsig = static_cast<int>(sigma2.size());
	for (int r = 0; r < wf; r++)
	{
		if (r < nsig && sigma2[r] != 0.0)
			inv_norm[r] = 1.0 / std::sqrt(sigma2[r] * area);
	}

	if (dest.data.xdim != img.data.xdim || dest.data.ydim != img.data.ydim)
	{
		dest.data.reshape(img.data);
	}

	dest.data.xinit = 0;
	dest.data.yinit = 0;

	const Complex *src_ptr = MULTIDIM_ARRAY(img.data);
	Complex *dst_ptr = MULTIDIM_ARRAY(dest.data);

	for (int y = 0; y < h; y++)
	{
		const double yy = (y < wf) ? static_cast<double>(y) : static_cast<double>(y - h);
		const double yy2 = yy * yy;
		const Complex *srow = src_ptr + static_cast<size_t>(y) * static_cast<size_t>(wf);
		Complex *drow = dst_ptr + static_cast<size_t>(y) * static_cast<size_t>(wf);
		for (int x = 0; x < wf; x++)
		{
			if (x == 0 && y == 0)
			{
				drow[0] = Complex(0.0, 0.0);
				continue;
			}
			const double xx = static_cast<double>(x);
			const int r = static_cast<int>(std::sqrt(xx * xx + yy2));
			if (r >= wf || inv_norm[r] == 0.0)
			{
				drow[x] = Complex(0.0, 0.0);
			}
			else
			{
				const double sc = inv_norm[r];
				drow[x].real = static_cast<RFLOAT>(static_cast<double>(srow[x].real) * sc);
				drow[x].imag = static_cast<RFLOAT>(static_cast<double>(srow[x].imag) * sc);
			}
		}
	}
}

void MotionHelper::writeTracks(
		const std::vector<std::vector<d2Vector>>& tracksInPix,
		std::string fn, double angpix)
{
	const int pc = tracksInPix.size();
	const int fc = tracksInPix[0].size();

	std::string path = fn.substr(0, fn.find_last_of('/'));
	mktree(path);

	std::ofstream ofs(fn);
	MetaDataTable mdt;

	mdt.setName("general");
	mdt.setIsList(true);
	mdt.addObject();
	mdt.setValue(EMDL_PARTICLE_NUMBER, pc);

	mdt.write(ofs);
	mdt.clear();

	for (int p = 0; p < pc; p++)
	{
		std::stringstream sts;
		sts << p;
		mdt.setName(sts.str());

		for (int f = 0; f < fc; f++)
		{
			mdt.addObject();
			
			mdt.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, angpix * tracksInPix[p][f].x);
			mdt.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, angpix * tracksInPix[p][f].y);
		}

		mdt.write(ofs);
		mdt.clear();
	}
}

std::vector<std::vector<d2Vector>> MotionHelper::readTracksInPix(std::string fn, double angpix)
{
	std::ifstream ifs(fn);

	if (!ifs)
	{
		REPORT_ERROR("MotionHelper::readTracks: unable to read " + fn + ".");
	}

	MetaDataTable mdt;

	mdt.readStar(ifs, "general");

	int pc;

	if (!mdt.getValue(EMDL_PARTICLE_NUMBER, pc))
	{
		REPORT_ERROR("MotionHelper::readTracks: missing particle number in "+fn+".");
	}

	std::vector<std::vector<d2Vector>> out(pc);
	int fc = 0, lastFc = 0;

	for (int p = 0; p < pc; p++)
	{
		std::stringstream sts;
		sts << p;
		mdt.readStar(ifs, sts.str());

		fc = mdt.numberOfObjects();

		if (p > 0 && fc != lastFc)
		{
			REPORT_ERROR("MotionHelper::readTracks: broken file: "+fn+".");
		}

		lastFc = fc;

		out[p] = std::vector<d2Vector>(fc);

		for (int f = 0; f < fc; f++)
		{
			mdt.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, out[p][f].x, f);
			mdt.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, out[p][f].y, f);
			
			out[p][f] /= angpix;
		}
	}

	return out;
}


