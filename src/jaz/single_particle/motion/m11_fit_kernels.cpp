// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#include "m11_fit_kernels.h"
#include "motion_helper.h"
#include "m11_omp_error.h"

#include <src/jaz/single_particle/new_ft.h>
#include <src/jaz/single_particle/fsc_helper.h>
#include <src/jaz/single_particle/obs_model.h>
#include <src/jaz/single_particle/reference_map.h>
#include <src/jaz/single_particle/interpolation.h>
#include <src/fftw.h>

#include <omp.h>
#include <cmath>
#include <memory>

using namespace gravis;

std::vector<double> m11::powerSpectrum(
		const std::vector<std::vector<Image<Complex>>>& stack, int threads)
{
	const int ic = stack.size();
	const int fc = stack[0].size();
	const int w = stack[0][0].data.xdim;
	const int h = stack[0][0].data.ydim;

	// pixel offsets of every radial bin, in (y, x) scan order
	std::vector<std::vector<int>> bins(w);

	for (int y = 0; y < h; y++)
	for (int x = 0; x < w; x++)
	{
		const double yy = y < w? y : y - h;
		const double xx = x;

		const int r = (int) sqrt(xx*xx + yy*yy);

		if (r >= w) continue;

		bins[r].push_back(y * w + x);
	}

	std::vector<double> out(w, 0.0), wgh(w, 0.0);

	#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
	for (int r = w - 1; r >= 0; r--)
	{
		const std::vector<int>& b = bins[r];
		double o = 0.0, g = 0.0;

		for (int i = 0; i < ic; i++)
		for (int f = 0; f < fc; f++)
		{
			const Complex* data = MULTIDIM_ARRAY(stack[i][f].data);

			for (int k : b)
			{
				const Complex z = data[k];
				o += z.norm();
				g += 1.0;
			}
		}

		out[r] = o;
		wgh[r] = g;
	}

	for (int x = 0; x < w; x++)
	{
		if (wgh[x] > 0.0)
		{
			out[x] /= wgh[x];
		}
	}

	return out;
}

void m11::noiseNormalizeAll(
		std::vector<Image<Complex>>& preds,
		std::vector<std::vector<Image<Complex>>>& movie,
		const std::vector<double>& sigma2, int threads)
{
	const long pc = movie.size();
	const long fc = movie[0].size();
	const long tasks = pc * (fc + 1);

	// MotionHelper::noiseNormalize with the per-pixel radius and divisor
	// sqrt(sigma2[r]*area) tabulated once (same values, same division).
	const int wf = movie[0][0]().xdim;
	const int w = 2*wf - 1;
	const int h = movie[0][0]().ydim;
	const double area = 0.25*PI*w*h;

	std::vector<int> rad(wf * h);
	for (int y = 0; y < h; y++)
	for (int x = 0; x < wf; x++)
	{
		const double yy = y < wf? y : y - h;
		const double xx = x;
		rad[y*wf + x] = (int) sqrt(xx*xx + yy*yy);
	}

	std::vector<double> div(wf, 0.0);
	std::vector<char> zero(wf, 1);
	for (int r = 0; r < wf && r < (int) sigma2.size(); r++)
	{
		if (sigma2[r] != 0.0)
		{
			div[r] = sqrt(sigma2[r]*area);
			zero[r] = 0;
		}
	}

	#pragma omp parallel for num_threads(threads) schedule(dynamic, 4)
	for (long task = 0; task < tasks; task++)
	{
		const long p = task / (fc + 1);
		const long f = task % (fc + 1);

		Image<Complex>& img = (f == fc)? preds[p] : movie[p][f];

		if (img().xdim != wf || img().ydim != h)
		{
			MotionHelper::noiseNormalize(img, sigma2, img);
			continue;
		}

		Complex* data = MULTIDIM_ARRAY(img());
		img.data.xinit = 0;
		img.data.yinit = 0;

		for (int i = 0; i < wf * h; i++)
		{
			const int r = rad[i];

			if (i == 0 || r >= wf || zero[r])
			{
				data[i] = Complex(0.0);
			}
			else
			{
				data[i] = data[i] / div[r];
			}
		}
	}
}

std::vector<std::vector<Image<RFLOAT>>> m11::movieCC(
		const std::vector<std::vector<Image<Complex>>>& movie,
		const std::vector<Image<Complex>>& preds,
		const std::vector<Image<RFLOAT>>& damageWeights,
		double pad, int threads,
		const std::vector<std::vector<d2Vector>>* centers,
		const std::vector<d2Vector>* globComp,
		int cropRadius,
		std::vector<std::vector<t2Vector<int>>>* cropOriginsOut)
{
	const int pc = movie.size();
	const int fc = movie[0].size();

	const int s = movie[0][0]().ydim;
	const int sh = s/2 + 1;

	const int s2 = (int)(pad * s);
	const int sh2 = s2/2 + 1;

	const bool crop = cropRadius > 0;
	const int cropDim = 2 * cropRadius + 1;

	std::vector<std::vector<Image<RFLOAT>>> out(pc, std::vector<Image<RFLOAT>>(fc));

	if (crop)
	{
		cropOriginsOut->assign(pc, std::vector<t2Vector<int>>(fc));
	}

	NewFFT::DoublePlan plan(s2,s2,1);
	m11::OmpError err;

	#pragma omp parallel num_threads(threads)
	{
		// stock buffers: zero-initialised once; rows s/2+1 .. s2-s/2 stay zero
		// (they are never written), all other entries are rewritten per task.
		Image<dComplex> ccsF, ccsFx;
		Image<double> ccsR;
		try
		{
			ccsF = Image<dComplex>(sh2,s2);
			ccsFx = Image<dComplex>(sh2,s2);
			ccsF.data.xinit = 0;
			ccsF.data.yinit = 0;

			ccsR = Image<double>(s2,s2);
			ccsR.data.xinit = 0;
			ccsR.data.yinit = 0;
		}
		catch (...) { err.capture(); }

		#pragma omp for schedule(dynamic, 1)
		for (long task = 0; task < (long) pc * fc; task++)
		{
			if (err.failed()) continue;
			try
			{
			const int p = task / fc;
			const int f = task % fc;

			for (int y = 0; y < s; y++)
				for (int x = 0; x < sh; x++)
				{
					Complex z = movie[p][f](y,x) * damageWeights[f](y,x) * preds[p](y,x).conj();

					const int yy = y < sh? y : s2 - (s - y);

					ccsF(yy,x) = dComplex(z.real, z.imag);
				}

			// c2r destroys its input: transform a copy (stock: preserveInput)
			ccsFx.data = ccsF.data;
			fftw_execute_dft_c2r(plan.getBackward(),
				(fftw_complex*) MULTIDIM_ARRAY(ccsFx.data), MULTIDIM_ARRAY(ccsR.data));

			if (!crop)
			{
				out[p][f] = Image<RFLOAT>(s2,s2);

				for (int y = 0; y < s2; y++)
					for (int x = 0; x < s2; x++)
					{
						out[p][f](y,x) = s * s * ccsR(y,x);
					}
			}
			else
			{
				out[p][f] = Image<RFLOAT>(cropDim, cropDim);

				const int cx = (int)std::llround(pad * ((*centers)[p][f].x + (*globComp)[f].x));
				const int cy = (int)std::llround(pad * ((*centers)[p][f].y + (*globComp)[f].y));
				const int ox = cx - cropRadius;
				const int oy = cy - cropRadius;
				(*cropOriginsOut)[p][f] = t2Vector<int>(ox, oy);

				for (int ly = 0; ly < cropDim; ly++)
				{
					const int sy = INTERPOL_WRAP(oy + ly, s2);
					for (int lx = 0; lx < cropDim; lx++)
					{
						const int sx = INTERPOL_WRAP(ox + lx, s2);
						out[p][f](ly, lx) = s * s * ccsR(sy, sx);
					}
				}
			}
			}
			catch (...) { err.capture(); }
		}
	}
	err.rethrow();

	return out;
}

void m11::updateFCC(
		const std::vector<std::vector<Image<Complex>>>& movie,
		const std::vector<std::vector<d2Vector>>& tracks,
		const MetaDataTable& mdt,
		ReferenceMap* reference, ObservationModel* obsModel,
		const std::vector<int>& s, const std::vector<double>& angpix,
		int s_ref, double angpix_ref,
		Image<RFLOAT>& table, Image<RFLOAT>& weight0, Image<RFLOAT>& weight1,
		int threads)
{
	const int pc = mdt.numberOfObjects();
	if (pc == 0) return;
	const int fc = movie[0].size();

	std::vector<Image<Complex>> preds = reference->predictAll(
		mdt, *obsModel, ReferenceMap::Opposite, threads);

	std::vector<int> og(pc);
	for (int p = 0; p < pc; p++) og[p] = obsModel->getOpticsGroup(mdt, p);

	m11::OmpError err;

	#pragma omp parallel num_threads(threads)
	{
		MultidimArray<Complex> shifted;
		Image<Complex> obs;

		#pragma omp for schedule(dynamic, 1)
		for (int f = 0; f < fc; f++)
		{
			if (err.failed()) continue;
			try
			{
			for (int p = 0; p < pc; p++)
			{
				const int g = og[p];
				MultidimArray<Complex>& src = const_cast<MultidimArray<Complex>&>(movie[p][f]());

				shiftImageInFourierTransform(src, obs(), s[g], -tracks[p][f].x, -tracks[p][f].y);

				const double scale = (s_ref * angpix_ref)/(s[g] * angpix[g]);

				FscHelper::updateFscTable(obs, f, preds[p], scale, table, weight0, weight1);
			}
			}
			catch (...) { err.capture(); }
		}
	}
	err.rethrow();
}
