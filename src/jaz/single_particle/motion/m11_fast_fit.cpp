// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
// POL-M11 fast motion-fit path (MotionEstimator::m11FastFit).
//
// Same model and optimiser as the stock fit; only numerics change:
//  - observations from the single-precision, output-pruned extraction FFT,
//    kept un-normalised in float (M11FastObs);
//  - the per-particle power normalisation and the whitening are folded into
//    per-(particle, radius) factors applied where the data are used (CC input
//    and FCC), from partial sums taken during extraction;
//  - cross-correlation maps by a single-precision c2r that only transforms the
//    rows of the cropped (2R+1)^2 window around each initial track (B1 crop,
//    with the stock full-map retry when a track leaves the window);
//  - FCC phase shifts by separable (x, y) phase factors, FSC bin indices
//    tabulated once.
// Everything is accumulated in a fixed order: the result does not depend on
// the thread count or on the number of concurrent micrograph workers.
// RELION_M11_EXACT=1 (or RELION_M11_FFT=exact) uses the exact path instead.

#include "motion_estimator.h"
#include "motion_helper.h"
#include "m11_gp_motion_fit.h"
#include "m11_fit_loader.h"
#include "m11_fit_timers.h"
#include "m11_omp_error.h"

#include <src/jaz/single_particle/micrograph_handler.h>
#include <src/jaz/single_particle/obs_model.h>
#include <src/jaz/single_particle/reference_map.h>
#include <src/jaz/single_particle/interpolation.h>

#include <fftw3.h>
#include <omp.h>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>

using namespace gravis;

namespace
{
	struct CCPlans
	{
		int s = 0;
		fftwf_plan col = 0, row = 0;
		std::vector<fftwf_complex*> colT, rowC;
		std::vector<float*> rowR;

		~CCPlans() { clear(); }

		void clear()
		{
			for (auto* p : colT) fftwf_free(p);
			for (auto* p : rowC) fftwf_free(p);
			for (auto* p : rowR) fftwf_free(p);
			colT.clear(); rowC.clear(); rowR.clear();
			#pragma omp critical(FourierTransformer_fftw_plan)
			{
				if (col) fftwf_destroy_plan(col);
				if (row) fftwf_destroy_plan(row);
			}
			col = row = 0;
			s = 0;
		}

		void ensure(int s_, int threads)
		{
			if (s_ != s) clear();
			s = s_;
			const int wh = s/2 + 1;

			colT.reserve(threads); rowC.reserve(threads); rowR.reserve(threads);
			while ((int) colT.size() < threads)
			{
				// allocate one thread's buffers completely before committing them
				fftwf_complex* c = fftwf_alloc_complex((size_t) wh * s);
				fftwf_complex* rc = fftwf_alloc_complex((size_t) wh);
				float* rr = fftwf_alloc_real((size_t) s);
				if (!c || !rc || !rr)
				{
					fftwf_free(c); fftwf_free(rc); fftwf_free(rr);
					REPORT_ERROR("M11: out of memory (CC buffers)");
				}
				colT.push_back(c); rowC.push_back(rc); rowR.push_back(rr);
			}

			if (!col || !row)
			{
				// create both plans or neither
				int n1 = s;
				fftwf_plan cp = 0, rp = 0;
				#pragma omp critical(FourierTransformer_fftw_plan)
				{
					if (col) fftwf_destroy_plan(col);
					if (row) fftwf_destroy_plan(row);
					col = row = 0;
#if defined(MKLFFT) || defined(HAVE_FFTW_THREADS)
					fftwf_plan_with_nthreads(1);
#endif
					cp = fftwf_plan_many_dft(1, &n1, wh,
						colT[0], NULL, 1, s, colT[0], NULL, 1, s,
						FFTW_BACKWARD, FFTW_ESTIMATE);
					rp = fftwf_plan_dft_c2r_1d(s, rowC[0], rowR[0], FFTW_ESTIMATE);
					if (!cp || !rp)
					{
						if (cp) fftwf_destroy_plan(cp);
						if (rp) fftwf_destroy_plan(rp);
						cp = rp = 0;
					}
				}
				if (!cp) REPORT_ERROR("M11: FFTW single-precision CC plans failed");
				col = cp;
				row = rp;
			}
		}
	};

}

bool MotionEstimator::m11FastSupported() const
{
	return M11FitLoader::enabled() && M11FitLoader::fastExtraction()
	    && !global_init && !globOff && !diag && !no_whitening && cc_pad == 1.0;
}

MotionEstimator::M11FastResult MotionEstimator::m11FastFit(
		const MetaDataTable& mdt, int ogmg,
		MicrographHandler& mh, M11FitLoader& loader, M11FastObs& obs,
		int nthreads, int cropRadius, bool do_update_FCC,
		std::vector<d2Vector>& positions,
		std::vector<std::vector<d2Vector>>& tracksOut, bool& hasNaNs,
		Image<RFLOAT>& table, Image<RFLOAT>& weight0, Image<RFLOAT>& weight1)
{
	hasNaNs = false;
	const int pc = mdt.numberOfObjects();
	const int T = std::max(1, nthreads);
	const int sOut = s[ogmg];
	const int wh = sOut/2 + 1;

	for (int p = 0; p < pc; p++)
	{
		mdt.getValue(EMDL_IMAGE_COORD_X, positions[p].x, p);
		mdt.getValue(EMDL_IMAGE_COORD_Y, positions[p].y, p);
	}

	std::vector<std::vector<d2Vector>> initialTracks;
	std::vector<d2Vector> globComp;

	// Unsupported input -> Unsupported (the M11 exact loader or the stock
	// loader takes it). A load failure (missing movie/metadata/gain, unreadable
	// TIFF) -> LoadFailed: the caller uses the stock reader directly, which
	// reports/skips the micrograph exactly as stock does.
	try
	{
		{
			m11::Scope sc(m11::TRACKS);
			mh.loadInitialTracks(mdt, angpix[ogmg], positions, initialTracks, unregGlob, globComp);
		}
		if ((int) initialTracks.size() != pc || (int) globComp.size() != fc) return M11FastResult::Unsupported;

		m11::Scope sc(m11::LOAD);
		if (!loader.loadFast(mdt, mh, sOut, angpix[ogmg], T, obs)) return M11FastResult::Unsupported;
	}
	catch (const RelionError&)
	{
		return M11FastResult::LoadFailed;
	}

	// Free large decoded frame batch buffers immediately before allocating
	// predictions, A, and correlation maps (protects 62 GiB nodes and --sbs).
	if (mh.saveMem || loader.decodedFramesBytes() >= (64ULL << 20))
	{
		loader.releaseFrames();
	}

	std::unique_ptr<m11::Scope> scW(new m11::Scope(m11::WHITEN));

	// per-particle power normalisation (StackHelper::computePower)
	// A particle with zero (or non-finite) power would poison the shared noise
	// spectrum (stock: NaN for the whole movie); it is excluded instead
	// (zero weight in the spectrum, the CC and the FCC).
	const double cntFrame = (double) sOut * (2.0 * wh - 1.0) - 1.0;
	std::vector<double> cP(pc);
	std::vector<char> valid(pc, 0);
	int pcValid = 0;
	for (int p = 0; p < pc; p++)
	{
		double v = 0.0;
		for (int f = 0; f < fc; f++) v += obs.power[(size_t) p * fc + f];
		const double scale2 = v / (cntFrame * fc);
		cP[p] = sOut * sqrt(scale2 / fc);
		if (cP[p] > 0.0 && std::isfinite(cP[p]))
		{
			valid[p] = 1;
			pcValid++;
		}
	}
	if (pcValid < pc && verb > 0)
	{
		std::cerr << " - POL-M11: " << (pc - pcValid) << " particle(s) without signal power in "
		          << mh.cpuMovieName() << " excluded from the fit." << std::endl;
	}

	// radial noise spectrum of the normalised observations (powerSpectrum)
	std::vector<double> sigma2(wh, 0.0);
	{
		std::vector<double> acc(wh, 0.0);
		for (int p = 0; p < pc; p++)
		{
			if (!valid[p]) continue;
			const double ic2 = 1.0 / (cP[p] * cP[p]);
			for (int f = 0; f < fc; f++)
			{
				const double* sp = obs.specAt(p, f);
				for (int r = 0; r < wh; r++) acc[r] += sp[r] * ic2;
			}
		}
		for (int r = 0; r < wh; r++)
		{
			const double n = (double) obs.binCount[r] * pcValid * fc;
			sigma2[r] = n > 0.0 ? acc[r] / n : 0.0;
		}
	}

	// whitening divisor (MotionHelper::noiseNormalize), 0 where zeroed
	const double area = 0.25 * PI * (2*wh - 1) * sOut;
	std::vector<double> invDiv(wh, 0.0);
	for (int r = 0; r < wh; r++)
	{
		if (sigma2[r] != 0.0) invDiv[r] = 1.0 / sqrt(sigma2[r] * area);
	}

	const int* rbin = obs.rbin.data();
	const int npix = sOut * wh;

	// whitened observation factor g_p[r] = 1 / (c_p div[r]); pixel (0,0) = 0
	auto obsFactor = [&](int p, int i) -> double
	{
		const int r = rbin[i];
		if (i == 0 || r >= wh || !valid[p]) return 0.0;
		return invDiv[r] / cP[p];
	};

	scW.reset();

	// --- predictions of the own half (whitened), folded into A_p ---
	std::unique_ptr<m11::Scope> scP(new m11::Scope(m11::PRED));
	std::vector<Image<Complex>> preds = reference->predictAll(
		mdt, *obsModel, ReferenceMap::Own, T);
	scP.reset();

	// shapes must match the fit geometry of this micrograph's optics group
	for (int p = 0; p < pc; p++)
	{
		if (preds[p]().xdim != wh || preds[p]().ydim != sOut)
		{
			REPORT_ERROR_STR("POL-M11: prediction of particle " << p << " in " << mh.cpuMovieName()
			                 << " is " << preds[p]().xdim << "x" << preds[p]().ydim << ", expected "
			                 << wh << "x" << sOut << " (mixed optics-group box sizes in one micrograph?)");
		}
	}
	if ((int) damageWeights[ogmg].size() < fc
	    || damageWeights[ogmg][0]().xdim != wh || damageWeights[ogmg][0]().ydim != sOut)
	{
		REPORT_ERROR("POL-M11: damage weights do not match the fit geometry.");
	}

	scW.reset(new m11::Scope(m11::WHITEN));
	// A_p(i) = conj(pred_w(i)) * g_p(i): CC input = obs * dmg[f] * A_p
	std::vector<float> A((size_t) pc * npix * 2);
	#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
	for (int p = 0; p < pc; p++)
	{
		const Complex* pr = MULTIDIM_ARRAY(preds[p]());
		float* a = A.data() + (size_t) p * npix * 2;

		for (int i = 0; i < npix; i++)
		{
			const int r = rbin[i];
			const double pw = (i == 0 || r >= wh) ? 0.0 : invDiv[r];
			const double g = obsFactor(p, i) * pw;
			a[2*i]   = (float)( pr[i].real * g);
			a[2*i+1] = (float)(-pr[i].imag * g);
		}
	}

	std::vector<float> dmg((size_t) fc * npix);
	for (int f = 0; f < fc; f++)
	{
		const RFLOAT* dw = MULTIDIM_ARRAY(damageWeights[ogmg][f]());
		for (int i = 0; i < npix; i++) dmg[(size_t) f * npix + i] = (float) dw[i];
	}
	preds.clear();
	scW.reset();

	// --- cross-correlation maps (cropped, or full on retry) ---
	// per-worker CC buffers and plans (kept with the worker's observations)
	if (!obs.ccState) obs.ccState = std::shared_ptr<void>(new CCPlans(), [](void* q) { delete (CCPlans*) q; });
	CCPlans& cc = *(CCPlans*) obs.ccState.get();
	cc.ensure(sOut, T);

	const double ss = (double) sOut * (double) sOut;

	auto computeCC = [&](int R,
		std::vector<std::vector<Image<float>>>& ccOut,
		std::vector<std::vector<t2Vector<int>>>& origins)
	{
		const bool crop = R > 0 && 2*R + 1 < sOut;
		const int dim = crop ? 2*R + 1 : sOut;

		ccOut.assign(pc, std::vector<Image<float>>(fc));
		origins.assign(pc, std::vector<t2Vector<int>>(fc, t2Vector<int>(0,0)));
		m11::OmpError err;

		#pragma omp parallel for num_threads(T) schedule(dynamic, 1)
		for (long task = 0; task < (long) pc * fc; task++)
		{
			if (err.failed()) continue;
			try
			{
			const int p = task / fc;
			const int f = task % fc;
			const int t = omp_get_thread_num();

			if (!valid[p])
			{
				// excluded particle: zero correlation, its observations are not read
				int ox = 0, oy = 0;
				if (crop)
				{
					ox = (int) std::llround(initialTracks[p][f].x + globComp[f].x) - R;
					oy = (int) std::llround(initialTracks[p][f].y + globComp[f].y) - R;
				}
				origins[p][f] = t2Vector<int>(ox, oy);
				ccOut[p][f] = Image<float>(dim, dim);
				ccOut[p][f].data.initZeros();
				continue;
			}

			fftwf_complex* colT = cc.colT[t];
			fftwf_complex* rowC = cc.rowC[t];
			float* rowR = cc.rowR[t];

			const float* o = obs.at(p, f);
			const float* a = A.data() + (size_t) p * npix * 2;
			const float* w = dmg.data() + (size_t) f * npix;

			for (int y = 0; y < sOut; y++)
			{
				for (int k = 0; k < wh; k++)
				{
					const int i = y * wh + k;
					const float zr = o[2*i] * w[i], zi = o[2*i+1] * w[i];
					colT[(long) k * sOut + y][0] = zr * a[2*i] - zi * a[2*i+1];
					colT[(long) k * sOut + y][1] = zr * a[2*i+1] + zi * a[2*i];
				}
			}

			fftwf_execute_dft(cc.col, colT, colT);

			int ox = 0, oy = 0;
			if (crop)
			{
				const int cx = (int) std::llround(initialTracks[p][f].x + globComp[f].x);
				const int cy = (int) std::llround(initialTracks[p][f].y + globComp[f].y);
				ox = cx - R;
				oy = cy - R;
			}
			origins[p][f] = t2Vector<int>(ox, oy);

			Image<float>& out = ccOut[p][f];
			out = Image<float>(dim, dim);
			float* od = MULTIDIM_ARRAY(out());

			for (int ly = 0; ly < dim; ly++)
			{
				const int sy = crop ? INTERPOL_WRAP(oy + ly, sOut) : ly;

				for (int k = 0; k < wh; k++)
				{
					rowC[k][0] = colT[(long) k * sOut + sy][0];
					rowC[k][1] = colT[(long) k * sOut + sy][1];
				}

				fftwf_execute_dft_c2r(cc.row, rowC, rowR);

				float* orow = od + (long) ly * dim;

				if (crop)
				{
					for (int lx = 0; lx < dim; lx++)
					{
						orow[lx] = static_cast<float>(ss * static_cast<double>(rowR[INTERPOL_WRAP(ox + lx, sOut)]));
					}
				}
				else
				{
					for (int lx = 0; lx < dim; lx++)
					{
						orow[lx] = static_cast<float>(ss * static_cast<double>(rowR[lx]));
					}
				}
			}
			}
			catch (...) { err.capture(); }
		}
		err.rethrow();
	};

	const double sig_vel_px = normalizeSigVel(sig_vel, angpix[ogmg]);
	const double sig_acc_px = normalizeSigAcc(sig_acc, angpix[ogmg]);
	const double sig_div_px = normalizeSigDiv(sig_div, angpix[ogmg]);

	if (pcValid == 0 && verb > 0)
	{
		std::cerr << " - POL-M11: no particle with signal power in " << mh.cpuMovieName()
		          << "; keeping the initial tracks." << std::endl;
	}

	if (pc > 1 && pcValid > 0)
	{
		std::vector<std::vector<Image<float>>> movieCC;
		std::vector<std::vector<t2Vector<int>>> origins;

		{
			m11::Scope sc(m11::CC);
			computeCC(cropRadius, movieCC, origins);
		}

		const bool crop = cropRadius > 0 && 2*cropRadius + 1 < sOut;
		bool oob = false;
		{
			m11::Scope sc(m11::OPT);
			tracksOut = optimizeInternal(
				movieCC, initialTracks, sig_vel_px, sig_acc_px, sig_div_px,
				positions, globComp, T, crop ? &origins : NULL, crop ? &oob : NULL);
		}

		if (crop && oob)
		{
			if (verb > 0)
			{
				std::cerr << " - POL-M11: cropped CC hit its boundary; retrying with full CC maps." << std::endl;
			}
			movieCC.clear();
			movieCC.shrink_to_fit();
			// full maps are pc x fc x s^2 doubles: release the decoded frames
			// and let only one worker per process hold full maps at a time
			loader.releaseFrames();
			std::lock_guard<std::mutex> retryLock(m11::fullRetryMutex());
			{
				m11::Scope sc(m11::CC);
				computeCC(0, movieCC, origins);
			}
			{
				m11::Scope sc(m11::OPT);
				tracksOut = optimizeInternal(
					movieCC, initialTracks, sig_vel_px, sig_acc_px, sig_div_px,
					positions, globComp, T, NULL, NULL);
			}
			// release the full maps before the next worker may allocate its own
			movieCC.clear();
			movieCC.shrink_to_fit();
			m11::fitStats().retries.fetch_add(1);
		}
	}
	else
	{
		tracksOut = initialTracks;
	}

	for (int p = 0; p < pc; p++)
	for (int f = 0; f < fc; f++)
	{
		if (!(tracksOut[p][f].x == tracksOut[p][f].x) || !(tracksOut[p][f].y == tracksOut[p][f].y))
		{
			// as in MotionEstimator::process: zero the track, caller reports it
			tracksOut[p][f] = d2Vector(0.0, 0.0);
			hasNaNs = true;
		}
	}

	if (!do_update_FCC) return M11FastResult::Done;

	// --- FCC: shifted whitened observations against the opposite half ---
	m11::Scope scF(m11::FCC);

	std::vector<Image<Complex>> predsOpp = reference->predictAll(
		mdt, *obsModel, ReferenceMap::Opposite, T);

	std::vector<int> og(pc);
	for (int p = 0; p < pc; p++) og[p] = obsModel->getOpticsGroup(mdt, p);

	// FSC bin per pixel and optics group scale (FscHelper::updateFscTable)
	const int wTab = wh; // FscHelper::updateFscTable skips idx >= prediction xdim
	std::vector<std::vector<int>> idxTab(obsModel->numberOfOpticsGroups());
	for (int p = 0; p < pc; p++)
	{
		std::vector<int>& tab = idxTab[og[p]];
		if (!tab.empty()) continue;
		const double scale = (s_ref * angpix_ref)/(s[og[p]] * angpix[og[p]]);
		tab.resize(npix);
		for (long i = 0; i < sOut; i++)
		{
			const long ip = (i < wh) ? i : i - sOut;
			for (long j = 0; j < wh; j++)
			{
				const long jp = j;
				tab[i * wh + j] = ROUND(scale * sqrt(ip*ip + jp*jp));
			}
		}
	}

	RFLOAT* tb = MULTIDIM_ARRAY(table());
	RFLOAT* w0 = MULTIDIM_ARRAY(weight0());
	RFLOAT* w1 = MULTIDIM_ARRAY(weight1());
	const int tabW = table().xdim;

	const int idxMax = std::min(wTab, tabW); // prediction cutoff and destination row width
	m11::OmpError fccErr;

	#pragma omp parallel num_threads(T)
	{
		std::vector<double> exr, exi, eyr, eyi;
		try { exr.resize(wh); exi.resize(wh); eyr.resize(sOut); eyi.resize(sOut); }
		catch (...) { fccErr.capture(); }

		#pragma omp for schedule(dynamic, 1)
		for (int f = 0; f < fc; f++)
		{
			if (fccErr.failed()) continue;
			RFLOAT* trow = tb + (long) f * tabW;
			RFLOAT* w0row = w0 + (long) f * tabW;
			RFLOAT* w1row = w1 + (long) f * tabW;

			for (int p = 0; p < pc; p++)
			{
				if (!valid[p]) continue; // excluded particle: no FCC contribution

				const double xs = tracksOut[p][f].x / sOut;
				const double ys = tracksOut[p][f].y / sOut;

				for (int x = 0; x < wh; x++)
				{
					const double d = 2 * PI * (x * xs);
					exr[x] = cos(d); exi[x] = sin(d);
				}
				for (int i = 0; i < sOut; i++)
				{
					const double y = (i < wh) ? i : i - sOut;
					const double d = 2 * PI * (y * ys);
					eyr[i] = cos(d); eyi[i] = sin(d);
				}

				const float* o = obs.at(p, f);
				const Complex* pr = MULTIDIM_ARRAY(predsOpp[p]());
				const std::vector<int>& tab = idxTab[og[p]];

				for (int i = 0; i < sOut; i++)
				{
					for (int x = 0; x < wh; x++)
					{
						const int k = i * wh + x;
						const int idx = tab[k];
						if (idx >= idxMax) continue;

						const double g = obsFactor(p, k);
						const double c = o[2*k] * g, dd = o[2*k+1] * g;
						const double pr_ = exr[x] * eyr[i] - exi[x] * eyi[i];
						const double pi_ = exr[x] * eyi[i] + exi[x] * eyr[i];
						const double z1r = c * pr_ - dd * pi_;
						const double z1i = c * pi_ + dd * pr_;
						const double z2r = pr[k].real, z2i = pr[k].imag;

						trow[idx] += z1r * z2r + z1i * z2i;
						w0row[idx] += z1r * z1r + z1i * z1i;
						w1row[idx] += z2r * z2r + z2i * z2i;
					}
				}
			}
		}
	}
	fccErr.rethrow();

	return M11FastResult::Done;
}
