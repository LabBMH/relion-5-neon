// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef M11_FIT_KERNELS_H
#define M11_FIT_KERNELS_H

// POL-M11: thread-count-invariant parallel versions of the per-micrograph
// motion-fit kernels. Each produces bitwise the values of the stock code run
// with one thread (same per-element arithmetic and accumulation order), while
// distributing particle x frame work over all threads with dynamic scheduling
// and persistent per-thread buffers.

#include <vector>
#include <src/image.h>
#include <src/jaz/gravis/t2Vector.h>

class ReferenceMap;
class ObservationModel;
class MetaDataTable;

namespace m11
{
	// StackHelper::powerSpectrum(movie) (radial bins, (p, f, y, x) order per bin)
	std::vector<double> powerSpectrum(
		const std::vector<std::vector<Image<Complex>>>& movie, int threads);

	// MotionHelper::noiseNormalize of every prediction and observation (in place)
	void noiseNormalizeAll(
		std::vector<Image<Complex>>& preds,
		std::vector<std::vector<Image<Complex>>>& movie,
		const std::vector<double>& sigma2, int threads);

	// MotionHelper::movieCC / movieCCCropped (cropRadius > 0) over all p x f
	std::vector<std::vector<Image<RFLOAT>>> movieCC(
		const std::vector<std::vector<Image<Complex>>>& movie,
		const std::vector<Image<Complex>>& preds,
		const std::vector<Image<RFLOAT>>& damageWeights,
		double pad, int threads,
		const std::vector<std::vector<gravis::d2Vector>>* centers,
		const std::vector<gravis::d2Vector>* globComp,
		int cropRadius,
		std::vector<std::vector<gravis::t2Vector<int>>>* cropOriginsOut);

	// MotionEstimator::updateFCC with one thread, accumulated into table/w0/w1
	// (rows = frames), parallel over frames.
	void updateFCC(
		const std::vector<std::vector<Image<Complex>>>& movie,
		const std::vector<std::vector<gravis::d2Vector>>& tracks,
		const MetaDataTable& mdt,
		ReferenceMap* reference, ObservationModel* obsModel,
		const std::vector<int>& s, const std::vector<double>& angpix,
		int s_ref, double angpix_ref,
		Image<RFLOAT>& table, Image<RFLOAT>& weight0, Image<RFLOAT>& weight1,
		int threads);
}

#endif
