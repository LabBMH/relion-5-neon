#include "prediction.h"
#include "particle_set.h"
#include "projection/fwd_projection.h"
#include "reconstruction.h"
#include "tomo_ctf_helper.h"
#include "tomolist.h"
#include "tomogram.h"
#include "reference_map.h"
#include "tomo_neon_opt.h"

#include <src/jaz/image/centering.h>
#include <src/jaz/image/power_spectrum.h>
#include <src/jaz/image/radial_avg.h>
#include <src/jaz/optics/damage.h>
#include <src/jaz/util/zio.h>
#include <src/jaz/util/log.h>

#include <src/time.h>
#include <algorithm>


#define TEST_CC_SCALE 0
#define TEST_SPECTRAL_POWER 0

using namespace gravis;


BufferedImage<fComplex> Prediction::predictModulated(
		ParticleIndex particle_id, const ParticleSet& dataSet, d4Matrix proj, int s,
		const CTF& ctf, const gravis::d3Vector &tomo_centre, double pixelSize,
		const AberrationsCache& aberrationsCache,
		const std::vector<BufferedImage<fComplex>>& referenceFS,
		HalfSet halfSet,
		Modulation modulation,
		const RawImage<float>* doseWeight,
		CtfScale ctfScale,
		const int* xRanges)
{
	BufferedImage<fComplex> prediction = predictFS(
				particle_id, dataSet, proj, s, tomo_centre, referenceFS, halfSet, xRanges);

	const int og = dataSet.getOpticsGroup(particle_id);
	
	if (  modulation == AmplitudeModulated
	   || modulation == AmplitudeAndPhaseModulated)
	{
		const int sh = s / 2 + 1;
		BufferedImage<float> ctfImg(sh, s);

		const BufferedImage<double>* gammaOffset =
			aberrationsCache.hasSymmetrical? &aberrationsCache.symmetrical[og] : 0;

		if (ctfScale == CtfUnscaled)
		{
			CTF ctf0 = ctf;
			ctf0.scale = 1.0;
			ctf0.draw(s, s, pixelSize, gammaOffset, &ctfImg[0]);
		}
		else
		{
			ctf.draw(s, s, pixelSize, gammaOffset, &ctfImg[0]);
		}
		
		prediction *= ctfImg;
	}
	
	if (aberrationsCache.hasAntisymmetrical &&
		 (modulation == PhaseModulated || modulation == AmplitudeAndPhaseModulated) )
	{
		if (aberrationsCache.phaseShift[og].ydim != s)
		{
			REPORT_ERROR_STR(
				"Prediction::predictModulated: wrong cached phase-shift size. Box size: "
				<< s << ", cache size: " << aberrationsCache.phaseShift[og].ydim);
		}

		prediction *= aberrationsCache.phaseShift[og];
	}

	if (doseWeight != 0)
	{
		prediction *= (*doseWeight);
	}
	
	return prediction;
}

BufferedImage<fComplex> Prediction::predictFS(
		ParticleIndex particle_id, const ParticleSet& dataSet, d4Matrix proj, int s, const gravis::d3Vector &tomo_centre,
		const std::vector<BufferedImage<fComplex>>& referenceFS,
		HalfSet halfSet,
		const int* xRanges)
{
	const int sh = s/2 + 1;

	const d4Matrix particleToTomo = dataSet.getMatrix4x4(particle_id, tomo_centre, s, s, s);
	const d4Matrix projPart = proj * particleToTomo;

	const int hs0 = dataSet.getHalfSet(particle_id);
	const int hs = (halfSet == OppositeHalf)? 1 - hs0: hs0;

	BufferedImage<fComplex> prediction(sh,s);

	if (xRanges != 0)
	{
		ForwardProjection::forwardProjectWithinRange(
			xRanges,
			referenceFS[hs], {projPart}, prediction, 1);
	}
	else
	{
		ForwardProjection::forwardProject(
			referenceFS[hs], {projPart}, prediction, 1);
	}

	return prediction;
}

std::vector<BufferedImage<double> > Prediction::computeCroppedCCs(
		const ParticleSet& dataSet,
		const std::vector<ParticleIndex>& partIndices,
		const Tomogram& tomogram,
		const AberrationsCache& aberrationsCache,
		const TomoReferenceMap& referenceMap,
		const BufferedImage<float>& freqWeights,
		const BufferedImage<float>& doseWeights,
		const std::vector<int>& sequence,
		const BufferedImage<int>& xRanges,
		int maxRange,
		bool flip_value,
		int num_threads,
		double paddingFactor,
		HalfSet halfSet,
		bool verbose)
{
	const int s = referenceMap.getBoxSize();
	const int sh = s/2 + 1;
	
	const int s_act = s * paddingFactor;
	const int sh_act = s_act / 2 + 1;

	/* pad the CCs by 3 pixels of zeros on each side, so that under cubic interpolation,
	   the gradient vanishes at the boundary (1 pixel away from the edge): */
	const bool pad_by_3 = true;
	
	const int pc = partIndices.size();
	const int fc = tomogram.frameCount;
	const int diam = (int)(2 * maxRange * paddingFactor) + (pad_by_3? 6 : 0);
	const int border = (int)(s * paddingFactor - diam) / 2;

	if (maxRange < 0 || paddingFactor <= 0.0 || s_act < diam || border < 0)
	{
		REPORT_ERROR_STR("Prediction::computeCroppedCCs: box size (" << s
			<< ") with padding (" << paddingFactor
			<< ") is too small for maxRange (" << maxRange
			<< "); require boxSize * padding >= 2 * maxRange * padding + 6.");
	}
	
	std::vector<BufferedImage<double>> CCs(pc);
	
	for (int p = 0; p < pc; p++)
	{
		CCs[p] = BufferedImage<double>(diam, diam, fc);
	}

	if (verbose)
	{
		Log::beginProgress("Computing cross correlations", pc/num_threads);
	}
	
	const int tomo_cpu_opt = relion_tomo::cpuOptMode();
	#pragma omp parallel num_threads(num_threads)
	{
		const int th = omp_get_thread_num();

		// Wave 4: Reusable per-thread workspaces (eliminates 6 heap allocations per particle per frame!)
		BufferedImage<fComplex> observation(sh, s);
		BufferedImage<fComplex> prediction(sh, s);
		BufferedImage<float> ctfImg(sh, s);
		BufferedImage<fComplex> ccFS(sh, s);
		BufferedImage<fComplex> ccFS_padded(sh_act, s_act);
		BufferedImage<float> ccRS_full(s_act, s_act);

		#pragma omp for schedule(dynamic, 1)
		for (int p = 0; p < pc; p++)
		{
			if (verbose && th == 0)
			{
				Log::updateProgress(p);
			}

			const ParticleIndex part_id = partIndices[p];
			const std::vector<d3Vector> traj = dataSet.getTrajectoryInPixels(
						part_id, fc, tomogram.centre, tomogram.optics.pixelSize);
			const d3Vector partPos = dataSet.getPosition(part_id, tomogram.centre, true);
			const d4Matrix particleToTomo = dataSet.getMatrix4x4(part_id, tomogram.centre, s, s, s);
			const int og = dataSet.getOpticsGroup(part_id);
			const int hs0 = dataSet.getHalfSet(part_id);
			const int hs = (halfSet == OppositeHalf) ? (1 - hs0) : hs0;
			const BufferedImage<double>* gammaOffset =
				aberrationsCache.hasSymmetrical ? &aberrationsCache.symmetrical[og] : 0;

			d4Matrix projCut;

			for (int ft = 0; ft < fc; ft++)
			{
				const int f = sequence[ft];
				const RawImage<float> doseSlice = doseWeights.getConstSliceRef(f);

				if (!tomogram.isVisible(traj[f], f, s / 2.0))
				{
					const int sliceIdx = relion_tomo::stockBugCompat() ? f : ft;
					CCs[p].getSliceRef(sliceIdx).fill(0.0);
					continue;
				}

				TomoExtraction::extractFrameAt3D_Fourier(
						tomogram.stack, f, s, 1.0, tomogram,
						traj[f], observation, projCut, 1, true);

				const float scale = flip_value ? -1.f : 1.f;
				if (tomo_cpu_opt > 0)
				{
					// Zero-allocation in-place predictModulated + CC + corner-pad + unpad-center
					const d4Matrix projPart = projCut * particleToTomo;
					ForwardProjection::forwardProjectWithinRange(
							&xRanges(0, f), referenceMap.image_FS[hs], {projPart}, prediction, 1);

					CTF ctf = tomogram.getCtf(f, partPos);
					ctf.draw(s, s, tomogram.optics.pixelSize, gammaOffset, &ctfImg[0]);

					const bool has_anti = aberrationsCache.hasAntisymmetrical;
					if (has_anti && aberrationsCache.phaseShift[og].ydim != s)
					{
						REPORT_ERROR_STR(
							"Prediction::computeCroppedCCs: wrong cached phase-shift size. Box size: "
							<< s << ", cache size: " << aberrationsCache.phaseShift[og].ydim);
					}
					const fComplex* phase_p = has_anti ? aberrationsCache.phaseShift[og].data : nullptr;

					ccFS_padded.fill(fComplex(0.f, 0.f));
					const int w0_lim = std::min(sh / 2, sh_act);
					const int h0_half = s / 2;

					for (int y = 0; y < s; y++)
					{
						const int x_lim = std::min(xRanges(y, f), w0_lim);
						// Map y in [0, s) to padded target y_pad matching Padding::padCorner2D_half:
						// y1 in [-h0/2, h0/2): y_pad = (y1 >= 0) ? y1 : (y1 + s_act)
						const int y1 = (y < h0_half) ? y : (y - s);
						if (y1 < -h0_half) continue;
						const int y_pad = (y1 >= 0) ? y1 : (y1 + s_act);
						if (y_pad < 0 || y_pad >= s_act) continue;
						const int y_pad_check = (y_pad < s_act / 2) ? y_pad : (y_pad - s_act);
						if (y_pad_check != y1) continue;

						for (int x = 0; x < x_lim; x++)
						{
							if (x == 0 && y == 0) continue;
							fComplex prd = prediction(x, y) * (ctfImg(x, y) * doseSlice(x, y));
							if (has_anti)
								prd *= phase_p[y * sh + x];
							const fComplex obs = observation(x, y);
							ccFS_padded(x, y_pad) = (scale * freqWeights(x, y, f)) * (obs * prd.conj());
						}
					}

					FFT::inverseFourierTransform(ccFS_padded, ccRS_full, FFT::FwdOnly, false);

					const int w0 = s_act - 2 * border;
					const int h0 = s_act - 2 * border;
					if (border >= 0 && ccRS_full.xdim == s_act && ccRS_full.ydim == s_act && w0 == diam && h0 == diam)
					{
						const int cx = w0 - w0 / 2;
						const int cy = h0 - h0 / 2;
						const int y_start = pad_by_3 ? 3 : 0;
						const int y_end   = pad_by_3 ? (diam - 3) : diam;
						const int x_start = pad_by_3 ? 3 : 0;
						const int x_end   = pad_by_3 ? (diam - 3) : diam;
						if (pad_by_3)
						{
							CCs[p].getSliceRef(ft).fill(0.0);
						}
						for (int y = y_start; y < y_end; y++)
						{
							const int uy = (y + cy) % h0;
							const int sy = (uy < h0 / 2) ? uy : (uy - h0 + s_act);
							for (int x = x_start; x < x_end; x++)
							{
								const int ux = (x + cx) % w0;
								const int sx = (ux < w0 / 2) ? ux : (ux - w0 + s_act);
								CCs[p](x, y, ft) = static_cast<double>(ccRS_full(sx, sy));
							}
						}
					}
					else
					{
						BufferedImage<float> unpadded = Centering::fftwFullToHumanFull(
							Padding::unpadCorner2D_full(ccRS_full, border));
						if (unpadded.xdim >= diam && unpadded.ydim >= diam)
						{
							CCs[p].copySliceFrom(ft, unpadded);
						}
						else
						{
							CCs[p].getSliceRef(ft).fill(0.0);
							const int cw = std::min<int>(diam, unpadded.xdim);
							const int ch = std::min<int>(diam, unpadded.ydim);
							for (int y = 0; y < ch; y++)
							for (int x = 0; x < cw; x++)
							{
								CCs[p](x, y, ft) = static_cast<double>(unpadded(x, y));
							}
						}
						if (pad_by_3)
						{
							for (int y = 0; y < 3; y++)
								for (int x = 0; x < diam; x++) CCs[p](x, y, ft) = 0.0;
							for (int y = 3; y < diam - 3; y++)
							{
								for (int x = 0; x < 3; x++) CCs[p](x, y, ft) = 0.0;
								for (int x = diam - 3; x < diam; x++) CCs[p](x, y, ft) = 0.0;
							}
							for (int y = diam - 3; y < diam; y++)
								for (int x = 0; x < diam; x++) CCs[p](x, y, ft) = 0.0;
						}
					}
				}
				else
				{
					BufferedImage<fComplex> pred_stock = Prediction::predictModulated(
							part_id, dataSet, projCut, s,
							tomogram.getCtf(f, partPos),
							tomogram.centre,
							tomogram.optics.pixelSize,
							aberrationsCache,
							referenceMap.image_FS, halfSet,
							AmplitudeAndPhaseModulated,
							&doseSlice,
							CtfScaled,
							&xRanges(0, f));

					observation(0, 0) = fComplex(0.f, 0.f);
					pred_stock(0, 0) = fComplex(0.f, 0.f);

					for (int y = 0; y < s; y++)
					{
						for (int x = 0; x < xRanges(y, f); x++)
							ccFS(x, y) = scale * freqWeights(x, y, f) * observation(x, y) * pred_stock(x, y).conj();
						for (int x = xRanges(y, f); x < sh; x++)
							ccFS(x, y) = fComplex(0.f, 0.f);
					}

					BufferedImage<fComplex> ccFS_pad_stock = Padding::padCorner2D_half(ccFS, sh_act, s_act);
					BufferedImage<float> ccRS_stock;
					FFT::inverseFourierTransform(ccFS_pad_stock, ccRS_stock, FFT::FwdOnly, true);

					BufferedImage<float> unpadded_stock = Centering::fftwFullToHumanFull(
						Padding::unpadCorner2D_full(ccRS_stock, border));
					if (unpadded_stock.xdim >= diam && unpadded_stock.ydim >= diam)
					{
						CCs[p].copySliceFrom(ft, unpadded_stock);
					}
					else
					{
						CCs[p].getSliceRef(ft).fill(0.0);
						const int cw = std::min<int>(diam, unpadded_stock.xdim);
						const int ch = std::min<int>(diam, unpadded_stock.ydim);
						for (int y = 0; y < ch; y++)
						for (int x = 0; x < cw; x++)
						{
							CCs[p](x, y, ft) = static_cast<double>(unpadded_stock(x, y));
						}
					}

					if (pad_by_3)
					{
						for (int y = 0; y < 3; y++)
							for (int x = 0; x < diam; x++) CCs[p](x, y, ft) = 0.0;
						for (int y = 3; y < diam - 3; y++)
						{
							for (int x = 0; x < 3; x++) CCs[p](x, y, ft) = 0.0;
							for (int x = diam - 3; x < diam; x++) CCs[p](x, y, ft) = 0.0;
						}
						for (int y = diam - 3; y < diam; y++)
							for (int x = 0; x < diam; x++) CCs[p](x, y, ft) = 0.0;
					}
				}

			#if TEST_CC_SCALE
			
			if (th == 0)
			{
				{
					Image<fComplex> prediction2 = prediction;
							
					for (int y = 0; y < s;  y++)
					for (int x = 0; x < sh; x++)
					{
						prediction2(x,y) = scale * freqWeights(x,y,f) * prediction(x,y);
					}
					
					Image<float> predRS, obsRS;
					
					FFT::inverseFourierTransform(observation, obsRS, FFT::Both);
					FFT::inverseFourierTransform(prediction2, predRS, FFT::Both);
					
					double CC_real = 0.0;
					
					for (int y = 0; y < s; y++)
					for (int x = 0; x < s; x++)
					{
						CC_real += obsRS(x,y) * predRS(x,y);
					}
											
					std::cout 
						<< "real, cplx, ratio:   " << CC_real 
						<< "  " << ccRS_full(0,0)
						<< "  " << (CC_real / ccRS_full(0,0)) << '\n';
					
					obsRS.write("debug/obsRS_"+ZIO::itoa(p)+"_"+ZIO::itoa(f)+".mrc");
					predRS.write("debug/predRS_"+ZIO::itoa(p)+"_"+ZIO::itoa(f)+".mrc");
				}
				
				{				
					dComplex CC_manual(0.0, 0.0);
					
					for (int yy = 0; yy < s;  yy++)
					for (int xx = 0; xx < s; xx++)
					{
						if (xx < sh)
						{
							int x = xx;
							int y = yy;
									
							dComplex zd(ccFS(x,y).real, ccFS(x,y).imag);
							CC_manual += zd;
						}
						else
						{
							int x = s - xx;
							int y = (s - yy) % s;
							
							dComplex zd(ccFS(x,y).real, -ccFS(x,y).imag);
							CC_manual += zd;
						}
					}
					
					
					std::cout 
						<< "real, cplx, ratio:   " << CC_manual 
						<< "  " << ccRS_full(0,0)
						<< "  " << (CC_manual.real / ccRS_full(0,0)) << '\n';
				}
			}
			
			#endif
			
		}
	}
	} // end omp parallel
	
	if (verbose)
	{
		Log::endProgress();
	}

	relion_tomo::checkPendingSelfCheckError();

	return CCs;
}

void Prediction::predictMicrograph(
		int frame_index,
		const ParticleSet &dataSet,
		const std::vector<ParticleIndex> &partIndices,
		const Tomogram &tomogram,
		const AberrationsCache &aberrationsCache,
		const TomoReferenceMap &referenceMap,
		const RawImage<float>* doseWeights,
		RawImage<float> &target_slice,
		HalfSet halfSet,
		Modulation modulation,
		CtfScale ctfScale)
{
	const int s = referenceMap.getBoxSize();

	const int pc = partIndices.size();
	const int fc = tomogram.frameCount;

	const int f = frame_index;
	const int w = target_slice.xdim;
	const int h = target_slice.ydim;

	BufferedImage<float> prediction_RS(s,s);

	target_slice.fill(0.f);

	// PERF-18: Fast path gated on !RELION_STOCK_PARITY && RELION_TOMO_CPU_OPT > 0:
	//  - Compute only frame f's trajectory position directly (O(1) instead of allocating fc frames -> O(fc*pc) total)
	//  - Cull particles whose projected [c.x, c.x+s) x [c.y, c.y+s) box lies completely outside [0,w)x[0,h)
	//    BEFORE running 3D forward projection, CTF modulation, phase shift, and 2D IFFT
	//  - Reuse thread-local cached 2D FFTW plan with preserveInput=false (no planner mutex contention or copy)
	const bool use_fast_predict = (!neon_env::stockParity() && relion_tomo::cpuOptMode() > 0);
	if (use_fast_predict)
	{
		const double pix = tomogram.optics.pixelSize;
		const d4Matrix& proj_f = tomogram.projectionMatrices[f];

		for (int p = 0; p < pc; p++)
		{
			const ParticleIndex part_id = partIndices[p];
			const d3Vector p0 = dataSet.getPosition(part_id, tomogram.centre, true);
			d3Vector pos_f = p0;
			if (dataSet.hasMotion)
			{
				const auto& shifts_ang = dataSet.motionTrajectories[part_id.value].shifts_Ang;
				if (f >= 0 && f < static_cast<int>(shifts_ang.size()))
				{
					pos_f = p0 + shifts_ang[f] / pix;
				}
			}

			const d2Vector q = tomogram.projectPoint(pos_f, f);
			const i2Vector c(round(q.x) - s/2, round(q.y) - s/2);
			if (c.x + s <= 0 || c.x >= w || c.y + s <= 0 || c.y >= h)
			{
				continue;
			}

			const d2Vector d(q.x - s/2 - c.x, q.y - s/2 - c.y);

			BufferedImage<fComplex> prediction_FS = Prediction::predictModulated(
					part_id, dataSet, proj_f, s,
					tomogram.getCtf(f, p0),
					tomogram.centre,
					pix,
					aberrationsCache,
					referenceMap.image_FS,
					halfSet,
					modulation,
					doseWeights,
					ctfScale);

			NewStackHelper::shiftStack(prediction_FS, {-d}, prediction_FS, true, 1);

			FFT::inverseFourierTransform2D_cached(prediction_FS, prediction_RS, FFT::Both, /*preserveInput=*/false);

			const int y0 = std::max(0, -c.y);
			const int y1 = std::min<int>(static_cast<int>(prediction_RS.ydim), h - c.y);
			const int x0 = std::max(0, -c.x);
			const int x1 = std::min<int>(static_cast<int>(prediction_RS.xdim), w - c.x);
			if (x0 >= x1 || y0 >= y1)
			{
				continue;
			}
			const int span_x = x1 - x0;

			for (int y = y0; y < y1; y++)
			{
				float* dst_row = &target_slice(c.x + x0, c.y + y);
				const float* src_row = &prediction_RS(x0, y);
				for (int x = 0; x < span_x; x++)
				{
					dst_row[x] -= src_row[x];
				}
			}
		}
		return;
	}

	for (int p = 0; p < pc; p++)
	{
		const ParticleIndex part_id = partIndices[p];

		const std::vector<d3Vector> traj = dataSet.getTrajectoryInPixels(
					part_id, fc, tomogram.centre, tomogram.optics.pixelSize);

		BufferedImage<fComplex> prediction_FS = Prediction::predictModulated(
				part_id, dataSet, tomogram.projectionMatrices[f], s,
				tomogram.getCtf(f, dataSet.getPosition(part_id, tomogram.centre, true)),
				tomogram.centre,
                tomogram.optics.pixelSize,
				aberrationsCache,
				referenceMap.image_FS,
				halfSet,
				modulation,
				doseWeights,
				ctfScale);

		const d2Vector q = tomogram.projectPoint(traj[f], f);
		const i2Vector c(round(q.x) - s/2, round(q.y) - s/2);
		const d2Vector d(q.x - s/2 - c.x, q.y - s/2 - c.y);

		NewStackHelper::shiftStack(prediction_FS, {-d}, prediction_FS, true, 1);

		FFT::inverseFourierTransform(prediction_FS, prediction_RS, FFT::Both);

		for (int y = 0; y < s; y++)
		for (int x = 0; x < s; x++)
		{
			int xx = x + c.x;
			int yy = y + c.y;

			if (xx >= 0 && xx < w && yy >= 0 && yy < h)
			{
				target_slice(xx,yy) -= prediction_RS(x,y);
			}
		}
	}
}
