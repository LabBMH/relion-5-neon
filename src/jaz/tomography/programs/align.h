#ifndef POLISH_PROGRAM_H
#define POLISH_PROGRAM_H

#include <string>
#include <src/jaz/math/t_complex.h>
#include <src/jaz/image/buffered_image.h>
#include <src/jaz/gravis/t4Matrix.h>
#include <src/jaz/tomography/motion/motion_fit.h>
#include <src/jaz/tomography/motion/modular_alignment/modular_alignment.h>
#include <src/jaz/tomography/motion/modular_alignment/GP_motion_model.h>
#include <src/jaz/tomography/motion/modular_alignment/no_motion_model.h>
#include <src/jaz/tomography/motion/modular_alignment/no_2D_deformation_model.h>
#include <src/jaz/tomography/motion/modular_alignment/spline_2D_deformation_model.h>
#include <src/jaz/tomography/motion/modular_alignment/Fourier_2D_deformation_model.h>
#include <src/jaz/tomography/motion/modular_alignment/linear_2D_deformation_model.h>
#include <src/jaz/tomography/motion/proto_alignment.h>
#include <src/jaz/optimization/lbfgs.h>
#include <src/jaz/tomography/tomo_neon_opt.h>
#ifdef _CUDA_ENABLED
#include <src/jaz/cuda/tomo_align_gpu.h>
#endif
#include <vector>

#include "refinement.h"

class CTF;
class AberrationsCache;

class AlignProgram : public RefinementProgram
{
	public:
		
		
		AlignProgram(int argc, char *argv[]);
		
		
			bool
				do_motion, shiftOnly, globalShift,
				whiten, whiten_abs, outputShiftedCCs,
				do_anisotropy, per_tilt_anisotropy,
				do_deformation, debug,
				do_gpu, use_gpu;

			double padding, hiPass_px, sig2RampPower, freqCutoffFract;
			int range, num_iters, min_frame, max_frame, gpu_device_id;
			
			std::string deformationType, gpu_ids;

			ModularAlignmentSettings alignmentSettings;
			GPMotionModel::Parameters motionParameters;
			Deformation2D::Parameters deformationParameters;
			

		void run();


	protected:

			std::vector<std::vector<Trajectory>> allTrajectories;

		void parseInput();

		void initialise(bool create_output_dir = true);

		bool initGpuDevice(
				int mpi_rank,
				int mpi_size,
				const char* prog_name,
				bool verbose);

		void finalise();

		void processTomograms(
				const std::vector<int>& tomoIndices,
				const AberrationsCache& aberrationsCache,
				bool per_tomogram_progress);


		std::string getTempFilenameRoot(
				const std::string& tomogram_name);

	private:
		bool did_phase_a_self_check_ = false;
		
		void writeTempAlignmentData(
				const std::vector<gravis::d4Matrix>& proj,
				const std::vector<gravis::d3Vector>& pos,
                const Tomogram &tomogram,
				int t);
		
		void writeTempMotionData(
				const std::vector<Trajectory>& traj,
				int t);
		
		void writeTempDeformationData(
				const std::vector<std::vector<double>>& def,
				int t);

		void readTempData(int t);

		void mergeLogFiles();

		template<class MotionModel>
		void performAlignment(
				MotionModel& motionModel,
				const std::vector<BufferedImage<double>>& CCs,
				const Tomogram& tomogram,
				int tomo_index,
				int progress_bar_offset,
				bool per_tomogram_progress);

		template<class MotionModel, class DeformationModel>
		void performAlignment(
				MotionModel& motionModel,
				DeformationModel& deformationModel,
				const std::vector<BufferedImage<double>>& CCs,
				const Tomogram& tomogram,
				int tomo_index,
				int progress_bar_offset,
				bool per_tomogram_progress);
		
};

template<class MotionModel>
void AlignProgram::performAlignment(
		MotionModel& motionModel,
		const std::vector<BufferedImage<double>>& CCs,
		const Tomogram& tomogram,
		int tomo_index,
		int progress_bar_offset,
		bool per_tomogram_progress)
{
	if (do_deformation)
	{
		if (deformationType == "spline")
		{
			Spline2DDeformationModel deformationModel(
				deformationParameters,
				gravis::i2Vector(tomogram.stack.xdim, tomogram.stack.ydim));
	
			performAlignment(
				motionModel,
				deformationModel,
				CCs,
				tomogram,
				tomo_index,
				progress_bar_offset,
				per_tomogram_progress);
		}
		else if (deformationType == "Fourier")
		{
			Fourier2DDeformationModel deformationModel(
				deformationParameters,
				gravis::i2Vector(tomogram.stack.xdim, tomogram.stack.ydim));
	
			performAlignment(
				motionModel,
				deformationModel,
				CCs,
				tomogram,
				tomo_index,
				progress_bar_offset,
				per_tomogram_progress);
		}
		else if (deformationType == "linear")
		{
			Linear2DDeformationModel deformationModel(
				deformationParameters,
				gravis::i2Vector(tomogram.stack.xdim, tomogram.stack.ydim));
	
			performAlignment(
				motionModel,
				deformationModel,
				CCs,
				tomogram,
				tomo_index,
				progress_bar_offset,
				per_tomogram_progress);
		}
	}
	else
	{
		No2DDeformationModel noDeformationModel;

		performAlignment(
			motionModel,
			noDeformationModel,
			CCs,
			tomogram,
			tomo_index,
			progress_bar_offset,
			per_tomogram_progress);
	}
}

#ifdef _CUDA_ENABLED
namespace align_program_gpu_detail
{

inline bool fillMotionDesc(const GPMotionModel& m, relion_tomo::AlignGpuMotionDesc& d)
{
	d.hasMotion = (m.bc > 0 && m.pc > 0);
	d.bc = m.bc;
	d.basis = m.deformationBasis.data();
	return true;
}

inline bool fillMotionDesc(const NoMotionModel&, relion_tomo::AlignGpuMotionDesc& d)
{
	d.hasMotion = false;
	d.bc = 0;
	d.basis = nullptr;
	return true;
}

inline bool fillDeformDesc(const No2DDeformationModel&, relion_tomo::AlignGpuDeformDesc& d)
{
	d.type = relion_tomo::AlignGpuDeformType::None;
	return true;
}

inline bool fillDeformDesc(const Linear2DDeformationModel& m, relion_tomo::AlignGpuDeformDesc& d)
{
	d.type = relion_tomo::AlignGpuDeformType::Linear;
	d.imageCentreX = m.imageCentre.x;
	d.imageCentreY = m.imageCentre.y;
	return true;
}

inline bool fillDeformDesc(const Spline2DDeformationModel& m, relion_tomo::AlignGpuDeformDesc& d)
{
	d.type = relion_tomo::AlignGpuDeformType::Spline;
	d.gridWidth = m.gridSize.x;
	d.gridHeight = m.gridSize.y;
	d.gridSpacingX = m.gridSpacing.x;
	d.gridSpacingY = m.gridSpacing.y;
	return true;
}

inline bool fillDeformDesc(const Fourier2DDeformationModel& m, relion_tomo::AlignGpuDeformDesc& d)
{
	const int K = static_cast<int>(m.spatialFrequencies.size());
	if (K <= 0)
		return false;
	d.type = relion_tomo::AlignGpuDeformType::Fourier;
	d.numSpatialFreqs = K;
	d.spatialFreqs.resize(static_cast<size_t>(K) * 2ULL);
	for (int i = 0; i < K; i++)
	{
		d.spatialFreqs[2 * i    ] = m.spatialFrequencies[i].x;
		d.spatialFreqs[2 * i + 1] = m.spatialFrequencies[i].y;
	}
	return true;
}

} // namespace align_program_gpu_detail
#endif

template<class MotionModel, class DeformationModel>
void AlignProgram::performAlignment(
		MotionModel& motionModel,
		DeformationModel& deformationModel,
		const std::vector<BufferedImage<double>>& CCs,
		const Tomogram& tomogram,
		int tomo_index,
		int progress_bar_offset,
		bool per_tomogram_progress)
{
	ModularAlignment<MotionModel, DeformationModel> alignment(
		CCs, particleSet, particles[tomo_index],
		motionModel, deformationModel,
		alignmentSettings, tomogram,
		padding,
		progress_bar_offset, num_threads,
		per_tomogram_progress && verbosity > 0,
		min_frame, max_frame);

#ifdef _CUDA_ENABLED
	if (use_gpu && !relion_tomo::stockBugCompat() && relion_tomo::alignGpuMode() > 0)
	{
		relion_tomo::AlignGpuMotionDesc motionDesc;
		relion_tomo::AlignGpuDeformDesc deformDesc;
		if (align_program_gpu_detail::fillMotionDesc(motionModel, motionDesc) &&
		    align_program_gpu_detail::fillDeformDesc(deformationModel, deformDesc))
		{
			alignment.enableGpu(motionDesc, deformDesc, per_tomogram_progress && verbosity > 0);
		}
	}
#endif

    std::vector<double> initial = alignment.originalCoefficients;

	const bool effective_debug = debug && (verbosity > 0);
	alignment.devMode = effective_debug;

	if (!effective_debug && verbosity > 0 && per_tomogram_progress)
	{
		Log::beginProgress("Performing optimisation ...", num_iters);
	}

	/*std::cout << "initial info: \n";
	alignment.printDebuggingInfo(initial);*/

	int lbfgs_status = LBFGS_SUCCESS;
	const int lbfgs_verbose = (verbosity > 0) ? 1 : 0;
	std::vector<double> opt = LBFGS::optimize(
			initial, alignment, lbfgs_verbose, num_iters, 1e-6, 1e-4, &lbfgs_status);

	/*std::cout << "final info: \n";
	alignment.printDebuggingInfo(opt);*/

	if (verbosity > 0 && per_tomogram_progress)
	{
		if (!effective_debug) Log::endProgress();

		const int it = alignment.lastIterationNumber;

		if (lbfgs_status == LBFGSERR_MAXIMUMITERATION || it >= num_iters)
		{
			Log::warn("Alignment did not converge after " + ZIO::itoa(it) + " iterations");
		}
		else if (lbfgs_status < 0)
		{
			Log::warn("Alignment stopped early after " + ZIO::itoa(it) + " iterations with L-BFGS error ("
					+ ZIO::itoa(lbfgs_status) + "): " + LBFGS::decodeStatus(lbfgs_status));
		}
		else
		{
			Log::print("Alignment converged after " + ZIO::itoa(it) + " iterations");
		}
	}

	std::vector<gravis::d4Matrix> projections = alignment.getProjections(opt, tomogram.frameSequence);
	std::vector<gravis::d3Vector> positions = alignment.getParticlePositions(opt);
	
	writeTempAlignmentData(projections, positions, tomogram, tomo_index);
	
	if (do_motion)
	{
		std::vector<Trajectory> trajectories = alignment.exportTrajectories(
					opt, tomogram.frameSequence);
	
		writeTempMotionData(trajectories, tomo_index);
	
		alignment.visualiseTrajectories(
			opt, 8.0, tomogram.name,
			getTempFilenameRoot(tomogram.name) + "_tracks");
	}
	
	if (do_deformation)
	{
		std::vector<std::vector<double>> deformations = alignment.get2DDeformations(
					opt, tomogram.frameSequence);
		
		writeTempDeformationData(deformations, tomo_index);
		
		const gravis::i2Vector image_size(
					tomogram.stack.xdim, 
					tomogram.stack.ydim);
		
		const gravis::i2Vector grid_size(
					deformationParameters.grid_width, 
					deformationParameters.grid_height);
		
		alignment.visualise2DDeformations(
					opt, image_size, grid_size, tomogram.name,
					getTempFilenameRoot(tomogram.name) + "_deformations");
	}

	alignment.visualiseShifts(
				opt, tomogram.name,
				getTempFilenameRoot(tomogram.name) + "_shifts");
}




#endif
