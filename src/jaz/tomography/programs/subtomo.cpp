#include "subtomo.h"
#include <src/jaz/tomography/dynamo/catalogue.h>
#include <src/jaz/tomography/projection/projection.h>
#include <src/jaz/tomography/projection/Fourier_backprojection.h>
#include <src/jaz/tomography/reconstruction.h>
#include <src/jaz/tomography/tomogram_set.h>
#include <src/jaz/tomography/tomo_ctf_helper.h>
#include <src/jaz/tomography/projection/point_insertion.h>
#include <src/jaz/image/centering.h>
#include <src/jaz/image/padding.h>
#include <src/jaz/image/power_spectrum.h>
#include <src/jaz/tomography/tomo_ctf_helper.h>
#include <src/jaz/tomography/tomogram.h>
#include <src/jaz/tomography/particle_set.h>
#include <src/jaz/optics/damage.h>
#include <src/jaz/optics/aberrations_cache.h>
#include <src/time.h>
#include <src/jaz/util/zio.h>
#include <src/jaz/util/log.h>
#include <src/jaz/tomography/tomo_neon_opt.h>
#ifdef _CUDA_ENABLED
#include <src/jaz/cuda/tomo_gpu_common.h>
#include <src/jaz/cuda/tomo_subtomo_gpu.h>
#endif
#include <src/fftw.h>
#include <src/jaz/math/Euler_angles_relion.h>
#include <mpi.h>
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <sstream>
#include <thread>

using namespace gravis;


SubtomoProgram::SubtomoProgram()
: do_not_write_any(false),
  run_from_MPI(false),
  do_gpu(false),
  gpu_ids(""),
  mpi_rank(0),
  mpi_size(1)
{

}

void SubtomoProgram::readBasicParameters(IOParser& parser)
{
	optimisationSet.read(
		parser,
		true,           // optimisation set
		true,   true,   // particles
		true,   true,   // tomograms
		true,   false,  // trajectories
		false,  false,  // manifolds
		false,  false); // reference

	int gen_section = parser.addSection("Reconstruction options");



    boxSize = textToInteger(parser.getOption("--b", "Binned projection box size", "-1"));
	cropSize = textToInteger(parser.getOption("--crop", "Output box size", "-1"));
	binning = textToDouble(parser.getOption("--bin", "Binning factor", "1"));
    boxSizeAngst = textToDouble(parser.getOption("--box_size_A", "OR: Final (cropped) box size (in Angstrom)", "-1"));
    precropSizeAngst = textToDouble(parser.getOption("--precrop_size_A", "OR: Pre-cropped box size for extraction from tilt series (in Angstrom)", "-1"));
    binnedSizePixel  = textToInteger(parser.getOption("--binned_size_pix", "OR: Binned box size (in pixels)", "-1"));

    do_stack2d = parser.checkOption("--stack2d", "Write out 2D stacks of cropped images for each particle, instead of pseudo-subtomograms");
	write_multiplicity = parser.checkOption("--multi", "Write out multiplicity volumes");
	SNR = textToDouble(parser.getOption("--SNR", "Assumed signal-to-noise ratio (negative means use a heuristic)", "-1"));
    min_frames = textToInteger(parser.getOption("--min_frames", "Minimum number of lowest-dose tilt series frames that needs to be inside the box", "1"));
    maxDose = textToDouble(parser.getOption("--max_dose", "Maximum dose (in e/A^2) of tilt series frames to be included (negative means use all frames)", "-1"));

	do_cone_weight = parser.checkOption("--cone_weight", "Weight down a double cone along Z");
	const double alpha = 0.5 * textToDouble(parser.getOption("--cone_angle", "Opening angle of the cone in degrees", "10"));
	cone_slope = sin(DEG2RAD(alpha));
	cone_sig0 = textToDouble(parser.getOption("--cone_sig0", "Cone width at Z = 0", "2"));

	do_circle_crop = !parser.checkOption("--no_circle_crop", "Do not crop 2D images to a circle");
	do_circle_precrop = parser.checkOption("--circle_precrop", "Crop 2D images to the large circle (--b) prior to CTF modulation");
	do_narrow_circle_crop = true;
	do_gridding_precorrection = parser.checkOption("--grid_precorr", "Perform gridding pre-correction on 2D images");

	taper = textToDouble(parser.getOption("--taper", "Taper against the sphere by this number of pixels", "5"));
	env_sigma = textToDouble(parser.getOption("--env", "Sigma of a Gaussian envelope applied before cropping", "-1"));

	do_whiten = parser.checkOption("--whiten", "Whiten the noise by flattening the power spectrum");
	do_center = !parser.checkOption("--no_center", "Do not subtract the mean from the voxel values");

	flip_value = !parser.checkOption("--no_ic", "Do not invert contrast (keep particles dark)");
    do_ctf = !parser.checkOption("--no_ctf", "Do not apply CTFs");
	write_combined = !parser.checkOption("--no_comb", "Do not write the concatenated CTF-multiplicity image");
	write_ctf = parser.checkOption("--ctf", "Write 3D CTFs");
	write_divided = parser.checkOption("--div", "Write CTF-corrected subtomograms");
	write_normalised = parser.checkOption("--nrm", "Write multiplicity-normalised subtomograms");

    apply_offsets = !parser.checkOption("--dont_apply_offsets", "By default, rlnOriginX/Y/ZAngst are combined with rlnCoordinateX/Y/Z to construct the particles in their refined translations. Use this argument to skip that.");
    apply_orientations = parser.checkOption("--apply_orientations", "rlnAngle<Rot/Tilt/Psi> are combined with rlnTomoSubtomogram<Rot/Tilt/Psi> to construct the particles in their refined orientations. This will also apply translations!");
    if (apply_orientations) apply_offsets = true;

	only_do_unfinished = parser.checkOption("--only_do_unfinished", "Only process undone subtomograms");

	write_float16  = parser.checkOption("--float16", "Write in half-precision 16 bit floating point numbers (MRC mode 12), instead of 32 bit (MRC mode 0).");


	diag = parser.checkOption("--diag", "Write out diagnostic information");

	num_threads = textToInteger(parser.getOption("--j", "Number of OMP threads", "6"));

	do_gpu = parser.checkOption("--gpu", "Use available GPU resources for 2D stack and 3D pseudo-subtomogram extraction (optional device ids: \"\", \"0\", \"0:1\")");
	gpu_ids = parser.getOption("--gpu", "Device ids for GPU acceleration (e.g. \"\", \"0\", \"0:1\")", "");
	if (gpu_ids == "default" || gpu_ids.rfind("--", 0) == 0)
	{
		gpu_ids.clear();
	}

	freqCutoffFract = textToDouble(parser.getOption("--cutoff_fract", "Ignore shells for which the dose weight falls below this value", "0.01"));

	outDir = parser.getOption("--o", "Output filename pattern");

	run_from_GUI = is_under_pipeline_control();

    do_real_subtomo = parser.checkOption("--real_subtomo", "Extract true subtomograms and write those out as 3D volumes, together with their 3D CTFs and 2D projections along Z");

}

void SubtomoProgram::readParameters(int argc, char *argv[])
{
	IOParser parser;

	parser.setCommandLine(argc, argv);

	readBasicParameters(parser);

	do_sum_all = parser.checkOption("--sum", "Sum up all subtomograms (for debugging)");
	do_not_write_any = parser.checkOption("--no_writing", "Do not write out any files, only a sum");

	Log::readParams(parser);

	if (parser.checkForErrors())
	{
		REPORT_ERROR("Errors encountered on the command line (see above), exiting...");
	}

	if (do_gridding_precorrection)
	{
		do_narrow_circle_crop = true;
	}

	outDir = ZIO::prepareTomoOutputDirectory(outDir, argc, argv);
}


void SubtomoProgram::setBoxsizes(TomogramSet &tomogramSet, bool verb)
{
    if (boxSizeAngst > 0.)
    {
        double angpix = tomogramSet.getTiltSeriesPixelSize(0);
        binning =  boxSizeAngst / (binnedSizePixel * angpix);
        cropSize = binnedSizePixel;

        if (precropSizeAngst < 0.)
        {
            boxSize = cropSize;
        }
        else
        {
            boxSize = precropSizeAngst / (binning * angpix);
            if (boxSize%2 != 0) boxSize++;
        }
        if (verb) Log::print("Setting boxSize= " + ZIO::itoa(boxSize)+" cropSize= " +  ZIO::itoa(cropSize) + " binning= " +  ZIO::itoa(binning));
    }

    if (cropSize < 0) cropSize = boxSize;

    relionInitCpuThreading(num_threads);

}

void SubtomoProgram::run()
{
	TomogramSet tomogramSet(optimisationSet.tomograms, true);

	ParticleSet particleSet(optimisationSet.particles, optimisationSet.trajectories, true, &tomogramSet);
	std::vector<std::vector<ParticleIndex> > particles = particleSet.splitByTomogram(tomogramSet, true);

    setBoxsizes(tomogramSet);

	const long int s2D = boxSize;

	const long int s3D = cropSize;
	const long int sh3D = s3D / 2 + 1;

	const long int s02D = (int)(binning * s2D + 0.5);

	const double relative_box_scale = cropSize / (double) boxSize;
	const double binned_pixel_size = binning * particleSet.getTiltSeriesPixelSize(0);

    initialise(particleSet, particles, tomogramSet);

    BufferedImage<float> sum_data, sum_weights;

    if (do_stack2d) do_sum_all = false;

	if (do_sum_all)
	{
		sum_data.resize(s3D,s3D,s3D);
		sum_data.fill(0.0);

		sum_weights.resize(sh3D,s3D,s3D);
		sum_weights.fill(0.0);
	}

	AberrationsCache aberrationsCache(particleSet.optTable, s2D, binned_pixel_size);


	std::vector<int> tomoIndices = ParticleSet::enumerate(particles);

	processTomograms(
		tomoIndices,
		tomogramSet,
		particleSet,
		particles,
		aberrationsCache,
		s02D,
		s2D,
		s3D,
		relative_box_scale,
		1,
		sum_data,
		sum_weights);


	if (do_sum_all)
	{
		const double pixel_size = binning * tomogramSet.getTiltSeriesPixelSize(0);

		sum_data.write(outDir + "sum_data.mrc", pixel_size);
		Centering::fftwHalfToHumanFull(sum_weights).write(outDir + "sum_weight.mrc", pixel_size);

		BufferedImage<float> dataImgDivRS(s3D,s3D,s3D);
		dataImgDivRS.fill(0.0);

		if (SNR > 0.0)
		{
			Reconstruction::ctfCorrect3D_Wiener(
				sum_data, sum_weights, dataImgDivRS,
				1.0 / SNR, num_threads);
		}
		else
		{
			Reconstruction::ctfCorrect3D_heuristic(
				sum_data, sum_weights, dataImgDivRS,
				0.001, num_threads);
		}

		dataImgDivRS.write(outDir + "sum_div.mrc", pixel_size);
	}
}

void SubtomoProgram::initialise(
		ParticleSet& particleSet,
		const std::vector<std::vector<ParticleIndex>>& particles,
		const TomogramSet& tomogramSet,
        bool verbose)
{
	const int tc = tomogramSet.size();

	int firstGoodTomo = 0;

	for (int t = 0; t < tc; t++)
	{
		if (particles[t].size() > 0)
		{
			firstGoodTomo = t;
			break;
		}
	}

	const std::string firstName = particleSet.getName(particles[firstGoodTomo][0]);

	directoriesPerTomogram = firstName.find_first_of('/') == std::string::npos;

    if (verbose)
    {
        if (directoriesPerTomogram)
        {
            Log::print("No slashes found in first particle name: creating subdirectories for each tomogram");
        }
        else
        {
            Log::print("Slash found in first particle name: not creating subdirectories for each tomogram");
        }
        if (do_real_subtomo)
        {
            Log::print("Extracting true subtomogram volumes for relion-3-style averaging in 3D; will also write out projections along Z for 2D classification");
        }
    }

	for (int t = 0; t < tc; t++)
	{
		if (particles[t].size() > 0)
		{
			ZIO::ensureParentDir(getOutputFilename(
				particles[t][0], t, particleSet, tomogramSet));
		}
	}

    if (verbose) writeParticleSet(particleSet, particles, tomogramSet);
}

std::string SubtomoProgram::getOutputFilename(
		ParticleIndex p,
		int tomogramIndex,
		const ParticleSet& particleSet,
		const TomogramSet& tomogramSet)
{
	if (directoriesPerTomogram)
	{
		return outDir + "Subtomograms/"
				+ tomogramSet.getTomogramName(tomogramIndex) + "/"
				+ particleSet.getName(p);
	}
	else
	{
		return outDir + "Subtomograms/" + particleSet.getName(p);
	}
}

void SubtomoProgram::writeParticleSet(
		const ParticleSet& particleSet,
		const std::vector<std::vector<ParticleIndex>>& particles,
		const TomogramSet& tomogramSet)
{
	const int tc = particles.size();

	ParticleSet copy2d, copy = particleSet;
	copy.clearParticles();
    copy.is_stack2d = do_stack2d;

    if (do_real_subtomo)
    {
        copy2d = particleSet;
        copy2d.clearParticles();
        copy2d.is_stack2d = false;
    }

	int particles_removed = 0;

    RFLOAT real_subtomo_binning = 0.;
    int cropSize_tomogram;
    bool is_first = true;
	for (int t = 0; t < tc; t++)
	{
		const int pc = particles[t].size();

        int mintilt_idx;

        if (pc == 0) continue;

        Tomogram tomogram = tomogramSet.loadTomogram(t, false);

        std::string outProj;
        if (do_real_subtomo)
        {
            RFLOAT tomogram_binning;
            tomogramSet.globalTable.getValue(EMDL_TOMO_TOMOGRAM_BINNING, tomogram_binning, t);
            if (is_first)
            {
                real_subtomo_binning = tomogram_binning;
                is_first = false;
            }
            else if (fabs(real_subtomo_binning - tomogram_binning) > 0.01)
            {
                REPORT_ERROR("ERROR: not all tomograms have the same binning; can't do real subtomos");
            }
            cropSize_tomogram = ROUND(cropSize * binning / tomogram_binning);
            if (cropSize_tomogram%2 != 0)
            {
                if ( (cropSize * binning / tomogram_binning) - cropSize_tomogram >= 0. ) cropSize_tomogram++;
                else cropSize_tomogram--;
            }

            outProj = outDir + "Subtomograms/" + tomogram.name + "/proj2d.mrcs";

        }

        int least_tilt_frame;
        if (do_real_subtomo)
        {
             std::vector<bool> dummy;
             least_tilt_frame = tomogramSet.getImageIndexWithSmallestVisibleTiltAngle(t, dummy);
        }

		for (int p = 0; p < pc; p++)
		{
			const ParticleIndex part_id = particles[t][p];

			const std::vector<d3Vector> traj = particleSet.getTrajectoryInPixels(
						part_id, tomogram.frameCount, tomogram.centre, tomogram.optics.pixelSize, !apply_offsets);

			std::vector<bool> isVisible;
            if (tomogram.getVisibilityMinFramesMaxDose(traj, binning * cropSize / 2.0, maxDose, min_frames, isVisible))
            {

                // Get all the particle metadata
                const ParticleIndex new_id = copy.addParticle(particleSet, part_id);

                // Also set isVisible in the output particle STAR file
                if (do_stack2d)
                {
                    std::vector<int> isVisibleInt(isVisible.size(), 0);
                    for (int f = 0; f < tomogram.frameCount; f++)
                        if (isVisible[f]) isVisibleInt[f] = 1;

                    copy.partTable.setValue(EMDL_TOMO_VISIBLE_FRAMES, isVisibleInt);
                }

				const int opticsGroup = particleSet.getOpticsGroup(part_id);
				const double tiltSeriesPixelSize = particleSet.getTiltSeriesPixelSize(opticsGroup);

				const std::string filenameRoot = getOutputFilename(
					part_id, t, particleSet, tomogramSet);

                std::string outCtf;
                std::string outData = (do_stack2d) ? filenameRoot + "_stack2d.mrcs" : filenameRoot + "_data.mrc";
                std::string outWeight = (do_stack2d) ? "" : filenameRoot + "_weights.mrc";
                copy.setImageFileNames(outData, outWeight, new_id);
                if (do_real_subtomo)
                {
                    outData = filenameRoot + "_subtomo.mrc";
                    outCtf = filenameRoot + "_ctf.mrc";
                    copy.setImageFileNames(outData, outCtf, new_id);
                }

                const d3Vector pos = particleSet.getPosition(part_id, tomogram.centre, apply_offsets);
                if (apply_offsets)
                {
                    copy.setParticleOffset(new_id, d3Vector(0,0,0));
                    copy.setParticleCoordDecenteredPixel(new_id, pos, tomogram.centre, tiltSeriesPixelSize);
                }

				if (apply_orientations)
				{
                    d3Matrix A = particleSet.getMatrix3x3(part_id);
					const gravis::d3Vector ang = Euler::matrixToAngles(A);

                    copy.partTable.setValue(EMDL_TOMO_SUBTOMOGRAM_ROT, RAD2DEG(ang[0]), new_id.value);
                    copy.partTable.setValue(EMDL_TOMO_SUBTOMOGRAM_TILT, RAD2DEG(ang[1]), new_id.value);
                    copy.partTable.setValue(EMDL_TOMO_SUBTOMOGRAM_PSI, RAD2DEG(ang[2]), new_id.value);

                    copy.partTable.setValue(EMDL_ORIENT_ROT, 0.0, new_id.value);
                    copy.partTable.setValue(EMDL_ORIENT_TILT, 0.0, new_id.value);
                    copy.partTable.setValue(EMDL_ORIENT_PSI, 0.0, new_id.value);
				}

                if (do_real_subtomo)
                {
                    // Also make a particle star file for 2D classification
                    copy2d.partTable.addObject( copy.partTable.getObject(new_id.value) );
                    std::string outData2d = integerToString(p+1) + "@" + outProj;
                    copy2d.partTable.setValue(EMDL_IMAGE_NAME, outData2d);

                    // And get the defocus of the untilted image
                    CTF ctf = tomogram.getCtf(least_tilt_frame, pos);
                    copy2d.partTable.setValue(EMDL_CTF_DEFOCUSU, ctf.DeltafU);
                    copy2d.partTable.setValue(EMDL_CTF_DEFOCUSV, ctf.DeltafV);
                    copy2d.partTable.setValue(EMDL_CTF_DEFOCUS_ANGLE, ctf.azimuthal_angle);

                }
			}
			else
			{
				particles_removed++;
			}
		}
	}

	if (particles_removed == 1)
	{
		Log::warn("One particle was removed because it was too close to the edge in all images.");
	}
	else if (particles_removed > 1)
	{
		Log::warn(ZIO::itoa(particles_removed)+" particles were removed because they were too close to the edge in all images.");
	}

	for (int og = 0; og < copy.numberOfOpticsGroups(); og++)
	{

        bool is_premultiplied = true; // default for pseudo-subtomo
        if (do_stack2d) is_premultiplied = do_ctf;
        if (do_real_subtomo) is_premultiplied = false;
        
		copy.optTable.setValue(EMDL_OPTIMISER_DATA_ARE_CTF_PREMULTIPLIED, is_premultiplied, og);
		int datadim = (do_stack2d) ? 2 : 3;
        copy.optTable.setValue(EMDL_IMAGE_DIMENSIONALITY, datadim, og);

        RFLOAT mybinning = (do_real_subtomo) ? real_subtomo_binning : binning;
		copy.optTable.setValue(EMDL_TOMO_SUBTOMOGRAM_BINNING, mybinning, og);
        const double ps_img = copy.optTable.getDouble(EMDL_TOMO_TILT_SERIES_PIXEL_SIZE, og);
        const double ps_out = mybinning * ps_img;
		copy.optTable.setValue(EMDL_IMAGE_PIXEL_SIZE, ps_out, og);
		int mysize = (do_real_subtomo) ? cropSize_tomogram : cropSize;
        copy.optTable.setValue(EMDL_IMAGE_SIZE, mysize, og);

	}

    if (copy.partTable.containsLabel(EMDL_IMAGE_COORD_X)) copy.partTable.deactivateLabel(EMDL_IMAGE_COORD_X);
    if (copy.partTable.containsLabel(EMDL_IMAGE_COORD_Y)) copy.partTable.deactivateLabel(EMDL_IMAGE_COORD_Y);
    if (copy.partTable.containsLabel(EMDL_IMAGE_COORD_Z)) copy.partTable.deactivateLabel(EMDL_IMAGE_COORD_Z);
    // remove CTF image name that could be there from old pseudo-subtomo jobs if we're writing 2D stacks
    if (do_stack2d && copy.partTable.containsLabel(EMDL_CTF_IMAGE))  copy.partTable.deactivateLabel(EMDL_CTF_IMAGE);

    copy.write(outDir + "particles.star");

    if (do_real_subtomo)
    {

        if (copy2d.partTable.containsLabel(EMDL_IMAGE_COORD_X)) copy2d.partTable.deactivateLabel(EMDL_IMAGE_COORD_X);
        if (copy2d.partTable.containsLabel(EMDL_IMAGE_COORD_Y)) copy2d.partTable.deactivateLabel(EMDL_IMAGE_COORD_Y);
        if (copy2d.partTable.containsLabel(EMDL_IMAGE_COORD_Z)) copy2d.partTable.deactivateLabel(EMDL_IMAGE_COORD_Z);
        if (copy2d.partTable.containsLabel(EMDL_CTF_IMAGE))  copy2d.partTable.deactivateLabel(EMDL_CTF_IMAGE);

        copy2d.optTable.clear();
        copy2d.optTable = copy.optTable;
        for (int og = 0; og < copy.numberOfOpticsGroups(); og++)
            copy2d.optTable.setValue(EMDL_IMAGE_DIMENSIONALITY, 2, og);

        copy2d.write(outDir + "particles_for_class2d.star");
    }


	if (copy.hasMotion && particles_removed > 0)
	{
		copy.writeTrajectories(outDir + "motion.star");
		optimisationSet.trajectories = outDir + "motion.star";
	}

	optimisationSet.particles = outDir + "particles.star";
	optimisationSet.write(outDir + "optimisation_set.star");
}

namespace
{
BufferedImage<float> extractRealSubtomogramsWithDose(
        ParticleIndex part_id, MultidimArray<RFLOAT> &recTomo,
        const Tomogram& tomogram, const ParticleSet &particleSet,
        RFLOAT tomogram_angpix, int cropSize_tomogram,
        bool apply_offsets, float sign,
        const BufferedImage<float> &doseWeights,
        BufferedImage<float> &ctfImage, BufferedImage<float> &projImage)
{
    // get decentered coordinates of the particle (in tilt series pixels)
    d3Vector pos = particleSet.getPosition(part_id, tomogram.centre, apply_offsets);
    // convert from tilt series pixel to tomogram pixel
    d3Vector tomopos = pos * (tomogram.optics.pixelSize / tomogram_angpix);

    MultidimArray<RFLOAT> subtom(cropSize_tomogram, cropSize_tomogram, cropSize_tomogram);
    subtom.setXmippOrigin();
    // Only extract central sphere with diameter cropSize_tomogram!
    RFLOAT edge_width = 2.;
    long int r2_max_smaller = ROUND((cropSize_tomogram - 2*edge_width) * (cropSize_tomogram - 2*edge_width) / 4.);
    long int r2_max = ROUND(cropSize_tomogram * cropSize_tomogram / 4.);
    RFLOAT sum= 0., sum2 = 0., nn= 0.;
    for (long int k= FIRST_XMIPP_INDEX(cropSize_tomogram); k<= LAST_XMIPP_INDEX(cropSize_tomogram); k++)
        for (long int i= FIRST_XMIPP_INDEX(cropSize_tomogram); i<= LAST_XMIPP_INDEX(cropSize_tomogram); i++)
            for (long int j= FIRST_XMIPP_INDEX(cropSize_tomogram); j<= LAST_XMIPP_INDEX(cropSize_tomogram); j++)
            {
                int kp = k + tomopos.z;
                int ip = i + tomopos.y;
                int jp = j + tomopos.x;
                long int r2 = k*k + i*i + j*j;
                if (r2 <= r2_max &&
                        jp > 0  && jp < XSIZE(recTomo)  &&
                        ip > 0  && ip < YSIZE(recTomo)  &&
                        kp > 0  && kp < ZSIZE(recTomo))
                {
                    A3D_ELEM(subtom, k, i, j) = sign * DIRECT_A3D_ELEM(recTomo, kp, ip, jp);
                    if (r2 >= r2_max_smaller)
                    {
                        sum += A3D_ELEM(subtom, k, i, j);
                        sum2 += A3D_ELEM(subtom, k, i, j) * A3D_ELEM(subtom, k, i, j);
                        nn += 1.;
                    }
                }
                else
                    A3D_ELEM(subtom, k, i, j) = 0.;
            }

    // Calculate the background mean in a shell of edge_width around the particle
    RFLOAT bg_mean = sum / nn;
    RFLOAT stddev = sqrt( (sum2 / nn - bg_mean * bg_mean));
    if (stddev < 0.00000001)
        REPORT_ERROR("ERROR: all-zero subtomogram should not happen here!");

    // Apply background subtraction and a slightly softer edge
    for (long int k= FIRST_XMIPP_INDEX(cropSize_tomogram); k<= LAST_XMIPP_INDEX(cropSize_tomogram); k++)
        for (long int i= FIRST_XMIPP_INDEX(cropSize_tomogram); i<= LAST_XMIPP_INDEX(cropSize_tomogram); i++)
            for (long int j= FIRST_XMIPP_INDEX(cropSize_tomogram); j<= LAST_XMIPP_INDEX(cropSize_tomogram); j++)
            {
                int kp = k + tomopos.z;
                int ip = i + tomopos.y;
                int jp = j + tomopos.x;
                long int r2 = k*k + i*i + j*j;
                if (r2 <= r2_max &&
                        jp > 0  && jp < XSIZE(recTomo)  &&
                        ip > 0  && ip < YSIZE(recTomo)  &&
                        kp > 0  && kp < ZSIZE(recTomo))
                {
                    A3D_ELEM(subtom, k, i, j) -= bg_mean;
                    // Also apply a slightly softer edge
                    if (r2 >= r2_max_smaller)
                    {
                        RFLOAT frac = (cropSize_tomogram/2. - sqrt(r2))/edge_width;
                        A3D_ELEM(subtom, k, i, j) *= frac;
                    }
                }
            }

    // Make 2D projection along Z-axis
    BufferedImage<float> resultImg;
    resultImg.resize(cropSize_tomogram, cropSize_tomogram, cropSize_tomogram);
    projImage.resize(cropSize_tomogram, cropSize_tomogram);
    projImage.fill(0.f);
    ctfImage.resize(cropSize_tomogram / 2 + 1, cropSize_tomogram, cropSize_tomogram);
    FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY3D(subtom)
    {
        projImage(j, i) += DIRECT_A3D_ELEM(subtom, k, i, j);
        resultImg(j, i, k) = DIRECT_A3D_ELEM(subtom, k, i, j);
    }

    // Normalise the projected image to zero-mean and unity-stddev
    RFLOAT psum = 0., psum2 = 0., pn = 0.;
    FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(projImage)
    {
        psum  += projImage(j, i);
        psum2 += projImage(j, i) * projImage(j, i);
        pn   += 1.;
    }
    psum /= pn;
    psum2 = sqrt( (psum2 / pn) - psum * psum);
    if (psum2 > 0.)
    {
        FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(projImage)
        {
            projImage(j, i) = (projImage(j, i) - psum) / psum2;
        }
    }

    // Now make 3D-CTF and store in ctfImage
    BackProjector backprojector(cropSize_tomogram, 3, "C1", TRILINEAR,
                                1, 10, 0, 1.9, 15., 2, true);
    backprojector.initZeros();

    MultidimArray<RFLOAT> Fw(cropSize_tomogram, cropSize_tomogram/2 + 1), Fctf(cropSize_tomogram, cropSize_tomogram/2 + 1);
    MultidimArray<Complex> F2D;
    F2D.initZeros(cropSize_tomogram, cropSize_tomogram/2 + 1);
    Fw.initConstant(1.);

    for (int f = 0; f < tomogram.frameCount; f++)
    {
        d4Matrix Aproj = tomogram.projectionMatrices[f];
        Matrix2D<RFLOAT> A(3,3);
        for (int row= 0; row < 3; row++)
            for (int col = 0; col < 3; col++)
                MAT_ELEM(A, row, col) = Aproj(row, col);

        CTF ctf = tomogram.getCtf(f, pos);
        BufferedImage<float> ctfImg(cropSize_tomogram/2 + 1, cropSize_tomogram);
        ctf.draw(cropSize_tomogram, cropSize_tomogram, tomogram_angpix, 0, &ctfImg(0, 0, 0));

        FOR_ALL_DIRECT_ELEMENTS_IN_ARRAY2D(Fctf)
        {
            RFLOAT c = ctfImg(j, i) * doseWeights(j, i, f);
            DIRECT_A2D_ELEM(F2D, i, j) = c * c;
        }

        backprojector.set2DFourierTransform(F2D, A, &Fw);
    }

    // Do division in 3D
    MultidimArray<RFLOAT> CTF3D;
    CTF3D.initZeros(cropSize_tomogram, cropSize_tomogram, cropSize_tomogram);
    CTF3D.setXmippOrigin();
    FOR_ALL_ELEMENTS_IN_ARRAY3D(CTF3D)
    {
        int jp = j;
        int ip = i;
        int kp = k;

        // for negative j's: use inverse
        if (j < 0)
        {
            jp = -j;
            ip = -i;
            kp = -k;
        }

        if (jp >= STARTINGX(backprojector.data) && jp <= FINISHINGX(backprojector.data) &&
            ip >= STARTINGY(backprojector.data) && ip <= FINISHINGY(backprojector.data) &&
            kp >= STARTINGZ(backprojector.data) && kp <= FINISHINGZ(backprojector.data))
        {
            if (A3D_ELEM(backprojector.weight, kp, ip, jp) > 0.01)
            {
                A3D_ELEM(CTF3D, k, i, j) = sqrt(A3D_ELEM(backprojector.data, kp, ip, jp) / A3D_ELEM(backprojector.weight, kp, ip, jp));
            }
            else
            {
                A3D_ELEM(CTF3D, k, i, j) = 0.;
            }
        }
    }

    // FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM
    for (long int k = 0, kp = 0; k<ctfImage.zdim; k++, kp = (k < ctfImage.xdim) ? k : k - ctfImage.zdim)
        for (long int i = 0, ip = 0 ; i<ctfImage.ydim; i++, ip = (i < ctfImage.xdim) ? i : i - ctfImage.ydim)
            for (long int j = 0, jp = 0; j<ctfImage.xdim; j++, jp = j)
            {
                // Use negative kp,ip and jp indices, because the origin in the ctf_img lies half a pixel to the right of the actual center....
                ctfImage(j, i, k) = A3D_ELEM(CTF3D, -kp, -ip, -jp);
            }

    return resultImg;
}

#ifdef _CUDA_ENABLED

class SubtomoAsyncWriter
{
public:
	explicit SubtomoAsyncWriter(int num_workers)
	: stop_(false)
	{
		pending_slot_[0] = 0;
		pending_slot_[1] = 0;
		const int nw = std::max(1, std::min(num_workers, 8));
		workers_.reserve(nw);
		for (int i = 0; i < nw; i++)
		{
			workers_.emplace_back([this]() { workerLoop(); });
		}
	}

	~SubtomoAsyncWriter()
	{
		{
			std::lock_guard<std::mutex> lk(mu_);
			stop_ = true;
		}
		work_cv_.notify_all();
		for (std::thread& th : workers_)
		{
			if (th.joinable()) th.join();
		}
	}

	SubtomoAsyncWriter(const SubtomoAsyncWriter&) = delete;
	SubtomoAsyncWriter& operator=(const SubtomoAsyncWriter&) = delete;

	void submitBatch(int slot, std::vector<std::function<void()>>&& tasks)
	{
		if (tasks.empty()) return;
		const int s = slot & 1;
		{
			std::lock_guard<std::mutex> lk(mu_);
			pending_slot_[s] += tasks.size();
			for (auto& fn : tasks)
			{
				queue_.push(TaskItem{s, std::move(fn)});
			}
		}
		work_cv_.notify_all();
	}

	void waitSlot(int slot)
	{
		const int s = slot & 1;
		std::exception_ptr err_copy;
		{
			std::unique_lock<std::mutex> lk(mu_);
			done_cv_.wait(lk, [&]() { return pending_slot_[s] == 0; });
			if (first_error_)
			{
				err_copy = first_error_;
				first_error_ = nullptr;
			}
		}
		if (err_copy)
		{
			waitAllNoThrow();
			std::rethrow_exception(err_copy);
		}
	}

	void waitAll()
	{
		std::exception_ptr err_copy;
		{
			std::unique_lock<std::mutex> lk(mu_);
			done_cv_.wait(lk, [&]() { return pending_slot_[0] == 0 && pending_slot_[1] == 0; });
			if (first_error_)
			{
				err_copy = first_error_;
				first_error_ = nullptr;
			}
		}
		if (err_copy)
		{
			std::rethrow_exception(err_copy);
		}
	}

	void waitAllNoThrow()
	{
		std::unique_lock<std::mutex> lk(mu_);
		done_cv_.wait(lk, [&]() { return pending_slot_[0] == 0 && pending_slot_[1] == 0; });
	}

private:
	struct TaskItem
	{
		int slot;
		std::function<void()> fn;
	};

	void workerLoop()
	{
		for (;;)
		{
			TaskItem item;
			{
				std::unique_lock<std::mutex> lk(mu_);
				work_cv_.wait(lk, [&]() { return stop_ || !queue_.empty(); });
				if (stop_ && queue_.empty()) return;
				item = std::move(queue_.front());
				queue_.pop();
			}

			try
			{
				if (item.fn) item.fn();
			}
			catch (...)
			{
				std::lock_guard<std::mutex> lk(mu_);
				if (!first_error_)
				{
					first_error_ = std::current_exception();
				}
			}

			{
				std::lock_guard<std::mutex> lk(mu_);
				pending_slot_[item.slot] -= 1;
				if (pending_slot_[item.slot] == 0)
				{
					done_cv_.notify_all();
				}
			}
		}
	}

	std::mutex mu_;
	std::condition_variable work_cv_;
	std::condition_variable done_cv_;
	std::queue<TaskItem> queue_;
	size_t pending_slot_[2];
	bool stop_;
	std::exception_ptr first_error_;
	std::vector<std::thread> workers_;
};

bool verifyGpuVsCpuImage(
	const RawImage<float>& gpu_img,
	const RawImage<float>& cpu_img,
	double tol,
	double& out_rel_err,
	double& out_max_abs,
	double& out_max_ref)
{
	out_rel_err = 0.0;
	out_max_abs = 0.0;
	out_max_ref = 0.0;

	if (gpu_img.xdim != cpu_img.xdim || gpu_img.ydim != cpu_img.ydim || gpu_img.zdim != cpu_img.zdim)
	{
		out_rel_err = 1e30;
		return false;
	}

	const size_t n = static_cast<size_t>(gpu_img.xdim)
	               * static_cast<size_t>(gpu_img.ydim)
	               * static_cast<size_t>(gpu_img.zdim);
	const float* gp = gpu_img.getData();
	const float* cp = cpu_img.getData();

	bool all_finite = true;
	double max_abs = 0.0;
	double max_ref = 0.0;

	for (size_t i = 0; i < n; i++)
	{
		const double gv = static_cast<double>(gp[i]);
		const double cv = static_cast<double>(cp[i]);
		if (!std::isfinite(gv) || !std::isfinite(cv))
		{
			all_finite = false;
			break;
		}
		const double diff = std::abs(gv - cv);
		const double av = std::abs(cv);
		if (diff > max_abs) max_abs = diff;
		if (av > max_ref) max_ref = av;
	}

	const double denom = std::max(1e-6, max_ref);
	const double rel = max_abs / denom;
	out_max_abs = max_abs;
	out_max_ref = max_ref;
	out_rel_err = rel;
	return all_finite && (rel <= tol);
}

struct CpuSubtomoRefResult
{
	BufferedImage<float> stack2d;
	BufferedImage<float> dataImgRS;
	BufferedImage<float> ctfImgFS;
	BufferedImage<float> multiImageFS;
};

CpuSubtomoRefResult computeCpuReferenceParticle(
	ParticleIndex part_id,
	const Tomogram& tomogram,
	const ParticleSet& particleSet,
	const AberrationsCache& aberrationsCache,
	const BufferedImage<float>& doseWeights,
	const BufferedImage<float>& noiseWeights,
	const BufferedImage<int>& xRanges,
	const std::vector<d3Vector>& traj,
	const std::vector<bool>& isVisible,
	long int s02D,
	long int s2D,
	long int s3D,
	int boxSize,
	int cropSize,
	double binning,
	double binnedPixelSize,
	double relative_box_scale,
	bool flip_value,
	bool do_ctf,
	bool do_stack2d,
	bool do_whiten,
	bool do_circle_precrop,
	bool do_circle_crop,
	bool do_narrow_circle_crop,
	bool do_gridding_precorrection,
	bool apply_offsets,
	bool apply_orientations)
{
	CpuSubtomoRefResult res;
	const int fc = tomogram.frameCount;
	const int sh2D = s2D / 2 + 1;
	const int sh3D = s3D / 2 + 1;

	std::vector<d4Matrix> projCut(fc);
	std::vector<d4Matrix> projPart;
	if (!do_stack2d) projPart.resize(fc);

	BufferedImage<fComplex> particleStack(sh2D, s2D, fc);
	BufferedImage<float> weightStack;
	if (!do_stack2d) weightStack = BufferedImage<float>(sh2D, s2D, fc);

	TomoExtraction::extractAt3D_Fourier(
		tomogram.stack, s02D, binning, tomogram, traj, isVisible,
		particleStack, projCut, 1, do_circle_precrop);

	if (!do_ctf && !do_stack2d) weightStack.fill(1.f);

	const int og = particleSet.getOpticsGroup(part_id);
	const BufferedImage<double>* gammaOffset =
		aberrationsCache.hasSymmetrical ? &aberrationsCache.symmetrical[og] : 0;

	const float sign = flip_value ? -1.f : 1.f;
	const d3Vector pos = do_ctf ? particleSet.getPosition(part_id, tomogram.centre, apply_offsets) : d3Vector(0.0, 0.0, 0.0);
	d4Matrix A4;
	if (!do_stack2d)
	{
		d3Matrix A = apply_orientations ? particleSet.getMatrix3x3(part_id)
		                                : particleSet.getSubtomogramMatrix(part_id);
		A4 = d4Matrix(A);
	}

	for (int f = 0; f < fc; f++)
	{
		if (!isVisible[f]) continue;

		if (!do_stack2d)
		{
			projPart[f] = projCut[f] * A4;
		}

		if (do_ctf)
		{
			CTF ctf = tomogram.getCtf(f, pos);
			BufferedImage<float> ctfImg(sh2D, s2D);
			ctf.draw(s2D, s2D, binnedPixelSize, gammaOffset, &ctfImg(0, 0, 0));

			if (do_stack2d)
			{
				for (int y = 0; y < s2D; y++)
				for (int x = 0; x < sh2D; x++)
				{
					const double c = ctfImg(x, y) * doseWeights(x, y, f);
					particleStack(x, y, f) *= sign * c;
				}
			}
			else
			{
				for (int y = 0; y < s2D; y++)
				for (int x = 0; x < sh2D; x++)
				{
					const double c = ctfImg(x, y) * doseWeights(x, y, f);
					particleStack(x, y, f) *= sign * c;
					weightStack(x, y, f) = c * c;
				}
			}
		}
	}

	if (!do_ctf) particleStack *= sign;

	aberrationsCache.correctObservations(particleStack, og);

	if (do_whiten)
	{
		particleStack *= noiseWeights;
		if (!do_stack2d) weightStack *= noiseWeights;
	}

	if (do_stack2d) particleStack /= (float)binning;

	const int boundary = (boxSize - cropSize) / 2;

	BufferedImage<float> particlesRS;
	if (do_gridding_precorrection || do_circle_crop || do_stack2d)
	{
		particlesRS = NewStackHelper::inverseFourierTransformStack(particleStack);
	}

	if (do_circle_crop)
	{
		const double crop_boundary = do_narrow_circle_crop ? boundary : 0.0;
		TomoExtraction::cropCircle(particlesRS, crop_boundary, 5, 1);
	}

	if (do_gridding_precorrection)
	{
		TomoExtraction::griddingPreCorrect(particlesRS, boundary, 1);
	}

	if (do_stack2d)
	{
		BufferedImage<float> cropParticlesRS = Padding::unpadCenter2D_full(particlesRS, boundary);
		res.stack2d = NewStackHelper::getVisibleSlices(cropParticlesRS, isVisible);
	}
	else
	{
		if (do_gridding_precorrection || do_circle_crop)
		{
			particleStack = NewStackHelper::FourierTransformStack(particlesRS);
		}

		BufferedImage<fComplex> dataImgFS(sh3D, s3D, s3D);
		dataImgFS.fill(fComplex(0.0, 0.0));

		res.ctfImgFS.resize(sh3D, s3D, s3D);
		res.ctfImgFS.fill(0.0f);
		res.multiImageFS.resize(sh3D, s3D, s3D);
		res.multiImageFS.fill(0.0f);
		res.dataImgRS.resize(s3D, s3D, s3D);
		res.dataImgRS.fill(0.0f);

		for (int f = 0; f < fc; f++)
		{
			if (isVisible[f])
			{
				FourierBackprojection::backprojectSlice_forward_with_multiplicity(
					&xRanges(0, f),
					particleStack.getSliceRef(f),
					weightStack.getSliceRef(f),
					projPart[f] * relative_box_scale,
					dataImgFS,
					res.ctfImgFS,
					res.multiImageFS);
			}
		}

		Centering::shiftInSitu(dataImgFS);

		float normfft = (float)s2D / ((float)s3D * sqrt((float)(binning)));
		if (fabs(normfft - 1.) > 0.0001)
			dataImgFS *= normfft;

		FFT::inverseFourierTransform(dataImgFS, res.dataImgRS, FFT::Both);
	}

	return res;
}

#endif // _CUDA_ENABLED

// STA-6 env toggle: RELION_TOMO_ASYNC_IO=0|1 (default 1, forced 0 under RELION_STOCK_PARITY=1)
inline int tomoAsyncIoMode()
{
	static const int mode = []() {
		const int v = relion_tomo::parseToggleEnv("RELION_TOMO_ASYNC_IO", 1);
		return (v > 0) ? 1 : 0;
	}();
	return mode;
}

size_t queryAvailableSystemRamBytes()
{
	std::ifstream ifs("/proc/meminfo");
	if (!ifs) return 0;
	std::string line;
	size_t mem_available_kb = 0;
	size_t mem_free_kb = 0;
	size_t buffers_kb = 0;
	size_t cached_kb = 0;
	while (std::getline(ifs, line))
	{
		if (line.compare(0, 13, "MemAvailable:") == 0)
		{
			std::istringstream iss(line.substr(13));
			iss >> mem_available_kb;
			return mem_available_kb * 1024ULL;
		}
		else if (line.compare(0, 8, "MemFree:") == 0)
		{
			std::istringstream iss(line.substr(8));
			iss >> mem_free_kb;
		}
		else if (line.compare(0, 8, "Buffers:") == 0)
		{
			std::istringstream iss(line.substr(8));
			iss >> buffers_kb;
		}
		else if (line.compare(0, 7, "Cached:") == 0)
		{
			std::istringstream iss(line.substr(7));
			iss >> cached_kb;
		}
	}
	return (mem_free_kb + buffers_kb + cached_kb) * 1024ULL;
}

// RAM-gated depth-1 async tomogram prefetcher for SubtomoProgram::processTomograms().
// Strictly read-only on `tomogramSet`; RAII-joins on abort or exception unwind.
class SubtomoTomogramPrefetcher
{
public:
	SubtomoTomogramPrefetcher() = default;
	~SubtomoTomogramPrefetcher()
	{
		cancelAndJoinNoThrow();
	}
	SubtomoTomogramPrefetcher(const SubtomoTomogramPrefetcher&) = delete;
	SubtomoTomogramPrefetcher& operator=(const SubtomoTomogramPrefetcher&) = delete;

	bool active() const { return active_; }
	bool matches(int tomoIndex) const { return active_ && target_idx_ == tomoIndex; }

	void start(const TomogramSet& tomogramSet, int tomoIndex)
	{
		cancelAndJoinNoThrow();
		target_idx_ = tomoIndex;
		result_.reset();
		error_ = nullptr;
		active_ = true;

		worker_ = std::thread([this, &tomogramSet, tomoIndex]() {
			try
			{
				std::unique_ptr<Tomogram> loaded(new Tomogram(
					tomogramSet.loadTomogram(tomoIndex, true)));
				result_ = std::move(loaded);
			}
			catch (...)
			{
				error_ = std::current_exception();
			}
		});
	}

	std::unique_ptr<Tomogram> take()
	{
		if (worker_.joinable())
		{
			worker_.join();
		}
		active_ = false;
		target_idx_ = -1;
		if (error_)
		{
			std::exception_ptr e = error_;
			error_ = nullptr;
			result_.reset();
			std::rethrow_exception(e);
		}
		return std::move(result_);
	}

	void cancelAndJoinNoThrow()
	{
		if (worker_.joinable())
		{
			worker_.join();
		}
		active_ = false;
		target_idx_ = -1;
		result_.reset();
		error_ = nullptr;
	}

private:
	std::thread worker_;
	std::unique_ptr<Tomogram> result_;
	std::exception_ptr error_;
	bool active_ = false;
	int target_idx_ = -1;
};

} // anonymous namespace

BufferedImage<float> SubtomoProgram::extractRealSubtomograms(
        ParticleIndex part_id, MultidimArray<RFLOAT> &recTomo,
        const Tomogram& tomogram, const ParticleSet &particleSet,
        RFLOAT tomogram_angpix, BufferedImage<float> &ctfImage, BufferedImage<float> &projImage)
{
    const float sign = flip_value ? -1.f : 1.f;
    const RFLOAT tomogram_binning = tomogram_angpix / tomogram.optics.pixelSize;

    // Center the subtomo in a box that is as wide as the cropSize in Angstroms, but only fill the center sphere. Leave the rest at zero
    int cropSize_tomogram = ROUND(cropSize * binning * tomogram.optics.pixelSize / tomogram_angpix);
    if (cropSize_tomogram%2 != 0)
    {
        if ( (cropSize * binning * tomogram.optics.pixelSize / tomogram_angpix) - cropSize_tomogram >= 0. ) cropSize_tomogram++;
        else cropSize_tomogram--;
    }

    BufferedImage<float> doseWeights = tomogram.computeDoseWeight(cropSize_tomogram, tomogram_binning);
    return extractRealSubtomogramsWithDose(
            part_id, recTomo, tomogram, particleSet, tomogram_angpix, cropSize_tomogram,
            apply_offsets, sign, doseWeights, ctfImage, projImage);
}

void SubtomoProgram::processTomograms(
		const std::vector<int>& tomoIndices,
		const TomogramSet& tomogramSet,
		const ParticleSet& particleSet,
		const std::vector<std::vector<ParticleIndex>>& particles,
		const AberrationsCache& aberrationsCache,
		long int s02D,
		long int s2D,
		long int s3D,
		double relative_box_scale,
		int verbosity,
		BufferedImage<float>& sum_data,
		BufferedImage<float>& sum_weights )
{
	const int tc = tomoIndices.size();
	const int sh2D = s2D / 2 + 1;
	const int sh3D = s3D / 2 + 1;

	bool use_gpu = false;
	int gpu_mode = 0;
#ifdef _CUDA_ENABLED
	std::vector<double> sym_aberr_flat;
	std::vector<float> antisym_aberr_flat;
	int num_optics_groups = 0;

	if (do_gpu && !do_real_subtomo)
	{
		gpu_mode = relion_tomo::subtomoGpuMode();
		if (gpu_mode > 0)
		{
			const int dev = relion_tomo::selectTomoGpuDevice(
				gpu_ids, mpi_rank, mpi_size, "relion_tomo_subtomo", verbosity > 0);
			if (dev >= 0)
			{
				use_gpu = true;
			}
			else if (verbosity > 0)
			{
				Log::warn("relion_tomo_subtomo: no usable CUDA GPU found; falling back to CPU.");
			}
		}
		else if (verbosity > 0)
		{
			Log::print("relion_tomo_subtomo: GPU disabled via RELION_TOMO_SUBTOMO_GPU=0 (or RELION_STOCK_PARITY=1); running on CPU.");
		}
	}

	const int boundary_gpu = (boxSize - cropSize) / 2;
	const int out2D_gpu = static_cast<int>(s2D) - 2 * boundary_gpu;
	const bool bin_is_one_gpu = (binning == 1.0);
	const int sb_w_check = static_cast<int>(((s02D / 2) * 2) / binning + 0.5);
	const int sb_h_check = static_cast<int>(s02D / binning + 0.5);
	const bool geom_ok_gpu =
		(s2D > 0 && s3D > 0 && s02D >= s2D &&
		 (s2D % 2 == 0) && (s3D % 2 == 0) &&
		 boundary_gpu >= 0 && out2D_gpu > 0 &&
		 (bin_is_one_gpu ? (s02D == s2D) : (sb_w_check == s2D && sb_h_check == s2D)));

	if (use_gpu && !geom_ok_gpu)
	{
		if (verbosity > 0)
		{
			Log::warn("relion_tomo_subtomo: unsupported box/binning geometry for GPU path; falling back to CPU.");
		}
		use_gpu = false;
	}

	if (use_gpu)
	{
		num_optics_groups = particleSet.optTable.numberOfObjects();
		const size_t slice2d_elems = static_cast<size_t>(sh2D) * static_cast<size_t>(s2D);

		if (aberrationsCache.hasSymmetrical && num_optics_groups > 0
			&& static_cast<int>(aberrationsCache.symmetrical.size()) >= num_optics_groups)
		{
			sym_aberr_flat.resize(static_cast<size_t>(num_optics_groups) * slice2d_elems);
			for (int g = 0; g < num_optics_groups; g++)
			{
				std::memcpy(
					sym_aberr_flat.data() + static_cast<size_t>(g) * slice2d_elems,
					aberrationsCache.symmetrical[g].getData(),
					slice2d_elems * sizeof(double));
			}
		}

		if (aberrationsCache.hasAntisymmetrical && num_optics_groups > 0
			&& static_cast<int>(aberrationsCache.phaseShift.size()) >= num_optics_groups)
		{
			antisym_aberr_flat.resize(static_cast<size_t>(num_optics_groups) * slice2d_elems * 2ULL);
			for (int g = 0; g < num_optics_groups; g++)
			{
				const fComplex* ps = aberrationsCache.phaseShift[g].getData();
				float* dst = antisym_aberr_flat.data() + static_cast<size_t>(g) * slice2d_elems * 2ULL;
				for (size_t i = 0; i < slice2d_elems; i++)
				{
					dst[2 * i] = ps[i].real;
					dst[2 * i + 1] = ps[i].imag;
				}
			}
		}
	}
#else
	(void)gpu_mode;
	if (do_gpu && verbosity > 0)
	{
		Log::warn("relion_tomo_subtomo: compiled without CUDA support; ignoring --gpu and running on CPU.");
	}
#endif

	const bool use_async_prefetch = (tomoAsyncIoMode() > 0 && tc > 1);
	SubtomoTomogramPrefetcher prefetcher;

	for (int tt = 0; tt < tc; tt++)
	{
		const int t = tomoIndices[tt];

		const int pc = particles[t].size();
		if (pc == 0) continue;

		if (run_from_GUI && pipeline_control_check_abort_job())
		{
			prefetcher.cancelAndJoinNoThrow();
			if (run_from_MPI)
			{
				MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
				exit(RELION_EXIT_ABORTED);
			}
			else
			{
				exit(RELION_EXIT_ABORTED);
			}
		}

		if (verbosity > 0)
		{
			Log::beginSection("Tomogram " + ZIO::itoa(tt+1) + " / " + ZIO::itoa(tc));
			Log::print("Loading");
		}

		std::unique_ptr<Tomogram> tomogramPtr;
		if (prefetcher.matches(t))
		{
			tomogramPtr = prefetcher.take();
		}
		else
		{
			if (prefetcher.active()) prefetcher.cancelAndJoinNoThrow();
			tomogramPtr.reset(new Tomogram(tomogramSet.loadTomogram(t, true)));
		}
		Tomogram& tomogram = *tomogramPtr;

		// Overlap loading the next non-empty tomogram when system RAM has > 3x headroom
		if (use_async_prefetch)
		{
			int next_t = -1;
			for (int next_tt = tt + 1; next_tt < tc; next_tt++)
			{
				if (!particles[tomoIndices[next_tt]].empty())
				{
					next_t = tomoIndices[next_tt];
					break;
				}
			}
			if (next_t >= 0 && tomogram.stack.xdim > 0 && tomogram.stack.ydim > 0)
			{
				const size_t frame_bytes =
					static_cast<size_t>(tomogram.stack.xdim) * static_cast<size_t>(tomogram.stack.ydim) * sizeof(float);
				const int next_fc = std::max(1, tomogramSet.getFrameCount(next_t));
				if (frame_bytes > 0 &&
				    static_cast<size_t>(next_fc) <= (std::numeric_limits<size_t>::max() / 4ULL) / frame_bytes)
				{
					const size_t est_stack_bytes = frame_bytes * static_cast<size_t>(next_fc);
					if (queryAvailableSystemRamBytes() > 3ULL * est_stack_bytes)
					{
						prefetcher.start(tomogramSet, next_t);
					}
				}
			}
		}

        tomogram.validateParticleOptics(particles[t], particleSet);

        // If using the real_subtomo approach, then need to read in the reconstructed tomogram volume
        Image<RFLOAT> recTomo;
        RFLOAT tomogram_angpix, tomogram_binning;
        if (do_real_subtomo)
        {
            FileName fn_tomo, fn_tomo2="";
            if (tomogramSet.globalTable.containsLabel(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_FILE_NAME))
            {
                tomogramSet.globalTable.getValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_FILE_NAME, fn_tomo, t);
            }
            else if (tomogramSet.globalTable.containsLabel(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_HALF1_FILE_NAME))
            {
                tomogramSet.globalTable.getValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_HALF1_FILE_NAME, fn_tomo, t);
                tomogramSet.globalTable.getValue(EMDL_TOMO_RECONSTRUCTED_TOMOGRAM_HALF2_FILE_NAME, fn_tomo2, t);
            }
            else
                REPORT_ERROR("ERROR: cannot find rlnTomoReconstructedTomogram or rlnTomoReconstructedTomogramHalf1 in tomogram star file");

            tomogramSet.globalTable.getValue(EMDL_TOMO_TOMOGRAM_BINNING, tomogram_binning, t);
            recTomo.read(fn_tomo);
            if (fn_tomo2 != "")
            {
                Image<RFLOAT> recTomo2;
                recTomo2.read(fn_tomo2);
                recTomo() += recTomo2();
            }
            tomogram_angpix =  tomogram.optics.pixelSize * tomogram_binning;
        }

		const int fc = tomogram.frameCount;

		particleSet.checkTrajectoryLengths(particles[t], fc, "subtomo");

        BufferedImage<float> doseWeights = tomogram.computeDoseWeight(s2D, binning);
		BufferedImage<float> noiseWeights;

		if (do_whiten)
		{
			noiseWeights = tomogram.computeNoiseWeight(s2D, binning);
		}

		BufferedImage<int> xRanges = tomogram.findDoseXRanges(doseWeights, freqCutoffFract);

		const int inner_thread_num = 1;
		const int outer_thread_num = num_threads / inner_thread_num;

		// @TODO: define input and output pixel sizes!

		const double binnedPixelSize = tomogram.optics.pixelSize * binning;

#ifdef _CUDA_ENABLED
		bool ran_tomo_on_gpu = false;
		if (use_gpu && !do_real_subtomo)
		{
			struct ActivePartInfo
			{
				ParticleIndex part_id;
				std::string filenameRoot;
				std::string outData;
				std::vector<d3Vector> traj;
				std::vector<bool> isVisible;
				int n_vis = 0;
			};

			std::vector<ActivePartInfo> cand(pc);
			std::vector<char> keep(pc, 0);

			#pragma omp parallel for num_threads(outer_thread_num) schedule(dynamic, 16)
			for (int p = 0; p < pc; p++)
			{
				const ParticleIndex part_id = particles[t][p];
				const std::string filenameRoot = getOutputFilename(
					part_id, t, particleSet, tomogramSet);
				const std::string outData = do_stack2d
					? (filenameRoot + "_stack2d.mrcs")
					: (filenameRoot + "_data.mrc");

				if (only_do_unfinished && ZIO::fileExists(outData))
				{
					continue;
				}

				std::vector<d3Vector> traj = particleSet.getTrajectoryInPixels(
					part_id, fc, tomogram.centre, tomogram.optics.pixelSize, !apply_offsets);

				std::vector<bool> isVisible;
				if (!tomogram.getVisibilityMinFramesMaxDose(
						traj, binning * cropSize / 2.0, maxDose, min_frames, isVisible))
				{
					continue;
				}

				int n_vis = 0;
				for (int f = 0; f < fc; f++)
				{
					if (isVisible[f]) n_vis++;
				}
				if (n_vis <= 0) continue;

				cand[p].part_id = part_id;
				cand[p].filenameRoot = filenameRoot;
				cand[p].outData = outData;
				cand[p].traj = std::move(traj);
				cand[p].isVisible = std::move(isVisible);
				cand[p].n_vis = n_vis;
				keep[p] = 1;
			}

			std::vector<ActivePartInfo> active_parts;
			active_parts.reserve(pc);
			for (int p = 0; p < pc; p++)
			{
				if (keep[p])
				{
					active_parts.push_back(std::move(cand[p]));
				}
			}

			if (active_parts.empty())
			{
				ran_tomo_on_gpu = true;
				if (verbosity > 0)
				{
					Log::beginProgress("Extracting particles", 1);
					Log::updateProgress(1);
					Log::endProgress();
					Log::endSection();
				}
			}
			else
			{
				relion_tomo::SubtomoGpuConfig gcfg;
				gcfg.w0 = tomogram.stack.xdim;
				gcfg.h0 = tomogram.stack.ydim;
				gcfg.fc = fc;
				gcfg.s02D = static_cast<int>(s02D);
				gcfg.s2D = static_cast<int>(s2D);
				gcfg.s3D = static_cast<int>(s3D);
				gcfg.boundary = boundary_gpu;
				gcfg.out2D = out2D_gpu;
				gcfg.binning = binning;
				gcfg.binned_pixel_size = binnedPixelSize;
				gcfg.relative_box_scale = relative_box_scale;
				gcfg.sign = flip_value ? -1.f : 1.f;
				gcfg.do_stack2d = do_stack2d;
				gcfg.do_ctf = do_ctf;
				gcfg.do_whiten = do_whiten;
				gcfg.do_circle_precrop = do_circle_precrop;
				gcfg.do_circle_crop = do_circle_crop;
				gcfg.do_narrow_circle_crop = do_narrow_circle_crop;
				gcfg.do_gridding_precorrection = do_gridding_precorrection;
				gcfg.need_ctf_vol = (!do_stack2d) && (do_sum_all || write_combined || write_ctf || write_normalised || write_divided || do_cone_weight || gpu_mode == 2);
				gcfg.need_mult_vol = (!do_stack2d) && (write_combined || write_multiplicity || write_normalised || do_cone_weight || gpu_mode == 2);
				gcfg.num_optics_groups = num_optics_groups;
				gcfg.has_sym_aberr = !sym_aberr_flat.empty();
				gcfg.has_antisym_aberr = !antisym_aberr_flat.empty();

				relion_tomo::TomoSubtomoGpuRunner runner;
				std::string fallback_reason;
				const bool gpu_ready = runner.initTomogram(
					gcfg,
					tomogram.stack.getData(),
					do_ctf ? doseWeights.getData() : nullptr,
					do_whiten ? noiseWeights.getData() : nullptr,
					(!do_stack2d) ? xRanges.getData() : nullptr,
					!sym_aberr_flat.empty() ? sym_aberr_flat.data() : nullptr,
					!antisym_aberr_flat.empty() ? antisym_aberr_flat.data() : nullptr,
					static_cast<int>(active_parts.size()),
					fallback_reason);

				if (!gpu_ready)
				{
					if (verbosity > 0)
					{
						Log::warn("relion_tomo_subtomo GPU fallback to CPU for tomogram "
							+ tomogram.name + ": " + fallback_reason);
					}
				}
				else
				{
					ran_tomo_on_gpu = true;
					const int n_active = static_cast<int>(active_parts.size());
					if (verbosity > 0)
					{
						Log::beginProgress("Extracting particles", n_active);
					}

					const int max_B = runner.maxBatchParticles();
					const int max_S = runner.maxBatchSlices();
					std::mutex sum_mutex;
					SubtomoAsyncWriter writer(std::max(1, std::min(num_threads, 8)));

					std::vector<relion_tomo::SubtomoSliceParams> h_slices;
					h_slices.reserve(static_cast<size_t>(max_S));

					int idx = 0;
					int batch_id = 0;
					const size_t vol_rs_elems = static_cast<size_t>(s3D) * static_cast<size_t>(s3D) * static_cast<size_t>(s3D);
					const size_t vol_fs_elems = static_cast<size_t>(sh3D) * static_cast<size_t>(s3D) * static_cast<size_t>(s3D);
					const size_t out2d_elems = static_cast<size_t>(out2D_gpu) * static_cast<size_t>(out2D_gpu);

					while (idx < n_active)
					{
						const int slot = batch_id & 1;
						writer.waitSlot(slot);

						int b_end = idx;
						int num_slices = 0;
						std::vector<int> part_slice_off;
						part_slice_off.reserve(max_B);

						while (b_end < n_active && (b_end - idx) < max_B)
						{
							const int nv = active_parts[b_end].n_vis;
							if (b_end > idx && (num_slices + nv) > max_S)
							{
								break;
							}
							part_slice_off.push_back(num_slices);
							num_slices += nv;
							b_end++;
						}

						const int B_cur = b_end - idx;
						h_slices.resize(static_cast<size_t>(num_slices));

						std::vector<d3Matrix> cone_rot_mats;
						if (!do_stack2d && do_cone_weight)
						{
							cone_rot_mats.resize(B_cur);
						}

						// Precompute per-particle trajectories, centers, projCut, and CTF params on host
						#pragma omp parallel for num_threads(outer_thread_num) if(B_cur > 1)
						for (int b = 0; b < B_cur; b++)
						{
							const ActivePartInfo& ap = active_parts[idx + b];
							const int og = particleSet.getOpticsGroup(ap.part_id);
							const d3Vector pos = do_ctf
								? particleSet.getPosition(ap.part_id, tomogram.centre, apply_offsets)
								: d3Vector(0.0, 0.0, 0.0);

							d4Matrix A4;
							if (!do_stack2d)
							{
								const d3Matrix A = apply_orientations
									? particleSet.getMatrix3x3(ap.part_id)
									: particleSet.getSubtomogramMatrix(ap.part_id);
								A4 = d4Matrix(A);
								if (do_cone_weight)
								{
									cone_rot_mats[b] = particleSet.getMatrix3x3(ap.part_id);
								}
							}

							int out_s = part_slice_off[b];
							for (int f = 0; f < fc; f++)
							{
								if (!ap.isVisible[f]) continue;

								relion_tomo::SubtomoSliceParams sp;
								std::memset(&sp, 0, sizeof(sp));
								sp.part_idx = b;
								sp.frame_idx = f;
								sp.og = og;

								const d2Vector center = tomogram.projectPoint(ap.traj[f], f);
								const double isx = std::round(center.x) - static_cast<double>(s02D / 2);
								const double isy = std::round(center.y) - static_cast<double>(s02D / 2);
								sp.origin_x = static_cast<int>(isx);
								sp.origin_y = static_cast<int>(isy);

								const double pos_x = (center.x - isx) / binning;
								const double pos_y = (center.y - isy) / binning;
								const double tx = pos_x - static_cast<double>(s2D / 2);
								const double ty = pos_y - static_cast<double>(s2D / 2);
								sp.mx = 2.0 * PI * tx / static_cast<double>(s2D);
								sp.my = 2.0 * PI * ty / static_cast<double>(s2D);

								if (do_ctf)
								{
									const CTF ctf = tomogram.getCtf(f, pos);
									sp.K1 = ctf.getK1();
									sp.K2 = ctf.getK2();
									sp.K3 = ctf.getK3();
									sp.K4 = ctf.getK4();
									sp.K5 = ctf.getK5();
									sp.Axx = ctf.getAxx();
									sp.Axy = ctf.getAxy();
									sp.Ayy = ctf.getAyy();
									sp.scale = ctf.scale;
									sp.dose = ctf.dose;
									bool hasMag = false;
									RFLOAT m00 = 1.0, m01 = 0.0, m10 = 0.0, m11 = 1.0;
									ctf.getMagMatrixCoeffs(hasMag, m00, m01, m10, m11);
									sp.has_mag = hasMag ? 1 : 0;
									sp.m00 = m00;
									sp.m01 = m01;
									sp.m10 = m10;
									sp.m11 = m11;
								}

								if (!do_stack2d)
								{
									d4Matrix projCut = tomogram.projectionMatrices[f];
									projCut(0, 3) += s2D / 2 - center.x;
									projCut(1, 3) += s2D / 2 - center.y;
									const d4Matrix P = (projCut * A4) * relative_box_scale;
									const d3Vector u(P(0, 0), P(0, 1), P(0, 2));
									const d3Vector v(P(1, 0), P(1, 1), P(1, 2));
									sp.ux = u.x; sp.uy = u.y; sp.uz = u.z;
									sp.vx = v.x; sp.vy = v.y; sp.vz = v.z;
									sp.proj_scale = u.length() * v.length();
								}

								h_slices[static_cast<size_t>(out_s)] = sp;
								out_s++;
							}
						}

						// Launch GPU kernels and D2H into pinned staging buffer `slot`
						runner.runBatch(slot, B_cur, h_slices.data(), num_slices);

						// Live self-check (RELION_TOMO_SUBTOMO_GPU=2) on first 2 active particles per tomogram
						if (gpu_mode == 2)
						{
							for (int b = 0; b < B_cur; b++)
							{
								const int global_active_idx = idx + b;
								if (global_active_idx >= 2) break;

								const ActivePartInfo& ap = active_parts[global_active_idx];
								CpuSubtomoRefResult ref = computeCpuReferenceParticle(
									ap.part_id, tomogram, particleSet, aberrationsCache,
									doseWeights, noiseWeights, xRanges,
									ap.traj, ap.isVisible,
									s02D, s2D, s3D, boxSize, cropSize,
									binning, binnedPixelSize, relative_box_scale,
									flip_value, do_ctf, do_stack2d, do_whiten,
									do_circle_precrop, do_circle_crop, do_narrow_circle_crop,
									do_gridding_precorrection, apply_offsets, apply_orientations);

								const double tol = 1e-4;
								if (do_stack2d)
								{
									const float* gpu_ptr = runner.hostStack2dPtr(slot)
										+ static_cast<size_t>(part_slice_off[b]) * out2d_elems;
									const RawImage<float> gpu_view(
										out2D_gpu, out2D_gpu, ap.n_vis, const_cast<float*>(gpu_ptr));
									double rel = 0.0, mabs = 0.0, mref = 0.0;
									if (!verifyGpuVsCpuImage(gpu_view, ref.stack2d, tol, rel, mabs, mref))
									{
										writer.waitAllNoThrow();
										runner.release();
										REPORT_ERROR_STR(
											"RELION_TOMO_SUBTOMO_GPU=2 self-check FAILED (stack2d, tomo="
											<< tomogram.name << ", part_idx=" << global_active_idx
											<< ", max_rel_err=" << rel << ", max_abs=" << mabs
											<< ", max_ref=" << mref << ", tol=" << tol << ")");
									}
									if (verbosity > 0)
									{
										std::cout << " [RELION_TOMO_SUBTOMO_GPU=2] PASS stack2d tomo=" << tomogram.name
										          << " part=" << global_active_idx
										          << " max_rel_err=" << rel << std::endl;
									}
								}
								else
								{
									const float* gd = runner.hostVolDataPtr(slot) + static_cast<size_t>(b) * vol_rs_elems;
									const float* gc = runner.hostVolCtfPtr(slot) + static_cast<size_t>(b) * vol_fs_elems;
									const float* gm = runner.hostVolMultPtr(slot) + static_cast<size_t>(b) * vol_fs_elems;
									const RawImage<float> v_data(s3D, s3D, s3D, const_cast<float*>(gd));
									const RawImage<float> v_ctf(sh3D, s3D, s3D, const_cast<float*>(gc));
									const RawImage<float> v_mult(sh3D, s3D, s3D, const_cast<float*>(gm));

									double rel_d = 0.0, abs_d = 0.0, ref_d = 0.0;
									double rel_c = 0.0, abs_c = 0.0, ref_c = 0.0;
									double rel_m = 0.0, abs_m = 0.0, ref_m = 0.0;
									const bool ok_d = verifyGpuVsCpuImage(v_data, ref.dataImgRS, tol, rel_d, abs_d, ref_d);
									const bool ok_c = verifyGpuVsCpuImage(v_ctf, ref.ctfImgFS, tol, rel_c, abs_c, ref_c);
									const bool ok_m = verifyGpuVsCpuImage(v_mult, ref.multiImageFS, tol, rel_m, abs_m, ref_m);

									if (!ok_d || !ok_c || !ok_m)
									{
										writer.waitAllNoThrow();
										runner.release();
										REPORT_ERROR_STR(
											"RELION_TOMO_SUBTOMO_GPU=2 self-check FAILED (3D, tomo="
											<< tomogram.name << ", part_idx=" << global_active_idx
											<< ", rel_data=" << rel_d << ", rel_ctf=" << rel_c
											<< ", rel_mult=" << rel_m << ", tol=" << tol << ")");
									}
									if (verbosity > 0)
									{
										std::cout << " [RELION_TOMO_SUBTOMO_GPU=2] PASS 3D tomo=" << tomogram.name
										          << " part=" << global_active_idx
										          << " rel_data=" << rel_d << " rel_ctf=" << rel_c
										          << " rel_mult=" << rel_m << std::endl;
									}
								}
							}
						}

						// Dispatch async multi-threaded writes for batch `k` while GPU moves to batch `k+1`
						std::vector<std::function<void()>> write_tasks;
						write_tasks.reserve(B_cur);

						if (do_stack2d)
						{
							const float* slot_base = runner.hostStack2dPtr(slot);
							for (int b = 0; b < B_cur; b++)
							{
								const std::string outData = active_parts[idx + b].outData;
								const int n_vis = active_parts[idx + b].n_vis;
								const float* part_ptr = slot_base + static_cast<size_t>(part_slice_off[b]) * out2d_elems;
								const double px_size = binnedPixelSize;
								const bool f16 = write_float16;
								const int out_w = out2D_gpu;

								write_tasks.emplace_back([part_ptr, out_w, n_vis, outData, px_size, f16]() {
									const RawImage<float> img_view(out_w, out_w, n_vis, const_cast<float*>(part_ptr));
									img_view.write(outData, px_size, f16);
								});
							}
						}
						else
						{
							const float* data_base = runner.hostVolDataPtr(slot);
							const float* ctf_base = runner.hostVolCtfPtr(slot);
							const float* mult_base = runner.hostVolMultPtr(slot);

							for (int b = 0; b < B_cur; b++)
							{
								const std::string filenameRoot = active_parts[idx + b].filenameRoot;
								const std::string outData = active_parts[idx + b].outData;
								const std::string outWeight = filenameRoot + "_weights.mrc";
								const std::string outCTF = filenameRoot + "_CTF2.mrc";
								const std::string outDiv = filenameRoot + "_div.mrc";
								const std::string outMulti = filenameRoot + "_multi.mrc";
								const std::string outNrm = filenameRoot + "_data_nrm.mrc";
								const std::string outWeightNrm = filenameRoot + "_CTF2_nrm.mrc";

								const float* d_ptr = data_base + static_cast<size_t>(b) * vol_rs_elems;
								const float* c_ptr = ctf_base ? (ctf_base + static_cast<size_t>(b) * vol_fs_elems) : nullptr;
								const float* m_ptr = mult_base ? (mult_base + static_cast<size_t>(b) * vol_fs_elems) : nullptr;
								const d3Matrix R_cone = do_cone_weight ? cone_rot_mats[b] : d3Matrix();

								write_tasks.emplace_back([this, s3D, sh3D, vol_rs_elems, vol_fs_elems,
									binnedPixelSize, inner_thread_num, d_ptr, c_ptr, m_ptr, R_cone,
									outData, outWeight, outCTF, outDiv, outMulti, outNrm, outWeightNrm,
									&sum_mutex, &sum_data, &sum_weights]() {
									BufferedImage<float> dataImgRS(s3D, s3D, s3D);
									std::memcpy(dataImgRS.getData(), d_ptr, vol_rs_elems * sizeof(float));

									BufferedImage<float> ctfImgFS;
									if (c_ptr)
									{
										ctfImgFS.resize(sh3D, s3D, s3D);
										std::memcpy(ctfImgFS.getData(), c_ptr, vol_fs_elems * sizeof(float));
									}

									BufferedImage<float> multiImageFS;
									if (m_ptr)
									{
										multiImageFS.resize(sh3D, s3D, s3D);
										std::memcpy(multiImageFS.getData(), m_ptr, vol_fs_elems * sizeof(float));
									}

									if (do_cone_weight)
									{
										BufferedImage<fComplex> dataImgFS(sh3D, s3D, s3D);
										FFT::FourierTransform(dataImgRS, dataImgFS);

										for (int z = 0; z < s3D; z++)
										for (int y = 0; y < s3D; y++)
										for (int x = 0; x < sh3D; x++)
										{
											const d3Vector p0(
												x,
												y < s3D / 2 ? y : y - s3D,
												z < s3D / 2 ? z : z - s3D);
											const d3Vector p = R_cone * p0;
											const double rho = sqrt(p.x * p.x + p.y * p.y);
											const double tv = rho / (std::abs(p.z) * cone_slope + cone_sig0);
											const double m = 1.0 - exp(-0.5 * tv * tv);

											dataImgFS(x, y, z) *= m;
											ctfImgFS(x, y, z) *= m;
											multiImageFS(x, y, z) *= m;
										}

										FFT::inverseFourierTransform(dataImgFS, dataImgRS);
									}

									if (do_sum_all)
									{
										std::lock_guard<std::mutex> lk(sum_mutex);
										sum_data += dataImgRS;
										sum_weights += ctfImgFS;
									}

									if (do_not_write_any) return;

									dataImgRS.write(outData, binnedPixelSize, write_float16);

									if (write_combined)
									{
										BufferedImage<float> ctfAndMultiplicity(sh3D, s3D, 2 * s3D);
										ctfAndMultiplicity.getSlabRef(0, s3D).copyFrom(ctfImgFS);
										ctfAndMultiplicity.getSlabRef(s3D, s3D).copyFrom(multiImageFS);
										ctfAndMultiplicity.write(outWeight, 1.0 / binnedPixelSize, write_float16);
									}

									if (write_ctf)
									{
										Centering::fftwHalfToHumanFull(ctfImgFS).write(outCTF, 1.0 / binnedPixelSize, write_float16);
									}

									if (write_multiplicity)
									{
										Centering::fftwHalfToHumanFull(multiImageFS).write(outMulti, 1.0 / binnedPixelSize, write_float16);
									}

									if (write_normalised)
									{
										BufferedImage<float> ctfImgFSnrm = ctfImgFS;
										BufferedImage<fComplex> dataImgCorrFS;
										BufferedImage<float> dataImgDivRS(s3D, s3D, s3D);

										FFT::FourierTransform(dataImgRS, dataImgCorrFS, FFT::Both);

										for (long int i = 0; i < ctfImgFSnrm.getSize(); i++)
										{
											const float n = multiImageFS[i];
											ctfImgFSnrm[i] = n > 0.f ? ctfImgFS[i] / n : 0.f;
											dataImgCorrFS[i] = n > 0.f ? dataImgCorrFS[i] / n : fComplex(0.f, 0.f);
										}

										FFT::inverseFourierTransform(dataImgCorrFS, dataImgDivRS, FFT::Both);

										dataImgDivRS.write(outNrm, binnedPixelSize, write_float16);
										Centering::fftwHalfToHumanFull(ctfImgFSnrm).write(
											outWeightNrm, 1.0 / binnedPixelSize, write_float16);
									}

									if (write_divided)
									{
										BufferedImage<float> dataImgDivRS(s3D, s3D, s3D);
										dataImgDivRS.fill(0.0f);
										if (SNR > 0.0)
										{
											Reconstruction::ctfCorrect3D_Wiener(
												dataImgRS, ctfImgFS, dataImgDivRS,
												1.0 / SNR, inner_thread_num);
										}
										else
										{
											Reconstruction::ctfCorrect3D_heuristic(
												dataImgRS, ctfImgFS, dataImgDivRS,
												0.001, inner_thread_num);
										}

										Reconstruction::taper(dataImgDivRS, taper, do_center, inner_thread_num);
										dataImgDivRS.write(outDiv, binnedPixelSize, write_float16);
									}
								});
							}
						}

						writer.submitBatch(slot, std::move(write_tasks));

						idx = b_end;
						batch_id++;
						if (verbosity > 0)
						{
							Log::updateProgress(idx);
						}
					}

					writer.waitAll();
					runner.release();
					relion_tomo::checkPendingSelfCheckError();

					if (verbosity > 0)
					{
						Log::endProgress();
						Log::endSection();
					}
				}
			}
		}

		if (ran_tomo_on_gpu)
		{
			continue;
		}
#endif // _CUDA_ENABLED

 		if (verbosity > 0)
		{
            Log::beginProgress(
				"Extracting particles",
				(int)ceil(pc/(double)outer_thread_num));
		}

		omp_lock_t writelock;
		if (do_sum_all) omp_init_lock(&writelock);

        BufferedImage<float> proj2d;
        BufferedImage<float> realDoseWeights;
        int cropSize_tomogram = 0;
        std::string outProj;
        if (do_real_subtomo)
        {
            cropSize_tomogram = ROUND(cropSize * binning * tomogram.optics.pixelSize / tomogram_angpix);
            if (cropSize_tomogram%2 != 0)
            {
                if ( (cropSize * binning * tomogram.optics.pixelSize / tomogram_angpix) - cropSize_tomogram >= 0. ) cropSize_tomogram++;
                else cropSize_tomogram--;
            }
            proj2d.resize(cropSize_tomogram, cropSize_tomogram, pc);
            realDoseWeights = tomogram.computeDoseWeight(cropSize_tomogram, tomogram_binning);
            outProj = outDir + "Subtomograms/" + tomogram.name + "/proj2d.mrcs";
        }

		#pragma omp parallel for num_threads(outer_thread_num)
		for (int p = 0; p < pc; p++) {
            const int th = omp_get_thread_num();

            if (verbosity > 0 && th == 0) {
                Log::updateProgress(p);
            }

            const ParticleIndex part_id = particles[t][p];

            const std::string filenameRoot = getOutputFilename(
                    part_id, t, particleSet, tomogramSet);

            std::string outCtf;
            std::string outData = (do_stack2d) ? filenameRoot + "_stack2d.mrcs" : filenameRoot + "_data.mrc";
            if (do_real_subtomo)
            {
                outData = filenameRoot + "_subtomo.mrc";
                outCtf = filenameRoot + "_ctf.mrc";
            }
            std::string outWeight = (do_stack2d) ? "" : filenameRoot + "_weights.mrc";
            std::string outCTF = filenameRoot + "_CTF2.mrc";
            std::string outDiv = filenameRoot + "_div.mrc";
            std::string outMulti = filenameRoot + "_multi.mrc";
            std::string outNrm = filenameRoot + "_data_nrm.mrc";
            std::string outWeightNrm = filenameRoot + "_CTF2_nrm.mrc";

            if (only_do_unfinished && ZIO::fileExists(outData)) {
                continue;
            }

            const std::vector<d3Vector> traj = particleSet.getTrajectoryInPixels(
                    part_id, fc, tomogram.centre, tomogram.optics.pixelSize, !apply_offsets);

            std::vector<bool> isVisible;
            if (!tomogram.getVisibilityMinFramesMaxDose(traj, binning * cropSize / 2.0, maxDose, min_frames, isVisible))
                continue;

            if (do_real_subtomo)
            {
                // This will extract the true subtomograms and calculate their FTs in the directions of the tilt series
                BufferedImage<float> ctfImage, projImage;
                const float sign = flip_value ? -1.f : 1.f;
                BufferedImage<float> subtomo = extractRealSubtomogramsWithDose(
                        part_id, recTomo(), tomogram, particleSet, tomogram_angpix, cropSize_tomogram,
                        apply_offsets, sign, realDoseWeights, ctfImage, projImage);

                subtomo.write(outData, tomogram_angpix, write_float16);
                ctfImage.write(outCtf, tomogram_angpix, write_float16);
                NewStackHelper::insertSliceZ(projImage, proj2d, p);
            }
            else
            {
                std::vector<d4Matrix> projCut(fc);
                std::vector<d4Matrix> projPart;
                if (!do_stack2d) projPart.resize(fc);

                BufferedImage<fComplex> particleStack(sh2D, s2D, fc);
                BufferedImage<float> weightStack;
                if (!do_stack2d) weightStack = BufferedImage<float>(sh2D, s2D, fc);

                TomoExtraction::extractAt3D_Fourier(
                        tomogram.stack, s02D, binning, tomogram, traj, isVisible,
                        particleStack, projCut, inner_thread_num, do_circle_precrop);

                if (!do_ctf && !do_stack2d) weightStack.fill(1.f);

                const int og = particleSet.getOpticsGroup(part_id);

                const BufferedImage<double> *gammaOffset =
                        aberrationsCache.hasSymmetrical ? &aberrationsCache.symmetrical[og] : 0;

                const float sign = flip_value ? -1.f : 1.f;
                const d3Vector pos = do_ctf ? particleSet.getPosition(part_id, tomogram.centre, apply_offsets) : d3Vector(0.0, 0.0, 0.0);
                d4Matrix A4;
                if (!do_stack2d)
                {
                    d3Matrix A = apply_orientations ? particleSet.getMatrix3x3(part_id)
                                                    : particleSet.getSubtomogramMatrix(part_id);
                    A4 = d4Matrix(A);
                }

                for (int f = 0; f < fc; f++)
                {
                    if (!isVisible[f]) continue;

                    if (!do_stack2d)
                    {
                        projPart[f] = projCut[f] * A4;
                    }

                    if (do_ctf)
                    {
                        CTF ctf = tomogram.getCtf(f, pos);
                        BufferedImage<float> ctfImg(sh2D, s2D);
                        ctf.draw(s2D, s2D, binnedPixelSize, gammaOffset, &ctfImg(0, 0, 0));

                        // Apply doseWeigths until Nyquist frequency! Otherwise, convolution artefacts when do_circle_crop invFFT/FFT below
                        if (do_stack2d)
                        {
                            for (int y = 0; y < s2D; y++)
                            {
                                for (int x = 0; x < sh2D; x++)
                                {
                                    const double c = ctfImg(x, y) * doseWeights(x, y, f);
                                    particleStack(x, y, f) *= sign * c;
                                }
                            }
                        }
                        else
                        {
                            for (int y = 0; y < s2D; y++)
                            {
                                for (int x = 0; x < sh2D; x++)
                                {
                                    const double c = ctfImg(x, y) * doseWeights(x, y, f);
                                    particleStack(x, y, f) *= sign * c;
                                    weightStack(x, y, f) = c * c;
                                }
                            }
                        }
                    } // end if do_ctf
                } // end for f

                // If we're not doing CTF premultiplication, we may still want to invert the contrast
                if (!do_ctf) particleStack *= sign;

                aberrationsCache.correctObservations(particleStack, og);

                if (do_whiten)
                {
                    particleStack *= noiseWeights;
                    if (!do_stack2d) weightStack *= noiseWeights;
                }

                // Make sure output greyscale of 2D stacks does not depend on binning
                if (do_stack2d) particleStack/= (float)binning;

                const int boundary = (boxSize - cropSize) / 2;

                BufferedImage<float> particlesRS;
                if (do_gridding_precorrection || do_circle_crop || do_stack2d)
                {

                    particlesRS = NewStackHelper::inverseFourierTransformStack(particleStack);

                }

                if (do_circle_crop)
                {
                    const double crop_boundary = do_narrow_circle_crop ? boundary : 0.0;
                    TomoExtraction::cropCircle(particlesRS, crop_boundary, 5, inner_thread_num);
                }

                if (do_gridding_precorrection)
                {
                    TomoExtraction::griddingPreCorrect(particlesRS, boundary, inner_thread_num);
                }

                if (do_stack2d)
                {

                    BufferedImage<float> cropParticlesRS = Padding::unpadCenter2D_full(particlesRS, boundary);
                    BufferedImage<float> cropParticlesRS2 = NewStackHelper::getVisibleSlices(cropParticlesRS, isVisible);
                    cropParticlesRS2.write(outData, binnedPixelSize, write_float16);

                }
                else
                {

                    if (do_gridding_precorrection || do_circle_crop)
                    {
                        particleStack = NewStackHelper::FourierTransformStack(particlesRS);
                    }

                    // Write 3D subtomograms
                    BufferedImage<fComplex> dataImgFS(sh3D, s3D, s3D);
                    dataImgFS.fill(fComplex(0.0, 0.0));

                    BufferedImage<float> ctfImgFS(sh3D, s3D, s3D),
                            dataImgRS(s3D, s3D, s3D), dataImgDivRS(s3D, s3D, s3D),
                            multiImageFS(sh3D, s3D, s3D);

                    ctfImgFS.fill(0.0);
                    dataImgRS.fill(0.0);
                    dataImgDivRS.fill(0.0);

                    for (int f = 0; f < fc; f++)
                    {
                        if (isVisible[f])
                        {
                            FourierBackprojection::backprojectSlice_forward_with_multiplicity(
                                    &xRanges(0, f),
                                    particleStack.getSliceRef(f),
                                    weightStack.getSliceRef(f),
                                    projPart[f] * relative_box_scale,
                                    dataImgFS,
                                    ctfImgFS,
                                    multiImageFS);
                        }
                    }

                    Centering::shiftInSitu(dataImgFS);

                    // correct FT scale after the implicit cropping:
                    float normfft = (float) s2D / ((float) s3D * sqrt((float)(binning)) );
                    if (fabs(normfft - 1.) > 0.0001)
                        dataImgFS *= normfft;

                    FFT::inverseFourierTransform(dataImgFS, dataImgRS, FFT::Both);

                    if (do_cone_weight) {
                        FFT::FourierTransform(dataImgRS, dataImgFS);

                        d3Matrix R = particleSet.getMatrix3x3(part_id);

                        for (int z = 0; z < s3D; z++)
                            for (int y = 0; y < s3D; y++)
                                for (int x = 0; x < sh3D; x++) {
                                    const d3Vector p0(
                                            x,
                                            y < s3D / 2 ? y : y - s3D,
                                            z < s3D / 2 ? z : z - s3D);

                                    const d3Vector p = R * p0;

                                    const double rho = sqrt(p.x * p.x + p.y * p.y);
                                    const double t = rho / (std::abs(p.z) * cone_slope + cone_sig0);

                                    const double m = 1.0 - exp(-0.5 * t * t);

                                    dataImgFS(x, y, z) *= m;
                                    ctfImgFS(x, y, z) *= m;
                                    multiImageFS(x, y, z) *= m; // apply to both multiplicity and weight?
                                }

                        FFT::inverseFourierTransform(dataImgFS, dataImgRS);
                    }

                    // What if we didn't? The 2D image is already tapered.
                    //Reconstruction::taper(dataImgRS, taper, do_center, inner_thread_num);

                    if (do_sum_all) {
                        omp_set_lock(&writelock);

                        sum_data += dataImgRS;
                        sum_weights += ctfImgFS;

                        omp_unset_lock(&writelock);
                    }

                    if (do_not_write_any) continue;


                    dataImgRS.write(outData, binnedPixelSize, write_float16);

                    if (write_combined) {
                        BufferedImage<float> ctfAndMultiplicity(sh3D, s3D, 2 * s3D);
                        ctfAndMultiplicity.getSlabRef(0, s3D).copyFrom(ctfImgFS);
                        ctfAndMultiplicity.getSlabRef(s3D, s3D).copyFrom(multiImageFS);

                        ctfAndMultiplicity.write(outWeight, 1.0 / binnedPixelSize, write_float16);
                    }

                    if (write_ctf) {
                        Centering::fftwHalfToHumanFull(ctfImgFS).write(outCTF, 1.0 / binnedPixelSize, write_float16);
                    }

                    if (write_multiplicity) {
                        Centering::fftwHalfToHumanFull(multiImageFS).write(outMulti, 1.0 / binnedPixelSize, write_float16);
                    }

                    if (write_normalised) {
                        BufferedImage<float> ctfImgFSnrm = ctfImgFS;
                        BufferedImage<fComplex> dataImgCorrFS;

                        FFT::FourierTransform(dataImgRS, dataImgCorrFS, FFT::Both);

                        for (long int i = 0; i < ctfImgFSnrm.getSize(); i++) {
                            const float n = multiImageFS[i];
                            ctfImgFSnrm[i] = n > 0.f ? ctfImgFS[i] / n : 0.f;
                            dataImgCorrFS[i] = n > 0.f ? dataImgCorrFS[i] / n : fComplex(0.f, 0.f);
                        }

                        FFT::inverseFourierTransform(dataImgCorrFS, dataImgDivRS, FFT::Both);

                        dataImgDivRS.write(outNrm, binnedPixelSize, write_float16);
                        Centering::fftwHalfToHumanFull(ctfImgFSnrm).write(outWeightNrm, 1.0 / binnedPixelSize,
                                                                          write_float16);
                    }

                    if (write_divided) {
                        if (SNR > 0.0) {
                            Reconstruction::ctfCorrect3D_Wiener(
                                    dataImgRS, ctfImgFS, dataImgDivRS,
                                    1.0 / SNR, inner_thread_num);
                        } else {
                            Reconstruction::ctfCorrect3D_heuristic(
                                    dataImgRS, ctfImgFS, dataImgDivRS,
                                    0.001, inner_thread_num);
                        }

                        Reconstruction::taper(dataImgDivRS, taper, do_center, inner_thread_num);
                        dataImgDivRS.write(outDiv, binnedPixelSize, write_float16);
                    }
                } // end if do_stack2d
            } // end if do_real_subtomo
        } // end loop particles p

        relion_tomo::checkPendingSelfCheckError();

        if (do_real_subtomo) proj2d.write(outProj, tomogram_angpix, write_float16);

        if (verbosity > 0)
		{
			Log::endProgress();
			Log::endSection(); // tomogram
		}
	}

	prefetcher.cancelAndJoinNoThrow();
}

BufferedImage<float> SubtomoProgram::cropAndTaper(const BufferedImage<float>& imgFS, int boundary, int num_threads) const
{
	BufferedImage<fComplex> ctfImgFS_complex = FFT::toComplex(imgFS);
	
	BufferedImage<float> ctfImgRS;
	FFT::inverseFourierTransform(ctfImgFS_complex, ctfImgRS);
	
	ctfImgRS = Centering::fftwFullToHumanFull(ctfImgRS);
	ctfImgRS = Padding::unpadCenter3D_full(ctfImgRS, boundary);

    Reconstruction::GaussEnvelope(ctfImgRS, env_sigma, do_center, num_threads);
	Reconstruction::taper(ctfImgRS, taper, do_center, num_threads);
	
	BufferedImage<float> ctfImgRS_cent = Centering::humanFullToFftwFull(ctfImgRS);
	
	FFT::FourierTransform(ctfImgRS_cent, ctfImgFS_complex);
	
	return FFT::toReal(ctfImgFS_complex);
}
