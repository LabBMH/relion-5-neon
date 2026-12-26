/***************************************************************************
 *
 * Author: "Sjors H.W. Scheres"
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

// LIMITATIONS:
//  This program ignores (anisotropic) magnification and antisymmetric aberrations!

#include <src/projector.h>
#include <src/backprojector.h>
#include <src/fftw.h>
#include <src/args.h>
#include <src/ctf.h>
#include <src/strings.h>
#include <src/funcs.h>
#include <src/memory.h>
#include <src/euler.h>
#include <src/time.h>
#include <src/metadata_table.h>
#include <src/exp_model.h>
#include <src/healpix_sampling.h>
#include <src/jaz/single_particle/obs_model.h>
#include <src/fftw_plan_cache.h>
#include <src/mrcs_reader.h>
#include <src/mrcs_writer.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <exception>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace
{

struct ProjThreadWork
{
	Matrix2D<RFLOAT> A3D;
	MultidimArray<Complex> F2D;
	MultidimArray<RFLOAT> Fctf;
	MultidimArray<RFLOAT> img;
	MultidimArray<RFLOAT> sim_img;
#ifdef RELION_SINGLE_PRECISION
	relion_fftw::AlignedBuffer<fftwf_complex> cbuf;
	relion_fftw::AlignedBuffer<float> rbuf;
#else
	relion_fftw::AlignedBuffer<fftw_complex> cbuf;
	relion_fftw::AlignedBuffer<double> rbuf;
#endif
};

inline void inverseFft2dAligned(
	const MultidimArray<Complex> &F2D,
	MultidimArray<RFLOAT> &img,
	int ny, int nx,
#ifdef RELION_SINGLE_PRECISION
	fftwf_plan plan_c2r,
	relion_fftw::AlignedBuffer<fftwf_complex> &cbuf,
	relion_fftw::AlignedBuffer<float> &rbuf
#else
	fftw_plan plan_c2r,
	relion_fftw::AlignedBuffer<fftw_complex> &cbuf,
	relion_fftw::AlignedBuffer<double> &rbuf
#endif
)
{
	static_assert(sizeof(Complex) == 2 * sizeof(RFLOAT), "Complex layout mismatch");
	const size_t ncomp = static_cast<size_t>(ny) * static_cast<size_t>(nx / 2 + 1);
	const size_t nreal = static_cast<size_t>(ny) * static_cast<size_t>(nx);
	cbuf.ensure(ncomp);
	rbuf.ensure(nreal);
	std::memcpy(cbuf.data(), MULTIDIM_ARRAY(F2D), ncomp * sizeof(Complex));
#ifdef RELION_SINGLE_PRECISION
	fftwf_execute_dft_c2r(plan_c2r, cbuf.data(), rbuf.data());
#else
	fftw_execute_dft_c2r(plan_c2r, cbuf.data(), rbuf.data());
#endif
	if (YSIZE(img) != ny || XSIZE(img) != nx || ZSIZE(img) != 1 || NSIZE(img) != 1)
		img.resizeNoCp(1, 1, ny, nx);
	std::memcpy(MULTIDIM_ARRAY(img), rbuf.data(), nreal * sizeof(RFLOAT));
}

inline void encodeSliceFromRfloat(
	const RFLOAT *src, size_t npix, bool write_float16,
	uint8_t *dst, relion_io::MrcsBufferedStackWriter::SliceStats &st)
{
#ifdef RELION_SINGLE_PRECISION
	st = relion_io::MrcsBufferedStackWriter::computeSliceStatsFP32(src, npix);
	if (write_float16)
	{
		float16 *out16 = reinterpret_cast<float16 *>(dst);
		convertFloatToHalf(src, out16, npix);
	}
	else
	{
		std::memcpy(dst, src, npix * sizeof(float));
	}
#else
	st = relion_io::MrcsBufferedStackWriter::computeSliceStatsFP64(src, npix);
	if (write_float16)
	{
		float16 *out16 = reinterpret_cast<float16 *>(dst);
		convertDoubleToHalf(src, out16, npix);
	}
	else
	{
		float *out32 = reinterpret_cast<float *>(dst);
		for (size_t i = 0; i < npix; i++)
			out32[i] = static_cast<float>(src[i]);
	}
#endif
}

} // anonymous namespace

class project_parameters
{
public:

	FileName fn_map, fn_ang, fn_out, fn_img, fn_model, fn_sym, fn_mask, fn_ang_simulate;
	RFLOAT rot, tilt, psi, xoff, yoff, zoff, angpix, maxres, stddev_white_noise, particle_diameter, ana_prob_range, ana_prob_step, sigma_offset;
	int padding_factor;
	int r_max, r_min_nn, interpolator, nr_uniform, nr_threads;
	bool do_only_one, do_ctf, do_ctf2, ctf_phase_flipped, do_ctf_intact_1st_peak, do_timing, do_add_noise, do_subtract_exp, do_overwrite_exp, do_ignore_particle_name, do_3d_rot, write_float16;
	bool do_simulate;
	RFLOAT simulate_SNR;
	// I/O Parser
	IOParser parser;
	ObservationModel obsModel;

	void usage()
	{
		parser.writeUsage(std::cerr);
	}

	void read(int argc, char **argv)
	{
		parser.setCommandLine(argc, argv);

		int general_section = parser.addSection("Options");
		fn_map = parser.getOption("--i", "Input map to be projected");
		fn_out = parser.getOption("--o", "Rootname for output projections", "proj");
		write_float16  = parser.checkOption("--float16", "Write in half-precision 16 bit floating point numbers (MRC mode 12), instead of 32 bit (MRC mode 0).");
		do_ctf = parser.checkOption("--ctf", "Apply CTF to reference projections");
		ctf_phase_flipped = parser.checkOption("--ctf_phase_flip", "Flip phases of the CTF in the output projections");
		do_ctf_intact_1st_peak = parser.checkOption("--ctf_intact_first_peak", "Ignore CTFs until their first peak?");
		angpix = textToFloat(parser.getOption("--angpix", "Pixel size (in Angstroms)", "-1"));
		fn_mask = parser.getOption("--mask", "Mask that will be applied to the input map prior to making projections", "");
		fn_ang = parser.getOption("--ang", "Particle STAR file with orientations and CTF for multiple projections (if None, assume single projection)", "None");
		nr_uniform = textToInteger(parser.getOption("--nr_uniform", " OR get this many random samples from a uniform angular distribution", "-1"));
		sigma_offset = textToFloat(parser.getOption("--sigma_offset", "Apply Gaussian errors (A) with this stddev to the XY-offsets", "0"));
		rot = textToFloat(parser.getOption("--rot", "First Euler angle (for a single projection)", "0"));
		tilt = textToFloat(parser.getOption("--tilt", "Second Euler angle (for a single projection)", "0"));
		psi = textToFloat(parser.getOption("--psi", "Third Euler angle (for a single projection)", "0"));
		xoff = textToFloat(parser.getOption("--xoff", "Origin X-offsets (in pixels) (for a single projection)", "0"));
		yoff = textToFloat(parser.getOption("--yoff", "Origin Y-offsets (in pixels) (for a single projection)", "0"));
		zoff = textToFloat(parser.getOption("--zoff", "Origin Z-offsets (in pixels) (for a single 3D rotation)", "0"));
		do_add_noise = parser.checkOption("--add_noise", "Add noise to the output projections (only with --ang)");
		stddev_white_noise = textToFloat(parser.getOption("--white_noise", "Standard deviation of added white Gaussian noise", "0"));
		fn_model = parser.getOption("--model_noise", "Model STAR file with power spectra for coloured Gaussian noise", "");
		do_subtract_exp = parser.checkOption("--subtract_exp", "Subtract projections from experimental images (in --ang)");
		do_overwrite_exp = parser.checkOption("--overwrite_exp", "Overwrite experimental images with projections (in --ang)");
		do_ignore_particle_name = parser.checkOption("--ignore_particle_name", "Ignore the rlnParticleName column (in --ang)");
		do_only_one = (fn_ang == "None" && nr_uniform < 0);
		do_3d_rot = parser.checkOption("--3d_rot", "Perform 3D rotations instead of projection into 2D images");
		do_simulate = parser.checkOption("--simulate", "Simulate data with known ground-truth by subtracting signal and adding projection in random orientation.");
		simulate_SNR = textToFloat(parser.getOption("--adjust_simulation_SNR", "Relative SNR compared to input images for realistic simulation of data", "1."));
		fn_ang_simulate = parser.getOption("--ang_simulate", "STAR file with orientations for projections of realistic simulations (random from --ang STAR file by default)", "");

		maxres = textToFloat(parser.getOption("--maxres", "Maximum resolution (in Angstrom) to consider in Fourier space (default Nyquist)", "-1"));
		padding_factor = textToInteger(parser.getOption("--pad", "Padding factor", "2"));
		nr_threads = textToInteger(parser.getOption("--j", "Number of threads to run in parallel", "1"));
		if (nr_threads < 1) nr_threads = 1;
		do_ctf2 = parser.checkOption("--ctf2", "Apply CTF*CTF to reference projections");
		if (parser.checkOption("--NN", "Use nearest-neighbour instead of linear interpolation"))
			interpolator = NEAREST_NEIGHBOUR;
		else
			interpolator = TRILINEAR;

		// Hidden
		r_min_nn = textToInteger(getParameter(argc, argv, "--r_min_nn", "10"));

		if (do_simulate)
		{
			if (!do_ctf)
			{
				std::cerr << "WARNING: with --simulate, --ctf is automatically activated." << std::endl;
				do_ctf = true;
			}
		}

		// Check for errors in the command-line option
		if (parser.checkForErrors())
			REPORT_ERROR("Errors encountered on the command line (see above), exiting...");

		relionInitCpuThreading(nr_threads);
	}

	void project()
	{
		int ori_size, nr_groups;
		std::vector<FileName> group_names;
		std::vector<MultidimArray<RFLOAT > > sigma2_noise;

		MetaDataTable DFo, MDang, MDang_sim;
		Matrix2D<RFLOAT> A3D;
		FileName fn_expimg;

		MultidimArray<Complex > F3D, F2D, Fexpimg;
		MultidimArray<RFLOAT> Fctf, dummy;
		Image<RFLOAT> vol, img, expimg;
		FourierTransformer transformer, transformer_expimg;

		std::cout << " Reading map: " << fn_map << std::endl;
		vol.read(fn_map);
		std::cout << " Done reading map!" << std::endl;

		if (fn_mask != "")
		{
			Image<RFLOAT> msk;
			msk.read(fn_mask);
			if (!msk().sameShape(vol()))
				REPORT_ERROR("project ERROR: mask and map have different sizes!");
			FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(vol())
			DIRECT_MULTIDIM_ELEM(vol(), n) *= DIRECT_MULTIDIM_ELEM(msk(), n);
		}

		if (nr_uniform > 0)
		{
			std::cout << " Generating " << nr_uniform << " projections taken randomly from a uniform angular distribution ..." << std::endl;
			MDang.clear();
			randomize_random_generator();
			for (long int i = 0; i < nr_uniform; i++)
			{
				RFLOAT rot, tilt, psi, xoff, yoff;
				rot = rnd_unif() * 360.;
				bool ok_tilt = false;
				while (!ok_tilt)
				{
					tilt = rnd_unif() * 180.;
					if (rnd_unif() < fabs(SIND(tilt)))
						ok_tilt = true;
				}
				psi = rnd_unif() * 360.;
				xoff = rnd_gaus(0., sigma_offset);
				yoff = rnd_gaus(0., sigma_offset);
				MDang.addObject();
				MDang.setValue(EMDL_ORIENT_ROT, rot);
				MDang.setValue(EMDL_ORIENT_TILT, tilt);
				MDang.setValue(EMDL_ORIENT_PSI, psi);
				MDang.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff);
				MDang.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff);
				MDang.setValue(EMDL_IMAGE_OPTICS_GROUP, 1);
			}

			std::cout << " Setting default values for optics table, though CTFs are not used in the projections ... " << std::endl;
			MetaDataTable MDopt;
			MDopt.addObject();
			MDopt.setValue(EMDL_IMAGE_OPTICS_GROUP, 1);
			std::string name = "optics1";
			MDopt.setValue(EMDL_IMAGE_OPTICS_GROUP_NAME, name);
			MDopt.setValue(EMDL_CTF_VOLTAGE, 300.);
			MDopt.setValue(EMDL_CTF_CS, 2.7);
			vol.MDMainHeader.getValue(EMDL_IMAGE_SAMPLINGRATE_X, angpix);
			MDopt.setValue(EMDL_IMAGE_PIXEL_SIZE, angpix);
			MDopt.setValue(EMDL_IMAGE_SIZE, XSIZE(vol()));
			int mydim = (do_3d_rot) ? 3 : 2;
			MDopt.setValue(EMDL_IMAGE_DIMENSIONALITY, mydim);

			obsModel = ObservationModel(MDopt);
		}
		else if (!do_only_one)
		{
			std::cout << " Reading STAR file with all angles " << fn_ang << std::endl;
			if (do_ignore_particle_name)
            {
                MDang.read(fn_ang);
            }
            else
            {
                ObservationModel::loadSafely(fn_ang, obsModel, MDang);
            }
			std::cout << " Done reading STAR file!" << std::endl;


			if (do_simulate && fn_ang_simulate != "")
			{
				std::cout << " Reading STAR file with angles for simulated images " << fn_ang_simulate << std::endl;
				ObservationModel obsModel_sim;
				ObservationModel::loadSafely(fn_ang_simulate, obsModel_sim, MDang_sim);
				std::cout << " Done reading STAR file with angles for simulated images!" << std::endl;
				if (MDang_sim.numberOfObjects() < MDang.numberOfObjects())
				{
					REPORT_ERROR("ERROR: STAR file with angles for simulated images has fewer entries than the input STAR file with all angles.");
				}
			}
		}

		if (angpix < 0.)
		{
			if (!do_only_one)
			{
				// Get angpix from the first optics group in the obsModel
				angpix = obsModel.getPixelSize(0);
				std::cout << " + Using pixel size from the first optics group in the --ang STAR file: " << angpix << std::endl;
			}
			else
			{
				angpix = vol.samplingRateX();
				std::cerr << "WARNING: The pixel size (--angpix) was not specified." << std::endl;
				std::cerr << "         The value in the input image header (= " << angpix << ") is used instead." << std::endl;
			}
		}

		// Now that we have the size of the volume, check r_max
		if (maxres < 0.)
			r_max = XSIZE(vol());
		else
			r_max = CEIL(XSIZE(vol()) * angpix / maxres);

		// Set right size of F2D and initialize to zero
		if (do_3d_rot)
			img().resize(ZSIZE(vol()), YSIZE(vol()), XSIZE(vol()));
		else
			img().resize(YSIZE(vol()), XSIZE(vol()));
		transformer.setReal(img());
		transformer.getFourierAlias(F2D);

		// Set up the projector
		int data_dim = (do_3d_rot) ? 3 : 2;
		Projector projector((int)XSIZE(vol()), interpolator, padding_factor, r_min_nn, data_dim);
		projector.computeFourierTransformMap(vol(), dummy, 2* r_max, nr_threads);

		if (do_only_one)
		{
			Euler_rotation3DMatrix(rot, tilt, psi, A3D);
			F2D.initZeros();
			projector.get2DFourierTransform(F2D, A3D);
			if (ABS(xoff) > 0.001 || ABS(yoff) > 0.001 || (do_3d_rot && ABS(zoff) > 0.001) )
			{
				Matrix1D<RFLOAT> shift(2);
				XX(shift) = -xoff;
				YY(shift) = -yoff;
				if (do_3d_rot)
				{
					shift.resize(3);
					ZZ(shift) = -zoff;
					shiftImageInFourierTransform(F2D, F2D, XSIZE(vol()), XX(shift), YY(shift), ZZ(shift));
				}
				else
					shiftImageInFourierTransform(F2D, F2D, XSIZE(vol()), XX(shift), YY(shift));
			}

			// Feb 01,2017 - Shaoda, add white noise to 2D / 3D single images
			if (do_add_noise)
			{
				if ( (!(stddev_white_noise > 0.)) || (fn_model != "") )
					REPORT_ERROR("ERROR: Only add --white_noise to a single image!");
				// fftw normalization and factor sqrt(2) for two-dimensionality of complex plane
				// TODO: sqrt(2) ??? Why ???
				stddev_white_noise /= (data_dim == 3) ? (XSIZE(vol()) * XSIZE(vol())) : (XSIZE(vol()) * sqrt(2));
				// Add white noise
				FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(F2D)
				{
					DIRECT_A3D_ELEM(F2D, k, i, j).real += rnd_gaus(0., stddev_white_noise);
					DIRECT_A3D_ELEM(F2D, k, i, j).imag += rnd_gaus(0., stddev_white_noise);
				}
			}

			transformer.inverseFourierTransform(F2D, img());
			// Shift the image back to the center...
			CenterFFT(img(), false);
			img.setSamplingRateInHeader(angpix);
			img.write(fn_out, -1, false, WRITE_OVERWRITE, write_float16 ? Float16: Float);
			std::cout<<" Done writing "<<fn_out<<std::endl;
		}
		else // not do_only_one
		{
			init_progress_bar(MDang.numberOfObjects());
			DFo.clear();
			DFo.reserve(static_cast<size_t>(MDang.numberOfObjects()));
			rot = tilt = psi = xoff = yoff = zoff = 0.;

			std::unordered_map<std::string, int> group_name_to_id;

			// Can only add noise to multiple images
			// Feb 01,2017 - Shaoda, now we can add white noise to 2D / 3D single images
			if (do_add_noise)
			{
				if (fn_model != "")
				{
					std::ifstream in(fn_model.data(), std::ios_base::in);
					if (in.fail())
						REPORT_ERROR( (std::string) "MlModel::readStar: File " + fn_model + " cannot be read." );

					MetaDataTable MDlog, MDgroup, MDsigma;
					MDlog.readStar(in, "model_general");
					if (!MDlog.getValue(EMDL_MLMODEL_ORIGINAL_SIZE, ori_size) ||
					    !MDlog.getValue(EMDL_MLMODEL_NR_GROUPS, nr_groups) )
						REPORT_ERROR("MlModel::readStar: incorrect model_general table");

					MDgroup.readStar(in, "model_groups");
					group_names.resize(nr_groups, "");
					FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDgroup)
					{
						long int igroup;
						if (!MDgroup.getValue(EMDL_MLMODEL_GROUP_NO, igroup))
							REPORT_ERROR("MlModel::readStar: incorrect model_groups table");
						//Start counting of groups at 1, not at 0....
						if (!MDgroup.getValue(EMDL_MLMODEL_GROUP_NAME, group_names[igroup-1]))
							REPORT_ERROR("MlModel::readStar: incorrect model_groups table");
					}
					group_name_to_id.reserve(static_cast<size_t>(nr_groups) * 2 + 1);
					for (int mic_id = 0; mic_id < nr_groups; mic_id++)
						group_name_to_id.emplace(group_names[mic_id], mic_id);

					sigma2_noise.resize(nr_groups);
					for (int igroup = 0; igroup < nr_groups; igroup++)
					{
						sigma2_noise[igroup].resize(ori_size/2 + 1);
						MDsigma.readStar(in, "model_group_" + integerToString(igroup + 1));
						int idx;
						FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDsigma)
						{
							if (!MDsigma.getValue(EMDL_SPECTRAL_IDX, idx))
								REPORT_ERROR("MlModel::readStar: incorrect table model_group_" + integerToString(igroup + 1));
							if (!MDsigma.getValue(EMDL_MLMODEL_SIGMA2_NOISE, sigma2_noise[igroup](idx)))
								REPORT_ERROR("MlModel::readStar: incorrect table model_group_" + integerToString(igroup + 1));
						}
					}
				}
				else if (stddev_white_noise > 0.)
					stddev_white_noise /= XSIZE(vol()) * sqrt(2); // fftw normalization and factor sqrt(2) for two-dimensionality of complex plane
				else
					REPORT_ERROR("ERROR: When adding noise provide either --model_noise or --white_noise");
			}

			long int imgno = 0;
			const long int nr_imgs = MDang.numberOfObjects();
			const long int max_imgno = nr_imgs - 1;

			if (!do_3d_rot && !do_overwrite_exp)
			{
				// Fast 2D .mrcs stack path: AlignedPlanCache2D + MrcsFastReader + atomic MrcsBufferedStackWriter
				// Gate 1 safety: localize orientation variables, pass explicit part_id to ctf.readByGroup(),
				// and serialize when global RNG (do_add_noise or random-angle do_simulate) is active.
				const int box_x = static_cast<int>(XSIZE(vol()));
				const int box_y = static_cast<int>(YSIZE(vol()));
				const size_t npix = static_cast<size_t>(box_x) * static_cast<size_t>(box_y);
				const FileName fn_stack_out = fn_out + ".mrcs";

				if (nr_imgs > 0)
				{
					const bool uses_global_rng = do_add_noise || (do_simulate && fn_ang_simulate == "");
					int eff_threads = uses_global_rng ? 1 : nr_threads;
#ifndef _OPENMP
					eff_threads = 1;
#endif
					if (eff_threads > nr_imgs)
						eff_threads = static_cast<int>(nr_imgs);
					if (eff_threads < 1)
						eff_threads = 1;

					// Pre-create cached 1-threaded aligned 2D C2R plan
#ifdef RELION_SINGLE_PRECISION
					fftwf_plan plan_c2r = relion_fftw::AlignedFloatPlanCache2D::getC2R(box_y, box_x);
#else
					fftw_plan plan_c2r = relion_fftw::AlignedPlanCache2D::getC2R(box_y, box_x);
#endif
					std::vector<ProjThreadWork> works(static_cast<size_t>(eff_threads));

					relion_io::MrcsBufferedStackWriter writer;
					writer.open(
						fn_stack_out, box_x, box_y, static_cast<double>(angpix),
						write_float16,
						relion_io::MrcsBufferedStackWriter::StatsMode::GLOBAL_STDDEV,
						8ULL * 1024ULL * 1024ULL);

					const size_t out_slice_bytes = writer.sliceBytes();
					const size_t per_part_bytes = out_slice_bytes + ((do_subtract_exp || do_simulate) ? (npix * sizeof(RFLOAT)) : 0ULL);
					const size_t target_batch_bytes = 32ULL * 1024ULL * 1024ULL;
					long int batch_size = (per_part_bytes > 0)
						? static_cast<long int>(target_batch_bytes / per_part_bytes)
						: 64;
					if (batch_size < eff_threads * 4) batch_size = eff_threads * 4;
					if (batch_size > 256) batch_size = 256;
					if (batch_size < 1) batch_size = 1;

					if (do_subtract_exp || do_simulate)
					{
						if (!MDang.containsLabel(EMDL_IMAGE_ORI_NAME))
							MDang.addLabel(EMDL_IMAGE_ORI_NAME);
					}

					MrcsFastReader::MrcsFdCache fd_cache;
					std::vector<uint8_t> read_scratch;
					std::vector<uint8_t> batch_raw;
					std::vector<relion_io::MrcsBufferedStackWriter::SliceStats> batch_stats;
					std::vector<MultidimArray<RFLOAT> > batch_exp;
					std::vector<RFLOAT> sim_rot, sim_tilt, sim_psi, sim_xoff, sim_yoff;

					for (long int b_start = 0; b_start < nr_imgs; b_start += batch_size)
					{
						const long int b_end = std::min(nr_imgs, b_start + batch_size);
						const long int b_len = b_end - b_start;
						const size_t B = static_cast<size_t>(b_len);

						batch_raw.resize(B * out_slice_bytes);
						batch_stats.resize(B);
						if (do_simulate)
						{
							sim_rot.assign(B, 0.);
							sim_tilt.assign(B, 0.);
							sim_psi.assign(B, 0.);
							sim_xoff.assign(B, 0.);
							sim_yoff.assign(B, 0.);
						}

						// Batch-read experimental images via MrcsFastReader (grouped by stack, sorted by slice)
						if (do_subtract_exp || do_simulate)
						{
							batch_exp.resize(B);
							std::vector<FileName> batch_fn_exp(B);
							std::unordered_map<std::string, std::vector<MrcsFastReader::SliceRequest> > stack_groups;
							std::vector<size_t> fallback_indices;

							for (size_t bi = 0; bi < B; bi++)
							{
								const long int part_id = b_start + static_cast<long int>(bi);
								FileName fn_e;
								MDang.getValue(EMDL_IMAGE_NAME, fn_e, part_id);
								MDang.setValue(EMDL_IMAGE_ORI_NAME, fn_e, part_id);
								batch_fn_exp[bi] = fn_e;

								long int sl_1based = -1;
								FileName fn_st;
								fn_e.decompose(sl_1based, fn_st);
								if (MrcsFastReader::isFastMrcsEligible(fn_st, sl_1based))
								{
									stack_groups[fn_st].push_back(MrcsFastReader::SliceRequest{sl_1based - 1, bi});
								}
								else
								{
									fallback_indices.push_back(bi);
								}
							}

							for (auto &kv : stack_groups)
							{
								const FileName fn_st(kv.first);
								auto &reqs = kv.second;
								std::sort(reqs.begin(), reqs.end(),
									[](const MrcsFastReader::SliceRequest &a, const MrcsFastReader::SliceRequest &b) {
										return a.slice_idx < b.slice_idx;
									});
								bool ok = MrcsFastReader::readSortedStackRaw(
									fn_st, reqs, read_scratch,
									[&](size_t dst_idx, const uint8_t *raw_ptr, const MrcsFastReader::MrcsStackMeta &meta) -> bool {
										batch_exp[dst_idx].resizeNoCp(1, 1, meta.ny, meta.nx);
										const size_t slice_npix = static_cast<size_t>(meta.nx) * static_cast<size_t>(meta.ny);
										MrcsFastReader::decodeSlice<RFLOAT>(
											raw_ptr, slice_npix, meta.mode, meta.swap,
											MULTIDIM_ARRAY(batch_exp[dst_idx]));
										return true;
									},
									false, 8ULL << 20, &fd_cache);
								if (!ok)
								{
									for (const auto &r : reqs)
										fallback_indices.push_back(r.dst_index);
								}
							}

							for (size_t bi : fallback_indices)
							{
								Image<RFLOAT> tmp_exp;
								tmp_exp.read(batch_fn_exp[bi]);
								batch_exp[bi] = tmp_exp();
							}
						}

						std::atomic<bool> has_error(false);
						std::exception_ptr caught_ex;

						#pragma omp parallel for schedule(static) if(eff_threads > 1) num_threads(eff_threads)
						for (long int bi_l = 0; bi_l < b_len; bi_l++)
						{
							if (has_error.load(std::memory_order_relaxed)) continue;
							try
							{
								const size_t bi = static_cast<size_t>(bi_l);
								const long int part_id = b_start + bi_l;
#ifdef _OPENMP
								const int tid = (eff_threads > 1) ? omp_get_thread_num() : 0;
#else
								const int tid = 0;
#endif
								ProjThreadWork &tw = works[static_cast<size_t>(tid)];

								// Localize all per-particle orientation variables (no member mutation!)
								RFLOAT l_rot = 0., l_tilt = 0., l_psi = 0.;
								RFLOAT l_xoff = 0., l_yoff = 0.;
								MDang.getValue(EMDL_ORIENT_ROT, l_rot, part_id);
								MDang.getValue(EMDL_ORIENT_TILT, l_tilt, part_id);
								MDang.getValue(EMDL_ORIENT_PSI, l_psi, part_id);
								MDang.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, l_xoff, part_id);
								MDang.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, l_yoff, part_id);

								l_xoff /= angpix;
								l_yoff /= angpix;

								Euler_rotation3DMatrix(l_rot, l_tilt, l_psi, tw.A3D);
								tw.F2D.initZeros(box_y, box_x / 2 + 1);
								projector.get2DFourierTransform(tw.F2D, tw.A3D);

								if (ABS(l_xoff) > 0.001 || ABS(l_yoff) > 0.001)
								{
									shiftImageInFourierTransform(tw.F2D, tw.F2D, box_x, -l_xoff, -l_yoff);
								}

								// Apply CTF if necessary (explicit part_id for thread safety!)
								if (do_ctf || do_ctf2)
								{
									CTF ctf;
									ctf.readByGroup(MDang, &obsModel, part_id);
									if (YSIZE(tw.Fctf) != box_y || XSIZE(tw.Fctf) != box_x / 2 + 1)
										tw.Fctf.resizeNoCp(1, 1, box_y, box_x / 2 + 1);
									ctf.getFftwImage(tw.Fctf, box_x, box_x, angpix, ctf_phase_flipped, false, do_ctf_intact_1st_peak, true);
									FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(tw.F2D)
									{
										DIRECT_MULTIDIM_ELEM(tw.F2D, n) *= DIRECT_MULTIDIM_ELEM(tw.Fctf, n);
										if (do_ctf2)
											DIRECT_MULTIDIM_ELEM(tw.F2D, n) *= DIRECT_MULTIDIM_ELEM(tw.Fctf, n);
									}
								}

								// Apply Gaussian noise (eff_threads == 1 guaranteed here)
								if (do_add_noise)
								{
									if (fn_model != "")
									{
										FileName fn_group;
										if (MDang.containsLabel(EMDL_MLMODEL_GROUP_NAME))
										{
											MDang.getValue(EMDL_MLMODEL_GROUP_NAME, fn_group, part_id);
										}
										else if (MDang.containsLabel(EMDL_MICROGRAPH_NAME))
										{
											FileName fn_orig, fn_pre, fn_jobnr;
											MDang.getValue(EMDL_MICROGRAPH_NAME, fn_orig, part_id);
											if (!decomposePipelineFileName(fn_orig, fn_pre, fn_jobnr, fn_group))
												fn_group = fn_orig;
										}
										else
										{
											REPORT_ERROR("ERROR: cannot find rlnGroupName or rlnMicrographName in the input --ang file...");
										}
										auto it_grp = group_name_to_id.find(fn_group);
										if (it_grp == group_name_to_id.end())
											REPORT_ERROR("ERROR: cannot find " + fn_group + " in the input model file...");
										const int my_mic_id = it_grp->second;

										FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(tw.F2D)
										{
											int ires = ROUND( sqrt( (RFLOAT)(kp*kp + ip*ip + jp*jp) ) );
											ires = XMIPP_MIN(ires, ori_size/2);
											RFLOAT sigma = sqrt(DIRECT_A1D_ELEM(sigma2_noise[my_mic_id], ires));
											DIRECT_A3D_ELEM(tw.F2D, k, i, j).real += rnd_gaus(0., sigma);
											DIRECT_A3D_ELEM(tw.F2D, k, i, j).imag += rnd_gaus(0., sigma);
										}
									}
									else
									{
										FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(tw.F2D)
										{
											DIRECT_A3D_ELEM(tw.F2D, k, i, j).real += rnd_gaus(0., stddev_white_noise);
											DIRECT_A3D_ELEM(tw.F2D, k, i, j).imag += rnd_gaus(0., stddev_white_noise);
										}
									}
								}

								inverseFft2dAligned(tw.F2D, tw.img, box_y, box_x, plan_c2r, tw.cbuf, tw.rbuf);
								CenterFFT(tw.img, false);

								// Subtract the projection from the corresponding experimental image
								if (do_subtract_exp || do_simulate)
								{
									tw.img = batch_exp[bi] - tw.img;
								}

								// Simulate realistic images: add CTF-affected projection in new orientation
								if (do_simulate)
								{
									if (fn_ang_simulate == "")
									{
										// eff_threads == 1 guaranteed here
										long int random_imgno = -1;
										while (random_imgno < 0 || random_imgno > max_imgno)
										{
											random_imgno = rnd_unif() * max_imgno;
										}
										MDang.getValue(EMDL_ORIENT_ROT, l_rot, random_imgno);
										MDang.getValue(EMDL_ORIENT_TILT, l_tilt, random_imgno);
										MDang.getValue(EMDL_ORIENT_PSI, l_psi, random_imgno);
										MDang.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, l_xoff, random_imgno);
										MDang.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, l_yoff, random_imgno);
										l_xoff /= angpix;
										l_yoff /= angpix;
									}
									else
									{
										MDang_sim.getValue(EMDL_ORIENT_ROT, l_rot, part_id);
										MDang_sim.getValue(EMDL_ORIENT_TILT, l_tilt, part_id);
										MDang_sim.getValue(EMDL_ORIENT_PSI, l_psi, part_id);
										MDang_sim.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, l_xoff, part_id);
										MDang_sim.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, l_yoff, part_id);
										l_xoff /= angpix;
										l_yoff /= angpix;
									}
									sim_rot[bi] = l_rot;
									sim_tilt[bi] = l_tilt;
									sim_psi[bi] = l_psi;
									sim_xoff[bi] = l_xoff;
									sim_yoff[bi] = l_yoff;

									Euler_rotation3DMatrix(l_rot, l_tilt, l_psi, tw.A3D);
									tw.F2D.initZeros(box_y, box_x / 2 + 1);
									projector.get2DFourierTransform(tw.F2D, tw.A3D);

									if (ABS(l_xoff) > 0.001 || ABS(l_yoff) > 0.001)
									{
										shiftImageInFourierTransform(tw.F2D, tw.F2D, box_x, -l_xoff, -l_yoff);
									}

									if (do_ctf || do_ctf2)
									{
										CTF ctf;
										ctf.readByGroup(MDang, &obsModel, part_id);
										if (YSIZE(tw.Fctf) != box_y || XSIZE(tw.Fctf) != box_x / 2 + 1)
											tw.Fctf.resizeNoCp(1, 1, box_y, box_x / 2 + 1);
										ctf.getFftwImage(tw.Fctf, box_x, box_x, angpix, ctf_phase_flipped, false, do_ctf_intact_1st_peak, true);
										FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(tw.F2D)
										{
											DIRECT_MULTIDIM_ELEM(tw.F2D, n) *= DIRECT_MULTIDIM_ELEM(tw.Fctf, n);
											if (do_ctf2)
												DIRECT_MULTIDIM_ELEM(tw.F2D, n) *= DIRECT_MULTIDIM_ELEM(tw.Fctf, n);
										}
									}

									inverseFft2dAligned(tw.F2D, tw.sim_img, box_y, box_x, plan_c2r, tw.cbuf, tw.rbuf);
									CenterFFT(tw.sim_img, false);
									if (fabs(simulate_SNR - 1.) > 0.000001)
										tw.sim_img *= simulate_SNR;
									tw.img += tw.sim_img;
								}

								encodeSliceFromRfloat(
									MULTIDIM_ARRAY(tw.img), npix, write_float16,
									batch_raw.data() + bi * out_slice_bytes,
									batch_stats[bi]);
							}
							catch (...)
							{
								#pragma omp critical(project_err)
								{
									if (!has_error.load(std::memory_order_relaxed))
									{
										caught_ex = std::current_exception();
										has_error.store(true, std::memory_order_relaxed);
									}
								}
							}
						} // end omp parallel for

						if (caught_ex)
							std::rethrow_exception(caught_ex);

						// Serial ordered write to atomic buffered stack writer + output STAR
						for (size_t bi = 0; bi < B; bi++)
						{
							const long int part_id = b_start + static_cast<long int>(bi);
							writer.appendPreconvertedSlice(
								batch_raw.data() + bi * out_slice_bytes,
								batch_stats[bi]);

							fn_img.compose(part_id + 1, fn_stack_out);
							DFo.addObject(MDang.getObject(part_id));
							DFo.setValue(EMDL_IMAGE_NAME, fn_img);
							if (do_simulate)
							{
								DFo.setValue(EMDL_ORIENT_ROT, sim_rot[bi]);
								DFo.setValue(EMDL_ORIENT_TILT, sim_tilt[bi]);
								DFo.setValue(EMDL_ORIENT_PSI, sim_psi[bi]);
								DFo.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, sim_xoff[bi] * angpix);
								DFo.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, sim_yoff[bi] * angpix);
							}
							if (part_id % 60 == 0) progress_bar(part_id);
						}
						imgno = b_end;
					} // end batch loop

					fd_cache.clear();
					writer.finalize();
				}
			}
			else
			{
			// Stock path for --3d_rot and --overwrite_exp (benefits from O(1) group map + DFo.reserve())
			FOR_ALL_OBJECTS_IN_METADATA_TABLE(MDang)
			{
				MDang.getValue(EMDL_ORIENT_ROT, rot);
				MDang.getValue(EMDL_ORIENT_TILT, tilt);
				MDang.getValue(EMDL_ORIENT_PSI, psi);
				MDang.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff);
				MDang.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff);
				if (do_3d_rot)
					MDang.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, zoff);

				xoff /= angpix;
				yoff /= angpix;
				zoff /= angpix;

				Euler_rotation3DMatrix(rot, tilt, psi, A3D);
				F2D.initZeros();
				projector.get2DFourierTransform(F2D, A3D);

				if (ABS(xoff) > 0.001 || ABS(yoff) > 0.001 || (do_3d_rot && ABS(zoff) > 0.001) )
				{
					Matrix1D<RFLOAT> shift(2);
					XX(shift) = -xoff;
					YY(shift) = -yoff;

					if (do_3d_rot)
					{
						shift.resize(3);
						ZZ(shift) = -zoff;
						shiftImageInFourierTransform(F2D, F2D, XSIZE(vol()), XX(shift), YY(shift), ZZ(shift) );
					}
					else
						shiftImageInFourierTransform(F2D, F2D, XSIZE(vol()), XX(shift), YY(shift) );
				}

				// Apply CTF if necessary
				CTF ctf;
				if (do_ctf || do_ctf2)
				{
					if (do_3d_rot)
					{
						Image<RFLOAT> Ictf;
						FileName fn_ctf;
						MDang.getValue(EMDL_CTF_IMAGE, fn_ctf);
						Ictf.read(fn_ctf);

						// Set the CTF-image in Fctf
						Fctf.resize(F2D);

						// If there is a redundant half, get rid of it
						if (XSIZE(Ictf()) == YSIZE(Ictf()))
						{
							Ictf().setXmippOrigin();
							// Set the CTF-image in Fctf
							FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
							{
								// Use negative kp,ip and jp indices, because the origin in the ctf_img lies half a pixel to the right of the actual center....
								DIRECT_A3D_ELEM(Fctf, k, i, j) = A3D_ELEM(Ictf(), -kp, -ip, -jp);
							}
						}
						// otherwise, just window the CTF to the current resolution
						else if (XSIZE(Ictf()) == YSIZE(Ictf()) / 2 + 1)
						{
							windowFourierTransform(Ictf(), Fctf, YSIZE(Fctf));
						}
						// if dimensions are neither cubical nor FFTW, stop
						else
						{
							REPORT_ERROR("3D CTF volume must be either cubical or adhere to FFTW format!");
						}
					}
					else
					{
						ctf.readByGroup(MDang, &obsModel, imgno);
						Fctf.resize(F2D);
						ctf.getFftwImage(Fctf, XSIZE(vol()), XSIZE(vol()), angpix, ctf_phase_flipped, false,  do_ctf_intact_1st_peak, true);
					}
					FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(F2D)
					{
						DIRECT_MULTIDIM_ELEM(F2D, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
						if (do_ctf2)
							DIRECT_MULTIDIM_ELEM(F2D, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
					}
				}

				// Apply Gaussian noise
				if (do_add_noise)
				{
					if (fn_model !="")
					{
						//// 23MAY2014: for preparation of 1.3 release: removed reading a exp_model, replaced by just reading MDang
						// This does however mean that I no longer know mic_id of this image: replace by 0....
						FileName fn_group;
						if (MDang.containsLabel(EMDL_MLMODEL_GROUP_NAME))
						{
							MDang.getValue(EMDL_MLMODEL_GROUP_NAME, fn_group);
						}
						else
						{
							if (MDang.containsLabel(EMDL_MICROGRAPH_NAME))
							{
								FileName fn_orig, fn_pre, fn_jobnr;
								MDang.getValue(EMDL_MICROGRAPH_NAME, fn_orig);
								if (!decomposePipelineFileName(fn_orig, fn_pre, fn_jobnr, fn_group)) {
									fn_group = fn_orig; // Not a pipeline filename; use as is
								}
							}
							else
							{
								REPORT_ERROR("ERROR: cannot find rlnGroupName or rlnMicrographName in the input --ang file...");
							}
						}
						auto it_grp = group_name_to_id.find(fn_group);
						if (it_grp == group_name_to_id.end())
							REPORT_ERROR("ERROR: cannot find " + fn_group + " in the input model file...");
						const int my_mic_id = it_grp->second;

						RFLOAT normcorr = 1.;
						if (MDang.containsLabel(EMDL_IMAGE_NORM_CORRECTION))
						{
							MDang.getValue(EMDL_IMAGE_NORM_CORRECTION, normcorr);
						}

						// Add coloured noise
						FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(F2D)
						{
							int ires = ROUND( sqrt( (RFLOAT)(kp*kp + ip*ip + jp*jp) ) );
							ires = XMIPP_MIN(ires, ori_size/2); // at freqs higher than Nyquist: use last sigma2 value

							RFLOAT sigma = sqrt(DIRECT_A1D_ELEM(sigma2_noise[my_mic_id], ires));
							DIRECT_A3D_ELEM(F2D, k, i, j).real += rnd_gaus(0., sigma);
							DIRECT_A3D_ELEM(F2D, k, i, j).imag += rnd_gaus(0., sigma);
						}
					}
					else
					{
						// Add white noise
					        FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(F2D)
						{
							DIRECT_A3D_ELEM(F2D, k, i, j).real += rnd_gaus(0., stddev_white_noise);
							DIRECT_A3D_ELEM(F2D, k, i, j).imag += rnd_gaus(0., stddev_white_noise);
						}
					}
				}

				img().initZeros();
				transformer.inverseFourierTransform(F2D, img());
				// Shift the image back to the center...
				CenterFFT(img(), false);

				// Subtract the projection from the corresponding experimental image
				if (do_subtract_exp || do_simulate)
				{
					MDang.getValue(EMDL_IMAGE_NAME, fn_expimg);
					MDang.setValue(EMDL_IMAGE_ORI_NAME, fn_expimg); // Store fn_expimg in rlnOriginalParticleName
					expimg.read(fn_expimg);
					img() = expimg() - img();
				}

				// If we're simulating realistic images, then now add CTF-affected projection again
				if (do_simulate)
				{
					// Take random orientation from the input STAR file is fn_ang_simulate is empty. Otherwise, use fn_ang_simulate
					if (fn_ang_simulate == "")
					{
						long int random_imgno = -1;
						while (random_imgno < 0 || random_imgno > max_imgno)
						{
							random_imgno = rnd_unif()*max_imgno;
						}

						MDang.getValue(EMDL_ORIENT_ROT, rot, random_imgno);
						MDang.getValue(EMDL_ORIENT_TILT, tilt, random_imgno);
						MDang.getValue(EMDL_ORIENT_PSI, psi, random_imgno);
						MDang.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff, random_imgno);
						MDang.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff, random_imgno);
						if (do_3d_rot)
							MDang.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, zoff, random_imgno);

						xoff /= angpix;
						yoff /= angpix;
						zoff /= angpix;
					}
					else
					{
						MDang_sim.getValue(EMDL_ORIENT_ROT, rot, imgno);
						MDang_sim.getValue(EMDL_ORIENT_TILT, tilt, imgno);
						MDang_sim.getValue(EMDL_ORIENT_PSI, psi, imgno);
						MDang_sim.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff, imgno);
						MDang_sim.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff, imgno);
						if (do_3d_rot)
							MDang_sim.getValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, zoff, imgno);

						xoff /= angpix;
						yoff /= angpix;
						zoff /= angpix;
					}

					Euler_rotation3DMatrix(rot, tilt, psi, A3D);
					F2D.initZeros();
					projector.get2DFourierTransform(F2D, A3D);

					if (ABS(xoff) > 0.001 || ABS(yoff) > 0.001 || (do_3d_rot && ABS(zoff) > 0.001) )
					{
						Matrix1D<RFLOAT> shift(2);
						XX(shift) = -xoff;
						YY(shift) = -yoff;

						if (do_3d_rot)
						{
							shift.resize(3);
							ZZ(shift) = -zoff;
							shiftImageInFourierTransform(F2D, F2D, XSIZE(vol()), XX(shift), YY(shift), ZZ(shift) );
						}
						else
							shiftImageInFourierTransform(F2D, F2D, XSIZE(vol()), XX(shift), YY(shift) );
					}

					// Apply CTF
					CTF ctf;
					if (do_ctf || do_ctf2)
					{
						if (do_3d_rot)
						{
							Image<RFLOAT> Ictf;
							FileName fn_ctf;
							MDang.getValue(EMDL_CTF_IMAGE, fn_ctf);
							Ictf.read(fn_ctf);
							Ictf().setXmippOrigin();

							// If there is a redundant half, get rid of it
							if (XSIZE(Ictf()) == YSIZE(Ictf()))
							{
								Ictf().setXmippOrigin();
								FOR_ALL_ELEMENTS_IN_FFTW_TRANSFORM(Fctf)
								{
									// Use negative kp,ip and jp indices, because the origin in the ctf_img lies half a pixel to the right of the actual center....
									DIRECT_A3D_ELEM(Fctf, k, i, j) = A3D_ELEM(Ictf(), -kp, -ip, -jp);
								}
							}
							// otherwise, just window the CTF to the current resolution
							else if (XSIZE(Ictf()) == YSIZE(Ictf()) / 2 + 1)
							{
								windowFourierTransform(Ictf(), Fctf, YSIZE(Fctf));
							}
							// if dimensions are neither cubical nor FFTW, stop
							else
							{
								REPORT_ERROR("3D CTF volume must be either cubical or adhere to FFTW format!");
							}
						}
						else
						{
							ctf.readByGroup(MDang, &obsModel, imgno);
							Fctf.resize(F2D);
							ctf.getFftwImage(Fctf, XSIZE(vol()), XSIZE(vol()), angpix, ctf_phase_flipped, false,  do_ctf_intact_1st_peak, true);
						}
						FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(F2D)
						{
							DIRECT_MULTIDIM_ELEM(F2D, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
							if (do_ctf2)
								DIRECT_MULTIDIM_ELEM(F2D, n) *= DIRECT_MULTIDIM_ELEM(Fctf, n);
						}
					}

					expimg().initZeros();
					transformer.inverseFourierTransform(F2D, expimg());
					// Shift the image back to the center...
					CenterFFT(expimg(), false);

					// Modify the strength of the signal
					if (fabs(simulate_SNR - 1.) > 0.000001)
					{
						expimg() *= simulate_SNR;
					}

					img() += expimg();

				}

				img.setSamplingRateInHeader(angpix);
				if (do_3d_rot)
				{
					fn_img.compose(fn_out, imgno+1,"mrc");
					img.write(fn_img, -1, false, WRITE_OVERWRITE, write_float16 ? Float16: Float);
				}
				else
				{
					if (do_overwrite_exp)
					{
						DataType dt = static_cast<DataType>(expimg.dataType());
						img.write(fn_expimg, -1, false, WRITE_REPLACE, dt);
					}
					else
					{
						// Write this particle to the stack on disc
						// First particle: write stack in overwrite mode, from then on just append to it
						fn_img.compose(imgno+1,fn_out+".mrcs");
						if (imgno == 0)
							img.write(fn_img, -1, false, WRITE_OVERWRITE, write_float16 ? Float16: Float);
						else
							img.write(fn_img, -1, false, WRITE_APPEND, write_float16 ? Float16: Float);
					}
				}

				// Set the image name to the output STAR file
				DFo.addObject(MDang.getObject());

				if (do_overwrite_exp)
					DFo.setValue(EMDL_IMAGE_NAME, fn_expimg);
				else
					DFo.setValue(EMDL_IMAGE_NAME, fn_img);

				if (do_simulate)
				{
					DFo.setValue(EMDL_ORIENT_ROT, rot);
					DFo.setValue(EMDL_ORIENT_TILT, tilt);
					DFo.setValue(EMDL_ORIENT_PSI, psi);
					DFo.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, xoff * angpix);
					DFo.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, yoff * angpix);
					if (do_3d_rot)
						DFo.setValue(EMDL_ORIENT_ORIGIN_Z_ANGSTROM, zoff * angpix);
				}

				if (imgno%60==0) progress_bar(imgno);
				imgno++;
			}
			} // end else (!do_3d_rot && !do_overwrite_exp)
			progress_bar(MDang.numberOfObjects());

			// Write out STAR file with all information
			fn_img = fn_out + ".star";
			obsModel.save(DFo, fn_img);
			std::cout<<" Done writing "<<imgno<<" images in "<<fn_img<<std::endl;

		} // end else do_only_one
	}// end project function
};

int main(int argc, char *argv[])
{
	time_config();
	project_parameters prm;

	try
	{
		prm.read(argc, argv);
		prm.project();
	}
	catch (RelionError XE)
	{
	        //prm.usage();
        	std::cerr << XE;
	        return RELION_EXIT_FAILURE;
	}

	return RELION_EXIT_SUCCESS;
}
