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
#ifndef SRC_RECONSTRUCTOR_H_
#define SRC_RECONSTRUCTOR_H_

#include <src/backprojector.h>
#include <src/funcs.h>
#include <src/ctf.h>
#include <src/args.h>
#include <src/error.h>
#include <src/euler.h>
#include <src/time.h>
#include <src/ml_model.h>
#include <src/jaz/single_particle/obs_model.h>

class Reconstructor
{
public:
	// I/O Parser
	IOParser parser;

	FileName fn_out, fn_sel, fn_img, fn_sym, fn_sub, fn_fsc, fn_debug, fn_noise, image_path;

	MetaDataTable DF;
	ObservationModel obsModel;
	MlModel model;

	int r_max, r_min_nn, blob_order, ref_dim, interpolator, iter,
	    debug_ori_size, debug_size,
	    ctf_dim, nr_helical_asu, newbox, width_mask_edge, nr_sectors, subset, chosen_class,
	    data_dim, output_boxsize, verb, nr_threads;

	RFLOAT blob_radius, blob_alpha, angular_error, shift_error, angpix, maxres,
	       helical_rise, helical_twist;

	bool do_ctf, ctf_phase_flipped, only_flip_phases, intact_ctf_first_peak,
	     do_fom_weighting, do_3d_rot, do_reconstruct_ctf, do_ewald, skip_weighting, skip_mask, do_debug,
	     do_ignore_optics, skip_subtomo_correction, normalised_subtomo, ctf3d_squared, is_tomo;


	bool skip_gridding, do_reconstruct_ctf2, do_reconstruct_meas, is_reverse, read_weights, do_external_reconstruct;

	// GPU acceleration options (opt-in via --gpu or RELION_RECONSTRUCT_GPU=1)
	bool do_gpu;
	std::string gpu_ids;
	int recon_gpu_id;
	size_t min_free_gpu_bytes;

	float padding_factor, mask_diameter;

	// All backprojectors needed for parallel reconstruction
	BackProjector backprojector;

	// A single projector is needed for parallel reconstruction
	Projector projector;

	// Reusable per-thread / per-loop scratch buffers to avoid recreating FFTW plans per particle
	struct BackprojectScratch
	{
		FourierTransformer transformer;
		Image<RFLOAT> img;
		MultidimArray<Complex> Fsub, F2D, F2DP, F2DQ;
		MultidimArray<RFLOAT> Fctf, FstMulti;
	};

public:
	/** Empty constructor
	 *
	 * A default Projector is created.
	 *
	 * @code
	 * Projector PPref;
	 * @endcode
	 */
	Reconstructor()
		: r_max(-1), r_min_nn(10), blob_order(0), ref_dim(3), interpolator(TRILINEAR), iter(10),
		  debug_ori_size(1), debug_size(1), ctf_dim(-1), nr_helical_asu(1), newbox(-1),
		  width_mask_edge(3), nr_sectors(2), subset(-1), chosen_class(-1),
		  data_dim(2), output_boxsize(0), verb(1), nr_threads(1),
		  blob_radius(1.9), blob_alpha(15.), angular_error(0.), shift_error(0.), angpix(-1.), maxres(-1.),
		  helical_rise(0.), helical_twist(0.),
		  do_ctf(false), ctf_phase_flipped(false), only_flip_phases(false), intact_ctf_first_peak(false),
		  do_fom_weighting(false), do_3d_rot(false), do_reconstruct_ctf(false), do_ewald(false),
		  skip_weighting(false), skip_mask(false), do_debug(false), do_ignore_optics(false),
		  skip_subtomo_correction(false), normalised_subtomo(false), ctf3d_squared(true), is_tomo(false),
		  skip_gridding(true), do_reconstruct_ctf2(false), do_reconstruct_meas(false),
		  is_reverse(false), read_weights(false), do_external_reconstruct(false),
		  do_gpu(false), gpu_ids("default"), recon_gpu_id(0), min_free_gpu_bytes(0),
		  padding_factor(2.f), mask_diameter(-1.f)
	{ }

	// Read command line arguments
	void read(int argc, char **argv);

	// Print usage instructions
	void usage();

	// Initialize FFTW threading and OpenMP thread count
	void initThreading();

	// Resolve target CUDA device for this process/rank (no CUDA calls if !do_gpu)
	void resolveGpuDevice(int rank = 0);

	// Initialise some stuff after reading
	void initialise();

	// Execute
	void run();

	// Reconstruct with debug arrays
	void readDebugArrays();

	// Loop over all particles to be back-projected
	void backproject(int rank = 0, int size = 1);

	// For parallelisation purposes
	void backprojectOneParticle(long int ipart);

	// Internal worker using reusable scratch buffers and optional pre-decoded 2D image
	void backprojectOneParticleWithScratch(long int ipart, BackprojectScratch &sc,
	                                       const RFLOAT *preloaded_img = NULL,
	                                       int preloaded_nx = 0, int preloaded_ny = 0,
	                                       bool thread_safe = false,
	                                       BPrefHybridContext *hybrid_ctx = NULL,
	                                       int hybrid_tid = 0);

	// perform the gridding reconstruction
	void reconstruct();

	void applyCTFPandCTFQ(MultidimArray<Complex> &Fin, CTF &ctf, FourierTransformer &transformer,
	                      MultidimArray<Complex> &outP, MultidimArray<Complex> &outQ, bool skip_mask=false);
};

#endif /* SRC_RECONSTRUCTOR_H_ */
