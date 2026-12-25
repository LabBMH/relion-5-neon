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

#include <src/image.h>
#include <src/fftw.h>
#include <src/funcs.h>
#include <src/ctf.h>
#include <src/args.h>
#include <src/error.h>
#include <src/euler.h>
#include <src/time.h>
#include <src/mrcs_reader.h>
#include <src/mrcs_writer.h>
#include <src/jaz/single_particle/obs_model.h>
#include <algorithm>
#include <atomic>
#include <exception>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

// TODO: set pixel sizes in the outputs

class stack_create_parameters
{
	public:
   	FileName fn_star, fn_root;
	MetaDataTable MD;
	// I/O Parser
	IOParser parser;
	bool do_split_per_micrograph, do_apply_trans, do_apply_trans_only, do_ignore_optics, do_one_by_one, do_float16;
	int nr_threads;
	ObservationModel obsModel;

	void usage()
	{
		parser.writeUsage(std::cerr);
	}

	void read(int argc, char **argv)
	{
		parser.setCommandLine(argc, argv);

		int general_section = parser.addSection("General options");
		fn_star = parser.getOption("--i", "Input STAR file with the images (as rlnImageName) to be saved in a stack");
		fn_root = parser.getOption("--o", "Output rootname","output");
		do_split_per_micrograph = parser.checkOption("--split_per_micrograph", "Write out separate stacks for each micrograph (needs rlnMicrographName in STAR file)");
		do_apply_trans = parser.checkOption("--apply_transformation", "Apply the inplane-transformations (needs _rlnOriginX/Y and _rlnAnglePsi in STAR file) by real space interpolation");
		do_apply_trans_only = parser.checkOption("--apply_rounded_offsets_only", "Apply the rounded translations only (so-recentering without interpolation; needs _rlnOriginX/Y in STAR file)");
		do_ignore_optics = parser.checkOption("--ignore_optics", "Ignore optics groups. This allows you to read and write RELION 3.0 STAR files but does NOT allow you to convert 3.1 STAR files back to the 3.0 format.");
		do_one_by_one = parser.checkOption("--one_by_one", "Write particles one by one. This saves memory but can be slower.");
        do_float16 = parser.checkOption("--float16", "Write images in 16bit float format (default is 32bit).");
		nr_threads = textToInteger(parser.getOption("--j", "Number of threads to use for image transformations", "1"));
		if (nr_threads < 1) nr_threads = 1;

		if (do_apply_trans)
			std::cerr << "WARNING: --apply_transformation uses real space interpolation. It also invalidates CTF parameters (e.g. beam tilt & astigmatism). This can degrade the resolution. USE WITH CARE!!" << std::endl;

		// Check for errors in the command-line option
		if (parser.checkForErrors())
    			REPORT_ERROR("Errors encountered on the command line, exiting...");

		relionInitCpuThreading(nr_threads);
	}

	void run()
	{
		if (do_ignore_optics && (do_apply_trans || do_apply_trans_only))
			REPORT_ERROR("ERROR: you cannot ignore optics and apply transformations");

		if (do_ignore_optics) MD.read(fn_star);
		else ObservationModel::loadSafely(fn_star, obsModel, MD, "particles");

		// Check for rlnImageName label
		if (!MD.containsLabel(EMDL_IMAGE_NAME))
			REPORT_ERROR("ERROR: Input STAR file does not contain the rlnImageName label. Aren't you reading RELION 3.1 STAR files with --ignore_optics?");

		if (do_split_per_micrograph && !MD.containsLabel(EMDL_MICROGRAPH_NAME))
			REPORT_ERROR("ERROR: Input STAR file does not contain the rlnMicrographName label");

		Image<RFLOAT> in;
		FileName fn_img, fn_mic;
		std::vector<FileName> fn_mics;
		std::vector<std::vector<long int>> mic_rows;
		std::unordered_map<std::string, size_t> mic_map;

		// First get number of images, their size, and O(N) micrograph grouping
		long int total_ndim = static_cast<long int>(MD.numberOfObjects());
		int xdim = 0, ydim = 0, zdim = 0;
		if (total_ndim > 0)
		{
			MD.getValue(EMDL_IMAGE_NAME, fn_img, 0);
			in.read(fn_img);
			xdim = XSIZE(in());
			ydim = YSIZE(in());
			zdim = ZSIZE(in());
		}

		if (do_split_per_micrograph)
		{
			for (long int row = 0; row < total_ndim; row++)
			{
				MD.getValue(EMDL_MICROGRAPH_NAME, fn_mic, row);
				auto it = mic_map.find(fn_mic);
				if (it == mic_map.end())
				{
					const size_t idx = fn_mics.size();
					mic_map.emplace(fn_mic, idx);
					fn_mics.push_back(fn_mic);
					mic_rows.push_back(std::vector<long int>{row});
				}
				else
				{
					mic_rows[it->second].push_back(row);
				}
			}
		}
		else
		{
			fn_mics.push_back("");
			mic_rows.emplace_back(static_cast<size_t>(total_ndim));
			for (long int row = 0; row < total_ndim; row++)
				mic_rows[0][static_cast<size_t>(row)] = row;
		}

		// Persistent LRU FD cache for MrcsFastReader across all output stacks
		MrcsFastReader::MrcsFdCache fd_cache;
		const bool use_fast_2d_stream = (total_ndim > 0 && zdim == 1 && xdim > 0 && ydim > 0);
		const size_t slice_rfloat_bytes = static_cast<size_t>(xdim) * static_cast<size_t>(ydim) * sizeof(RFLOAT);
		const size_t batch_size = (slice_rfloat_bytes > 0)
		                              ? std::max<size_t>(1, std::min<size_t>(128, (16ULL << 20) / slice_rfloat_bytes))
		                              : 64;

		// Loop over all micrographs (or single combined stack)
		for (size_t m = 0; m < fn_mics.size(); m++)
		{
			const std::vector<long int> &rows = mic_rows[m];
			const long int ndim = static_cast<long int>(rows.size());
			fn_mic = fn_mics[m];

			FileName fn_out;
			if (do_split_per_micrograph)
			{
				// Remove any extensions from micrograph names....
				fn_out = fn_root + "_" + fn_mic.withoutExtension() + ".mrcs";
			}
			else
				fn_out = fn_root + ".mrcs";

			// Make all output directories if necessary
			if (fn_out.contains("/"))
			{
				mktree(fn_out.beforeLastOf("/"));
			}

			if (use_fast_2d_stream)
			{
				// Bounded-RAM streaming 2D stack path via MrcsFastReader + atomic MrcsBufferedStackWriter
				// (eliminates OOM on large stacks & WRITE_APPEND storms; matches stock header angpix:
				//  first-image samplingRateX when --one_by_one, 1.0 otherwise).
				double header_angpix = 1.0;
				if (do_one_by_one && ndim > 0)
				{
					FileName fn_first;
					MD.getValue(EMDL_IMAGE_NAME, fn_first, rows[0]);
					Image<RFLOAT> first_hdr;
					first_hdr.read(fn_first, false);
					const double sr = static_cast<double>(first_hdr.samplingRateX());
					if (sr > 0.0)
						header_angpix = sr;
				}
				relion_io::MrcsBufferedStackWriter writer;
				writer.open(fn_out, xdim, ydim, header_angpix, do_float16,
				            relion_io::MrcsBufferedStackWriter::StatsMode::GLOBAL_STDDEV,
				            8ULL << 20);

				std::vector<MultidimArray<RFLOAT>> batch_imgs(batch_size);
				std::vector<uint8_t> batch_loaded(batch_size, 0);
				std::vector<FileName> batch_fn_imgs(batch_size);
				std::vector<RFLOAT> batch_ori_xoff(batch_size, 0.0), batch_ori_yoff(batch_size, 0.0), batch_ori_psi(batch_size, 0.0);
				std::vector<RFLOAT> batch_angpix(batch_size, 1.0);
				std::vector<RFLOAT> batch_xoff(batch_size, 0.0), batch_yoff(batch_size, 0.0), batch_psi(batch_size, 0.0);
				std::vector<uint8_t> raw_scratch;

				struct StackBatch
				{
					FileName fn_stack;
					std::vector<MrcsFastReader::SliceRequest> reqs;
				};

				init_progress_bar(ndim);
				for (long int b0 = 0; b0 < ndim; b0 += static_cast<long int>(batch_size))
				{
					const long int b1 = std::min(ndim, b0 + static_cast<long int>(batch_size));
					const size_t bn = static_cast<size_t>(b1 - b0);

					std::vector<StackBatch> stack_batches;
					std::unordered_map<std::string, size_t> sb_map;

					for (size_t k = 0; k < bn; k++)
					{
						const long int row = rows[static_cast<size_t>(b0) + k];
						batch_loaded[k] = 0;
						MD.getValue(EMDL_IMAGE_NAME, batch_fn_imgs[k], row);

						if (do_apply_trans || do_apply_trans_only)
						{
							int optics_group = 1;
							MD.getValue(EMDL_IMAGE_OPTICS_GROUP, optics_group, row);
							optics_group--;
							const RFLOAT angpix = do_ignore_optics ? RFLOAT(1.0) : obsModel.getPixelSize(optics_group);
							batch_angpix[k] = angpix;
							RFLOAT ox = 0., oy = 0., opsi = 0.;
							MD.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, ox, row);
							MD.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, oy, row);
							MD.getValue(EMDL_ORIENT_PSI, opsi, row);
							ox /= angpix;
							oy /= angpix;
							batch_ori_xoff[k] = ox;
							batch_ori_yoff[k] = oy;
							batch_ori_psi[k] = opsi;
							if (do_apply_trans_only)
							{
								batch_xoff[k] = ROUND(ox);
								batch_yoff[k] = ROUND(oy);
								batch_psi[k] = 0.;
							}
							else
							{
								batch_xoff[k] = ox;
								batch_yoff[k] = oy;
								batch_psi[k] = opsi;
							}
						}

						long int imgno = 0;
						FileName fn_stack;
						batch_fn_imgs[k].decompose(imgno, fn_stack);
						if (MrcsFastReader::isFastMrcsEligible(fn_stack, imgno))
						{
							auto it = sb_map.find(fn_stack);
							size_t gidx;
							if (it == sb_map.end())
							{
								gidx = stack_batches.size();
								sb_map.emplace(fn_stack, gidx);
								stack_batches.push_back(StackBatch{fn_stack, {}});
							}
							else
							{
								gidx = it->second;
							}
							stack_batches[gidx].reqs.push_back(MrcsFastReader::SliceRequest{imgno - 1, k});
						}
					}

					// Coalesced sequential fast reads per source stack
					for (size_t g = 0; g < stack_batches.size(); g++)
					{
						auto &reqs = stack_batches[g].reqs;
						std::sort(reqs.begin(), reqs.end(),
							[](const MrcsFastReader::SliceRequest &a, const MrcsFastReader::SliceRequest &b) {
								return a.slice_idx < b.slice_idx;
							});
						MrcsFastReader::readSortedStackRaw(
							stack_batches[g].fn_stack,
							reqs,
							raw_scratch,
							[&](size_t k, const uint8_t *raw_slice, const MrcsFastReader::MrcsStackMeta &meta) -> bool
							{
								if (meta.nx != xdim || meta.ny != ydim)
									return false;
								batch_imgs[k].resizeNoCp(1, 1, ydim, xdim);
								const size_t npix = static_cast<size_t>(xdim) * static_cast<size_t>(ydim);
								MrcsFastReader::decodeSlice<RFLOAT>(raw_slice, npix, meta.mode, meta.swap, MULTIDIM_ARRAY(batch_imgs[k]));
								batch_loaded[k] = 1;
								return true;
							},
							false,
							(8ULL << 20),
							&fd_cache);
					}

					// Fallback read for non-MRCS or mismatched slices
					for (size_t k = 0; k < bn; k++)
					{
						if (!batch_loaded[k])
						{
							Image<RFLOAT> tmp;
							tmp.read(batch_fn_imgs[k]);
							if (XSIZE(tmp()) != xdim || YSIZE(tmp()) != ydim || ZSIZE(tmp()) != 1)
								REPORT_ERROR("ERROR: inconsistent image dimensions in stack_create input: " + batch_fn_imgs[k]);
							batch_imgs[k] = tmp();
							batch_loaded[k] = 1;
						}
					}

					// Optional OpenMP-parallel in-plane transformations
					if (do_apply_trans || do_apply_trans_only)
					{
						std::atomic<bool> has_error(false);
						std::exception_ptr caught_ex;

						#pragma omp parallel for schedule(static) num_threads(nr_threads) if(nr_threads > 1 && bn > 1)
						for (size_t k = 0; k < bn; k++)
						{
							if (has_error.load(std::memory_order_relaxed))
								continue;
							try
							{
								const RFLOAT psi = batch_psi[k];
								const RFLOAT xoff = batch_xoff[k];
								const RFLOAT yoff = batch_yoff[k];
								Matrix2D<RFLOAT> A;
								rotation2DMatrix(psi, A);
								MAT_ELEM(A, 0, 2) = COSD(psi) * xoff - SIND(psi) * yoff;
								MAT_ELEM(A, 1, 2) = COSD(psi) * yoff + SIND(psi) * xoff;
								selfApplyGeometry(batch_imgs[k], A, IS_NOT_INV, DONT_WRAP);
							}
							catch (...)
							{
								#pragma omp critical(stack_create_err)
								{
									if (!has_error.load(std::memory_order_relaxed))
									{
										caught_ex = std::current_exception();
										has_error.store(true, std::memory_order_relaxed);
									}
								}
							}
						}

						if (caught_ex)
							std::rethrow_exception(caught_ex);

						for (size_t k = 0; k < bn; k++)
						{
							const long int row = rows[static_cast<size_t>(b0) + k];
							MD.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, (batch_ori_xoff[k] - batch_xoff[k]) * batch_angpix[k], row);
							MD.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, (batch_ori_yoff[k] - batch_yoff[k]) * batch_angpix[k], row);
							MD.setValue(EMDL_ORIENT_PSI, batch_ori_psi[k] - batch_psi[k], row);
						}
					}

					// Sequential buffered append & STAR path update
					for (size_t k = 0; k < bn; k++)
					{
						const long int out_n = b0 + static_cast<long int>(k);
						const long int row = rows[static_cast<size_t>(out_n)];
						FileName fn_new_img;
						fn_new_img.compose(out_n + 1, fn_out);
						MD.setValue(EMDL_IMAGE_NAME, fn_new_img, row);
#ifdef RELION_SINGLE_PRECISION
						writer.appendSliceFromFP32(MULTIDIM_ARRAY(batch_imgs[k]));
#else
						writer.appendSliceFromFP64(MULTIDIM_ARRAY(batch_imgs[k]));
#endif
						if ((out_n + 1) % 100 == 0) progress_bar(out_n + 1);
					}
				}
				progress_bar(ndim);
				fd_cache.clear();
				writer.finalize();
				std::cout << "Written out: " << fn_out << std::endl;
				continue;
			}

			// Stock path for 3D volumes (zdim > 1) or empty stacks
			Image<RFLOAT> out;

			if (!do_one_by_one)
			{
				// Resize the output image
				std::cout << "Resizing the output stack to "<< ndim<<" images of size: "<<xdim<<"x"<<ydim<<"x"<<zdim << std::endl;
				RFLOAT Gb = (RFLOAT)ndim * zdim * ydim * xdim * sizeof(RFLOAT) / (1024. * 1024. * 1024.);
				std::cout << "This will require " << Gb << "Gb of memory...." << std::endl;
				std::cout << "If this runs out of memory, please try --one_by_one." << std::endl;
				out().reshape(ndim, zdim, ydim, xdim);
				// NOTE: MultidimArray::reshape takes NZYX, while Image constructor takes XYZN !!
			}

			long int n = 0;
			init_progress_bar(ndim);
			for (size_t ridx = 0; ridx < rows.size(); ridx++)
			{
				const long int row = rows[ridx];
				int optics_group = 1;
				MD.getValue(EMDL_IMAGE_OPTICS_GROUP, optics_group, row);
				optics_group--;
				RFLOAT angpix;
				if (do_ignore_optics) angpix = 1.0;
				else angpix = obsModel.getPixelSize(optics_group);

				MD.getValue(EMDL_IMAGE_NAME, fn_img, row);
				in.read(fn_img);

				if (do_apply_trans || do_apply_trans_only)
				{
					RFLOAT xoff, ori_xoff;
					RFLOAT yoff, ori_yoff;
					RFLOAT psi, ori_psi;
					MD.getValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, ori_xoff, row);
					MD.getValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, ori_yoff, row);
					MD.getValue(EMDL_ORIENT_PSI, ori_psi, row);
					ori_xoff /= angpix;
					ori_yoff /= angpix;

					if (do_apply_trans_only)
					{
						xoff = ROUND(ori_xoff);
						yoff = ROUND(ori_yoff);
						psi = 0.;
					}
					else
					{
						xoff = ori_xoff;
						yoff = ori_yoff;
						psi = ori_psi;
					}

					// Apply the actual transformation
					Matrix2D<RFLOAT> A;
					rotation2DMatrix(psi, A);
					MAT_ELEM(A, 0, 2) = COSD(psi) * xoff - SIND(psi) * yoff;
					MAT_ELEM(A, 1, 2) = COSD(psi) * yoff + SIND(psi) * xoff;
					selfApplyGeometry(in(), A, IS_NOT_INV, DONT_WRAP);

					MD.setValue(EMDL_ORIENT_ORIGIN_X_ANGSTROM, (ori_xoff - xoff)*angpix, row);
					MD.setValue(EMDL_ORIENT_ORIGIN_Y_ANGSTROM, (ori_yoff - yoff)*angpix, row);
					MD.setValue(EMDL_ORIENT_PSI, ori_psi - psi, row);
				}
				FileName fn_new_img;
				fn_new_img.compose(n+1, fn_out);
				MD.setValue(EMDL_IMAGE_NAME, fn_new_img, row);

				if (!do_one_by_one)
				{
					out().setImage(n, in());
				}
				else
				{
					if (n == 0)
						in.write(fn_new_img, -1, false, WRITE_OVERWRITE, do_float16 ? Float16: Float);
					else
						in.write(fn_new_img, -1, true, WRITE_APPEND, do_float16 ? Float16: Float);
				}

				n++;
				if (n%100==0) progress_bar(n);
			}
			progress_bar(ndim);

			if (!do_one_by_one)
				out.write(fn_out, -1, true, WRITE_OVERWRITE, do_float16 ? Float16: Float);
			std::cout << "Written out: " << fn_out << std::endl;
		}

		if (do_ignore_optics) MD.write(fn_root+".star");
		else obsModel.save(MD, fn_root+".star", "particles");
		std::cout << "Written out: " << fn_root << ".star" << std::endl;
		std::cout << "Done!" <<std::endl;
	}
};


int main(int argc, char *argv[])
{
	stack_create_parameters prm;

	try
	{
		prm.read(argc, argv);
		prm.run();
	}
	catch (RelionError XE)
	{
		std::cerr << XE;
		//prm.usage();
		return RELION_EXIT_FAILURE;
	}
	return RELION_EXIT_SUCCESS;
}

