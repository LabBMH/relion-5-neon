/***************************************************************************
 *
 * Author: "Jasenko Zivanov & Sjors H.W. Scheres"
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

#include "ctf_refiner_mpi.h"

#include <algorithm>
#include <climits>
#include <vector>

namespace
{

template <typename T>
void mpiReduceSumChunked(T* buf, size_t count, MPI_Datatype mpi_type, bool is_leader)
{
	if (!buf || count == 0)
		return;
	const size_t max_chunk = (1ULL << 28); // safely below INT_MAX
	size_t off = 0;
	while (off < count)
	{
		const int n = static_cast<int>(std::min(max_chunk, count - off));
		if (is_leader)
		{
			MPI_Reduce(MPI_IN_PLACE, buf + off, n, mpi_type, MPI_SUM, 0, MPI_COMM_WORLD);
		}
		else
		{
			MPI_Reduce(buf + off, nullptr, n, mpi_type, MPI_SUM, 0, MPI_COMM_WORLD);
		}
		off += static_cast<size_t>(n);
	}
}

} // anonymous namespace

void CtfRefinerMpi::abortJob()
{
	MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
}

void CtfRefinerMpi::read(int argc, char **argv)
{
    // Define a new MpiNode
    node = new MpiNode(argc, argv);

    // Expose rank & size to base CtfRefiner before read()/init() (for GPU assignment & logging)
    mpi_rank = node->rank;
    mpi_size = node->size;

    // First read in non-parallelisation-dependent variables
    CtfRefiner::read(argc, argv);

    // Don't put any output to screen for mpi followers
    verb = (node->isLeader()) ? verb : 0;

    // Possibly also read parallelisation-dependent variables here
	if (node->size < 2)
	{
		REPORT_ERROR_STR("CtfRefinerMpi::read ERROR: this program needs to be run "
						 << "with at least two MPI processes!");
	}

    // Print out MPI info
	printMpiNodesMachineNames(*node);
}

void CtfRefinerMpi::run()
{
	const long total_nr_micrographs = static_cast<long>(unfinishedMdts.size());
	const int n_ranks = node->size;
	const int my_rank = node->rank;
	const bool is_leader = node->isLeader();

	// Deterministic greedy Longest-Processing-Time (LPT) partitioning by particle count.
	// Zero MPI communication: every rank computes the exact same balanced assignment.
	std::vector<std::vector<long>> rank_to_mgs(n_ranks);
	if (total_nr_micrographs > 0)
	{
		std::vector<long> order(total_nr_micrographs);
		for (long g = 0; g < total_nr_micrographs; g++)
			order[g] = g;

		std::stable_sort(order.begin(), order.end(),
			[&](long a, long b)
			{
				return unfinishedMdts[a].numberOfObjects() > unfinishedMdts[b].numberOfObjects();
			});

		std::vector<long long> rank_load(n_ranks, 0);
		for (long idx = 0; idx < total_nr_micrographs; idx++)
		{
			const long g = order[idx];
			int best_r = 0;
			long long best_load = rank_load[0];
			for (int r = 1; r < n_ranks; r++)
			{
				if (rank_load[r] < best_load)
				{
					best_load = rank_load[r];
					best_r = r;
				}
			}
			rank_to_mgs[best_r].push_back(g);
			rank_load[best_r] += unfinishedMdts[g].numberOfObjects();
		}

		// Sort each rank's assigned micrograph indices ascending for sequential I/O & dir locality
		for (int r = 0; r < n_ranks; r++)
		{
			std::sort(rank_to_mgs[r].begin(), rank_to_mgs[r].end());
		}
	}

	const bool any_fit = do_defocus_fit || do_bfac_fit || do_tilt_fit || do_aberr_fit || do_mag_fit;
	if (any_fit)
	{
		processMicrographList(rank_to_mgs[my_rank]);
	}

	// RAM-mode MPI reductions: MUST execute unconditionally across ALL MPI ranks BEFORE finalise()!
	if (!write_temp_files && any_fit)
	{
		// 1. Gather all 7 potentially-modified per-particle CTF columns to rank 0
		if (do_defocus_fit || do_bfac_fit)
		{
			static const EMDLabel ctf_labels[7] = {
				EMDL_CTF_PHASESHIFT,
				EMDL_CTF_DEFOCUSU,
				EMDL_CTF_DEFOCUSV,
				EMDL_CTF_DEFOCUS_ANGLE,
				EMDL_CTF_CS,
				EMDL_CTF_BFACTOR,
				EMDL_CTF_SCALEFACTOR
			};

			std::vector<long long> rank_parts(n_ranks, 0);
			long long total_parts = 0;
			for (int r = 0; r < n_ranks; r++)
			{
				long long cnt = 0;
				for (long g : rank_to_mgs[r])
					cnt += unfinishedMdts[g].numberOfObjects();
				rank_parts[r] = cnt;
				total_parts += cnt;
			}

			if (total_parts > 0)
			{
				const long long my_parts = rank_parts[my_rank];
				std::vector<double> send_vals(static_cast<size_t>(my_parts) * 7ULL, 0.0);
				std::vector<unsigned char> send_mask(static_cast<size_t>(my_parts), 0);

				size_t local_idx = 0;
				for (long g : rank_to_mgs[my_rank])
				{
					const MetaDataTable& mdt = unfinishedMdts[g];
					const long pc = mdt.numberOfObjects();
					bool has_col[7];
					for (int c = 0; c < 7; c++)
						has_col[c] = mdt.containsLabel(ctf_labels[c]);

					for (long p = 0; p < pc; p++)
					{
						unsigned char mask = 0;
						for (int c = 0; c < 7; c++)
						{
							if (has_col[c])
							{
								double v = 0.0;
								mdt.getValue(ctf_labels[c], v, p);
								send_vals[local_idx * 7ULL + static_cast<size_t>(c)] = v;
								mask |= static_cast<unsigned char>(1u << c);
							}
						}
						send_mask[local_idx] = mask;
						local_idx++;
					}
				}

				if (total_parts <= 300000000LL)
				{
					std::vector<int> mask_counts(n_ranks, 0), mask_displs(n_ranks, 0);
					std::vector<int> val_counts(n_ranks, 0), val_displs(n_ranks, 0);
					int cur_m = 0, cur_v = 0;
					for (int r = 0; r < n_ranks; r++)
					{
						mask_counts[r] = static_cast<int>(rank_parts[r]);
						mask_displs[r] = cur_m;
						cur_m += mask_counts[r];

						val_counts[r] = static_cast<int>(rank_parts[r] * 7LL);
						val_displs[r] = cur_v;
						cur_v += val_counts[r];
					}

					std::vector<unsigned char> recv_mask;
					std::vector<double> recv_vals;
					if (is_leader)
					{
						recv_mask.resize(static_cast<size_t>(total_parts), 0);
						recv_vals.resize(static_cast<size_t>(total_parts) * 7ULL, 0.0);
					}

					unsigned char dummy_mask = 0;
					double dummy_val = 0.0;
					MPI_Gatherv(
						send_mask.empty() ? &dummy_mask : send_mask.data(),
						mask_counts[my_rank], MPI_UNSIGNED_CHAR,
						is_leader ? recv_mask.data() : nullptr,
						mask_counts.data(), mask_displs.data(), MPI_UNSIGNED_CHAR,
						0, MPI_COMM_WORLD);
					MPI_Gatherv(
						send_vals.empty() ? &dummy_val : send_vals.data(),
						val_counts[my_rank], MPI_DOUBLE,
						is_leader ? recv_vals.data() : nullptr,
						val_counts.data(), val_displs.data(), MPI_DOUBLE,
						0, MPI_COMM_WORLD);

					if (is_leader)
					{
						for (int r = 1; r < n_ranks; r++)
						{
							size_t off = static_cast<size_t>(mask_displs[r]);
							for (long g : rank_to_mgs[r])
							{
								MetaDataTable& mdt = unfinishedMdts[g];
								const long pc = mdt.numberOfObjects();
								for (long p = 0; p < pc; p++)
								{
									const unsigned char mask = recv_mask[off];
									for (int c = 0; c < 7; c++)
									{
										if (mask & static_cast<unsigned char>(1u << c))
										{
											mdt.setValue(ctf_labels[c], recv_vals[off * 7ULL + static_cast<size_t>(c)], p);
										}
									}
									off++;
								}
							}
						}
					}
				}
				else
				{
					// Ultra-large particle count fallback (>300M particles): chunked point-to-point to rank 0
					const size_t max_part_chunk = 32000000ULL;
					if (is_leader)
					{
						for (int r = 1; r < n_ranks; r++)
						{
							const long long r_parts = rank_parts[r];
							if (r_parts <= 0) continue;

							std::vector<unsigned char> r_mask(static_cast<size_t>(r_parts));
							std::vector<double> r_vals(static_cast<size_t>(r_parts) * 7ULL);
							size_t got = 0;
							while (got < static_cast<size_t>(r_parts))
							{
								const int n = static_cast<int>(std::min(max_part_chunk, static_cast<size_t>(r_parts) - got));
								MPI_Recv(r_mask.data() + got, n, MPI_UNSIGNED_CHAR, r, 4101, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
								MPI_Recv(r_vals.data() + got * 7ULL, n * 7, MPI_DOUBLE, r, 4102, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
								got += static_cast<size_t>(n);
							}

							size_t off = 0;
							for (long g : rank_to_mgs[r])
							{
								MetaDataTable& mdt = unfinishedMdts[g];
								const long pc = mdt.numberOfObjects();
								for (long p = 0; p < pc; p++)
								{
									const unsigned char mask = r_mask[off];
									for (int c = 0; c < 7; c++)
									{
										if (mask & static_cast<unsigned char>(1u << c))
										{
											mdt.setValue(ctf_labels[c], r_vals[off * 7ULL + static_cast<size_t>(c)], p);
										}
									}
									off++;
								}
							}
						}
					}
					else if (my_parts > 0)
					{
						size_t sent = 0;
						while (sent < static_cast<size_t>(my_parts))
						{
							const int n = static_cast<int>(std::min(max_part_chunk, static_cast<size_t>(my_parts) - sent));
							MPI_Send(send_mask.data() + sent, n, MPI_UNSIGNED_CHAR, 0, 4101, MPI_COMM_WORLD);
							MPI_Send(send_vals.data() + sent * 7ULL, n * 7, MPI_DOUBLE, 0, 4102, MPI_COMM_WORLD);
							sent += static_cast<size_t>(n);
						}
					}
				}
			}
		}

		// 2. Reduce TiltEstimator per-optics-group RAM accumulators to rank 0
		if (do_tilt_fit)
		{
			static_assert(sizeof(Complex) == 2 * sizeof(RFLOAT),
			              "Complex must be two contiguous RFLOATs for MPI_Reduce");
			auto& used = tiltEstimator.getRamGroupUsed();
			const int ogc = tiltEstimator.getNumOpticsGroups();
			if (ogc > 0 && !used.empty())
			{
				if (is_leader)
					MPI_Reduce(MPI_IN_PLACE, used.data(), ogc, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
				else
					MPI_Reduce(used.data(), nullptr, ogc, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);

				for (int og = 0; og < ogc; og++)
				{
					Complex* xyPtr = nullptr;
					RFLOAT* wPtr = nullptr;
					size_t cnt = 0;
					tiltEstimator.getRamBuffers(og, xyPtr, wPtr, cnt);
					mpiReduceSumChunked(reinterpret_cast<RFLOAT*>(xyPtr), cnt * 2ULL, MY_MPI_DOUBLE, is_leader);
					mpiReduceSumChunked(wPtr, cnt, MY_MPI_DOUBLE, is_leader);
				}
			}
		}

		// 3. Reduce AberrationEstimator per-optics-group RAM accumulators to rank 0
		if (do_aberr_fit)
		{
			auto& used = aberrationEstimator.getRamGroupUsed();
			const int ogc = aberrationEstimator.getNumOpticsGroups();
			if (ogc > 0 && !used.empty())
			{
				if (is_leader)
					MPI_Reduce(MPI_IN_PLACE, used.data(), ogc, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
				else
					MPI_Reduce(used.data(), nullptr, ogc, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);

				for (int og = 0; og < ogc; og++)
				{
					RFLOAT *Axx = nullptr, *Axy = nullptr, *Ayy = nullptr, *bx = nullptr, *by = nullptr;
					size_t cnt = 0;
					aberrationEstimator.getRamBuffers(og, Axx, Axy, Ayy, bx, by, cnt);
					mpiReduceSumChunked(Axx, cnt, MY_MPI_DOUBLE, is_leader);
					mpiReduceSumChunked(Axy, cnt, MY_MPI_DOUBLE, is_leader);
					mpiReduceSumChunked(Ayy, cnt, MY_MPI_DOUBLE, is_leader);
					mpiReduceSumChunked(bx,  cnt, MY_MPI_DOUBLE, is_leader);
					mpiReduceSumChunked(by,  cnt, MY_MPI_DOUBLE, is_leader);
				}
			}
		}

		// 4. Reduce MagnificationEstimator per-optics-group Equation2x2 RAM accumulators to rank 0
		if (do_mag_fit)
		{
			auto& used = magnificationEstimator.getRamGroupUsed();
			const int ogc = magnificationEstimator.getNumOpticsGroups();
			if (ogc > 0 && !used.empty())
			{
				if (is_leader)
					MPI_Reduce(MPI_IN_PLACE, used.data(), ogc, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
				else
					MPI_Reduce(used.data(), nullptr, ogc, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);

				for (int og = 0; og < ogc; og++)
				{
					double* eqPtr = nullptr;
					size_t numDoubles = 0;
					magnificationEstimator.getRamBuffer(og, eqPtr, numDoubles);
					mpiReduceSumChunked(eqPtr, numDoubles, MPI_DOUBLE, is_leader);
				}
			}
		}
	}

    MPI_Barrier(MPI_COMM_WORLD);

    if (is_leader)
    {
		finalise();
    }
}
