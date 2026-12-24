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
 * This complete copyright notice must be included in any revised version of
 * the source code. Additional authorship citations may be added, but existing
 * author citations must be preserved.
 ***************************************************************************/

#include "src/autopicker_mpi.h"
#include "src/mpi_shm_util.h"
#include "src/neon_env.h"
#include "src/topaz_daemon.h"
#ifdef _CUDA_ENABLED
#include "src/acc/cuda/cuda_reconstruct.h"
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <exception>
#include <cstdint>
#include <cstring>
#include <future>
#include <memory>
#include <mutex>
#include <exception>
#include <new>
#include <string>
#include <thread>
#include <vector>

namespace {

// Parse GPU IDs without CUDA runtime (for Topaz when RELION is compiled with -DCUDA=OFF)
bool parseGpuIdsMpiNoCuda(const std::string &gpu_ids, std::vector<int> &devices_out)
{
	devices_out.clear();
	if (gpu_ids.empty() || gpu_ids == "default" || gpu_ids.rfind("--", 0) == 0)
	{
		devices_out.push_back(0);
		return true;
	}
	size_t pos = 0;
	while (pos < gpu_ids.size())
	{
		while (pos < gpu_ids.size() && (gpu_ids[pos] == ':' || gpu_ids[pos] == ',' || gpu_ids[pos] == ' ' || gpu_ids[pos] == '\t'))
			pos++;
		if (pos >= gpu_ids.size())
			break;
		size_t end = pos;
		while (end < gpu_ids.size() && gpu_ids[end] != ':' && gpu_ids[end] != ',' && gpu_ids[end] != ' ' && gpu_ids[end] != '\t')
			end++;
		std::string tok = gpu_ids.substr(pos, end - pos);
		char *eptr = NULL;
		long val = std::strtol(tok.c_str(), &eptr, 10);
		if (eptr != tok.c_str() && *eptr == '\0' && val >= 0)
			devices_out.push_back((int)val);
		pos = end;
	}
	return !devices_out.empty();
}

// Intra-node MPI_Win_allocate_shared dynamic atomic counter with multi-node strided fallback.
// Zero MPI_* calls are made during next() (safe to call from OpenMP/compute threads).
class MpiDynamicWorkCounter
{
public:
	MpiDynamicWorkCounter(long int total_items, int world_rank, int world_size)
		: total_(total_items), rank_(world_rank), size_(world_size),
		  local_rank_(0), local_size_(1), use_shm_(false),
		  shm_comm_(MPI_COMM_NULL), win_(MPI_WIN_NULL),
		  atomic_counter_(NULL), strided_next_(world_rank)
	{
		if (world_size <= 1)
			return;
		MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm_);
		if (shm_comm_ != MPI_COMM_NULL)
		{
			MPI_Comm_rank(shm_comm_, &local_rank_);
			MPI_Comm_size(shm_comm_, &local_size_);
			if (local_size_ == world_size &&
			    relion_mpi::canAllocateSharedWindow(shm_comm_, sizeof(std::atomic<int64_t>)))
			{
				void *base_ptr = NULL;
				MPI_Aint sz = (local_rank_ == 0) ? (MPI_Aint)sizeof(std::atomic<int64_t>) : 0;
				if (MPI_Win_allocate_shared(sz, (int)sizeof(int64_t), MPI_INFO_NULL, shm_comm_, &base_ptr, &win_) != MPI_SUCCESS)
					REPORT_ERROR("MpiDynamicWorkCounter: MPI_Win_allocate_shared failed after pre-flight probe.");
				{
					int disp_unit = 0;
					MPI_Aint qsz = 0;
					void *rank0_ptr = base_ptr;
					if (local_rank_ != 0)
						MPI_Win_shared_query(win_, 0, &qsz, &disp_unit, &rank0_ptr);
					if (local_rank_ == 0)
						new (rank0_ptr) std::atomic<int64_t>(0);
					MPI_Barrier(shm_comm_);
					atomic_counter_ = reinterpret_cast<std::atomic<int64_t>*>(rank0_ptr);
					use_shm_ = true;
				}
			}
		}
	}

	~MpiDynamicWorkCounter()
	{
		if (std::uncaught_exceptions() == 0)
			destroy();
	}

	void disarm()
	{
		win_ = MPI_WIN_NULL;
		shm_comm_ = MPI_COMM_NULL;
		atomic_counter_ = NULL;
		use_shm_ = false;
	}

	void destroy()
	{
		if (win_ != MPI_WIN_NULL)
		{
			MPI_Barrier(shm_comm_);
			MPI_Win_free(&win_);
			win_ = MPI_WIN_NULL;
			atomic_counter_ = NULL;
		}
		if (shm_comm_ != MPI_COMM_NULL)
		{
			MPI_Comm_free(&shm_comm_);
			shm_comm_ = MPI_COMM_NULL;
		}
		use_shm_ = false;
	}

	// Claim next item index in [0, total_). Returns -1 if exhausted.
	long int claimNext()
	{
		if (use_shm_)
		{
			int64_t idx = atomic_counter_->fetch_add(1, std::memory_order_relaxed);
			return (idx < (int64_t)total_) ? (long int)idx : -1L;
		}
		long int idx = strided_next_.fetch_add((long int)size_, std::memory_order_relaxed);
		return (idx < total_) ? idx : -1L;
	}

	// Tail-safe pre-claim for 1-slot async prefetch: only claim ahead when remaining > local_size
	// so one rank never starves sibling ranks at the tail of the job.
	long int tryClaimPrefetch()
	{
		if (use_shm_)
		{
			int64_t cur = atomic_counter_->load(std::memory_order_relaxed);
			if ((int64_t)total_ - cur <= (int64_t)local_size_)
				return -1L;
			int64_t idx = atomic_counter_->fetch_add(1, std::memory_order_relaxed);
			return (idx < (int64_t)total_) ? (long int)idx : -1L;
		}
		return claimNext();
	}

	int localSize() const { return local_size_; }

private:
	long int total_;
	int rank_;
	int size_;
	int local_rank_;
	int local_size_;
	bool use_shm_;
	MPI_Comm shm_comm_;
	MPI_Win win_;
	std::atomic<int64_t> *atomic_counter_;
	std::atomic<long int> strided_next_;
};

} // anonymous namespace

void AutoPickerMpi::read(int argc, char **argv)
{
	// Define a new MpiNode
	node = new MpiNode(argc, argv);

	if (node->isLeader())
		PRINT_VERSION_INFO();

	// First read in non-parallelisation-dependent variables
	AutoPicker::read(argc, argv);

	// Don't put any output to screen for mpi followers
	if (!node->isLeader())
		verb = 0;

	if (do_write_fom_maps && node->isLeader())
		std::cerr << "WARNING : --write_fom_maps is very heavy on disc I/O and is not advised in parallel execution. If possible, using --shrink 0 and lowpass makes I/O less significant." << std::endl;

	// Print out MPI info
	printMpiNodesMachineNames(*node);
}

void AutoPickerMpi::deviceInitialise()
{
	resolved_gpu_devices.clear();
	device_id = -1;
	ranks_on_gpu = 1;
	local_gpu_rank = 0;

	if (!do_gpu)
		return;

	// Encode local GPU eligibility across ranks so all ranks ALWAYS participate in MPI_Allreduce:
	//   2 = GPU eligible and device resolved
	//   1 = CPU fallback by mode/flag/env (never touches CUDA)
	//   0 = no usable GPU device resolved
	int local_gpu_state = 2;
	std::string cpu_fallback_reason;

	if (do_read_fom_maps && !do_topaz_train && !do_topaz_extract)
	{
		local_gpu_state = 1;
		cpu_fallback_reason = "--read_fom_maps runs on CPU";
	}
#ifdef _CUDA_ENABLED
	else if (do_LoG)
	{
		if (do_write_fom_maps)
		{
			local_gpu_state = 1;
			cpu_fallback_reason = "--LoG with --write_fom_maps runs on CPU";
		}
		else if (neon_env::mode("RELION_AUTOPICK_LOG_GPU", 1, 2) == 0)
		{
			local_gpu_state = 1;
			cpu_fallback_reason = neon_env::stockParity()
				? "RELION_STOCK_PARITY=1 (--LoG running on CPU)"
				: "RELION_AUTOPICK_LOG_GPU=0 (--LoG running on CPU)";
		}
	}
#endif

	if (local_gpu_state == 2)
	{
#ifdef _CUDA_ENABLED
		if (!cudaResolveGpuDevices(gpu_ids, resolved_gpu_devices) || resolved_gpu_devices.empty())
		{
			local_gpu_state = 0;
		}
#elif defined _HIP_ENABLED
		int devCount = 0;
		accGPUGetDeviceCount(&devCount);
		std::vector<int> parsed;
		if (devCount > 0 && parseGpuIdsMpiNoCuda(gpu_ids, parsed))
		{
			for (size_t i = 0; i < parsed.size(); i++)
			{
				if (parsed[i] >= 0 && parsed[i] < devCount)
					resolved_gpu_devices.push_back(parsed[i]);
			}
		}
		if (resolved_gpu_devices.empty())
		{
			local_gpu_state = 0;
		}
#else
		if (do_topaz_train || do_topaz_extract)
		{
			if (!parseGpuIdsMpiNoCuda(gpu_ids, resolved_gpu_devices) || resolved_gpu_devices.empty())
			{
				local_gpu_state = 0;
			}
		}
		else
		{
			local_gpu_state = 0;
		}
#endif
	}

	// Synchronize GPU availability across all MPI ranks so heterogeneous nodes or
	// asymmetric env vars never deadlock or diverge between GPU and CPU collective paths.
	int all_gpu_state = 0;
	MPI_Allreduce(&local_gpu_state, &all_gpu_state, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
	if (all_gpu_state < 2)
	{
		if (node->isLeader())
		{
			if (all_gpu_state == 1)
			{
				std::cout << " + NOTE: "
				          << (cpu_fallback_reason.empty() ? std::string("GPU disabled by env/mode on one or more MPI ranks") : cpu_fallback_reason)
				          << "; skipping GPU initialization on all ranks." << std::endl;
			}
#ifdef _CUDA_ENABLED
			else
			{
				std::cerr << " + WARNING: No usable CUDA devices found on one or more MPI ranks for --gpu \"" << gpu_ids
				          << "\"; falling back cleanly to CPU on all ranks (zero silent GPU hijack)." << std::endl;
			}
#endif
		}
		resolved_gpu_devices.clear();
		do_gpu = false;
		device_id = -1;
		return;
	}

	// Safe modulo assignment (fixes OOB segfault on --gpu "0,1" or -np > nr_gpus!)
	device_id = resolved_gpu_devices[(size_t)node->rank % resolved_gpu_devices.size()];
	// Pin this MPI rank strictly to its assigned GPU (prevents shared LoG helpers from creating contexts on sibling ranks' GPUs)
	resolved_gpu_devices.assign(1, device_id);

	// Compute exact ranks_on_gpu and local_gpu_rank across intra-node ranks sharing this physical GPU
	MPI_Comm shm_comm = MPI_COMM_NULL;
	MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm);
	if (shm_comm != MPI_COMM_NULL)
	{
		int local_rank = 0, local_size = 1;
		MPI_Comm_rank(shm_comm, &local_rank);
		MPI_Comm_size(shm_comm, &local_size);

		char my_bus[32];
		std::memset(my_bus, 0, sizeof(my_bus));
#ifdef _CUDA_ENABLED
		if (cudaDeviceGetPCIBusId(my_bus, (int)sizeof(my_bus), device_id) != cudaSuccess || my_bus[0] == '\0')
		{
			cudaGetLastError();
			std::snprintf(my_bus, sizeof(my_bus), "dev:%d", device_id);
		}
#else
		std::snprintf(my_bus, sizeof(my_bus), "dev:%d", device_id);
#endif
		std::vector<char> all_bus((size_t)local_size * 32, '\0');
		MPI_Allgather(my_bus, 32, MPI_CHAR, all_bus.data(), 32, MPI_CHAR, shm_comm);

		int total_same = 0;
		int before_me = 0;
		for (int r = 0; r < local_size; r++)
		{
			if (std::strncmp(my_bus, &all_bus[(size_t)r * 32], 32) == 0)
			{
				if (r < local_rank)
					before_me++;
				total_same++;
			}
		}
		ranks_on_gpu = std::max(1, total_same);
		local_gpu_rank = before_me;
		MPI_Comm_free(&shm_comm);
	}

	for (int follower = 0; follower < node->size; follower++)
	{
		if (follower == node->rank)
		{
			std::cout << " + Using GPU device: " << device_id << " on MPI node: " << node->rank;
			if (ranks_on_gpu > 1)
				std::cout << " (shared by " << ranks_on_gpu << " local ranks)";
			std::cout << std::endl;
			std::cout.flush();
		}
		node->barrierWait();
	}
}

void AutoPickerMpi::trainTopaz()
{
	std::vector<FileName> mic_paths, staged_paths;
	std::string stage_dir;
	bool is_local_stage = false;

	if (node->isLeader())
		stage_dir = prepareTopazTrainStaging(mic_paths, staged_paths, is_local_stage);

	// Check which MPI ranks share rank 0's host (can access rank 0's /dev/shm or $TMPDIR)
	MPI_Comm shm_comm = MPI_COMM_NULL;
	MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm);
	int shm_has_leader = 0;
	if (shm_comm != MPI_COMM_NULL)
	{
		int my_is_leader = node->isLeader() ? 1 : 0;
		MPI_Allreduce(&my_is_leader, &shm_has_leader, 1, MPI_INT, MPI_MAX, shm_comm);
	}

	int is_local_int = is_local_stage ? 1 : 0;
	MPI_Bcast(&is_local_int, 1, MPI_INT, 0, MPI_COMM_WORLD);
	is_local_stage = (is_local_int != 0);

	// Broadcast micrograph/staged path lists from rank 0
	int n_mics = node->isLeader() ? (int)mic_paths.size() : 0;
	MPI_Bcast(&n_mics, 1, MPI_INT, 0, MPI_COMM_WORLD);

	std::string packed_paths;
	if (node->isLeader())
	{
		for (int i = 0; i < n_mics; i++)
		{
			packed_paths += std::string(mic_paths[(size_t)i]);
			packed_paths.push_back('\0');
			packed_paths += std::string(staged_paths[(size_t)i]);
			packed_paths.push_back('\0');
		}
	}
	int packed_len = (int)packed_paths.size();
	MPI_Bcast(&packed_len, 1, MPI_INT, 0, MPI_COMM_WORLD);
	if (!node->isLeader())
		packed_paths.resize((size_t)packed_len);
	if (packed_len > 0)
		MPI_Bcast(&packed_paths[0], packed_len, MPI_CHAR, 0, MPI_COMM_WORLD);

	if (!node->isLeader())
	{
		mic_paths.clear();
		staged_paths.clear();
		mic_paths.reserve((size_t)n_mics);
		staged_paths.reserve((size_t)n_mics);
		size_t pos = 0;
		for (int i = 0; i < n_mics && pos < packed_paths.size(); i++)
		{
			size_t end1 = packed_paths.find('\0', pos);
			if (end1 == std::string::npos) break;
			mic_paths.push_back(FileName(packed_paths.substr(pos, end1 - pos)));
			pos = end1 + 1;
			size_t end2 = packed_paths.find('\0', pos);
			if (end2 == std::string::npos) break;
			staged_paths.push_back(FileName(packed_paths.substr(pos, end2 - pos)));
			pos = end2 + 1;
		}
	}

	// Determine participating ranks for parallel preprocessing
	const bool can_participate = (!is_local_stage) || (shm_has_leader != 0);
	MPI_Comm part_comm = MPI_COMM_NULL;
	MPI_Comm_split(MPI_COMM_WORLD, can_participate ? 1 : MPI_UNDEFINED, node->rank, &part_comm);

	if (can_participate && part_comm != MPI_COMM_NULL)
	{
		int part_rank = 0, part_size = 1;
		MPI_Comm_rank(part_comm, &part_rank);
		MPI_Comm_size(part_comm, &part_size);

		// Cap concurrent NAS readers across participating local ranks
		const int threads_per_rank = std::max(1, std::min(nr_threads, std::max(1, 4 / std::max(1, part_size))));
		#pragma omp parallel for schedule(dynamic, 1) num_threads(threads_per_rank)
		for (int imic = part_rank; imic < n_mics; imic += part_size)
		{
			if (pipeline_control_check_abort_job())
				continue;
			preprocessMicrographTopaz(mic_paths[(size_t)imic], staged_paths[(size_t)imic], topaz_downscale);
		}
		MPI_Comm_free(&part_comm);
	}

	if (shm_comm != MPI_COMM_NULL)
		MPI_Comm_free(&shm_comm);

	MPI_Barrier(MPI_COMM_WORLD);

	if (pipeline_control_check_abort_job())
		MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);

	// Leader launches topaz train using all staged micrographs (and cleans up stage_dir on exit/abort)
	if (node->isLeader())
		executeTopazTrainScript(stage_dir, is_local_stage);

	MPI_Barrier(MPI_COMM_WORLD);
}

void AutoPickerMpi::run()
{
	const long int n_mics = (long int)fn_micrographs.size();
	if (n_mics == 0)
		return;

	// Leader pre-creates all output directories once before parallel MPI work
	if (node->isLeader())
		ensureOutputDirsForMicrographs();
	node->barrierWait();

	MpiDynamicWorkCounter counter(n_mics, node->rank, node->size);

	if (do_topaz_extract && !do_topaz_plot && !TopazDaemonClient::envFlagTrue("RELION_TOPAZ_NO_DAEMON"))
	{
		TopazDaemonClient daemon;
		const int dev = do_gpu ? device_id : -1;
		const std::string model_str = topaz_model.empty() ? std::string("resnet16") : std::string(topaz_model);
		const std::string extra_str = std::string(topaz_additional_args);
		const int py_threads = (dev < 0) ? nr_threads : 0;

		int my_started = daemon.start(std::string(fn_topaz_exe), dev, model_str, extra_str, py_threads, ranks_on_gpu, verb) ? 1 : 0;
		int all_started = 0;
		MPI_Allreduce(&my_started, &all_started, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
		if (!all_started)
		{
			daemon.shutdown();
			if (node->isLeader())
			{
				if (verb > 0)
					std::cerr << " + WARNING: One or more MPI Topaz daemons failed to start; falling back to per-micrograph Topaz CLI extraction." << std::endl;
				mktree(fn_odir + "/proc");
			}
		}
		else
		{
			const int filaments_length_pix = (autopick_helical_segments && helical_tube_length_min > 0)
					? (int)ROUND(helical_tube_length_min / (topaz_downscale * angpix))
					: -1;

			long int my_approx = std::max(1L, n_mics / std::max(1, node->size));
			int barstep = XMIPP_MAX(1, (int)(my_approx / 60));
			if (verb > 0)
			{
				std::cout << " Autopicking ..." << std::endl;
				init_progress_bar(my_approx);
			}

			struct PrefetchResult
			{
				long int imic;
				int nx;
				int ny;
				std::vector<float> pixels;
				std::string err;
			};

			auto launchPrefetch = [this](long int idx) -> std::future<PrefetchResult> {
				return std::async(std::launch::async, [this, idx]() -> PrefetchResult {
					PrefetchResult r;
					r.imic = idx;
					r.nx = 0;
					r.ny = 0;
					try
					{
						preprocessMicrographTopazToBuffer(fn_micrographs[(size_t)idx], topaz_downscale, r.pixels, r.nx, r.ny);
					}
					catch (RelionError &re)
					{
						r.err = re.msg;
					}
					catch (const std::exception &e)
					{
						r.err = e.what();
					}
					return r;
				});
			};

			std::future<PrefetchResult> next_fut;
			bool has_next = false;
			long int processed = 0;
			std::vector<TopazPick> picks;
			std::string err;

			auto drainPrefetch = [&]() {
				if (has_next && next_fut.valid())
				{
					try { next_fut.get(); } catch (...) {}
				}
				has_next = false;
			};

			while (true)
			{
				if (pipeline_control_check_abort_job())
				{
					drainPrefetch();
					counter.disarm();
					TopazDaemonClient::shutdownAll();
					MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
				}

				PrefetchResult cur;
				if (has_next)
				{
					cur = next_fut.get();
					has_next = false;
				}
				else
				{
					long int imic = counter.claimNext();
					if (imic < 0)
						break;
					cur.imic = imic;
					cur.nx = 0;
					cur.ny = 0;
					try
					{
						preprocessMicrographTopazToBuffer(fn_micrographs[(size_t)imic], topaz_downscale, cur.pixels, cur.nx, cur.ny);
					}
					catch (RelionError &re)
					{
						cur.err = re.msg;
					}
					catch (const std::exception &e)
					{
						cur.err = e.what();
					}
				}

				// Tail-safe async prefetch of next micrograph while daemon runs inference + NMS
				long int pref_imic = counter.tryClaimPrefetch();
				if (pref_imic >= 0)
				{
					next_fut = launchPrefetch(pref_imic);
					has_next = true;
				}

				const FileName &fn_mic = fn_micrographs[(size_t)cur.imic];
				if (!cur.err.empty())
				{
					std::cerr << "WARNING: Topaz preprocessing failed for " << fn_mic << ": " << cur.err << std::endl;
				}
				else
				{
					picks.clear();
					err.clear();
					if (!daemon.extractFromBuffer(
							cur.pixels.data(),
							cur.ny,
							cur.nx,
							topaz_radius,
							(double)topaz_threshold,
							(double)topaz_downscale,
							autopick_helical_segments,
							filaments_length_pix,
							"",
							picks,
							err))
					{
						std::cerr << "WARNING: Topaz daemon error on " << fn_mic << ": " << err << std::endl;
					}
					else
					{
						bool wrote = false;
						double sum_fom = 0.0;
						if (!picks.empty())
						{
							FileName fn_pick = getOutputRootName(fn_mic) + "_" + fn_out + ".star";
							wrote = TopazDaemonClient::writeCoordsStarAtomic(fn_pick, picks);
							for (size_t k = 0; k < picks.size(); k++)
								sum_fom += picks[k].score;
						}
						recordLocalPickStat(fn_mic, (long int)picks.size(), sum_fom, wrote, wrote);
					}
				}

				processed++;
				if (verb > 0 && processed % barstep == 0 && processed <= my_approx)
					progress_bar(processed);
			}

			drainPrefetch();
			daemon.shutdown();
			counter.destroy();
			if (verb > 0)
				progress_bar(my_approx);
			return;
		}
		node->barrierWait();
	}
	else if (do_topaz_extract)
	{
		if (node->isLeader())
			mktree(fn_odir + "/proc");
		node->barrierWait();
	}

	if (do_LoG)
	{
		long int my_approx = std::max(1L, n_mics / std::max(1, node->size));
		int barstep = XMIPP_MAX(1, (int)(my_approx / 60));
		if (verb > 0)
		{
			std::cout << " Autopicking ..." << std::endl;
			init_progress_bar(my_approx);
		}

		std::atomic<bool> abort_flag(false);
		std::atomic<bool> has_error(false);
		std::exception_ptr caught_ex;
		std::atomic<long int> processed(0);
		std::mutex stats_mu;
		const int n_thr = std::max(1, nr_threads);

		#pragma omp parallel num_threads(n_thr)
		{
			void *fft_ctx = AutoPicker::createLoGThreadContext();
			while (!abort_flag.load(std::memory_order_relaxed) && !has_error.load(std::memory_order_relaxed))
			{
				if (pipeline_control_check_abort_job())
				{
					abort_flag.store(true, std::memory_order_relaxed);
					break;
				}
				long int imic = counter.claimNext();
				if (imic < 0)
					break;
				try
				{
					PickStatRecord rec;
					rec.ori_imic = -1;
					autoPickLoGOneMicrographCore(fn_micrographs[(size_t)imic], imic, NULL, fft_ctx, &rec);
					long int done = processed.fetch_add(1, std::memory_order_relaxed) + 1;
					{
						std::lock_guard<std::mutex> lk(stats_mu);
						if (rec.ori_imic >= 0)
							local_picked_stats.push_back(rec);
						if (verb > 0 && done % barstep == 0 && done <= my_approx)
							progress_bar(done);
					}
				}
				catch (...)
				{
					std::lock_guard<std::mutex> lk(stats_mu);
					if (!has_error.load(std::memory_order_relaxed))
					{
						caught_ex = std::current_exception();
						has_error.store(true, std::memory_order_relaxed);
					}
					break;
				}
			}
			AutoPicker::destroyLoGThreadContext(fft_ctx);
		}

		if (caught_ex)
		{
			counter.disarm();
			std::rethrow_exception(caught_ex);
		}
		if (abort_flag.load(std::memory_order_relaxed))
		{
			counter.disarm();
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
		}
		counter.destroy();
		if (verb > 0)
			progress_bar(my_approx);
		return;
	}

	// Fallback: Topaz CLI fallback or CPU template matching using dynamic work-stealing
	long int my_approx = std::max(1L, n_mics / std::max(1, node->size));
	int barstep = XMIPP_MAX(1, (int)(my_approx / 60));
	if (verb > 0)
	{
		std::cout << " Autopicking ..." << std::endl;
		init_progress_bar(my_approx);
	}

	long int processed = 0;
	while (true)
	{
		if (pipeline_control_check_abort_job())
		{
			counter.disarm();
			TopazDaemonClient::shutdownAll();
			MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
		}
		long int imic = counter.claimNext();
		if (imic < 0)
			break;

		if (do_topaz_extract)
			autoPickTopazOneMicrograph(fn_micrographs[(size_t)imic], node->rank);
		else
			autoPickOneMicrograph(fn_micrographs[(size_t)imic], imic);

		processed++;
		if (verb > 0 && processed % barstep == 0 && processed <= my_approx)
			progress_bar(processed);
	}

	counter.destroy();
	if (verb > 0)
		progress_bar(my_approx);
}

void AutoPickerMpi::gatherPickStats()
{
	int my_bytes = (int)(local_picked_stats.size() * sizeof(PickStatRecord));
	std::vector<int> recv_bytes;
	std::vector<int> displs;
	int total_bytes = 0;

	if (node->isLeader())
		recv_bytes.resize((size_t)node->size, 0);

	MPI_Gather(&my_bytes, 1, MPI_INT, node->isLeader() ? recv_bytes.data() : NULL, 1, MPI_INT, 0, MPI_COMM_WORLD);

	std::vector<unsigned char> recv_buf;
	if (node->isLeader())
	{
		displs.resize((size_t)node->size, 0);
		for (int r = 0; r < node->size; r++)
		{
			displs[(size_t)r] = total_bytes;
			total_bytes += recv_bytes[(size_t)r];
		}
		recv_buf.resize((size_t)total_bytes);
	}

	unsigned char dummy_byte = 0;
	MPI_Gatherv(
			local_picked_stats.empty() ? reinterpret_cast<const void*>(&dummy_byte) : reinterpret_cast<const void*>(local_picked_stats.data()),
			my_bytes,
			MPI_BYTE,
			node->isLeader() ? (recv_buf.empty() ? reinterpret_cast<void*>(&dummy_byte) : reinterpret_cast<void*>(recv_buf.data())) : NULL,
			node->isLeader() ? recv_bytes.data() : NULL,
			node->isLeader() ? displs.data() : NULL,
			MPI_BYTE,
			0,
			MPI_COMM_WORLD);

	if (node->isLeader() && total_bytes > 0)
	{
		const size_t n_rec = (size_t)total_bytes / sizeof(PickStatRecord);
		picked_stats.resize(n_rec);
		std::memcpy(picked_stats.data(), recv_buf.data(), n_rec * sizeof(PickStatRecord));
	}
}
