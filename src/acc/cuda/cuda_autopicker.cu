#undef ALTCPU
#include <sys/time.h>
#include <stdio.h>
#include <time.h>
#include <math.h>
#include <ctime>
#include <iostream>
#include <fstream>
#include <cuda_runtime.h>
#include <signal.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <exception>
#include <future>
#include <map>
#include <mutex>
#include <new>

#include "src/ml_optimiser.h"
#include "src/acc/acc_ptr.h"
#include "src/acc/acc_projector.h"
#include "src/acc/acc_backprojector.h"
#include "src/acc/acc_projector_plan.h"
#include "src/acc/cuda/cuda_kernels/helper.cuh"
#include "src/acc/cuda/cuda_mem_utils.h"
#include "src/acc/cuda/cuda_settings.h"
#include "src/acc/cuda/cuda_benchmark_utils.h"
#include "src/acc/cuda/cuda_fft.h"
#include "src/acc/cuda/cuda_reconstruct.h"

#include "src/macros.h"
#include "src/error.h"
#include "src/mpi_shm_util.h"

#ifdef CUDA_FORCESTL
#include "src/acc/cuda/cuda_utils_stl.cuh"
#else
#include "src/acc/cuda/cuda_utils_cub.cuh"
#endif

#include "src/acc/utilities.h"
#include "src/acc/acc_helper_functions.h"

#include "src/acc/cuda/cuda_autopicker.h"
#include "src/acc/cuda/cuda_helix.h"

namespace {

__global__ void k_combineHelicalFomMaps(
	const XFLOAT * __restrict__ d_ccf,
	const XFLOAT * __restrict__ d_psi,
	XFLOAT * __restrict__ d_ccf_comb,
	XFLOAT * __restrict__ d_psi_comb,
	int * __restrict__ d_class_comb,
	size_t n,
	int iref,
	int do_amyloid)
{
	const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
	if (idx >= n) return;
	const XFLOAT nc = d_ccf[idx];
	if (nc > d_ccf_comb[idx])
	{
		d_ccf_comb[idx] = nc;
		if (do_amyloid)
			d_psi_comb[idx] = d_psi[idx];
		else
			d_class_comb[idx] = iref;
	}
}

// Intra-node dynamic shared-memory work counter for GPU template matching MPI runs.
class CudaPickWorkCounter
{
public:
	CudaPickWorkCounter(long int total_items, MpiNode *node)
		: total_(total_items), node_(node),
		  local_rank_(0), local_size_(1), use_shm_(false),
		  shm_comm_(MPI_COMM_NULL), win_(MPI_WIN_NULL),
		  atomic_counter_(NULL), next_idx_(0), stride_(1)
	{
		if (node_ == NULL || node_->size <= 1)
			return;
		next_idx_ = node_->rank;
		stride_ = node_->size;
		MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm_);
		if (shm_comm_ != MPI_COMM_NULL)
		{
			MPI_Comm_rank(shm_comm_, &local_rank_);
			MPI_Comm_size(shm_comm_, &local_size_);
			if (local_size_ == node_->size &&
			    relion_mpi::canAllocateSharedWindow(shm_comm_, sizeof(std::atomic<int64_t>)))
			{
				void *base_ptr = NULL;
				MPI_Aint sz = (local_rank_ == 0) ? (MPI_Aint)sizeof(std::atomic<int64_t>) : 0;
				if (MPI_Win_allocate_shared(sz, (int)sizeof(int64_t), MPI_INFO_NULL, shm_comm_, &base_ptr, &win_) != MPI_SUCCESS)
					REPORT_ERROR("CudaPickWorkCounter: MPI_Win_allocate_shared failed after pre-flight probe.");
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

	~CudaPickWorkCounter()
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

	long int claimNext()
	{
		if (use_shm_)
		{
			int64_t idx = atomic_counter_->fetch_add(1, std::memory_order_relaxed);
			return (idx < (int64_t)total_) ? (long int)idx : -1L;
		}
		if (next_idx_ >= total_)
			return -1L;
		long int idx = next_idx_;
		next_idx_ += stride_;
		return idx;
	}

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

private:
	long int total_;
	MpiNode *node_;
	int local_rank_;
	int local_size_;
	bool use_shm_;
	MPI_Comm shm_comm_;
	MPI_Win win_;
	std::atomic<int64_t> *atomic_counter_;
	long int next_idx_;
	long int stride_;
};

} // anonymous namespace

void AutoPickerCuda::initDeviceAndAllocator()
{
	device_id = basePckr->device_id;
	int devCount = 0;
	HANDLE_ERROR(cudaGetDeviceCount(&devCount));

	if (device_id < 0 || device_id >= devCount)
		CRITICAL(ERR_GPUID);

	// MUST set active CUDA device BEFORE creating CudaCustomAllocator!
	HANDLE_ERROR(cudaSetDevice(device_id));

	cudaDeviceProp deviceProp{};
	HANDLE_ERROR(cudaGetDeviceProperties(&deviceProp, device_id));
	const size_t memAlignmentSize = std::max<size_t>(256, static_cast<size_t>(deviceProp.textureAlignment));
	allocator = new CudaCustomAllocator(0, memAlignmentSize);

	// Enable Neon 3-tier dynamic grow-on-demand GPU slab pool
	size_t free_b = 0, total_b = 0;
	HANDLE_ERROR(cudaMemGetInfo(&free_b, &total_b));
	const int shares = std::max(1, basePckr->ranks_on_gpu);
	const size_t reserve_bytes = basePckr->min_free_gpu_bytes + (256ULL << 20);
	const size_t usable = (free_b > reserve_bytes) ? (free_b - reserve_bytes) : (size_t)((double)free_b * 0.85);
	const size_t soft_budget = std::max<size_t>(64ULL << 20, usable / (size_t)shares);
	allocator->enableDynamicMode(
			device_id,
			soft_budget,
			reserve_bytes,
			shares,
			basePckr->explicit_free_gpu_memory,
			basePckr->min_free_gpu_bytes);

	micTransformer.setAllocator(allocator);
	cudaTransformer1.setAllocator(allocator);
	cudaTransformer2.setAllocator(allocator);
	d_Fmsk.setAllocator(allocator);
	d_Fmsk2.setAllocator(allocator);
	d_crop.setAllocator(allocator);
}

AutoPickerCuda::AutoPickerCuda(AutoPicker *basePicker, const char * timing_fnm) :
	node(NULL),
	basePckr(basePicker),
	allocator(NULL),
	micTransformer(0, NULL),
	cudaTransformer1(0, NULL),
#ifdef TIMING_FILES
	timer(timing_fnm),
#endif
	cudaTransformer2(0, NULL),
	d_Fmsk(),
	d_Fmsk2(),
	d_crop(),
	gpu_resources_ready(false),
	device_id(-1),
	have_warned_batching(false)
{
	projectors.resize(basePckr->Mrefs.size());
	initDeviceAndAllocator();
}

AutoPickerCuda::AutoPickerCuda(AutoPickerMpi *basePicker, const char * timing_fnm) :
	node(NULL),
	basePckr(basePicker),
	allocator(NULL),
	micTransformer(0, NULL),
	cudaTransformer1(0, NULL),
#ifdef TIMING_FILES
	timer(timing_fnm),
#endif
	cudaTransformer2(0, NULL),
	d_Fmsk(),
	d_Fmsk2(),
	d_crop(),
	gpu_resources_ready(false),
	device_id(-1),
	have_warned_batching(false)
{
	node = basePicker->getNode();
	basePicker->verb = (node->isLeader()) ? 1 : 0;
	projectors.resize(basePckr->Mrefs.size());
	initDeviceAndAllocator();
}

void AutoPickerCuda::setupProjectors()
{
	CTIC(timer,"setupProjectors");
	for (size_t iref = 0; iref < basePckr->Mrefs.size(); iref++)
	{
		projectors[iref].setMdlDim(
				basePckr->PPref[iref].data.xdim,
				basePckr->PPref[iref].data.ydim,
				basePckr->PPref[iref].data.zdim,
				basePckr->PPref[iref].data.yinit,
				basePckr->PPref[iref].data.zinit,
				basePckr->PPref[iref].r_max,
				basePckr->PPref[iref].padding_factor);
		projectors[iref].initMdl(&(basePckr->PPref[iref].data.data[0]));
	}
	CTOC(timer,"setupProjectors");
}

void AutoPickerCuda::initPersistentGpuResources(size_t maxVramBytes)
{
	if (gpu_resources_ready || basePckr->do_read_fom_maps)
		return;

	setupProjectors();

	// Hoist d_Fmsk (and helical d_Fmsk2) once per job instead of uploading 67-133 MiB per micrograph
	d_Fmsk.setSize(basePckr->Finvmsk.nzyxdim);
	d_Fmsk.deviceAlloc();
	{
		std::vector<ACCCOMPLEX> h_fmsk(basePckr->Finvmsk.nzyxdim);
		for (size_t i = 0; i < h_fmsk.size(); i++)
		{
			h_fmsk[i].x = (XFLOAT)basePckr->Finvmsk.data[i].real;
			h_fmsk[i].y = (XFLOAT)basePckr->Finvmsk.data[i].imag;
		}
		HANDLE_ERROR(cudaMemcpy(~d_Fmsk, h_fmsk.data(), h_fmsk.size() * sizeof(ACCCOMPLEX), cudaMemcpyHostToDevice));
	}

	if (basePckr->autopick_helical_segments)
	{
		d_Fmsk2.setSize(basePckr->Favgmsk.nzyxdim);
		d_Fmsk2.deviceAlloc();
		std::vector<ACCCOMPLEX> h_fmsk2(basePckr->Favgmsk.nzyxdim);
		for (size_t i = 0; i < h_fmsk2.size(); i++)
		{
			h_fmsk2[i].x = (XFLOAT)basePckr->Favgmsk.data[i].real;
			h_fmsk2[i].y = (XFLOAT)basePckr->Favgmsk.data[i].imag;
		}
		HANDLE_ERROR(cudaMemcpy(~d_Fmsk2, h_fmsk2.data(), h_fmsk2.size() * sizeof(ACCCOMPLEX), cudaMemcpyHostToDevice));
	}

	// Reusable center-crop buffer for PREP_CALCS (~800x less D2H than copying full micrograph_size^2)
	const size_t crop_elems = (size_t)basePckr->particle_size * (size_t)basePckr->particle_size;
	d_crop.setSize(crop_elems);
	d_crop.deviceAlloc();
	d_crop.hostAlloc();

	// Setup micTransformer (no host buffer for fouriers; reals hostAlloc only for uploading Imic)
	CTIC(timer,"setSize_micTr");
	micTransformer.setSize(basePckr->micrograph_size, basePckr->micrograph_size, 1, 1, 0, false);
	micTransformer.reals.hostAlloc();
	CTOC(timer,"setSize_micTr");

	// Setup cudaTransformer2 as backward-only with allocHost=false
	cudaTransformer2.setSize(basePckr->workSize, basePckr->workSize, 1, 1, FFTW_BACKWARD, false);

	// Re-measure free VRAM AFTER projectors, hoisted masks, micTransformer, and cudaTransformer2
	const size_t work_pix = (size_t)basePckr->workSize * (size_t)basePckr->workSize;
	const size_t mic_fpix = (size_t)basePckr->micrograph_size * (size_t)(basePckr->micrograph_size / 2 + 1);
	const size_t work_fpix = (size_t)basePckr->workSize * (size_t)(basePckr->workSize / 2 + 1);
	const size_t post_alloc_reserve =
			(4ULL + (basePckr->autopick_helical_segments ? 2ULL : 0ULL)) * work_pix * sizeof(XFLOAT)
			+ 2ULL * mic_fpix * sizeof(ACCCOMPLEX)
			+ work_fpix * sizeof(ACCCOMPLEX)
			+ (basePckr->do_ctf ? work_fpix * sizeof(XFLOAT) : 0ULL);

	size_t free_b = 0, total_b = 0;
	HANDLE_ERROR(cudaMemGetInfo(&free_b, &total_b));
	const size_t total_ranks_on_gpu = static_cast<size_t>(std::max(1, basePckr->ranks_on_gpu));
	const size_t reserve_total = post_alloc_reserve * total_ranks_on_gpu + basePckr->min_free_gpu_bytes + (512ULL << 20);
	const int remaining_ranks = std::max(1, basePckr->ranks_on_gpu - basePckr->local_gpu_rank);
	size_t tr1_budget = (free_b > reserve_total) ? ((free_b - reserve_total) / (size_t)remaining_ranks) : (64ULL << 20);
	if (maxVramBytes > 0 && maxVramBytes < tr1_budget)
		tr1_budget = maxVramBytes;

	const int Npsi = (int)ROUND(360.0 / basePckr->psi_sampling);
	CTIC(timer,"setSize_cudaTr");
	// allocHost=false saves up to 9.6 GB host RAM on 64 GiB workstations!
	cudaTransformer1.setSize(basePckr->workSize, basePckr->workSize, 1, Npsi, FFTW_BACKWARD, false, tr1_budget);
	CTOC(timer,"setSize_cudaTr");

	gpu_resources_ready = true;
}

void AutoPickerCuda::run()
{
	const long int n_mics = (long int)basePckr->fn_micrographs.size();
	if (n_mics == 0)
		return;

	// Pre-create output directories once (on rank 0 in MPI)
	if (node == NULL || node->isLeader())
		basePckr->ensureOutputDirsForMicrographs();
	if (node != NULL)
		node->barrierWait();

	// Coordinate initial GPU resource allocation across shared-GPU MPI ranks and unrelated processes
	// using CudaDeviceSemGuard ('PICK' = 0x5049434Bu) so each rank gets an exact 1/remaining VRAM slice.
	if (!basePckr->do_read_fom_maps)
	{
		if (node != NULL && node->size > 1)
		{
			MPI_Comm shm_comm = MPI_COMM_NULL;
			MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &shm_comm);
			if (shm_comm != MPI_COMM_NULL)
			{
				int max_ranks_on_gpu = basePckr->ranks_on_gpu;
				MPI_Allreduce(&basePckr->ranks_on_gpu, &max_ranks_on_gpu, 1, MPI_INT, MPI_MAX, shm_comm);
				for (int turn = 0; turn < max_ranks_on_gpu; turn++)
				{
					if (turn == basePckr->local_gpu_rank)
					{
						CudaDeviceSemGuard sem_guard;
						sem_guard.lock(device_id, 0x5049434Bu);
						initPersistentGpuResources(0);
					}
					MPI_Barrier(shm_comm);
				}
				MPI_Comm_free(&shm_comm);
			}
			else
			{
				CudaDeviceSemGuard sem_guard;
				sem_guard.lock(device_id, 0x5049434Bu);
				initPersistentGpuResources(0);
			}
		}
		else
		{
			CudaDeviceSemGuard sem_guard;
			sem_guard.lock(device_id, 0x5049434Bu);
			initPersistentGpuResources(0);
		}
	}

	const long int my_approx = (node != NULL && node->size > 1) ? std::max(1L, n_mics / node->size) : n_mics;
	int barstep = XMIPP_MAX(1, (int)(my_approx / 60));
	if (basePckr->verb > 0)
	{
		std::cout << " Autopicking ..." << std::endl;
		init_progress_bar(my_approx);
	}

	CudaPickWorkCounter counter(n_mics, node);

	// 1-slot raw-pixel async NAS prefetcher: reads raw Image<RFLOAT> ONLY (NEVER touches
	// global init_random_generator / rnd_gaus concurrently with GPU PREP_CALCS!).
	struct RawMicPrefetch
	{
		long int imic;
		Image<RFLOAT> img;
		std::string err;
	};

	auto launchRawPrefetch = [this](long int idx) -> std::future<RawMicPrefetch> {
		return std::async(std::launch::async, [this, idx]() -> RawMicPrefetch {
			RawMicPrefetch r;
			r.imic = idx;
			try
			{
				r.img.read(basePckr->fn_micrographs[(size_t)idx]);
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

	std::future<RawMicPrefetch> next_fut;
	bool has_next = false;

	auto drainPrefetch = [&]() {
		if (has_next && next_fut.valid())
		{
			try { next_fut.get(); } catch (...) {}
		}
		has_next = false;
	};

	struct PrefetchCleanupGuard
	{
		std::future<RawMicPrefetch> &fut;
		bool &has;
		~PrefetchCleanupGuard()
		{
			if (has && fut.valid())
			{
				try { fut.get(); } catch (...) {}
			}
			has = false;
		}
	} prefetch_guard{next_fut, has_next};

	long int processed = 0;
	while (true)
	{
		if (pipeline_control_check_abort_job())
		{
			drainPrefetch();
			if (node != NULL)
			{
				counter.disarm();
				MPI_Abort(MPI_COMM_WORLD, RELION_EXIT_ABORTED);
			}
			else
			{
				counter.destroy();
				exit(RELION_EXIT_ABORTED);
			}
		}

		RawMicPrefetch cur;
		bool have_prefetched_img = false;
		if (has_next)
		{
			cur = next_fut.get();
			has_next = false;
			have_prefetched_img = true;
		}
		else
		{
			long int imic = counter.claimNext();
			if (imic < 0)
				break;
			cur.imic = imic;
		}

		// Launch tail-safe raw-pixel prefetch for the next micrograph
		long int pref_imic = counter.tryClaimPrefetch();
		if (pref_imic >= 0)
		{
			next_fut = launchRawPrefetch(pref_imic);
			has_next = true;
		}

		if (have_prefetched_img && !cur.err.empty())
		{
			drainPrefetch();
			if (node != NULL)
				counter.disarm();
			else
				counter.destroy();
			REPORT_ERROR(cur.err);
		}

#ifdef TIMING
		basePckr->timer.tic(basePckr->TIMING_A5);
#endif
		autoPickOneMicrograph(basePckr->fn_micrographs[(size_t)cur.imic], cur.imic,
		                      have_prefetched_img ? &cur.img : NULL);
#ifdef TIMING
		basePckr->timer.toc(basePckr->TIMING_A5);
#endif

		processed++;
		if (basePckr->verb > 0 && processed % barstep == 0 && processed <= my_approx)
			progress_bar(processed);
	}

	drainPrefetch();
	counter.destroy();

	if (basePckr->verb > 0)
		progress_bar(my_approx);

	// NOTE: cudaDeviceReset() intentionally removed (destroys CUDA context needed by destructors/MPI!)
}

void AutoPickerCuda::calculateStddevAndMeanUnderMask(AccPtr< ACCCOMPLEX > &d_Fmic,
        AccPtr< ACCCOMPLEX > &d_Fmic2,
        AccPtr< ACCCOMPLEX > &d_Fmsk_in,
		int nr_nonzero_pixels_mask, AccPtr< XFLOAT > &d_Mstddev,
        AccPtr< XFLOAT > &d_Mmean,
		size_t x, size_t y, size_t mic_size, size_t workSize)
{
	cudaTransformer2.setSize(workSize, workSize, 1, 1, FFTW_BACKWARD, false);

	deviceInitValue(d_Mstddev, (XFLOAT)0.);

	RFLOAT normfft = (RFLOAT)(mic_size * mic_size) / (RFLOAT)nr_nonzero_pixels_mask;

	AccPtr< ACCCOMPLEX > d_Fcov = d_Fmic.make< ACCCOMPLEX >();
	d_Fcov.deviceAlloc(d_Fmic.getSize());

	CTIC(timer,"PRE-multi_0");
	int Bsize( (int) ceilf(( float)d_Fmic.getSize()/(float)BLOCK_SIZE));
	cuda_kernel_convol_B<<<Bsize,BLOCK_SIZE>>>(   ~d_Fmic,
												  ~d_Fmsk_in,
												  ~d_Fcov,
												  d_Fmic.getSize());
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
	CTOC(timer,"PRE-multi_0");

	CTIC(timer,"PRE-window_0");
	windowFourierTransform2(
			d_Fcov,
			cudaTransformer2.fouriers,
			x, y, 1,
			workSize/2+1, workSize, 1);
	CTOC(timer,"PRE-window_0");

	CTIC(timer,"PRE-Transform_0");
	cudaTransformer2.backward();
	CTOC(timer,"PRE-Transform_0");

	Bsize = ( (int) ceilf(( float)cudaTransformer2.reals.getSize()/(float)BLOCK_SIZE));
	cuda_kernel_multi<XFLOAT><<<Bsize,BLOCK_SIZE>>>(
			~cudaTransformer2.reals,
			~cudaTransformer2.reals,
			(XFLOAT) normfft,
			cudaTransformer2.reals.getSize());
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
	CTIC(timer,"PRE-multi_1");
	cuda_kernel_multi<XFLOAT><<<Bsize,BLOCK_SIZE>>>(
			~cudaTransformer2.reals,
			~cudaTransformer2.reals,
			~d_Mstddev,
			(XFLOAT) -1,
			cudaTransformer2.reals.getSize());
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
	CTOC(timer,"PRE-multi_1");

	CTIC(timer,"PRE-CenterFFT_0");
	runCenterFFT(cudaTransformer2.reals,
				 (int)cudaTransformer2.xSize,
				 (int)cudaTransformer2.ySize,
				 false,
				 1);
	CTOC(timer,"PRE-CenterFFT_0");

	cudaTransformer2.reals.cpOnAcc(d_Mmean);

	CTIC(timer,"PRE-multi_2");
	Bsize = ( (int) ceilf(( float)d_Fmsk_in.getSize()/(float)BLOCK_SIZE));
	cuda_kernel_convol_A<<<Bsize,BLOCK_SIZE>>>( 	  ~d_Fmsk_in,
													  ~d_Fmic2,
													  ~d_Fcov,
													  d_Fmsk_in.getSize());
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
	CTOC(timer,"PRE-multi_2");


	CTIC(timer,"PRE-window_1");
	windowFourierTransform2(
			d_Fcov,
			cudaTransformer2.fouriers,
			x, y, 1,
			workSize/2+1, workSize, 1);
	CTOC(timer,"PRE-window_1");


	CTIC(timer,"PRE-Transform_1");
	cudaTransformer2.backward();
	CTOC(timer,"PRE-Transform_1");

	CTIC(timer,"PRE-multi_3");
	Bsize = ( (int) ceilf(( float)d_Mstddev.getSize()/(float)BLOCK_SIZE));
	cuda_kernel_finalizeMstddev<<<Bsize,BLOCK_SIZE>>>(
		~d_Mstddev,
		~cudaTransformer2.reals,
		normfft,
		d_Mstddev.getSize());
	LAUNCH_HANDLE_ERROR(cudaGetLastError());
	CTOC(timer,"PRE-multi_3");

	CTIC(timer,"PRE-CenterFFT_1");
	runCenterFFT(d_Mstddev,
				 (int)workSize,
				 (int)workSize,
				 false,
				 1);
	CTOC(timer,"PRE-CenterFFT_1");
}

void AutoPickerCuda::autoPickOneMicrograph(FileName &fn_mic, long int imic, Image<RFLOAT> *prefetched_img)
{
	Image<RFLOAT> Imic_local;
	Image<RFLOAT> &Imic = (prefetched_img != NULL) ? *prefetched_img : Imic_local;
	MultidimArray<RFLOAT> Mstddev, Mmean, Mstddev2, Mavg, Mccf_best, Mpsi_best, Fctf, Mccf_best_combined, Mpsi_best_combined;
	MultidimArray<int> Mclass_best_combined;

	const size_t work_pixels = (size_t)basePckr->workSize * (size_t)basePckr->workSize;

	AccPtr<XFLOAT> d_Mccf_best(work_pixels, allocator);
	AccPtr<XFLOAT> d_Mpsi_best(work_pixels, allocator);
	d_Mccf_best.deviceAlloc();
	d_Mpsi_best.deviceAlloc();

	// Always use the same random seed (strictly on main thread, never concurrently with prefetch)
	init_random_generator(basePckr->random_seed + imic);

	RFLOAT sum_ref_under_circ_mask, sum_ref2_under_circ_mask;
	int my_skip_side = basePckr->autopick_skip_side + basePckr->particle_size/2;
	CTF ctf;

	int Npsi = (int)ROUND(360.0 / basePckr->psi_sampling);

	int min_distance_pix = ROUND(basePckr->min_particle_distance / basePckr->angpix);
	XFLOAT scale = (XFLOAT)basePckr->workSize / (XFLOAT)basePckr->micrograph_size;

	// Read in the micrograph if not already prefetched
#ifdef TIMING
	basePckr->timer.tic(basePckr->TIMING_A6);
#endif
	CTIC(timer,"readMicrograph");
	if (prefetched_img == NULL)
		Imic.read(fn_mic);
	CTOC(timer,"readMicrograph");
	CTIC(timer,"setXmippOrigin_0");
	Imic().setXmippOrigin();
	CTOC(timer,"setXmippOrigin_0");
#ifdef TIMING
	basePckr->timer.toc(basePckr->TIMING_A6);
#endif

	// Verify micrograph dimensions
	RFLOAT my_size, my_xsize, my_ysize;
	my_xsize = XSIZE(Imic());
	my_ysize = YSIZE(Imic());
	my_size = (my_xsize != my_ysize) ? XMIPP_MAX(my_xsize, my_ysize) : my_xsize;
	if (basePckr->extra_padding > 0)
		my_size += 2 * basePckr->extra_padding;

	if (my_size != basePckr->micrograph_size || my_xsize != basePckr->micrograph_xsize || my_ysize != basePckr->micrograph_ysize)
	{
		Imic().printShape();
		std::cerr << " micrograph_size= " << basePckr->micrograph_size << " micrograph_xsize= " << basePckr->micrograph_xsize << " micrograph_ysize= " << basePckr->micrograph_ysize << std::endl;
		REPORT_ERROR("AutoPicker::autoPickOneMicrograph ERROR: No differently sized micrographs are allowed in one run, sorry you will have to run separately for each size...");
	}

	if (!basePckr->do_read_fom_maps && !gpu_resources_ready)
	{
		CudaDeviceSemGuard sem_guard;
		sem_guard.lock(device_id, 0x5049434Bu);
		initPersistentGpuResources(0);
	}

	if (cudaTransformer1.batchSize.size() > 1 && !have_warned_batching)
	{
		have_warned_batching = true;
		std::cerr << std::endl << "*-----------------------------WARNING------------------------------------------------*"<< std::endl;
		std::cerr 			   << "With the current settings the GPU memory is imposing a soft limit on your performace," << std::endl;
		std::cerr 			   << "since one or more micrographs has to use (at least " << cudaTransformer1.batchSize.size() << ") batches of orientations to "<< std::endl;
		std::cerr              << "achieve the total requested " << Npsi << " orientations. Consider using" << std::endl;
		std::cerr			   << "\t higher --ang" << std::endl;
		std::cerr 			   << "\t harder --shrink" << std::endl;
		std::cerr 			   << "\t higher --lowpass with --shrink 0" << std::endl;
		std::cerr              << "*------------------------------------------------------------------------------------*"<< std::endl;
	}

	// Set mean to zero and stddev to 1
	RFLOAT avg0, stddev0, minval0, maxval0;
#ifdef TIMING
	basePckr->timer.tic(basePckr->TIMING_A7);
#endif
	CTIC(timer,"computeStats");
	Imic().computeStats(avg0, stddev0, minval0, maxval0);
	CTOC(timer,"computeStats");
#ifdef TIMING
	basePckr->timer.toc(basePckr->TIMING_A7);
#endif
	CTIC(timer,"middlePassFilter");
	FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Imic())
	{
		if ( ABS(DIRECT_MULTIDIM_ELEM(Imic(), n) - avg0) / stddev0 > basePckr->outlier_removal_zscore)
			DIRECT_MULTIDIM_ELEM(Imic(), n) = avg0;

		DIRECT_MULTIDIM_ELEM(Imic(), n) = (DIRECT_MULTIDIM_ELEM(Imic(), n) - avg0) / stddev0;
	}
	CTOC(timer,"middlePassFilter");

	if (basePckr->micrograph_xsize != basePckr->micrograph_size || basePckr->micrograph_ysize != basePckr->micrograph_size)
	{
		CTIC(timer,"rewindow");
		rewindow(Imic, basePckr->micrograph_size);
		CTOC(timer,"rewindow");
		CTIC(timer,"gaussNoiseOutside");
		FOR_ALL_ELEMENTS_IN_ARRAY2D(Imic())
		{
			if (i < FIRST_XMIPP_INDEX(basePckr->micrograph_ysize)
					|| i > LAST_XMIPP_INDEX(basePckr->micrograph_ysize)
					|| j < FIRST_XMIPP_INDEX(basePckr->micrograph_xsize)
					|| j > LAST_XMIPP_INDEX(basePckr->micrograph_xsize) )
				A2D_ELEM(Imic(), i, j) = rnd_gaus(0.,1.);
		}
		CTOC(timer,"gaussNoiseOutside");
	}

#ifdef TIMING
	basePckr->timer.tic(basePckr->TIMING_A8);
#endif
	CTIC(timer,"CTFread");
	// O(1) CTF lookup via basePckr->mic_to_md_idx
	if (basePckr->do_ctf)
	{
		auto it = basePckr->mic_to_md_idx.find(std::string(fn_mic));
		if (it != basePckr->mic_to_md_idx.end())
		{
			ctf.readByGroup(basePckr->MDmic, &basePckr->obsModel, it->second);
			Fctf.resize(basePckr->workSize, basePckr->workSize/2 + 1);
			ctf.getFftwImage(Fctf, basePckr->micrograph_size, basePckr->micrograph_size, basePckr->angpix, false, false, basePckr->intact_ctf_first_peak, true);
		}
	}
	CTOC(timer,"CTFread");
#ifdef TIMING
	basePckr->timer.toc(basePckr->TIMING_A8);
#endif
#ifdef TIMING
	basePckr->timer.tic(basePckr->TIMING_A9);
#endif
	CTIC(timer,"mccfResize");
	Mccf_best.resize(basePckr->workSize, basePckr->workSize);
	CTOC(timer,"mccfResize");
	CTIC(timer,"mpsiResize");
	Mpsi_best.resize(basePckr->workSize, basePckr->workSize);
	CTOC(timer,"mpsiResize");
#ifdef TIMING
	basePckr->timer.toc(basePckr->TIMING_A9);
#endif
	AccPtr< ACCCOMPLEX > d_Fmic(allocator);
	AccPtr< XFLOAT > d_Mmean(allocator);
	AccPtr< XFLOAT > d_Mstddev(allocator);

#ifdef TIMING
	basePckr->timer.tic(basePckr->TIMING_B1);
#endif
	RFLOAT normfft = (RFLOAT)(basePckr->micrograph_size * basePckr->micrograph_size) / (RFLOAT)basePckr->nr_pixels_circular_mask;
	if (basePckr->do_read_fom_maps)
	{
		CTIC(timer,"readFromFomMaps_0");
		FileName fn_tmp = basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_stddevNoise.spi";
		Image<RFLOAT> It;
		It.read(fn_tmp);
		if (basePckr->autopick_helical_segments)
			Mstddev2 = It();
		else
			Mstddev = It();
		fn_tmp = basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_avgNoise.spi";
		It.read(fn_tmp);
		if (basePckr->autopick_helical_segments)
			Mavg = It();
		else
			Mmean = It();
		CTOC(timer,"readFromFomMaps_0");
	}
	else
	{
		CTIC(timer,"Imic_insert");
		for (long int i = 0; i < Imic().nzyxdim; i++)
			micTransformer.reals[i] = (XFLOAT)Imic().data[i];
		micTransformer.reals.cpToDevice();
		CTOC(timer,"Imic_insert");

		CTIC(timer,"runCenterFFT_0");
		runCenterFFT(micTransformer.reals, micTransformer.xSize, micTransformer.ySize, true, 1);
		CTOC(timer,"runCenterFFT_0");

		CTIC(timer,"FourierTransform_0");
		micTransformer.forward();
		int FMultiBsize = (int)ceilf((float)(micTransformer.fouriers.getSize() * 2) / (float)BLOCK_SIZE);
		CudaKernels::cuda_kernel_multi<XFLOAT><<<FMultiBsize, BLOCK_SIZE>>>(
				(XFLOAT*)~micTransformer.fouriers,
				(XFLOAT)1 / ((XFLOAT)(micTransformer.reals.getSize())),
				micTransformer.fouriers.getSize() * 2);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		CTOC(timer,"FourierTransform_0");

		if (basePckr->highpass > 0.)
		{
			CTIC(timer,"highpass");
			lowPassFilterMapGPU(	micTransformer.fouriers,
									(size_t)1,
									micTransformer.yFSize,
									micTransformer.xFSize,
									XSIZE(Imic()),
									basePckr->lowpass,
									basePckr->highpass,
									basePckr->angpix,
									2,
									true);
			micTransformer.backward();
			CTOC(timer,"highpass");
		}

		CTIC(timer,"F_cp");
		AccPtr< ACCCOMPLEX > Ftmp(allocator);
		Ftmp.setSize(micTransformer.fouriers.getSize());
		Ftmp.deviceAlloc();
		micTransformer.fouriers.cpOnAcc(Ftmp);
		CTOC(timer,"F_cp");

		// FFT of squared micrograph
		CTIC(timer,"SquareImic");
		int RMultiBsize = (int)ceilf((float)micTransformer.reals.getSize() / (float)BLOCK_SIZE);
		cuda_kernel_square<<<RMultiBsize, BLOCK_SIZE>>>(
				~micTransformer.reals,
				micTransformer.reals.getSize());
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		CTOC(timer,"SquareImic");

		CTIC(timer,"FourierTransform_1");
		micTransformer.forward();
		CudaKernels::cuda_kernel_multi<XFLOAT><<<FMultiBsize, BLOCK_SIZE>>>(
				(XFLOAT*)~micTransformer.fouriers,
				(XFLOAT)1 / ((XFLOAT)(micTransformer.reals.getSize())),
				micTransformer.fouriers.getSize() * 2);
		LAUNCH_HANDLE_ERROR(cudaGetLastError());
		CTOC(timer,"FourierTransform_1");

		// Calculate mu and sig under the solvent area using hoisted d_Fmsk / d_Fmsk2
		CTIC(timer,"calculateStddevAndMeanUnderMask");

		d_Mstddev.deviceAlloc(work_pixels);
		d_Mmean.deviceAlloc(work_pixels);

		if (basePckr->autopick_helical_segments)
		{
			AccPtr<XFLOAT> d_Mavg(allocator);
			AccPtr<XFLOAT> d_Mstddev2(allocator);
			d_Mavg.deviceAlloc(work_pixels);
			d_Mstddev2.deviceAlloc(work_pixels);

			calculateStddevAndMeanUnderMask(Ftmp, micTransformer.fouriers, d_Fmsk2, basePckr->nr_pixels_avg_mask, d_Mstddev2, d_Mavg, micTransformer.xFSize, micTransformer.yFSize, basePckr->micrograph_size, basePckr->workSize);

			d_Mstddev2.hostAlloc();
			d_Mstddev2.cpToHost();
			d_Mavg.hostAlloc();
			d_Mavg.cpToHost();
			d_Mavg.streamSync();

			Mstddev2.resizeNoCp(1, basePckr->workSize, basePckr->workSize);
			for (size_t i = 0; i < d_Mstddev2.getSize(); i++)
				Mstddev2.data[i] = d_Mstddev2[i];

			Mavg.resizeNoCp(1, basePckr->workSize, basePckr->workSize);
			for (size_t i = 0; i < d_Mavg.getSize(); i++)
				Mavg.data[i] = d_Mavg[i];
		}

		calculateStddevAndMeanUnderMask(Ftmp, micTransformer.fouriers, d_Fmsk, basePckr->nr_pixels_circular_invmask, d_Mstddev, d_Mmean, micTransformer.xFSize, micTransformer.yFSize, basePckr->micrograph_size, basePckr->workSize);

		// Copy un-inverted d_Mstddev and d_Mmean to host for peakSearch / write_fom_maps,
		// then invert d_Mstddev IN-PLACE on GPU (zero H2D round-trip!).
		d_Mstddev.hostAlloc();
		d_Mstddev.cpToHost();
		d_Mmean.hostAlloc();
		d_Mmean.cpToHost();

		const int invBsize = (int)ceilf((float)d_Mstddev.getSize() / (float)BLOCK_SIZE);
		cuda_kernel_invertMstddev<<<invBsize, BLOCK_SIZE>>>(~d_Mstddev, (int)d_Mstddev.getSize());
		LAUNCH_HANDLE_ERROR(cudaGetLastError());

		// Downsize Fmic on GPU while host finishes copying Mstddev/Mmean
		CTIC(timer,"windowFourierTransform_0");
		d_Fmic.setSize((basePckr->workSize/2 + 1) * basePckr->workSize);
		d_Fmic.deviceAlloc();
		windowFourierTransform2(
				Ftmp,
				d_Fmic,
				basePckr->micrograph_size/2 + 1, basePckr->micrograph_size, 1,
				basePckr->workSize/2 + 1, basePckr->workSize, 1);
		CTOC(timer,"windowFourierTransform_0");

		d_Mmean.streamSync();
		Mstddev.resizeNoCp(1, basePckr->workSize, basePckr->workSize);
		for (size_t i = 0; i < d_Mstddev.getSize(); i++)
			Mstddev.data[i] = d_Mstddev[i];

		Mmean.resizeNoCp(1, basePckr->workSize, basePckr->workSize);
		for (size_t i = 0; i < d_Mmean.getSize(); i++)
			Mmean.data[i] = d_Mmean[i];

		CTOC(timer,"calculateStddevAndMeanUnderMask");

		if (basePckr->do_write_fom_maps)
		{
			CTIC(timer,"writeToFomMaps");
			FileName fn_tmp = basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_stddevNoise.spi";
			Image<RFLOAT> It;
			It() = (basePckr->autopick_helical_segments) ? Mstddev2 : Mstddev;
			It.write(fn_tmp);
			fn_tmp = basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_avgNoise.spi";
			It() = (basePckr->autopick_helical_segments) ? Mavg : Mmean;
			It.write(fn_tmp);
			CTOC(timer,"writeToFomMaps");
		}
	} // end if do_read_fom_maps

	CTIC(timer,"initPeaks");
	std::vector<Peak> peaks;
	peaks.clear();
	CTOC(timer,"initPeaks");
#ifdef TIMING
	basePckr->timer.toc(basePckr->TIMING_B1);
#endif

	if (basePckr->autopick_helical_segments)
	{
		if (basePckr->do_read_fom_maps)
		{
			FileName fn_tmp;
			Image<RFLOAT> It_float;
			Image<int> It_int;

			fn_tmp = basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_combinedCCF.spi";
			It_float.read(fn_tmp);
			Mccf_best_combined = It_float();

			if (basePckr->do_amyloid)
			{
				fn_tmp = basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_combinedPSI.spi";
				It_float.read(fn_tmp);
				Mpsi_best_combined = It_float();
			}
			else
			{
				fn_tmp = basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_combinedCLASS.spi";
				It_int.read(fn_tmp);
				Mclass_best_combined = It_int();
			}
		}
		else
		{
			Mccf_best_combined.clear();
			Mccf_best_combined.resize(basePckr->workSize, basePckr->workSize);
			Mccf_best_combined.initConstant(-99.e99);
			Mclass_best_combined.clear();
			Mclass_best_combined.resize(basePckr->workSize, basePckr->workSize);
			Mclass_best_combined.initConstant(-1);
			Mpsi_best_combined.clear();
			Mpsi_best_combined.resize(basePckr->workSize, basePckr->workSize);
			Mpsi_best_combined.initConstant(-99.e99);
		}
	}

	AccPtr<XFLOAT> d_ctf(allocator);
	if (basePckr->do_ctf && Fctf.nzyxdim > 0)
	{
		d_ctf.setSize(Fctf.nzyxdim);
		d_ctf.deviceAlloc();
		d_ctf.hostAlloc();
		for (size_t i = 0; i < d_ctf.getSize(); i++)
			d_ctf[i] = (XFLOAT)Fctf.data[i];
		d_ctf.cpToDevice();
	}

	// Pre-allocate host staging for Mccf_best and Mpsi_best once outside the iref loop
	const int helix_gpu_mode = relion_helix::gpuOptMode();
	const bool use_gpu_helical_combine = (basePckr->autopick_helical_segments && !basePckr->do_read_fom_maps && helix_gpu_mode > 0);
	const bool need_per_ref_d2h = (!use_gpu_helical_combine || helix_gpu_mode == 2);
	if (need_per_ref_d2h)
	{
		d_Mccf_best.hostAlloc();
		d_Mpsi_best.hostAlloc();
	}

	AccPtr<XFLOAT> d_Mccf_best_combined(allocator);
	AccPtr<XFLOAT> d_Mpsi_best_combined(allocator);
	AccPtr<int> d_Mclass_best_combined(allocator);
	if (use_gpu_helical_combine)
	{
		d_Mccf_best_combined.setSize(work_pixels);
		d_Mccf_best_combined.allAlloc();
		deviceInitValue(d_Mccf_best_combined, (XFLOAT)-LARGE_NUMBER);
		if (basePckr->do_amyloid)
		{
			d_Mpsi_best_combined.setSize(work_pixels);
			d_Mpsi_best_combined.allAlloc();
			deviceInitValue(d_Mpsi_best_combined, (XFLOAT)-LARGE_NUMBER);
		}
		else
		{
			d_Mclass_best_combined.setSize(work_pixels);
			d_Mclass_best_combined.allAlloc();
			deviceInitValue(d_Mclass_best_combined, -1);
		}
	}

	const int ps = basePckr->particle_size;
	const int crop_blocks = (int)ceilf((float)(ps * ps) / (float)BLOCK_SIZE);
	MultidimArray<RFLOAT> Mctfref(ps, ps);
	Mctfref.setXmippOrigin();
	const long int ctfref_sy = STARTINGY(Mctfref);
	const long int ctfref_sx = STARTINGX(Mctfref);

	for (size_t iref = 0; iref < basePckr->Mrefs.size(); iref++)
	{
		CTIC(timer,"OneReference");
		RFLOAT expected_Pratio = 0.;
		if (basePckr->do_read_fom_maps)
		{
#ifdef TIMING
			basePckr->timer.tic(basePckr->TIMING_B2);
#endif
			if (!basePckr->autopick_helical_segments)
			{
				CTIC(timer,"readFromFomMaps");
				FileName fn_tmp;
				Image<RFLOAT> It;

				fn_tmp.compose(basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_ref", (int)iref, "_bestCCF.spi");
				It.read(fn_tmp);
				Mccf_best = It();
				It.MDMainHeader.getValue(EMDL_IMAGE_STATS_MAX, expected_Pratio);

				fn_tmp.compose(basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_ref", (int)iref, "_bestPSI.spi");
				It.read(fn_tmp);
				Mpsi_best = It();
				CTOC(timer,"readFromFomMaps");
			}
#ifdef TIMING
			basePckr->timer.toc(basePckr->TIMING_B2);
#endif
		}
		else
		{
#ifdef TIMING
			basePckr->timer.tic(basePckr->TIMING_B3);
#endif
			CTIC(timer,"mccfInit");
			deviceInitValue(d_Mccf_best, (XFLOAT)-LARGE_NUMBER);
			CTOC(timer,"mccfInit");
			AccProjectorKernel projKernel = AccProjectorKernel::makeKernel(
					projectors[iref],
					(int)basePckr->workSize/2 + 1,
					(int)basePckr->workSize,
					1,
					(int)basePckr->workSize/2 + 1 - 1);

			int FauxStride = (basePckr->workSize/2 + 1) * basePckr->workSize;

#ifdef TIMING
			basePckr->timer.tic(basePckr->TIMING_B4);
#endif
			CTIC(timer,"SingleProjection");
			dim3 blocks((int)ceilf((float)FauxStride / (float)BLOCK_SIZE), 1);
			if (basePckr->do_ctf)
			{
				cuda_kernel_rotateAndCtf<<<blocks, BLOCK_SIZE>>>(
						~cudaTransformer1.fouriers,
						~d_ctf,
						0,
						projKernel,
						0);
			}
			else
			{
				cuda_kernel_rotateOnly<<<blocks, BLOCK_SIZE>>>(
						~cudaTransformer1.fouriers,
						0,
						projKernel,
						0);
			}
			LAUNCH_HANDLE_ERROR(cudaGetLastError());
			CTOC(timer,"SingleProjection");
#ifdef TIMING
			basePckr->timer.toc(basePckr->TIMING_B4);
#endif

			/*
			 * PREP_CALCS: crop-only D2H (particle_size x particle_size, ~800x less PCIe traffic!)
			 */
			CTIC(timer,"PREP_CALCS");
#ifdef TIMING
			basePckr->timer.tic(basePckr->TIMING_B5);
#endif
			CTIC(timer,"windowFourierTransform_FP");
			windowFourierTransform2(cudaTransformer1.fouriers,
									micTransformer.fouriers,
									basePckr->workSize/2 + 1,        basePckr->workSize,        1,
									basePckr->micrograph_size/2 + 1, basePckr->micrograph_size, 1);
			CTOC(timer,"windowFourierTransform_FP");

			CTIC(timer,"inverseFourierTransform_FP");
			micTransformer.backward();
			CTOC(timer,"inverseFourierTransform_FP");

			CTIC(timer,"runCenterFFT_FP");
			runCenterFFT(micTransformer.reals,
						 (int)micTransformer.xSize,
						 (int)micTransformer.ySize,
						 false,
						 1);
			CTOC(timer,"runCenterFFT_FP");

			cuda_kernel_cropCenter2D<<<crop_blocks, BLOCK_SIZE>>>(
					~micTransformer.reals,
					~d_crop,
					basePckr->micrograph_size,
					ps);
			LAUNCH_HANDLE_ERROR(cudaGetLastError());
			d_crop.cpToHost();
			d_crop.streamSync();

			sum_ref_under_circ_mask = 0.;
			sum_ref2_under_circ_mask = 0.;
			RFLOAT suma2 = 0.;
			RFLOAT sumn = 1.;
			CTIC(timer,"suma_FP");
			FOR_ALL_ELEMENTS_IN_ARRAY2D(Mctfref)
			{
				if (i*i + j*j < basePckr->particle_radius2)
				{
					const RFLOAT val = (RFLOAT)d_crop[(size_t)(i - ctfref_sy) * (size_t)ps + (size_t)(j - ctfref_sx)];
					suma2 += val * val;
					suma2 += 2. * val * rnd_gaus(0., 1.);
					sum_ref_under_circ_mask += val;
					sum_ref2_under_circ_mask += val * val;
					sumn += 1.;
				}
			}
			sum_ref_under_circ_mask /= sumn;
			sum_ref2_under_circ_mask /= sumn;
			expected_Pratio = exp(suma2 / (2. * sumn));

			CTOC(timer,"suma_FP");
			CTOC(timer,"PREP_CALCS");

			// For all psi batches (no spurious cudaDeviceSynchronize()!)
			CTIC(timer,"AllPsi");
			int startPsi = 0;
			const dim3 PR_blocks((unsigned int)ceilf((float)work_pixels / (float)PROBRATIO_BLOCK_SIZE));
			for (int psiIter = 0; psiIter < cudaTransformer1.batchIters; psiIter++)
			{
				const int curBatch = cudaTransformer1.batchSize[psiIter];
				CTIC(timer,"Projection");
				dim3 proj_blocks((int)ceilf((float)FauxStride / (float)BLOCK_SIZE), curBatch);
				if (basePckr->do_ctf)
				{
					cuda_kernel_rotateAndCtf<<<proj_blocks, BLOCK_SIZE>>>(
							~cudaTransformer1.fouriers,
							~d_ctf,
							DEG2RAD(basePckr->psi_sampling),
							projKernel,
							startPsi);
				}
				else
				{
					cuda_kernel_rotateOnly<<<proj_blocks, BLOCK_SIZE>>>(
							~cudaTransformer1.fouriers,
							DEG2RAD(basePckr->psi_sampling),
							projKernel,
							startPsi);
				}
				LAUNCH_HANDLE_ERROR(cudaGetLastError());
				CTOC(timer,"Projection");

				CTIC(timer,"convol");
				dim3 blocks2((int)ceilf((float)FauxStride / (float)BLOCK_SIZE), curBatch);
				cuda_kernel_batch_convol_A<<<blocks2, BLOCK_SIZE>>>(
						~cudaTransformer1.fouriers,
						~d_Fmic,
						FauxStride);
				LAUNCH_HANDLE_ERROR(cudaGetLastError());
				CTOC(timer,"convol");

				CTIC(timer,"CudaInverseFourierTransform_1");
				cudaTransformer1.backward();
				CTOC(timer,"CudaInverseFourierTransform_1");

				CTIC(timer,"runCenterFFT_1");
				runCenterFFT(cudaTransformer1.reals,
							 (int)cudaTransformer1.xSize,
							 (int)cudaTransformer1.ySize,
							 false,
							 curBatch);
				CTOC(timer,"runCenterFFT_1");

				CTIC(timer,"probRatio");
				cuda_kernel_probRatio<<<PR_blocks, PROBRATIO_BLOCK_SIZE>>>(
						~d_Mccf_best,
						~d_Mpsi_best,
						~cudaTransformer1.reals,
						~d_Mmean,
						~d_Mstddev,
						(int)work_pixels,
						(XFLOAT)(-2 * normfft),
						(XFLOAT)(2 * sum_ref_under_circ_mask),
						(XFLOAT)sum_ref2_under_circ_mask,
						(XFLOAT)expected_Pratio,
						curBatch,
						startPsi,
						Npsi);
				LAUNCH_HANDLE_ERROR(cudaGetLastError());
				startPsi += curBatch;
				CTOC(timer,"probRatio");
			} // end for psi-batches
			CTOC(timer,"AllPsi");
#ifdef TIMING
			basePckr->timer.toc(basePckr->TIMING_B6);
			basePckr->timer.tic(basePckr->TIMING_B7);
#endif
			CTIC(timer,"output");
			if (use_gpu_helical_combine)
			{
				const unsigned int grid_comb = static_cast<unsigned int>((work_pixels + BLOCK_SIZE - 1) / BLOCK_SIZE);
				k_combineHelicalFomMaps<<<grid_comb, BLOCK_SIZE, 0, d_Mccf_best.getStream()>>>(
					~d_Mccf_best,
					~d_Mpsi_best,
					~d_Mccf_best_combined,
					basePckr->do_amyloid ? ~d_Mpsi_best_combined : NULL,
					basePckr->do_amyloid ? NULL : ~d_Mclass_best_combined,
					work_pixels,
					(int)iref,
					basePckr->do_amyloid ? 1 : 0);
				LAUNCH_HANDLE_ERROR(cudaGetLastError());
			}
			if (need_per_ref_d2h)
			{
				d_Mccf_best.cpToHost();
				d_Mpsi_best.cpToHost();
				d_Mpsi_best.streamSync();
				for (long int i = 0; i < Mccf_best.nzyxdim; i++)
				{
					Mccf_best.data[i] = d_Mccf_best[i];
					Mpsi_best.data[i] = d_Mpsi_best[i];
				}
			}
			CTOC(timer,"output");

			if (basePckr->do_write_fom_maps && !basePckr->autopick_helical_segments)
			{
				CTIC(timer,"writeFomMaps");
				FileName fn_tmp;
				Image<RFLOAT> It;
				It() = Mccf_best;
				It.MDMainHeader.setValue(EMDL_IMAGE_STATS_MAX, expected_Pratio);
				fn_tmp.compose(basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_ref", (int)iref, "_bestCCF.spi");
				It.write(fn_tmp);

				It() = Mpsi_best;
				fn_tmp.compose(basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_ref", (int)iref, "_bestPSI.spi");
				It.write(fn_tmp);
				CTOC(timer,"writeFomMaps");
			}
#ifdef TIMING
			basePckr->timer.toc(basePckr->TIMING_B7);
			basePckr->timer.toc(basePckr->TIMING_B3);
#endif
		} // end if do_read_fom_maps

		if (basePckr->autopick_helical_segments)
		{
			if (!basePckr->do_read_fom_maps && need_per_ref_d2h)
			{
				FOR_ALL_DIRECT_ELEMENTS_IN_MULTIDIMARRAY(Mccf_best)
				{
					RFLOAT new_ccf = DIRECT_MULTIDIM_ELEM(Mccf_best, n);
					RFLOAT old_ccf = DIRECT_MULTIDIM_ELEM(Mccf_best_combined, n);
					if (new_ccf > old_ccf)
					{
						DIRECT_MULTIDIM_ELEM(Mccf_best_combined, n) = new_ccf;
						if (basePckr->do_amyloid)
							DIRECT_MULTIDIM_ELEM(Mpsi_best_combined, n) = DIRECT_MULTIDIM_ELEM(Mpsi_best, n);
						else
							DIRECT_MULTIDIM_ELEM(Mclass_best_combined, n) = (int)iref;
					}
				}
			}
		}
		else
		{
#ifdef TIMING
			basePckr->timer.tic(basePckr->TIMING_B8);
#endif
			std::vector<Peak> my_ref_peaks;
			CTIC(timer,"setXmippOriginX3");
			Mstddev.setXmippOrigin();
			Mmean.setXmippOrigin();
			Mccf_best.setXmippOrigin();
			Mpsi_best.setXmippOrigin();
			CTOC(timer,"setXmippOriginX3");

			CTIC(timer,"peakSearch");
			basePckr->peakSearch(Mccf_best, Mpsi_best, Mstddev, Mmean, (int)iref, my_skip_side, my_ref_peaks, scale);
			CTOC(timer,"peakSearch");

			CTIC(timer,"peakPrune");
			basePckr->prunePeakClusters(my_ref_peaks, min_distance_pix, scale);
			CTOC(timer,"peakPrune");

			CTIC(timer,"peakInsert");
			peaks.insert(peaks.end(), my_ref_peaks.begin(), my_ref_peaks.end());
			CTOC(timer,"peakInsert");
			CTOC(timer,"OneReference");
#ifdef TIMING
			basePckr->timer.toc(basePckr->TIMING_B8);
#endif
		}
	} // end for iref

	if (basePckr->autopick_helical_segments)
	{
		if (use_gpu_helical_combine)
		{
			d_Mccf_best_combined.cpToHost();
			if (basePckr->do_amyloid)
				d_Mpsi_best_combined.cpToHost();
			else
				d_Mclass_best_combined.cpToHost();
			d_Mccf_best_combined.streamSync();

			if (helix_gpu_mode == 2)
			{
				for (long int i = 0; i < Mccf_best_combined.nzyxdim; i++)
				{
					const RFLOAT ref_c = Mccf_best_combined.data[i];
					const RFLOAT gpu_c = (RFLOAT)d_Mccf_best_combined[i];
					const bool both_neg = (ref_c < (RFLOAT)(-1e20) && gpu_c < (RFLOAT)(-1e20));
					if (!both_neg && fabs(ref_c - gpu_c) > (RFLOAT)1e-5 * std::max((RFLOAT)1., fabs(ref_c)))
						REPORT_ERROR("RELION_HELIX_GPU_OPT=2 self-check mismatch in GPU helical combined FOM map");
					if (!both_neg && !basePckr->do_amyloid && Mclass_best_combined.data[i] != d_Mclass_best_combined[i])
						REPORT_ERROR("RELION_HELIX_GPU_OPT=2 self-check mismatch in GPU helical combined class map");
				}
			}
			for (long int i = 0; i < Mccf_best_combined.nzyxdim; i++)
			{
				Mccf_best_combined.data[i] = d_Mccf_best_combined[i];
				if (basePckr->do_amyloid)
					Mpsi_best_combined.data[i] = d_Mpsi_best_combined[i];
				else
					Mclass_best_combined.data[i] = d_Mclass_best_combined[i];
			}
		}
		if (basePckr->do_write_fom_maps)
		{
			FileName fn_tmp;
			Image<RFLOAT> It_float;
			Image<int> It_int;

			It_float() = Mccf_best_combined;
			fn_tmp = basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_combinedCCF.spi";
			It_float.write(fn_tmp);

			if (basePckr->do_amyloid)
			{
				It_float() = Mpsi_best_combined;
				fn_tmp = basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_combinedPSI.spi";
				It_float.write(fn_tmp);
			}
			else
			{
				It_int() = Mclass_best_combined;
				fn_tmp = basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_combinedCLASS.spi";
				It_int.write(fn_tmp);
			}
		}

		RFLOAT thres = basePckr->min_fraction_expected_Pratio;
		int peak_r_min = 1;
		std::vector<ccfPeak> ccf_peak_list;
		std::vector<std::vector<ccfPeak> > tube_coord_list, tube_track_list;
		std::vector<RFLOAT> tube_len_list;
		MultidimArray<RFLOAT> Mccfplot;

		Mccf_best_combined.setXmippOrigin();
		Mpsi_best_combined.setXmippOrigin();
		Mstddev2.setXmippOrigin();
		Mavg.setXmippOrigin();
		Mclass_best_combined.setXmippOrigin();
		if (basePckr->do_amyloid)
		{
			basePckr->pickAmyloids(Mccf_best_combined, Mpsi_best_combined, Mstddev2, Mavg, thres, basePckr->amyloid_max_psidiff, fn_mic, basePckr->fn_out,
					(basePckr->helical_tube_diameter / basePckr->angpix), basePckr->autopick_skip_side, scale);
		}
		else
		{
			basePckr->pickCCFPeaks(Mccf_best_combined, Mstddev2, Mavg, Mclass_best_combined, thres, peak_r_min, (basePckr->particle_diameter / basePckr->angpix),
					ccf_peak_list, Mccfplot, my_skip_side, scale);
			basePckr->extractHelicalTubes(ccf_peak_list, tube_coord_list, tube_len_list, tube_track_list,
					(basePckr->particle_diameter / basePckr->angpix), basePckr->helical_tube_curvature_factor_max,
					(basePckr->min_particle_distance / basePckr->angpix), (basePckr->helical_tube_diameter / basePckr->angpix), scale);
			basePckr->exportHelicalTubes(Mccf_best_combined, Mccfplot, Mclass_best_combined,
					tube_coord_list, tube_track_list, tube_len_list,
					fn_mic, basePckr->fn_out,
					(basePckr->particle_diameter / basePckr->angpix),
					(basePckr->helical_tube_length_min / basePckr->angpix),
					my_skip_side, scale);
		}

		if ((basePckr->do_write_fom_maps || basePckr->do_read_fom_maps) && !basePckr->do_amyloid)
		{
			FileName fn_tmp;
			Image<RFLOAT> It;
			It() = Mccfplot;
			fn_tmp = basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + "_combinedPLOT.spi";
			It.write(fn_tmp);
		}
	}
	else
	{
#ifdef TIMING
		basePckr->timer.tic(basePckr->TIMING_B9);
#endif
		CTIC(timer,"finalPeakPrune");
		basePckr->prunePeakClusters(peaks, min_distance_pix, scale);
		CTOC(timer,"finalPeakPrune");

		basePckr->removeTooCloselyNeighbouringPeaks(peaks, min_distance_pix, scale);

		MetaDataTable MDout;
		double sum_fom = 0.0;
		for (size_t ipeak = 0; ipeak < peaks.size(); ipeak++)
		{
			MDout.addObject();
			MDout.setValue(EMDL_IMAGE_COORD_X, (RFLOAT)(peaks[ipeak].x) / scale);
			MDout.setValue(EMDL_IMAGE_COORD_Y, (RFLOAT)(peaks[ipeak].y) / scale);
			MDout.setValue(EMDL_PARTICLE_CLASS, peaks[ipeak].ref + 1);
			MDout.setValue(EMDL_PARTICLE_AUTOPICK_FOM, peaks[ipeak].fom);
			MDout.setValue(EMDL_ORIENT_PSI, peaks[ipeak].psi);
			sum_fom += (double)peaks[ipeak].fom;
		}
		FileName fn_tmp = basePckr->getOutputRootName(fn_mic) + "_" + basePckr->fn_out + ".star";
		MDout.write(fn_tmp);
		basePckr->recordLocalPickStat(fn_mic, (long int)peaks.size(), sum_fom, true, !peaks.empty());
#ifdef TIMING
		basePckr->timer.toc(basePckr->TIMING_B9);
#endif
	}
}

namespace {

__global__ void k_logWindowScaleCtf(
	const cufftDoubleComplex *__restrict__ src_f,
	cufftDoubleComplex *__restrict__ dst_f,
	const double *__restrict__ d_fctf,
	int mic_size,
	int mic_fx,
	int work_size,
	int work_fx,
	double inv_mic_npix)
{
	const size_t n = (size_t)work_size * (size_t)work_fx;
	const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
	if (idx >= n) return;
	const int i = (int)(idx / (size_t)work_fx);
	const int j = (int)(idx - (size_t)i * (size_t)work_fx);
	const int ip = (i < work_fx) ? i : (i - work_size);
	const int ii = (ip < 0) ? (ip + mic_size) : ip;
	const cufftDoubleComplex s = src_f[(size_t)ii * (size_t)mic_fx + (size_t)j];
	double re = s.x * inv_mic_npix;
	double im = s.y * inv_mic_npix;
	if (d_fctf != NULL)
	{
		const double c = d_fctf[idx];
		re /= c;
		im /= c;
	}
	dst_f[idx] = make_cuDoubleComplex(re, im);
}

__global__ void k_logMulWeight(
	const cufftDoubleComplex *__restrict__ fmic,
	const double *__restrict__ w,
	cufftDoubleComplex *__restrict__ out_f,
	size_t n)
{
	const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
	if (idx >= n) return;
	const cufftDoubleComplex v = fmic[idx];
	const double wt = w[idx];
	out_f[idx] = make_cuDoubleComplex(v.x * wt, v.y * wt);
}

__global__ void k_logInitBest(float *__restrict__ best_fom, float *__restrict__ best_size, size_t n)
{
	const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
	if (idx >= n) return;
	best_fom[idx] = -999.f;
	best_size[idx] = -999.f;
}

__global__ void k_logAccumBest(
	const double *__restrict__ maux,
	float *__restrict__ best_fom,
	float *__restrict__ best_size,
	float diam_f,
	size_t n)
{
	const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
	if (idx >= n) return;
	const double v = maux[idx];
	if (v > (double)best_fom[idx])
	{
		best_fom[idx] = (float)v;
		best_size[idx] = diam_f;
	}
}

struct LoGGpuDeviceCache
{
	std::mutex mu;
	int dev_id = -1;
	cudaStream_t st = NULL;
	int mic_size = 0;
	int work_size = 0;
	int n_diams = 0;
	uint64_t weights_hash = 0;
	cufftHandle plan_d2z = 0;
	cufftHandle plan_z2d = 0;
	bool has_d2z = false;
	bool has_z2d = false;
	double *d_mic_real = NULL;
	cufftDoubleComplex *d_mic_fft = NULL;
	cufftDoubleComplex *d_work_fmic = NULL;
	cufftDoubleComplex *d_work_fft = NULL;
	double *d_work_real = NULL;
	double *d_fctf = NULL;
	double *d_weights = NULL;
	float *d_best_fom = NULL;
	float *d_best_size = NULL;

	void releaseLocked()
	{
		if (dev_id >= 0)
			cudaSetDevice(dev_id);
		if (st) cudaStreamSynchronize(st);
		if (has_z2d) { cufftDestroy(plan_z2d); has_z2d = false; }
		if (has_d2z) { cufftDestroy(plan_d2z); has_d2z = false; }
		if (d_best_size) { cudaFree(d_best_size); d_best_size = NULL; }
		if (d_best_fom)  { cudaFree(d_best_fom);  d_best_fom = NULL; }
		if (d_weights)   { cudaFree(d_weights);   d_weights = NULL; }
		if (d_fctf)      { cudaFree(d_fctf);      d_fctf = NULL; }
		if (d_work_real) { cudaFree(d_work_real); d_work_real = NULL; }
		if (d_work_fft)  { cudaFree(d_work_fft);  d_work_fft = NULL; }
		if (d_work_fmic) { cudaFree(d_work_fmic); d_work_fmic = NULL; }
		if (d_mic_fft)   { cudaFree(d_mic_fft);   d_mic_fft = NULL; }
		if (d_mic_real)  { cudaFree(d_mic_real);  d_mic_real = NULL; }
		mic_size = work_size = n_diams = 0;
		weights_hash = 0;
		cudaGetLastError();
	}

	~LoGGpuDeviceCache()
	{
		// Avoid CUDA calls at static destruction time when CUDA runtime may already be torn down
	}
};

static LoGGpuDeviceCache *getLoGGpuCache(int dev_id)
{
	static std::mutex reg_mu;
	static std::map<int, LoGGpuDeviceCache*> reg;
	std::lock_guard<std::mutex> lk(reg_mu);
	auto it = reg.find(dev_id);
	if (it != reg.end())
		return it->second;
	LoGGpuDeviceCache *c = new LoGGpuDeviceCache();
	c->dev_id = dev_id;
	reg[dev_id] = c;
	return c;
}

} // anonymous namespace

bool cudaAutoPickLoGComputeBestFomSize(
	const RFLOAT *h_mic_real,
	int mic_size,
	int work_size,
	const RFLOAT *h_fctf,
	const std::vector<RFLOAT> &diams,
	const std::vector<std::vector<RFLOAT> > &weights,
	float *h_best_fom,
	float *h_best_size,
	int gpu_dev_id)
{
	if (gpu_dev_id < 0 || !h_mic_real || !h_best_fom || !h_best_size ||
	    mic_size <= 0 || work_size <= 0 || work_size > mic_size ||
	    diams.empty() || weights.size() != diams.size())
		return false;

	const int mic_fx = mic_size / 2 + 1;
	const int work_fx = work_size / 2 + 1;
	const size_t mic_npix = (size_t)mic_size * (size_t)mic_size;
	const size_t mic_fsize = (size_t)mic_size * (size_t)mic_fx;
	const size_t work_npix = (size_t)work_size * (size_t)work_size;
	const size_t work_fsize = (size_t)work_size * (size_t)work_fx;
	const int n_diams = (int)diams.size();
	for (int d = 0; d < n_diams; d++)
		if (weights[(size_t)d].size() != work_fsize)
			return false;

	// Full FNV-1a hash of all diams and Fourier weights to guarantee zero cache collisions
	uint64_t whash = 1469598103934665603ULL;
	whash ^= (uint64_t)n_diams; whash *= 1099511628211ULL;
	whash ^= (uint64_t)work_fsize; whash *= 1099511628211ULL;
	for (int d = 0; d < n_diams; d++)
	{
		const double dm = (double)diams[(size_t)d];
		uint64_t db = 0;
		std::memcpy(&db, &dm, sizeof(double));
		whash ^= db; whash *= 1099511628211ULL;
		const RFLOAT *wp = weights[(size_t)d].data();
		for (size_t i = 0; i < work_fsize; i++)
		{
			const double wv = (double)wp[i];
			uint64_t wb = 0;
			std::memcpy(&wb, &wv, sizeof(double));
			whash ^= wb; whash *= 1099511628211ULL;
		}
	}

	LoGGpuDeviceCache *c = getLoGGpuCache(gpu_dev_id);
	std::lock_guard<std::mutex> lk(c->mu);
	ScopedCudaDeviceGuard dev_guard(true, gpu_dev_id);
	if (!dev_guard.ok())
		return false;

	if (!c->st)
	{
		if (cudaStreamCreateWithFlags(&c->st, cudaStreamNonBlocking) != cudaSuccess)
		{
			cudaGetLastError();
			return false;
		}
	}

	const bool need_alloc = (c->mic_size != mic_size || c->work_size != work_size ||
	                         c->n_diams != n_diams || !c->has_d2z || !c->has_z2d);
	if (need_alloc)
	{
		// Serialize multi-rank VRAM preflight + allocation + cuFFT planning per GPU
		// so concurrent MPI ranks sharing a 11-12 GB GPU cannot race cudaMemGetInfo/cudaMalloc.
		CudaDeviceSemGuard sem_guard;
		sem_guard.lock(gpu_dev_id, 0x4C4F4750u); // 'LOGP'
		c->releaseLocked();
		const size_t need_bytes =
			mic_npix * sizeof(double) +
			mic_fsize * sizeof(cufftDoubleComplex) +
			2ULL * work_fsize * sizeof(cufftDoubleComplex) +
			work_npix * sizeof(double) +
			work_fsize * sizeof(double) +
			(size_t)n_diams * work_fsize * sizeof(double) +
			2ULL * work_npix * sizeof(float);
		size_t mfree = 0, mtot = 0;
		if (cudaMemGetInfo(&mfree, &mtot) != cudaSuccess || mfree < need_bytes * 2ULL + (256ULL << 20))
		{
			cudaGetLastError();
			return false;
		}
		if (cudaMalloc(&c->d_mic_real,  mic_npix * sizeof(double)) != cudaSuccess ||
		    cudaMalloc(&c->d_mic_fft,   mic_fsize * sizeof(cufftDoubleComplex)) != cudaSuccess ||
		    cudaMalloc(&c->d_work_fmic, work_fsize * sizeof(cufftDoubleComplex)) != cudaSuccess ||
		    cudaMalloc(&c->d_work_fft,  work_fsize * sizeof(cufftDoubleComplex)) != cudaSuccess ||
		    cudaMalloc(&c->d_work_real, work_npix * sizeof(double)) != cudaSuccess ||
		    cudaMalloc(&c->d_fctf,      work_fsize * sizeof(double)) != cudaSuccess ||
		    cudaMalloc(&c->d_weights,   (size_t)n_diams * work_fsize * sizeof(double)) != cudaSuccess ||
		    cudaMalloc(&c->d_best_fom,  work_npix * sizeof(float)) != cudaSuccess ||
		    cudaMalloc(&c->d_best_size, work_npix * sizeof(float)) != cudaSuccess)
		{
			c->releaseLocked();
			return false;
		}
		if (cufftPlan2d(&c->plan_d2z, mic_size, mic_size, CUFFT_D2Z) != CUFFT_SUCCESS)
		{
			c->releaseLocked();
			return false;
		}
		c->has_d2z = true;
		if (cufftPlan2d(&c->plan_z2d, work_size, work_size, CUFFT_Z2D) != CUFFT_SUCCESS)
		{
			c->releaseLocked();
			return false;
		}
		c->has_z2d = true;
		if (cufftSetStream(c->plan_d2z, c->st) != CUFFT_SUCCESS ||
		    cufftSetStream(c->plan_z2d, c->st) != CUFFT_SUCCESS)
		{
			c->releaseLocked();
			return false;
		}
		c->mic_size = mic_size;
		c->work_size = work_size;
		c->n_diams = n_diams;
		c->weights_hash = 0;
	}

	if (c->weights_hash != whash)
	{
		std::vector<double> flat_w((size_t)n_diams * work_fsize);
		for (int d = 0; d < n_diams; d++)
		{
			const RFLOAT *src = weights[(size_t)d].data();
			double *dst = flat_w.data() + (size_t)d * work_fsize;
			for (size_t i = 0; i < work_fsize; i++)
				dst[i] = (double)src[i];
		}
		if (cudaMemcpyAsync(c->d_weights, flat_w.data(), flat_w.size() * sizeof(double), cudaMemcpyHostToDevice, c->st) != cudaSuccess ||
		    cudaStreamSynchronize(c->st) != cudaSuccess)
		{
			c->releaseLocked();
			return false;
		}
		c->weights_hash = whash;
	}

	auto failSync = [&]() -> bool {
		if (c->st) cudaStreamSynchronize(c->st);
		cudaGetLastError();
		return false;
	};

	// Upload micrograph real image (convert if RFLOAT is float)
	if (sizeof(RFLOAT) == sizeof(double))
	{
		if (cudaMemcpyAsync(c->d_mic_real, h_mic_real, mic_npix * sizeof(double), cudaMemcpyHostToDevice, c->st) != cudaSuccess)
			return failSync();
	}
	else
	{
		std::vector<double> tmp_mic(mic_npix);
		for (size_t i = 0; i < mic_npix; i++) tmp_mic[i] = (double)h_mic_real[i];
		if (cudaMemcpyAsync(c->d_mic_real, tmp_mic.data(), mic_npix * sizeof(double), cudaMemcpyHostToDevice, c->st) != cudaSuccess ||
		    cudaStreamSynchronize(c->st) != cudaSuccess)
			return failSync();
	}

	if (h_fctf != NULL)
	{
		if (sizeof(RFLOAT) == sizeof(double))
		{
			if (cudaMemcpyAsync(c->d_fctf, h_fctf, work_fsize * sizeof(double), cudaMemcpyHostToDevice, c->st) != cudaSuccess)
				return failSync();
		}
		else
		{
			std::vector<double> tmp_ctf(work_fsize);
			for (size_t i = 0; i < work_fsize; i++) tmp_ctf[i] = (double)h_fctf[i];
			if (cudaMemcpyAsync(c->d_fctf, tmp_ctf.data(), work_fsize * sizeof(double), cudaMemcpyHostToDevice, c->st) != cudaSuccess ||
			    cudaStreamSynchronize(c->st) != cudaSuccess)
				return failSync();
		}
	}

	if (cufftExecD2Z(c->plan_d2z, c->d_mic_real, c->d_mic_fft) != CUFFT_SUCCESS)
		return failSync();

	const int nthr = 256;
	const int nblk_f = (int)((work_fsize + nthr - 1) / nthr);
	const int nblk_r = (int)((work_npix + nthr - 1) / nthr);
	k_logWindowScaleCtf<<<nblk_f, nthr, 0, c->st>>>(
		c->d_mic_fft, c->d_work_fmic, h_fctf ? c->d_fctf : NULL,
		mic_size, mic_fx, work_size, work_fx, 1.0 / (double)mic_npix);
	if (cudaGetLastError() != cudaSuccess)
		return failSync();
	k_logInitBest<<<nblk_r, nthr, 0, c->st>>>(c->d_best_fom, c->d_best_size, work_npix);
	if (cudaGetLastError() != cudaSuccess)
		return failSync();

	for (int d = 0; d < n_diams; d++)
	{
		k_logMulWeight<<<nblk_f, nthr, 0, c->st>>>(
			c->d_work_fmic, c->d_weights + (size_t)d * work_fsize, c->d_work_fft, work_fsize);
		if (cudaGetLastError() != cudaSuccess)
			return failSync();
		if (cufftExecZ2D(c->plan_z2d, c->d_work_fft, c->d_work_real) != CUFFT_SUCCESS)
			return failSync();
		k_logAccumBest<<<nblk_r, nthr, 0, c->st>>>(
			c->d_work_real, c->d_best_fom, c->d_best_size, (float)diams[(size_t)d], work_npix);
		if (cudaGetLastError() != cudaSuccess)
			return failSync();
	}

	if (cudaMemcpyAsync(h_best_fom,  c->d_best_fom,  work_npix * sizeof(float), cudaMemcpyDeviceToHost, c->st) != cudaSuccess ||
	    cudaMemcpyAsync(h_best_size, c->d_best_size, work_npix * sizeof(float), cudaMemcpyDeviceToHost, c->st) != cudaSuccess ||
	    cudaStreamSynchronize(c->st) != cudaSuccess)
		return failSync();
	return true;
}
