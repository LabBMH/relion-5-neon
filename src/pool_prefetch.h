// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
/***************************************************************************
 *
 * Sorted sequential --pool image loader & RAII single-worker AsyncPoolLoader
 * for double-buffered NAS/scratch image prefetching.
 *
 * Thread-safety contract:
 *  - AsyncPoolLoader worker thread ONLY performs file I/O (MrcsFastReader /
 *    fImageHandler) into its private staged buffer.
 *  - It NEVER touches MPI, CUDA, OpenMP, Experiment, or MlOptimiser state.
 *  - Caller resolves all final particle file paths (including scratch lookup)
 *    on the main thread before calling submit().
 *
 ***************************************************************************/
#ifndef POOL_PREFETCH_H_
#define POOL_PREFETCH_H_

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/filename.h"
#include "src/image.h"
#include "src/mrcs_reader.h"
#include "src/multidim_array.h"

namespace PoolPrefetch
{

inline size_t getPoolReaderThreads()
{
	static const size_t cached = []() -> size_t {
		size_t n = 4; // matches parallel NFS (nconnect=4)
		const char *env = std::getenv("RELION_POOL_READER_THREADS");
		if (env != NULL && env[0] != '\0')
		{
			long v = std::strtol(env, NULL, 10);
			if (v < 1) n = 1;
			else if (v > 16) n = 16;
			else n = static_cast<size_t>(v);
		}
		return n;
	}();
	return cached;
}

inline void loadPoolImagesFast(
	const std::vector<FileName> &resolved_fns,
	std::vector<MultidimArray<RFLOAT> > &out_imgs,
	MrcsFastReader::MrcsFdCache *fd_cache = nullptr,
	bool advise_dontneed = false,
	size_t max_io_threads = 0)
{
	const size_t n_imgs = resolved_fns.size();
	out_imgs.clear();
	out_imgs.resize(n_imgs);
	if (n_imgs == 0)
		return;

	struct StackGroup
	{
		FileName fn_stack;
		std::vector<MrcsFastReader::SliceRequest> reqs;
	};

	std::unordered_map<std::string, size_t> stack_to_idx;
	std::vector<StackGroup> stack_groups;
	std::vector<size_t> fallback_indices;
	stack_groups.reserve(std::min<size_t>(n_imgs, 64));

	for (size_t i = 0; i < n_imgs; i++)
	{
		long int imgno = 0;
		FileName fn_stack;
		resolved_fns[i].decompose(imgno, fn_stack);
		if (MrcsFastReader::isFastMrcsEligible(fn_stack, imgno))
		{
			auto it = stack_to_idx.find(fn_stack);
			size_t gidx;
			if (it == stack_to_idx.end())
			{
				gidx = stack_groups.size();
				stack_to_idx[fn_stack] = gidx;
				stack_groups.push_back(StackGroup{fn_stack, {}});
			}
			else
			{
				gidx = it->second;
			}
			stack_groups[gidx].reqs.push_back(MrcsFastReader::SliceRequest{imgno - 1, i});
		}
		else
		{
			fallback_indices.push_back(i);
		}
	}

	const size_t n_groups = stack_groups.size();
	const size_t req_io = (max_io_threads > 0) ? max_io_threads : getPoolReaderThreads();
	const size_t n_io = std::min<size_t>(req_io, n_groups);

	auto processGroup = [&](size_t g, std::vector<uint8_t> &raw_buf, std::vector<size_t> &local_fb)
	{
		auto &reqs = stack_groups[g].reqs;
		if (reqs.size() > 1)
		{
			std::sort(reqs.begin(), reqs.end(),
				[](const MrcsFastReader::SliceRequest &a, const MrcsFastReader::SliceRequest &b) {
					return (a.slice_idx != b.slice_idx) ? (a.slice_idx < b.slice_idx) : (a.dst_index < b.dst_index);
				});
		}

		bool ok = MrcsFastReader::readSortedStackRaw(
			stack_groups[g].fn_stack,
			reqs,
			raw_buf,
			[&](size_t dst_idx, const uint8_t *raw_slice, const MrcsFastReader::MrcsStackMeta &meta) -> bool
			{
				MultidimArray<RFLOAT> &dst = out_imgs[dst_idx];
				dst.resize(meta.ny, meta.nx);
				const size_t npix = static_cast<size_t>(meta.nx) * static_cast<size_t>(meta.ny);
				MrcsFastReader::decodeSlice<RFLOAT>(raw_slice, npix, meta.mode, meta.swap, MULTIDIM_ARRAY(dst));
				dst.setXmippOrigin();
				return true;
			},
			advise_dontneed,
			(8ULL << 20),
			fd_cache);

		if (!ok)
		{
			for (size_t r = 0; r < reqs.size(); r++)
				local_fb.push_back(reqs[r].dst_index);
		}
	};

	if (n_io <= 1)
	{
		std::vector<uint8_t> raw_buf;
		for (size_t g = 0; g < n_groups; g++)
			processGroup(g, raw_buf, fallback_indices);
	}
	else
	{
		// Use dedicated std::thread workers (NEVER OpenMP, since this runs inside AsyncPoolLoader::workerLoop!)
		std::atomic<size_t> next_group(0);
		std::atomic<bool> failed(false);
		std::vector<std::vector<size_t> > thread_fb(n_io);
		std::vector<std::exception_ptr> thread_exc(n_io, nullptr);
		std::vector<std::thread> workers;
		workers.reserve(n_io - 1);

		auto joinAll = [&]()
		{
			for (auto &w : workers)
			{
				if (w.joinable())
					w.join();
			}
		};

		auto workerFn = [&](size_t tid)
		{
			try
			{
				std::vector<uint8_t> raw_buf;
				auto &local_fb = thread_fb[tid];
				while (!failed.load(std::memory_order_relaxed))
				{
					const size_t g = next_group.fetch_add(1, std::memory_order_relaxed);
					if (g >= n_groups)
						break;
					processGroup(g, raw_buf, local_fb);
				}
			}
			catch (...)
			{
				thread_exc[tid] = std::current_exception();
				failed.store(true, std::memory_order_relaxed);
			}
		};

		try
		{
			for (size_t t = 1; t < n_io; t++)
				workers.emplace_back(workerFn, t);
		}
		catch (...)
		{
			failed.store(true, std::memory_order_relaxed);
			joinAll();
			throw;
		}

		workerFn(0);
		joinAll();

		std::exception_ptr first_exc = nullptr;
		for (size_t t = 0; t < n_io; t++)
		{
			if (thread_exc[t])
			{
				first_exc = thread_exc[t];
				break;
			}
		}
		if (first_exc)
			std::rethrow_exception(first_exc);

		for (size_t t = 0; t < n_io; t++)
			fallback_indices.insert(fallback_indices.end(), thread_fb[t].begin(), thread_fb[t].end());
	}

	if (!fallback_indices.empty())
	{
		fImageHandler hFile;
		FileName fn_open_stack = "";
		for (size_t k = 0; k < fallback_indices.size(); k++)
		{
			const size_t idx = fallback_indices[k];
			const FileName &fn_img = resolved_fns[idx];
			long int dump = 0;
			FileName fn_stack;
			fn_img.decompose(dump, fn_stack);
			if (fn_stack != fn_open_stack)
			{
				hFile.openFile(fn_stack, WRITE_READONLY);
				fn_open_stack = fn_stack;
			}
			Image<RFLOAT> img;
			img.readFromOpenFile(fn_img, hFile, -1, false);
			img().setXmippOrigin();
			out_imgs[idx] = std::move(img());
		}
	}
}

class AsyncPoolLoader
{
public:
	AsyncPoolLoader() = default;

	~AsyncPoolLoader()
	{
		shutdown();
	}

	AsyncPoolLoader(const AsyncPoolLoader &) = delete;
	AsyncPoolLoader &operator=(const AsyncPoolLoader &) = delete;

	void setFdCache(MrcsFastReader::MrcsFdCache *cache, bool advise_dontneed = false, size_t max_io_threads = 0)
	{
		std::unique_lock<std::mutex> lk(mtx_);
		cv_done_.wait(lk, [&]() { return !busy_; });
		fd_cache_ = cache;
		advise_dontneed_ = advise_dontneed;
		max_io_threads_ = max_io_threads;
	}

	void submit(std::vector<FileName> resolved_fns)
	{
		ensureStarted();
		{
			std::unique_lock<std::mutex> lk(mtx_);
			cv_done_.wait(lk, [&]() { return !busy_; });
			pending_fns_ = std::move(resolved_fns);
			staged_imgs_.clear();
			err_ = nullptr;
			busy_ = true;
			has_work_ = true;
		}
		cv_work_.notify_one();
	}

	void waitAndTake(std::vector<MultidimArray<RFLOAT> > &dst)
	{
		std::exception_ptr err_out = nullptr;
		{
			std::unique_lock<std::mutex> lk(mtx_);
			cv_done_.wait(lk, [&]() { return !busy_; });
			err_out = err_;
			err_ = nullptr;
			if (!err_out)
				dst.swap(staged_imgs_);
			staged_imgs_.clear();
		}
		if (err_out)
			std::rethrow_exception(err_out);
	}

	void shutdown()
	{
		{
			std::lock_guard<std::mutex> lk(mtx_);
			if (!started_)
				return;
			stop_ = true;
		}
		cv_work_.notify_one();
		if (worker_.joinable())
			worker_.join();
		started_ = false;
		stop_ = false;
		busy_ = false;
		has_work_ = false;
		staged_imgs_.clear();
		pending_fns_.clear();
		err_ = nullptr;
	}

private:
	void ensureStarted()
	{
		if (started_)
			return;
		stop_ = false;
		busy_ = false;
		has_work_ = false;
		started_ = true;
		worker_ = std::thread([this]() { workerLoop(); });
	}

	void workerLoop()
	{
		while (true)
		{
			std::vector<FileName> local_fns;
			MrcsFastReader::MrcsFdCache *local_cache = nullptr;
			bool local_dontneed = false;
			size_t local_io_threads = 0;
			{
				std::unique_lock<std::mutex> lk(mtx_);
				cv_work_.wait(lk, [&]() { return stop_ || has_work_; });
				if (stop_ && !has_work_)
					return;
				local_fns.swap(pending_fns_);
				local_cache = fd_cache_;
				local_dontneed = advise_dontneed_;
				local_io_threads = max_io_threads_;
				has_work_ = false;
			}

			std::vector<MultidimArray<RFLOAT> > local_imgs;
			std::exception_ptr local_err = nullptr;
			try
			{
				loadPoolImagesFast(local_fns, local_imgs, local_cache, local_dontneed, local_io_threads);
			}
			catch (...)
			{
				local_err = std::current_exception();
			}

			{
				std::lock_guard<std::mutex> lk(mtx_);
				staged_imgs_.swap(local_imgs);
				err_ = local_err;
				busy_ = false;
			}
			cv_done_.notify_all();
		}
	}

	std::mutex mtx_;
	std::condition_variable cv_work_;
	std::condition_variable cv_done_;
	std::thread worker_;
	bool started_ = false;
	bool stop_ = false;
	bool busy_ = false;
	bool has_work_ = false;
	std::vector<FileName> pending_fns_;
	std::vector<MultidimArray<RFLOAT> > staged_imgs_;
	std::exception_ptr err_ = nullptr;
	MrcsFastReader::MrcsFdCache *fd_cache_ = nullptr;
	bool advise_dontneed_ = false;
	size_t max_io_threads_ = 0;
};

} // namespace PoolPrefetch

#endif // POOL_PREFETCH_H_
