// SPDX-License-Identifier: GPL-2.0-or-later
// Adapted from genisvalentin/relion (Genis Valentin & contributors, GPL-2.0-or-later)
// Modified 2026 by RELION-5 Neon contributors (LabBMH).
#ifndef I49_WRITER_H_
#define I49_WRITER_H_
// I49-S3: asynchronous writer for the per-iteration reference maps (run_itNNN_half?_class001.mrc).
// The caller still copies the map (as before); the float conversion and the file write run on one background
// thread. Files are byte-identical to the synchronous write. Final-iteration maps stay synchronous.
// MlOptimiser::write flushes before every write and MlOptimiser(Mpi)::iterate flushes at the end.
// RELION_I49_ASYNCWRITE=0 writes synchronously.
#include "src/image.h"
#include <atomic>
#include <condition_variable>
#include <exception>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <cstdlib>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include <fstream>
#include <iterator>
#include <string>
#include <cstdio>

namespace i49w {
inline bool poolOn()   // RELION_I49_WRITERPOOL=0: a new image per map (opt/int6 @ 1ef32cd1 behaviour)
{
	static const bool on = [] { const char *e = std::getenv("RELION_I49_WRITERPOOL"); return !(e != NULL && e[0] == '0'); }();
	return on;
}
inline bool checkMode()
{
	static const bool on = [] { const char *e = std::getenv("RELION_I49_WRITERCHECK"); return (e != NULL && e[0] == '1'); }();
	return on;
}
inline bool enabled()
{
	static const bool on = [] { const char *e = std::getenv("RELION_I49_ASYNCWRITE"); return !(e != NULL && e[0] == '0'); }();
	return on;
}
struct Writer {
	std::mutex mu;
	std::condition_variable cv, cv_done;
	std::deque<std::pair<Image<RFLOAT> *, FileName> > q;
	std::vector<Image<RFLOAT> *> pool;   // I49-S4: written images are recycled, so the next copy reuses the allocation
	bool stop = false;
	int busy = 0;
	std::exception_ptr err;
	std::thread th;
	Writer() { th = std::thread([this] { run(); }); }
	~Writer()
	{
		{ std::lock_guard<std::mutex> g(mu); stop = true; }
		cv.notify_all();
		if (th.joinable()) th.join();
		for (Image<RFLOAT> *p : pool) delete p;
	}
	void run()
	{
#ifdef _OPENMP
		// Prevent writeMRC stats reduction from spawning a full-node OpenMP team concurrently with next iter
		omp_set_num_threads(1);
#endif
		for (;;)
		{
			std::pair<Image<RFLOAT> *, FileName> job;
			{
				std::unique_lock<std::mutex> l(mu);
				cv.wait(l, [this] { return stop || !q.empty(); });
				if (q.empty()) return;   // stop requested and drained
				job = q.front(); q.pop_front(); busy++;
			}
			std::exception_ptr cur_err;
			try
			{
				job.first->write(job.second);
				if (checkMode())
				{
					Image<RFLOAT> fresh;
					fresh() = (*job.first)();
					fresh.setSamplingRateInHeader(job.first->samplingRateX());
					const FileName fn_chk = job.second + ".i49chk.mrc";
					fresh.write(fn_chk);
					std::ifstream a(job.second.c_str(), std::ios::binary), b(fn_chk.c_str(), std::ios::binary);
					std::string sa((std::istreambuf_iterator<char>(a)), std::istreambuf_iterator<char>());
					std::string sb((std::istreambuf_iterator<char>(b)), std::istreambuf_iterator<char>());
					bool same = (sa.size() == sb.size() && sa.size() >= 1024);
					if (same) same = (sa.compare(0, 224, sb, 0, 224) == 0) && (sa.compare(1024, std::string::npos, sb, 1024, std::string::npos) == 0);
					std::fprintf(stderr, "I49_WRITER_CHECK %s bytes=%zu identical_except_label=%d\n", job.second.c_str(), sa.size(), (int)same);
					std::remove(fn_chk.c_str());
				}
			}
			catch (...)
			{
				cur_err = std::current_exception();
			}
			{
				std::lock_guard<std::mutex> g(mu);
				if (cur_err && !err) err = cur_err;
				busy--;
				const size_t img_bytes = (job.first != NULL) ? (static_cast<size_t>(NZYXSIZE((*job.first)())) * sizeof(RFLOAT)) : 0;
				if (!cur_err && poolOn() && pool.size() < 2 && img_bytes <= (128ULL << 20))
				{
					pool.push_back(job.first);
					job.first = NULL;
				}
			}
			delete job.first;
			cv_done.notify_all();
		}
	}
	// An image to fill and push: a recycled one when available (same-shape copies then skip the allocation and
	// its page faults; MultidimArray::operator= keeps the buffer when the shape matches), else a new one.
	Image<RFLOAT> *acquire()
	{
		std::lock_guard<std::mutex> g(mu);
		if (pool.empty()) return new Image<RFLOAT>();
		Image<RFLOAT> *p = pool.back(); pool.pop_back();
		return p;
	}
	void push(Image<RFLOAT> *img, const FileName &fn)
	{
		{ std::lock_guard<std::mutex> g(mu); q.emplace_back(img, fn); }
		cv.notify_one();
	}
	void flush()
	{
		std::exception_ptr pending;
		{
			std::unique_lock<std::mutex> l(mu);
			cv_done.wait(l, [this] { return q.empty() && busy == 0; });
			pending = err;
			err = nullptr;
		}
		if (pending)
			std::rethrow_exception(pending);
	}
};
inline std::atomic<bool> &writerStarted() { static std::atomic<bool> s(false); return s; }
inline Writer &writer() { writerStarted().store(true, std::memory_order_release); static Writer w; return w; }
inline bool &asyncScope() { static thread_local bool s = false; return s; }
struct AsyncScopeGuard {
	bool prev;
	explicit AsyncScopeGuard(bool active) : prev(asyncScope()) { asyncScope() = active; }
	~AsyncScopeGuard() { asyncScope() = prev; }
	AsyncScopeGuard(const AsyncScopeGuard &) = delete;
	AsyncScopeGuard &operator=(const AsyncScopeGuard &) = delete;
};
inline void flush() { if (enabled() && writerStarted().load(std::memory_order_acquire)) writer().flush(); }
} // namespace i49w

#endif
