// SPDX-License-Identifier: GPL-2.0-or-later
// Copyright (C) 2026 RELION-5 Neon contributors (LabBMH).
#ifndef RELION_MRCS_WRITER_H_
#define RELION_MRCS_WRITER_H_

#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <limits>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "src/error.h"
#include "src/float16.h"

namespace relion_io {

// Dynamically query Linux /proc/meminfo MemAvailable (bytes) for sizing
// streaming/prefetch/EER buffers cleanly across 64 GB..256+ GB workstations.
inline uint64_t getAvailableRamBytes()
{
#ifdef __linux__
	FILE *fp = std::fopen("/proc/meminfo", "r");
	if (fp != NULL)
	{
		char line[256];
		uint64_t avail_kb = 0, free_kb = 0, total_kb = 0;
		while (std::fgets(line, sizeof(line), fp) != NULL)
		{
			unsigned long long v = 0;
			if (std::sscanf(line, "MemAvailable: %llu kB", &v) == 1)
				avail_kb = (uint64_t)v;
			else if (std::sscanf(line, "MemFree: %llu kB", &v) == 1)
				free_kb = (uint64_t)v;
			else if (std::sscanf(line, "MemTotal: %llu kB", &v) == 1)
				total_kb = (uint64_t)v;
		}
		std::fclose(fp);
		if (avail_kb > 0) return avail_kb * 1024ULL;
		if (free_kb > 0)  return free_kb * 1024ULL;
		if (total_kb > 0) return (total_kb * 1024ULL) / 2ULL;
	}
#endif
	long pages = sysconf(_SC_PHYS_PAGES);
	long psize = sysconf(_SC_PAGE_SIZE);
	if (pages > 0 && psize > 0)
		return ((uint64_t)pages * (uint64_t)psize) / 2ULL;
	return 8ULL * 1024ULL * 1024ULL * 1024ULL;
}

inline void writeAllFd(int fd, const void *buf, size_t nbytes, const std::string &path)
{
	const char *p = static_cast<const char*>(buf);
	size_t remaining = nbytes;
	while (remaining > 0)
	{
		ssize_t w = ::write(fd, p, remaining);
		if (w < 0)
		{
			if (errno == EINTR) continue;
			REPORT_ERROR("writeAllFd: write failed on " + path + ": " + std::strerror(errno));
		}
		if (w == 0)
			REPORT_ERROR("writeAllFd: short write (0 bytes) on " + path);
		p += w;
		remaining -= (size_t)w;
	}
}

inline void pwriteAllFd(int fd, const void *buf, size_t nbytes, off_t offset, const std::string &path)
{
	const char *p = static_cast<const char*>(buf);
	size_t remaining = nbytes;
	off_t cur = offset;
	while (remaining > 0)
	{
		ssize_t w = ::pwrite(fd, p, remaining, cur);
		if (w < 0)
		{
			if (errno == EINTR) continue;
			REPORT_ERROR("pwriteAllFd: pwrite failed on " + path + ": " + std::strerror(errno));
		}
		if (w == 0)
			REPORT_ERROR("pwriteAllFd: short pwrite (0 bytes) on " + path);
		p += w;
		remaining -= (size_t)w;
		cur += w;
	}
}

// Atomic temp-file write + rename so companion .star files never exist before
// their .mrcs payload is closed and error-checked (critical for --only_do_unfinished).
inline void writeBytesAtomically(const std::string &path, const void *data, size_t nbytes)
{
	static std::atomic<uint64_t> tmp_seq(0);
	std::ostringstream oss;
	oss << path << ".tmp." << (long)getpid() << "." << tmp_seq.fetch_add(1, std::memory_order_relaxed);
	const std::string tmp_path = oss.str();

	int fd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0666);
	if (fd < 0)
		REPORT_ERROR("writeBytesAtomically: failed to open " + tmp_path + ": " + std::strerror(errno));

	try
	{
		writeAllFd(fd, data, nbytes, tmp_path);
	}
	catch (...)
	{
		::close(fd);
		::unlink(tmp_path.c_str());
		throw;
	}

	if (::close(fd) != 0)
	{
		const int err = errno;
		::unlink(tmp_path.c_str());
		REPORT_ERROR("writeBytesAtomically: close failed on " + tmp_path + ": " + std::strerror(err));
	}

	if (::rename(tmp_path.c_str(), path.c_str()) != 0)
	{
		const int err = errno;
		::unlink(tmp_path.c_str());
		REPORT_ERROR("writeBytesAtomically: rename " + tmp_path + " -> " + path + " failed: " + std::strerror(err));
	}
}

// Contiguous buffered MRC2014 2D stack (.mrcs) writer.
// Eliminates per-slice WRITE_APPEND NFS lock/reopen/seek storms while matching
// src/rwMRC.h header layout, float16 clamping semantics, and stats formulas.
class MrcsBufferedStackWriter
{
public:
	enum class StatsMode
	{
		RMS_OF_SLICE_STDDEV, // Preprocessing (relion_preprocess): sqrt(sum(std_p^2)/N)
		GLOBAL_STDDEV        // FrameRecombiner / ParticleSubtractor: sqrt(sum(v^2)/N_pix - mean^2)
	};

	struct SliceStats
	{
		double min_val;
		double max_val;
		double sum_val;
		double sum2_val;
		double slice_std;
	};

	MrcsBufferedStackWriter()
		: fd_(-1), nx_(0), ny_(0), nz_written_(0), angpix_(1.0),
		  write_float16_(false), stats_mode_(StatsMode::GLOBAL_STDDEV),
		  flush_threshold_(8ULL * 1024ULL * 1024ULL),
		  g_min_(std::numeric_limits<double>::max()),
		  g_max_(-std::numeric_limits<double>::max()),
		  g_sum_(0.0), g_sum2_(0.0), g_sum_std2_(0.0),
		  has_slices_(false)
	{}

	~MrcsBufferedStackWriter()
	{
		abortAndCleanup();
	}

	MrcsBufferedStackWriter(const MrcsBufferedStackWriter&) = delete;
	MrcsBufferedStackWriter& operator=(const MrcsBufferedStackWriter&) = delete;

	static void buildMrc2DStackHeader(
		unsigned char hdr_bytes[1024],
		int nx, int ny, int nz,
		double angpix, bool write_float16,
		double amin, double amax, double amean, double arms)
	{
		std::memset(hdr_bytes, 0, 1024);

		auto put_i32 = [&](size_t word_idx, int32_t v) {
			std::memcpy(hdr_bytes + word_idx * 4, &v, 4);
		};
		auto put_f32 = [&](size_t word_idx, float v) {
			std::memcpy(hdr_bytes + word_idx * 4, &v, 4);
		};

		put_i32(0, nx);
		put_i32(1, ny);
		put_i32(2, nz);
		put_i32(3, write_float16 ? 12 : 2);
		// nxStart, nyStart, nzStart = 0
		put_i32(7, nx);   // mx
		put_i32(8, ny);   // my
		put_i32(9, nz);   // mz
		// Exact match with Image::setSamplingRateInHeader() for 2D stacks (ZSIZE == 1):
		// a = angpix * nx, b = angpix * ny, c = (float)nz (so c/mz == 1.0)
		put_f32(10, (float)(angpix * (double)nx));
		put_f32(11, (float)(angpix * (double)ny));
		put_f32(12, (float)nz);
		put_f32(13, 90.0f);
		put_f32(14, 90.0f);
		put_f32(15, 90.0f);
		put_i32(16, 1); // mapc
		put_i32(17, 2); // mapr
		put_i32(18, 3); // maps
		put_f32(19, (float)amin);
		put_f32(20, (float)amax);
		put_f32(21, (float)amean);
		put_i32(22, 0); // ispg = 0 (2D stack)
		put_i32(23, 0); // nsymbt = 0
		// extra[25] (words 24..48) = 0, x/y/zOrigin (words 49..51) = 0
		hdr_bytes[52 * 4 + 0] = 'M';
		hdr_bytes[52 * 4 + 1] = 'A';
		hdr_bytes[52 * 4 + 2] = 'P';
		hdr_bytes[52 * 4 + 3] = ' ';
		// Little-endian IEEE machine stamp (matches rwMRC.h)
		hdr_bytes[53 * 4 + 0] = 0x44;
		hdr_bytes[53 * 4 + 1] = 0x41;
		hdr_bytes[53 * 4 + 2] = 0x00;
		hdr_bytes[53 * 4 + 3] = 0x00;
		put_f32(54, (float)arms);
		put_i32(55, 1); // nlabl = 1

		char label[80];
		std::memset(label, 0, sizeof(label));
		std::string prefix = "Relion ";
#ifdef PACKAGE_VERSION
		prefix += PACKAGE_VERSION;
#endif
		prefix += "   ";
		std::time_t rawtime = std::time(NULL);
		struct tm tm_buf;
		struct tm *timeinfo = localtime_r(&rawtime, &tm_buf);
		char tbuf[48];
		tbuf[0] = '\0';
		if (timeinfo != NULL)
			std::strftime(tbuf, sizeof(tbuf), "%d-%b-%y  %R:%S", timeinfo);
		std::string full_lbl = prefix + tbuf;
		if (full_lbl.size() >= sizeof(label)) full_lbl.resize(sizeof(label) - 1);
		std::memcpy(hdr_bytes + 56 * 4, full_lbl.data(), full_lbl.size());
	}

	static SliceStats computeSliceStatsFP64(const double *data, size_t n_pix)
	{
		SliceStats st{0.0, 0.0, 0.0, 0.0, 0.0};
		if (n_pix == 0) return st;
		double mn = data[0], mx = data[0], s1 = 0.0, s2 = 0.0;
		for (size_t i = 0; i < n_pix; i++)
		{
			const double v = data[i];
			if (v < mn) mn = v;
			if (v > mx) mx = v;
			s1 += v;
			s2 += v * v;
		}
		const double inv_n = 1.0 / (double)n_pix;
		const double mean = s1 * inv_n;
		double var = s2 * inv_n - mean * mean;
		if (var < 0.0) var = 0.0;
		st.min_val = mn;
		st.max_val = mx;
		st.sum_val = s1;
		st.sum2_val = s2;
		st.slice_std = std::sqrt(var);
		return st;
	}

	static SliceStats computeSliceStatsFP32(const float *data, size_t n_pix)
	{
		SliceStats st{0.0, 0.0, 0.0, 0.0, 0.0};
		if (n_pix == 0) return st;
		double mn = data[0], mx = data[0], s1 = 0.0, s2 = 0.0;
		for (size_t i = 0; i < n_pix; i++)
		{
			const double v = static_cast<double>(data[i]);
			if (v < mn) mn = v;
			if (v > mx) mx = v;
			s1 += v;
			s2 += v * v;
		}
		const double inv_n = 1.0 / (double)n_pix;
		const double mean = s1 * inv_n;
		double var = s2 * inv_n - mean * mean;
		if (var < 0.0) var = 0.0;
		st.min_val = mn;
		st.max_val = mx;
		st.sum_val = s1;
		st.sum2_val = s2;
		st.slice_std = std::sqrt(var);
		return st;
	}

	void open(
		const std::string &path,
		int nx, int ny,
		double angpix,
		bool write_float16,
		StatsMode stats_mode = StatsMode::GLOBAL_STDDEV,
		size_t flush_threshold_bytes = 8ULL * 1024ULL * 1024ULL)
	{
		if (fd_ >= 0)
			REPORT_ERROR("MrcsBufferedStackWriter::open: already open (" + path_ + ")");
		path_ = path;
		nx_ = nx;
		ny_ = ny;
		nz_written_ = 0;
		angpix_ = (angpix > 0.0) ? angpix : 1.0;
		write_float16_ = write_float16;
		stats_mode_ = stats_mode;
		flush_threshold_ = (flush_threshold_bytes >= 65536ULL) ? flush_threshold_bytes : 65536ULL;
		g_min_ = std::numeric_limits<double>::max();
		g_max_ = -std::numeric_limits<double>::max();
		g_sum_ = 0.0;
		g_sum2_ = 0.0;
		g_sum_std2_ = 0.0;
		has_slices_ = false;
		buf_.clear();
		buf_.reserve(flush_threshold_ + sliceBytes());

		// Write to a sibling temp file and atomically rename() on finalize() so
		// in-place transforms (--i s.mrcs --o s.mrcs) never truncate unread input
		// and aborts never leave a half-written stack with a corrupt 0-slice header.
		static std::atomic<uint64_t> tmp_seq(0);
		std::ostringstream oss;
		oss << path_ << ".tmp." << (long)getpid() << "." << tmp_seq.fetch_add(1, std::memory_order_relaxed);
		tmp_path_ = oss.str();

		fd_ = ::open(tmp_path_.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0666);
		if (fd_ < 0)
		{
			const int err = errno;
			const std::string failed_tmp = tmp_path_;
			tmp_path_.clear();
			REPORT_ERROR("MrcsBufferedStackWriter::open: failed to open " + failed_tmp + ": " + std::strerror(err));
		}

		// Write placeholder 1024-byte header; finalized once at close via pwrite(..., 0)
		try
		{
			unsigned char hdr[1024];
			buildMrc2DStackHeader(hdr, nx_, ny_, 0, angpix_, write_float16_, 0.0, 0.0, 0.0, 0.0);
			writeAllFd(fd_, hdr, 1024, tmp_path_);
		}
		catch (...)
		{
			abortAndCleanup();
			throw;
		}
	}

	size_t sliceBytes() const
	{
		return (size_t)nx_ * (size_t)ny_ * (write_float16_ ? 2ULL : 4ULL);
	}

	void accumulateStats(const SliceStats &st)
	{
		if (!has_slices_)
		{
			g_min_ = st.min_val;
			g_max_ = st.max_val;
			has_slices_ = true;
		}
		else
		{
			if (st.min_val < g_min_) g_min_ = st.min_val;
			if (st.max_val > g_max_) g_max_ = st.max_val;
		}
		g_sum_ += st.sum_val;
		g_sum2_ += st.sum2_val;
		g_sum_std2_ += st.slice_std * st.slice_std;
	}

	void appendSliceFromFP64(const double *data)
	{
		const size_t npix = (size_t)nx_ * (size_t)ny_;
		const SliceStats st = computeSliceStatsFP64(data, npix);
		accumulateStats(st);

		const size_t sb = sliceBytes();
		const size_t off = buf_.size();
		buf_.resize(off + sb);
		if (write_float16_)
		{
			uint16_t *dst = reinterpret_cast<uint16_t*>(buf_.data() + off);
			for (size_t i = 0; i < npix; i++)
				dst[i] = float2half((float)data[i]);
		}
		else
		{
			float *dst = reinterpret_cast<float*>(buf_.data() + off);
			for (size_t i = 0; i < npix; i++)
				dst[i] = (float)data[i];
		}
		nz_written_++;
		if (buf_.size() >= flush_threshold_)
			flushBuffer();
	}

	void appendSliceFromFP32(const float *data)
	{
		const size_t npix = (size_t)nx_ * (size_t)ny_;
		const SliceStats st = computeSliceStatsFP32(data, npix);
		accumulateStats(st);

		const size_t sb = sliceBytes();
		const size_t off = buf_.size();
		buf_.resize(off + sb);
		if (write_float16_)
		{
			uint16_t *dst = reinterpret_cast<uint16_t*>(buf_.data() + off);
			for (size_t i = 0; i < npix; i++)
				dst[i] = float2half(data[i]);
		}
		else
		{
			std::memcpy(buf_.data() + off, data, npix * sizeof(float));
		}
		nz_written_++;
		if (buf_.size() >= flush_threshold_)
			flushBuffer();
	}

	void appendPreconvertedSlice(const void *raw_slice_bytes, const SliceStats &st)
	{
		accumulateStats(st);
		const size_t sb = sliceBytes();
		const size_t off = buf_.size();
		buf_.resize(off + sb);
		std::memcpy(buf_.data() + off, raw_slice_bytes, sb);
		nz_written_++;
		if (buf_.size() >= flush_threshold_)
			flushBuffer();
	}

	void flushBuffer()
	{
		if (fd_ < 0 || buf_.empty()) return;
		try
		{
			writeAllFd(fd_, buf_.data(), buf_.size(), tmp_path_);
		}
		catch (...)
		{
			abortAndCleanup();
			throw;
		}
		buf_.clear();
	}

	void finalize()
	{
		if (fd_ < 0) return;
		try
		{
			flushBuffer();

			double amin = 0.0, amax = 0.0, amean = 0.0, arms = 0.0;
			if (nz_written_ > 0 && nx_ > 0 && ny_ > 0)
			{
				amin = g_min_;
				amax = g_max_;
				const double total_pix = (double)nz_written_ * (double)nx_ * (double)ny_;
				amean = g_sum_ / total_pix;
				if (stats_mode_ == StatsMode::RMS_OF_SLICE_STDDEV)
				{
					arms = std::sqrt(g_sum_std2_ / (double)nz_written_);
				}
				else
				{
					double var = g_sum2_ / total_pix - amean * amean;
					if (var < 0.0) var = 0.0;
					arms = std::sqrt(var);
				}
			}

			unsigned char hdr[1024];
			buildMrc2DStackHeader(hdr, nx_, ny_, nz_written_, angpix_, write_float16_, amin, amax, amean, arms);
			pwriteAllFd(fd_, hdr, 1024, 0, tmp_path_);
		}
		catch (...)
		{
			abortAndCleanup();
			throw;
		}

		const int close_rc = ::close(fd_);
		const int close_err = errno;
		fd_ = -1;
		buf_.clear();
		buf_.shrink_to_fit();
		const std::string finished_tmp = tmp_path_;
		tmp_path_.clear();
		if (close_rc != 0)
		{
			::unlink(finished_tmp.c_str());
			REPORT_ERROR("MrcsBufferedStackWriter::finalize: close failed on " + finished_tmp + ": " + std::strerror(close_err));
		}
		if (::rename(finished_tmp.c_str(), path_.c_str()) != 0)
		{
			const int rename_err = errno;
			::unlink(finished_tmp.c_str());
			REPORT_ERROR("MrcsBufferedStackWriter::finalize: rename " + finished_tmp + " -> " + path_ + " failed: " + std::strerror(rename_err));
		}
	}

	// Single-shot atomic write when the complete stack payload is already assembled in RAM
	// (zero offset-0 pwrite seek — 1 open, 1 header + sequential payload write, 1 close, 1 rename).
	static void writeFullStack(
		const std::string &path,
		int nx, int ny, int nz,
		double angpix, bool write_float16,
		const void *payload, size_t payload_bytes,
		double amin, double amax, double amean, double arms)
	{
		static std::atomic<uint64_t> tmp_seq(0);
		std::ostringstream oss;
		oss << path << ".tmp." << (long)getpid() << "." << tmp_seq.fetch_add(1, std::memory_order_relaxed);
		const std::string tmp_path = oss.str();

		int fd = ::open(tmp_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0666);
		if (fd < 0)
			REPORT_ERROR("MrcsBufferedStackWriter::writeFullStack: failed to open " + tmp_path + ": " + std::strerror(errno));

		unsigned char hdr[1024];
		buildMrc2DStackHeader(hdr, nx, ny, nz, (angpix > 0.0 ? angpix : 1.0), write_float16, amin, amax, amean, arms);
		try
		{
			writeAllFd(fd, hdr, 1024, tmp_path);
			if (payload_bytes > 0)
				writeAllFd(fd, payload, payload_bytes, tmp_path);
		}
		catch (...)
		{
			::close(fd);
			::unlink(tmp_path.c_str());
			throw;
		}
		if (::close(fd) != 0)
		{
			const int err = errno;
			::unlink(tmp_path.c_str());
			REPORT_ERROR("MrcsBufferedStackWriter::writeFullStack: close failed on " + tmp_path + ": " + std::strerror(err));
		}
		if (::rename(tmp_path.c_str(), path.c_str()) != 0)
		{
			const int err = errno;
			::unlink(tmp_path.c_str());
			REPORT_ERROR("MrcsBufferedStackWriter::writeFullStack: rename " + tmp_path + " -> " + path + " failed: " + std::strerror(err));
		}
	}

	int slicesWritten() const { return nz_written_; }
	bool isOpen() const { return fd_ >= 0; }

private:
	void abortAndCleanup() noexcept
	{
		if (fd_ >= 0)
		{
			::close(fd_);
			fd_ = -1;
		}
		if (!tmp_path_.empty())
		{
			::unlink(tmp_path_.c_str());
			tmp_path_.clear();
		}
		buf_.clear();
	}

	int fd_;
	std::string path_;
	std::string tmp_path_;
	int nx_, ny_, nz_written_;
	double angpix_;
	bool write_float16_;
	StatsMode stats_mode_;
	size_t flush_threshold_;
	double g_min_, g_max_, g_sum_, g_sum2_, g_sum_std2_;
	bool has_slices_;
	std::vector<unsigned char> buf_;
};

} // namespace relion_io

#endif // RELION_MRCS_WRITER_H_
